"""Requirement 2: identity fine-tuning of MuseTalk 1.5 with LoRA on YOUR train frames.

  python tavus_kit/finetune.py --data /content/work/data --out /content/work/lora --steps 3000

Why LoRA: MuseTalk's published full training needs ~32-85 GB per GPU (README, 8xH20).
LoRA on the UNet (attention + resnet convs) fits a 16 GB T4 and gives a small file per checkpoint.

Objective mirrors MuseTalk stage 1 (same inputs: lower-half-masked target latent + reference latent
of another frame, Whisper audio prompt, single step t=0), with losses:
  L1(full 256 crop) + w_mouth * L1(lower half) + w_vgg * VGG19 perceptual + w_lat * L1(latents)
Reference frames are sampled with similar head pose but a different time (>= --min_gap frames away),
like MuseTalk's pose_similarity sampling, so the model cannot copy the target mouth.

Every --save_every steps: saves LoRA, and scores the held-out (val) frames: L1/PSNR on the mouth half.
Writes train_log.json with config, data size, wall-clock GPU hours and peak VRAM.
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

import common as C


class VGGPerceptual(torch.nn.Module):
    def __init__(self):
        super().__init__()
        from torchvision.models import VGG19_Weights, vgg19
        feats = vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features.eval()
        self.slices = torch.nn.ModuleList([feats[a:b] for a, b in [(0, 2), (2, 7), (7, 12), (12, 21), (21, 30)]])
        self.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x, y):  # inputs in [-1, 1]
        x = ((x + 1) / 2 - self.mean) / self.std
        y = ((y + 1) / 2 - self.mean) / self.std
        loss = 0.0
        for s in self.slices:
            x, y = s(x), s(y)
            loss = loss + (x - y.detach()).abs().mean()
        return loss / len(self.slices)


def pose_vectors(lms, boxes):
    """Head-pose descriptor: non-mouth landmarks normalised to the face box."""
    v = []
    for lm, b in zip(lms, boxes):
        w, h = max(b[2] - b[0], 1), max(b[3] - b[1], 1)
        p = (lm[:48] - [b[0], b[1]]) / [w, h]
        v.append(p.reshape(-1))
    return np.stack(v).astype(np.float32)


def ref_table(pose, ids, k_ratio=0.2, min_gap=10):
    """For each frame, candidate reference frames: top-k most similar pose, at least min_gap away."""
    P = torch.from_numpy(pose[ids])
    d = torch.cdist(P, P)
    k = max(4, int(len(ids) * k_ratio))
    table = {}
    for a, i in enumerate(ids):
        order = torch.argsort(d[a]).tolist()
        cands = [ids[o] for o in order if abs(ids[o] - i) >= min_gap][:k]
        table[i] = cands
    return table


@torch.no_grad()
def encode_crops(models, frames, boxes):
    """Return (gt pixels [-1,1] fp16 cpu, full latents, lower-masked latents), MuseTalk scaling."""
    vae = models.vae.vae
    sf = vae.config.scaling_factor
    px, full, masked = [], [], []
    for f, b in zip(frames, boxes):
        rgb = C.crop256(f, b)[:, :, ::-1].copy()
        x = torch.from_numpy(rgb).permute(2, 0, 1).float().div(127.5).sub(1).unsqueeze(0)
        xm = x.clone()
        xm[:, :, 128:, :] = -1  # MuseTalk training masks the lower half with -1
        x, xm = x.to(models.device, vae.dtype), xm.to(models.device, vae.dtype)
        full.append((vae.encode(x).latent_dist.mode() * sf).cpu())
        masked.append((vae.encode(xm).latent_dist.mode() * sf).cpu())
        px.append(x.cpu())
    return torch.cat(px), torch.cat(full), torch.cat(masked)


def predict(models, masked_lat, ref_lat, prompts):
    inp = torch.cat([masked_lat, ref_lat], 1).to(models.device)
    a = models.pe(prompts.to(models.device).float())
    with torch.autocast("cuda", dtype=torch.float16):
        lat = models.unet(inp, models.timesteps, encoder_hidden_states=a).sample
        img = models.vae.vae.decode(lat.half() / models.vae.vae.config.scaling_factor).sample
    return lat.float(), img.float()


@torch.no_grad()
def evaluate(models, val_ids, ref_tab_val, store, prompts_all, n=64, seed=0):
    rng = random.Random(seed)
    ids = val_ids if len(val_ids) <= n else sorted(rng.sample(val_ids, n))
    l1s, psnrs = [], []
    for s in range(0, len(ids), 8):
        b = ids[s:s + 8]
        refs = [ref_tab_val[i][0] for i in b]  # deterministic: most similar pose
        _, img = predict(models, store["masked"][b], store["full"][refs], prompts_all[b])
        gt = store["px"][b].to(models.device).float()
        lo, lg = img[:, :, 128:], gt[:, :, 128:]
        l1s.append((lo - lg).abs().mean((1, 2, 3)).cpu())
        mse = ((lo.clamp(-1, 1) - lg) / 2).pow(2).mean((1, 2, 3)).cpu()
        psnrs.append(10 * torch.log10(1 / mse.clamp_min(1e-10)))
    return {"val_mouth_l1": round(float(torch.cat(l1s).mean()), 5), "val_mouth_psnr": round(float(torch.cat(psnrs).mean()), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--freeze_audio_attn", action="store_true",
                    help="no LoRA on the audio cross-attention (attn2), so the base lip-sync mapping is kept")
    ap.add_argument("--w_mouth", type=float, default=1.0)
    ap.add_argument("--w_vgg", type=float, default=0.01)
    ap.add_argument("--w_lat", type=float, default=0.1)
    ap.add_argument("--min_gap", type=int, default=10)
    ap.add_argument("--save_every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=41)
    ap.add_argument("--max_train_frames", type=int, default=0, help="0 = all; use to run the data-size ablation")
    a = ap.parse_args()
    a.data, a.out = os.path.abspath(a.data), os.path.abspath(a.out)
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    wall = C.Timer()

    models = C.Models(train_mode=True, lora_rank=a.rank, lora_alpha=a.alpha,
                      lora_exclude=C.AUDIO_ATTN if a.freeze_audio_attn else None)
    n_lora = sum(p.numel() for n, p in models.unet.named_parameters() if "lora_" in n)
    print("LoRA params:", n_lora, "| audio attention frozen:", a.freeze_audio_attn)
    models.unet.enable_gradient_checkpointing()
    models.vae.vae.requires_grad_(False)
    vgg = VGGPerceptual().to(models.device) if a.w_vgg > 0 else None

    meta, boxes = C.load_data(a.data)
    lms = np.load(os.path.join(a.data, "landmarks.npy"))
    n = meta["n_frames"]
    train_ids = list(range(*meta["train"]))
    if a.max_train_frames:
        train_ids = train_ids[:a.max_train_frames]
    val_ids = list(range(*meta["val"]))

    print("encoding frames ...")
    all_ids = list(range(n))
    px, full, masked = encode_crops(models, C.read_frames(a.data, all_ids), boxes[:n])
    store = {"px": px, "full": full, "masked": masked}
    prompts_all = C.audio_prompts(models, C.load_wav16k(os.path.join(a.data, "audio.wav")))[:n].float().cpu()
    assert len(prompts_all) >= n - 1, (len(prompts_all), n)
    n = min(n, len(prompts_all))
    train_ids = [i for i in train_ids if i < n]
    val_ids = [i for i in val_ids if i < n]
    pose = pose_vectors(lms, boxes)
    ref_tab = ref_table(pose, train_ids, min_gap=a.min_gap)
    # val references come from TRAIN frames only (no ground-truth leak)
    P_tr = torch.from_numpy(pose[train_ids])
    ref_tab_val = {i: [train_ids[int(torch.argmin(torch.cdist(torch.from_numpy(pose[i:i + 1]), P_tr)))]] for i in val_ids}

    params = [p for p in models.unet.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-2, betas=(0.9, 0.999))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 100) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
    scaler = torch.cuda.amp.GradScaler()

    log = dict(config=vars(a), data=dict(total_frames=n, train_frames=len(train_ids), val_frames=len(val_ids),
                                         train_seconds=round(len(train_ids) / 25, 1), size=meta["size"]),
               trainable_params=n_params, gpu=C.gpu_info(), history=[])
    models.unet.eval()
    log["history"].append(dict(step=0, **evaluate(models, val_ids, ref_tab_val, store, prompts_all)))
    print(log["history"][-1])
    torch.cuda.reset_peak_memory_stats()
    t_train = C.Timer()
    run = {"l1": 0.0, "vgg": 0.0}

    for step in range(1, a.steps + 1):
        models.unet.train()
        b = random.sample(train_ids, a.bs)
        refs = [random.choice(ref_tab[i]) for i in b]
        gt = store["px"][b].to(models.device).float()
        lat, img = predict(models, store["masked"][b], store["full"][refs], prompts_all[b])
        l1 = (img - gt).abs().mean()
        loss = l1 + a.w_mouth * (img[:, :, 128:] - gt[:, :, 128:]).abs().mean()
        loss = loss + a.w_lat * (lat - store["full"][b].to(models.device).float()).abs().mean()
        if vgg is not None:
            lv = vgg(img, gt)
            loss = loss + a.w_vgg * lv
            run["vgg"] += float(lv)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        run["l1"] += float(l1)
        if step % 50 == 0:
            print(f"step {step}  l1 {run['l1'] / 50:.4f}  vgg {run['vgg'] / 50:.4f}  "
                  f"{step / t_train():.2f} it/s  peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
            run = {"l1": 0.0, "vgg": 0.0}
        if step % a.save_every == 0 or step == a.steps:
            models.unet.eval()
            ck = os.path.join(a.out, f"step{step}")
            C.save_lora(models.unet, models.lora_config, ck)
            ev = evaluate(models, val_ids, ref_tab_val, store, prompts_all)
            log["history"].append(dict(step=step, train_sec=round(t_train(), 1), **ev))
            print(log["history"][-1])
            log.update(peak_vram_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                       train_gpu_hours=round(t_train() / 3600, 3), total_gpu_hours_incl_prep=round(wall() / 3600, 3))
            with open(os.path.join(a.out, "train_log.json"), "w") as f:
                json.dump(log, f, indent=1)
    best = min(log["history"][1:], key=lambda h: h["val_mouth_l1"])
    log["best_step"] = best["step"]
    with open(os.path.join(a.out, "train_log.json"), "w") as f:
        json.dump(log, f, indent=1)
    print("best checkpoint by held-out mouth L1:", best)


if __name__ == "__main__":
    main()
