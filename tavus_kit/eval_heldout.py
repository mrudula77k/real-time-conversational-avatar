"""Before/after on frames the model never trained on (the last 20% of your video), WITH ground truth.

  python tavus_kit/eval_heldout.py --data /content/work/data --out_dir /content/work/eval --tag before
  python tavus_kit/eval_heldout.py --data /content/work/data --out_dir /content/work/eval --tag after \
         --lora /content/work/lora/step3000

For each held-out frame: lower half of YOUR real frame is masked, the reference image is the most
similar-pose TRAIN frame (no ground-truth leak), the audio is the real held-out audio. The result is
composited back and compared with the real frame.
Writes  heldout_<tag>.mp4 (+ heldout_gt.mp4 once)  and  heldout_<tag>.json with
mouth-region PSNR / SSIM / LPIPS (lower half of the 256x256 face crop).
Run eval_lse.sh and eval_identity.py on the mp4s afterwards; heldout_gt.mp4 gives the real-video ceiling.
"""
import argparse
import json
import os
import subprocess

import numpy as np
import torch

import common as C
from finetune import pose_vectors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--lora", default=None)
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    data, out_dir = os.path.abspath(a.data), os.path.abspath(a.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    models = C.Models(lora_path=os.path.abspath(a.lora) if a.lora else None)
    from musetalk.utils.blending import get_image_prepare_material
    meta, boxes = C.load_data(data)
    lms = np.load(os.path.join(data, "landmarks.npy"))
    tr, va = list(range(*meta["train"])), list(range(*meta["val"]))
    pose = pose_vectors(lms, boxes)
    P_tr = torch.from_numpy(pose[tr])
    refs = [tr[int(torch.argmin(torch.cdist(torch.from_numpy(pose[i:i + 1]), P_tr)))] for i in va]

    gt_frames = C.read_frames(data, va)
    ref_frames = C.read_frames(data, refs)
    vae = models.vae
    lat, masks, cboxes = [], [], []
    for f, rf, i, r in zip(gt_frames, ref_frames, va, refs):
        m = vae.encode_latents(vae.preprocess_img(C.crop256(f, boxes[i]), half_mask=True))
        rl = vae.encode_latents(vae.preprocess_img(C.crop256(rf, boxes[r]), half_mask=False))
        lat.append(torch.cat([m, rl], 1).cpu())
        mk, cb = get_image_prepare_material(f, [int(v) for v in boxes[i]], fp=models.fp, mode="jaw")
        masks.append(mk)
        cboxes.append(cb)
    av = C.Avatar(gt_frames, [list(map(int, boxes[i])) for i in va], lat, masks, cboxes)

    wav = C.load_wav16k(os.path.join(data, "audio.wav"))
    seg = wav[va[0] * C.SAMPLES_PER_FRAME: (va[-1] + 1) * C.SAMPLES_PER_FRAME]
    prompts = C.audio_prompts(models, seg)[:len(va)]
    seg_wav = os.path.join(out_dir, "heldout_audio.wav")
    C.write_wav(seg_wav, seg)

    outp = os.path.join(out_dir, f"heldout_{a.tag}.mp4")
    vw = C.VideoWriter(outp, (meta["size"], meta["size"]))
    gen = C.render_frames(models, av, prompts, batch=a.batch, on_frame=vw.write)
    vw.close(audio_wav=seg_wav)

    gt_path = os.path.join(out_dir, "heldout_gt.mp4")
    # always rewrite: the real frames must carry the CURRENT audio.wav (a stale copy hid an audio-offset fix)
    vw = C.VideoWriter(gt_path, (meta["size"], meta["size"]))
    for f in gt_frames[:len(gen)]:
        vw.write(f)
    vw.close(audio_wav=seg_wav)

    # mouth-region image metrics
    import lpips
    from skimage.metrics import structural_similarity as ssim
    lp = lpips.LPIPS(net="alex").to(models.device).eval()
    ps, ss, ls = [], [], []
    for g, f, i in zip(gen, gt_frames, va):
        a_ = C.crop256(g, boxes[i])[128:]
        b_ = C.crop256(f, boxes[i])[128:]
        mse = np.mean((a_.astype(np.float32) - b_.astype(np.float32)) ** 2)
        ps.append(10 * np.log10(255 ** 2 / max(mse, 1e-10)))
        ss.append(ssim(a_, b_, channel_axis=2, data_range=255))
        ta = torch.from_numpy(a_[:, :, ::-1].copy()).permute(2, 0, 1)[None].float().div(127.5).sub(1)
        tb = torch.from_numpy(b_[:, :, ::-1].copy()).permute(2, 0, 1)[None].float().div(127.5).sub(1)
        with torch.no_grad():
            ls.append(float(lp(ta.to(models.device), tb.to(models.device))))
    res = dict(tag=a.tag, lora=a.lora, frames=len(gen), heldout_sec=round(len(gen) / 25, 1),
               mouth_psnr=round(float(np.mean(ps)), 3), mouth_ssim=round(float(np.mean(ss)), 4),
               mouth_lpips=round(float(np.mean(ls)), 4), video=outp, gt_video=gt_path)
    with open(os.path.join(out_dir, f"heldout_{a.tag}.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
