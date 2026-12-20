"""Shared helpers: model loading (with optional LoRA), face crop, audio features,
rendering and compositing. Built on MuseTalk 1.5 (MIT) source code.

All MuseTalk relative paths (./models/...) assume the working directory is the
MuseTalk repo, so call `enter_musetalk()` before anything else.
"""
import json
import math
import os
import subprocess
import sys
import time

import cv2
import numpy as np
import torch

# PyTorch >= 2.6 defaults torch.load(weights_only=True), which rejects MuseTalk's legacy-format
# checkpoints (BiSeNet face parser, torchvision resnet18). These come only from the official
# sources fetched in setup_colab.sh (pytorch.org, MuseTalk's HF repo/links), so restore the old
# default for calls that do not set it explicitly.
_torch_load = torch.load
def _load_trusted(*args, **kw):
    kw.setdefault("weights_only", False)
    return _torch_load(*args, **kw)
torch.load = _load_trusted

MUSETALK_DIR = os.environ.get("MUSETALK_DIR", "/content/work/MuseTalk")
SR = 16000
FPS = 25
SAMPLES_PER_FRAME = SR // FPS  # 640
LORA_TARGETS = ["to_q", "to_k", "to_v", "to_out.0", "proj_in", "proj_out", "conv1", "conv2"]
# attn2 = the cross-attention that reads the Whisper audio prompt; freezing it keeps the base audio->mouth mapping
AUDIO_ATTN = ["attn2.to_q", "attn2.to_k", "attn2.to_v", "attn2.to_out.0"]


def enter_musetalk():
    os.chdir(MUSETALK_DIR)
    if MUSETALK_DIR not in sys.path:
        sys.path.insert(0, MUSETALK_DIR)


# --------------------------------------------------------------------------- models
class Models:
    """vae, unet (diffusers UNet2DConditionModel), pe, whisper, feature extractor, face parser."""

    def __init__(self, device="cuda", lora_path=None, merge_lora=True, train_mode=False,
                 lora_rank=32, lora_alpha=32, lora_exclude=None):
        enter_musetalk()
        from transformers import AutoFeatureExtractor, WhisperModel
        from musetalk.models.unet import PositionalEncoding, UNet
        from musetalk.models.vae import VAE

        self.device = torch.device(device)
        self.dtype = torch.float16
        self.vae = VAE(model_path="./models/sd-vae", use_float16=True)
        unet = UNet(unet_config="./models/musetalkV15/musetalk.json",
                    model_path="./models/musetalkV15/unet.pth", device=self.device)
        self.unet = unet.model  # fp32 here
        self.lora_config = None
        if train_mode:
            self.lora_config = add_lora(self.unet, lora_rank, lora_alpha, lora_exclude)
        elif lora_path:
            load_lora(self.unet, lora_path, merge=merge_lora)
        if not train_mode:
            self.unet = self.unet.half()
        self.unet.to(self.device)
        self.pe = PositionalEncoding(d_model=384).to(self.device)
        self.timesteps = torch.tensor([0], device=self.device)
        self.feature_extractor = AutoFeatureExtractor.from_pretrained("./models/whisper")
        self.whisper = WhisperModel.from_pretrained("./models/whisper").to(self.device, self.dtype).eval()
        self.whisper.requires_grad_(False)
        self._fp = None

    @property
    def fp(self):
        if self._fp is None:
            from musetalk.utils.face_parsing import FaceParsing
            self._fp = FaceParsing(left_cheek_width=90, right_cheek_width=90)
        return self._fp


def add_lora(unet, rank=32, alpha=32, exclude=None):
    from peft import LoraConfig, inject_adapter_in_model
    cfg = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=0.0, target_modules=LORA_TARGETS,
                     exclude_modules=exclude or None, init_lora_weights="gaussian")
    inject_adapter_in_model(cfg, unet)
    unet.requires_grad_(False)
    for n, p in unet.named_parameters():
        if "lora_" in n:
            p.requires_grad_(True)
    return cfg


def save_lora(unet, cfg, path):
    from peft import get_peft_model_state_dict
    os.makedirs(path, exist_ok=True)
    sd = {k: v.detach().cpu().float() for k, v in get_peft_model_state_dict(unet).items()}
    torch.save(sd, os.path.join(path, "lora.pt"))
    with open(os.path.join(path, "lora_config.json"), "w") as f:
        json.dump({"r": cfg.r, "lora_alpha": cfg.lora_alpha, "target_modules": sorted(cfg.target_modules),
                   "exclude_modules": sorted(cfg.exclude_modules or [])}, f)


def load_lora(unet, path, merge=True):
    from peft import LoraConfig, inject_adapter_in_model, set_peft_model_state_dict
    from peft.tuners.tuners_utils import BaseTunerLayer
    with open(os.path.join(path, "lora_config.json")) as f:
        c = json.load(f)
    cfg = LoraConfig(r=c["r"], lora_alpha=c["lora_alpha"], target_modules=c["target_modules"],
                     exclude_modules=c.get("exclude_modules") or None)
    inject_adapter_in_model(cfg, unet)
    res = set_peft_model_state_dict(unet, torch.load(os.path.join(path, "lora.pt"), map_location="cpu"))
    unexpected = getattr(res, "unexpected_keys", [])
    if unexpected:
        raise RuntimeError(f"LoRA keys did not match the UNet: {unexpected[:5]}")
    if merge:  # fold LoRA into base weights so inference speed equals the baseline
        for m in unet.modules():
            if isinstance(m, BaseTunerLayer):
                m.merge()
    print(f"loaded LoRA from {path} (merged={merge})")


# --------------------------------------------------------------------------- audio
def load_wav16k(path):
    import librosa
    wav, _ = librosa.load(path, sr=SR, mono=True)
    return wav.astype(np.float32)


@torch.no_grad()
def audio_prompts(models, wav, pad_left=2, pad_right=2):
    """Per-video-frame Whisper prompts, shape [num_frames, 50, 384] (MuseTalk 1.5 layout).
    Mirrors musetalk.utils.audio_processor.AudioProcessor but takes an array."""
    from einops import rearrange
    seg = 30 * SR
    feats = []
    for i in range(0, max(len(wav), 1), seg):
        x = models.feature_extractor(wav[i:i + seg], return_tensors="pt", sampling_rate=SR).input_features
        h = models.whisper.encoder(x.to(models.device, models.dtype), output_hidden_states=True).hidden_states
        feats.append(torch.stack(h, dim=2))
    feats = torch.cat(feats, dim=1)
    whisper_idx_mult = 50 / FPS
    num_frames = math.floor(len(wav) / SR * FPS)
    feats = feats[:, :math.floor(len(wav) / SR * 50)]
    pn = math.ceil(whisper_idx_mult)
    feats = torch.cat([torch.zeros_like(feats[:, :pn * pad_left]), feats,
                       torch.zeros_like(feats[:, :pn * 3 * pad_right])], 1)
    L = 2 * (pad_left + pad_right + 1)
    clips = [feats[:, math.floor(t * whisper_idx_mult): math.floor(t * whisper_idx_mult) + L] for t in range(num_frames)]
    if not clips:
        return torch.zeros(0, 50, 384, device=models.device, dtype=models.dtype)
    return rearrange(torch.cat(clips, 0), "b c h w -> b (c h) w")


# --------------------------------------------------------------------------- faces
_FA = None


def face_aligner(device="cuda"):
    global _FA
    if _FA is None:
        import face_alignment
        lt = getattr(face_alignment.LandmarksType, "TWO_D", None) or face_alignment.LandmarksType._2D
        _FA = face_alignment.FaceAlignment(lt, device=device, flip_input=False)
    return _FA


def landmarks68(frame_bgr):
    """iBUG-68 landmarks of the largest face, or None. Same point order DWPose's face points use."""
    res = face_aligner().get_landmarks_from_image(frame_bgr[:, :, ::-1].copy())
    if not res:
        return None
    return max(res, key=lambda p: np.ptp(p[:, 0]) * np.ptp(p[:, 1])).astype(np.float32)


def musetalk_bbox(lm, height, extra_margin=10):
    """Re-implementation of musetalk.utils.preprocessing.get_landmark_and_bbox (+ v1.5 extra_margin)."""
    half_y = lm[29, 1]
    half_face_dist = lm[:, 1].max() - half_y
    y1 = max(0, half_y - half_face_dist)
    x1, x2 = lm[:, 0].min(), lm[:, 0].max()
    y2 = min(height, lm[:, 1].max() + extra_margin)
    return np.array([x1, y1, x2, y2], dtype=np.float32)


def smooth_boxes(boxes, k=5):
    """Temporal moving average of bboxes to reduce crop jitter."""
    boxes = np.asarray(boxes, dtype=np.float32)
    if len(boxes) < k:
        return boxes.round().astype(int)
    pad = k // 2
    p = np.pad(boxes, ((pad, pad), (0, 0)), mode="edge")
    ker = np.ones(k) / k
    out = np.stack([np.convolve(p[:, j], ker, mode="valid") for j in range(4)], 1)
    return out.round().astype(int)


def crop256(frame, box):
    x1, y1, x2, y2 = [int(v) for v in box]
    return cv2.resize(frame[y1:y2, x1:x2], (256, 256), interpolation=cv2.INTER_LANCZOS4)


def mouth_open(lm):
    return float(np.linalg.norm(lm[66] - lm[62]) / (np.linalg.norm(lm[8] - lm[27]) + 1e-6))


# --------------------------------------------------------------------------- avatar material
class Avatar:
    """Base-frame cycle (frames, boxes, latents, blend masks). Used for idle and talking."""

    def __init__(self, frames, boxes, latents, masks, crop_boxes):
        self.frames, self.boxes, self.latents, self.masks, self.crop_boxes = frames, boxes, latents, masks, crop_boxes
        self.idx = 0

    def __len__(self):
        return len(self.frames)

    @classmethod
    def build(cls, models, frames, boxes, cache=None, pingpong=True):
        from musetalk.utils.blending import get_image_prepare_material
        if cache and os.path.exists(cache):
            d = torch.load(cache, weights_only=False)
            return cls(d["frames"], d["boxes"], d["latents"], d["masks"], d["crop_boxes"])
        lat, masks, cboxes = [], [], []
        for f, b in zip(frames, boxes):
            lat.append(models.vae.get_latents_for_unet(crop256(f, b)).cpu())
            m, cb = get_image_prepare_material(f, [int(v) for v in b], fp=models.fp, mode="jaw")
            masks.append(m)
            cboxes.append(cb)
        frames, boxes = list(frames), [list(map(int, b)) for b in boxes]
        if pingpong:  # forward + backward so the loop has no jump cut
            frames, boxes = frames + frames[::-1], boxes + boxes[::-1]
            lat, masks, cboxes = lat + lat[::-1], masks + masks[::-1], cboxes + cboxes[::-1]
        if cache:
            torch.save(dict(frames=frames, boxes=boxes, latents=lat, masks=masks, crop_boxes=cboxes), cache)
        return cls(frames, boxes, lat, masks, cboxes)

    def next_indices(self, n):
        ids = [(self.idx + i) % len(self) for i in range(n)]
        self.idx = (self.idx + n) % len(self)
        return ids

    def idle_frame(self):
        return self.frames[self.next_indices(1)[0]].copy()


@torch.no_grad()
def render_faces(models, prompts, latents):
    """prompts [B,50,384], latents [B,8,32,32] -> list of 256x256 BGR uint8 faces."""
    a = models.pe(prompts.to(models.device, models.dtype))
    x = latents.to(models.device, models.unet.dtype)
    pred = models.unet(x, models.timesteps, encoder_hidden_states=a.to(models.unet.dtype)).sample
    return models.vae.decode_latents(pred.to(models.vae.vae.dtype))


def compose(avatar, i, face):
    from musetalk.utils.blending import get_image_blending
    x1, y1, x2, y2 = avatar.boxes[i]
    face = cv2.resize(face.astype(np.uint8), (x2 - x1, y2 - y1))
    return get_image_blending(avatar.frames[i].copy(), face, avatar.boxes[i], avatar.masks[i], avatar.crop_boxes[i])


@torch.no_grad()
def render_frames(models, avatar, prompts, batch=16, on_frame=None):
    """Offline render of a whole prompt sequence over the avatar cycle."""
    out = []
    for s in range(0, len(prompts), batch):
        p = prompts[s:s + batch]
        ids = avatar.next_indices(len(p))
        faces = render_faces(models, p, torch.cat([avatar.latents[i] for i in ids], 0))
        for i, face in zip(ids, faces):
            fr = compose(avatar, i, face)
            out.append(fr)
            if on_frame:
                on_frame(fr)
    return out


# --------------------------------------------------------------------------- io
def load_data(data_dir):
    with open(os.path.join(data_dir, "meta.json")) as f:
        meta = json.load(f)
    boxes = np.load(os.path.join(data_dir, "boxes.npy"))
    # A face that fills the frame gives landmarks outside the image (e.g. jaw at x<0); a negative
    # index then slices an empty crop. Clamp every box to the frame.
    s = int(meta.get("size", 512))
    boxes = boxes.copy()
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, s)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, s)
    boxes[:, 2] = np.maximum(boxes[:, 2], boxes[:, 0] + 16)
    boxes[:, 3] = np.maximum(boxes[:, 3], boxes[:, 1] + 16)
    return meta, boxes


def read_frames(data_dir, ids):
    return [cv2.imread(os.path.join(data_dir, "frames", f"{i:06d}.png")) for i in ids]


class VideoWriter:
    """Pipe BGR frames into ffmpeg; optional audio track muxed at the end."""

    def __init__(self, path, size, fps=FPS):
        self.path, self.tmp = path, path + ".noaudio.mp4"
        w, h = size
        self.p = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
             "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", self.tmp],
            stdin=subprocess.PIPE)

    def write(self, frame):
        self.p.stdin.write(np.ascontiguousarray(frame).tobytes())

    def close(self, audio_wav=None):
        self.p.stdin.close()
        self.p.wait()
        if audio_wav:
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", self.tmp, "-i", audio_wav, "-c:v", "copy",
                            "-c:a", "aac", "-shortest", self.path], check=True)
            os.remove(self.tmp)
        else:
            os.replace(self.tmp, self.path)


def write_wav(path, wav):
    import soundfile as sf
    sf.write(path, wav, SR)


def gpu_info():
    if not torch.cuda.is_available():
        return {"gpu": "none"}
    p = torch.cuda.get_device_properties(0)
    return {"gpu": p.name, "vram_gb": round(p.total_memory / 2**30, 1)}


class Timer:
    def __init__(self):
        self.t0 = time.perf_counter()

    def __call__(self):
        return time.perf_counter() - self.t0
