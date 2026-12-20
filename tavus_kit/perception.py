"""CORE (Raven-like perception), used by loop_demo.py.

Two layers, like Tavus Raven:
  1. Cheap, continuous cues (MediaPipe Face Landmarker, Apache-2.0, CPU): is the user there,
     smiling, looking away. Runs live on a laptop webcam.
  2. Scene understanding on demand (open vision-language model): at the end of each user turn,
     the latest camera frames go to the VLM together with the question, so it can answer
     "what is in my hand?" or "what is behind me?". No fine-tuning is needed for this.

VLM choice: Qwen/Qwen2.5-VL-7B-Instruct (model card: license apache-2.0). On a 16 GB T4 it is
loaded in 4-bit (bitsandbytes) next to MuseTalk; on Kaggle's 2x T4 put it on the second GPU
(--vlm_device cuda:1). Qwen2.5-VL-3B is faster, but its card shows no license field, so check
its license before using it.

  pip install -q "transformers>=4.49" accelerate bitsandbytes qwen-vl-utils mediapipe
  # cues only, live on your laptop webcam (CPU):
  python tavus_kit/perception.py --webcam
  # cues + one VLM answer on a recorded clip (GPU):
  python tavus_kit/perception.py --clip holding_mug.mp4 --ask "What am I holding?"
"""
import argparse
import json
import os
import time

import numpy as np

FACE_TASK_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                 "face_landmarker/float16/1/face_landmarker.task")


# ---------------------------------------------------------------- layer 1: cheap cues
class Cues:
    """Per-frame user state from MediaPipe Face Landmarker blendshapes."""

    def __init__(self, model_path=None):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        if model_path is None:
            model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "face_landmarker.task")
            if not os.path.exists(model_path):
                import urllib.request
                urllib.request.urlretrieve(FACE_TASK_URL, model_path)
        self.mp = mp
        self.lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            output_face_blendshapes=True, num_faces=1))

    def __call__(self, frame_bgr):
        rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
        res = self.lm.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb))
        if not res.face_blendshapes:
            return dict(present=False)
        b = {c.category_name: c.score for c in res.face_blendshapes[0]}
        look_away = max(b.get("eyeLookOutLeft", 0), b.get("eyeLookOutRight", 0),
                        b.get("eyeLookUpLeft", 0), b.get("eyeLookDownLeft", 0))
        return dict(present=True,
                    smile=round((b.get("mouthSmileLeft", 0) + b.get("mouthSmileRight", 0)) / 2, 3),
                    brow_up=round(b.get("browInnerUp", 0), 3),
                    look_away=round(look_away, 3))


def summarize(cues):
    """Turn a list of per-frame cues into one line of context for the LLM."""
    seen = [c for c in cues if c.get("present")]
    if not seen:
        return "The user is not visible on camera."
    smile = np.mean([c["smile"] for c in seen])
    away = np.mean([c["look_away"] > 0.5 for c in seen])
    parts = ["smiling" if smile > 0.4 else "neutral expression"]
    if away > 0.5:
        parts.append("often looking away from the camera")
    return "The user appears: " + ", ".join(parts) + "."


# ---------------------------------------------------------------- layer 2: VLM
class VisionBrain:
    """Qwen2.5-VL as the conversation brain: it sees the latest camera frames on every turn."""

    SYSTEM = ("You are a friendly video assistant on a live video call. You can see the user through "
              "their camera; the image(s) are the latest camera frames. Answer in 1-3 short spoken "
              "sentences. No lists, no emojis.")

    def __init__(self, name="Qwen/Qwen2.5-VL-7B-Instruct", device="cuda", four_bit=True, max_side=448):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        kw = dict(torch_dtype=torch.float16, attn_implementation="sdpa")
        if four_bit:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                           bnb_4bit_compute_dtype=torch.float16)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(name, device_map={"": device}, **kw).eval()
        # fewer image tokens = faster first token; 448 px keeps hands and objects readable
        self.proc = AutoProcessor.from_pretrained(name, min_pixels=128 * 28 * 28, max_pixels=max_side * max_side)
        self.device = device
        self.history = []                 # text-only history; images are attached to the current turn only

    def stream_reply(self, text, frames_bgr=(), cue_line=None, max_new_tokens=80):
        """Yields text pieces as they are generated. frames_bgr: list of HxWx3 uint8 camera frames."""
        import threading
        from PIL import Image
        from transformers import TextIteratorStreamer
        content = [{"type": "image", "image": Image.fromarray(np.ascontiguousarray(f[:, :, ::-1]))} for f in frames_bgr]
        user = (cue_line + " " if cue_line else "") + "User says: " + text
        content.append({"type": "text", "text": user})
        msgs = [{"role": "system", "content": [{"type": "text", "text": self.SYSTEM}]}] + self.history + \
               [{"role": "user", "content": content}]
        prompt = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        images = [c["image"] for c in content if c["type"] == "image"] or None
        inputs = self.proc(text=[prompt], images=images, padding=True, return_tensors="pt").to(self.device)
        st = TextIteratorStreamer(self.proc.tokenizer, skip_prompt=True, skip_special_tokens=True)
        th = threading.Thread(target=self.model.generate,
                              kwargs=dict(**inputs, streamer=st, max_new_tokens=max_new_tokens, do_sample=False))
        th.start()
        full = ""
        for piece in st:
            full += piece
            yield piece
        th.join()
        self.history += [{"role": "user", "content": [{"type": "text", "text": user}]},
                         {"role": "assistant", "content": [{"type": "text", "text": full}]}]
        self.history = self.history[-8:]


# ---------------------------------------------------------------- helpers
def read_clip(path, fps=25):
    """Returns (frames_bgr list at `fps`, wav16k float32). Works for phone or webcam recordings."""
    import subprocess
    import tempfile
    import cv2
    with tempfile.TemporaryDirectory() as d:
        v, w = os.path.join(d, "v.mp4"), os.path.join(d, "a.wav")
        # Shrink to <=640 px wide while re-timing to 25 fps: the camera cues and the VLM (448 px) need no more, and
        # re-encoding a 1080x1920 phone clip at full size took most of the 21.9 s read_clip_ms seen on 20 Dec 2026.
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", path, "-vf", f"fps={fps},scale='min(640,iw)':-2",
                        "-an", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18", v], check=True)
        has_audio = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", path, "-vn", "-af",
                                    "aresample=async=1:first_pts=0", "-ac", "1", "-ar", "16000", w]).returncode == 0 and os.path.exists(w)
        cap, frames = cv2.VideoCapture(v), []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
        if has_audio:      # ffmpeg already wrote 16 kHz mono: plain read (librosa's first call can take seconds)
            import soundfile as sf
            wav = sf.read(w, dtype="float32")[0]
            wav = wav.mean(axis=1) if wav.ndim > 1 else wav
        else:
            wav = np.zeros(0, np.float32)
    return frames, wav


def frames_at(frames, t_sec, fps=25, n=2, spacing_sec=1.0):
    """The camera frames a live system would have at time t (the newest, plus n-1 earlier ones)."""
    idx = [min(len(frames) - 1, max(0, int((t_sec - k * spacing_sec) * fps))) for k in reversed(range(n))]
    return [frames[i] for i in sorted(set(idx))]


def webcam_live(seconds=60):
    import cv2
    cues = Cues()
    cap = cv2.VideoCapture(0)
    t0, n = time.time(), 0
    while time.time() - t0 < seconds:
        ok, f = cap.read()
        if not ok:
            print("No webcam frame."); break
        t = time.perf_counter()
        c = cues(f)
        n += 1
        print(f"{(time.perf_counter() - t) * 1000:5.1f} ms  {c}", end="\r")
    print(f"\n{n / (time.time() - t0):.1f} cue updates per second on this machine")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--webcam", action="store_true", help="live cues on the laptop webcam (CPU)")
    ap.add_argument("--clip", help="recorded camera clip")
    ap.add_argument("--ask", default="What can you see?")
    ap.add_argument("--vlm", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--vlm_device", default="cuda")
    ap.add_argument("--no_4bit", action="store_true")
    ap.add_argument("--out", default=None, help="also save the result JSON here")
    a = ap.parse_args()
    if a.webcam:
        return webcam_live()
    frames, _ = read_clip(a.clip)
    cues = Cues()
    cl = [cues(f) for f in frames[::5]]
    line = summarize(cl)
    vb = VisionBrain(a.vlm, a.vlm_device, four_bit=not a.no_4bit)
    t = time.perf_counter()
    first, text = None, ""
    for p in vb.stream_reply(a.ask, frames_at(frames, len(frames) / 25), line):
        first = first or time.perf_counter()
        text += p
    r = dict(cues=line, question=a.ask, answer=text, vlm=a.vlm,
             first_token_ms=round((first - t) * 1000), total_ms=round((time.perf_counter() - t) * 1000))
    print(json.dumps(r, indent=1))
    if a.out:
        json.dump(r, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
