"""Requirement 1: a lip-synced clip (512x512) for an audio file, with or without the fine-tuned LoRA.

  python tavus_kit/generate.py --data /content/work/data --audio /content/my30s.wav --out /content/work/out/before.mp4
  python tavus_kit/generate.py --data /content/work/data --audio /content/my30s.wav --out /content/work/out/after.mp4 \
         --lora /content/work/lora/step3000
"""
import argparse
import json
import os

import numpy as np

import common as C


def base_ids(meta, which):
    if which == "idle":
        return list(range(*meta["idle"]))
    if which == "train":
        return list(range(*meta["train"]))
    raise ValueError(which)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--audio", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lora", default=None)
    ap.add_argument("--base", default="idle", choices=["idle", "train"],
                    help="which of your frames drive head motion: the silent idle loop or the whole train part")
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    wav_path = os.path.abspath(a.audio)
    data = os.path.abspath(a.data)

    models = C.Models(lora_path=os.path.abspath(a.lora) if a.lora else None)
    meta, boxes = C.load_data(data)
    ids = base_ids(meta, a.base)
    avatar = C.Avatar.build(models, C.read_frames(data, ids), boxes[ids],
                            cache=os.path.join(data, f"avatar_{a.base}.pt"))

    wav = C.load_wav16k(wav_path)
    t = C.Timer()
    prompts = C.audio_prompts(models, wav)
    t_audio = t()
    vw = C.VideoWriter(out, (meta["size"], meta["size"]))
    t = C.Timer()
    C.render_frames(models, avatar, prompts, batch=a.batch, on_frame=vw.write)
    t_render = t()
    vw.close(audio_wav=wav_path)
    info = dict(out=out, lora=a.lora, base=a.base, frames=len(prompts), audio_sec=len(wav) / C.SR,
                audio_feature_sec=round(t_audio, 3), render_sec=round(t_render, 2),
                offline_fps=round(len(prompts) / t_render, 2), **C.gpu_info())
    with open(os.path.splitext(out)[0] + ".json", "w") as f:
        json.dump(info, f, indent=1)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
