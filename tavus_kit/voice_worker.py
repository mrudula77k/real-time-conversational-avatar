"""CosyVoice worker: speaks text in MY voice. Runs in CosyVoice's own venv (voice_env.sh), started by voice_clone.py.

Protocol (only lines starting with "@@" are protocol; CosyVoice's own prints are ignored by the reader):
  worker -> "@@READY {json}" once the model is loaded and warmed up
  parent -> one JSON line per request: {"text": "...", "out": "/path/reply.wav"}
  worker -> "@@DONE {json}" after writing a 16 kHz mono wav to "out" (or "@@ERR {json}")
"""
import argparse
import json
import os
import sys
import time

V3_PREFIX = "You are a helpful assistant.<|endofprompt|>"


def say(tag, d):
    sys.stdout.write(f"@@{tag} {json.dumps(d)}\n")
    sys.stdout.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--prompt_wav", required=True)
    ap.add_argument("--prompt_text", required=True)
    a = ap.parse_args()
    a.prompt_wav, a.model_dir = os.path.abspath(a.prompt_wav), os.path.abspath(a.model_dir)
    sys.path[:0] = [a.repo, os.path.join(a.repo, "third_party", "Matcha-TTS")]
    os.chdir(a.repo)
    import numpy as np
    import soundfile as sf
    import torch
    import torchaudio.functional as AF
    from cosyvoice.cli.cosyvoice import AutoModel

    t = time.perf_counter()
    cv = AutoModel(model_dir=a.model_dir)
    v3 = "cosyvoice3" in a.model_dir.lower()
    ptext = (V3_PREFIX + a.prompt_text) if v3 and "<|endofprompt|>" not in a.prompt_text else a.prompt_text

    def synth(text):
        parts = [j["tts_speech"].squeeze(0).float().cpu() for j in
                 cv.inference_zero_shot(text, ptext, a.prompt_wav, stream=False)]
        wav = torch.cat(parts) if parts else torch.zeros(0)
        return AF.resample(wav.unsqueeze(0), cv.sample_rate, 16000).squeeze(0).numpy().astype(np.float32)

    synth("Hello.")                                   # warm-up
    say("READY", {"load_s": round(time.perf_counter() - t, 1),
                  "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"})
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            t0 = time.perf_counter()
            wav = synth(req["text"])
            sf.write(req["out"], wav, 16000)
            say("DONE", {"ms": round((time.perf_counter() - t0) * 1000), "sec": round(len(wav) / 16000, 2)})
        except Exception as e:                        # keep serving; the parent decides what to do
            say("ERR", {"error": repr(e)[:300]})


if __name__ == "__main__":
    main()
