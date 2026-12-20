"""Speak the avatar's replies in MY voice (CosyVoice zero-shot clone) instead of Kokoro's stock voice.

Turned on by environment variables, so loop_demo.py and live_app.py need no new flags:
  VOICE=me                  use my cloned voice (anything else: Kokoro af_heart, as before)
  VOICE_PY, VOICE_REPO, VOICE_MODEL_DIR   printed by voice_env.sh
  VOICE_PROMPT_WAV          ~10-15 s of me speaking, 16 kHz mono (cut from me.mp4)
  VOICE_PROMPT_TEXT         the exact words in VOICE_PROMPT_WAV
  VOICE_GPU                 which GPU the worker uses (default 1, next to the vision model; the face is on 0)
Measured on a T4 (20 Dec 2026, Fun-CosyVoice3-0.5B-2512): an 8.3 s sentence took 10.7 s (RTF 1.3), so the
first clause of every reply waits several seconds longer than with Kokoro (~0.4 s).
"""
import json
import os
import subprocess
import tempfile
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def wanted():
    return os.environ.get("VOICE", "").lower() == "me"


class VoiceClone:
    def __init__(self, timeout=600):
        e = os.environ
        missing = [k for k in ("VOICE_PY", "VOICE_REPO", "VOICE_MODEL_DIR", "VOICE_PROMPT_WAV", "VOICE_PROMPT_TEXT") if not e.get(k)]
        if missing:
            raise RuntimeError(f"VOICE=me needs {missing} (see voice_clone.py)")
        env = dict(e, CUDA_VISIBLE_DEVICES=e.get("VOICE_GPU", "1"), PYTHONUNBUFFERED="1")
        env.pop("MPLBACKEND", None)
        self.tmp = tempfile.mkdtemp()
        self.log = os.path.join(self.tmp, "voice_worker.log")
        self.p = subprocess.Popen([e["VOICE_PY"], os.path.join(HERE, "voice_worker.py"), "--repo", e["VOICE_REPO"],
                                   "--model_dir", e["VOICE_MODEL_DIR"], "--prompt_wav", e["VOICE_PROMPT_WAV"],
                                   "--prompt_text", e["VOICE_PROMPT_TEXT"]],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(self.log, "w"),
                                  text=True, bufsize=1, env=env)
        self.n = 0
        self.lock = threading.Lock()
        tag, info = self._read(timeout)
        if tag != "READY":
            raise RuntimeError(f"voice worker did not start: {tag} {info}\n" + open(self.log).read()[-2000:])
        print("VOICE: my cloned voice ready", info, flush=True)

    def _read(self, timeout):
        t_end = time.time() + timeout
        while time.time() < t_end:
            line = self.p.stdout.readline()
            if not line:
                if self.p.poll() is not None:
                    return "EXIT", {"code": self.p.returncode}
                continue
            if line.startswith("@@"):
                tag, _, js = line[2:].partition(" ")
                return tag, json.loads(js or "{}")
        return "TIMEOUT", {}

    def speak(self, text):
        """text -> 16 kHz mono float32, in my voice."""
        import soundfile as sf
        with self.lock:
            self.n += 1
            out = os.path.join(self.tmp, f"r{self.n:04d}.wav")
            self.p.stdin.write(json.dumps({"text": text, "out": out}) + "\n")
            self.p.stdin.flush()
            tag, info = self._read(300)
        if tag != "DONE":
            raise RuntimeError(f"voice worker: {tag} {info}")
        wav, _ = sf.read(out, dtype="float32")
        os.remove(out)
        return wav

    def close(self):
        try:
            self.p.stdin.close(); self.p.wait(timeout=10)
        except Exception:
            self.p.kill()
