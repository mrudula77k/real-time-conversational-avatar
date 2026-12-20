"""Ditto as the live face (Phoenix replacement): a drop-in for stream.StreamingAvatar + common.Avatar.

  * DittoFace            starts ditto_worker.py in Ditto's own Python 3.10 env (ditto_env.sh) and talks to it
                         over pipes: audio in, BGR frames out. Our kit (Python 3.13) never imports Ditto.
  * DittoStreamingAvatar same push / reset / interrupt API as StreamingAvatar, plus poll() and finish_iter()
                         because Ditto renders in background threads (frames arrive between pushes).
  * DittoIdle            same idle_frame() / len() API as Avatar: a few seconds of Ditto driven by silence
                         (blinks, small head motion), played as a ping-pong loop. That is the idle/listening face.
  * Listener             Emma-style visible listening: while YOU talk, Ditto runs live on silence (mouth closed,
                         face alive) and nods at your pauses; its emotion mirrors your camera state.
  * pick_emotion         perception -> expression: camera cues (MediaPipe smile) + the reply text choose Ditto's
                         emotion condition for the next utterance (8 classes, see EMO).

Prepare a selfie (square crop around the face, 512 px) without loading any model:
  python tavus_kit/ditto_face.py --prep face.jpg source_face.png --size 512
"""
import argparse
import json
import os
import queue
import struct
import subprocess
import sys
import threading
import time

import numpy as np

KIT = os.path.dirname(os.path.abspath(__file__))
SR, FPS = 16000, 25
# order from the comment in Ditto's core/atomic_components/condition_handler.py
EMO = dict(angry=0, disgust=1, fear=2, happy=3, neutral=4, sad=5, surprise=6, contempt=7)


# ------------------------------------------------------------------ selfie prep (OpenCV only)
def prep_source(src, dst, size=512, scale=2.6):
    """Square crop centred on the face (scale x face width), resized to size x size, saved as PNG.
    Ditto pastes its render back into this image, so its size is the output video size."""
    import cv2
    img = cv2.imread(src)                       # applies the phone's EXIF rotation
    assert img is not None, f"cannot read {src}"
    h, w = img.shape[:2]
    faces = []
    if hasattr(cv2, "CascadeClassifier"):        # OpenCV 4 (Kaggle/Colab); OpenCV 5 dropped Haar cascades
        det = cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml"))
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = list(det.detectMultiScale(g, 1.1, 5, minSize=(max(40, min(h, w) // 10),) * 2))
    if not len(faces):
        try:                                     # fallback: face_alignment (installed by setup_colab.sh)
            import face_alignment
            lt = getattr(face_alignment.LandmarksType, "TWO_D", None) or face_alignment.LandmarksType._2D
            fa = face_alignment.FaceAlignment(lt, device="cpu", flip_input=False)
            lms = fa.get_landmarks_from_image(img[:, :, ::-1].copy()) or []
            if lms:
                p = max(lms, key=lambda q: np.ptp(q[:, 0]))
                x0_, y0_ = p.min(0); x1_, y1_ = p.max(0)
                faces = [(int(x0_), int(y0_), int(x1_ - x0_), int(y1_ - y0_))]
        except ImportError:
            pass
    if len(faces):
        x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])
        cx, cy, side = x + fw / 2, y + fh / 2 - 0.05 * fh, scale * max(fw, fh)
    else:
        print("WARNING: no face found by OpenCV, using a centre crop")
        cx, cy, side = w / 2, h / 2, min(h, w)
    side = int(min(side, min(h, w)))              # stay inside the photo (no smeared padding)
    x0 = int(np.clip(round(cx - side / 2), 0, w - side))
    y0 = int(np.clip(round(cy - side / 2), 0, h - side))
    pad = max(0, -x0, -y0, x0 + side - w, y0 + side - h)
    if pad:
        img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        x0, y0 = x0 + pad, y0 + pad
    crop = cv2.resize(img[y0:y0 + side, x0:x0 + side], (size, size), interpolation=cv2.INTER_AREA)
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    cv2.imwrite(dst, crop)
    print(json.dumps(dict(source=src, out=dst, size=size, face_found=bool(len(faces)), crop_side_px=side)))
    return dst


# ------------------------------------------------------------------ perception -> expression
def pick_emotion(cue_line=None, text=""):
    """Ditto emotion for the next utterance. Simple, explainable rules (logged with every turn):
    the user's camera state (MediaPipe smile, summarised in cue_line) and the words of the reply."""
    t = (text or "").lower()
    cue = (cue_line or "").lower()
    if any(k in t for k in ("sorry", "unfortunately", "sad to", "condolence", "that's hard", "difficult time")):
        return [EMO["sad"], EMO["neutral"]], "sympathetic (reply wording)"
    if any(k in t for k in ("wow", "really?", "no way", "amazing!", "incredible")):
        return [EMO["surprise"], EMO["happy"]], "surprised (reply wording)"
    if "smiling" in cue:
        return EMO["happy"], "happy (you are smiling on camera)"
    if "!" in t or any(k in t for k in ("great", "glad", "nice", "love", "hello", "hi ", "congrat", "awesome")):
        return [EMO["happy"], EMO["neutral"]], "warm (reply wording)"
    return EMO["neutral"], "neutral"


# ------------------------------------------------------------------ worker process
def ditto_env(work, mode="pytorch"):
    """Build (first time) or reuse Ditto's env; returns its DITTO_* paths."""
    out = subprocess.run(["bash", os.path.join(KIT, "ditto_env.sh")], env={**os.environ, "WORK": work, "MODE": mode},
                         check=True, stdout=subprocess.PIPE, text=True).stdout
    return dict(line.split("=", 1) for line in out.splitlines() if line.startswith("DITTO_"))


class DittoFace:
    def __init__(self, source_png, work, gpu=None, steps=None, overlap=70, mode="pytorch", timeout=1200):
        e = ditto_env(work, mode)
        self.log_path = os.path.join(work, "ditto", "worker.log")
        cmd = [e["DITTO_PY"], os.path.join(KIT, "ditto_worker.py"), "--data_root", e["DITTO_ROOT"],
               "--cfg_pkl", e["DITTO_CFG"], "--source", os.path.abspath(source_png),
               "--tmp", os.path.join(work, "ditto", "tmp"), "--overlap", str(overlap)]
        if steps:
            cmd += ["--steps", str(steps)]
        env = dict(os.environ, MPLBACKEND="Agg")   # notebook's inline backend does not exist in Ditto's venv
        if gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        self.p = subprocess.Popen(cmd, cwd=e["DITTO_REPO"], env=env, stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=open(self.log_path, "ab"))
        self.q = queue.Queue()
        self.lock = threading.Lock()
        threading.Thread(target=self._reader, daemon=True).start()
        t, p, _ = self._get(timeout, b"R")
        self.info = json.loads(p)
        self.h, self.w = self.info["h"], self.info["w"]
        self.uid = 0

    def _reader(self):
        out = self.p.stdout
        try:
            while True:
                head = out.read(5)
                if len(head) < 5:
                    break
                n = struct.unpack("<I", head[1:])[0]
                payload = out.read(n) if n else b""
                self.q.put((head[:1], payload, time.perf_counter()))
        finally:
            self.q.put((b"!", b"", time.perf_counter()))     # worker exited

    def _get(self, timeout, want=None):
        t_end = time.time() + timeout
        while True:
            try:
                t, p, tr = self.q.get(timeout=max(0.01, t_end - time.time()))
            except queue.Empty:
                raise TimeoutError(f"Ditto worker silent for {timeout}s, see {self.log_path}")
            if t == b"!":
                raise RuntimeError(f"Ditto worker exited, see {self.log_path}:\n" + self.tail())
            if t == b"L":
                print("ditto worker:", p.decode(errors="replace"), file=sys.stderr)
                continue
            if want is None or t == want:
                return t, p, tr

    def tail(self, n=30):
        try:
            return "".join(open(self.log_path, errors="replace").readlines()[-n:])
        except OSError:
            return ""

    def send(self, t, payload=b""):
        with self.lock:
            self.p.stdin.write(t + struct.pack("<I", len(payload)) + payload)
            self.p.stdin.flush()

    def frame(self, payload):
        return np.frombuffer(payload, np.uint8).reshape(self.h, self.w, 3).copy()

    def close(self):
        try:
            self.send(b"Q")
            self.p.wait(timeout=10)
        except Exception:
            self.p.kill()


# ------------------------------------------------------------------ streaming API used by the kit
class DittoStreamingAvatar:
    """Drop-in for stream.StreamingAvatar. One utterance = start .. end; interrupt() aborts it."""

    def __init__(self, face, size=None):
        self.f, self.size = face, size
        self.next_emo, self.emo_reason = EMO["neutral"], "neutral"
        self.active, self.last = False, {}
        self.t_first_frame = None

    def set_emotion(self, emo, reason=""):
        self.next_emo, self.emo_reason = emo, reason

    def _fit(self, fr):
        if self.size and fr.shape[:2] != (self.size, self.size):
            import cv2
            fr = cv2.resize(fr, (self.size, self.size), interpolation=cv2.INTER_AREA)
        return fr

    def _start(self):
        self.f.uid += 1
        self.uid = self.f.uid
        self.f.send(b"S", json.dumps(dict(emo=self.next_emo, uid=self.uid)).encode())
        self.active, self.t_first_frame, self.t_start = True, None, time.perf_counter()

    def _handle(self, item, out):
        t, p, tr = item
        if t == b"F" and self.active:
            out.append(self._fit(self.f.frame(p)))
            if self.t_first_frame is None:
                self.t_first_frame = tr
        elif t == b"D":
            d = json.loads(p)
            if self.active and d.get("uid") == self.uid:     # done for the current utterance (ignore stale)
                self.active = False
                self.last = dict(d, emo_reason=self.emo_reason)
                return True
        elif t == b"!":
            raise RuntimeError(f"Ditto worker exited, see {self.f.log_path}:\n" + self.f.tail())
        return False

    def poll(self):
        """Frames finished since the last call (never blocks)."""
        out = []
        while True:
            try:
                item = self.f.q.get_nowait()
            except queue.Empty:
                return out
            self._handle(item, out)

    def push(self, chunk, final=False):
        if not self.active:
            self._start()
        if len(chunk):
            self.f.send(b"A", np.ascontiguousarray(chunk, np.float32).tobytes())
        if not final:
            return self.poll()
        out = []
        for frs in self.finish_iter(already_ended=False):
            out += frs
        return out

    def finish_iter(self, already_ended=False, timeout=300):
        """End the utterance and yield frame lists as they arrive (for live streaming of the tail)."""
        if not self.active:
            return
        if not already_ended:
            self.f.send(b"E")
        t_end = time.time() + timeout
        while self.active:
            try:
                item = self.f.q.get(timeout=max(0.01, t_end - time.time()))
            except queue.Empty:
                raise TimeoutError(f"Ditto worker did not finish in {timeout}s, see {self.f.log_path}")
            out = []
            done = self._handle(item, out)
            if out:
                yield out
            if done:
                return

    def gesture(self, pitch_deg=0.0, yaw_deg=0.0, frames=15):
        """Head gesture starting at the current audio position (nod: pitch, glance: yaw), live."""
        if self.active:
            self.f.send(b"C", json.dumps(dict(pitch_deg=pitch_deg, yaw_deg=yaw_deg, frames=frames)).encode())

    def reset(self):
        """Barge-in / new turn: abort the running utterance and drop its remaining frames."""
        if not self.active:
            return
        self.f.send(b"X")
        t_end = time.time() + 30
        while self.active and time.time() < t_end:
            try:
                self._handle(self.f.q.get(timeout=0.5), [])
            except queue.Empty:
                pass
        self.active = False

    interrupt = reset


class Listener:
    """Visible listening (the Nuance Labs Emma bar): the avatar's face stays live while the user talks.
    feed() takes the USER's audio as it arrives; the avatar is driven by the same length of silence, so its
    mouth stays closed, and it nods when the user pauses after speaking. Pauses come from a streaming
    energy detector (20 ms frames, threshold adapted to the room noise), so no extra model is needed.
    NOD_DEG sign: positive pitch should tilt the head down in LivePortrait's convention; NOT verified yet:
    check the first render and flip --nod_deg if the head goes up."""

    def __init__(self, sa, nod_deg=5.0, nod_frames=14, min_speech_s=0.8, pause_s=0.25, gap_s=2.0):
        self.sa, self.nod_deg, self.nod_frames = sa, nod_deg, nod_frames
        self.min_speech, self.pause, self.gap = min_speech_s, pause_s, gap_s
        self.events = []

    def start(self, emo=None, reason="listening"):
        if emo is not None:
            self.sa.set_emotion(emo, reason)
        self.sa.reset()
        self.sa.push(np.zeros(0, np.float32))            # opens a live utterance
        self.t = 0.0                                       # seconds of user audio seen
        self.speech_run = self.sil_run = 0.0
        self.last_nod = -1e9
        self.noise, self.nodded = None, False
        self.events = []

    def _detect(self, chunk):
        hop = SR // 50                                     # 20 ms frames
        for k in range(0, len(chunk) - hop + 1, hop):
            rms = float(np.sqrt(np.mean(chunk[k:k + hop] ** 2)) + 1e-8)
            if self.noise is None or rms < self.noise:
                self.noise = rms if self.noise is None else max(self.noise * 0.95, rms)   # quiet: follow down fast
            else:
                self.noise *= 1.002                                                      # loud: creep up slowly
            speaking = rms > max(3.0 * self.noise, 0.01)
            self.t += 0.02
            if speaking:
                # a short gap (< pause) still counts as the same stretch of speech
                self.speech_run = self.speech_run + self.sil_run + 0.02 if self.sil_run < self.pause else 0.02
                self.sil_run, self.nodded = 0.0, False
            else:
                self.sil_run += 0.02
                if (not self.nodded and self.sil_run >= self.pause and self.speech_run >= self.min_speech
                        and self.t - self.last_nod >= self.gap):
                    self.sa.gesture(pitch_deg=self.nod_deg, frames=self.nod_frames)
                    self.events.append(dict(t=round(self.t, 2), kind="nod"))
                    self.last_nod, self.nodded = self.t, True

    def feed(self, user_chunk):
        """User audio in (16 kHz float32) -> avatar listening frames ready so far."""
        user_chunk = np.asarray(user_chunk, np.float32)
        self._detect(user_chunk)
        return self.sa.push(np.zeros(len(user_chunk), np.float32))

    def finish(self):
        """User's turn is over: render the remaining listening frames (offline demo / measured runs)."""
        return self.sa.push(np.zeros(0, np.float32), final=True)

    def cut(self):
        """User's turn is over in a LIVE call: stop listening immediately so the reply can start."""
        out = self.sa.poll()
        self.sa.reset()
        return out


class DittoIdle:
    """Drop-in for common.Avatar's idle use: Ditto driven by silence, as a seamless ping-pong loop."""

    def __init__(self, frames):
        assert frames, "Ditto produced no idle frames"
        self.frames = frames
        self.order = list(range(len(frames))) + list(range(len(frames) - 2, 0, -1))
        self.k = 0

    def __len__(self):
        return len(self.order)

    def idle_frame(self):
        fr = self.frames[self.order[self.k % len(self.order)]]
        self.k += 1
        return fr


def make_ditto(face_img, work, size=512, gpu=None, steps=None, overlap=70, idle_sec=6.0, mode="pytorch"):
    """Selfie -> (streaming avatar, idle loop). Builds Ditto's env on first use (~10-15 min)."""
    src = prep_source(face_img, os.path.join(work, "ditto", "source_face.png"), size=size)
    face = DittoFace(src, work, gpu=gpu, steps=steps, overlap=overlap, mode=mode)
    sa = DittoStreamingAvatar(face, size=size)
    sa.push(np.zeros(SR, np.float32), final=True)          # warm-up (CUDA kernels, first registration)
    idle = DittoIdle(sa.push(np.zeros(int(idle_sec * SR), np.float32), final=True))
    return sa, idle


def add_face_args(ap):
    """The same switch for stream.py, loop_demo.py and live_app.py."""
    ap.add_argument("--face", choices=["musetalk", "ditto"], default="musetalk",
                    help="musetalk = your video + LoRA (mouth only); ditto = whole head from a selfie")
    ap.add_argument("--face_img", default=None, help="camera-facing selfie for --face ditto")
    ap.add_argument("--ditto_gpu", default=None, help="GPU index for Ditto's worker (e.g. 1 on a 2x T4)")
    # defaults from the 18 Dec T4 test: overlap 40 + 10 steps = 5.77 fps vs 2.71 at 70/default, and looked better
    ap.add_argument("--ditto_steps", type=int, default=10, help="motion diffusion steps (fewer = faster)")
    ap.add_argument("--ditto_overlap", type=int, default=40, help="80 - overlap = frames per motion pass (>=40)")
    ap.add_argument("--ditto_weights", default=None, help="fine-tuned motion model (.pt from ditto_finetune.py)")


def build_face_from_args(a, work, size):
    assert a.face_img, "--face ditto needs --face_img (a camera-facing selfie)"
    if getattr(a, "ditto_weights", None):
        os.environ["DITTO_WEIGHTS"] = os.path.abspath(a.ditto_weights)   # read by ditto_env.sh
    return make_ditto(os.path.abspath(a.face_img), work, size=size, gpu=a.ditto_gpu,
                      steps=a.ditto_steps, overlap=a.ditto_overlap)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", nargs=2, metavar=("IN", "OUT"), required=True)
    ap.add_argument("--size", type=int, default=512)
    a = ap.parse_args()
    prep_source(a.prep[0], a.prep[1], a.size)
