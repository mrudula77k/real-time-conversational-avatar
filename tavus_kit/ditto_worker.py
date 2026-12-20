"""Ditto streaming worker. Runs INSIDE Ditto's own Python 3.10 env (see ditto_env.sh), with cwd = the
ditto-talkinghead repo, started by ditto_face.DittoFace. It never imports our kit, so the two envs stay apart.

Protocol on stdin/stdout (binary): 1 byte type + 4 byte little-endian length + payload.
  client -> worker  S start (json: emo, ctrl...)   A audio (float32, 16 kHz)   E end of utterance
                    X abort (barge-in)               Q quit
                    C head gesture now (json: pitch_deg, yaw_deg, frames) -> a nod / glance while listening
  worker -> client  R ready (json: h, w)   F frame (raw BGR, h*w*3)   D utterance done (json)   L log (json)
Anything Ditto prints goes to stderr, so stdout carries only the protocol.

Streaming uses Ditto's own online mode (stream_pipeline_online.StreamSDK): HuBERT runs on 200 ms steps
(chunksize 3,5,2 = 3 frames left context, 5 new, 2 look-ahead) and the motion diffusion emits
`valid` = 80 - overlap new frames per pass. overlap must be >= 40 so no frames are dropped.
"""
import argparse
import copy
import json
import os
import struct
import sys
import threading
import time
import traceback

import numpy as np

PROTO_OUT = os.fdopen(os.dup(1), "wb", buffering=0)   # keep the real stdout for the protocol ...
os.dup2(2, 1)                                          # ... and send every print (incl. C code) to stderr
sys.stdout = sys.stderr
PROTO_IN = sys.stdin.buffer
LOCK = threading.Lock()

CHUNK = (3, 5, 2)
SPLIT = int(sum(CHUNK) * 0.04 * 16000) + 80   # 6480 samples per HuBERT call
STEP = CHUNK[1] * 640                         # 3200 samples = 5 frames = 200 ms
PAD0 = CHUNK[0] * 640                         # left padding Ditto's inference.py adds


def send(t, payload=b""):
    with LOCK:
        PROTO_OUT.write(t + struct.pack("<I", len(payload)) + payload)


def send_json(t, obj):
    send(t, json.dumps(obj).encode())


def read_exact(n):
    buf = b""
    while len(buf) < n:
        chunk = PROTO_IN.read(n - len(buf))
        if not chunk:
            raise EOFError
        buf += chunk
    return buf


def recv():
    head = read_exact(5)
    t, n = head[:1], struct.unpack("<I", head[1:])[0]
    return t, (read_exact(n) if n else b"")


class Emitter:
    """Replaces Ditto's video writer: every finished frame goes straight to the client."""

    def __init__(self):
        self.n, self.limit, self.t_first = 0, None, None

    def __call__(self, img, fmt="rgb"):
        if self.limit is not None and self.n >= self.limit:
            return                                       # padding frames past the end of the audio
        bgr = np.ascontiguousarray(img[..., ::-1] if fmt == "rgb" else img)
        if self.t_first is None:
            self.t_first = time.perf_counter()
        send(b"F", bgr.tobytes())
        self.n += 1

    def close(self):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--cfg_pkl", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--tmp", default="/tmp/ditto_worker")
    ap.add_argument("--steps", type=int, default=None, help="diffusion sampling steps (None = Ditto default)")
    ap.add_argument("--overlap", type=int, default=70, help="valid frames per pass = 80 - overlap")
    a = ap.parse_args()
    assert a.overlap >= 40, "overlap < 40 drops the first frames in online mode"
    os.makedirs(a.tmp, exist_ok=True)

    sys.path.insert(0, os.getcwd())                  # cwd = the ditto-talkinghead repo (set by DittoFace)
    from stream_pipeline_online import StreamSDK
    sdk = StreamSDK(a.cfg_pkl, a.data_root)

    # register the photo once (face detection, appearance features), reuse it for every utterance
    reg, cache = sdk.avatar_registrar, {}

    def cached_registrar(source_path, **kw):
        key = (source_path, tuple(sorted(kw.items())))
        if key not in cache:
            cache[key] = reg(source_path, **kw)
        return copy.deepcopy(cache[key])
    sdk.avatar_registrar = cached_registrar

    base_kw = dict(online_mode=True, overlap_v2=a.overlap)
    if a.steps:
        base_kw["sampling_timesteps"] = a.steps

    state = dict(active=False)

    def start(opts):
        kw = dict(base_kw)
        kw.update({k: v for k, v in opts.items() if k in ("emo", "overall_ctrl_info", "smo_k_d", "drive_eye")})
        sdk.setup(a.source, os.path.join(a.tmp, "unused.mp4"), **kw)
        try:
            sdk.writer.close()                          # we never write a file
        except Exception:
            pass
        em = Emitter()
        sdk.writer = em
        state.update(active=True, em=em, uid=opts.get("uid"), buf=np.zeros(PAD0, np.float32), pos=0, samples=0,
                     t_start=time.perf_counter(), emo=kw.get("emo"))

    def feed(final=False):
        buf, pos = state["buf"], state["pos"]
        while len(buf) - pos >= SPLIT or (final and pos < len(buf)):
            ch = buf[pos:pos + SPLIT]
            if len(ch) < SPLIT:
                ch = np.pad(ch, (0, SPLIT - len(ch)))
            sdk.run_chunk(ch, CHUNK)
            pos += STEP
        state["buf"], state["pos"] = buf[pos:], 0       # keep only what the next window still needs

    def finish(aborted=False):
        err = None
        if aborted or sdk.stop_event.is_set():           # barge-in, or a pipeline thread already failed
            # stop every pipeline thread at its next check (<= 1 s); do not call close(), whose final
            # queue.put could block on a full queue once the threads are gone
            sdk.stop_event.set()
            for th in sdk.thread_list:
                th.join()
            if sdk.worker_exception is not None:
                err = repr(sdk.worker_exception)
        else:
            try:
                sdk.close()
            except Exception as e:                       # a worker thread failed
                err = repr(e)
                traceback.print_exc()
        em = state["em"]
        state["active"] = False
        send_json(b"D", dict(uid=state.get("uid"), frames=em.n, aborted=aborted, error=err, emo=state.get("emo"),
                             first_frame_s=(em.t_first - state["t_start"]) if em.t_first else None,
                             wall_s=time.perf_counter() - state["t_start"]))

    def gesture(g):
        # Per-frame head offsets in degrees (Ditto's ctrl_motion: delta_pitch / delta_yaw), on a half-sine
        # so the head returns to where the audio-driven motion puts it. Frame index = audio fed so far:
        # Ditto has not generated those frames yet (it lags the audio), so the gesture is never too late.
        n = int(g.get("frames", 15))
        start = state["samples"] // 640 + int(g.get("delay_frames", 0))
        for i in range(n):
            w = float(np.sin(np.pi * (i + 1) / (n + 1)))
            c = dict(sdk.ctrl_info.get(start + i, {}))
            for key, val in (("delta_pitch", g.get("pitch_deg", 0.0)), ("delta_yaw", g.get("yaw_deg", 0.0))):
                if val:
                    c[key] = c.get(key, 0.0) + val * w
            sdk.ctrl_info[start + i] = c

    # frame size: register once now so the client knows h, w before the first utterance
    info = cached_registrar(a.source, max_dim=1920, n_frames=-1, crop_scale=2.3, crop_vx_ratio=0,
                            crop_vy_ratio=-0.125, crop_flag_do_rot=True)
    h, w = info["img_rgb_lst"][0].shape[:2]
    send_json(b"R", dict(h=h, w=w, overlap=a.overlap, steps=a.steps))

    while True:
        try:
            t, p = recv()
        except EOFError:
            break
        try:
            if t == b"S":
                if state["active"]:
                    finish(aborted=True)
                start(json.loads(p or b"{}"))
            elif t == b"A" and state["active"]:
                x = np.frombuffer(p, np.float32)
                state["samples"] += len(x)
                state["buf"] = np.concatenate([state["buf"], x])
                feed()
            elif t == b"E" and state["active"]:
                state["em"].limit = int(np.ceil(state["samples"] / 640))   # one frame per 40 ms of audio
                feed(final=True)
                finish()
            elif t == b"C" and state["active"]:
                gesture(json.loads(p))
            elif t == b"X":
                if state["active"]:
                    finish(aborted=True)
                else:
                    send_json(b"D", dict(uid=None, frames=0, aborted=True, error=None))
            elif t == b"Q":
                break
        except Exception as e:
            traceback.print_exc()
            send_json(b"L", dict(error=repr(e)))
            if state["active"]:
                try:
                    finish(aborted=True)
                except Exception:
                    state["active"] = False
                    send_json(b"D", dict(uid=state.get("uid"), frames=0, aborted=True, error=repr(e)))


if __name__ == "__main__":
    main()
