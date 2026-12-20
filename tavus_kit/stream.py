"""Requirements 3 + 5: streaming mode (audio chunks <= 500 ms in, frames out progressively),
idle state, and interruption (barge-in).

  python tavus_kit/stream.py --data /content/work/data --audio /content/my30s.wav \
      --chunk_ms 500 --out /content/work/out/stream_after.mp4 --lora /content/work/lora/step3000 \
      --idle_before 2 --idle_after 3 --interrupt_at 0

How it works
  * A producer thread delivers audio in chunk_ms pieces at real-time pace (like a mic/TTS stream).
  * StreamingAvatar.push(chunk) keeps the utterance audio, re-encodes a sliding window with Whisper,
    and renders every frame whose audio context is complete (MuseTalk looks ~3 frames = 120 ms ahead).
  * With no speech it emits idle frames: your own silent video loop (ping-pong), no GPU needed.
    Talking frames use the same loop index, so idle -> talk -> idle has no jump.
  * interrupt() drops queued audio and returns to idle at the next frame.

Reports (written next to --out as .json):
  ttff_after_first_chunk_ms  first chunk arrives -> first talking frame ready
  ttff_from_speech_start_ms  speech starts -> first talking frame (adds the chunk length itself)
  sustained_fps              talking frames / wall time between first and last talking frame
  throughput_fps             frames rendered per second of GPU work (upper bound on FPS)
  max_lag_ms                 worst delay of a frame behind its real-time deadline
"""
import argparse
import json
import os
import queue
import threading
import time

import numpy as np
import torch

import common as C
from ditto_face import add_face_args, build_face_from_args

LOOKAHEAD_FRAMES = 3   # Whisper window for frame t reaches ~t+2.5 frames
CONTEXT_FRAMES = 25    # 1 s of left context re-encoded with each chunk
MAX_WINDOW_SEC = 20


class StreamingAvatar:
    def __init__(self, models, avatar, first_batch=2, batch=16):
        self.m, self.av = models, avatar
        self.first_batch, self.batch = first_batch, batch
        self.reset()

    def reset(self):
        self.buf = np.zeros(0, np.float32)
        self.buf_start_frame = 0     # global frame index of buf[0]
        self.next_frame = 0          # next utterance frame to render
        self.started = False

    def interrupt(self):
        self.reset()

    def push(self, chunk, final=False):
        """Add audio (16 kHz float32). Returns list of rendered BGR frames (possibly empty)."""
        self.buf = np.concatenate([self.buf, chunk.astype(np.float32)])
        total_frames = self.buf_start_frame + len(self.buf) // C.SAMPLES_PER_FRAME
        ready = total_frames if final else total_frames - LOOKAHEAD_FRAMES
        if ready <= self.next_frame:
            return []
        # sliding window: CONTEXT_FRAMES of already-rendered audio + everything new
        ws_frame = max(self.buf_start_frame, self.next_frame - CONTEXT_FRAMES)
        off = (ws_frame - self.buf_start_frame) * C.SAMPLES_PER_FRAME
        window = self.buf[off:]
        prompts = C.audio_prompts(self.m, window)
        local = list(range(self.next_frame - ws_frame, ready - ws_frame))
        local = [k for k in local if k < len(prompts)]
        out = []
        while local:
            bsz = self.first_batch if not self.started else self.batch
            take, local = local[:bsz], local[bsz:]
            ids = self.av.next_indices(len(take))
            faces = C.render_faces(self.m, prompts[take], torch.cat([self.av.latents[i] for i in ids], 0))
            out += [C.compose(self.av, i, f) for i, f in zip(ids, faces)]
            self.started = True
        self.next_frame += len(out)
        # trim buffer so Whisper never sees more than MAX_WINDOW_SEC
        keep_from = max(0, self.next_frame - CONTEXT_FRAMES - self.buf_start_frame)
        max_keep = MAX_WINDOW_SEC * C.FPS
        if len(self.buf) // C.SAMPLES_PER_FRAME > max_keep:
            keep_from = max(keep_from, len(self.buf) // C.SAMPLES_PER_FRAME - max_keep)
        if keep_from > 0:
            self.buf = self.buf[keep_from * C.SAMPLES_PER_FRAME:]
            self.buf_start_frame += keep_from
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--audio", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lora", default=None)
    ap.add_argument("--chunk_ms", type=int, default=500)
    ap.add_argument("--first_batch", type=int, default=2)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--idle_before", type=float, default=2.0)
    ap.add_argument("--idle_after", type=float, default=3.0)
    ap.add_argument("--interrupt_at", type=float, default=0.0, help="seconds into speech to barge in (0 = off)")
    ap.add_argument("--no_pace", action="store_true", help="feed audio as fast as possible (throughput test)")
    add_face_args(ap)
    a = ap.parse_args()
    assert a.chunk_ms <= 500, "requirement: chunks of 500 ms or less"
    out = os.path.abspath(a.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    data, wav_path = os.path.abspath(a.data), os.path.abspath(a.audio)

    meta, boxes = C.load_data(data)
    if a.face == "ditto":       # whole head from a selfie; Ditto renders in its own process (warm-up inside)
        sa, avatar = build_face_from_args(a, os.path.dirname(data), meta["size"])
    else:
        models = C.Models(lora_path=os.path.abspath(a.lora) if a.lora else None)
        ids = list(range(*meta["idle"]))
        avatar = C.Avatar.build(models, C.read_frames(data, ids), boxes[ids], cache=os.path.join(data, "avatar_idle.pt"))
    wav = C.load_wav16k(wav_path)
    if a.interrupt_at > 0:
        wav_used = wav[: int(a.interrupt_at * C.SR)]
    else:
        wav_used = wav
    if a.face != "ditto":
        sa = StreamingAvatar(models, avatar, a.first_batch, a.batch)
        # warm-up (CUDA kernels, cuDNN autotune) so TTFF measures steady state
        sa.push(np.zeros(C.SR, np.float32), final=True)
        sa.reset()
        torch.cuda.synchronize()

    vw = C.VideoWriter(out, (meta["size"], meta["size"]))
    timeline_audio = [np.zeros(int(a.idle_before * C.SR), np.float32)]
    for _ in range(int(a.idle_before * C.FPS)):          # idle before speech
        vw.write(avatar.idle_frame())

    # producer: real-time paced chunks
    q = queue.Queue()
    step = int(C.SR * a.chunk_ms / 1000)

    def producer():
        t0 = time.perf_counter()
        for k, s in enumerate(range(0, len(wav_used), step)):
            if not a.no_pace:
                time.sleep(max(0.0, t0 + k * a.chunk_ms / 1000 - time.perf_counter()))
            q.put((time.perf_counter(), wav_used[s:s + step], s + step >= len(wav_used)))
        q.put(None)

    th = threading.Thread(target=producer, daemon=True)
    stats = dict(chunk_arrivals=[], frame_times=[], render_sec=0.0)
    th.start()
    t_first_chunk = None
    polling = hasattr(sa, "poll")   # Ditto renders in the background: collect frames between chunks too

    def take(frames):
        now = time.perf_counter() - t_first_chunk
        for fr in frames:
            vw.write(fr)
            stats["frame_times"].append(now)

    while True:
        try:
            item = q.get(timeout=0.005 if (polling and t_first_chunk is not None) else None)
        except queue.Empty:
            take(sa.poll())
            continue
        if item is None:
            break
        t_arr, chunk, final = item
        if t_first_chunk is None:
            t_first_chunk = t_arr
        stats["chunk_arrivals"].append(t_arr - t_first_chunk)
        t = time.perf_counter()
        if polling and final:
            sa.push(chunk, final=False)
            for frs in sa.finish_iter():
                take(frs)
            frames = []
        else:
            frames = sa.push(chunk, final=final)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        stats["render_sec"] += time.perf_counter() - t
        take(frames)
    th.join()
    if a.interrupt_at > 0:
        sa.interrupt()  # barge-in: drop everything, back to idle immediately
    timeline_audio.append(wav_used[: len(stats["frame_times"]) * C.SAMPLES_PER_FRAME])
    for _ in range(int(a.idle_after * C.FPS)):           # idle after speech / after interruption
        vw.write(avatar.idle_frame())
    timeline_audio.append(np.zeros(int(a.idle_after * C.SR), np.float32))
    tmp_wav = out + ".timeline.wav"
    C.write_wav(tmp_wav, np.concatenate(timeline_audio))
    vw.close(audio_wav=tmp_wav)
    os.remove(tmp_wav)

    ft = np.array(stats["frame_times"])
    n = len(ft)
    chunk_s = a.chunk_ms / 1000
    deadlines = chunk_s + np.arange(n) / C.FPS  # frame k is due once its audio exists, at 25 fps
    res = dict(
        out=out, face=a.face, lora=a.lora if a.face == "musetalk" else None,
        ditto=dict(face_img=a.face_img, steps=a.ditto_steps, overlap=a.ditto_overlap,
                   worker=getattr(sa, "last", None)) if a.face == "ditto" else None,
        chunk_ms=a.chunk_ms, paced=not a.no_pace, talking_frames=int(n),
        speech_sec=round(len(wav_used) / C.SR, 2),
        ttff_after_first_chunk_ms=round(float(ft[0]) * 1000, 1) if n else None,
        ttff_from_speech_start_ms=round((float(ft[0]) + chunk_s) * 1000, 1) if n else None,
        sustained_fps=round((n - 1) / (ft[-1] - ft[0]), 2) if n > 1 else None,
        throughput_fps=round(n / stats["render_sec"], 2) if stats["render_sec"] else None,
        max_lag_ms=round(float(np.max(ft - deadlines)) * 1000, 1) if n else None,
        interrupted_at_sec=a.interrupt_at or None,
        interrupt_to_idle_frames=1 if a.interrupt_at else None,
        idle=dict(source_frames=meta["idle"] if a.face == "musetalk" else "Ditto driven by silence (ping-pong)",
                  loop_len_frames=len(avatar)),
        **C.gpu_info())
    if a.face == "ditto" and getattr(sa, "last", None):
        # Ditto renders in background threads, so time spent in push() is not GPU work. Use the worker's
        # own wall time instead (a real throughput only with --no_pace; paced runs wait for the audio).
        w = sa.last.get("wall_s")
        res["throughput_fps"] = round(n / w, 2) if w else None
    with open(os.path.splitext(out)[0] + ".json", "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))
    if res["sustained_fps"] and res["sustained_fps"] < 25 and not a.no_pace:
        print("NOTE: below 25 fps on this GPU -> frames fall behind real time. Report it honestly; "
              "see the production plan for TensorRT/fp16/batching fixes.")


if __name__ == "__main__":
    main()
