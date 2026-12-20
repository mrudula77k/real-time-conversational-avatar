"""CORE: the full Tavus-style conversation loop with camera vision, turn-taking and barge-in,
recorded as one video with measured stage latencies.

  apt-get -qq install -y espeak-ng
  pip install -q faster-whisper "kokoro>=0.9" soundfile silero-vad onnxruntime mediapipe \
      "transformers>=4.49" accelerate bitsandbytes qwen-vl-utils
  python tavus_kit/loop_demo.py --data /content/work/data --lora /content/work/lora/step3000 \
      --user_clip /content/q1.mp4 --barge_clip /content/q2.mp4 --barge_at 3.0 --listen 10 25 \
      --out /content/work/out/loop_demo.mp4

The three Tavus parts, open replacements:
  Raven  (perception)  : MediaPipe cues + Qwen2.5-VL sees the latest camera frames each turn
  Sparrow(turn-taking) : Silero VAD + Smart Turn v3.2 decide end of turn and detect barge-in
  Phoenix(face)        : MuseTalk 1.5 + your identity LoRA, streamed in <=500 ms audio chunks
Pipeline: user clip -> end of turn -> ASR faster-whisper small -> Qwen2.5-VL (frames + cues + text,
streamed tokens cut at clause boundaries) -> TTS Kokoro-82M per clause -> StreamingAvatar -> frames.

Inputs: phone or webcam videos of you asking something (q1.mp4) and of you cutting in (q2.mp4).
Their audio is what you said; their picture is what the camera saw (hold up an object, etc.).
--listen A B: seconds A..B of your identity video (you nodding / smiling) play while you talk.
On Kaggle 2x T4 add --vlm_device cuda:1 so the VLM and the face each get a GPU.
--no_vision / --no_smart_turn exist only as ablations (to measure what each part costs or adds).

Colab cannot serve a live two-way web call under its free-tier rules, so this runs the loop on
recorded clips. Stage latencies are MEASURED and rendered as real idle gaps in the video, so the
video shows the true response delay of this setup.
"""
import argparse
import json
import os
import re
import threading
import time

import numpy as np
import torch

import common as C
from stream import StreamingAvatar
from ditto_face import Listener, add_face_args, build_face_from_args, pick_emotion

SYSTEM = "You are a friendly video assistant. Answer in 1-3 short spoken sentences. No lists, no emojis."


def energy_end_of_turn(wav, hang=0.3):
    fr = 320
    e = np.array([np.sqrt(np.mean(wav[i:i + fr] ** 2)) for i in range(0, len(wav) - fr, fr)])
    thr = max(np.percentile(e, 30) * 3, 0.01)
    voiced = np.where(e > thr)[0]
    last = (voiced[-1] + 1) * fr / C.SR if len(voiced) else len(wav) / C.SR
    return min(len(wav) / C.SR, last + hang)


def clauses(pieces):
    """Cut a stream of text pieces into speakable clauses. Yields (clause, t_first_piece)."""
    buf, t_first = "", None
    for piece in pieces:
        if t_first is None:
            t_first = time.perf_counter()
        buf += piece
        m = re.search(r"^(.+?[.!?,;:])\s", buf)
        if m and len(m.group(1)) > 12:
            yield m.group(1), t_first
            buf = buf[m.end():]
    if buf.strip():
        yield buf.strip(), t_first


def load_asr(WhisperModel, device):
    """faster-whisper (CTranslate2) needs CUDA 12 cuBLAS/cuDNN. Kaggle's 2026 image ships a newer CUDA, so
    `libcublas.so.12 is not found` (seen 18 Dec 2026). Preload the pip wheels nvidia-cublas-cu12 / nvidia-cudnn-cu12
    if present; if the GPU still fails, fall back to CPU int8 and say so (ASR latency is then higher)."""
    import ctypes, glob, site
    for pat in ("nvidia/cublas/lib/libcublasLt.so.12", "nvidia/cublas/lib/libcublas.so.12",
                "nvidia/cudnn/lib/libcudnn*.so.9", "nvidia/cudnn/lib/libcudnn.so.9"):
        for d in site.getsitepackages():
            for lib in sorted(glob.glob(os.path.join(d, pat))):
                try:
                    ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass
    if device.startswith("cuda"):
        try:
            m = WhisperModel(os.environ.get("ASR_MODEL", "small"), device="cuda", compute_type="float16")
            list(m.transcribe(np.zeros(16000, np.float32), language="en", beam_size=1)[0])   # forces a GPU encode
            print("ASR:", os.environ.get("ASR_MODEL", "small"), "on GPU (float16)", flush=True)
            return m
        except Exception as e:
            print("ASR: GPU failed (", str(e)[:120], ") -> CPU int8; asr_ms will be higher", flush=True)
    return WhisperModel(os.environ.get("ASR_MODEL", "small"), device="cpu", compute_type="int8")


class Brain:
    def __init__(self, device="cuda", vision=True, vlm="Qwen/Qwen2.5-VL-7B-Instruct", vlm_device="cuda"):
        from faster_whisper import WhisperModel
        from kokoro import KPipeline
        self.asr = load_asr(WhisperModel, device)
        self.tts = KPipeline(lang_code="a")
        from voice_clone import VoiceClone, wanted
        self.clone = VoiceClone() if wanted() else None      # VOICE=me: my cloned voice (CosyVoice) instead of Kokoro
        self.vision = None
        if vision:
            from perception import Cues, VisionBrain
            self.vision = VisionBrain(vlm, vlm_device)
            self.cues = Cues()
        else:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            name = "Qwen/Qwen2.5-1.5B-Instruct"
            self.tok = AutoTokenizer.from_pretrained(name)
            self.llm = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float16).to(device).eval()
        self.history = [{"role": "system", "content": SYSTEM}]
        self.frames, self.cue_line = (), None          # camera context for the current turn

    def transcribe(self, wav):
        segs, _ = self.asr.transcribe(wav, language="en", beam_size=1, vad_filter=False)
        return " ".join(s.text.strip() for s in segs)

    def reply_clauses(self, text):
        """Yield (clause_text, t_first_token) as the brain streams."""
        if self.vision is not None:
            yield from clauses(self.vision.stream_reply(text, self.frames, self.cue_line))
            return
        from transformers import TextIteratorStreamer
        self.history.append({"role": "user", "content": text})
        ids = self.tok.apply_chat_template(self.history, add_generation_prompt=True, return_tensors="pt").to(self.llm.device)
        st = TextIteratorStreamer(self.tok, skip_prompt=True, skip_special_tokens=True)
        th = threading.Thread(target=self.llm.generate, kwargs=dict(input_ids=ids, streamer=st, max_new_tokens=80,
                                                                    do_sample=False))
        th.start()
        full = []

        def pieces():
            for p in st:
                full.append(p)
                yield p
        yield from clauses(pieces())
        th.join()
        self.history.append({"role": "assistant", "content": "".join(full)})

    def reset_history(self):
        self.history = self.history[:1]
        if self.vision is not None:
            self.vision.history = []

    def speak(self, text):
        if self.clone is not None:
            return self.clone.speak(text)
        import librosa
        parts = [a for _, _, a in self.tts(text, voice="af_heart")]
        a = np.concatenate([p.numpy() if hasattr(p, "numpy") else p for p in parts]).astype(np.float32)
        return librosa.resample(a, orig_sr=24000, target_sr=C.SR)


def run_turn(brain, sa, user_wav, barge_after_sec=None, chunk_ms=400):
    """Returns (frames, reply_audio, timings). Stops early once barge_after_sec of reply has played."""
    T = {}
    t0 = time.perf_counter()                       # = the moment the system decided the turn ended
    text = brain.transcribe(user_wav)
    T["asr_ms"] = (time.perf_counter() - t0) * 1000
    T["user_text"] = text
    frames, audio, said = [], [], []
    step = int(C.SR * chunk_ms / 1000)
    stop = False
    is_ditto = hasattr(sa, "set_emotion")
    t_play, pushed = None, 0
    for clause, t_first_tok in brain.reply_clauses(text):
        T.setdefault("llm_first_token_ms", (t_first_tok - t0) * 1000)
        T.setdefault("first_clause_ms", (time.perf_counter() - t0) * 1000)
        if is_ditto and "emotion" not in T:
            # perception -> expression: camera cues + the first words of the reply set Ditto's emotion
            emo, why = pick_emotion(getattr(brain, "cue_line", None), clause)
            sa.set_emotion(emo, why)
            T["emotion"] = dict(ditto_emo=emo, why=why)
        a = brain.speak(clause)
        T.setdefault("tts_first_audio_ms", (time.perf_counter() - t0) * 1000)
        said.append(clause)
        for s in range(0, len(a), step):
            ch = a[s:s + step]
            if is_ditto:
                # Ditto renders in the background: feed audio at playback speed (0.4 s ahead), as a live
                # call would, so frames (and the barge-in check below) arrive in real time
                t_play = t_play or time.perf_counter()
                time.sleep(max(0.0, t_play + pushed / C.SR - 0.4 - time.perf_counter()))
                pushed += len(ch)
            out = sa.push(ch, final=False)
            if out and "first_frame_ms" not in T:
                T["first_frame_ms"] = (time.perf_counter() - t0) * 1000
            frames += out
            audio.append(ch)
            # barge-in time is measured on the reply as PLAYED (audio pushed at playback speed). Counting
            # rendered frames instead never fired on a T4: Ditto renders ~6 fps, so 4.8 s of frames arrive long
            # after the reply ended (seen 18 Dec 2026: turn 1 "interrupted": false).
            played = pushed / C.SR if is_ditto else len(frames) / C.FPS
            if barge_after_sec is not None and played >= barge_after_sec:
                if is_ditto:                         # keep the frames for what was already said
                    frames += sa.push(np.zeros(0, np.float32), final=True)
                t_i = time.perf_counter()
                sa.interrupt()                       # barge-in: stop talking now
                T["interrupt_call_ms"] = (time.perf_counter() - t_i) * 1000
                stop = True
                break
        if stop:
            break
    if not stop:
        frames += sa.push(np.zeros(0, np.float32), final=True)
    if getattr(sa, "t_first_frame", None):                # background renderer: exact arrival time
        T["first_frame_ms"] = (sa.t_first_frame - t0) * 1000
    sa.reset()
    T["interrupted"] = stop
    T["reply_text"] = " ".join(said)
    audio = np.concatenate(audio)[: len(frames) * C.SAMPLES_PER_FRAME] if audio else np.zeros(0, np.float32)
    return frames, audio, T


def load_turn(path_wav, path_clip):
    """Returns (wav16k, camera_frames or None)."""
    if path_clip:
        from perception import read_clip
        frames, wav = read_clip(os.path.abspath(path_clip))
        return wav, frames
    return C.load_wav16k(os.path.abspath(path_wav)), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--lora", default=None)
    ap.add_argument("--user_clip", default=None, help="video of you asking (camera + audio)")
    ap.add_argument("--barge_clip", default=None, help="video of you cutting in")
    ap.add_argument("--user_wav", default=None, help="audio-only fallback (no camera)")
    ap.add_argument("--barge_wav", default=None)
    ap.add_argument("--barge_at", type=float, default=3.0, help="seconds into the reply when you start talking")
    ap.add_argument("--no_vision", action="store_true", help="ablation: text-only LLM, no camera")
    ap.add_argument("--vlm", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--vlm_device", default="cuda")
    ap.add_argument("--no_smart_turn", action="store_true", help="ablation: energy VAD instead of Silero+Smart Turn")
    ap.add_argument("--listen", type=float, nargs=2, default=None, metavar=("START", "END"))
    ap.add_argument("--out", required=True)
    add_face_args(ap)
    ap.add_argument("--nod_deg", type=float, default=5.0, help="listening nod size; flip the sign if the head goes up")
    a = ap.parse_args()
    assert a.user_wav or a.user_clip, "give --user_clip (or --user_wav)"
    vision, smart = not a.no_vision, not a.no_smart_turn
    data, out = os.path.abspath(a.data), os.path.abspath(a.out)
    u1, cam1 = load_turn(a.user_wav, a.user_clip)
    u2, cam2 = (load_turn(a.barge_wav, a.barge_clip) if (a.barge_wav or a.barge_clip) else (None, None))
    if vision and cam1 is None:
        print("NOTE: no --user_clip, so the brain gets no camera frames this run.")

    meta, boxes = C.load_data(data)
    if a.face == "ditto":         # whole head from a selfie (expressions, blinks, gaze, head motion)
        sa, av = build_face_from_args(a, os.path.dirname(data), meta["size"])
        av_listen = av
    else:
        models = C.Models(lora_path=os.path.abspath(a.lora) if a.lora else None)
        ids = list(range(*meta["idle"]))
        av = C.Avatar.build(models, C.read_frames(data, ids), boxes[ids], cache=os.path.join(data, "avatar_idle.pt"))
        av_listen = av
    if a.listen and a.face != "ditto":
        lids = list(range(int(a.listen[0] * C.FPS), min(len(boxes), int(a.listen[1] * C.FPS))))
        av_listen = C.Avatar.build(models, C.read_frames(data, lids), boxes[lids],
                                   cache=os.path.join(data, "avatar_listen.pt"))
    if a.face != "ditto":
        sa = StreamingAvatar(models, av)
    brain = Brain(vision=vision, vlm=a.vlm, vlm_device=a.vlm_device)
    sa.push(np.zeros(C.SR, np.float32), final=True); sa.reset()       # warm-up
    list(brain.reply_clauses("Say hi.")); brain.reset_history()

    if smart:
        import turn_taking as TT
        eot_fn = TT.end_of_turn
    else:
        def eot_fn(w):
            return energy_end_of_turn(w), [{"method": "energy VAD + 300 ms hangover"}]

    vw = C.VideoWriter(out, (meta["size"], meta["size"]))
    track, log = [], []

    def show(avatar, sec, audio=None):
        n = int(round(sec * C.FPS))
        for _ in range(n):
            vw.write(avatar.idle_frame())
        need = n * C.SAMPLES_PER_FRAME
        seg = audio[:need] if audio is not None else np.zeros(need, np.float32)
        track.append(np.pad(seg, (0, need - len(seg))))

    listener = Listener(sa, nod_deg=a.nod_deg) if a.face == "ditto" else None

    def listen(sec, audio, cam, t_cam_end, tag):
        """Emma-style visible listening while you talk (Ditto): live face, nods at your pauses, and an
        expression that mirrors your camera state. MuseTalk falls back to its idle loop."""
        if listener is None:
            show(av_listen, sec, audio)
            return None
        set_camera(cam, t_cam_end)                    # what the camera sees of you so far -> expression
        emo, why = pick_emotion(brain.cue_line, "")
        n = int(round(sec * C.FPS))
        need = n * C.SAMPLES_PER_FRAME
        seg = np.pad(audio[:need], (0, max(0, need - len(audio))))
        t = time.perf_counter()
        listener.start(emo, "listening: " + why)
        fr = []
        for k in range(0, need, int(0.4 * C.SR)):    # your audio as it would arrive, in 400 ms chunks
            fr += listener.feed(seg[k:k + int(0.4 * C.SR)])
        fr += listener.finish()
        wall = time.perf_counter() - t
        fr = (fr + [fr[-1]] * n)[:n] if fr else [av.idle_frame() for _ in range(n)]
        for f in fr:
            vw.write(f)
        track.append(seg)
        return dict(turn=tag, listen_sec=round(sec, 2), expression=why, nods=listener.events,
                    render_wall_sec=round(wall, 2), keeps_up_live=wall <= sec)

    def set_camera(cam, t_end):
        if vision and cam is not None:
            from perception import frames_at, summarize
            brain.frames = frames_at(cam, t_end)
            brain.cue_line = summarize([brain.cues(f) for f in cam[: int(t_end * C.FPS)][::5]])

    show(av, 1.0)
    eot, eot_log = eot_fn(u1)
    L1 = listen(eot, u1, cam1, eot, "turn 1")          # avatar listens (visibly, with Ditto) while you talk
    set_camera(cam1, eot)
    barge_after = None
    if u2 is not None:
        barge_after = a.barge_at
        if smart:
            onset = TT.speech_onset(u2)              # time until the system is sure you started talking
            barge_after = a.barge_at + (onset or 0)
    fr, au, T = run_turn(brain, sa, u1[: int(eot * C.SR)], barge_after)
    T["end_of_turn"] = eot_log
    T["listening"] = L1
    T["camera_context"] = brain.cue_line
    show(av, T.get("first_frame_ms", 0) / 1000)    # the real measured response delay, shown as idle
    for f in fr:
        vw.write(f)
    track.append(au)
    log.append(T)
    if u2 is not None:
        # you started talking barge_at s into the reply; the avatar stopped at barge_after
        heard = int((barge_after - a.barge_at) * C.SR)
        rest = u2[heard:]
        eot2, eot_log2 = eot_fn(rest)
        L2 = listen(eot2, rest, cam2, heard / C.SR + eot2, "turn 2 (after barge-in)")
        set_camera(cam2, heard / C.SR + eot2)
        fr, au, T2 = run_turn(brain, sa, u2[: heard + int(eot2 * C.SR)])
        T2["end_of_turn"] = eot_log2
        T2["listening"] = L2
        T2["barge_in_detect_ms"] = round((barge_after - a.barge_at) * 1000)
        T2["camera_context"] = brain.cue_line
        show(av, T2.get("first_frame_ms", 0) / 1000)
        for f in fr:
            vw.write(f)
        track.append(au)
        log.append(T2)
    show(av, 1.5)
    tmp = out + ".wav"
    C.write_wav(tmp, np.concatenate(track))
    vw.close(audio_wav=tmp)
    os.remove(tmp)
    cfg = dict(face=a.face, face_img=a.face_img if a.face == "ditto" else None, vision=vision, vlm=a.vlm if vision else "Qwen2.5-1.5B-Instruct (text only)",
               smart_turn=smart, listen=a.listen)
    json.dump(dict(config=cfg, turns=log, **C.gpu_info()), open(os.path.splitext(out)[0] + ".json", "w"),
              indent=1, default=str)
    print(json.dumps(log, indent=1, default=str))


if __name__ == "__main__":
    main()
