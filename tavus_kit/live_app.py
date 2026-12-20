"""LIVE demo page: talk to your avatar from the browser, with your webcam and mic.

Push-to-talk: record a short webcam clip (you speaking, the camera seeing you), stop, and the
avatar answers. --playback full (default): the whole answer is rendered first, with progress shown,
then played in one go, so it never stops and starts (a T4 renders Ditto at ~6 fps, slower than the
25 fps playback). --playback stream: ~1 s segments as they are rendered (lower first-frame time, but
it stalls whenever rendering falls behind). Recording again, or pressing Stop, cancels
the current answer (barge-in). The left pane loops your idle/listening face.

--ft_weights train_2.pt adds a "Face model" dropdown: Released / Fine-tuned Ditto, switched live (same selfie,
only the motion model changes; the face worker restarts with the other weights, ~1 min).

Same models as loop_demo.py: Silero + Smart Turn (end of speech in your clip), faster-whisper,
Qwen2.5-VL (sees the frames), Kokoro, MuseTalk + your LoRA (streamed in 400 ms audio chunks).

Where to run it (needs a GPU and a browser that can reach the app):
  Lightning AI Studio (recommended): start a T4/L4 Studio, run
      LIVE_USER=me LIVE_PASS=<choose one> python tavus_kit/live_app.py --data work/data --lora work/lora/stepXXXX
  then open port 7860 with the "Port viewer" plug-in (or the Gradio plug-in's public link).
  Lightning documents these as public URLs, so the page asks for the user name and password above:
  set your own; do not leave the page open without them. It uses your free credits while the GPU is on.
  Not on Colab: its free tier forbids serving a web UI. Kaggle's terms for this were not checked.

Honest limits: push-to-talk, not continuous duplex like Tavus; each answer arrives after ASR +
VLM + TTS + first render (expect ~2-3 s on a T4). Timings are shown under the video for every turn.
"""
import argparse
import json
import os
import subprocess
import tempfile
import time

import numpy as np

import common as C

RELEASED, FINE_TUNED = "Released Ditto", "Fine-tuned Ditto (final_b)"
SEG_FRAMES = 30          # 1.2 s segments: the Gradio streaming guide asks for chunks > 1 s
CHUNK_MS = 400           # audio chunk size fed to the face (requirement: <= 500 ms)


def write_segment(path, frames, audio, size, container="mpegts"):
    """frames: list of BGR uint8; audio: 16 kHz float32 of exactly len(frames)*640 samples -> h.264 .ts or .mp4"""
    wav = path + ".wav"
    C.write_wav(wav, audio)
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                          "-s", f"{size}x{size}", "-r", str(C.FPS), "-i", "-", "-i", wav,
                          "-c:v", "libx264", "-preset", "ultrafast", "-tune", "zerolatency", "-pix_fmt", "yuv420p",
                          "-c:a", "aac", "-ar", "44100", "-shortest"]
                         + (["-movflags", "+faststart"] if container == "mp4" else []) + ["-f", container, path],
                         stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(np.ascontiguousarray(f).tobytes())
    p.stdin.close()
    p.wait()
    os.remove(wav)
    return path


class Live:
    def __init__(self, data, lora, vlm, vlm_device, listen=None, face_args=None, playback="full", ft_weights=None):
        import turn_taking as TT
        from loop_demo import Brain
        from stream import StreamingAvatar
        self.TT = TT
        self.full = playback == "full"
        self.data, self.face_args = data, face_args
        self.ft_weights = os.path.abspath(ft_weights) if ft_weights else None
        self.face_name = FINE_TUNED if face_args is not None and getattr(face_args, "ditto_weights", None) else RELEASED
        meta, boxes = C.load_data(data)
        self.size = meta["size"]
        self.ditto = face_args is not None and face_args.face == "ditto"
        if self.ditto:            # whole head from a selfie; emotion follows the camera + reply (pick_emotion)
            from ditto_face import build_face_from_args
            self.sa, self.av = build_face_from_args(face_args, os.path.dirname(data), self.size)
            listen = None
        else:
            self.models = C.Models(lora_path=lora)
            ids = list(range(*meta["idle"]))
            self.av = C.Avatar.build(self.models, C.read_frames(data, ids), boxes[ids],
                                     cache=os.path.join(data, "avatar_idle.pt"))
            self.sa = StreamingAvatar(self.models, self.av)
        self.brain = Brain(vision=True, vlm=vlm, vlm_device=vlm_device)
        self.sa.push(np.zeros(C.SR, np.float32), final=True); self.sa.reset()     # warm-up
        list(self.brain.reply_clauses("Say hi.")); self.brain.reset_history()
        TT.end_of_turn(np.zeros(C.SR, np.float32))                                  # load VAD + Smart Turn
        # idle / listening loop shown while you talk
        lav = self.av
        if listen:
            lids = list(range(int(listen[0] * C.FPS), min(len(boxes), int(listen[1] * C.FPS))))
            lav = C.Avatar.build(self.models, C.read_frames(data, lids), boxes[lids],
                                 cache=os.path.join(data, "avatar_listen.pt"))
        self.idle_mp4 = self.write_idle(lav)
        self.tmp = tempfile.mkdtemp()
        self.turn = 0
        self.log, self.timings = [], []

    def write_idle(self, lav):
        path = os.path.join(self.data, f"live_idle_{'ft' if self.face_name == FINE_TUNED else 'released'}.mp4")
        vw = C.VideoWriter(path, (self.size, self.size))
        for _ in range(len(lav)):                      # one full ping-pong cycle = seamless loop
            vw.write(lav.idle_frame())
        vw.close()
        return path

    def set_face(self, name):
        """Dropdown: switch Ditto's motion model (released <-> fine-tuned). Same selfie, so only the motion changes.
        Restarts the face worker with the other weights (~1 min); only one face model is on the GPU at a time."""
        if not self.ditto or name == self.face_name:
            return self.idle_mp4, f"**face: {self.face_name}**"
        if name == FINE_TUNED and not self.ft_weights:
            return self.idle_mp4, "**no fine-tuned weights given (--ft_weights)**"
        from ditto_face import build_face_from_args
        t = time.perf_counter()
        self.sa.reset()
        self.sa.f.close()
        if name == FINE_TUNED:
            self.face_args.ditto_weights = self.ft_weights
        else:
            self.face_args.ditto_weights = None
            os.environ.pop("DITTO_WEIGHTS", None)      # ditto_env.sh would otherwise keep the tuned weights
        self.face_name = name
        self.sa, self.av = build_face_from_args(self.face_args, os.path.dirname(self.data), self.size)   # warms up too
        self.idle_mp4 = self.write_idle(self.av)
        return self.idle_mp4, f"**face: {name}** (switched in {time.perf_counter() - t:.0f} s)"

    def respond(self, clip):
        """Generator for Gradio: yields (video_segment_or_None, status_markdown, transcript)."""
        from perception import frames_at, read_clip, summarize
        if not clip:                                   # the webcam box was cleared: you are recording again
            yield None, "**listening...**", self.transcript()
            return
        t_submit = time.perf_counter()
        self.sa.interrupt()                            # a new turn always cancels the old answer
        self.turn += 1
        try:                                           # "leave the video as it is" (a None would clear it)
            import gradio as gr
            KEEP = gr.update()
        except ImportError:
            KEEP = None
        frames, wav = read_clip(clip)
        T = {"clip_sec": round(len(wav) / C.SR, 2), "read_clip_ms": round((time.perf_counter() - t_submit) * 1000),
             "voice": "me (CosyVoice)" if getattr(self.brain, "clone", None) else "Kokoro af_heart",
             "face": self.face_name}
        t = time.perf_counter()
        eot, _ = self.TT.end_of_turn(wav)
        T["end_of_turn_sec"] = round(eot, 2)
        # Push-to-talk: you pressed stop, so the WHOLE clip is your turn. Cutting at the end-of-turn guess dropped
        # everything after your first pause (20 Dec 2026: "...what is in my hand, describe my wall" was lost).
        eot = len(wav) / C.SR
        T["end_of_turn_check_ms"] = round((time.perf_counter() - t) * 1000)
        b = self.brain
        b.frames = frames_at(frames, eot) if frames else ()
        t = time.perf_counter()
        b.cue_line = summarize([b.cues(f) for f in frames[: int(eot * C.FPS)][::5]]) if frames else None
        T["camera_cues_ms"] = round((time.perf_counter() - t) * 1000)
        t0 = time.perf_counter()
        text = b.transcribe(wav[: int(eot * C.SR)])
        T["asr_ms"] = round((time.perf_counter() - t0) * 1000)
        self.log.append(("You", text))
        yield None, self.status(T, "thinking..."), self.transcript()

        step = int(C.SR * CHUNK_MS / 1000)
        pend_f, pend_a, said, k = [], np.zeros(0, np.float32), [], 0

        def flush(final=False):
            nonlocal pend_f, pend_a, k
            outs = []
            if self.full and not final:
                return outs
            while len(pend_f) >= SEG_FRAMES or (final and pend_f):
                n = min(SEG_FRAMES, len(pend_f))
                need = n * C.SAMPLES_PER_FRAME
                a = np.pad(pend_a[:need], (0, max(0, need - len(pend_a))))
                k += 1
                outs.append(write_segment(os.path.join(self.tmp, f"t{self.turn}_{k:03d}.ts"), pend_f[:n], a, self.size))
                pend_f, pend_a = pend_f[n:], pend_a[need:]
            return outs

        t_last = [0.0]

        def progress(said):
            """full mode: status while the answer renders (at most once a second)."""
            now = time.perf_counter()
            if now - t_last[0] < 1.0:
                return None
            t_last[0] = now
            done, total = len(pend_f) / C.FPS, len(pend_a) / C.SR
            fps = len(pend_f) / max(1e-3, now - t_render0[0]) if t_render0[0] else 0
            eta = f" · about {max(0.0, (total - done) * C.FPS / fps):.0f} s left" if fps > 0.5 else ""
            return None, self.status(T, f"preparing the answer: {done:.1f} of {total:.1f} s rendered{eta}"), \
                self.transcript(" ".join(said))

        t_render0 = [0.0]
        for clause, t_tok in b.reply_clauses(text):
            T.setdefault("vlm_first_token_ms", round((t_tok - t0) * 1000))
            if self.ditto and "emotion" not in T:
                from ditto_face import pick_emotion
                emo, why = pick_emotion(b.cue_line, clause)
                self.sa.set_emotion(emo, why)
                T["emotion"] = why
            a = b.speak(clause)
            T.setdefault("tts_first_audio_ms", round((time.perf_counter() - t0) * 1000))
            said.append(clause)
            for s in range(0, len(a), step):
                ch = a[s:s + step]
                pend_a = np.concatenate([pend_a, ch])
                t_render0[0] = t_render0[0] or time.perf_counter()
                pend_f += self.sa.push(ch, final=False)
                for seg in flush():
                    T.setdefault("first_video_segment_ms", round((time.perf_counter() - t0) * 1000))
                    T.setdefault("submit_to_first_video_ms", round((time.perf_counter() - t_submit) * 1000))
                    yield seg, self.status(T, "speaking"), self.transcript(" ".join(said))
                if self.full and (pr := progress(said)):
                    yield pr
        if self.ditto:            # frames keep arriving after the last audio: stream them as they come
            for frs in self.sa.finish_iter():
                pend_f += frs
                for seg in flush():
                    T.setdefault("first_video_segment_ms", round((time.perf_counter() - t0) * 1000))
                    T.setdefault("submit_to_first_video_ms", round((time.perf_counter() - t_submit) * 1000))
                    yield seg, self.status(T, "speaking"), self.transcript(" ".join(said))
                if self.full and (pr := progress(said)):
                    yield pr
        else:
            pend_f += self.sa.push(np.zeros(0, np.float32), final=True)
        if self.full and pend_f:   # one file for the whole answer: plays smoothly from start to end
            need = len(pend_f) * C.SAMPLES_PER_FRAME
            a = np.pad(pend_a[:need], (0, max(0, need - len(pend_a))))
            mp4 = write_segment(os.path.join(self.tmp, f"answer_{self.turn:03d}.mp4"), pend_f, a, self.size, "mp4")
            T["answer_sec"] = round(len(pend_f) / C.FPS, 1)
            T["render_fps"] = round(len(pend_f) / max(1e-3, time.perf_counter() - t_render0[0]), 1)
            T["first_video_segment_ms"] = round((time.perf_counter() - t0) * 1000)
            T["submit_to_first_video_ms"] = round((time.perf_counter() - t_submit) * 1000)
            pend_f, pend_a = [], np.zeros(0, np.float32)
            yield mp4, self.status(T, "speaking"), self.transcript(" ".join(said))
        for seg in flush(final=True):
            T.setdefault("first_video_segment_ms", round((time.perf_counter() - t0) * 1000))
            yield seg, self.status(T, "speaking"), self.transcript(" ".join(said))
        self.sa.reset()
        self.log.append(("Avatar", " ".join(said)))
        T["camera_context"] = b.cue_line
        self.timings.append(T)
        json.dump(self.timings, open(os.path.join(self.tmp, "live_timings.json"), "w"), indent=1)
        # full mode: the answer video must stay; stream mode: None ends the stream
        yield (KEEP if self.full else None), self.status(T, "done (timings saved)"), self.transcript()

    def status(self, T, state):
        keys = ["asr_ms", "vlm_first_token_ms", "tts_first_audio_ms", "first_video_segment_ms", "submit_to_first_video_ms"]
        line = " · ".join(f"{k.replace('_ms', '')}: {T[k]} ms" for k in keys if k in T)
        if "answer_sec" in T:
            line += f" · answer {T['answer_sec']} s, rendered at {T['render_fps']} fps"
        if T.get("emotion"):
            line += f" · face: {T['emotion']}"
        return f"**{state}**  \n" + line

    def transcript(self, partial=None):
        lines = [f"**{w}:** {t}" for w, t in self.log[-8:]]
        if partial:
            lines.append(f"**Avatar:** {partial} …")
        return "\n\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--lora", default=None)
    ap.add_argument("--vlm", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--vlm_device", default="cuda")
    ap.add_argument("--listen", type=float, nargs=2, default=None, metavar=("START", "END"))
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="Gradio public tunnel; check the platform's rules first")
    ap.add_argument("--playback", choices=["full", "stream"], default="full",
                    help="full: render the whole answer, then play it smoothly (default); stream: ~1 s segments")
    ap.add_argument("--selftest", default=None, metavar="CLIP",
                    help="no web page: answer this recorded clip (e.g. q1.mp4), print each update, save the timings, exit")
    ap.add_argument("--ft_weights", default=None,
                    help="fine-tuned Ditto weights (train_2.pt): adds a Released / Fine-tuned face dropdown to the page")
    from ditto_face import add_face_args
    add_face_args(ap)
    a = ap.parse_args()
    import gradio as gr
    live = Live(os.path.abspath(a.data), os.path.abspath(a.lora) if a.lora else None, a.vlm, a.vlm_device, a.listen,
                face_args=a, playback=a.playback, ft_weights=a.ft_weights)
    if a.selftest:
        t = time.perf_counter()
        for vid, st, _ in live.respond(a.selftest):
            v = vid if (vid is None or isinstance(vid, str)) else "(unchanged)"
            print(f"[{time.perf_counter() - t:6.1f} s] video={v} | {st.splitlines()[0]}", flush=True)
        print("TIMINGS", json.dumps(live.timings[-1]), flush=True)
        return

    with gr.Blocks(title="Talk to my avatar") as demo:
        gr.Markdown("### Talk to my avatar\nPress record, ask something (show the camera an object if you like), "
                    "press stop. Recording again or **Stop answer** interrupts it.")
        with gr.Row():
            idle = gr.Video(value=live.idle_mp4, label="Listening", autoplay=True, loop=True, interactive=False)
            reply = gr.Video(label="Answer", streaming=a.playback == "stream", autoplay=True, interactive=False)
        with gr.Row():
            cam = gr.Video(sources=["webcam"], include_audio=True, format="mp4", label="You (webcam + mic)")
            with gr.Column():
                face_dd = gr.Dropdown([RELEASED, FINE_TUNED], value=live.face_name, label="Face model",
                                      visible=bool(a.ft_weights) and a.face == "ditto")
                status = gr.Markdown()
                chat = gr.Markdown()
                stop = gr.Button("Stop answer")
        # .change fires once the recorded clip has arrived (and with None when the box is cleared)
        ev = cam.change(live.respond, inputs=cam, outputs=[reply, status, chat])
        cam.start_recording(None, None, None, cancels=[ev])          # barge-in: talking again cancels the answer
        stop.click(None, None, None, cancels=[ev])
        face_dd.change(live.set_face, inputs=face_dd, outputs=[idle, status], cancels=[ev])
    demo.queue(default_concurrency_limit=1)
    user, pw = os.environ.get("LIVE_USER"), os.environ.get("LIVE_PASS")
    if not (user and pw):
        print("WARNING: LIVE_USER / LIVE_PASS not set: anyone who has the URL can use your avatar.")
    demo.launch(server_name="0.0.0.0", server_port=a.port, share=a.share,
                auth=(user, pw) if user and pw else None,
                allowed_paths=[os.path.abspath(a.data)])     # the idle loops live there; Gradio blocks other folders


if __name__ == "__main__":
    main()
