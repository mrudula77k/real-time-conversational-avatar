"""CORE (Sparrow-like turn-taking), used by loop_demo.py.

Silero VAD (MIT) says *whether* someone is speaking; Smart Turn v3.2 (BSD-2, pipecat-ai) says
whether a pause is the *end of their turn* or just a mid-sentence pause. Both run on CPU.

  pip install -q silero-vad onnxruntime
  python tavus_kit/turn_taking.py --wav question.wav          # prints the decision log

How it is used in loop_demo.py:
  end_of_turn(wav)  -> when the avatar should start answering (seconds into the clip)
  speech_onset(wav) -> when the user's barge-in is detected, so the avatar stops talking

Smart Turn usage follows https://github.com/pipecat-ai/smart-turn/blob/main/inference.py:
last 8 s of the current turn, zero-padded at the START, WhisperFeatureExtractor(chunk_length=8),
ONNX input "input_features", output = probability the turn is complete (threshold 0.5).
The README gives no silence threshold, so the pause before asking Smart Turn (200 ms) and the
hard timeout (1.2 s) below are our own choices; report them in the write-up.
"""
import argparse
import json

import numpy as np

SR = 16000
VAD_FRAME = 512                 # Silero v5 needs 512-sample frames at 16 kHz (32 ms)
_VAD = None
_ST = None


def _vad():
    global _VAD
    if _VAD is None:
        from silero_vad import load_silero_vad
        _VAD = load_silero_vad()
    return _VAD


def _smart_turn():
    global _ST
    if _ST is None:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from transformers import WhisperFeatureExtractor
        path = hf_hub_download("pipecat-ai/smart-turn-v3", "smart-turn-v3.2-cpu.onnx")
        so = ort.SessionOptions()
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        _ST = (ort.InferenceSession(path, sess_options=so, providers=["CPUExecutionProvider"]),
               WhisperFeatureExtractor(chunk_length=8))
    return _ST


def turn_complete_prob(turn_audio):
    sess, fe = _smart_turn()
    n = 8 * SR
    a = turn_audio[-n:] if len(turn_audio) > n else np.pad(turn_audio, (n - len(turn_audio), 0))
    x = fe(a, sampling_rate=SR, return_tensors="np", padding="max_length", max_length=n,
           truncation=True, do_normalize=True).input_features.squeeze(0).astype(np.float32)[None]
    return float(sess.run(None, {"input_features": x})[0].reshape(-1)[0])


def vad_probs(wav):
    """Per-32-ms speech probability, computed frame by frame exactly as a live stream would."""
    import torch
    m = _vad()
    m.reset_states()
    out = []
    for i in range(0, len(wav) - VAD_FRAME + 1, VAD_FRAME):
        out.append(float(m(torch.from_numpy(wav[i:i + VAD_FRAME].copy()), SR)))
    return np.array(out)


def speech_onset(wav, thr=0.5, min_speech_ms=200):
    """Time (s) at which a live listener would be sure the user started talking (for barge-in)."""
    p = vad_probs(wav)
    need = max(1, int(min_speech_ms / 32))
    run = 0
    for i, v in enumerate(p):
        run = run + 1 if v > thr else 0
        if run >= need:
            return (i + 1) * VAD_FRAME / SR
    return None


def end_of_turn(wav, thr=0.5, pause_ms=200, timeout_ms=1200, use_smart_turn=True):
    """Simulates the live endpointer over a recorded clip.
    Returns (t_end_sec, log). t_end is when the system decides the user has finished; the time
    between the last speech frame and t_end is the endpointing delay (part of the response latency).
    """
    p = vad_probs(wav)
    log, spoke, silent, asked_at = [], False, 0, None
    fdur = VAD_FRAME / SR * 1000
    for i, v in enumerate(p):
        t = (i + 1) * VAD_FRAME / SR
        if v > thr:
            spoke, silent, asked_at = True, 0, None
            continue
        if not spoke:
            continue
        silent += 1
        sil_ms = silent * fdur
        if use_smart_turn and sil_ms >= pause_ms and asked_at is None:
            asked_at = t
            prob = turn_complete_prob(wav[: int(t * SR)])
            log.append(dict(t=round(t, 3), silence_ms=round(sil_ms), smart_turn=round(prob, 3)))
            if prob > 0.5:
                return t, log
        if sil_ms >= timeout_ms:
            log.append(dict(t=round(t, 3), silence_ms=round(sil_ms), decision="timeout"))
            return t, log
    log.append(dict(t=round(len(wav) / SR, 3), decision="clip ended"))
    return len(wav) / SR, log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", required=True)
    ap.add_argument("--no_smart_turn", action="store_true")
    ap.add_argument("--out", default=None, help="also save the result JSON here")
    a = ap.parse_args()
    import librosa
    wav, _ = librosa.load(a.wav, sr=SR, mono=True)
    wav = wav.astype(np.float32)
    t, log = end_of_turn(wav, use_smart_turn=not a.no_smart_turn)
    p = vad_probs(wav)
    voiced = np.where(p > 0.5)[0]
    last = (voiced[-1] + 1) * VAD_FRAME / SR if len(voiced) else 0
    r = dict(method="vad_only" if a.no_smart_turn else "smart_turn", end_of_turn_s=round(t, 3),
             last_speech_s=round(last, 3), endpoint_delay_ms=round((t - last) * 1000), onset_s=speech_onset(wav), log=log)
    print(json.dumps(r, indent=1))
    if a.out:
        json.dump(r, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
