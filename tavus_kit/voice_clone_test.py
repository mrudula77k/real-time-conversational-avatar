"""Say a sentence in MY voice with CosyVoice zero-shot cloning, and time it (run with CosyVoice's own venv).

    $VOICE_PY voice_clone_test.py --repo $VOICE_REPO --model_dir $VOICE_MODEL_DIR \
        --prompt_wav me_prompt.wav --prompt_text "what I say in the clip" --text "Hello!" --out out/voice

Usage as on the model cards (huggingface.co/FunAudioLLM/CosyVoice2-0.5B and .../Fun-CosyVoice3-0.5B-2512):
  AutoModel(model_dir=...), inference_zero_shot(tts_text, prompt_text, prompt_wav_path, stream=...),
  output j['tts_speech'] at cosyvoice.sample_rate. CosyVoice3's card prefixes the prompt text with
  "You are a helpful assistant.<|endofprompt|>"; added automatically for CosyVoice3 models.
Writes <out>_cosyvoice.wav (model rate), <out>_16k.wav (for the face) and <out>.json (timings).
"""
import argparse
import json
import os
import sys
import time

V3_PREFIX = "You are a helpful assistant.<|endofprompt|>"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--prompt_wav", required=True, help="~10 s of me speaking, 16 kHz mono")
    ap.add_argument("--prompt_text", required=True, help="the words spoken in prompt_wav")
    ap.add_argument("--text", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    a.prompt_wav, a.out, a.model_dir = (os.path.abspath(p) for p in (a.prompt_wav, a.out, a.model_dir))
    sys.path[:0] = [a.repo, os.path.join(a.repo, "third_party", "Matcha-TTS")]
    os.chdir(a.repo)                      # relative paths inside its configs
    import numpy as np
    import soundfile as sf
    import torch
    from cosyvoice.cli.cosyvoice import AutoModel

    t = time.perf_counter()
    cv = AutoModel(model_dir=a.model_dir)
    load_s = time.perf_counter() - t
    v3 = "cosyvoice3" in a.model_dir.lower()
    ptext = (V3_PREFIX + a.prompt_text) if v3 and "<|endofprompt|>" not in a.prompt_text else a.prompt_text

    def run(text, stream):
        t0 = time.perf_counter(); first = None; parts = []
        for j in cv.inference_zero_shot(text, ptext, a.prompt_wav, stream=stream):
            first = first or time.perf_counter() - t0
            parts.append(j["tts_speech"].squeeze(0).float().cpu().numpy())
        wav = np.concatenate(parts) if parts else np.zeros(0, np.float32)
        return wav, first, time.perf_counter() - t0

    run("Hello.", False)                                   # warm-up (first call is slower)
    wav, first, total = run(a.text, True)                  # streamed: time to first audio chunk
    _, _, total_ns = run(a.text, False)                    # whole sentence at once
    sr = cv.sample_rate
    dur = len(wav) / sr
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    sf.write(a.out + "_cosyvoice.wav", wav, sr)
    import torchaudio.functional as AF
    w16 = AF.resample(torch.from_numpy(wav).unsqueeze(0), sr, 16000).squeeze(0).numpy()
    sf.write(a.out + "_16k.wav", w16, 16000)
    T = {"model": os.path.basename(a.model_dir), "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
         "load_s": round(load_s, 1), "first_audio_ms_streamed": round(first * 1000) if first else None,
         "total_s_streamed": round(total, 2), "total_s_whole": round(total_ns, 2), "audio_s": round(dur, 2),
         "rtf_whole": round(total_ns / max(dur, 1e-3), 2), "sample_rate": sr, "text": a.text}
    json.dump(T, open(a.out + ".json", "w"), indent=1)
    print("VOICE", json.dumps(T), flush=True)


if __name__ == "__main__":
    main()
