# Real-Time Conversational Avatar

Track A take-home prototype: an open-source pipeline that listens to a user, interprets speech and camera frames, replies with speech, and renders a talking face. The prototype uses Ditto for whole-face motion, Qwen2.5-VL for visual questions, faster-whisper for speech recognition, Kokoro for speech output, and Silero VAD / Smart Turn for turn-taking.

## Results and limitations

- Full experiment report: [`results/FINAL_REPORT.md`](results/FINAL_REPORT.md)
- Fine-tuning configuration and before/after measurements: [`results/req2_finetune.md`](results/req2_finetune.md)
- Raw measurements: [`results/numbers_log.md`](results/numbers_log.md)
- Experiment history: [`EXPERIMENT_LOG.md`](EXPERIMENT_LOG.md)

The released and fine-tuned Ditto models have a mixed result: the fine-tune improves LSE-C slightly but worsens LSE-D and listening motion. The free T4 live demo is not real time; measured rendering is about 5 FPS and response times are several seconds. See the report for details.

## Run on Kaggle

1. Create a Kaggle notebook with GPU T4 x2 and Internet enabled.
2. Attach a **private Kaggle dataset** containing `tavus_kit.zip`, your identity video `my30s.mp4`, speech clip `me.mp4`, selfie `face.jpg`, and your own interaction clips `q1.mp4` and `q2.mp4`.
3. Upload `notebooks/avatar_kaggle.ipynb` and choose **Run All**. It runs the pipeline and packages metrics and generated outputs into `avatar_results.zip`.
4. Download the results archive before the Kaggle session ends.

The notebook in this repository is clean and has no saved cell outputs. It does not contain identity media, voice recordings, model weights, or API credentials. Do not upload personal recordings or generated voice/video to a public repository.

## Project files

- `tavus_kit/` — generation, fine-tuning, streaming, perception, turn-taking, voice, live demo, and evaluation scripts.
- `notebooks/avatar_kaggle.ipynb` — clean end-to-end Kaggle notebook.
- `results/` — two-page report, fine-tuning evidence, and raw measurements.

## Environment and secrets

The notebook uses Kaggle GPU and Internet settings and fetches open model files when run. Optional runtime variables used by the scripts are `ASR_MODEL` (Whisper model name), `MUSETALK_DIR` (MuseTalk checkout path), `DITTO_WEIGHTS` (fine-tuned checkpoint path), and `VOICE=me` (use the local cloned-voice worker). The live page also accepts `LIVE_USER` and `LIVE_PASS`; set these only in the runtime environment, never in a notebook or commit.

Keep personal media in a private Kaggle dataset. Do not commit API keys, Kaggle credentials, face images, video/audio recordings, generated clips, checkpoints, or backup archives. `.gitignore` excludes common local media and weight files.

## Third-party models and code

See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md), [`results/FINAL_REPORT.md`](results/FINAL_REPORT.md), and [`results/model_options_review.md`](results/model_options_review.md). A project-wide license has not been selected yet; see the notice before reusing this code.
