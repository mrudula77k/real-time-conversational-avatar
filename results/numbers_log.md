# Numbers log (copied from Kaggle output as we go)

## Before = MuseTalk 1.5 zero-shot (2026-12-17, Kaggle, Tesla T4)
- Render of the 30 s clip: 750 frames in 74.2 s, offline 10.1 fps, base = idle frames 817-880.
- Held-out reconstruction: 329 frames, 13.2 s (frames 1319-1648).

| metric | before |
|---|---|
| mouth PSNR (dB, higher is better) | 24.309 |
| mouth SSIM (higher is better) | 0.841 |
| mouth LPIPS (lower is better) | 0.1454 |

Known artefact (source video): the eyes look up or away in most frames, including every silent stretch. MuseTalk copies the upper face from the base frames, so this carries into every output. Fix: re-record with the eyes on the camera.

## Fine-tuning (LoRA on MuseTalk 1.5 UNet), Kaggle Tesla T4 (GPU 0 only)
Config: rank 32, alpha 32, lr 1e-4, batch 4, 3000 steps, losses L1 + mouth L1 + 0.01 VGG + 0.1 latent L1, seed 41.
Data: 1319 training frames (52.8 s at 25 fps) from one 1:06 phone video. Held out: 329 frames (13.2 s).
Train time: 3952.8 s = 1.10 GPU-hours at 0.76 it/s. Peak VRAM 9.7 GB.

Learning curve (fast check on the 256x256 face crop, held-out frames):

| step | val mouth L1 (lower is better) | val mouth PSNR dB (higher is better) |
|---|---|---|
| 0 (base) | 0.11896 | 21.012 |
| 500 | 0.06391 | 25.434 |
| 1000 | 0.06213 | 25.696 |
| 1500 | 0.06199 | 25.673 |
| 2000 | 0.06204 | 25.673 |
| 2500 | 0.06193 | 25.647 |
| 3000 (best by L1) | 0.06183 | 25.660 |

Most of the gain comes in the first 500-1000 steps; after that it plateaus. Training loss keeps creeping down (L1 0.058 -> 0.026) while held-out stays flat, a mild sign of fitting to the training frames.

## After = MuseTalk 1.5 + LoRA step 3000 (official held-out eval, 512x512 pasted-back video)
Same 329 held-out frames, same boxes (clamped) and same code path as the before eval.

| metric | before | after | change |
|---|---|---|---|
| mouth PSNR (dB, higher is better) | 24.309 | 31.087 | +6.78 dB |
| mouth SSIM (higher is better) | 0.841 | 0.9126 | +0.072 |
| mouth LPIPS (lower is better) | 0.1454 | 0.1116 | -23% |

30 s render with the LoRA (merged into the weights): 750 frames in 71.4 s, offline 10.5 fps (before: 10.1 fps), so no speed cost.

## Lip sync (LSE via SyncNet), first run: v1 LoRA trained on MISALIGNED audio
| video | LSE-D (lower is better) | LSE-C (higher is better) |
|---|---|---|
| before.mp4 (zero-shot) | 7.634 | 5.371 |
| after_step500 | 11.994 | 1.163 |
| after_step1000 | 10.848 | 1.785 |
| after.mp4 (step 3000) | 10.480 | 1.985 |
| real_heldout (real frames + data/audio.wav) | 7.075 | 1.956 |

Diagnosis: the phone video's audio track starts 0.256 s after the video. prep_data extracted audio.wav without that offset, so each frame was paired with audio about 6.4 frames too early. Even the real footage scores LSE-C 1.96 with that audio. The LoRA learned the wrong timing: blurrier mouth, broken sync. The higher PSNR in v1 is measured against the same misaligned pairs.
Fix: prep_data.py now extracts with `-af aresample=async=1:first_pts=0`. Checked locally: the first loud sound moves from 1.487 s to 1.743 s, which matches the silence end at 1.74 s in the source video.
Plan: v2 = same config, aligned audio. Keep v1 as the "bug" comparison.

## AV-offset check, full 66 s real video (17 Dec 2026, ~12:49 UTC)
| audio | AV offset | Min dist | Confidence |
|---|---|---|---|
| old (plain extraction) | 6 | 7.410 | 2.164 |
| fixed (aresample first_pts=0) | -1 | 7.345 | 2.232 |
Diagnosis confirmed. SyncNet confidence on real footage is about 2.2 even when aligned.

## Fine-tuning v2, aligned audio (17 Dec 2026)
Same config as v1. 3970.5 s = 1.10 GPU-h, 0.76 it/s, peak 9.7 GB. Train L1 0.0585 (step 50) to 0.0263 (step 3000).
| step | val mouth L1 | val mouth PSNR |
|---|---|---|
| 0 | 0.11972 | 20.937 |
| 500 | 0.0634 | 25.476 |
| 1000 | 0.06204 | 25.700 |
| 1500 | 0.06204 | 25.589 |
| 2000 | 0.06203 | 25.635 |
| 2500 | 0.06208 | 25.588 |
| 3000 | 0.06181 | 25.622 (best) |
After-v2 render, held-out eval and LSE: pending.

## After v2 (step 3000), 17 Dec 2026
30 s render 10.48 fps. Held-out mouth: PSNR 31.305, SSIM 0.9143, LPIPS 0.1086.
| 30 s clip | LSE-D | LSE-C |
|---|---|---|
| before | 7.634 | 5.371 |
| after_v1 | 10.480 | 1.985 |
| after_v2 | 9.963 | 2.599 |
Reading: the offset fix helped, but fine-tuning still weakens sync while improving mouth fidelity. Next: v3 with the audio cross-attention frozen (--freeze_audio_attn).

## Ditto, released weights, offline 30 s clip (18 Dec 2026, Kaggle T4, MODE=pytorch)
- Source: face.jpg (no glasses). Audio: my30s.wav (30.0 s). Output: out/ditto_pytorch_face.mp4, 750 frames, h264 + aac (ffprobe).
- **Wall time 162.52 s → RTF 5.417, ~4.6 fps.** This includes model loading.
- **Breakdown from the log:** motion diffusion `dit: 11it [00:22]`; rendering `writer: 750it [02:29, 5.01it/s]`. So the renderer, not the motion model, is the bottleneck on a T4.
- **By eye (you):** looks like you; eyes on the camera. Lip sync "okay, but not very accurate" (your words). The audio didn't play in the notebook's embedded player (greyed speaker; 16 kHz mono AAC). A 44.1 kHz stereo copy, `ditto_face_play.mp4`, plays fine.

## Ditto streaming, released weights (18 Dec 2026, Kaggle T4 GPU 0, MODE=pytorch, overlap 70, default steps)
Setup: stream.py --face ditto, real-time paced audio, my30s.wav (30 s). The fine-tune data prep was running on GPU 1 at the same time, so the CPU was shared.

| Chunk | TTFF after 1st chunk | TTFF from speech start | Sustained fps | Throughput fps | Max lag |
|---|---|---|---|---|---|
| 500 ms | 6860.2 ms | 7360.2 ms | 2.71 | 2.64 | 249.4 s |
| 200 ms | 5044.0 ms | 5244.0 ms | 2.80 | 2.74 | 241.9 s |

- Below real time (25 fps). The lag grows across the clip: 750 frames at ~2.7 fps ≈ 275 s for 30 s of audio.
- **Likely cause:** overlap 70 keeps only 10 new frames per 80-frame motion pass, so ~75 passes. Offline needed 11 (`dit: 11it`).
- **Next:** test overlap 40 and 10 steps.
| 500 ms, **overlap 40, 10 steps** | 3793.3 ms | 4293.3 ms | **5.77** | 5.61 | 103.2 s |

- Read from the Kaggle notebook screen (18 Dec 2026). Fast settings: 2.1× sustained fps and 3.1 s sooner first frame than overlap 70 / default steps.
- Now close to the T4 renderer limit (~5 fps offline writer rate). Still far below 25 fps.
- Motion quality at 10 steps: not yet checked by eye.
- **By eye (you, 18 Dec 2026):** the fast one is better. The overlap-70 run "does not have proper lip sync, and it's very slow and it feels unnatural". The fast one is better, with "a slight delay initially" (TTFF 4.3 s from speech start).
- **Decision:** overlap 40 + 10 steps become the Ditto streaming defaults (ditto_face.add_face_args).

## Lip sync, same 30 s audio (18 Dec 2026, Kaggle, eval_lse.sh; read from the notebook screen)
| Video | LSE-D ↓ | LSE-C ↑ |
|---|---|---|
| MuseTalk 1.5 before (zero-shot) | 7.634 | 5.371 |
| MuseTalk + LoRA v2 | 9.963 | 2.599 |
| **Ditto, released weights (selfie)** | **7.761** | **5.457** |
- Ditto is roughly on par with zero-shot MuseTalk: LSE-C +0.09, LSE-D +0.13 (slightly worse). It is far better than LoRA v2. The MuseTalk numbers match 17 Dec exactly (same files).

## Identity similarity, same 30 s audio (18 Dec 2026, eval_identity.py, ArcFace cosine vs 30 training frames; 30/30 refs found)
| Video | mean | min | frames scored / no face |
|---|---|---|---|
| MuseTalk before | 0.8486 | 0.7767 | 150 / 0 |
| MuseTalk + LoRA v2 | 0.9419 | 0.8985 | 150 / 0 |
| Ditto released (from selfie) | 0.6882 | 0.6369 | 150 / 0 |
- **This comparison is not fair.** MuseTalk pastes only a new mouth onto the real training-video frames, so the rest of the face is the real pixels the reference is built from. Ditto re-renders the whole head from one selfie, taken at a different time with different lighting, framing and expression. Ditto's score mixes "selfie ≠ video frame" with any identity drift.
- The fairer check (to do): reference = the selfie itself, or score Ditto before vs after the fine-tune (same source image, so the difference is the model).

## Ditto motion fine-tune: training finished (18 Dec 2026, Kaggle T4 GPU 1)
- Exit code 0. Epoch 84, global step 2016 (24 steps/epoch, batch 100, lr 2e-5, from the released lmdm_v0.4_hubert weights).
- total_loss: epoch 4 = 0.002703 → epoch 84 ≈ 0.000578 (read from screen). Speed 1.32 it/s.
- 2,478 windows from 1,319 frames (52.76 s) plus the mirrored copy.
- The GPU-hours figure is in ditto_ft/ft_config.json (printed by F2).
- Caution: train loss on 53 s of data can drop through memorisation. The held-out test (F2/F3) decides.
- From ft_config.json (F2 printout): **GPU hours 0.449** (one T4), steps 2016, frames 1319, emotion labels "reused" (taken from the earlier prep run). Checkpoints train_81–84 are 191,248,967 B each, all the same size, so none was cut short.
- Held-out renders done: ditto_pytorch_face_heldout.mp4 (before) and ditto_pytorch_face_ft_heldout.mp4 (after).

## Ditto fine-tune: before vs after, held-out 13.2 s (329 frames) never seen in training (18 Dec 2026, pasted by you)
| Metric | Before (released) | After (2016 steps) | Better is | Verdict |
|---|---|---|---|---|
| Mouth-open Pearson r vs your real mouth | 0.1806 | **-0.1335** | higher | worse |
| r at best lag | 0.3424 (lag 2) | -0.1174 (lag 3) | higher | worse |
| mae_norm | 0.4092 | 0.6011 | lower | worse |
| open_ratio (avatar ÷ real mouth opening) | 0.863 | **0.343** | ≈1.0 | worse: the mouth barely opens |
| Identity cos mean / min (30 s, same selfie) | 0.6882 / 0.6369 | 0.6959 / 0.6780 | higher | slightly better, steadier |
| LSE-C / LSE-D (30 s) | 5.457 / 7.761 | (not visible in the paste) | | pending |
- **Conclusion so far:** the full 2,016-step fine-tune overfit. It damped the mouth to about a third of your real opening and lost correlation with your speech. This is a negative result at the final checkpoint.
- Likely causes: 53 s of data, about 81 passes over heavily overlapping windows, and MSE-style diffusion loss on small data pulling toward the average (closed) mouth.
- Next: early-stopping check on the milestone checkpoints (epochs 21/42/63), choosing on held-out mouth r. That is model selection on a validation set, not on test data.

## Early-stopping check (18 Dec 2026, pasted by you)
| Held-out 13.2 s | Before | **Epoch 21 (504 steps)** | Epoch 84 (2016 steps) |
|---|---|---|---|
| Mouth r | 0.1806 | **0.2301** | -0.1335 |
| r at best lag | 0.3424 | **0.3794** | -0.1174 |
| mae_norm ↓ | 0.4092 | **0.3257** | 0.6011 |
| open_ratio (≈1) | **0.863** | 0.703 | 0.343 |

| 30 s LSE | Before | Epoch 84 |
|---|---|---|
| LSE-C ↑ | 5.457 | **0.40** |
| LSE-D ↓ | 7.761 | **12.429** |
- Epoch 84 lost lip sync almost completely (LSE-C 0.4). Epoch 21 beats the released model on 3 of 4 mouth measures; the mouth opens a bit less (0.70 vs 0.86).
- Caveat: the 13 s held-out clip was used to choose epoch 21, so it is now validation data. Independent confirmation = LSE on the 30 s audio (not used for selection).
- Checkpoints present: 21, 42, 63, 79–84.

## Independent check of epoch 21 on the 30 s audio (18 Dec 2026, read from screen)
| 30 s | Before | Epoch 21 | Epoch 84 |
|---|---|---|---|
| LSE-C ↑ | **5.457** | 0.584 | 0.40 |
| LSE-D ↓ | **7.761** | 12.096 | 12.429 |
| Identity mean / min | 0.6882 / 0.6369 | 0.6846 / 0.6559 | 0.6959 / 0.6780 |
- Held-out mouth at epoch 42: r 0.0641, r at best lag 0.2595, mae 0.4293, open_ratio 0.389.
- **Verdict:** lip sync is already lost by epoch 21 (504 steps). The small held-out mouth gain at epoch 21 does not hold up on independent audio. **The fine-tune did not improve the model.**
- Checked for a pipeline bug (Ditto train branch vs main): same HuBERT model (hubert_streaming_fix_kv.onnx), same chunking (3,5,2) and averaging, same flags as the README, and the same condition order (aud 1024 + emo 8 + eye_open 2 + eye_ball 6 + sc 63 = 1103). ref.mp4 is built from the aligned audio.wav (prep_data.py, aresample first_pts=0). No mismatch found.
- **Most likely cause:** SyncNet confidence on your *real* footage is only ~2.2 even when aligned (17 Dec AV-offset check), meaning small, hard-to-read lip movement in the close-up crop. The fine-tune pulls Ditto toward that low-articulation motion, and with 53 s of data it overshoots into near-closed mouths. The same pattern hit MuseTalk LoRA v2 (LSE-C 2.6).

## Sweep (18 Dec 2026, held-out 13.2 s, read from screen), running
| Run | Epoch (steps) | LSE-C ↑ | LSE-D ↓ | mouth r | r@lag | open ratio |
|---|---|---|---|---|---|---|
| released | 0 | 3.137 | 7.463 | 0.1806 | 0.3424 | 0.863 |
| A lr 5e-6 all | 1 (24) | 3.07 | **6.823** | **0.3276** | **0.561** | 0.623 |
- Run A trained 8 epochs in about 2.5 min (09:54:19 → 09:56:51).
| A lr 5e-6 all | 2 (48) | 2.685 | 6.465 | 0.2585 | 0.3777 | 0.522 |
| A lr 5e-6 all | 4 (96) | 2.265 | 6.384 | 0.2058 | 0.2884 | 0.578 |
| A lr 5e-6 all | 8 (192) | 2.349 | 6.606 | 0.3246 | 0.5509 | 0.648 |
| **B lr 1e-6 all** | **2 (48)** | **3.151** | 6.953 | 0.275 | 0.4778 | **0.773** |
| B lr 1e-6 all | 8 (192) | 3.014 | **6.286** | 0.2742 | 0.5296 | 0.571 |
| C lr 2e-5 cond only | 1 (24) | 2.70 | 6.812 | 0.2227 | 0.4693 | 0.597 |
| C lr 2e-5 cond only | 2 (48) | 2.301 | 6.737 | 0.2179 | 0.4333 | 0.741 |
| C lr 2e-5 cond only | 4 (96) | 1.204 | 8.562 | 0.3464 | 0.5482 | 1.307 |
| C lr 2e-5 cond only | 8 (192) | 2.044 | 7.630 | 0.290 | 0.536 | 0.975 |
- **Sweep finished 10:30:44, exit 0. Winner (by held-out LSE-C): B lr 1e-6, epoch 2 (48 steps)**, train_2.pt. Other checkpoints were deleted by the sweep.
- Run C (condition layers only) was the worst: freezing the motion prior did not help.
- B epoch 2 is the best balance: LSE-C equal to released (+0.01, within noise), LSE-D -0.51, mouth r 0.18 → 0.28, open ratio 0.77 (closest to 1 among the tuned runs). Higher learning rates trade lip-sync confidence for mouth correlation.

## Independent 30 s check of the sweep winner B e2 (lr 1e-6, 48 steps) (18 Dec 2026, pasted by you)
| 30 s (not used for selection) | Released | **B e2** | Run 1 e21 | Run 1 e84 |
|---|---|---|---|---|
| LSE-C ↑ | **5.457** | 5.075 | 0.584 | 0.40 |
| LSE-D ↓ | **7.761** | 8.157 | 12.096 | 12.429 |
| Identity mean / min | 0.6882 / 0.6369 | **0.697 / 0.6453** | 0.6846 / 0.6559 | 0.6959 / 0.6780 |
- **Verdict:** the gentle fine-tune keeps lip sync close to released (LSE-C -0.38, LSE-D +0.40) but does not beat it on independent audio. Its small held-out gains (mouth r 0.18 → 0.28, LSE-D -0.51) do not transfer to the 30 s clip. Identity is marginally higher.
- **Requirement 2 conclusion:** with 53 s of footage, motion fine-tuning gives at best a trade-off (more personal mouth movement on the held-out clip, slightly weaker generic sync). It is not a clear win. The hyper-parameter sweep turned a collapse (LSE-C 0.4) into near-parity (5.08). The released model stays the live face unless the eye check prefers B e2.
- **Eye check (you, 18 Dec 2026):** released (ditto_pytorch_face_heldout) looks better than tuned B e2. **Decision: released Ditto weights stay the live face.** B e2 is kept as the fine-tune evidence only.

## Day 3 re-run (19 Dec 2026, new Kaggle session, released Ditto)
- 30 s clip re-rendered: out/ditto_pytorch_face.mp4. Disk after Ditto env: 19G/20G (1.2 GB free); deleted MuseTalk/models → 4.9 GB free.
- Fast streaming (500 ms, overlap 40, 10 steps): TTFF 3845.4 ms after first chunk / 4345.4 ms from speech start; sustained 3.97 fps, throughput 3.88 fps.
  - This ran **while the fine-tune's data prep was running** (HuBERT ONNX on CPU with 16 threads), so the CPU was shared. Yesterday's 5.77 fps (no competing job) is the clean number; today's shows the effect of contention.
- Re-trained the sweep winner as `final_b` (lr 1e-6, 2 epochs = 48 steps, all params, full data prep). Exit 0. total_loss epoch 1 = 0.015066 → epoch 2 = 0.008994.
- final_b: 0.157 GPU-h (prep + train, one T4; from ft_config_final_b.json).
- 30 s lip sync, both rendered today: released LSE-C 5.449 / LSE-D 7.837 (yesterday 5.457 / 7.761); tuned final_b 4.969 / 8.178 (yesterday's B e2: 5.075 / 8.157). It is reproducible to within ~0.1 and the conclusion is the same: tuned is slightly below released.
- Videos: out/ditto_pytorch_face_heldout.mp4, out/ditto_pytorch_face_ft_heldout_best.mp4, out/ditto_pytorch_face_ft_best.mp4.

## Conversation loop, released vs tuned (19 Dec 2026, Kaggle 2× T4; ASR Whisper large-v3-turbo on GPU fp16; barge-in fix)
| Turn | Measure | Released | Tuned (final_b) |
|---|---|---|---|
| 1 (q1: "what am I holding and what is this used for") | heard | correct | correct |
| | reply | "You're holding a heart-shaped object which looks like a decorative item or a small toy." | same |
| | ASR | 444 ms | 399 ms |
| | LLM (Qwen2.5-VL-7B, 4-bit) first token | 3251 ms | 2052 ms |
| | TTS first audio | 6586 ms | 4286 ms |
| | first face frame | 10140 ms | 7936 ms |
| | interrupted by q2 | **True** (fixed) | True |
| | listening nods | 2 | 2 |
| 2 (q2: "I'm sorry, what color is it?") | heard | "wait sorry what color is it" (correct meaning; "I'm" → "wait") | same |
| | reply | "It's pink." | same |
| | ASR / LLM first token / TTS first audio / first frame | 286 / 1297 / 1718 / 3594 ms | 285 / 1322 / 1736 / 3671 ms |
| | listening nods | 1 | 1 |
- All times are from the end of the user's turn (the end-of-turn decision). The turn-1 LLM gap between runs (3.25 s vs 2.05 s) is the same model and prompt, so it is run-to-run variance (e.g. first-call warm-up), not a face effect. The face model only affects first-frame minus TTS (released 3.55 s, tuned 3.65 s for turn 1; 1.88 s / 1.94 s for turn 2).
- Both fixes are confirmed: the ASR now hears "color", and the barge-in now cuts the reply.
- **Eye check (you, 19 Dec 2026):**
  - Released nods **down** (correct).
  - Tuned nods **up**, and its lips look awkward while nodding/listening. Its lip sync while answering is good.
  - Both stop talking quickly when interrupted. **Overall, released looks better.**
- **Likely cause of the tuned up-nod (hypothesis, not verified):** the training video's **eyes** look up or away (Day 1 contact sheet). Its **head** tilt was never measured, so "it learned an upward head pose" is a guess. Idle head-pitch means (real −0.3°, released 5.2°, tuned 2.8°) cannot settle it until the sign convention (which direction is up) is checked. Corrected 19 Dec 2026.
- avatar_backup_day2.zip downloaded by you (19 Dec 2026).

## Idle metrics (requirement 5), 19 Dec 2026 (eval_idle.py, MediaPipe Face Landmarker; same thresholds for all)
| Video | Seconds | Blinks/min | Eyes on camera % | Head pitch std ° | Head yaw std ° | Pitch mean ° | Mouth closed % |
|---|---|---|---|---|---|---|---|
| Released Ditto, 20 s silence | 20.0 | 12.0 | 96.0 | 2.09 | 1.21 | 5.2 | 98.8 |
| Tuned final_b, 20 s silence | 20.0 | 9.0 | 97.2 | 2.42 | 0.82 | 2.8 | 98.8 |
| Your real video (talking) | 65.8 | 35.6 | 37.3 | 5.66 | 3.00 | -0.3 | 57.1 |
- Reference: Bentivoglio et al. 1997 (150 healthy adults) report about 17 blinks/min at rest and about 26 in conversation (https://pubmed.ncbi.nlm.nih.gov/9399231/). Ditto's 12/min idle is in the normal resting range, a bit low. Your 35.6/min while talking matches conversation rates in other studies (~32/min, https://pmc.ncbi.nlm.nih.gov/articles/PMC9927758/; the exact figures are as summarised by search, to re-check against the papers).
- Eye contact: Ditto holds the camera 96–97% of the time (it copies the selfie's gaze), while your real footage looks at the camera 37% of the time (the Day-1 note: the video frames look up). The idle avatar is "more attentive" than the real you; that is fine for a listener but slightly unnatural.
- Head: small natural sway (≈2° pitch, ≈1° yaw), not frozen. Mouth stays closed ~99% of idle.

## Live page, smooth playback self-test (20 Dec 2026, Kaggle 2x T4, `live_app.py --selftest q1.mp4`, released Ditto)
| Measure | Value |
|---|---|
| Clip | 7.99 s (q1) |
| End-of-turn check | 1,772 ms |
| ASR (large-v3-turbo) | 426 ms |
| LLM first words | 3,036 ms (after ASR start) |
| TTS first audio | 6,560 ms |
| Answer length | 10.6 s |
| Render speed | 5.3 fps |
| Question submitted → answer video ready | **82,998 ms** |
- Played smoothly in one go (your check). Answer voice: Kokoro af_heart, not yours.
- **Unexplained:** about 26 s pass before "thinking" (reading the clip + camera cues; only 1.8 s is the end-of-turn check). New timers `read_clip_ms` and `camera_cues_ms` will show which.
- **Bug found and fixed:** the final "done" update sent an empty video, which on the web page would clear the answer as soon as it started. It now leaves the video as it is.

### After the clip-reading fix (L1d, 20 Dec 2026)
| Measure | Before (timers run) | After |
|---|---|---|
| read_clip_ms | 21,863 | **4,050** |
| end-of-turn / camera cues / ASR | 890 / 1,185 / 407 ms | 811 / 810 / 414 ms |
| LLM first words / TTS first audio | 1,892 / 4,059 ms | 1,844 / 5,117 ms |
| Answer length / render fps | 10.6 s / 5.6 | 6.3 s / 5.4 |
| **Question → answer video** | **75,533 ms** | **40,270 ms** |
- Part of the gain is a shorter answer (6.3 s vs 10.6 s); the reply text changed after the frames shrank to 640 px. Its content isn't checked yet. The rest is clip reading (−17.8 s).
- Rendering is now the main cost: ~29 s for 6.3 s of answer (5.4 fps on a T4).
