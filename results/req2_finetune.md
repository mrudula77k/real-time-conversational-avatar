# Requirement 2: Did fine-tuning improve the result?

**Short answer: no clear win.** We fine-tuned Ditto's motion model on 53 s of the user's own video.
- The first run overfit, and lip sync collapsed.
- A hyper-parameter sweep brought it back to near-parity with the released model.
- On independent audio, the released model still has slightly better lip sync, and it looked better in the user's eye check (not blind: the videos were labelled). The tuned model's gains are small and show up only on the held-out clip.
- We report this as a measured trade-off, with the cause and the fix that would work (more and more varied footage).

All numbers were measured on Kaggle (2× Tesla T4, free tier) on 18 Dec 2026. The raw values are in `results/numbers_log.md`, and the steps and fixes are in `EXPERIMENT_LOG.md` (E13–E15).

---

## 1. What was fine-tuned

| Item | Value |
|---|---|
| Model | Ditto v0.4 (HuBERT) motion diffusion transformer "LMDM", 47.79 M params ([antgroup/ditto-talkinghead](https://github.com/antgroup/ditto-talkinghead), Apache-2.0) |
| Code | Ditto's own training code, `train` branch, commit 7aa0c1b, `MotionDiT/train.py` |
| Start weights | Released `ditto_pytorch/models/lmdm_v0.4_hubert.pth` ([HF digital-avatar/ditto-talkinghead](https://huggingface.co/digital-avatar/ditto-talkinghead)) |
| What it learns | How the face **moves** (lips, jaw, head, blinks, gaze) from audio. Appearance still comes from one selfie and the frozen renderer. |
| Flags | As in Ditto's README: `--use_sc --use_last_frame --use_last_frame_loss --use_emo --use_eye_open --use_eye_ball --audio_feat_dim 1103 --motion_feat_dim 265` |
| Optimizer | Adan, weight decay 0.02 (Ditto's default) |
| Batch, sequence | 100 windows × 80 frames (fits a 15 GB T4) |

## 2. Data

| Item | Value |
|---|---|
| Source | One phone video of the user talking (own face and voice only) |
| Training part | First 80%: 1,319 frames = 52.76 s at 25 fps, plus a mirrored copy (Ditto's `--with_flip` prep) |
| Training windows | 2,478 (one per start frame), so 24 steps per epoch |
| Held-out (selection) | Last part of the same video: 329 frames = 13.2 s, **never trained on** |
| Independent test | A separate 30 s recording (`my30s.wav`), used only for the final check, never for choosing |
| Features | Ditto's prep scripts: LivePortrait motion, HuBERT audio (`hubert_streaming_fix_kv.onnx`), MediaPipe eye state, HSEmotion labels |
| Audio alignment | Phone audio started 0.256 s late. Fixed on Day 1 (`aresample first_pts=0`); SyncNet AV offset went from 6 frames to −1. |

## 3. Runs and GPU time

| Run | Learning rate | Trains | Epochs (steps) | Wall time | Notes |
|---|---|---|---|---|---|
| Run 1 | 2e-5 | all params | 84 (2,016) | **0.449 GPU-h** (prep + train, one T4, from `ft_config.json`) | Step count copied from our MuseTalk LoRA plan: a mistake for 53 s of data (84 passes) |
| Sweep A | 5e-6 | all | 8 (192) | ~2.5 min training each | Scored at epochs 1, 2, 4, 8 |
| Sweep B | 1e-6 | all | 8 (192) | ~2.5 min | Scored at epochs 2, 8 |
| Sweep C | 2e-5 | only condition input layers (`cond_projection`, `cond_encoder`, `non_attn_cond_projection`, `norm_cond`, `null_cond`) | 8 (192) | ~2.5 min | Scored at epochs 1, 2, 4, 8 |
| **Sweep total** | | | | **~38 min wall on 2× T4** (training on GPU 1 while scoring on GPU 0; ≤ 1.3 T4-hours including all renders and scoring) | `tavus_kit/ditto_sweep.py` |

Two failed attempts before run 1 are not counted: a dtype crash at step 1, and a full disk at epoch 6. Both are fixed in the kit.

## 4. Results

### 4a. Run 1: overfitting

Training loss fell from 0.0027 (epoch 4) to 0.00058 (epoch 84), but on held-out speech the mouth got worse:

| Held-out 13.2 s | Released | Epoch 21 | Epoch 42 | Epoch 84 |
|---|---|---|---|---|
| Mouth-open correlation with the real mouth ↑ | 0.181 | 0.230 | 0.064 | −0.134 |
| Mouth opening vs real (1.0 = same) | 0.863 | 0.703 | 0.389 | 0.343 |

| Independent 30 s | Released | Epoch 21 | Epoch 84 |
|---|---|---|---|
| LSE-C ↑ | **5.457** | 0.584 | 0.40 |
| LSE-D ↓ | **7.761** | 12.096 | 12.429 |

Lip sync was already gone by epoch 21 (504 steps).

### 4b. Sweep, chosen on the held-out clip

| Run | Epoch (steps) | LSE-C ↑ | LSE-D ↓ | Mouth r ↑ | r at best lag ↑ | Mouth opening (≈1) |
|---|---|---|---|---|---|---|
| Released | 0 | 3.137 | 7.463 | 0.181 | 0.342 | 0.863 |
| A 5e-6 | 1 (24) | 3.070 | 6.823 | 0.328 | 0.561 | 0.623 |
| A 5e-6 | 2 (48) | 2.685 | 6.465 | 0.259 | 0.378 | 0.522 |
| A 5e-6 | 4 (96) | 2.265 | 6.384 | 0.206 | 0.288 | 0.578 |
| A 5e-6 | 8 (192) | 2.349 | 6.606 | 0.325 | 0.551 | 0.648 |
| **B 1e-6** | **2 (48)** | **3.151** | 6.953 | 0.275 | 0.478 | **0.773** |
| B 1e-6 | 8 (192) | 3.014 | 6.286 | 0.274 | 0.530 | 0.571 |
| C cond-only 2e-5 | 1 (24) | 2.700 | 6.812 | 0.223 | 0.469 | 0.597 |
| C cond-only 2e-5 | 2 (48) | 2.301 | 6.737 | 0.218 | 0.433 | 0.741 |
| C cond-only 2e-5 | 4 (96) | 1.204 | 8.562 | 0.346 | 0.548 | 1.307 |
| C cond-only 2e-5 | 8 (192) | 2.044 | 7.630 | 0.290 | 0.536 | 0.975 |

The selection rule was the highest held-out LSE-C, so the winner is **B, epoch 2** (48 steps at lr 1e-6).

### 4c. Independent check of the winner (30 s audio, not used for choosing)

| 30 s | Released | **Tuned (B e2)** | Change |
|---|---|---|---|
| LSE-C ↑ | **5.457** | 5.075 | −0.38 (−7%) |
| LSE-D ↓ | **7.761** | 8.157 | +0.40 (+5%) |
| Identity, ArcFace cosine vs real frames, mean / min ↑ | 0.688 / 0.637 | **0.697 / 0.645** | +0.009 |

**Eye check (user):** the released model looked better on the held-out clip.

### 4d. Before and after videos

| Video | File (Kaggle `work/out/`) |
|---|---|
| Released, held-out | `ditto_pytorch_face_heldout.mp4` |
| Tuned B e2, held-out | `ditto_pytorch_face_ft_heldout_best.mp4` |
| Released, 30 s | `ditto_pytorch_face.mp4` |
| Tuned B e2, 30 s | `ditto_pytorch_face_ft_best.mp4` |
| Run 1 final, 30 s (overfit example) | `ditto_pytorch_face_ft.mp4` |

## 5. Interpretation

- **What improved:** on the held-out clip, the tuned mouth follows the user's real mouth more closely (r 0.18 → 0.28; 0.34 → 0.48 at best lag), and LSE-D improves (7.46 → 6.95). It picked up some of the user's personal movement.
- **What got worse:** on independent audio, generic lip sync is slightly weaker (LSE-C −7%), and the mouth opens a little less wide (0.86 → 0.77 of real).
- **Learning rate dominated.** Anything stronger than 1e-6 for more than about 50 steps traded lip-sync confidence for mouth tracking, which is the start of the run-1 collapse. Freezing all but the condition layers (C) did not help and was the least stable.
- **Why the ceiling is low: the data.** SyncNet scores the user's *real* footage only about 2.2 LSE-C even with aligned audio (17 Dec AV-offset check), against about 5.5 for released Ditto's output. The close-up crop shows small lip movements. Teaching Ditto to copy that footage pulls it toward low-articulation, low-confidence motion. MuseTalk LoRA v2 hit the same wall on the same data (LSE-C 2.60), which points to the data, not either model.
- **Checked and ruled out: a pipeline bug.** Ditto's training branch and inference branch use the same HuBERT model, the same (3, 5, 2) chunking with pairwise averaging, the same condition order (aud 1024 + emo 8 + eye_open 2 + eye_ball 6 + sc 63 = 1103) and the README's flags. The released weights strict-load into the training model.

## 6. Decision and what would work

- **Live face:** released Ditto (better lip sync on independent audio, and the user preferred it). The tuned B e2 checkpoint is kept and used in a side-by-side conversation demo.
- **What would make fine-tuning pay off** (also in the 3-month plan):
  1. **3–5 minutes of varied, well-lit talking footage**, framed wider with clear articulation: 4–6× more windows and real-footage SyncNet confidence close to normal.
  2. **Keep the 1e-6 / ~50-step regime, or add a regulariser** toward the released weights (L2-SP), or mix in generic talking data, so personal style is added without forgetting general lip sync.
  3. **Select on a lip-sync score in the loop** (SyncNet on held-out renders every epoch), as the sweep does, and always confirm on separate audio.

## 7. Lessons

- Size training by **passes over the data**, not by a step count copied from another model. 2,016 steps was 84 epochs here.
- A falling training loss on a small dataset says nothing. Only held-out audio caught the collapse.
- Choose on one held-out set and confirm on another. Epoch 21 looked better on the 13 s clip and failed on the 30 s clip.
- Ditto's trainer swallows exceptions and exits 0. Our wrapper now checks for its error logs, free disk and equal checkpoint sizes.
