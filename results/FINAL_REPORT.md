# Open real-time conversational avatar (Tavus CVI / Nuance Labs Emma style): final report

**Author:** Mrudula. **Dates:** 17–20 Dec 2026. **Compute:** free tier only (Kaggle 2× Tesla T4). **Identity:** my own face and my own voice: the 30 s clip uses my recording; since 20 Dec the live replies can use my **cloned** voice (CosyVoice, from 14 s of my recording).
- All numbers were measured by us unless a source link says otherwise. Raw values: `results/numbers_log.md`. Diary: `EXPERIMENT_LOG.md`.
- Fine-tune details: `results/req2_finetune.md`.

---

## 1. What I built
A full conversational loop: **listen → understand (including the camera) → reply → face speaks in sync**. It can be interrupted, and it listens visibly.

| Part | Tavus name ([tavus.io/cvi](https://www.tavus.io/cvi)) | Mine (all open source) |
|---|---|---|
| Face | Phoenix: "lifelike faces, expressions, gestures… in real time" | **Ditto** v0.4 ([antgroup/ditto-talkinghead](https://github.com/antgroup/ditto-talkinghead), Apache-2.0): whole head from one selfie (lips, head motion, blinks, gaze, emotion), streamed from ≤500 ms audio chunks. Baseline: MuseTalk 1.5 + my identity LoRA (mouth only) |
| Perception | Raven: "see, hear and understand in real-time" | MediaPipe Face Landmarker cues (smile, look-away) + **Qwen2.5-VL-7B** (4-bit) on camera frames at each turn end |
| Turn-taking | Sparrow: decides "when to listen, wait, speak, and respond" | **Silero VAD + Smart Turn v3.2** end-of-turn model; barge-in stops the face |
| ASR / LLM / TTS | STT + LLM + TTS layers ([Tavus docs](https://docs.tavus.io/sections/conversational-video-interface/overview-cvi)) | faster-whisper **large-v3-turbo** (GPU) / Qwen2.5-VL-7B / **my cloned voice** (CosyVoice3 0.5B, Apache-2.0; 20 Dec) or Kokoro-82M's stock voice, clause by clause |
| Listening | — (Emma: "Interjections, nodding, backchanneling", [nuancelabs.ai](https://nuancelabs.ai)) | Ditto keeps rendering while I talk: closed mouth, expression from the camera, and a **nod at my pauses** (after ≥0.8 s of speech plus a 0.25 s pause, at most once per 2 s) |

---

## 2. Results by requirement

### R1. 30 s lip-synced clip at ≥512×512 ✅
- `out/ditto_pytorch_face.mp4`: 30.0 s, 750 frames, 512×512, my selfie driven by my own 30 s recording.
- Lip sync **LSE-C 5.449 / LSE-D 7.837** (19 Dec re-run; 18 Dec: 5.457 / 7.761).
- Baselines: `before.mp4` (MuseTalk zero-shot) and `after_v2.mp4` (MuseTalk + LoRA).

### R2. Did fine-tuning improve it? Partly, as a trade-off; not a clear win ✅ (full write-up: `results/req2_finetune.md`)
| Fine-tune | Data | Config | GPU time | Result |
|---|---|---|---|---|
| MuseTalk LoRA v2 (Day 1) | 52.8 s of my video (1,319 frames), 13.2 s held out | rank 32, lr 1e-4, batch 4, 3,000 steps | 1.10 GPU-h | Mouth reconstruction much better (held-out PSNR 24.3 → 31.1 dB); **lip sync worse** (LSE-C 5.37 → 2.60) |
| Ditto motion, run 1 | same 52.8 s + mirrored copy (2,478 windows) | lr 2e-5, batch 100, 84 epochs (2,016 steps) | 0.449 GPU-h | Overfit: 30 s LSE-C 5.46 → **0.40** |
| Ditto sweep (3 settings, 11 checkpoints) | same | lr 5e-6 / 1e-6 / condition-layers-only; 8 epochs | ≈38 min on 2× T4 | Winner: lr 1e-6, 48 steps |
| Ditto winner, re-trained 19 Dec | same | lr 1e-6, 2 epochs | 0.157 GPU-h | 30 s LSE-C 4.969 vs released 5.449; held-out mouth tracking better (r 0.18 → 0.28) |

- **Conclusion:** with 53 s of close-up footage, fine-tuning adds a little of my personal mouth movement but loses some general lip-sync accuracy.
- Eye check (mine): released looked better. Released Ditto is the live face.
- **Cause:** my real footage scores only ~2.2 LSE-C even with aligned audio (small lip movements in a close-up). Two different models hit the same ceiling on this data.

### R3. Streaming (≤500 ms chunks, progressive frames) ✅
| Setting (released Ditto, Kaggle T4, 500 ms chunks) | TTFF after 1st chunk | TTFF from speech start | Sustained fps |
|---|---|---|---|
| Default (overlap 70, default steps) | 6,860 ms | 7,360 ms | 2.71 |
| 200 ms chunks, default | 5,044 ms | 5,244 ms | 2.80 |
| **Fast (overlap 40, 10 steps): the default now** | **3,793 ms** | **4,293 ms** | **5.77** |
| Fast, with the fine-tune's data prep competing for the CPU (19 Dec) | 3,845 ms | 4,345 ms | 3.97 |

- **Honest limit:** about 6 fps on a T4 is far below 25 fps, so frames fall behind real time on long replies.
- The bottleneck is the renderer: 5 frames/s offline, while motion diffusion takes 22 s for 30 s of audio.
- Ditto's paper reports 385 ms first frame on an A100 with TensorRT; we could not test TensorRT on a T4.

### R4. LSE, identity, artefacts ✅
| 30 s clip, same audio | LSE-C ↑ | LSE-D ↓ | Identity cos ↑ (vs real frames), 18 Dec renders |
|---|---|---|---|
| MuseTalk zero-shot | 5.371 | 7.634 | 0.849 |
| MuseTalk + LoRA v2 | 2.599 | 9.963 | 0.942 |
| **Ditto released** (19 Dec re-run) | **5.449** | 7.837 | 0.688 |
| Ditto tuned (final_b, re-trained 19 Dec) | 4.969 | 8.178 | 0.697 |

- **The identity scores aren't comparable across models.** MuseTalk keeps my real video pixels except the mouth; Ditto redraws the whole head from a selfie taken in different light and framing. Ditto before vs after (same selfie) is the fair comparison: 0.688 → 0.697.
- **Dates:** LSE is from the 19 Dec re-run (`numbers_log.md`, Day 3). Identity was **not** re-measured on 19 Dec; the identity column is from the 18 Dec renders with the same settings (released weights; tuned = the same recipe, lr 1e-6 for 48 steps). On 18 Dec the LSE was 5.457 / 7.761 (released) and 5.075 / 8.157 (tuned), so the re-run moved LSE by ≤0.11. Step 8 of `notebooks/avatar_kaggle.ipynb` re-measures identity next time it runs.
- **Artefacts seen**
  - **Ditto:**
    - The inside of the mouth is invented, so teeth and tongue are soft or smeared (the selfie has a closed mouth).
    - The best lip/audio alignment is 2 frames (80 ms) late.
    - Speed: about 6 fps on a T4.
    - The tuned model nods **up** while listening, with awkward lips. My training video's eyes look up or away (observed on Day 1); whether that explains the upward nod is not verified.
  - **MuseTalk:**
    - The eyes look up or away in every frame, copied from my source video.
    - Visible paste-back seam (256 → 512).
    - The LoRA blurred sync.

### R5. Natural idle state ✅
20 s of silence, measured with MediaPipe; same thresholds for my real video:

| | Blinks/min | Eyes on camera | Head sway (pitch / yaw std) | Mouth closed |
|---|---|---|---|---|
| Ditto released, idle | 12.0 | 96% | 2.1° / 1.2° | 98.8% |
| Ditto tuned, idle | 9.0 | 97% | 2.4° / 0.8° | 98.8% |
| My real video (talking) | 35.6 | 37% | 5.7° / 3.0° | 57% |

- Resting blink rates are around 17/min, and around 26/min in conversation ([Bentivoglio et al. 1997](https://pubmed.ncbi.nlm.nih.gov/9399231/)). Ditto's idle face blinks a little less than that, holds eye contact, sways slightly and keeps the mouth closed, so it isn't frozen.
- **Listening:** 2 nods during q1 and 1 during q2. The released model nods down (correct).

### Conversation loop (q1 = "what am I holding…", q2 = an interruption, "I'm sorry, what color is it?")
| Turn | Heard | Reply | ASR | LLM 1st token | 1st audio | 1st face frame | Notes |
|---|---|---|---|---|---|---|---|
| 1 | correct | "You're holding a heart-shaped object… decorative item or a small toy." | 444 ms | 3,251 ms | 6,586 ms | 10,140 ms | **Interrupted by q2 ✅**; 2 nods |
| 2 | "wait sorry what color is it" | "It's pink." | 286 ms | 1,297 ms | 1,718 ms | 3,594 ms | 1 nod |

- Times are from the end of my turn.
- Turn 1 is slow because the vision model reads camera frames (3.3 s to first token) and the first clause is long.
- Turn 2 shows the steady state: **1.7 s to first audio, 3.6 s to first face frame** on free T4s.
- **Fixed on the way:**
  - Whisper small heard "color" as "bullet", so we switched to large-v3-turbo.
  - Barge-in didn't fire, because it was measured on rendered frames; it's now measured on played audio.

### Live webcam page (push-to-talk, `live_app.py --face ditto`)
- It ran on Kaggle behind a password-protected Gradio link and worked end to end in my browser, with webcam and microphone.
- **My verdict: it does not look good yet.**
  - **The answer plays in pieces (stop, play, stop).** It streams in 1.2 s segments, but a T4 renders Ditto at ~6 fps: about 5 s to make each 1.2 s piece, so the player runs dry.
  - **The idle face loops a 6 s clip back and forth,** so it looks like constant nodding.
  - **Push-to-talk is clunky:** record, stop, then it sends.
- **Planned fixes:**
  1. Play the answer once it's fully rendered: smooth, but a longer wait. **Built and tested 20 Dec (`--playback full`, now the default).** Self-test on q1 (Kaggle T4): the 10.6 s answer played **in one go** (my check). But it rendered at 5.3 fps, so the video appeared **83 s** after the question: about 26 s before speech recognition (still being measured), then ASR 0.4 s, first LLM words 3.0 s, first audio 6.6 s, and rendering the rest. Smooth, but far too slow for conversation on a T4.
     The ~26 s turned out to be reading the phone clip (21.9 s, a full-size re-encode); fixed (4.1 s), giving **40.3 s** for a 6.3 s answer.
  2. A longer, calm idle clip, played straight through. **Not done.**
  3. One avatar window. **Not done.**
  4. Hands-free listening (continuous mic + live turn-taking). **Not done.**
- **Added 20 Dec, and used live:**
  - **Answers in my own voice** (`VOICE=me`): CosyVoice clones it from 14 s of `me.mp4` plus its transcript. On a T4 it is 1.3× slower than real time (8.3 s of speech in 10.7 s; streamed first audio 7.5 s, vs ~0.4 s for Kokoro).
  - **Face model dropdown:** Released or Fine-tuned (final_b), same selfie. Switching restarts the face with the other weights (~100 s).
  - Measured live, with my voice: a short "Hello" turn took **26.7 s** from question to answer video (3.2 s answer, 4.9 fps).
  - Bugs found only on the live page and fixed: switching faces was blocked by Gradio's file rules; and **the page transcribed only up to my first pause**, so later parts of a question were lost (push-to-talk now uses the whole recording).
- **Remaining limits:** not real time on a T4 (answers take ~25–50 s, depending on length); recording again cancels the current answer (barge-in), so long questions are easy to cut off; still push-to-talk, with the back-and-forth idle loop.

---

## 3. What I borrowed from Tavus and Emma, and where I differ
| | Tavus CVI | Nuance Labs Emma | Mine |
|---|---|---|---|
| **My impressions from trying them** | The Tavus persona Charlie felt natural to talk to, but it missed a mouse I held still and a medicine bottle | Emma noticed the wall behind me, but struggled with small objects | Mine got the heart-shaped object and its colour right, but replies are slower and the face streams at ~6 fps (my own tests below) |
| Architecture | Separate models per job: Phoenix, Raven, Sparrow, plus STT / LLM / TTS ([docs](https://docs.tavus.io/sections/conversational-video-interface/overview-cvi)) | One "audiovisual model"; "Human conversation is a simultaneous act" ([nuancelabs.ai](https://nuancelabs.ai)) | **Borrowed Tavus's modular split**: face / perception / turn-taking / ASR / LLM / TTS, each an open model. Half-duplex: it talks or listens, and barge-in switches between them |
| Replica | "trained from a short video or a single image" ([tavus.io/cvi](https://www.tavus.io/cvi)) | not stated | **Borrowed "short video or single image"**: identity from one selfie (Ditto), with a motion fine-tune tried on 53 s of video (a trade-off, not adopted) |
| Voice | Video training "creates a voice from the video's own audio" ([Tavus docs](https://docs.tavus.io/sections/faces/which-training-path.md)); TTS via Cartesia / ElevenLabs, or your own external voice ([TTS docs](https://docs.tavus.io/sections/conversational-video-interface/persona/tts)) | not stated | **Borrowed, 20 Dec:** the live replies can speak in my voice, cloned from 14 s of my recording with CosyVoice ([repo](https://github.com/FunAudioLLM/CosyVoice), Apache-2.0; weights tagged apache-2.0). Until then the kit used Kokoro's stock voice `af_heart`, which documents no cloning ("no encoder release", [model card](https://huggingface.co/hexgrad/Kokoro-82M)); my Day-1 plan already had a clone, but the switch to Kokoro wasn't flagged. **Gap:** on a T4 my voice is 1.3× slower than real time, vs Tavus's managed TTS |
| Face speed | Phoenix: "134ms latency" (Tavus claim) | — | ~3.8 s first frame and ~6 fps on a T4 (measured): the biggest gap |
| Reply time | "~600ms" (Tavus claim, [tavus.io/cvi](https://www.tavus.io/cvi)) | "500ms is the hard floor for conversation latency" (stated goal, not a measurement) | 1.7 s to first audio, 3.6 s to first frame (turn 2, measured) |
| Perception | Raven: "<300ms" context freshness (claim) | — | Camera read at each turn end (not continuous); answered "what am I holding" and "what color" correctly |
| Listening | Sparrow decides when to listen or speak | "Interjections, nodding, backchanneling" | **Borrowed Emma's visible listening**: live face, nods at my pauses, expression from the camera. No spoken backchannels yet; nods are triggered by pauses, not by meaning |

---

## 4. With 3 months and 8 GPUs: production quality at <600 ms end to end
End to end means from when the user stops talking to the first lip-synced frame on their screen. The targets are plans, not measurements; "Today" is measured on free T4s (turn 2).

| Stage | Today (T4) | Target | How |
|---|---|---|---|
| End-of-turn | ~0.2 s pause + Smart Turn | 150–200 ms | Same models; start the LLM speculatively on likely turn ends and drop the result if the user keeps talking |
| ASR | 286 ms (batch) | 30–60 ms | Streaming ASR, so the transcript is ready at turn end |
| LLM first clause | 1.3 s (7B VLM, 4-bit, T4) | 100–150 ms | Same VLM in fp16 on vLLM on A100/H100, prefix-cached prompt, camera frames encoded *while the user talks* |
| TTS first audio | ~0.4 s after the LLM | 80–150 ms | Streaming TTS on a short first clause, my cloned voice |
| Face first frame | ~1.9 s after the audio | 40–80 ms | Ditto with TensorRT fp16 on Ampere+ (its paper: 385 ms first frame on A100 including warm-up; we target the steady state), a small first window, precomputed source features |
| Network | — | 50–80 ms | WebRTC, regional TURN, small jitter buffer |
| **Total** | **~3.6 s** | **≈450–600 ms** | Overlap every stage (streaming), don't run them back to back |

- **8 GPUs:** 2 for the VLM (tensor parallel, continuous batching); 1 for ASR, turn-taking and continuous perception (shared by many sessions); 1 for TTS; 4 for face rendering (TensorRT, batching frames across sessions).
- **Month 1, speed:**
  - WebRTC front end and per-stage timestamps (p50/p95).
  - Speculative LLM start, clause-level TTS.
  - Ditto on TensorRT at ≥25 fps.
  - Flush everything in <150 ms on barge-in.
- **Month 2, quality:**
  - Record 3–5 min of varied, well-lit, wider-framed footage per person.
  - Fine-tune Ditto's motion at lr ~1e-6 with an L2-SP regulariser toward the released weights, chosen by SyncNet on held-out renders.
  - Fix the inner mouth (selfie with lips slightly parted, or a teeth/mouth refinement pass).
  - Correct the 80 ms lag.
- **Month 3, Emma-level listening and scale:**
  - Spoken backchannels ("mm-hm") and meaning-aware nods from a duplex turn model.
  - Continuous perception (not only at turn end).
  - Load tests at N concurrent sessions.
  - Consent and identity checks before any replica is built.
- **Main risks:**
  - LLM first-token time under load.
  - Renderer speed per session.
  - Keeping lips in sync under network jitter (needs audio-clock frame timing).
  - True full-duplex behaviour needs a new model, not just tuning.

---

## 5. Lessons
1. **We started with the wrong model.** MuseTalk only redraws the mouth, which can't reach an expressive-avatar bar. We switched to Ditto on Day 2.
2. **Audio alignment matters:** the phone audio started 0.256 s late and broke the first LoRA. Found with SyncNet and fixed.
3. **Size fine-tuning by passes over the data,** not by a borrowed step count. Choose on held-out data and confirm on separate audio.
4. **Free-tier engineering:** Kaggle's 20 GB disk filled up; Ditto's trainer hides crashes; CUDA 12 libraries were missing for faster-whisper; an idle session wiped the outputs. All are fixed in the kit, and the lesson is to **download a backup before stepping away**.

## 6. What I could not verify or do
- TensorRT speed on T4 (Ditto's prebuilt engines need Ampere+).
- Sub-600 ms end to end: not reached on free GPUs; the plan above is unmeasured.
- Spoken backchannels and continuous perception.
- MimicTalk (stretch goal) was not run.
- Tavus and Emma figures are their own claims, quoted from their pages (read 19 Dec 2026).
