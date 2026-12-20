#!/usr/bin/env bash
# CORE: expressive whole-face test with Ditto (antgroup/ditto-talkinghead, Apache-2.0).
# Ditto generates expression, blinks, gaze and head motion from audio: the "like Tavus" face.
# Identity comes from ONE photo (a selfie). Its motion model can be fine-tuned on your video
# (ditto_finetune.py); set DITTO_WEIGHTS=<train_N.pt> to render with the tuned model ("_ft" in the name).
# SUFFIX=_heldout etc. keeps several renders apart.
#
#   MODE=pytorch  any NVIDIA GPU (Kaggle/Colab T4 included). Slowest, always works.
#   MODE=trt      prebuilt TensorRT engines, Ampere or newer only (Lightning A100 / L4). The fast path.
#   MODE=trt_custom  build engines from ONNX for your GPU first (try on a T4; may fail).
#
# Usage (after prep_data.py, so a frame of you exists):
#   WORK=/teamspace/studios/this_studio/work MODE=trt bash tavus_kit/ditto_test.sh /path/to/my30s.wav
# Lightning free tier: A100/H100 sessions are limited to 4 h and credits are small. Prepare everything
# on the free CPU Studio first, switch to the GPU, run this once, copy results, switch back.
set -euo pipefail
export MPLBACKEND=Agg   # see ditto_env.sh
AUDIO=${1:?usage: ditto_test.sh <16k wav>}
AUDIO=$(readlink -f "$AUDIO")
WORK=${WORK:-/content/work}
MODE=${MODE:-pytorch}
KIT=$(dirname "$(readlink -f "$0")")
D="$WORK/ditto"
mkdir -p "$D" "$WORK/out"
cd "$D"

# build/reuse Ditto's env (shared with the streaming worker); it prints DITTO_* lines on stdout
eval "$(WORK="$WORK" MODE="$MODE" bash "$KIT/ditto_env.sh" | grep '^DITTO_')"
[ -n "${DITTO_PY:-}" ] || { echo "ditto_env.sh failed: run it alone to see the error"; exit 1; }
PY="$DITTO_PY"; ROOT="$DITTO_ROOT"; CFG="$DITTO_CFG"
cd "$DITTO_REPO"

# FACE=/path/face.jpg: a camera-facing selfie (recommended; the video frames look up, and Ditto copies the
# source photo's gaze). Without FACE we fall back to the first idle frame of the prepared video.
if [ -n "${FACE:-}" ] && [ -f "$FACE" ]; then
  echo "== source photo = $FACE"
  SRC="$D/source_face.png"; python3 "$KIT/ditto_face.py" --prep "$FACE" "$SRC" --size 512; TAG=face
else
  echo "== source photo = first idle frame of your prepared video (set FACE=... to use a selfie)"
  IDLE0=$(python3 -c "import json;print(json.load(open('$WORK/data/meta.json'))['idle'][0])")
  SRC="$D/source.png"
  cp "$WORK/data/frames/$(printf '%06d' "$IDLE0").png" "$SRC"; TAG=frame
fi

[ -n "${DITTO_WEIGHTS:-}" ] && TAG="${TAG}_ft"     # fine-tuned motion model (DITTO_WEIGHTS=...)
OUT="$WORK/out/ditto_${MODE}_${TAG}${SUFFIX:-}.mp4"
echo "== run ($MODE)"
# warm-up on 3 s so model loading / engine init is not counted in the timed run
ffmpeg -y -loglevel error -i "$AUDIO" -t 3 "$D/warm.wav"
"$PY" inference.py --data_root "$ROOT" --cfg_pkl "$CFG" --audio_path "$D/warm.wav" --source_path "$SRC" \
  --output_path "$D/warm.mp4" >/dev/null 2>&1 || true
T0=$(date +%s.%N)
"$PY" inference.py --data_root "$ROOT" --cfg_pkl "$CFG" --audio_path "$AUDIO" --source_path "$SRC" --output_path "$OUT"
T1=$(date +%s.%N)

python3 - "$AUDIO" "$OUT" "$T0" "$T1" "$MODE" <<'PY'
import json, subprocess, sys
audio, out, t0, t1, mode = sys.argv[1:]
dur = lambda p: float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                              "-of", "csv=p=0", p]).decode())
gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]).decode().split("\n")[0]
wall = float(t1) - float(t0)   # includes model loading inside inference.py; offline mode, not streaming
r = dict(model="Ditto v0.4 (hubert)", mode=mode, gpu=gpu, audio_sec=round(dur(audio), 2), wall_sec=round(wall, 2),
         rtf=round(wall / dur(audio), 3), approx_fps=round(dur(audio) * 25 / wall, 1),
         note="offline inference.py; wall time includes loading. Paper's online figure: 385 ms first frame on A100.")
json.dump(r, open(out.replace(".mp4", ".json"), "w"), indent=1)
print(json.dumps(r, indent=1))
PY
echo "== done: $OUT  (score it with eval_lse.sh and eval_identity.py like the MuseTalk videos)"
