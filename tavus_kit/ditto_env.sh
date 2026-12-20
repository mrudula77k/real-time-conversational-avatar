#!/usr/bin/env bash
# Builds (once) and describes Ditto's own environment. Sourced by ditto_test.sh, and run by
# ditto_face.py before it starts the streaming worker.  Safe to run again: every step is skipped if done.
#   WORK=/kaggle/working/work MODE=pytorch bash tavus_kit/ditto_env.sh
# Prints DITTO_REPO / DITTO_PY / DITTO_ROOT / DITTO_CFG at the end (ditto_face.py reads them).
set -euo pipefail
# A notebook kernel exports MPLBACKEND=module://matplotlib_inline...; Ditto's venv has no such module and
# mediapipe imports matplotlib -> ValueError. Plain Agg for every child process.
export MPLBACKEND=Agg
WORK=${WORK:-/content/work}
MODE=${MODE:-pytorch}
D="$WORK/ditto"
mkdir -p "$D"
cd "$D"
echo "== Ditto source + isolated env (Python 3.10, torch 2.5.1 cu121, as in its environment.yaml)" >&2
[ -d ditto-talkinghead ] || git clone -q --depth 1 https://github.com/antgroup/ditto-talkinghead.git
command -v ffmpeg >/dev/null || (apt-get -qq update && apt-get -qq install -y ffmpeg) >/dev/null 2>&1 || true
pip install -q uv >&2
if [ ! -f .venv/.ok ]; then
  uv venv -q --allow-existing --python 3.10 .venv
  uv pip install -q --python .venv/bin/python torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 \
     --index-url https://download.pytorch.org/whl/cu121
  # onnxruntime-gpu, mediapipe, einops: needed by the PyTorch path (HuBERT/landmark ONNX models,
  # face_landmarker.task); Ditto's environment.yaml only covers its TensorRT path.
  uv pip install -q --python .venv/bin/python librosa tqdm filetype imageio imageio-ffmpeg \
     opencv_python_headless scikit-image cython colored polygraphy huggingface_hub \
     onnxruntime-gpu mediapipe einops
  if [ "$MODE" != pytorch ]; then
    uv pip install -q --python .venv/bin/python tensorrt==8.6.1 cuda-python
  fi
  .venv/bin/python -c "import torch, onnxruntime, mediapipe, cv2, librosa; print('ditto env ok', torch.__version__, onnxruntime.get_device())" >&2
  touch .venv/.ok
fi
PY="$D/.venv/bin/python"
"$PY" - "$MODE" >&2 <<'PY'
import sys
from huggingface_hub import snapshot_download
mode = sys.argv[1]
pat = ["ditto_cfg/*"] + {"pytorch": ["ditto_pytorch/*"], "trt": ["ditto_trt_Ampere_Plus/*"],
                         "trt_custom": ["ditto_onnx/*"]}[mode]
snapshot_download("digital-avatar/ditto-talkinghead", allow_patterns=pat,
                  local_dir="ditto-talkinghead/checkpoints")
PY
cd ditto-talkinghead
if [ "$MODE" = trt_custom ] && [ ! -d checkpoints/ditto_trt_custom ]; then
  "$PY" scripts/cvt_onnx_to_trt.py --onnx_dir ./checkpoints/ditto_onnx --trt_dir ./checkpoints/ditto_trt_custom >&2
fi
case "$MODE" in
  pytorch)    ROOT=./checkpoints/ditto_pytorch;         CFG=./checkpoints/ditto_cfg/v0.4_hubert_cfg_pytorch.pkl ;;
  trt)        ROOT=./checkpoints/ditto_trt_Ampere_Plus; CFG=./checkpoints/ditto_cfg/v0.4_hubert_cfg_trt.pkl ;;
  trt_custom) ROOT=./checkpoints/ditto_trt_custom;      CFG=./checkpoints/ditto_cfg/v0.4_hubert_cfg_trt.pkl ;;
esac
# DITTO_WEIGHTS=/path/train_N.pt: use a fine-tuned motion model (ditto_finetune.py). The config names model
# files relative to data_root ('models/lmdm_v0.4_hubert.pth', from ditto_cfg/*.pkl), so a mirror of the
# checkpoint folder with that one file swapped is all inference / the streaming worker need.
if [ -n "${DITTO_WEIGHTS:-}" ]; then
  [ -f "$DITTO_WEIGHTS" ] || { echo "DITTO_WEIGHTS not found: $DITTO_WEIGHTS" >&2; exit 1; }
  SRC_ROOT=$(readlink -f "$ROOT"); FT="$D/root_ft"
  rm -rf "$FT"; mkdir -p "$FT"
  (cd "$SRC_ROOT" && find . -type d) | while read -r d; do mkdir -p "$FT/$d"; done
  (cd "$SRC_ROOT" && find . -type f) | while read -r f; do ln -s "$SRC_ROOT/$f" "$FT/$f"; done
  rm -f "$FT/models/lmdm_v0.4_hubert.pth"; ln -s "$(readlink -f "$DITTO_WEIGHTS")" "$FT/models/lmdm_v0.4_hubert.pth"
  echo "== fine-tuned motion model: $DITTO_WEIGHTS" >&2
  ROOT="$FT"
fi
echo "DITTO_REPO=$D/ditto-talkinghead"
echo "DITTO_PY=$PY"
echo "DITTO_ROOT=$ROOT"
echo "DITTO_CFG=$CFG"
