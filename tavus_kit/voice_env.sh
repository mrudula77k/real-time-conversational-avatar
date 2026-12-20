#!/usr/bin/env bash
# Builds (once) CosyVoice's own environment for cloning MY voice from a short clip of me.
# CosyVoice (FunAudioLLM, Apache-2.0 code; CosyVoice2-0.5B and Fun-CosyVoice3-0.5B weights tagged apache-2.0 on HF).
# Its README asks for Python 3.10 ("conda create -n cosyvoice -y python=3.10") and pins torch 2.3.1, so it gets
# its own venv, like Ditto's; the notebook's Python 3.13 is left alone.
#   WORK=/kaggle/working/work bash tavus_kit/voice_env.sh            (prints VOICE_* lines at the end)
# Location: VOICE_DIR, or whichever of /tmp and $WORK has more free disk (Kaggle's /kaggle/working is 20 GB).
# Left out of CosyVoice's requirements.txt on purpose (not needed to synthesise speech, and large):
#   deepspeed and tensorrt (training / TensorRT path), gradio, fastapi, uvicorn, grpcio (its web demos).
set -euo pipefail
WORK=${WORK:-/content/work}
MODEL=${VOICE_MODEL:-Fun-CosyVoice3-0.5B-2512}
free_kb() { df -Pk "$1" 2>/dev/null | awk 'NR==2{print $4}'; }
if [ -z "${VOICE_DIR:-}" ]; then
  if [ "$(free_kb /tmp)" -gt "$(free_kb "$WORK")" ]; then VOICE_DIR=/tmp/cosyvoice; else VOICE_DIR="$WORK/cosyvoice"; fi
fi
mkdir -p "$VOICE_DIR"; cd "$VOICE_DIR"
echo "== CosyVoice in $VOICE_DIR (free: $(( $(free_kb "$VOICE_DIR") / 1048576 )) GB)" >&2
export UV_CACHE_DIR="$VOICE_DIR/uv-cache"
[ -d CosyVoice ] || git clone -q --recursive https://github.com/FunAudioLLM/CosyVoice.git
(cd CosyVoice && git submodule update -q --init --recursive)
command -v sox >/dev/null || (apt-get -qq update && apt-get -qq install -y sox libsox-dev) >/dev/null 2>&1 || true
pip install -q uv >&2
if [ ! -f .venv/.ok ]; then
  uv venv -q --allow-existing --python 3.10 .venv
  grep -viE '^(deepspeed|tensorrt|gradio|fastapi|uvicorn|grpcio)' CosyVoice/requirements.txt > req_min.txt
  # openai-whisper 20231117 (pinned by CosyVoice) imports pkg_resources while building; new setuptools no longer has it
  echo "setuptools<70" > build_constraints.txt
  uv pip install -q --python .venv/bin/python --index-strategy unsafe-best-match --build-constraint build_constraints.txt -r req_min.txt >&2
  # CosyVoice's flow_matching imports pkg_resources at run time too
  uv pip install -q --python .venv/bin/python "setuptools<70" >&2
  .venv/bin/python -c "import pkg_resources, torch, torchaudio, onnxruntime; print('voice env ok', torch.__version__, torch.cuda.is_available(), onnxruntime.get_device())" >&2
  touch .venv/.ok
  rm -rf "$UV_CACHE_DIR"
fi
.venv/bin/python - "$MODEL" >&2 <<'PY'
import sys
from huggingface_hub import snapshot_download
m = sys.argv[1]
snapshot_download(f"FunAudioLLM/{m}", local_dir=f"pretrained_models/{m}")
PY
echo "VOICE_PY=$VOICE_DIR/.venv/bin/python"
echo "VOICE_REPO=$VOICE_DIR/CosyVoice"
echo "VOICE_MODEL_DIR=$VOICE_DIR/pretrained_models/$MODEL"
