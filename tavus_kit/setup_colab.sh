#!/usr/bin/env bash
# One-time setup on a Colab / Kaggle / Lightning GPU runtime (T4 or better). Set WORK first
# (the notebook does this per platform).
# Usage:  WORK=/kaggle/working/work bash tavus_kit/setup_colab.sh
# Installs MuseTalk 1.5 (inference + our LoRA fine-tuning), metrics tools, and weights.
# MuseTalk's own preprocessing needs mmpose/mmcv (torch 2.0.1, py3.10). We avoid it:
# tavus_kit/common.py re-implements its face crop with the `face-alignment` package.
set -euo pipefail

WORK=${WORK:-/content/work}
mkdir -p "$WORK"
cd "$WORK"

echo "== system packages"
(apt-get -qq update && apt-get -qq install -y ffmpeg) >/dev/null 2>&1 || echo "ffmpeg install skipped (may already exist)"

echo "== MuseTalk source"
[ -d MuseTalk ] || git clone --depth 1 https://github.com/TMElyralab/MuseTalk.git

echo "== python packages (use the runtime's preinstalled torch)"
pip install -q "diffusers>=0.30.2" "peft>=0.12.0" omegaconf librosa einops soundfile \
  face-alignment lpips insightface onnxruntime-gpu gdown "huggingface_hub>=0.24"
# Kaggle preinstalls an old torchao (0.10); peft >= 0.18 refuses to build LoRA layers when it finds
# torchao < 0.16. We do not use torchao, so remove it.
pip uninstall -y -q torchao || true
# transformers is preinstalled on Colab; make sure it exists elsewhere
python -c "import transformers" 2>/dev/null || pip install -q transformers

echo "== MuseTalk weights (no DWPose/mmpose needed)"
cd "$WORK/MuseTalk"
mkdir -p models/musetalkV15 models/sd-vae models/whisper models/face-parse-bisent
python - <<'PY'
from huggingface_hub import hf_hub_download
def get(repo, f, d): print(hf_hub_download(repo_id=repo, filename=f, local_dir=d))
get("TMElyralab/MuseTalk", "musetalkV15/musetalk.json", "models")
get("TMElyralab/MuseTalk", "musetalkV15/unet.pth", "models")
for f in ["config.json", "diffusion_pytorch_model.bin"]:
    get("stabilityai/sd-vae-ft-mse", f, "models/sd-vae")
for f in ["config.json", "pytorch_model.bin", "preprocessor_config.json"]:
    get("openai/whisper-tiny", f, "models/whisper")
PY
[ -f models/face-parse-bisent/79999_iter.pth ] || gdown --id 154JgKpzCPW82qINcVieuPH3fZ2e0P812 -O models/face-parse-bisent/79999_iter.pth
[ -f models/face-parse-bisent/resnet18-5c106cde.pth ] || curl -sL https://download.pytorch.org/models/resnet18-5c106cde.pth -o models/face-parse-bisent/resnet18-5c106cde.pth

echo "== LSE-C / LSE-D evaluator (syncnet_python + Wav2Lip scripts) in its own Python 3.10 venv"
cd "$WORK"
[ -d syncnet_python ] || git clone --depth 1 https://github.com/joonson/syncnet_python.git
[ -d Wav2Lip ] || git clone --depth 1 https://github.com/Rudrabha/Wav2Lip.git
cp Wav2Lip/evaluation/scores_LSE/*.py Wav2Lip/evaluation/scores_LSE/*.sh syncnet_python/
cd syncnet_python
[ -f data/syncnet_v2.model ] || bash download_model.sh
pip install -q uv
if [ ! -d .venv ]; then
  uv venv -q --python 3.10 .venv
  uv pip install -q --python .venv/bin/python "torch==2.1.2" "torchvision==0.16.2" "numpy<2" \
     "scenedetect==0.6.7.1" "opencv-python<4.9" scipy python_speech_features
fi

echo "== conversation loop: ASR, Qwen2.5-VL (vision brain), Kokoro TTS, Silero VAD, Smart Turn, MediaPipe"
(apt-get -qq install -y espeak-ng) >/dev/null 2>&1 || echo "espeak-ng install skipped"
python --version
pip install -q faster-whisper silero-vad mediapipe "transformers>=4.49" accelerate \
  bitsandbytes qwen-vl-utils "gradio>=5"   # onnxruntime-gpu (above) also runs Smart Turn on CPU
# Kokoro 0.9.x and misaki declare Requires-Python <3.13 but are pure Python; Kaggle's image is newer.
# Install them ignoring that cap, with --no-deps: misaki[en] pulls spacy-curated-transformers, whose
# thinc<9.2 pin forces an old spacy with no wheel for new Pythons (build fails). We only need the small
# spaCy English model, so install the remaining dependencies by hand with current wheels.
pip install -q spacy num2words phonemizer-fork espeakng-loader addict regex loguru
pip install -q --no-deps --ignore-requires-python "kokoro>=0.9.4" "misaki>=0.9.4"
python -m spacy download en_core_web_sm -q || echo "spacy model download failed (misaki retries at runtime)"

echo "== import check"
python - <<'PY'
import importlib
for m in ["torch", "diffusers", "peft", "face_alignment", "lpips", "insightface", "onnxruntime",
          "faster_whisper", "kokoro", "misaki", "silero_vad", "mediapipe", "transformers",
          "accelerate", "bitsandbytes", "qwen_vl_utils", "gradio"]:
    try:
        mod = importlib.import_module(m); print(f"OK   {m} {getattr(mod, '__version__', '')}")
    except Exception as e:
        print(f"FAIL {m}: {type(e).__name__}: {e}"[:200])
PY

echo "== done. GPU:"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
