#!/usr/bin/env bash
# Requirement 4a: LSE-D (lower = better) and LSE-C (higher = better) for every .mp4 in a folder.
# Uses the official SyncNet (joonson/syncnet_python, MIT) with Wav2Lip's evaluation scripts, run in
# the separate Python 3.10 venv that setup_colab.sh created (Wav2Lip's README asks for a separate env).
#   bash tavus_kit/eval_lse.sh /content/work/out /content/work/out/lse.json
set -euo pipefail
VID_DIR=$(realpath "$1")
OUT_JSON=$(realpath -m "$2")
SYNC=${SYNC_DIR:-${WORK:-/content/work}/syncnet_python}   # WORK is set by the notebook's first cell
cd "$SYNC"
PY=.venv/bin/python
: > all_scores_named.txt
for f in "$VID_DIR"/*.mp4; do
  name=$(basename "$f")
  rm -rf tmp_dir
  $PY run_pipeline.py --videofile "$f" --reference wav2lip --data_dir tmp_dir > /dev/null 2>&1 || { echo "$name FAILED_PIPELINE" >> all_scores_named.txt; continue; }
  score=$($PY calculate_scores_real_videos.py --videofile "$f" --reference wav2lip --data_dir tmp_dir 2>/dev/null | tail -1)
  echo "$name $score" | tee -a all_scores_named.txt
done
python - "$OUT_JSON" <<'PY'
import json, sys
res = {}
for line in open("all_scores_named.txt"):
    p = line.split()
    if len(p) == 3:
        res[p[0]] = {"LSE_D": round(float(p[1]), 3), "LSE_C": round(float(p[2]), 3)}
    else:
        res[p[0]] = {"error": " ".join(p[1:])}
json.dump(res, open(sys.argv[1], "w"), indent=1)
print(json.dumps(res, indent=1))
PY
