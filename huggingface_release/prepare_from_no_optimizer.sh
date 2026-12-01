#!/usr/bin/env bash
# Build the Hugging Face model folder from the no-optimizer copy of the PID
# checkpoint (14 GB) instead of the 42.2 GB training checkpoint. Use this when the
# machine cannot hold the full checkpoint. Uploads nothing.
#
#   HF_REPO=<owner>/ParallelInstanceDecoding-LocateAnything-3B \
#   NO_OPTIMIZER_DIR=/path/to/PID_final_step2400_no_optimizer \
#   MODEL_DIR=/path/to/LocateAnything-3B   RELEASE_ROOT=/path/with/8GB \
#     bash huggingface_release/prepare_from_no_optimizer.sh
#
# NO_OPTIMIZER_DIR holds best_no_optimizer.pt and EXPORT.json: the training
# checkpoint with only the optimizer state removed, FP32 weights unchanged.
# The script checks the file's SHA-256 and that EXPORT.json names the paper's
# training checkpoint, then exports and verifies exactly as prepare.sh does.
# MODEL_DIR must be nvidia/LocateAnything-3B at revision
# c32291ca5e996f5a7a485845b4f57a233936bba0.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(dirname "$HERE")"
PYTHON_BIN="${PYTHON_BIN:-$REPO/.venv/bin/python}"
: "${HF_REPO:?Set HF_REPO, e.g. owner/ParallelInstanceDecoding-LocateAnything-3B}"
: "${NO_OPTIMIZER_DIR:?Set NO_OPTIMIZER_DIR}" "${MODEL_DIR:?Set MODEL_DIR}" "${RELEASE_ROOT:?Set RELEASE_ROOT}"
SOURCE_SHA256=a1f8da46db0b3447b59900a848b035a11aeefa5b465f7a5faf6e2e64f52aedf3
NO_OPTIMIZER_SHA256=a56d951e86265bfdb90b60f42b118a791ff833da572caacc2b8bc515b2512900
CHECKPOINT="$NO_OPTIMIZER_DIR/best_no_optimizer.pt"
OUT="$RELEASE_ROOT/${HF_REPO##*/}"
[[ ! -e "$OUT" ]] || { echo "$OUT already exists" >&2; exit 2; }
[[ -f "$MODEL_DIR/LICENSE" ]] || { echo "$MODEL_DIR/LICENSE (the NVIDIA license) is missing." >&2; exit 1; }

actual="$(sha256sum "$CHECKPOINT" | cut -d' ' -f1)"
[[ "$actual" == "$NO_OPTIMIZER_SHA256" ]] || { echo "SHA-256 $actual != $NO_OPTIMIZER_SHA256" >&2; exit 1; }
grep -q "\"source_sha256\": \"$SOURCE_SHA256\"" "$NO_OPTIMIZER_DIR/EXPORT.json" \
  || { echo "EXPORT.json does not name the paper's training checkpoint" >&2; exit 1; }

export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"
CUDA_VISIBLE_DEVICES="" "$PYTHON_BIN" -m refwave.export --model "$MODEL_DIR" \
  --checkpoint "$CHECKPOINT" --output "$OUT"
# Record the training checkpoint as the source, and the file actually read.
"$PYTHON_BIN" - "$OUT/refwave_export.json" "$SOURCE_SHA256" "$NO_OPTIMIZER_SHA256" <<'PY'
import json, sys
path, source, read = sys.argv[1:]
record = json.load(open(path))
assert record["checkpoint_sha256"] == read, record
record["checkpoint_sha256"] = source
record["exported_from"] = dict(
    sha256=read,
    note="No-optimizer copy of the training checkpoint: optimizer state removed, FP32 weights unchanged.",
)
json.dump(record, open(path, "w"), indent=1)
PY
sed "s|{{HF_REPO}}|$HF_REPO|g" "$HERE/MODEL_CARD.md" > "$OUT/README.md"
cp "$MODEL_DIR/LICENSE" "$OUT/LICENSE"
CUDA_VISIBLE_DEVICES="" "$PYTHON_BIN" "$HERE/verify_export.py" --export "$OUT" --checkpoint "$CHECKPOINT"
du -sh "$OUT"
