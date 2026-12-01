#!/usr/bin/env bash
# Build the Hugging Face model folder for the PID checkpoint reported in the paper.
#
#   export WORK_ROOT=/scratch/$USER/refwave-assets   # needs ~60 GB free
#   HF_REPO=<owner>/ParallelInstanceDecoding-LocateAnything-3B bash huggingface_release/prepare.sh
#
# Steps: download the pinned Stage-2 best.pt (42.2 GB) and check its SHA-256,
# download the pinned base LocateAnything-3B if MODEL_DIR is not set, export the
# weights to BF16 safetensors, add the model card and NVIDIA license, and verify
# the folder. Nothing is uploaded; the last line prints the upload command.
# Set CHECKPOINT=/path/to/best.pt to use a copy that is already on disk.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../scripts/common.sh"

: "${HF_REPO:?Set HF_REPO to the target Hugging Face model repository, e.g. owner/ParallelInstanceDecoding-LocateAnything-3B}"
if [[ ! "$HF_REPO" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
  printf '%s\n' "HF_REPO must look like owner/name, got: $HF_REPO" >&2
  exit 2
fi

RUNS_REPO=CaseStudyRef/RefWave-Cluster-Runs
RUNS_REVISION=24d7f19e120601aada5d4b50d8ed113e6e741c43
RUN_PATH=runs/refwave_full_8gpu_s1e2_s2e2_both_ft_gpu8_ep2_v3_20260914T075320Z_9mgG6V/stage2
EXPECTED_SHA256=a1f8da46db0b3447b59900a848b035a11aeefa5b465f7a5faf6e2e64f52aedf3
BASE_REPO=nvidia/LocateAnything-3B
BASE_REVISION=c32291ca5e996f5a7a485845b4f57a233936bba0

RELEASE_ROOT="${RELEASE_ROOT:-$WORK_ROOT/hf_release}"
OUT="$RELEASE_ROOT/${HF_REPO##*/}"
if [[ -e "$OUT" ]]; then
  printf '%s\n' "$OUT already exists; remove it or set RELEASE_ROOT to a new folder." >&2
  exit 2
fi
mkdir -p "$RELEASE_ROOT"
HF_BIN="$(dirname "$PYTHON_BIN")/hf"
[[ -x "$HF_BIN" ]] || HF_BIN="$(command -v hf)"

if [[ -z "${CHECKPOINT:-}" ]]; then
  "$HF_BIN" download "$RUNS_REPO" \
    --repo-type dataset --revision "$RUNS_REVISION" \
    --include "$RUN_PATH/best.pt" "$RUN_PATH/config.json" "$RUN_PATH/done.json" \
    --local-dir "$RELEASE_ROOT/source"
  CHECKPOINT="$RELEASE_ROOT/source/$RUN_PATH/best.pt"
fi
printf 'Checking SHA-256 of %s (42.2 GB; takes a few minutes)\n' "$CHECKPOINT"
actual="$(sha256sum "$CHECKPOINT" | cut -d' ' -f1)"
if [[ "$actual" != "$EXPECTED_SHA256" ]]; then
  printf '%s\n' "Checkpoint SHA-256 $actual does not match the paper's $EXPECTED_SHA256." >&2
  exit 1
fi

if [[ -z "${MODEL_DIR:-}" ]]; then
  MODEL_DIR="$RELEASE_ROOT/LocateAnything-3B"
  "$HF_BIN" download "$BASE_REPO" \
    --revision "$BASE_REVISION" --local-dir "$MODEL_DIR"
fi
if [[ ! -f "$MODEL_DIR/LICENSE" ]]; then
  printf '%s\n' "$MODEL_DIR/LICENSE (the NVIDIA license) is missing." >&2
  exit 1
fi

CUDA_VISIBLE_DEVICES="" "$PYTHON_BIN" -m refwave.export --model "$MODEL_DIR" \
  --checkpoint "$CHECKPOINT" --output "$OUT"
sed "s|{{HF_REPO}}|$HF_REPO|g" "$HERE/MODEL_CARD.md" > "$OUT/README.md"
cp "$MODEL_DIR/LICENSE" "$OUT/LICENSE"

CUDA_VISIBLE_DEVICES="" "$PYTHON_BIN" "$HERE/verify_export.py" --export "$OUT" --checkpoint "$CHECKPOINT"
du -sh "$OUT"
printf '\nReady. Review %s/README.md, then upload with:\n' "$OUT"
printf '  hf auth login\n  hf repo create %q --repo-type model\n  hf upload %q %q . --repo-type model\n' \
  "$HF_REPO" "$HF_REPO" "$OUT"
