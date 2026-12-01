# Hugging Face Model Release

This folder builds the Hugging Face model repository for the PID checkpoint
reported in the paper. It is for maintainers; users download the finished
model from Hugging Face instead (see the main [README](../README.md)).

| File | Purpose |
|---|---|
| `MODEL_CARD.md` | Model card; becomes the repository's `README.md`. `{{HF_REPO}}` is filled in by `prepare.sh`. |
| `prepare.sh` | Downloads, checks, exports and verifies the release folder. Uploads nothing. |
| `prepare_from_no_optimizer.sh` | Same as `prepare.sh`, but reads the 14 GB no-optimizer copy of the checkpoint; used for the published release. |
| `verify_export.py` | Confirms the exported weights are exactly the evaluated weights and that PID decoding runs. |

## What is released

Published at [shubhampatle/ParallelInstanceDecoding-LocateAnything-3B](https://huggingface.co/shubhampatle/ParallelInstanceDecoding-LocateAnything-3B) (commit `98b0621`).

- **Checkpoint:** Stage-2 `best.pt` of run
  `refwave_full_8gpu_s1e2_s2e2_both_ft_gpu8_ep2_v3_20260914T075320Z_9mgG6V`
  (update 2,400), stored in the `CaseStudyRef/RefWave-Cluster-Runs` dataset at
  revision `24d7f19e120601aada5d4b50d8ed113e6e741c43`. SHA-256
  `a1f8da46db0b3447b59900a848b035a11aeefa5b465f7a5faf6e2e64f52aedf3`, the same
  hash the paper's evaluation verified.
- **Format:** BF16 safetensors in about 4 GB shards, the LocateAnything model code
  (`trust_remote_code`), the processor and tokenizer files, `refwave_export.json`
  (checkpoint hash, method and step), the model card and the NVIDIA license.
  The 42.2 GB training checkpoint and its optimizer state are not uploaded.
- **License:** the weights derive from LocateAnything-3B and keep its NVIDIA
  non-commercial license; the code in this repository is Apache-2.0.

Evaluation restores the trained FP32 weights and then casts the whole model to
BF16. The export performs the same cast, so the released model is the model
that produced the paper's numbers; `verify_export.py` checks this tensor by tensor.

## Build

Use a machine with about 60 GB of free disk (42.2 GB checkpoint, about 7 GB base
model and about 7 GB export) and about 64 GB of RAM. No GPU is needed.

```bash
cd PID
source .venv/bin/activate            # or your Conda environment
export WORK_ROOT=/scratch/$USER/refwave-assets
HF_REPO=<owner>/ParallelInstanceDecoding-LocateAnything-3B \
  bash huggingface_release/prepare.sh
```

If `best.pt` or the base model is already on disk, add
`CHECKPOINT=/path/to/best.pt` or `MODEL_DIR=/path/to/LocateAnything-3B`; the
checkpoint's SHA-256 is still checked. The script stops at the first failed check
and ends with `VERIFIED` and the upload commands.

## Upload

Review `$WORK_ROOT/hf_release/<name>/README.md`, then:

```bash
hf auth login
hf repo create <owner>/ParallelInstanceDecoding-LocateAnything-3B --repo-type model
hf upload <owner>/ParallelInstanceDecoding-LocateAnything-3B \
  "$WORK_ROOT/hf_release/ParallelInstanceDecoding-LocateAnything-3B" . --repo-type model
```

After the upload, add the model link to the main README, the project page and
the paper.
