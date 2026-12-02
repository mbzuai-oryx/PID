# Preparing PID data

PID is trained on existing public remote-sensing datasets. This repository does
not redistribute their images or annotations. Download each dataset from its
authors, then run the scripts in this folder to convert the annotations into the
training episodes that `train_full.sh` reads. Run them from the repository root.

Each episode holds one image and one query with three kinds of supervision: the
direct-box answer (used by the baselines), the point addresses of every target,
and one box per address. Boxes are horizontal, and coordinates are integers from
0 to 1000, normalized to the image.

## Source datasets

| Used for | Dataset | Where to get it |
|---|---|---|
| Detection | DIOR, DOTAv2, FAIR1M, HRSC2016, NWPU VHR-10, Power-Plant, RSOD, xView (COCO-format annotations) | [LAE-1M](https://huggingface.co/datasets/ML4Sustain/LAE-1M) (`LAE-FOD/`), released with [LAE-DINO](https://github.com/jaychempan/LAE-DINO) |
| Detection | KFGOD | [KFGOD](https://huggingface.co/datasets/ohhan777/kfgod) (original: [DataON](https://doi.org/10.22711/idr/1101)) |
| Detection | DOTA-v1.5, SODA-A | [DOTA](https://captain-whu.github.io/DOTA/dataset.html), [SODA-A](https://shaunyuan22.github.io/SODA/) |
| Grounding | DIOR-RSVG | [DIOR-RSVG](https://github.com/ZhanYang-nwpu/RSVG-pytorch) |
| Grounding | VRSBench | [VRSBench](https://huggingface.co/datasets/xiang709/VRSBench) |

Each dataset keeps its own license and terms of use; please cite the ones you
use. DOTAv2, DIOR, DIOR-RSVG and VRSBench are also evaluation benchmarks: train
only on their training splits and keep benchmark test images out of training.

## Directory layout

Put the images under one data root. The trainer does not follow links that
leave the data root, so move or extract the image folders there.

```text
DATA_ROOT/
├── DIOR/                 images of each dataset, any folder names you like
├── DOTAv2/
├── DIOR-RSVG/
├── VRSBench/
└── records/
    ├── stage1.jsonl
    ├── stage2.jsonl
    └── validation.jsonl
```

`--image-root` is where the images are while preparing; `--image-prefix` is the
same folder relative to `DATA_ROOT` and is what the episodes store.

```bash
export DATA_ROOT="$WORK_ROOT/dataset"
export RECORDS_DIR="$DATA_ROOT/records"
```

## Detection

`prepare_detection.py` reads COCO-format annotations (`images`, `annotations`
with `bbox` as `[x, y, width, height]`, `categories`). It writes one episode per
image. The query names 1, 2, 4, 8 or 12 categories: those present in the image,
filled up with absent categories of the same dataset; about one query in ten
names only absent categories. Every box of a queried category is a target.

Stage 1 uses images with fewer than 20 boxes:

```bash
python data_preparation/prepare_detection.py \
  --annotations /path/to/LAE-1M/LAE-FOD/DIOR/DIOR_train.json \
  --image-root "$DATA_ROOT/DIOR" --image-prefix DIOR --dataset DIOR \
  --stage stage1 --max-targets 19 \
  --output "$RECORDS_DIR/stage1.jsonl"
```

Stage 2 uses the dense images (20 boxes or more) and replays about a quarter of
the Stage-1 images:

```bash
python data_preparation/prepare_detection.py \
  --annotations /path/to/LAE-1M/LAE-FOD/DIOR/DIOR_train.json \
  --image-root "$DATA_ROOT/DIOR" --image-prefix DIOR --dataset DIOR \
  --stage stage2 --min-targets 20 \
  --output "$RECORDS_DIR/stage2.jsonl"

python data_preparation/prepare_detection.py \
  --annotations /path/to/LAE-1M/LAE-FOD/DIOR/DIOR_train.json \
  --image-root "$DATA_ROOT/DIOR" --image-prefix DIOR --dataset DIOR \
  --stage stage2 --max-targets 19 --keep 0.25 \
  --output "$RECORDS_DIR/stage2.jsonl" --append
```

Repeat for every detection dataset with `--append`. Datasets whose annotations
are not in COCO format (for example oriented boxes) must first be converted to
COCO horizontal boxes. Very large images, such as the DOTA and SODA-A originals,
should be cut into tiles of about 1024 pixels before this step.

## Grounding

`prepare_grounding.py` writes one episode per referring expression and box.

DIOR-RSVG (XML annotations and the official split files):

```bash
python data_preparation/prepare_grounding.py --format dior-rsvg \
  --annotations /path/to/DIOR-RSVG/Annotations \
  --split-file /path/to/DIOR-RSVG/train.txt \
  --image-root "$DATA_ROOT/DIOR-RSVG" --image-prefix DIOR-RSVG --dataset DIOR-RSVG \
  --stage stage1 --output "$RECORDS_DIR/stage1.jsonl" --append
```

VRSBench (the per-image JSON files of `Annotations_train`):

```bash
python data_preparation/prepare_grounding.py --format vrsbench \
  --annotations /path/to/VRSBench/Annotations_train \
  --image-root "$DATA_ROOT/VRSBench" --image-prefix VRSBench --dataset VRSBench \
  --stage stage1 --output "$RECORDS_DIR/stage1.jsonl" --append
```

Any other source can be given as JSON lines with `image`, `expression` and
`box` (`[x1, y1, x2, y2]` in pixels) and `--format jsonl`.

## Validation

Training selects checkpoints by validation loss. Build `validation.jsonl` the
same way with `--stage validation` from held-out data, for example the DIOR-RSVG
`val.txt` split:

```bash
python data_preparation/prepare_grounding.py --format dior-rsvg \
  --annotations /path/to/DIOR-RSVG/Annotations \
  --split-file /path/to/DIOR-RSVG/val.txt \
  --image-root "$DATA_ROOT/DIOR-RSVG" --image-prefix DIOR-RSVG --dataset DIOR-RSVG \
  --stage validation --output "$RECORDS_DIR/validation.jsonl"
```

## Notes

- The first command for a file creates it; later commands need `--append`. Use
  `--limit` with any script for a small data-loading check.
- An image is skipped when two boxes of one category have the same centre,
  because their point addresses would coincide. The scripts print how many.
- These scripts follow the recipe used for the paper. The paper's own records
  additionally went through dataset-specific cleaning (category fixes, removal
  of benchmark-overlapping images), so rebuilt records are close to, but not
  identical with, the ones behind the reported numbers. The record counts and
  hashes of the paper's records are in [REPRODUCIBILITY.md](../docs/REPRODUCIBILITY.md).
