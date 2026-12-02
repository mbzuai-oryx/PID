#!/usr/bin/env python3
"""Convert COCO-format detection annotations into PID training episodes.

One episode is written per image. Its query names 1, 2, 4, 8 or 12 categories:
the categories present in the image, filled up with absent categories of the
same dataset. Every box of a queried category is a target, so no target is
dropped. About one query in ten names only absent categories.

  python data_preparation/prepare_detection.py --annotations LAE-FOD/DIOR/DIOR_train.json \
      --image-root "$DATA_ROOT/DIOR" --image-prefix DIOR --dataset DIOR \
      --stage stage1 --max-targets 19 --output "$RECORDS_DIR/stage1.jsonl"
"""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from pid_records import Writer, episode, normalize_box

QUERY_SIZES = (1, 2, 4, 8, 12)


def ordered(values, seed):
    return sorted(values, key=lambda v: hashlib.sha256(f"{seed}|{v}".encode()).digest())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--annotations", type=Path, required=True, help="COCO JSON with images, annotations and categories")
    p.add_argument("--image-root", type=Path, required=True, help="folder that holds the images of this dataset")
    p.add_argument("--image-prefix", required=True, help="path of that folder relative to DATA_ROOT, stored in the records")
    p.add_argument("--dataset", required=True, help="dataset name stored in the records")
    p.add_argument("--stage", choices=("stage1", "stage2", "validation"), required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--append", action="store_true", help="add to an existing output file")
    p.add_argument("--min-targets", type=int, default=0, help="keep images with at least this many boxes")
    p.add_argument("--max-targets", type=int, help="keep images with at most this many boxes")
    p.add_argument("--keep", type=float, default=1.0, help="fraction of the selected images to keep (for replay)")
    p.add_argument("--limit", type=int, help="stop after this many episodes (for a quick check)")
    args = p.parse_args(argv)

    coco = json.loads(args.annotations.read_text())
    names = {c["id"]: c["name"] for c in coco["categories"]}
    vocabulary = sorted(set(names.values()))
    boxes = defaultdict(list)
    for a in coco["annotations"]:
        if not a.get("iscrowd"):
            boxes[a["image_id"]].append((names[a["category_id"]], a["bbox"]))
    writer = Writer(args.output, args.append)
    missing = 0
    for image in coco["images"]:
        targets = boxes.get(image["id"], [])
        count = len(targets)
        if count < args.min_targets or (args.max_targets is not None and count > args.max_targets):
            continue
        name = image["file_name"]
        seed = hashlib.sha256(f"{args.dataset}|{name}".encode()).digest()
        if int.from_bytes(seed[:4], "big") / 2 ** 32 >= args.keep:
            continue
        if not (args.image_root / name).is_file():
            missing += 1
            continue
        width, height = image["width"], image["height"]
        by_class = defaultdict(list)
        for category, (x, y, w, h) in targets:
            by_class[category].append(normalize_box([x, y, x + w, y + h], width, height))
        size = QUERY_SIZES[seed[4] % len(QUERY_SIZES)]
        present = [] if seed[5] % 10 == 0 else ordered(by_class, name)[:size]
        absent = ordered([c for c in vocabulary if c not in by_class], name)[:size - len(present)]
        query = ordered(present + absent, name + "|order")
        if not query:
            continue
        groups = [(category, by_class[category] if category in present else []) for category in query]
        writer.write(episode("detection", args.dataset, args.stage, f"{args.image_prefix}/{name}",
                             (width, height), groups, "|".join(query)))
        if args.limit and writer.episodes >= args.limit:
            break
    writer.close()
    if missing:
        print(f"{missing:,} images listed in the annotations were not found under {args.image_root} and were skipped")


if __name__ == "__main__":
    main()
