#!/usr/bin/env python3
"""Convert referring-expression annotations into PID training episodes.

One episode is written per (image, expression, box). Three input formats:

  dior-rsvg   --annotations is the folder of DIOR-RSVG XML files
  vrsbench    --annotations is the VRSBench folder of per-image JSON files
              (Annotations_train); every object with a referring sentence is used
  jsonl       --annotations is a JSON-lines file with "image", "expression" and
              "box" ([x1, y1, x2, y2] in pixels)

  python data_preparation/prepare_grounding.py --format dior-rsvg --annotations DIOR-RSVG/Annotations \
      --image-root "$DATA_ROOT/DIOR-RSVG" --image-prefix DIOR-RSVG --dataset DIOR-RSVG \
      --split-file DIOR-RSVG/train.txt --stage stage1 --output "$RECORDS_DIR/stage1.jsonl" --append
"""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

from PIL import Image

from pid_records import Writer, episode, normalize_box


def dior_rsvg(folder, image_root):
    """Yield (image name, expression, pixel box, (width, height)), numbered as in the DIOR-RSVG split files."""
    index = 0
    for path in sorted(folder.glob("*.xml")):
        root = ET.parse(path).getroot()
        size = (int(root.findtext("size/width")), int(root.findtext("size/height")))
        for item in root.findall("object"):
            box = [int(item.findtext(f"bndbox/{k}")) for k in ("xmin", "ymin", "xmax", "ymax")]
            yield index, root.findtext("filename"), item.findtext("description"), box, size
            index += 1


def vrsbench(folder, image_root):
    for path in sorted(folder.glob("*.json")):
        name = path.stem + ".png"
        size = None
        for item in json.loads(path.read_text()).get("objects", []):
            if not item.get("referring_sentence"):
                continue
            if size is None:
                if not (image_root / name).is_file():
                    break
                with Image.open(image_root / name) as image:
                    size = image.size
            x1, y1, x2, y2 = item["obj_coord"]  # fractions of the image
            yield None, name, item["referring_sentence"], [x1 * size[0], y1 * size[1], x2 * size[0], y2 * size[1]], size


def jsonl(path, image_root):
    for line in path.open():
        if line.strip():
            row = json.loads(line)
            size = None
            if (image_root / row["image"]).is_file():
                with Image.open(image_root / row["image"]) as image:
                    size = image.size
            yield None, row["image"], row["expression"], row["box"], size


READERS = {"dior-rsvg": dior_rsvg, "vrsbench": vrsbench, "jsonl": jsonl}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--format", choices=sorted(READERS), required=True)
    p.add_argument("--annotations", type=Path, required=True)
    p.add_argument("--image-root", type=Path, required=True, help="folder that holds the images of this dataset")
    p.add_argument("--image-prefix", required=True, help="path of that folder relative to DATA_ROOT, stored in the records")
    p.add_argument("--dataset", required=True, help="dataset name stored in the records")
    p.add_argument("--stage", choices=("stage1", "stage2", "validation"), required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--append", action="store_true", help="add to an existing output file")
    p.add_argument("--split-file", type=Path, help="dior-rsvg: train.txt or val.txt with the sample numbers to keep")
    p.add_argument("--limit", type=int, help="stop after this many episodes (for a quick check)")
    args = p.parse_args(argv)

    keep = set(map(int, args.split_file.read_text().split())) if args.split_file else None
    writer = Writer(args.output, args.append)
    missing = set()
    for index, name, expression, box, size in READERS[args.format](args.annotations, args.image_root):
        if keep is not None and index not in keep:
            continue
        if not (args.image_root / name).is_file():
            missing.add(name)
            continue
        reference = " ".join(expression.split()).rstrip(".")
        writer.write(episode("grounding", args.dataset, args.stage, f"{args.image_prefix}/{name}", size,
                             [(reference, [normalize_box(box, *size)])], reference))
        if args.limit and writer.episodes >= args.limit:
            break
    writer.close()
    if missing:
        print(f"{len(missing):,} images named in the annotations were not found under {args.image_root} and were skipped")


if __name__ == "__main__":
    main()
