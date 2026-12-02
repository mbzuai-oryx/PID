#!/usr/bin/env python3
"""Download the pinned LocateAnything-3B base model. Data is prepared separately; see data_preparation/README.md."""
import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

MODEL_REVISION = "c32291ca5e996f5a7a485845b4f57a233936bba0"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--work-root", type=Path, default=Path(__file__).resolve().parents[2] / "refwave-assets"
    )
    args = p.parse_args()
    work = args.work_root.resolve()
    snapshot_download(
        "nvidia/LocateAnything-3B",
        revision=MODEL_REVISION,
        local_dir=work / "LocateAnything-3B",
        ignore_patterns=["assets/*"],
        max_workers=8,
    )
    print("Ready:", work / "LocateAnything-3B")
    print("Next: prepare the training data as described in data_preparation/README.md")


if __name__ == "__main__":
    main()
