"""Check that an exported PID folder is exactly the model evaluated in the paper.

Checks, in order:
1. the folder contains the model card, the NVIDIA license, the export record and
   no training checkpoint or optimizer state;
2. the export record names the expected checkpoint hash, method and step;
3. every parameter of the exported model equals the checkpoint's trained value
   after the same BF16 cast that evaluation applies (``evaluate.py`` restores the
   FP32 trained values and then casts the model to BF16);
4. the exported model runs PID's two decoding rounds on a small synthetic image
   on CPU and returns well-formed point and box outputs.

usage: python huggingface_release/verify_export.py --export DIR --checkpoint best.pt
"""

import argparse
import json
from pathlib import Path
import sys

EXPECTED = dict(
    checkpoint_sha256="a1f8da46db0b3447b59900a848b035a11aeefa5b465f7a5faf6e2e64f52aedf3",
    method="refwave",
    step=2400,
)
REQUIRED_FILES = ("README.md", "LICENSE", "config.json", "refwave_export.json", "model.safetensors.index.json")


def check_files(export: Path, expected=EXPECTED):
    missing = [name for name in REQUIRED_FILES if not (export / name).is_file()]
    if missing:
        raise SystemExit(f"Missing files in {export}: {', '.join(missing)}")
    stray = [p.name for p in export.rglob("*") if p.suffix in (".pt", ".pth", ".bin") and p.is_file()]
    if stray:
        raise SystemExit(f"Training or optimizer files must not be released: {', '.join(stray)}")
    record = json.loads((export / "refwave_export.json").read_text())
    for key, value in expected.items():
        if record.get(key) != value:
            raise SystemExit(f"refwave_export.json {key}={record.get(key)!r}, expected {value!r}")
    return record


def compare_parameters(model, trained_state, dtype):
    """Return (checked, mismatched names); names must match exactly."""
    import torch

    params = dict(model.named_parameters())
    if set(params) != set(trained_state):
        only_model = sorted(set(params) - set(trained_state))[:5]
        only_ckpt = sorted(set(trained_state) - set(params))[:5]
        raise SystemExit(f"Parameter names differ; export only: {only_model}; checkpoint only: {only_ckpt}")
    bad = []
    with torch.no_grad():
        for name, value in params.items():
            if not torch.equal(value.detach().cpu(), trained_state[name].to(dtype)):
                bad.append(name)
    return len(params), bad


def decode_smoke(model, processor, workdir: Path):
    """Run address prediction and the parallel box pass on a synthetic image."""
    from PIL import Image
    import torch
    from types import SimpleNamespace

    from refwave.class_wave import ClassPointBranch
    from refwave.decoder import AddressedCrop, GeometryDecoder
    from refwave.evaluate import CachedImageDecoder

    model.float().eval()  # CPU check; avoids software-emulated BF16
    image = workdir / "pid_release_smoke.png"
    Image.new("RGB", (112, 112), (90, 130, 160)).save(image)
    worker = SimpleNamespace(model=model, processor=processor, tokenizer=processor.tokenizer,
                             device=torch.device("cpu"), dtype=torch.float32)
    generation = dict(max_new_tokens=8, temperature=0.7, top_p=0.9,
                      repetition_penalty=1.1, generation_mode="hybrid")
    torch.manual_seed(20260908)
    with torch.inference_mode():
        points = CachedImageDecoder(worker, image_token_limit=6000, max_wave_size=2)
        branch = ClassPointBranch(
            "ship", "Point to all instances that match the following categories: ship.", 3
        )
        answers, _ = points.generate(str(image), [branch], **generation)
        if not (answers and isinstance(answers[0]["answer"], str)):
            raise SystemExit("Address prediction returned no answer")
        address = AddressedCrop(
            "0", "ship", None,
            "Locate the single ship containing point <box><500><500></box> in horizontal box format. "
            "Return None if absent.",
        )
        rows, projected = points._prepare_rows(str(image), [ClassPointBranch("0", address.question, 3)])
        prefix, suffixes = points._split_rows(rows, projected)
        cache = points._encode_prefix(prefix, projected)
        geometry = GeometryDecoder(worker, image_token_limit=6000, prefix_cache_mode="shared",
                                   geometry_prefix_mode="box_only")
        boxes = geometry._decode_shared_atomic_blocks(
            torch.tensor(prefix), [torch.tensor(s) for s in suffixes], [projected[:0]],
            cache, [address], allow_none=True,
        )
    box = boxes[0]["answer"]
    if not (box.startswith("<box>") and box.endswith("</box>")):
        raise SystemExit(f"Box pass returned a malformed answer: {box!r}")
    return answers[0]["answer"], box


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--export", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--skip-decode", action="store_true")
    args = p.parse_args(argv)

    import torch
    from refwave.train import load_base

    record = check_files(args.export)
    print("files and export record: ok", record)
    model, processor = load_base(args.export, torch.device("cpu"), 6000)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False, mmap=True)
    if saved["config"].get("tuning") != "full" or saved["config"]["method"] != "refwave":
        raise SystemExit("Expected the fully fine-tuned PID (refwave) checkpoint")
    checked, bad = compare_parameters(model, saved["trainable_state"], torch.bfloat16)
    del saved
    if bad:
        raise SystemExit(f"{len(bad)} of {checked} parameters differ, e.g. {bad[:5]}")
    print(f"parameters: all {checked} tensors equal the evaluated BF16 weights")
    if not args.skip_decode:
        point, box = decode_smoke(model, processor, args.export.parent)
        print("decode smoke: ok", repr(point[:80]), repr(box))
    print("VERIFIED", args.export)


if __name__ == "__main__":
    sys.exit(main())
