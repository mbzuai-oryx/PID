"""Hugging Face release helpers: folder checks, weight comparison, launchers."""

import importlib.util
import json
import os
from pathlib import Path
import subprocess

import pytest
import torch
from torch import nn

from test_simple_release import ROOT, fake_python

RELEASE = ROOT / "huggingface_release"
spec = importlib.util.spec_from_file_location("verify_export", RELEASE / "verify_export.py")
verify_export = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verify_export)


def release_folder(tmp_path, **record):
    folder = tmp_path / "PID-release"
    folder.mkdir()
    for name in verify_export.REQUIRED_FILES:
        (folder / name).write_text("{}")
    (folder / "refwave_export.json").write_text(json.dumps({**verify_export.EXPECTED, **record}))
    return folder


def test_complete_folder_passes(tmp_path):
    record = verify_export.check_files(release_folder(tmp_path))
    assert record["step"] == 2400


def test_missing_license_is_rejected(tmp_path):
    folder = release_folder(tmp_path)
    (folder / "LICENSE").unlink()
    with pytest.raises(SystemExit, match="LICENSE"):
        verify_export.check_files(folder)


@pytest.mark.parametrize("name", ["best.pt", "optimizer.bin"])
def test_training_state_is_never_released(tmp_path, name):
    folder = release_folder(tmp_path)
    (folder / name).write_text("x")
    with pytest.raises(SystemExit, match="must not be released"):
        verify_export.check_files(folder)


@pytest.mark.parametrize("field,value", [("checkpoint_sha256", "0" * 64), ("method", "standard"), ("step", 2492)])
def test_wrong_checkpoint_identity_is_rejected(tmp_path, field, value):
    with pytest.raises(SystemExit, match=field):
        verify_export.check_files(release_folder(tmp_path, **{field: value}))


def toy(seed=0):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(4, 3), nn.Linear(3, 2))
    state = {n: p.detach().float().clone() for n, p in model.named_parameters()}
    return model.to(torch.bfloat16), state


def test_export_equals_evaluated_bf16_weights():
    model, state = toy()
    assert verify_export.compare_parameters(model, state, torch.bfloat16) == (4, [])


def test_changed_weight_is_reported():
    model, state = toy()
    state["1.weight"] = state["1.weight"] + 1
    checked, bad = verify_export.compare_parameters(model, state, torch.bfloat16)
    assert checked == 4 and bad == ["1.weight"]


def test_missing_parameter_name_is_rejected():
    model, state = toy()
    del state["0.bias"]
    with pytest.raises(SystemExit, match="Parameter names differ"):
        verify_export.compare_parameters(model, state, torch.bfloat16)


def test_model_card_is_a_template_with_license_metadata():
    card = (RELEASE / "MODEL_CARD.md").read_text()
    assert card.startswith("---\nlicense: other\nlicense_name: nvidia-license\nlicense_link: LICENSE\n")
    assert "base_model: nvidia/LocateAnything-3B" in card
    assert "{{HF_REPO}}" in card
    assert "lora" not in card.lower()


@pytest.mark.parametrize("repo,code", [(None, 1), ("no-owner", 2), ("owner/bad name", 2)])
def test_prepare_requires_valid_repository_before_any_work(tmp_path, repo, code):
    env = fake_python(tmp_path)
    env.pop("HF_REPO", None)
    if repo is not None:
        env["HF_REPO"] = repo
    result = subprocess.run(["bash", str(RELEASE / "prepare.sh")], env=env, capture_output=True, text=True)
    assert result.returncode == code
    assert not Path(env["COMMAND_LOG"]).exists()
    assert not (Path(env["WORK_ROOT"]) / "hf_release").exists()


def test_evaluate_released_uses_model_folder_without_checkpoint(tmp_path):
    model = tmp_path / "PID model"
    model.mkdir()
    (model / "refwave_export.json").write_text("{}")
    env = dict(fake_python(tmp_path), MODEL_DIR=str(model))
    env.pop("METHOD", None)
    result = subprocess.run(["bash", str(ROOT / "evaluate.sh"), "2", "released"], env=env,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    command = json.loads(Path(env["COMMAND_LOG"]).read_text())
    assert command[command.index("--model") + 1] == str(model)
    assert command[command.index("--method") + 1] == "refwave"
    assert "--checkpoint" not in command
    assert command[command.index("--output") + 1].startswith(str(model / "evaluation"))


def test_evaluate_released_requires_exported_folder(tmp_path):
    env = dict(fake_python(tmp_path), MODEL_DIR=str(tmp_path / "base LA"))
    result = subprocess.run(["bash", str(ROOT / "evaluate.sh"), "2", "released"], env=env,
                            capture_output=True, text=True)
    assert result.returncode == 2
    assert "refwave_export.json" in result.stderr
    assert not Path(env["COMMAND_LOG"]).exists()


@pytest.mark.skipif(not os.getenv("LA_TEST_RUNTIME_MODEL"), reason="Optional real-weights decode check")
def test_release_decode_smoke_runs_on_real_weights(tmp_path):
    from refwave.train import load_base

    model, processor = load_base(os.environ["LA_TEST_RUNTIME_MODEL"], torch.device("cpu"), 6000)
    point, box = verify_export.decode_smoke(model, processor, tmp_path)
    assert isinstance(point, str)
    assert box.startswith("<box>") and box.endswith("</box>")
