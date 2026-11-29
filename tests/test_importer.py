from pathlib import Path

import yaml

from evo.fetch import load_models
from evo.importer import import_models

FIX = Path(__file__).parent / "fixtures" / "inventory_4.yaml"


def test_import_filters_and_normalises(tmp_path, capsys):
    dst = tmp_path / "models.yaml"
    n = import_models(FIX, dst)
    models = load_models(dst)
    assert n == len(models) == 2  # closed + null hf_repo dropped
    by = {m.id: m for m in models}
    assert by["bert"].arch_family == "encoder"
    multimodal = [m for m in models if m.id != "bert"][0]
    assert multimodal.arch_family == "decoder"
    raw = yaml.safe_load(dst.read_text())
    assert set(raw[0]) == {"id", "family", "hf_repo", "org", "released",
                           "release_source", "arch_family", "params_b"}


def test_import_skips_missing_release_source_and_bad_arch(tmp_path, capsys):
    src = tmp_path / "s.yaml"
    base = {"family": "F", "org": "O", "released": "2024-01", "open": True,
            "hf_repo": "o/r", "params_b": None}
    src.write_text(yaml.safe_dump([
        {**base, "id": "nosrc", "arch_family": "decoder"},
        {**base, "id": "weird", "arch_family": "ssm", "release_source": "https://x.y"},
        {**base, "id": "good", "arch_family": "encoder-decoder", "release_source": "https://x.y"},
    ]))
    dst = tmp_path / "o.yaml"
    assert import_models(src, dst) == 1
    err = capsys.readouterr().err
    assert "nosrc" in err and "weird" in err
    assert load_models(dst)[0].arch_family == "encoder-decoder"


def _inv(tmp_path, **extra):
    src = tmp_path / "inv.yaml"
    src.write_text(yaml.safe_dump([{
        "id": "opt", "family": "OPT", "org": "Meta", "released": "2022-05", "open": True,
        "hf_repo": "facebook/opt-66b", "arch_family": "decoder", "params_b": 175,
        "release_source": "https://x.y", **extra}]))
    return src


def test_override_sets_checkpoint_params_and_note(tmp_path):
    ov = tmp_path / "ov.yaml"
    ov.write_text(yaml.safe_dump({"opt": {
        "params_b": 66, "checkpoint_note": "66B is the largest public OPT checkpoint"}}))
    dst = tmp_path / "m.yaml"
    assert import_models(_inv(tmp_path), dst, overrides=ov) == 1
    (m,) = load_models(dst)
    assert m.params_b == 66 and m.checkpoint_note == "66B is the largest public OPT checkpoint"


def test_inventory_checkpoint_params_b_preferred(tmp_path):
    dst = tmp_path / "m.yaml"
    import_models(_inv(tmp_path, checkpoint_params_b=66, checkpoint_note="n"), dst)
    (m,) = load_models(dst)
    assert (m.params_b, m.checkpoint_note) == (66, "n")


def test_override_rejects_unknown_id_and_key(tmp_path):
    import pytest
    ov = tmp_path / "ov.yaml"
    ov.write_text(yaml.safe_dump({"nope": {"params_b": 1}}))
    with pytest.raises(ValueError, match="nope"):
        import_models(_inv(tmp_path), tmp_path / "m.yaml", overrides=ov)
    ov.write_text(yaml.safe_dump({"opt": {"family": "X"}}))
    with pytest.raises(ValueError, match="family"):
        import_models(_inv(tmp_path), tmp_path / "m.yaml", overrides=ov)


def test_repo_override_table_applies_to_opt():
    root = Path(__file__).parent.parent
    ov = yaml.safe_load((root / "data/model_overrides.yaml").read_text())
    assert ov["opt"]["params_b"] == 66
    (opt,) = [m for m in load_models(root / "data/models.yaml") if m.id == "opt"]
    assert opt.params_b == 66 and opt.hf_repo == "facebook/opt-66b"
    assert "175" in opt.checkpoint_note
