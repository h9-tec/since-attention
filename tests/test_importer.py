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
