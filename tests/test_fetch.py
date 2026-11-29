import json
from pathlib import Path

import pytest
import requests
import yaml

from evo.fetch import fetch_all, fetch_config, load_models
from evo.schema import ModelRelease


SHA_ABC = "abc" + "0" * 37


class Resp:
    def __init__(self, status=200, body=None):
        self.status_code = status
        self._body = body if body is not None else {}

    def json(self):
        return self._body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))


def script(monkeypatch, handler):
    calls = []

    def fake_get(self, url, **kw):
        calls.append((url, kw))
        return handler(url, kw)

    monkeypatch.setattr(requests.Session, "get", fake_get)
    monkeypatch.setattr("evo.fetch.time.sleep", lambda s: None)
    return calls


def ok_handler(sha="a" * 40):
    def h(url, kw):
        if "/api/models/" in url:
            return Resp(200, {"sha": sha})
        return Resp(200, {"model_type": "x"})
    return h


def rel(i, repo=None):
    return ModelRelease(id=f"m{i}", family=f"M{i}", hf_repo=repo or f"org{i}/name{i}",
                        org="Org", released="2024-01", release_source="https://x.y",
                        arch_family="decoder", params_b=None)


def test_fetch_ok_pins_sha(monkeypatch):
    calls = script(monkeypatch, ok_handler(SHA_ABC))
    cfg, sha, status = fetch_config("o/n", requests.Session(), None)
    assert (cfg, sha, status) == ({"model_type": "x"}, SHA_ABC, "ok")
    assert calls[1][0] == f"https://huggingface.co/o/n/resolve/{SHA_ABC}/config.json"
    assert calls[0][1]["timeout"] == 20


def test_fetch_refused_403(monkeypatch):
    script(monkeypatch, lambda u, k: Resp(403))
    assert fetch_config("o/n", requests.Session(), None) == (None, None, "refused")


def test_fetch_refused_401(monkeypatch):
    script(monkeypatch, lambda u, k: Resp(401))
    assert fetch_config("o/n", requests.Session(), None) == (None, None, "refused")


def test_fetch_missing_404(monkeypatch):
    script(monkeypatch, lambda u, k: Resp(404))
    assert fetch_config("o/n", requests.Session(), None) == (None, None, "missing")


def test_fetch_retries_then_ok(monkeypatch):
    seq = [Resp(503), Resp(503), Resp(200, {"sha": SHA_ABC}), Resp(200, {"a": 1})]
    calls = script(monkeypatch, lambda u, k: seq.pop(0))
    cfg, sha, status = fetch_config("o/n", requests.Session(), None)
    assert status == "ok" and sha == SHA_ABC
    assert len(calls) == 4  # 3 api calls (2x 503 + ok) + 1 config


def test_fetch_gives_up_after_retries(monkeypatch):
    calls = script(monkeypatch, lambda u, k: Resp(503))
    assert fetch_config("o/n", requests.Session(), None) == (None, None, "missing")
    assert len(calls) == 4  # first try + 3 retries


def test_fetch_all_continues_after_refused(monkeypatch, tmp_path):
    def h(url, kw):
        if "org1/" in url:
            return Resp(403)
        return ok_handler(SHA_ABC)(url, kw)
    script(monkeypatch, h)
    rows = fetch_all([rel(0), rel(1), rel(2)], tmp_path, None)
    assert len(rows) == 3
    assert [r["access"] for r in rows] == ["ok", "refused", "ok"]
    assert len(list(tmp_path.glob("*.json"))) == 2
    assert (tmp_path / f"org0__name0@{SHA_ABC}.json").exists()


def test_cache_hit_skips_config_download(monkeypatch, tmp_path):
    (tmp_path / f"org0__name0@{SHA_ABC}.json").write_text('{"cached": true}')
    calls = script(monkeypatch, ok_handler(SHA_ABC))
    rows = fetch_all([rel(0)], tmp_path, None)
    assert rows[0]["access"] == "ok" and rows[0]["config_sha"] == SHA_ABC
    assert not any("/resolve/" in c[0] for c in calls)


def test_token_not_in_report(monkeypatch, tmp_path):
    calls = script(monkeypatch, ok_handler(SHA_ABC))
    rows = fetch_all([rel(0)], tmp_path, "hf_secret")
    assert "hf_secret" not in json.dumps(rows)
    assert calls[0][1]["headers"]["Authorization"] == "Bearer hf_secret"
    assert calls[0][1]["headers"]["User-Agent"] == "transformer-evolution/0.1"
    assert "hf_secret" not in "".join(p.read_text() for p in tmp_path.glob("*.json"))


def test_load_models(tmp_path):
    p = tmp_path / "m.yaml"
    p.write_text(yaml.safe_dump([{
        "id": "a", "family": "A", "hf_repo": "o/a", "org": "O", "released": "2024-02",
        "release_source": "https://x.y", "arch_family": "decoder", "params_b": None}]))
    ms = load_models(p)
    assert ms[0].params_b is None and ms[0].released.quarter == "2024Q1"


def test_load_models_error_names_id(tmp_path):
    p = tmp_path / "m.yaml"
    p.write_text(yaml.safe_dump([{"id": "bad", "family": "A"}]))
    with pytest.raises(ValueError, match="bad"):
        load_models(p)


def test_chunked_encoding_error_retries_then_ok(monkeypatch):
    seq = [requests.exceptions.ChunkedEncodingError("x"), Resp(200, {"sha": SHA_ABC}), Resp(200, {"a": 1})]

    def h(u, k):
        r = seq.pop(0)
        if isinstance(r, Exception):
            raise r
        return r
    script(monkeypatch, h)
    assert fetch_config("o/n", requests.Session(), None)[2] == "ok"


def test_persistent_request_exception_does_not_abort(monkeypatch, tmp_path):
    def h(url, kw):
        if "org0/" in url:
            raise requests.exceptions.ChunkedEncodingError("boom")
        return ok_handler(SHA_ABC)(url, kw)
    script(monkeypatch, h)
    rows = fetch_all([rel(0), rel(1)], tmp_path, None)
    assert [r["access"] for r in rows] == ["missing", "ok"]


def test_corrupt_cache_file_redownloads(monkeypatch, tmp_path):
    (tmp_path / f"org0__name0@{SHA_ABC}.json").write_text("{not json")
    calls = script(monkeypatch, ok_handler(SHA_ABC))
    rows = fetch_all([rel(0)], tmp_path, None)
    assert rows[0]["access"] == "ok"
    assert any("/resolve/" in c[0] for c in calls)
    assert json.loads((tmp_path / f"org0__name0@{SHA_ABC}.json").read_text()) == {"model_type": "x"}
    assert not list(tmp_path.glob("*.tmp"))


SHA = "a" * 40


def test_metadata_list_is_malformed(monkeypatch, tmp_path):
    script(monkeypatch, lambda u, k: Resp(200, []))
    assert fetch_config("o/n", requests.Session(), None) == (None, None, "missing")
    rows = fetch_all([rel(0)], tmp_path, None)
    assert (rows[0]["access"], rows[0]["reason"]) == ("missing", "malformed")


@pytest.mark.parametrize("sha", [None, "", "abc", "g" * 40, 123, "A" * 41])
def test_null_sha_is_malformed(monkeypatch, tmp_path, sha):
    script(monkeypatch, lambda u, k: Resp(200, {"sha": sha}) if "/api/" in u
           else Resp(200, {"a": 1}))
    rows = fetch_all([rel(0)], tmp_path, None)
    assert (rows[0]["access"], rows[0]["reason"], rows[0]["config_sha"]) == (
        "missing", "malformed", None)
    assert not list(tmp_path.glob("*.json"))


def test_config_list_is_malformed(monkeypatch, tmp_path):
    script(monkeypatch, lambda u, k: Resp(200, {"sha": SHA}) if "/api/" in u else Resp(200, []))
    rows = fetch_all([rel(0)], tmp_path, None)
    assert (rows[0]["access"], rows[0]["reason"]) == ("missing", "malformed")
    assert rows[0]["config_sha"] == SHA  # resolved sha kept for provenance
    assert not list(tmp_path.glob("*.json"))


def test_cached_list_is_cache_miss(monkeypatch, tmp_path):
    (tmp_path / f"org0__name0@{SHA}.json").write_text("[]")
    calls = script(monkeypatch, ok_handler(SHA))
    rows = fetch_all([rel(0)], tmp_path, None)
    assert rows[0]["access"] == "ok" and rows[0]["reason"] is None
    assert any("/resolve/" in c[0] for c in calls)
    assert json.loads((tmp_path / f"org0__name0@{SHA}.json").read_text()) == {"model_type": "x"}


def test_reason_field_values(monkeypatch, tmp_path):
    def h(url, kw):
        if "org0/" in url:
            return Resp(403)
        if "org1/" in url:
            return Resp(404)
        if "org2/" in url:  # repo exists, config.json absent
            return Resp(200, {"sha": SHA}) if "/api/" in url else Resp(404)
        if "org3/" in url:
            return Resp(503)
        if "org4/" in url:  # metadata ok, config keeps failing
            return Resp(200, {"sha": SHA}) if "/api/" in url else Resp(429)
        if "org5/" in url:  # repo exists, config gated
            return Resp(200, {"sha": SHA}) if "/api/" in url else Resp(401)
        return ok_handler(SHA)(url, kw)
    script(monkeypatch, h)
    rows = fetch_all([rel(i) for i in range(7)], tmp_path, None)
    got = [(r["access"], r["reason"], r["config_sha"]) for r in rows]
    assert got == [
        ("refused", "gated", None),
        ("missing", "not_found", None),
        ("missing", "no_config", SHA),
        ("missing", "retries_exhausted", None),
        ("missing", "retries_exhausted", SHA),
        ("refused", "gated", SHA),
        ("ok", None, SHA),
    ]
    assert all(r["note"] for r in rows[:6])
