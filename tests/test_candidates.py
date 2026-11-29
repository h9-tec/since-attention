from unittest.mock import Mock

import requests

from evo.candidates import candidates
from evo.schema import ModelRelease, PartialDate


def release(repo):
    return ModelRelease(id="known", family="Known", hf_repo=repo, org="Research Lab",
                        released="2026-10", release_source="https://example.org/release",
                        arch_family="decoder", params_b=None)


def repo(name, created="2026-11-15T14:30:00.000Z", downloads=1000):
    return {"id": f"lab/{name}", "createdAt": created, "downloads": downloads}


def session_for(*rows):
    session = Mock(spec=requests.Session)
    session.get.return_value.status_code = 200
    session.get.return_value.json.return_value = list(rows)
    return session


def test_new_repo_listed():
    new = repo("New")
    session = session_for(new, repo("Old", created="2026-10-31T23:59:59Z"),
                          repo("LowDownloads", downloads=999))

    assert candidates([], session, ["lab"], PartialDate("2026-11")) == [new]
    session.get.assert_called_once()
    url = session.get.call_args.args[0]
    assert url == "https://huggingface.co/api/models?author=lab&sort=createdAt&direction=-1&limit=50"


def test_quantized_excluded():
    base = repo("New")
    standalone = repo("Standalone-Instruct")
    session = session_for(
        repo("New-GGUF-extra"), repo("New-awq"), repo("New-GPTQ"), repo("New-FP8"),
        repo("New-Instruct-v2"), repo("Known-GGUF"), base, standalone,
        repo("Old-FP8"), repo("Old", created="2026-10-01T00:00:00Z", downloads=8),
    )

    assert candidates([release("lab/Known")], session, ["lab"], PartialDate("2026-11")) == [
        base, standalone,
    ]


def test_known_repo_excluded():
    new = repo("New", created="2026-11-15T00:00:01Z")
    session = session_for(repo("Known"), repo("TooEarly", created="2026-11-14T23:59:59Z"), new)

    assert candidates([release("lab/Known")], session, ["lab"], PartialDate("2026-11-15")) == [new]
