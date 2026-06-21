from __future__ import annotations

import json
from hashlib import sha256

from src.reader.html import _helpers as html_helpers
from src.reader.html.v1 import HTML


class _FakeResponse:
    def __init__(self, body: bytes) -> None:
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False


def test_html_reader_converts_example_dot_com(monkeypatch) -> None:
    html = (
        "<html><body><h1>Example Domain</h1>"
        '<p>This domain is for use in illustrative examples in documents.'
        ' <a href="https://www.iana.org/domains/example">IANA-managed reserved domains.</a></p>'
        "</body></html>"
    ).encode()

    def fake_urlopen(request, timeout=30):
        assert request.full_url == "https://example.com"
        return _FakeResponse(html)

    monkeypatch.setattr(html_helpers, "urlopen", fake_urlopen)

    document = HTML("https://example.com").load_data()

    assert document.name == "example.com"
    assert document.source == "https://example.com"
    assert document.sha256 == sha256(html).hexdigest()


def test_html_reader_uses_github_readme(monkeypatch) -> None:
    api_url = "https://api.github.com/repos/NirDiamant/RAG_Techniques"
    readme_url = "https://raw.githubusercontent.com/NirDiamant/RAG_Techniques/main/README.md"
    readme = "# RAG Techniques\n\nRepository readme.\n"

    def fake_urlopen(request, timeout=30):
        url = request.full_url
        if url == api_url:
            payload = {"default_branch": "main"}
            return _FakeResponse(json.dumps(payload).encode())
        if url == readme_url:
            return _FakeResponse(readme.encode())
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(html_helpers, "urlopen", fake_urlopen)

    document = HTML("https://github.com/NirDiamant/RAG_Techniques").load_data()

    assert document.name == "README.md"
    assert document.source == "https://github.com/NirDiamant/RAG_Techniques"
    assert document.sha256 == sha256(readme.encode()).hexdigest()
