from __future__ import annotations

import os
import json
from hashlib import sha256
from io import StringIO

import pytest

from src.reader.github.v1 import Github
from src.reader.html import _helpers as html_helpers


REAL_TEST_ENV = "REAL_TESTS"


class _FakeResponse:
    def __init__(self, body: bytes) -> None:
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False


def test_github_reader_uses_github_readme(monkeypatch) -> None:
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

    string_io = Github("https://github.com/NirDiamant/RAG_Techniques").load_data()
    
    # Verify it's a StringIO object
    assert isinstance(string_io, StringIO)
    
    # Read the content to verify it contains expected text
    content = string_io.getvalue()
    assert "# RAG Techniques" in content


@pytest.mark.skipif(not os.getenv(REAL_TEST_ENV), reason=f"set {REAL_TEST_ENV} to run live GitHub tests")
def test_github_reader_fetches_real_github_repo() -> None:
    repo_url = "https://github.com/DopplerHQ/awesome-interview-questions"
    readme_url = "https://raw.githubusercontent.com/DopplerHQ/awesome-interview-questions/master/README.md"
    readme = html_helpers.read_text(readme_url)

    string_io = Github(repo_url).load_data()
    
    # Verify it's a StringIO object
    assert isinstance(string_io, StringIO)
    
    # Read the content to verify it has content
    content = string_io.getvalue()
    assert len(content) > 0