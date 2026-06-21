from __future__ import annotations

import os
import json
from hashlib import sha256
from io import StringIO

import pytest

from src.reader.html import _helpers as html_helpers
from src.reader.html.v1 import HTML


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

    string_io = HTML("https://example.com").load_data()
    
    # Verify it's a StringIO object
    assert isinstance(string_io, StringIO)
    
    # Read the content to verify it matches expected
    content = string_io.getvalue()
    assert "Example Domain" in content
    assert "IANA-managed reserved domains" in content


@pytest.mark.skipif(not os.getenv(REAL_TEST_ENV), reason=f"set {REAL_TEST_ENV} to run live HTML tests")
def test_html_reader_fetches_real_web_page() -> None:
    string_io = HTML("https://example.com").load_data()
    
    # Verify it's a StringIO object
    assert isinstance(string_io, StringIO)
    
    # Read the content to verify it has content
    content = string_io.getvalue()
    assert len(content) > 0