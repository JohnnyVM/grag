from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from urllib.parse import urlparse

from src.document import Document
from src.reader import Reader

from src.reader.html import _helpers as html_helpers


class HTML(Reader):
    def __init__(self, file: str | Path, metadata: dict | None = None) -> None:
        self.file = Path(file)
        self.source = str(file)
        self.extra_metadata = metadata or {}

    def load_data(self) -> Document:
        owner_repo = self._owner_repo()
        if owner_repo:
            markdown = self._load_readme_markdown(*owner_repo)
            if markdown is not None:
                raw_bytes = markdown.encode("utf-8")
                document = Document()
                document.name = "README.md"
                document.sha256 = sha256(raw_bytes).hexdigest()
                document.mimetype = "text/markdown"
                document.source = self.source
                document.node = []
                return document

        raw_bytes, _markdown = self._load_fallback_html()
        document = Document()
        document.name = html_helpers.source_name(self.source)
        document.sha256 = sha256(raw_bytes).hexdigest()
        document.mimetype = "text/markdown"
        document.source = self.source
        document.node = []
        return document

    def _owner_repo(self) -> tuple[str, str] | None:
        parsed = urlparse(self.source)
        if "github.com" not in parsed.netloc:
            return None

        parts = [part for part in parsed.path.split("/") if part]
        if len(parts) < 2:
            return None

        return parts[0], parts[1]

    def _load_readme_markdown(self, owner: str, repo: str) -> str | None:
        repo_info = html_helpers.fetch_json(f"https://api.github.com/repos/{owner}/{repo}")
        branches = [repo_info.get("default_branch") or "main", "master"]
        candidates = ["README.md", "README.MD", "readme.md", "README"]

        for branch in dict.fromkeys(branches):
            for candidate in candidates:
                raw_url = f"https://raw.githubusercontent.com/{owner}/{repo}/{branch}/{candidate}"
                try:
                    return html_helpers.read_text(raw_url)
                except Exception:
                    continue

        return None

    def _load_fallback_html(self) -> tuple[bytes, str]:
        if html_helpers.is_url(self.source):
            raw_bytes = html_helpers.read_bytes(self.source)
            html = raw_bytes.decode("utf-8", errors="replace")
        else:
            raw_bytes = self.file.read_bytes()
            html = raw_bytes.decode("utf-8", errors="replace")

        return raw_bytes, html_helpers.html_to_markdown(html)
