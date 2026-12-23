"""Check repository links and portable command-line examples without network access."""

import re
import unittest
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]


class DocumentationTest(unittest.TestCase):
    def test_local_links(self):
        guides = [ROOT / "README.md", *(ROOT / "docs").rglob("*.md"), *(ROOT / "reports").rglob("*.md")]
        for guide in guides:
            text = re.sub(r"```.*?```", "", guide.read_text(encoding="utf-8"), flags=re.S)
            for link in re.findall(r"\[[^\]\n]*\]\(([^)\s]+)\)", text):
                url = urlsplit(link)
                if url.scheme in ("https", "http", "mailto") or not url.path:
                    continue
                with self.subTest(guide=guide.name, link=link):
                    target = (guide.parent / unquote(url.path)).resolve()
                    self.assertTrue(target.is_relative_to(ROOT) and target.exists())

    def test_portable_paths(self):
        for folder, suffix in (("experiments", "*.py"), ("docs", "*.md"), ("claimbind", "*.py")):
            for path in (ROOT / folder).rglob(suffix):
                with self.subTest(path=path.relative_to(ROOT)):
                    self.assertNotRegex(
                        path.read_text(encoding="utf-8"),
                        r"(?i)(?<!\w)(?:[a-z]:[\\/]users[\\/]|/(?:data\d+|home|users)/[^/\s]+/)",
                    )
