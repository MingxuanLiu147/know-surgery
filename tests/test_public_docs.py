"""Keep source links in the public user guides navigable from a GitHub checkout."""

from pathlib import Path
import re
import unicodedata
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
GUIDES = [ROOT / name for name in ("README.md", "README.zh-CN.md", "webui/README.md")]
GUIDES.extend(sorted((ROOT / "docs").glob("*.md")))


def _prose(path):
    return re.sub(
        r"^```.*?^```[^\n]*", "", path.read_text(encoding="utf-8"), flags=re.S | re.M
    )


def _anchors(markdown):
    anchors = set(re.findall(r'<a\s+(?:name|id)="([^"]+)"', markdown))
    for heading in re.findall(r"^#{1,6}\s+(.+?)\s*$", markdown, re.M):
        slug = "".join(
            c
            for c in heading.lower()
            if c in " _-" or unicodedata.category(c)[0] in "LMN"
        )
        anchors.add(slug.replace(" ", "-"))
    return anchors


def test_guide_links():
    broken = []
    for source in GUIDES:
        prose = _prose(source)
        links = re.findall(r'\]\(([^\s()]+)\)|(?:src|href)="([^"]+)"', prose)
        for md_link, html_link in links:
            target = md_link or html_link
            link = urlsplit(target)
            if link.scheme or link.netloc:
                continue
            dest = (
                (source.parent / unquote(link.path)).resolve() if link.path else source
            )
            if not dest.is_relative_to(ROOT) or not dest.exists():
                broken.append((source.name, target))
            elif (
                link.fragment
                and dest.suffix == ".md"
                and unquote(link.fragment) not in _anchors(_prose(dest))
            ):
                broken.append((source.name, target))
    assert not broken, broken
