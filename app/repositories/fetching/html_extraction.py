"""Readable-text and metadata extraction from HTML, using the standard library only.

This is deliberately a small heuristic rather than a full readability implementation. It
parses the document into a tree, drops obvious chrome, picks the container that holds the
most prose, and renders that container as plain text with paragraph breaks preserved. The
metadata comes from declared sources in the page (Open Graph, standard meta tags, JSON-LD,
``<time>``), so nothing is inferred from the text itself.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from html.parser import HTMLParser

# Elements that never contribute prose.
SKIP_TAGS = frozenset({
    "script", "style", "noscript", "template", "svg", "canvas", "iframe", "object",
    "embed", "form", "input", "button", "select", "textarea", "label",
})
# Elements that hold site chrome rather than the document body.
BOILERPLATE_TAGS = frozenset({"nav", "header", "footer", "aside"})
# Elements that end a run of text.
BLOCK_TAGS = frozenset({
    "p", "h1", "h2", "h3", "h4", "h5", "h6", "li", "blockquote", "pre", "figcaption",
    "dd", "dt", "td", "th", "tr", "div", "section", "article", "main", "br", "hr",
    "ul", "ol", "dl", "table", "tbody", "thead", "tfoot",
})
VOID_TAGS = frozenset({
    "area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta",
    "param", "source", "track", "wbr",
})
# Containers worth scoring as the main content, in addition to the scored <div>/<section>.
ARTICLE_TAGS = frozenset({"article", "main"})

_WHITESPACE = re.compile(r"[ \t\r\f\v\u00a0]+")
_BLANK_LINES = re.compile(r"\n{3,}")


@dataclass
class _Node:
    tag: str
    attrs: dict[str, str] = field(default_factory=dict)
    children: list[_Node | str] = field(default_factory=list)
    parent: _Node | None = None

    def attr(self, name: str) -> str:
        return self.attrs.get(name, "")

    def text(self) -> str:
        parts: list[str] = []
        for child in self.children:
            if isinstance(child, str):
                parts.append(child)
            elif child.tag not in SKIP_TAGS:
                parts.append(child.text())
        return " ".join(parts)

    def iter_nodes(self):
        for child in self.children:
            if isinstance(child, _Node):
                yield child
                yield from child.iter_nodes()

    def find_all(self, *tags: str) -> list[_Node]:
        wanted = set(tags)
        return [node for node in self.iter_nodes() if node.tag in wanted]


class _TreeBuilder(HTMLParser):
    """Builds a minimal element tree and records the tags extraction needs."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.root = _Node("#document")
        self._stack: list[_Node] = [self.root]
        self._in_title = False
        self.title_parts: list[str] = []
        self.meta: dict[str, str] = {}
        self.json_ld: list[str] = []
        self._in_json_ld = False
        self._json_ld_parts: list[str] = []

    def handle_starttag(self, tag, attrs):
        attributes = {name.lower(): (value or "") for name, value in attrs}
        node = _Node(tag, attributes, parent=self._stack[-1])
        self._stack[-1].children.append(node)

        if tag == "title":
            self._in_title = True
        elif tag == "meta":
            key = attributes.get("property") or attributes.get("name") or attributes.get("itemprop")
            content = attributes.get("content")
            if key and content is not None:
                self.meta.setdefault(key.strip().lower(), content.strip())
        elif tag == "script" and attributes.get("type", "").lower() == "application/ld+json":
            self._in_json_ld = True
            self._json_ld_parts = []

        if tag not in VOID_TAGS:
            self._stack.append(node)

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag not in VOID_TAGS:
            self.handle_endtag(tag)

    def handle_endtag(self, tag):
        if tag == "title":
            self._in_title = False
        elif tag == "script" and self._in_json_ld:
            self.json_ld.append("".join(self._json_ld_parts))
            self._in_json_ld = False
            self._json_ld_parts = []
        for index in range(len(self._stack) - 1, 0, -1):
            if self._stack[index].tag == tag:
                del self._stack[index:]
                return

    def handle_data(self, data):
        if self._in_title:
            self.title_parts.append(data)
        if self._in_json_ld:
            self._json_ld_parts.append(data)
            return
        if data:
            self._stack[-1].children.append(data)


@dataclass
class ExtractedPage:
    """Everything extraction established about one page."""

    text: str = ""
    title: str | None = None
    author: str | None = None
    published_at: datetime | None = None
    site_name: str | None = None
    language: str | None = None


def extract(html: str) -> ExtractedPage:
    """Extract readable text and declared metadata from an HTML document.

    Args:
        html: Raw HTML markup

    Returns:
        Extracted text (empty when the page has no prose) and the metadata that the page
        declared. Never raises for malformed markup: the parser recovers.
    """
    builder = _TreeBuilder()
    builder.feed(html)
    builder.close()

    structured = _structured_data(builder.json_ld)
    meta = builder.meta

    title = _first_text(
        meta.get("og:title"),
        meta.get("twitter:title"),
        (
            builder.root.find_all("h1")[0].text()
            if builder.root.find_all("h1")
            else None
        ),
        "".join(builder.title_parts),
    )
    html_nodes = builder.root.find_all("html")
    language = html_nodes[0].attr("lang") or meta.get("og:locale") or None

    return ExtractedPage(
        text=_readable_text(builder.root),
        title=title,
        author=_first_text(
            meta.get("author"),
            meta.get("article:author"),
            meta.get("citation_author"),
            structured.get("author"),
        ),
        published_at=_first_date(
            meta.get("article:published_time"),
            meta.get("datepublished"),
            meta.get("date"),
            meta.get("citation_publication_date"),
            meta.get("og:article:published_time"),
            structured.get("published_at"),
            _time_element(builder.root),
        ),
        site_name=_first_text(meta.get("og:site_name"), structured.get("site_name")),
        language=language.strip() if language else None,
    )


def _first_text(*candidates: str | None) -> str | None:
    for candidate in candidates:
        if candidate and candidate.strip():
            # Titles and names can span lines in the markup; flatten them.
            return " ".join(candidate.split())
    return None


def _first_date(*candidates: str | None) -> datetime | None:
    for candidate in candidates:
        parsed = parse_date(candidate)
        if parsed is not None:
            return parsed
    return None


def _time_element(root: _Node) -> str | None:
    for node in root.find_all("time"):
        value = node.attr("datetime") or node.text()
        if value and value.strip():
            return value.strip()
    return None


def _structured_data(blocks: list[str]) -> dict[str, str]:
    """Pull the fields we use out of JSON-LD blocks, tolerating malformed ones."""
    found: dict[str, str] = {}
    for block in blocks:
        try:
            payload = json.loads(block)
        except (ValueError, TypeError):
            continue
        for item in _walk_json(payload):
            if not isinstance(item, dict):
                continue
            if "author" not in found:
                author = _json_author(item.get("author"))
                if author:
                    found["author"] = author
            if "published_at" not in found and isinstance(item.get("datePublished"), str):
                found["published_at"] = item["datePublished"]
            if "site_name" not in found and isinstance(item.get("publisher"), dict):
                name = item["publisher"].get("name")
                if isinstance(name, str) and name.strip():
                    found["site_name"] = name
    return found


def _walk_json(payload):
    """Yield dicts from a JSON-LD payload, including @graph members and lists."""
    if isinstance(payload, list):
        for item in payload:
            yield from _walk_json(item)
    elif isinstance(payload, dict):
        yield payload
        graph = payload.get("@graph")
        if graph is not None:
            yield from _walk_json(graph)


def _json_author(value) -> str | None:
    if isinstance(value, str):
        return value if value.strip() else None
    if isinstance(value, dict):
        name = value.get("name")
        return name if isinstance(name, str) and name.strip() else None
    if isinstance(value, list):
        names = [name for name in (_json_author(item) for item in value) if name]
        return ", ".join(names) if names else None
    return None


_DATE_FORMATS = (
    "%Y-%m-%dT%H:%M:%S%z",
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%dT%H:%M:%SZ",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%d",
    "%d %B %Y",
    "%B %d, %Y",
    "%d %b %Y",
    "%b %d, %Y",
)


def parse_date(raw: str | None) -> datetime | None:
    """Parse a declared date into an aware UTC datetime, or return None.

    Only declared values are parsed. A page that declares no date, or declares something
    unparsable, yields None rather than a guessed date.
    """
    if not raw:
        return None
    value = raw.strip()
    if not value:
        return None
    normalised = value.replace("Z", "+00:00") if value.endswith("Z") else value
    try:
        parsed = datetime.fromisoformat(normalised)
    except ValueError:
        parsed = None
    if parsed is None:
        for pattern in _DATE_FORMATS:
            try:
                parsed = datetime.strptime(value, pattern)
                break
            except ValueError:
                continue
    if parsed is None:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _readable_text(root: _Node) -> str:
    container = _main_container(root)
    if container is None:
        return ""
    lines: list[str] = []
    _render(container, lines)
    text = "\n".join(lines)
    text = _WHITESPACE.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    return _BLANK_LINES.sub("\n\n", text).strip()


def _main_container(root: _Node) -> _Node | None:
    body = root.find_all("body")
    scope = body[0] if body else root

    explicit = [
        node for node in scope.iter_nodes()
        if node.tag in ARTICLE_TAGS or node.attr("role").lower() == "main"
    ]
    if explicit:
        # Prefer the densest explicit container; nested <article> inside <main> is common.
        candidates = explicit
    else:
        candidates = [
            node for node in scope.iter_nodes()
            if node.tag in {"div", "section", "td"}
        ]
    if not candidates:
        return scope if scope.find_all("p", "li") else None

    return max(candidates, key=_prose_score)


def _prose_score(node: _Node) -> float:
    """Score a container by the prose it holds, discounted by link density."""
    if node.tag in SKIP_TAGS:
        return -1.0
    paragraphs = [
        child for child in node.iter_nodes()
        if child.tag in {"p", "li", "blockquote", "pre", "h1", "h2", "h3", "dd"}
        and child.tag not in SKIP_TAGS
    ]
    prose = sum(len(_collapse(child.text()).strip()) for child in paragraphs)
    if prose == 0:
        return -1.0
    total = len(_collapse(node.text()))
    link_chars = sum(
        len(_collapse(link.text())) for link in node.find_all("a")
    )
    density = min(link_chars / total, 1.0) if total else 0.0
    return prose * (1.0 - density)


def _render(node: _Node, lines: list[str]) -> None:
    """Append rendered text for a node, one list entry per block."""
    if node.tag in SKIP_TAGS or node.tag in BOILERPLATE_TAGS:
        return
    if node.tag == "pre":
        content = node.text().strip("\n")
        if content.strip():
            lines.extend(content.splitlines())
        return

    block = node.tag in BLOCK_TAGS
    if block:
        buffer: list[str] = []
        for child in node.children:
            if isinstance(child, str):
                if child.strip():
                    buffer.append(child)
            elif child.tag in VOID_TAGS or child.tag in BLOCK_TAGS or child.tag in BOILERPLATE_TAGS:
                # Flush inline text before descending so paragraph order is preserved.
                _flush(buffer, lines)
                _render(child, lines)
            else:
                buffer.append(child.text())
        _flush(buffer, lines)
    else:
        _flush([node.text()], lines)


def _flush(buffer: list[str], lines: list[str]) -> None:
    # Source newlines inside a paragraph are line wrapping, not structure: collapse them so
    # one paragraph becomes one line of output.
    text = " ".join(" ".join(buffer).split())
    if text:
        lines.append(text)


def _collapse(value: str) -> str:
    return _WHITESPACE.sub(" ", value)
