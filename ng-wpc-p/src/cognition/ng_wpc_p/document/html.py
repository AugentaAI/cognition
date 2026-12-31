"""Local HTML prose extraction, with an explicit main/article/body policy.

This is a static decoder, not a browser: external resources, CSS selectors and JavaScript
are never evaluated. Semantic landmarks and explicit hiding are the supported signals.
"""
from __future__ import annotations

import codecs
import re
from dataclasses import dataclass, field
from email.message import Message
from html.parser import HTMLParser


@dataclass
class _Element:
    tag: str
    attrs: dict[str, str | None] = field(default_factory=dict)
    children: list = field(default_factory=list)


_VOID = frozenset({"area", "base", "br", "col", "embed", "hr", "img", "input", "link",
                   "meta", "param", "source", "track", "wbr"})
_SKIP = frozenset({"head", "script", "style", "nav", "footer", "aside", "template",
                   "noscript", "svg", "canvas"})
_BLOCK = frozenset({"address", "article", "blockquote", "dd", "div", "dl", "dt", "fieldset",
                    "figcaption", "figure", "h1", "h2", "h3", "h4", "h5", "h6", "header",
                    "hr", "li", "main", "ol", "p", "pre", "section", "table", "tr", "ul"})
_HIDDEN_STYLE = re.compile(r"(?:^|;)\s*(?:display\s*:\s*none|visibility\s*:\s*hidden)\s*(?:!important\s*)?(?:;|$)", re.I)


def _hidden(node: _Element) -> bool:
    return (node.tag in _SKIP or "hidden" in node.attrs or
            (node.attrs.get("role") or "").strip().lower() in {"navigation", "contentinfo", "complementary"} or
            (node.attrs.get("aria-hidden") or "").strip().lower() == "true" or
            bool(_HIDDEN_STYLE.search(node.attrs.get("style") or "")))


class _Tree(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.root = _Element("root")
        self.stack = [self.root]

    def _close_implicit(self, tags, boundaries):
        for index in range(len(self.stack) - 1, 0, -1):
            tag = self.stack[index].tag
            if tag in tags:
                del self.stack[index:]
                return
            if tag in boundaries:
                return

    def handle_starttag(self, tag, attrs):
        # Close the matching ancestor AND its descendants. Scope boundaries keep a
        # nested table/list from closing an outer cell/item with the same tag.
        if tag in _BLOCK:
            self._close_implicit({"p"}, {"table", "td", "th", "ul", "ol", "li"})
        if tag == "li":
            self._close_implicit({"li"}, {"ul", "ol"})
        elif tag in {"td", "th"}:
            self._close_implicit({"td", "th"}, {"tr", "table"})
        elif tag == "tr":
            self._close_implicit({"tr"}, {"table"})
        elif tag in {"thead", "tbody", "tfoot"}:
            self._close_implicit({"thead", "tbody", "tfoot"}, {"table"})
        node = _Element(tag, dict(attrs))
        self.stack[-1].children.append(node)
        if tag not in _VOID:
            self.stack.append(node)

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag not in _VOID:
            self.handle_endtag(tag)

    def handle_endtag(self, tag):
        for index in range(len(self.stack) - 1, 0, -1):
            if self.stack[index].tag == tag:
                del self.stack[index:]
                break

    def handle_data(self, data):
        self.stack[-1].children.append(data)


def _landmarks(root: _Element, tag: str) -> list[_Element]:
    """Outermost visible matches only; a nested article must not be emitted twice."""
    found = []
    pending = [root]
    while pending:
        node = pending.pop()
        if _hidden(node):
            continue
        if node.tag == tag:
            found.append(node)
        else:
            pending.extend(reversed([c for c in node.children if isinstance(c, _Element)]))
    return found


def html_text(source: str) -> str:
    parser = _Tree()
    parser.feed(source)
    parser.close()
    roots = (_landmarks(parser.root, "main") or _landmarks(parser.root, "article") or
             _landmarks(parser.root, "body") or [parser.root])
    parts = []
    # Iterative traversal also handles deeply nested, untrusted HTML without recursion.
    pending = [(node, False, False) for node in reversed(roots)]
    while pending:
        node, ending, pre = pending.pop()
        if isinstance(node, str):
            parts.append(node if pre else re.sub(r"\s+", " ", node))
            continue
        if _hidden(node):
            continue
        if ending:
            if node.tag in _BLOCK:
                parts.append("\n\n")
            continue
        if node.tag in _BLOCK:
            parts.append("\n\n")
        if node.tag == "br":
            parts.append("\n")
        if node.tag == "li":
            parts.append("- ")
        pending.append((node, True, pre))
        children = node.children
        if node.tag == "tr":
            cells = [c for c in children if isinstance(c, _Element) and c.tag in {"td", "th"} and not _hidden(c)]
            children = [item for i, cell in enumerate(cells) for item in ((" | ", cell) if i else (cell,))]
        pending.extend((child, False, pre or node.tag == "pre") for child in reversed(children))
    text = re.sub(r"[ \t]*\n[ \t]*", "\n", "".join(parts))
    return re.sub(r"\n{3,}", "\n\n", text).strip()


class _MetaCharset(HTMLParser):
    charset: str | None = None

    def handle_starttag(self, tag, attrs):
        if tag != "meta" or self.charset:
            return
        attrs = dict(attrs)
        self.charset = attrs.get("charset")
        if not self.charset and (attrs.get("http-equiv") or "").lower() == "content-type":
            header = Message()
            header["content-type"] = attrs.get("content") or ""
            self.charset = header.get_content_charset()


def html_source(blob: bytes, media_type: str | None) -> str:
    header = Message()
    header["content-type"] = media_type or "text/html"
    encoding = header.get_content_charset()
    if not encoding:
        for bom, codec in ((codecs.BOM_UTF32_LE, "utf-32"), (codecs.BOM_UTF32_BE, "utf-32"),
                           (codecs.BOM_UTF16_LE, "utf-16"), (codecs.BOM_UTF16_BE, "utf-16"),
                           (codecs.BOM_UTF8, "utf-8-sig")):
            if blob.startswith(bom):
                encoding = codec
                break
    if not encoding:
        parser = _MetaCharset()
        parser.feed(blob[:4096].decode("latin-1"))
        encoding = parser.charset
    try:
        return blob.decode(encoding or "utf-8", errors="replace")
    except (LookupError, ValueError):
        return blob.decode("utf-8", errors="replace")
