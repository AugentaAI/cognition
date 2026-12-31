"""Bounded Office XML readers. No archive extraction, external links, or new dependencies."""
from __future__ import annotations

import io
import posixpath
import re
import zipfile
from xml.etree import ElementTree as ET

MAX_OFFICE_XML_BYTES = 16 * 1024 * 1024
_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
_P = "{http://schemas.openxmlformats.org/presentationml/2006/main}"
_R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
_REL = "{http://schemas.openxmlformats.org/package/2006/relationships}"


class _Archive:
    def __init__(self, blob: bytes):
        self.zip = zipfile.ZipFile(io.BytesIO(blob))
        self.used = 0
        names = set()
        for info in self.zip.infolist():
            if info.flag_bits & 1 or info.filename in names:
                self.zip.close()
                raise ValueError("encrypted or duplicate Office ZIP member")
            names.add(info.filename)

    def xml(self, name: str):
        info = self.zip.getinfo(name)
        if info.flag_bits & 1:
            raise ValueError("encrypted Office XML")
        if info.file_size > MAX_OFFICE_XML_BYTES - self.used:
            raise ValueError("Office XML exceeds the 16 MiB expansion limit")
        with self.zip.open(info) as member:
            data = member.read(MAX_OFFICE_XML_BYTES - self.used + 1)
        self.used += len(data)
        if self.used > MAX_OFFICE_XML_BYTES:
            raise ValueError("Office XML exceeds the 16 MiB expansion limit")
        # Office does not need DTDs. Strip NULs for the declaration check in UTF-16/32 XML.
        if re.search(br"<!\s*(?:DOCTYPE|ENTITY)\b", data.replace(b"\0", b""), re.I):
            raise ValueError("Office XML contains a DTD or entity declaration")
        return ET.fromstring(data)


def _paragraphs(root, namespace: str) -> str:
    paragraphs = []
    for paragraph in root.iter(namespace + "p"):
        parts = []
        pending = list(reversed(paragraph))
        while pending:
            node = pending.pop()
            # Text boxes can contain paragraphs inside an outer paragraph's run.
            # Those get their own turn in root.iter(), never the outer one's text.
            if node.tag == namespace + "p":
                continue
            if node.tag == namespace + "t":
                parts.append(node.text or "")
            elif node.tag == namespace + "tab":
                parts.append("\t")
            elif node.tag in {namespace + "br", namespace + "cr"}:
                parts.append("\n")
            pending.extend(reversed(node))
        text = "".join(parts)
        if text.strip():
            paragraphs.append(text)
    return "\n\n".join(paragraphs)


def docx_text(blob: bytes) -> str:
    archive = _Archive(blob)
    try:
        root = archive.xml("word/document.xml")
        if root.tag != _W + "document":
            raise ValueError("missing Word document root")
        return _paragraphs(root, _W)
    finally:
        archive.zip.close()


def pptx_pages(blob: bytes) -> list[str]:
    archive = _Archive(blob)
    try:
        presentation = archive.xml("ppt/presentation.xml")
        relationships = archive.xml("ppt/_rels/presentation.xml.rels")
        if presentation.tag != _P + "presentation" or relationships.tag != _REL + "Relationships":
            raise ValueError("missing PowerPoint presentation relationships")
        targets = {}
        for rel in relationships.findall(_REL + "Relationship"):
            if rel.get("Type") != _R[1:-1] + "/slide":
                continue
            if rel.get("TargetMode", "Internal") != "Internal":
                raise ValueError("external slide relationship")
            target = rel.get("Target", "")
            if not target or "\\" in target or ":" in target:
                raise ValueError("invalid slide relationship")
            name = posixpath.normpath(target.lstrip("/") if target.startswith("/") else "ppt/" + target)
            if not name.startswith("ppt/slides/") or not name.endswith(".xml"):
                raise ValueError("slide relationship leaves the slides directory")
            targets[rel.get("Id")] = name
        pages = []
        for slide in presentation.findall("./" + _P + "sldIdLst/" + _P + "sldId"):
            root = archive.xml(targets[slide.attrib[_R + "id"]])
            if root.tag != _P + "sld":
                raise ValueError("missing PowerPoint slide root")
            pages.append(_paragraphs(root, _A))
        return pages
    finally:
        archive.zip.close()
