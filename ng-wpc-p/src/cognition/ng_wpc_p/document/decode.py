"""Detect and decode text, config, PDF, DOCX, PPTX, EML and HTML.

Unsupported formats and unreadable inputs return a status. PDF decoding uses
the optional pypdf dependency."""
from __future__ import annotations

from dataclasses import dataclass
from email import policy
from email.parser import BytesParser, Parser
from typing import Callable, Dict, List, Optional

from .html import html_source, html_text
from .office import docx_text, pptx_pages
from .payload import DocumentPayload

#: Bumped when a decoder's OUTPUT changes for input it already handled (a different page
#: separator, a new whitespace rule). Folded into the document artifact key, so a bump
#: re-synthesizes rather than serving claims made from text this version would not produce.
DOC_FORMATS_VERSION = "f2"

#: Prose. `modality: "doc"` routes the classifier to its raw-file posterior.
TEXT_EXTENSIONS = frozenset({"txt", "text", "md", "markdown", "rst", "tex"})
#: Settings files. Same decoder, different modality: `at_classifier._raw_posterior` leans
#: `config` toward procedural, which is what a settings file mostly states.
CONFIG_EXTENSIONS = frozenset({"toml", "ini", "cfg", "conf", "properties", "env"})

PDF_MEDIA_TYPES = frozenset({"application/pdf", "application/x-pdf"})
PDF_MAGIC = b"%PDF-"
_FORMAT_MEDIA_TYPES = {
    **dict.fromkeys(PDF_MEDIA_TYPES, "pdf"),
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "docx",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation": "pptx",
    "message/rfc822": "eml",
    "text/html": "html",
    "application/xhtml+xml": "html",
}
_FORMAT_EXTENSIONS = {"pdf": "pdf", "docx": "docx", "pptx": "pptx", "eml": "eml",
                      "html": "html", "htm": "html", "xhtml": "html"}

_TEXT_MEDIA_PREFIXES = ("text/",)
_TEXT_MEDIA_TYPES = frozenset({
    "application/json", "application/xml", "application/x-yaml", "application/yaml",
    "application/toml", "application/markdown",
})

#: Every decode outcome. `ok` is the only one that produces claims; the rest are recorded.
STATUS_OK = "ok"
STATUS_NO_TEXT = "no_text"
STATUS_UNSUPPORTED = "unsupported_format"
STATUS_DECODER_UNAVAILABLE = "decoder_unavailable"
STATUS_UNREADABLE = "unreadable"


@dataclass(frozen=True)
class DecodedDocument:
    status: str
    modality: str = "doc"
    format: Optional[str] = None
    text: str = ""
    #: Per-page text, for a paginated format. `None` for a format with no pages, which is what
    #: tells the segmenter not to attribute paragraphs to pages.
    pages: Optional[List[str]] = None
    detail: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.status == STATUS_OK


def _extension(payload: DocumentPayload) -> Optional[str]:
    for candidate in (payload.filename, payload.path):
        if candidate and "." in candidate:
            ext = candidate.rsplit(".", 1)[-1].strip().lower()
            if ext:
                return ext
    return None


def sniff_format(payload: DocumentPayload) -> Optional[str]:
    """The format id for `payload`, or `None` when nothing recognizes it.

    Order is most-authoritative-first: an explicit `mediaType` beats a filename extension
    (which a producer may have guessed), which beats magic bytes (which only a binary has),
    which beats "it was textual, so treat it as text". That last fallback is what makes the
    common `{"text": "..."}` payload work with no metadata at all.
    """
    media = (payload.media_type or "").lower().split(";", 1)[0].strip()
    if media:
        if media in _FORMAT_MEDIA_TYPES:
            return _FORMAT_MEDIA_TYPES[media]
        if media in _TEXT_MEDIA_TYPES or media.startswith(_TEXT_MEDIA_PREFIXES):
            return "text"

    ext = _extension(payload)
    if ext:
        if ext in _FORMAT_EXTENSIONS:
            return _FORMAT_EXTENSIONS[ext]
        if ext in TEXT_EXTENSIONS:
            return "text"
        if ext in CONFIG_EXTENSIONS:
            return "config"
        # A known extension this version does not decode must NOT fall through to the textual
        # default below: a .doc read as text is a binary container rendered as mojibake, and
        # claims made from it would be confident nonsense. Unknown is the honest answer.
        return None

    if payload.blob is not None:
        return "pdf" if payload.blob.startswith(PDF_MAGIC) else None
    if payload.text is not None:
        return "text"
    return None


def decode_text(payload: DocumentPayload, *, modality: str = "doc",
                fmt: str = "text") -> DecodedDocument:
    """A textual payload. A blob under a text format is decoded as UTF-8, replacing what it
    must rather than failing: a stray byte in an otherwise readable file should cost that
    character, not the document."""
    if payload.text is not None:
        text = payload.text
    elif payload.blob is not None:
        text = payload.blob.decode("utf-8", errors="replace")
    else:
        return DecodedDocument(status=STATUS_UNSUPPORTED, format=fmt, modality=modality,
                               detail="no text or binary content in data")
    if not text.strip():
        return DecodedDocument(status=STATUS_NO_TEXT, format=fmt, modality=modality,
                               detail="the payload decoded to an empty document")
    return DecodedDocument(status=STATUS_OK, format=fmt, modality=modality, text=text)


def decode_config(payload: DocumentPayload) -> DecodedDocument:
    return decode_text(payload, modality="config", fmt="config")


def _decoded(fmt: str, text: str, pages: Optional[List[str]] = None) -> DecodedDocument:
    if not text.strip():
        return DecodedDocument(status=STATUS_NO_TEXT, format=fmt, pages=pages,
                               detail="the payload decoded to an empty document")
    return DecodedDocument(status=STATUS_OK, format=fmt, text=text, pages=pages)


def _unreadable(fmt: str, exc: Exception) -> DecodedDocument:
    return DecodedDocument(status=STATUS_UNREADABLE, format=fmt,
                           detail=f"{type(exc).__name__}: {exc}")


def decode_docx(payload: DocumentPayload) -> DecodedDocument:
    if payload.blob is None:
        return DecodedDocument(status=STATUS_UNSUPPORTED, format="docx",
                               detail="DOCX must arrive as base64 in data.content")
    try:
        return _decoded("docx", docx_text(payload.blob))
    except Exception as exc:
        return _unreadable("docx", exc)


def decode_pptx(payload: DocumentPayload) -> DecodedDocument:
    if payload.blob is None:
        return DecodedDocument(status=STATUS_UNSUPPORTED, format="pptx",
                               detail="PPTX must arrive as base64 in data.content")
    try:
        pages = pptx_pages(payload.blob)
        return _decoded("pptx", "\n\n".join(pages), pages)
    except Exception as exc:
        return _unreadable("pptx", exc)


def decode_html(payload: DocumentPayload) -> DecodedDocument:
    try:
        source = payload.text if payload.text is not None else html_source(payload.blob or b"", payload.media_type)
        return _decoded("html", html_text(source))
    except Exception as exc:
        return _unreadable("html", exc)


def decode_eml(payload: DocumentPayload) -> DecodedDocument:
    try:
        message = (BytesParser(policy=policy.default).parsebytes(payload.blob)
                   if payload.blob is not None else
                   Parser(policy=policy.default).parsestr(payload.text or ""))
        if message.defects:
            raise ValueError("malformed email: " + ", ".join(type(d).__name__ for d in message.defects))
        if message.is_attachment() or message.get_filename() is not None:
            return _decoded("eml", "")
        # Filename-bearing parts are files even with inline/missing disposition. Prune
        # them BEFORE get_body so a later real body can still be selected. Keep its
        # multipart/related root selection and multipart/alternative policy intact.
        pending = [message]
        while pending:
            part = pending.pop()
            if part.is_multipart():
                children = [child for child in part.iter_parts()
                            if not child.is_attachment() and child.get_filename() is None]
                part.set_payload(children)
                pending.extend(children)
        # An empty plain alternative should not hide a readable HTML body.
        for subtype in ("plain", "html"):
            body = message.get_body(preferencelist=(subtype,))
            if body is None:
                continue
            if body.defects:
                raise ValueError("malformed email body")
            if subtype == "html":
                content = html_text(html_source(body.get_payload(decode=True) or b"",
                                               str(body.get("Content-Type", "text/html"))))
            else:
                content = body.get_content()
            if body.defects:
                raise ValueError("malformed email body encoding")
            if not content.strip():
                continue
            headers = [f"{key}: {message[key]}" for key in ("From", "To", "Subject", "Date") if message[key]]
            return _decoded("eml", "\n".join(headers) + "\n\n" + content.strip())
        return _decoded("eml", "")
    except Exception as exc:
        return _unreadable("eml", exc)


def decode_pdf(payload: DocumentPayload) -> DecodedDocument:
    """A PDF's TEXT LAYER, page by page.

    Import `pypdf` lazily so ng-wpc-p loads without the `[formats]` extra. If the
    dependency is missing, record `STATUS_DECODER_UNAVAILABLE` for the PDF.

    A scanned PDF has no text layer and yields empty pages. That is `no_text`, not a failure:
    OCR is a different capability, and reporting it as an error would bury the one fact an
    operator needs, which is that this document needs OCR.
    """
    if payload.blob is None:
        return DecodedDocument(status=STATUS_UNSUPPORTED, format="pdf",
                               detail="a PDF must arrive as base64 in data.content")
    try:
        from pypdf import PdfReader
    except ImportError:
        return DecodedDocument(
            status=STATUS_DECODER_UNAVAILABLE, format="pdf",
            detail="pypdf is not installed (the ng-wpc-p 'formats' extra)")

    import io

    try:
        reader = PdfReader(io.BytesIO(payload.blob))
        pages = [(page.extract_text() or "") for page in reader.pages]
    except Exception as exc:      # pypdf raises a wide family for a malformed file
        return DecodedDocument(status=STATUS_UNREADABLE, format="pdf",
                               detail=f"{type(exc).__name__}: {exc}")

    if not any(page.strip() for page in pages):
        return DecodedDocument(
            status=STATUS_NO_TEXT, format="pdf", pages=pages,
            detail=f"no extractable text layer in {len(pages)} page(s) (a scan needs OCR)")
    return DecodedDocument(status=STATUS_OK, format="pdf", pages=pages,
                           text="\n\n".join(pages))


Decoder = Callable[[DocumentPayload], DecodedDocument]

#: format id -> decoder. The whole extension point.
DECODERS: Dict[str, Decoder] = {
    "text": decode_text,
    "config": decode_config,
    "pdf": decode_pdf,
    "docx": decode_docx,
    "pptx": decode_pptx,
    "eml": decode_eml,
    "html": decode_html,
}


def decode_document(payload: DocumentPayload) -> DecodedDocument:
    """`payload` -> decoded text, or a recorded reason it could not be."""
    # The CONDITION, not the label: a payload with neither text nor bytes has nothing to decode
    # whatever `shape` says. Reading the shape string instead would make this depend on the
    # reader's vocabulary rather than on what is actually in hand.
    if payload.text is None and payload.blob is None:
        return DecodedDocument(
            status=STATUS_UNSUPPORTED,
            detail="data carries no readable document (expected a string, a {text|body|content} "
                   "object, a list of those, or {encoding: 'base64', content})")
    fmt = sniff_format(payload)
    if fmt is None or fmt not in DECODERS:
        named = payload.media_type or payload.filename or payload.path or payload.shape
        return DecodedDocument(
            status=STATUS_UNSUPPORTED, format=fmt,
            detail=f"no decoder for {named!r}; this version reads plain text, config files, "
                   "PDF, DOCX, PPTX, EML and HTML")
    return DECODERS[fmt](payload)
