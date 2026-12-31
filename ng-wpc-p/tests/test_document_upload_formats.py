"""Expected upload formats for the document decoder."""
import pytest

from cognition.ng_wpc_p.document.decode import sniff_format
from cognition.ng_wpc_p.document.payload import DocumentPayload

ACCEPTED_MEDIA = [
    ("pdf", "application/pdf"), ("pdf", "application/x-pdf"),
    ("docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
    ("pptx", "application/vnd.openxmlformats-officedocument.presentationml.presentation"),
    ("eml", "message/rfc822"), ("html", "text/html"), ("html", "application/xhtml+xml"),
    *[("text", "application/" + mime) for mime in ("json", "xml", "x-yaml", "yaml", "toml", "markdown")],
]
ACCEPTED_EXTENSIONS = [
    (fmt, fmt, mime) for fmt, mime in ACCEPTED_MEDIA if fmt != "text"
] + [
    ("html", "htm", "text/html"), ("html", "xhtml", "application/xhtml+xml"),
    *[("text", ext, "text/plain") for ext in ("txt", "text", "md", "markdown", "rst", "tex")],
    *[("config", ext, None) for ext in ("toml", "ini", "cfg", "conf", "properties", "env")],
]
ACCEPTED_FAMILIES = [("text", "text/")]
REFUSED_EXTENSIONS = ["doc", "ppt", "xls", "xlsx", "jpg", "png", "zip"]


@pytest.mark.parametrize("fmt,ext,media", ACCEPTED_EXTENSIONS)
def test_every_accepted_extension_is_read_as_the_contract_says(fmt, ext, media):
    assert sniff_format(DocumentPayload(blob=b"x", filename=f"upload.{ext}", media_type=media)) == fmt


@pytest.mark.parametrize("fmt,media", ACCEPTED_MEDIA)
def test_every_accepted_media_type_is_read_as_the_contract_says(fmt, media):
    assert sniff_format(DocumentPayload(blob=b"x", media_type=media)) == fmt


@pytest.mark.parametrize("fmt,prefix", ACCEPTED_FAMILIES)
def test_an_accepted_media_family_is_read_as_the_contract_says(fmt, prefix):
    assert sniff_format(DocumentPayload(blob=b"x", media_type=f"{prefix}x-anything-else")) == fmt


@pytest.mark.parametrize("ext", REFUSED_EXTENSIONS)
def test_a_refused_extension_is_one_this_processor_cannot_read(ext):
    assert sniff_format(DocumentPayload(blob=b"x", filename=f"upload.{ext}")) is None
