import io
import sys

import pytest

from cognition.ng_wpc_p.document.decode import (STATUS_DECODER_UNAVAILABLE, STATUS_NO_TEXT,
                                                STATUS_OK, STATUS_UNREADABLE,
                                                STATUS_UNSUPPORTED, decode_document,
                                                sniff_format)
from cognition.ng_wpc_p.document.payload import DocumentPayload, read_document_payload


def _blank_pdf(pages: int = 2) -> bytes:
    """A real PDF with no text layer at all -- what a scan looks like to pypdf."""
    from pypdf import PdfWriter

    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=612, height=792)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def _pdf_with_text(*pages: str) -> bytes:
    """A minimal, valid PDF whose pages carry `pages` as a real text layer.

    Written by hand rather than with pypdf's writer, which creates pages but does not typeset
    text -- so a writer-built "text" PDF would silently be a blank one and the extraction test
    would prove nothing. Byte-level, with a correct xref table, so pypdf reads it the way it
    reads a real file.
    """
    objects: list[bytes] = []
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(len(pages)))
    objects.append(b"<</Type/Catalog/Pages 2 0 R>>")
    objects.append(f"<</Type/Pages/Kids[{kids}]/Count {len(pages)}>>".encode())
    objects.append(b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>")
    for index, text in enumerate(pages):
        escaped = text.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")
        content = f"BT /F1 12 Tf 72 700 Td ({escaped}) Tj ET".encode("latin-1")
        objects.append(
            f"<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]"
            f"/Resources<</Font<</F1 3 0 R>>>>/Contents {5 + 2 * index} 0 R>>".encode())
        objects.append(b"<</Length " + str(len(content)).encode() + b">>stream\n" + content
                       + b"\nendstream")

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj".encode() + body + b"endobj\n"
    xref_at = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode() + b"0000000000 65535 f \n"
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (f"trailer<</Size {len(objects) + 1}/Root 1 0 R>>\nstartxref\n{xref_at}\n%%EOF\n"
            ).encode()
    return bytes(out)


class TestSniff:
    @pytest.mark.parametrize("name", ["a.txt", "a.md", "a.markdown", "a.rst", "a.tex"])
    def test_text_extensions(self, name):
        assert sniff_format(DocumentPayload(text="x", filename=name)) == "text"

    @pytest.mark.parametrize("name", ["a.toml", "a.ini", "a.cfg", "a.conf"])
    def test_config_extensions(self, name):
        assert sniff_format(DocumentPayload(text="x", filename=name)) == "config"

    def test_media_type_beats_the_extension(self):
        payload = DocumentPayload(blob=b"%PDF-", media_type="application/pdf", filename="a.txt")
        assert sniff_format(payload) == "pdf"

    def test_magic_bytes_when_nothing_is_labelled(self):
        assert sniff_format(DocumentPayload(blob=b"%PDF-1.7\n...")) == "pdf"

    def test_a_bare_text_payload_needs_no_metadata(self):
        assert sniff_format(DocumentPayload(text="x")) == "text"

    def test_a_known_extension_this_version_cannot_read_is_unknown_not_text(self):
        """A .doc read as text is a binary container rendered as mojibake, and claims made from
        it would be confident nonsense. Refusing to guess is the whole point."""
        assert sniff_format(DocumentPayload(blob=b"PK\x03\x04", filename="a.doc")) is None
        assert sniff_format(DocumentPayload(text="x", filename="a.xlsx")) is None


class TestDecode:
    def test_plain_text(self):
        decoded = decode_document(read_document_payload({"text": "hello", "path": "a.md"}))
        assert (decoded.status, decoded.format, decoded.modality) == (STATUS_OK, "text", "doc")
        assert decoded.text == "hello" and decoded.pages is None

    def test_a_config_file_gets_the_config_modality(self):
        """`at_classifier._raw_posterior` leans `config` toward procedural, which is what a
        settings file mostly states."""
        decoded = decode_document(read_document_payload({"text": "a = 1", "path": "x.toml"}))
        assert (decoded.status, decoded.format, decoded.modality) == (STATUS_OK, "config", "config")

    def test_an_empty_document_is_no_text(self):
        decoded = decode_document(read_document_payload({"text": "   \n\n  "}))
        assert decoded.status == STATUS_NO_TEXT

    def test_an_unrecognized_shape_is_unsupported(self):
        decoded = decode_document(read_document_payload({"kind": "agent-memory"}))
        assert decoded.status == STATUS_UNSUPPORTED
        assert "readable document" in decoded.detail

    def test_an_undecodable_format_is_unsupported_and_names_itself(self):
        decoded = decode_document(read_document_payload(
            {"encoding": "base64", "content": "UEsDBA==", "filename": "report.doc"}))
        assert decoded.status == STATUS_UNSUPPORTED
        assert "report.doc" in decoded.detail

    def test_pdf_text_layer(self):
        blob = _pdf_with_text("The deploy runs from main only.")
        decoded = decode_document(DocumentPayload(blob=blob, filename="a.pdf", shape="base64"))
        assert decoded.status == STATUS_OK
        assert decoded.format == "pdf" and decoded.pages is not None
        assert "deploy" in decoded.text

    def test_a_pdf_with_no_text_layer_is_no_text_not_a_failure(self):
        """A scan yields empty pages. That needs OCR, which is a different capability -- and
        reporting it as an error would bury the one fact an operator needs."""
        decoded = decode_document(DocumentPayload(blob=_blank_pdf(), filename="scan.pdf", shape="base64"))
        assert decoded.status == STATUS_NO_TEXT
        assert "OCR" in decoded.detail

    def test_a_malformed_pdf_is_unreadable(self):
        decoded = decode_document(DocumentPayload(blob=b"%PDF-1.4\ngarbage", filename="a.pdf", shape="base64"))
        assert decoded.status == STATUS_UNREADABLE

    def test_a_pdf_that_arrived_as_text_says_so(self):
        decoded = decode_document(DocumentPayload(text="%PDF-", filename="a.pdf", shape="text-field"))
        assert decoded.status == STATUS_UNSUPPORTED
        assert "base64" in decoded.detail

    def test_without_pypdf_the_verdict_is_decoder_unavailable(self, monkeypatch):
        """The distribution stays importable without the `formats` extra; only PDFs decline."""
        monkeypatch.setitem(sys.modules, "pypdf", None)
        decoded = decode_document(DocumentPayload(blob=b"%PDF-1.4", filename="a.pdf", shape="base64"))
        assert decoded.status == STATUS_DECODER_UNAVAILABLE
        assert "formats" in decoded.detail
