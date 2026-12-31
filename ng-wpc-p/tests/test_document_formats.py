"""Reviewable in-memory fixtures for the static document decoders."""
import io
import struct
from email.message import EmailMessage
from xml.sax.saxutils import escape
from zipfile import ZipFile

import pytest

from cognition.ng_wpc_p.document.decode import decode_document, sniff_format
from cognition.ng_wpc_p.document.payload import DocumentPayload
from cognition.ng_wpc_p.document.office import MAX_OFFICE_XML_BYTES

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
A = "http://schemas.openxmlformats.org/drawingml/2006/main"
P = "http://schemas.openxmlformats.org/presentationml/2006/main"
R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
REL = "http://schemas.openxmlformats.org/package/2006/relationships"
MIMES = {
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    "eml": "message/rfc822",
    "html": "text/html",
}


def archive(members):
    stream = io.BytesIO()
    with ZipFile(stream, "w") as out:
        for name, data in members.items():
            out.writestr(name, data)
    return stream.getvalue()


def word(*paragraphs):
    body = "".join(f"<w:p><w:r><w:t>{escape(text)}</w:t></w:r></w:p>" for text in paragraphs)
    return archive({"word/document.xml": f'<w:document xmlns:w="{W}"><w:body>{body}</w:body></w:document>'})


def slides(*texts, order=None):
    if order is None:
        order = range(len(texts))
    ids = "".join(f'<p:sldId r:id="r{i+1}"/>' for i in order)
    members = {"ppt/presentation.xml": (
        f'<p:presentation xmlns:p="{P}" xmlns:r="{R}"><p:sldIdLst>{ids}</p:sldIdLst></p:presentation>')}
    links = []
    for i, text in enumerate(texts, start=1):
        path = f"slides/slide{i}.xml"
        links.append(f'<Relationship Id="r{i}" Type="{R}/slide" Target="{path}"/>')
        members["ppt/" + path] = (
            f'<p:sld xmlns:p="{P}" xmlns:a="{A}"><a:p><a:r><a:t>{escape(text)}</a:t></a:r></a:p></p:sld>')
    members["ppt/_rels/presentation.xml.rels"] = (
        f'<Relationships xmlns="{REL}">{"".join(links)}</Relationships>')
    return archive(members)


def email(plain=None, html=None):
    message = EmailMessage()
    message["From"] = "Alice <alice@example.org>"
    message["To"] = "Bob <bob@example.org>"
    message["Date"] = "Mon, 01 Jan 2024 12:00:00 +0000"
    message["Subject"] = "Résumé of the winter recipe collection"
    if plain is not None:
        message.set_content(plain)
    if html is not None:
        message.add_alternative(html, subtype="html")
    message.add_attachment("secret", filename="hidden.txt")
    return message.as_bytes()


def decode(blob, fmt, **kw):
    return decode_document(DocumentPayload(blob=blob, media_type=MIMES[fmt], **kw))


@pytest.mark.parametrize('fmt', MIMES)
def test_specific_mime_precedes_misleading_filename_and_needs_no_filename(fmt):
    for filename in (None, 'notes.txt', 'wrong.pdf'):
        assert sniff_format(DocumentPayload(blob=b'x', media_type=MIMES[fmt]+'; charset=UTF-8', filename=filename)) == fmt


@pytest.mark.parametrize('ext,fmt', [('docx','docx'), ('pptx','pptx'), ('eml','eml'), ('html','html'), ('htm','html'), ('xhtml','html')])
def test_filename_fallback(ext, fmt):
    assert sniff_format(DocumentPayload(blob=b'x', filename='FILE.'+ext.upper())) == fmt


def test_unlabelled_zip_is_not_guessed():
    assert decode_document(DocumentPayload(blob=word('hello'))).status == 'unsupported_format'


@pytest.mark.parametrize('media', ['application/xhtml+xml', 'text/html ; charset=utf-8'])
def test_html_mime_alias_and_parameter_whitespace(media):
    result = decode_document(DocumentPayload(text='<p>Hello</p>', media_type=media))
    assert result.format == 'html' and result.text == 'Hello'


def test_docx_runs_tabs_breaks_and_unicode():
    xml = (f'<w:document xmlns:w="{W}"><w:body><w:p><w:r><w:t>Résumé </w:t></w:r>'
           '<w:r><w:t>東京</w:t><w:tab/><w:t>tab</w:t><w:br/><w:t>line</w:t><w:cr/>'
           '<w:t>end</w:t></w:r></w:p><w:p><w:r><w:t>Second.</w:t></w:r></w:p></w:body></w:document>')
    result = decode(archive({'word/document.xml': xml}), 'docx')
    assert (result.status, result.modality, result.format) == ('ok','doc','docx')
    assert result.text == 'Résumé 東京\ttab\nline\nend\n\nSecond.'


def test_docx_preserves_run_whitespace_at_paragraph_edges():
    assert decode(word('\t  Run text  \n'), 'docx').text == '\t  Run text  \n'


def test_docx_text_box_paragraphs_are_emitted_once():
    xml = (f'<w:document xmlns:w="{W}" xmlns:v="urn:schemas-microsoft-com:vml"><w:body>'
           '<w:p><w:r><w:t>Before box. </w:t></w:r><w:r><w:pict><v:shape><v:textbox>'
           '<w:txbxContent><w:p><w:r><w:t>Box text</w:t><w:tab/><w:t>東京</w:t>'
           '<w:br/><w:t>Second line.</w:t></w:r></w:p></w:txbxContent>'
           '</v:textbox></v:shape></w:pict></w:r><w:r><w:t>After box.</w:t></w:r></w:p>'
           '</w:body></w:document>')
    result = decode(archive({'word/document.xml': xml}), 'docx')
    assert result.status == 'ok'
    assert result.text == 'Before box. After box.\n\nBox text\t東京\nSecond line.'


def test_pptx_uses_presentation_order_with_empty_slides():
    result = decode(slides('First 東京','Second','', order=[1,2,0]), 'pptx')
    assert result.status == 'ok' and result.modality == 'doc'
    assert result.pages == ['Second', '', 'First 東京']


@pytest.mark.parametrize('fmt,blob', [('docx',word()), ('pptx',slides('')), ('eml',email(plain='')), ('html',b'<body><script>x</script></body>')])
def test_readable_empty_is_no_text(fmt, blob):
    assert decode(blob, fmt).status == 'no_text'


@pytest.mark.parametrize('fmt,blob', [('docx', b'not a zip'), ('pptx', b'PK\x03\x04'),
    ('docx',archive({'word/document.xml':'<broken'})), ('docx',archive({'word/document.xml':'<wrong/>'})),
    ('pptx', archive({'ppt/presentation.xml':'<wrong/>'})),
    ('eml',b'Content-Type: multipart/mixed; boundary="absent"\r\n\r\nmalformed')])
def test_malformed_input_is_unreadable(fmt,blob):
    assert decode(blob,fmt).status == 'unreadable'


def test_office_rejects_entity_expansion():
    xml = f'<!DOCTYPE x [<!ENTITY a "boom">]><w:document xmlns:w="{W}"><w:p><w:t>&a;</w:t></w:p></w:document>'
    for encoding in ('utf-8','utf-16'):
        assert decode(archive({'word/document.xml':xml.encode(encoding)}),'docx').status == 'unreadable'


def test_office_rejects_encrypted_xml():
    blob = bytearray(word('hello'))
    # ZIP writers deliberately do not encrypt. Mark both headers to exercise the refusal.
    for signature,offset in ((b'PK\x03\x04',6),(b'PK\x01\x02',8)):
        index=blob.index(signature)+offset
        struct.pack_into('<H',blob,index,struct.unpack_from('<H',blob,index)[0]|1)
    assert decode(bytes(blob),'docx').status == 'unreadable'


def test_pptx_refuses_external_slide_relationship_without_fetching():
    with ZipFile(io.BytesIO(slides('Slide'))) as z:
        members = {name: z.read(name) for name in z.namelist()}
    rels = members['ppt/_rels/presentation.xml.rels'].decode().replace('Target="slides/slide1.xml"',
        'Target="https://invalid.test/slide.xml" TargetMode="External"')
    members['ppt/_rels/presentation.xml.rels'] = rels
    assert decode(archive(members), 'pptx').status == 'unreadable'


def test_docx_expanded_limit_is_checked_before_xml_parse():
    result=decode(archive({'word/document.xml':' '*(MAX_OFFICE_XML_BYTES+1)}),'docx')
    assert result.status == 'unreadable' and '16 MiB' in result.detail


def test_pptx_limit_is_aggregate_not_per_member():
    result=decode(slides('x'*(MAX_OFFICE_XML_BYTES//2), 'y'*(MAX_OFFICE_XML_BYTES//2)), 'pptx')
    assert result.status == 'unreadable' and '16 MiB' in result.detail


def test_eml_prefers_plain_body_excludes_attachments_and_keeps_headers():
    result=decode(email(plain='Plain café 東京.',html='<p>HTML alternative</p>'), 'eml')
    assert result.status == 'ok'
    for text in ('From: Alice', 'To: Bob', 'Subject: Résumé', 'Date:', 'Plain café 東京.'):
        assert text in result.text
    assert 'alternative' not in result.text and 'secret' not in result.text


def test_eml_html_fallback_uses_readable_main():
    result=decode(email(html='<nav>noise</nav><main><h1>Title</h1><p>café <a href="https://invalid.test">link</a></p></main>'), 'eml')
    assert 'Title\n\ncafé link' in result.text and 'noise' not in result.text and 'secret' not in result.text


def test_eml_empty_plain_alternative_uses_readable_html():
    result = decode(email(plain='   ', html='<main><p>Readable HTML body.</p></main>'), 'eml')
    assert result.status == 'ok' and 'Readable HTML body.' in result.text


def test_eml_html_uses_html_charset_fallback():
    result = decode(b'Content-Type: text/html; charset=unknown\r\n\r\n<main><p>caf\xc3\xa9</p></main>', 'eml')
    assert result.status == 'ok' and 'café' in result.text


def test_eml_attachment_only_does_not_keep_headers():
    result=decode(email(), 'eml')
    assert result.status == 'no_text' and result.text == ''


@pytest.mark.parametrize('disposition', ['inline', None])
def test_eml_filename_parts_do_not_replace_html_body(disposition):
    message = EmailMessage()
    message['Subject'] = 'Actual message'
    message.set_content('<main><p>Readable café body.</p></main>', subtype='html')
    message.add_attachment('Excluded file text', subtype='plain', filename='notes.txt',
                           disposition=disposition)
    if disposition is None:
        file = message.get_payload()[-1]
        del file['Content-Disposition']
        file.set_param('name', 'notes.txt')
    result = decode(message.as_bytes(), 'eml')
    assert result.status == 'ok'
    assert result.text == 'Subject: Actual message\n\nReadable café body.'


def test_eml_skips_file_before_selecting_later_plain_body():
    message = EmailMessage()
    message.make_mixed()
    file = EmailMessage()
    file.set_content('Excluded file text')
    file['Content-Disposition'] = 'inline; filename="notes.txt"'
    body = EmailMessage()
    body.set_content('Actual plain body.')
    message.attach(file)
    message.attach(body)
    assert decode(message.as_bytes(), 'eml').text.strip() == 'Actual plain body.'


def test_eml_inline_file_only_does_not_keep_headers():
    message = EmailMessage()
    message['Subject'] = 'File only'
    message.set_content('Excluded file text')
    message['Content-Disposition'] = 'inline; filename="notes.txt"'
    result = decode(message.as_bytes(), 'eml')
    assert result.status == 'no_text' and result.text == ''


def test_html_prefers_main_and_preserves_prose_structure():
    source='''<head><title>noise</title></head><body><nav>menu</nav><article>other</article>
    <main><h1>Résumé 東京</h1><p>One <a href="https://invalid.test">label</a><br>line.</p>
    <ul><li>First</li><li>Second</li></ul><table><tr><th>Name</th><th>Value</th></tr>
    <tr><td>A</td><td>B</td></tr></table><script>fetch('remote')</script><style>css</style>
    <footer>footer</footer><aside>sidebar</aside><div hidden>hidden</div><p aria-hidden="true">aria</p>
    <p style="display: none !important">display</p><div style="visibility:hidden;">visibility</div></main></body>'''
    result=decode(source.encode(),'html')
    assert result.text == 'Résumé 東京\n\nOne label\nline.\n\n- First\n\n- Second\n\nName | Value\n\nA | B'


@pytest.mark.parametrize('source,expected', [('<body>body<article><p>article</p></article></body>','article'),
    ('<body><nav>noise</nav><p>body</p></body>','body'), ('<main hidden>hidden</main><article>visible</article>','visible'),
    ('<p>One<p>Two','One\n\nTwo'), ('<div>'*1500+'deep'+'</div>'*1500,'deep')])
def test_html_landmarks_and_tolerant_fragments(source,expected):
    assert decode(source.encode(),'html').text == expected


@pytest.mark.parametrize('omitted,closed', [
    ('<table><tr><td><p>A<td>B<tr><td>C<td>D</table>',
     '<table><tr><td><p>A</p></td><td>B</td></tr><tr><td>C</td><td>D</td></tr></table>'),
    ('<table><tr><td><b>A<td>B<tr><td>C<td>D</table>',
     '<table><tr><td><b>A</b></td><td>B</td></tr><tr><td>C</td><td>D</td></tr></table>'),
    ('<ul><li><b>First<li>Second</ul>', '<ul><li><b>First</b></li><li>Second</li></ul>'),
    ('<p><b>First<p>Second', '<p><b>First</b></p><p>Second</p>'),
])
def test_html_omitted_end_tags_close_ancestors(omitted, closed):
    assert decode(omitted.encode(), 'html').text == decode(closed.encode(), 'html').text


def test_html_nested_tables_and_lists_keep_outer_containers_open():
    source = ('<main><table><tr><td>Outer<table><tr><td>Inner A<td>Inner B</table>'
              'Tail<td>Next outer cell</table><ul><li>Outer item<ul><li>Inner A<li>Inner B</ul>'
              'Tail<li>Next outer item</ul></main>')
    closed = ('<main><table><tr><td>Outer<table><tr><td>Inner A</td><td>Inner B</td></tr></table>'
              'Tail</td><td>Next outer cell</td></tr></table><ul><li>Outer item<ul>'
              '<li>Inner A</li><li>Inner B</li></ul>Tail</li><li>Next outer item</li></ul></main>')
    assert decode(source.encode(), 'html').text == decode(closed.encode(), 'html').text


def test_html_removes_aria_boilerplate_in_body_fallback():
    source = '<body><div role="navigation">menu</div><div role="complementary">sidebar</div><p>Text</p><div role="contentinfo">footer</div></body>'
    assert decode(source.encode(), 'html').text == 'Text'


@pytest.mark.parametrize('source,media', [(b'<p>caf\xe9</p>','text/html; charset=iso-8859-1'),
    (b'<meta charset="windows-1252"><p>caf\xe9</p>','text/html'),
    ('<p>café</p>'.encode(),'text/html; charset=unknown'),
    ('<p>café</p>'.encode('utf-16'),'text/html')])
def test_html_declared_charsets_and_utf8_fallback(source,media):
    assert decode_document(DocumentPayload(blob=source,media_type=media)).text == 'café'
