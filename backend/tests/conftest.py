"""
Shared helpers for the backend test suite.

Every PDF used in these tests is generated in code with PyMuPDF, so no real
contract ever needs to live in the repo.
"""

import re

import pymupdf
import pytest

from app.pdf_service import extract_blocks, redact_blocks

RED = (1, 0, 0)


def new_doc() -> pymupdf.Document:
    return pymupdf.open()


def to_bytes(doc: pymupdf.Document) -> bytes:
    data = doc.tobytes()
    doc.close()
    return data


def solid_pixmap(width: int, height: int, rgb=(255, 0, 0)) -> pymupdf.Pixmap:
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, width, height), False)
    pix.set_rect(pix.irect, rgb)
    return pix


def redact_where(pdf: bytes, predicate) -> bytes:
    """Extract blocks, then redact every block whose text matches predicate."""
    blocks, _ = extract_blocks(pdf)
    return redact_blocks(pdf, [b for b in blocks if predicate(b.text)])


def find_leaks(pdf: bytes, needle: str) -> list[str]:
    """
    Return every place `needle` can still be recovered from a PDF.

    Checks what a reader sees (page text, including anything outside the
    visible page), what a curious reader can open (metadata, bookmarks, form
    fields, links, attachments), and what anyone with a hex editor can find
    (every object and decompressed stream in the file, referenced or not).
    """

    leaks: list[str] = []
    if needle.encode() in pdf:
        leaks.append("raw file bytes")

    doc = pymupdf.open(stream=pdf, filetype="pdf")

    for page in doc:
        # get_text() never looks past the cropbox, so widen it to the mediabox
        # first. INFINITE_RECT then also catches text beyond the page edge.
        page.set_cropbox(page.mediabox)
        if needle in page.get_text(clip=pymupdf.INFINITE_RECT()):
            leaks.append(f"page {page.number + 1} text")
        for widget in page.widgets():
            if needle in str(widget.field_value):
                leaks.append(f"page {page.number + 1} form field")
        for link in page.get_links():
            if needle in str(link.get("uri", "")):
                leaks.append(f"page {page.number + 1} link")

    if any(needle in (v or "") for v in doc.metadata.values()):
        leaks.append("document metadata")
    if needle in (doc.get_xml_metadata() or ""):
        leaks.append("XMP metadata")
    if any(needle in entry[1] for entry in doc.get_toc()):
        leaks.append("bookmarks")
    for name in doc.embfile_names():
        if needle.encode() in doc.embfile_get(name):
            leaks.append(f"embedded file {name}")

    for xref in range(1, doc.xref_length()):
        try:
            source = doc.xref_object(xref, compressed=False) or ""
        except Exception:
            source = ""
        if needle in source:
            leaks.append(f"object {xref}")
        if doc.xref_is_stream(xref):
            try:
                stream = doc.xref_stream(xref) or b""
            except Exception:
                stream = b""
            if needle.encode() in stream or needle.encode() in _decode_hex_strings(stream):
                leaks.append(f"stream {xref}")

    doc.close()
    return leaks


_HEX_STRING = re.compile(rb"<([0-9A-Fa-f\s]+)>")


def _decode_hex_strings(stream: bytes) -> bytes:
    """
    PDF content streams often write text as hex strings, e.g. <42657461> for
    "Beta", which a plain byte search would miss. Decode them all so a needle
    can be found either way.
    """
    out = []
    for match in _HEX_STRING.finditer(stream):
        digits = re.sub(rb"\s", b"", match.group(1))
        if len(digits) % 2:
            digits += b"0"
        try:
            out.append(bytes.fromhex(digits.decode()))
        except ValueError:
            continue
    return b" ".join(out)


def count_color(pdf: bytes, page_number: int = 0, clip=None, rgb=(255, 0, 0)) -> int:
    """Render a page and count pixels that are (close to) the given color."""
    doc = pymupdf.open(stream=pdf, filetype="pdf")
    pix = doc[page_number].get_pixmap(clip=clip, alpha=False)
    samples = pix.samples
    target = rgb
    hits = 0
    for i in range(0, len(samples), 3):
        r, g, b = samples[i], samples[i + 1], samples[i + 2]
        if (
            abs(r - target[0]) < 40
            and abs(g - target[1]) < 40
            and abs(b - target[2]) < 40
        ):
            hits += 1
    doc.close()
    return hits


@pytest.fixture
def two_show_pdf() -> bytes:
    """A small contract: shared terms, one block per show, and a grand total."""
    doc = new_doc()
    page = doc.new_page()
    page.insert_text((72, 72), "Insertion Order between Acme Agency and Network")
    page.insert_text((72, 150), "Alpha Hour: 4 host-read spots at 1200 each")
    page.insert_text((72, 230), "Beta Cast: 6 mid-roll spots at 900 each")
    page.insert_text((72, 310), "Grand total for all shows: 10200")
    page.insert_text((72, 390), "Smudged footnote nobody could place")
    return to_bytes(doc)
