"""
Redaction guarantees for pdf_service.

The rule every test here checks: after redact_blocks(), nothing from a
redacted block, and nothing the classifier never saw, can be recovered from
the output file by any means.
"""

import pymupdf
import pytest

from app.pdf_service import extract_blocks, redact_blocks
from tests.conftest import (
    count_color,
    find_leaks,
    new_doc,
    redact_where,
    solid_pixmap,
    to_bytes,
)


# ---------------------------------------------------------------------------
# The leak checker itself. If it cannot see a planted secret, every
# "no leaks" assertion below is meaningless.
# ---------------------------------------------------------------------------


def test_leak_checker_finds_text_written_as_hex_in_a_content_stream():
    doc = new_doc()
    doc.new_page().insert_text((72, 72), "Beta planted")
    leaks = find_leaks(to_bytes(doc), "Beta planted")
    assert "page 1 text" in leaks
    assert any(leak.startswith("stream") for leak in leaks)


def test_leak_checker_finds_text_outside_the_cropbox():
    doc = new_doc()
    page = doc.new_page()
    page.insert_text((72, 780), "Beta planted")
    page.set_cropbox(pymupdf.Rect(0, 0, page.rect.width, 700))
    assert "page 1 text" in find_leaks(to_bytes(doc), "Beta planted")


def test_leak_checker_finds_text_beyond_the_page_edge():
    doc = new_doc()
    doc.new_page().insert_text((72, -50), "Beta planted")
    assert "page 1 text" in find_leaks(to_bytes(doc), "Beta planted")


# ---------------------------------------------------------------------------
# Baseline behaviour
# ---------------------------------------------------------------------------


def test_extract_blocks_numbers_blocks_across_pages():
    doc = new_doc()
    doc.new_page().insert_text((72, 72), "Page one text")
    doc.new_page().insert_text((72, 72), "Page two text")
    blocks, page_count = extract_blocks(to_bytes(doc))

    assert page_count == 2
    assert [b.block_id for b in blocks] == [0, 1]
    assert [b.page_number for b in blocks] == [1, 2]
    assert [b.text for b in blocks] == ["Page one text", "Page two text"]


def test_extract_blocks_skips_whitespace_only_text():
    doc = new_doc()
    page = doc.new_page()
    page.insert_text((72, 72), "   ")
    page.insert_text((72, 150), "Real text")
    blocks, _ = extract_blocks(to_bytes(doc))
    assert [b.text for b in blocks] == ["Real text"]


def test_redacted_text_is_removed_from_the_file_not_just_covered(two_show_pdf):
    out = redact_where(two_show_pdf, lambda t: "Beta Cast" in t)
    assert find_leaks(out, "Beta Cast") == []
    assert find_leaks(out, "900 each") == []


def test_kept_text_survives(two_show_pdf):
    out = redact_where(two_show_pdf, lambda t: "Beta Cast" in t)
    text = pymupdf.open(stream=out, filetype="pdf")[0].get_text()
    assert "Alpha Hour" in text
    assert "Insertion Order" in text


def test_redacting_nothing_keeps_every_block(two_show_pdf):
    out = redact_blocks(two_show_pdf, [])
    before, _ = extract_blocks(two_show_pdf)
    after, _ = extract_blocks(out)
    assert [b.text for b in after] == [b.text for b in before]


def test_rotated_page_redacts_the_right_block():
    doc = new_doc()
    page = doc.new_page()
    page.insert_text((72, 72), "Alpha keeps this")
    page.insert_text((72, 300), "Beta loses this")
    page.set_rotation(90)
    out = redact_where(to_bytes(doc), lambda t: "Beta" in t)

    assert find_leaks(out, "Beta loses") == []
    assert "Alpha keeps this" in pymupdf.open(stream=out, filetype="pdf")[0].get_text()


def test_multi_page_redaction_only_touches_listed_pages():
    doc = new_doc()
    doc.new_page().insert_text((72, 72), "Alpha page one")
    doc.new_page().insert_text((72, 72), "Beta page two")
    doc.new_page().insert_text((72, 72), "Alpha page three")
    out = redact_where(to_bytes(doc), lambda t: "Beta" in t)

    result = pymupdf.open(stream=out, filetype="pdf")
    assert [p.get_text().strip() for p in result] == [
        "Alpha page one",
        "",
        "Alpha page three",
    ]


# ---------------------------------------------------------------------------
# Images: the classifier only reads text, so an image is never classified.
# Only image pixels underneath a KEPT text block may survive.
# ---------------------------------------------------------------------------


def test_standalone_image_is_removed():
    doc = new_doc()
    page = doc.new_page()
    page.insert_text((72, 72), "Alpha terms")
    page.insert_image(pymupdf.Rect(72, 300, 272, 400), pixmap=solid_pixmap(200, 100))
    pdf = to_bytes(doc)
    assert count_color(pdf) > 0  # sanity: the red image renders before redaction

    out = redact_where(pdf, lambda t: False)  # keep every text block
    assert count_color(out) == 0


def test_scanned_page_keeps_only_pixels_under_kept_blocks():
    """
    A scanned page with an OCR text layer: one full-page image, with text on
    top. Redacting one block must not leave the rest of the scan readable.
    """
    doc = new_doc()
    page = doc.new_page()
    page.insert_image(page.rect, pixmap=solid_pixmap(100, 140))
    page.insert_text((72, 100), "Alpha scanned terms", fontsize=14)
    page.insert_text((72, 400), "Beta scanned terms", fontsize=14)
    pdf = to_bytes(doc)

    blocks, _ = extract_blocks(pdf)
    alpha = next(b for b in blocks if "Alpha" in b.text)
    beta = next(b for b in blocks if "Beta" in b.text)
    out = redact_blocks(pdf, [beta])

    assert count_color(out, clip=pymupdf.Rect(alpha.bbox)) > 0
    assert count_color(out, clip=pymupdf.Rect(beta.bbox)) == 0
    # The rest of the page (no kept text on it) is scrubbed too.
    assert count_color(out, clip=pymupdf.Rect(72, 600, 500, 800)) == 0
    assert find_leaks(out, "Beta scanned") == []


# ---------------------------------------------------------------------------
# Annotations, form fields, links
# ---------------------------------------------------------------------------


def test_form_field_value_does_not_survive_redaction():
    doc = new_doc()
    page = doc.new_page()
    page.insert_text((72, 72), "Alpha terms")
    widget = pymupdf.Widget()
    widget.field_type = pymupdf.PDF_WIDGET_TYPE_TEXT
    widget.field_name = "beta_rate"
    widget.field_value = "Beta rate 900"
    widget.rect = pymupdf.Rect(72, 300, 300, 320)
    page.add_widget(widget)

    out = redact_where(to_bytes(doc), lambda t: "Beta" in t)
    assert find_leaks(out, "Beta rate") == []


def test_kept_form_field_value_stays_visible():
    doc = new_doc()
    page = doc.new_page()
    widget = pymupdf.Widget()
    widget.field_type = pymupdf.PDF_WIDGET_TYPE_TEXT
    widget.field_name = "alpha_rate"
    widget.field_value = "Alpha rate 1200"
    widget.rect = pymupdf.Rect(72, 300, 300, 320)
    page.add_widget(widget)

    out = redact_where(to_bytes(doc), lambda t: False)
    assert "Alpha rate 1200" in pymupdf.open(stream=out, filetype="pdf")[0].get_text()


def test_redacted_annotation_is_not_left_behind_in_the_file():
    doc = new_doc()
    page = doc.new_page()
    page.insert_text((72, 72), "Alpha terms")
    annot = page.add_freetext_annot(pymupdf.Rect(72, 300, 300, 330), "Beta note 900")
    annot.update()

    out = redact_where(to_bytes(doc), lambda t: "Beta" in t)
    assert find_leaks(out, "Beta note") == []


def test_link_over_redacted_text_is_not_left_behind_in_the_file():
    doc = new_doc()
    page = doc.new_page()
    page.insert_text((72, 72), "Alpha terms")
    page.insert_text((72, 200), "Beta media kit")
    page.insert_link(
        {
            "kind": pymupdf.LINK_URI,
            "from": pymupdf.Rect(72, 188, 200, 203),
            "uri": "https://example.com/beta-cast-rates",
        }
    )

    out = redact_where(to_bytes(doc), lambda t: "Beta" in t)
    assert find_leaks(out, "beta-cast-rates") == []


# ---------------------------------------------------------------------------
# Document-level data the classifier never sees
# ---------------------------------------------------------------------------


@pytest.fixture
def pdf_with_document_extras() -> bytes:
    doc = new_doc()
    doc.new_page().insert_text((72, 72), "Alpha terms")
    doc.set_metadata({"title": "Beta Cast IO", "subject": "Beta Cast rates"})
    doc.set_xml_metadata("<x:xmpmeta xmlns:x='adobe:ns:meta/'>Beta Cast XMP</x:xmpmeta>")
    doc.set_toc([[1, "Beta Cast section", 1]])
    doc.embfile_add("beta.txt", b"Beta Cast attachment")
    return to_bytes(doc)


@pytest.mark.parametrize(
    "where", ["document metadata", "XMP metadata", "bookmarks", "embedded file"]
)
def test_document_level_data_is_scrubbed(pdf_with_document_extras, where):
    out = redact_where(pdf_with_document_extras, lambda t: False)
    leaks = find_leaks(out, "Beta Cast")
    assert not any(where in leak for leak in leaks), leaks


def test_page_thumbnail_is_removed():
    doc = new_doc()
    page = doc.new_page()
    page.insert_text((72, 72), "Alpha terms")
    marker = b"BETATHUMB"
    thumb = doc.get_new_xref()
    doc.update_object(
        thumb,
        f"<< /Type /XObject /Subtype /Image /Width {len(marker)} /Height 1 "
        "/ColorSpace /DeviceGray /BitsPerComponent 8 >>",
    )
    doc.update_stream(thumb, marker)
    doc.xref_set_key(page.xref, "Thumb", f"{thumb} 0 R")

    out = redact_where(to_bytes(doc), lambda t: False)
    assert find_leaks(out, "BETATHUMB") == []


# ---------------------------------------------------------------------------
# Content that exists in the file but is not visible on the page
# ---------------------------------------------------------------------------


def test_text_outside_the_cropbox_does_not_survive():
    doc = new_doc()
    page = doc.new_page()
    page.insert_text((72, 72), "Alpha terms")
    page.insert_text((72, 780), "Beta cropped rate")
    page.set_cropbox(pymupdf.Rect(0, 0, page.rect.width, 700))

    out = redact_where(to_bytes(doc), lambda t: False)
    assert find_leaks(out, "Beta cropped") == []


def test_text_outside_the_page_does_not_survive():
    doc = new_doc()
    page = doc.new_page()
    page.insert_text((72, 72), "Alpha terms")
    page.insert_text((72, -50), "Beta offpage rate")

    out = redact_where(to_bytes(doc), lambda t: False)
    assert find_leaks(out, "Beta offpage") == []


def test_hidden_layer_text_is_extracted_so_it_can_be_classified():
    doc = new_doc()
    page = doc.new_page()
    page.insert_text((72, 72), "Alpha terms")
    hidden = doc.add_ocg("draft notes", on=False)
    page.insert_text((72, 400), "Beta hidden rate", oc=hidden)
    pdf = to_bytes(doc)

    blocks, _ = extract_blocks(pdf)
    assert "Beta hidden rate" in [b.text for b in blocks]

    out = redact_where(pdf, lambda t: "Beta" in t)
    assert find_leaks(out, "Beta hidden") == []


def test_text_shown_only_while_a_layer_is_off_is_extracted():
    """Optional content can be set to appear only when another layer is off."""
    doc = new_doc()
    page = doc.new_page()
    visible_layer = doc.add_ocg("final", on=True)
    only_when_off = doc.set_ocmd(ocgs=[visible_layer], policy="AllOff")
    page.insert_text((72, 400), "Beta inverse rate", oc=only_when_off)
    pdf = to_bytes(doc)

    assert "Beta inverse rate" in [b.text for b in extract_blocks(pdf)[0]]
    out = redact_where(pdf, lambda t: "Beta" in t)
    assert find_leaks(out, "Beta inverse") == []


def test_block_ids_line_up_between_extract_and_redact_with_form_fields():
    """
    extract_blocks() and redact_blocks() must see the same blocks in the same
    order, or a block ID from classification would redact the wrong region.
    """
    doc = new_doc()
    page = doc.new_page()
    page.insert_text((72, 72), "Alpha terms")
    widget = pymupdf.Widget()
    widget.field_type = pymupdf.PDF_WIDGET_TYPE_TEXT
    widget.field_name = "f"
    widget.field_value = "Beta field"
    widget.rect = pymupdf.Rect(72, 150, 300, 170)
    page.add_widget(widget)
    page.insert_text((72, 250), "Gamma terms")
    pdf = to_bytes(doc)

    blocks, _ = extract_blocks(pdf)
    out = redact_blocks(pdf, [b for b in blocks if "Beta" in b.text])
    remaining = [b.text for b in extract_blocks(out)[0]]
    assert remaining == ["Alpha terms", "Gamma terms"]
