"""
PDF extraction and redaction using PyMuPDF (fitz).

- extract_blocks(): Parse a PDF into a list of TextBlock objects.
- redact_blocks():  Permanently redact specified blocks from a PDF.

Both functions first run the same normalization (_open_normalized), so the
blocks the classifier sees are exactly the blocks redaction acts on, and
content the classifier would otherwise never see (form fields, annotations,
hidden layers, text outside the visible page) is either made visible to it
or removed.

Redaction is fail-closed: only text blocks the caller keeps, and image pixels
underneath them, survive. Everything else in the file that could carry
contract details is dropped.
"""

import logging

import pymupdf  # PyMuPDF

from app.models import TextBlock

logger = logging.getLogger(__name__)

# Far enough out to cover anything drawn beyond the page edge.
_OFF_PAGE = 1e5

# Options for writing the output file. garbage=4 drops every object the
# document no longer references. Without it, apply_redactions() leaves the
# original, unredacted content streams in the file as orphaned objects.
_SAVE_OPTIONS = dict(garbage=4, deflate=True, clean=True)


def _open_normalized(pdf_bytes: bytes) -> pymupdf.Document:
    """
    Open a PDF and normalize it so that everything that can carry text is
    either ordinary page content or gone.

    Must stay deterministic: extract_blocks() and redact_blocks() both call
    it, and block IDs only line up if both see the same result.
    """

    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")

    # Drop optional content (layers). Text in a hidden layer is skipped by
    # extraction, so it would never be classified and never redacted.
    # Without /OCProperties every layer renders, including content set to show
    # only while another layer is off. Layer state is read when a document is
    # opened, so reopen it for the change to take effect.
    if doc.get_ocgs():
        doc.xref_set_key(doc.pdf_catalog(), "OCProperties", "null")
        data = doc.tobytes()
        doc.close()
        doc = pymupdf.open(stream=data, filetype="pdf")

    # Flatten annotations and form fields into page content. Their text then
    # becomes ordinary blocks that classification and redaction both handle.
    doc.bake(annots=True, widgets=True)

    for page in doc:
        # Remove anything outside the visible page: content hidden by the
        # cropbox, or drawn beyond the page edge. Text there never shows up in
        # extraction, so it can never be classified, and would otherwise
        # survive redaction untouched.
        visible = page.rect
        outside = [
            pymupdf.Rect(-_OFF_PAGE, -_OFF_PAGE, _OFF_PAGE, visible.y0),
            pymupdf.Rect(-_OFF_PAGE, visible.y1, _OFF_PAGE, _OFF_PAGE),
            pymupdf.Rect(-_OFF_PAGE, visible.y0, visible.x0, visible.y1),
            pymupdf.Rect(visible.x1, visible.y0, _OFF_PAGE, visible.y1),
        ]
        for rect in outside:
            page.add_redact_annot(rect)
        page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_PIXELS)

    return doc


def _iter_text_blocks(page: pymupdf.Page):
    """Yield (bbox, text) for each non-empty text block on a page."""

    # get_text("dict") returns structured data with blocks -> lines -> spans
    for block in page.get_text("dict").get("blocks", []):
        # Skip image blocks (type 1); keep text blocks (type 0)
        if block.get("type") != 0:
            continue

        # Concatenate all span text within the block
        text_parts: list[str] = []
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                text_parts.append(span.get("text", ""))

        text = " ".join(text_parts).strip()
        if text:
            yield block["bbox"], text


def extract_blocks(pdf_bytes: bytes) -> tuple[list[TextBlock], int]:
    """
    Extract text blocks from a PDF.

    Each block gets a sequential block_id, its page number,
    bounding box coordinates, and concatenated text content.

    Returns:
        (blocks, page_count)
    """

    doc = _open_normalized(pdf_bytes)
    blocks: list[TextBlock] = []

    for page in doc:
        for bbox, text in _iter_text_blocks(page):
            blocks.append(
                TextBlock(
                    block_id=len(blocks),
                    page_number=page.number + 1,  # 1-indexed for readability
                    bbox=list(bbox),
                    text=text,
                )
            )

    page_count = len(doc)
    doc.close()

    logger.info("Extracted %d text blocks from %d pages", len(blocks), page_count)
    return blocks, page_count


def _uncovered_rects(area: pymupdf.Rect, keep: list[pymupdf.Rect]) -> list[pymupdf.Rect]:
    """
    Split `area` into rectangles that together cover every part of it NOT
    inside one of the `keep` rectangles.

    Works on the grid formed by all the rectangle edges, then merges
    neighbouring uncovered cells in each row to keep the count down.
    """

    keep = [r & area for r in keep if r.intersects(area)]
    if not keep:
        return [pymupdf.Rect(area)]

    xs = sorted({area.x0, area.x1, *(r.x0 for r in keep), *(r.x1 for r in keep)})
    ys = sorted({area.y0, area.y1, *(r.y0 for r in keep), *(r.y1 for r in keep)})

    result: list[pymupdf.Rect] = []
    for y0, y1 in zip(ys, ys[1:]):
        run: pymupdf.Rect | None = None
        for x0, x1 in zip(xs, xs[1:]):
            cell = pymupdf.Rect(x0, y0, x1, y1)
            covered = any(r.contains(cell) for r in keep)
            if covered:
                if run is not None:
                    result.append(run)
                    run = None
            elif run is None:
                run = cell
            else:
                run.x1 = x1
        if run is not None:
            result.append(run)
    return result


def _scrub_document(doc: pymupdf.Document) -> None:
    """Remove document-level data that redaction of page content never touches."""

    doc.set_metadata({})
    doc.del_xml_metadata()
    doc.set_toc([])  # bookmarks
    for name in doc.embfile_names():
        doc.embfile_del(name)
    for page in doc:
        # Embedded page thumbnails are pictures of the unredacted page.
        if doc.xref_get_key(page.xref, "Thumb")[0] != "null":
            doc.xref_set_key(page.xref, "Thumb", "null")


def redact_blocks(pdf_bytes: bytes, blocks_to_redact: list[TextBlock]) -> bytes:
    """
    Permanently redact the given blocks from the PDF.

    Uses PyMuPDF redaction annotations followed by apply_redactions()
    so the underlying text is truly removed (not just hidden), then strips
    images outside kept text, document metadata, and orphaned objects.

    Returns:
        The redacted PDF as bytes.
    """

    doc = _open_normalized(pdf_bytes)

    # Group blocks by page for efficient processing
    blocks_by_page: dict[int, list[TextBlock]] = {}
    for block in blocks_to_redact:
        page_idx = block.page_number - 1  # Convert back to 0-indexed
        blocks_by_page.setdefault(page_idx, []).append(block)

    for page in doc:
        # Pass 1: redact the listed text blocks. PyMuPDF fills redacted areas
        # white by default. Image pixels under them are blanked too.
        for block in blocks_by_page.get(page.number, []):
            page.add_redact_annot(pymupdf.Rect(block.bbox))
        if page.first_annot is not None:
            page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_PIXELS)

        # Pass 2: images. The classifier only reads text, so an image is never
        # classified. Keep image pixels only where they sit under a kept text
        # block (for example the scan behind an OCR text layer) and blank the
        # rest: logos, signatures, scanned pages with no text layer.
        kept = [pymupdf.Rect(bbox) for bbox, _ in _iter_text_blocks(page)]
        for info in page.get_image_info():
            image_area = pymupdf.Rect(info["bbox"]) & page.rect
            if image_area.is_empty:
                continue
            for rect in _uncovered_rects(image_area, kept):
                page.add_redact_annot(rect)
        if page.first_annot is not None:
            page.apply_redactions(
                images=pymupdf.PDF_REDACT_IMAGE_PIXELS,
                graphics=pymupdf.PDF_REDACT_LINE_ART_NONE,
                text=pymupdf.PDF_REDACT_TEXT_NONE,
            )

    _scrub_document(doc)

    redacted_bytes = doc.tobytes(**_SAVE_OPTIONS)
    doc.close()

    logger.info(
        "Redacted %d blocks across %d pages",
        len(blocks_to_redact),
        len(blocks_by_page),
    )
    return redacted_bytes
