# pyre-ignore-all-errors
"""
Pydantic models for request/response validation.
"""

from pydantic import BaseModel


class TextBlock(BaseModel):
    """A single text block extracted from a PDF page."""
    block_id: int
    page_number: int
    bbox: list[float]  # [x0, y0, x1, y1]
    text: str


class UploadResponse(BaseModel):
    """Returned after a successful PDF upload and extraction."""
    document_id: str
    blocks: list[TextBlock]
    page_count: int


class ClassifyRequest(BaseModel):
    """Request body for the classification endpoint."""
    document_id: str


# Assignment keys that are categories, not shows.
RESERVED_CATEGORIES = frozenset({"GLOBAL", "GLOBAL_REDACT", "UNCLASSIFIED"})


class ClassifyResponse(BaseModel):
    """AI classification result mapping block IDs to shows."""
    shows: list[str]
    assignments: dict[str, list[int]]  # show_name | "GLOBAL" | "UNCLASSIFIED" -> [block_ids]

    def kept_block_ids(self, selected_show: str) -> set[int]:
        """
        Block IDs to keep in the selected show's redacted copy: its own blocks
        plus GLOBAL ones.

        Fail-closed: a block the model also put under any other key (another
        show, GLOBAL_REDACT, UNCLASSIFIED) is redacted, even though the prompt
        asks for exactly one category per block.
        """
        keep = set(self.assignments.get(selected_show, []))
        keep.update(self.assignments.get("GLOBAL", []))
        for key, ids in self.assignments.items():
            if key not in (selected_show, "GLOBAL"):
                keep.difference_update(ids)
        return keep


class RedactRequest(BaseModel):
    """Request body for the redaction endpoint."""
    document_id: str
    selected_show: str


# ---------------------------------------------------------------------------
# Data extraction models (for Google Sheets export)
# ---------------------------------------------------------------------------


class ShowData(BaseModel):
    """Structured data extracted from a contract — one row per insertion date."""
    podcast_booked: str
    agency: str
    advertiser: str
    type: str
    insertion_date_per_io: str  # single date MM/DD/YYYY
    draft_required_yn: str  # "Y" / "N"
    impressions: str
    amount: str  # per-insertion net price
    payment_terms: str
    requires_pixel_tracker_yn: str  # "Y" / "N"
    notes: str


class ExtractRequest(BaseModel):
    """Request body for the data extraction endpoint."""
    document_id: str


class ExtractResponse(BaseModel):
    """Result of extracting structured data and pushing to Google Sheets."""
    shows: list[ShowData]
    rows_added: int
    sheet_url: str
