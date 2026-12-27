"""
End-to-end checks through the FastAPI endpoints, with Claude mocked out.
"""

import pytest
from fastapi.testclient import TestClient

from app import main
from app.models import ClassifyResponse
from tests.conftest import find_leaks, new_doc, to_bytes


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    main.documents.clear()
    yield TestClient(main.app)
    main.documents.clear()


def upload(client, pdf: bytes):
    return client.post(
        "/api/upload", files={"file": ("contract.pdf", pdf, "application/pdf")}
    )


def fake_classifier(monkeypatch, by_text: dict, shows: list[str]):
    """Mock Claude: assign each block by the first matching text fragment."""

    async def classify(blocks):
        assignments = {key: [] for key in [*shows, "GLOBAL", "GLOBAL_REDACT", "UNCLASSIFIED"]}
        for block in blocks:
            keys = [key for fragment, key in by_text.items() if fragment in block.text]
            for key in keys or ["UNCLASSIFIED"]:
                assignments[key].append(block.block_id)
        return ClassifyResponse(shows=shows, assignments=assignments)

    monkeypatch.setattr(main, "classify_blocks", classify)


def upload_and_classify(client, monkeypatch, pdf, by_text, shows) -> str:
    fake_classifier(monkeypatch, by_text, shows)
    document_id = upload(client, pdf).json()["document_id"]
    assert client.post("/api/classify", json={"document_id": document_id}).status_code == 200
    return document_id


# ---------------------------------------------------------------------------
# Upload
# ---------------------------------------------------------------------------


def test_upload_rejects_non_pdf(client):
    resp = client.post("/api/upload", files={"file": ("notes.txt", b"hi", "text/plain")})
    assert resp.status_code == 400


def test_upload_rejects_empty_file(client):
    resp = client.post("/api/upload", files={"file": ("x.pdf", b"", "application/pdf")})
    assert resp.status_code == 400


def test_upload_rejects_pdf_with_no_text(client):
    doc = new_doc()
    doc.new_page()
    assert upload(client, to_bytes(doc)).status_code == 422


def test_upload_returns_blocks(client, two_show_pdf):
    body = upload(client, two_show_pdf).json()
    assert body["page_count"] == 1
    assert len(body["blocks"]) == 5


# ---------------------------------------------------------------------------
# Redact
# ---------------------------------------------------------------------------

STANDARD = {
    "Insertion Order": "GLOBAL",
    "Alpha Hour": "Alpha Hour",
    "Beta Cast": "Beta Cast",
    "Grand total": "GLOBAL_REDACT",
}


def test_redacted_copy_keeps_only_its_show_and_shared_terms(client, monkeypatch, two_show_pdf):
    document_id = upload_and_classify(
        client, monkeypatch, two_show_pdf, STANDARD, ["Alpha Hour", "Beta Cast"]
    )
    resp = client.post(
        "/api/redact", json={"document_id": document_id, "selected_show": "Alpha Hour"}
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "application/pdf"

    out = resp.content
    assert find_leaks(out, "Alpha Hour") != []  # kept
    assert find_leaks(out, "Insertion Order") != []  # kept (GLOBAL)
    assert find_leaks(out, "Beta Cast") == []  # other show
    assert find_leaks(out, "Grand total") == []  # GLOBAL_REDACT
    assert find_leaks(out, "Smudged footnote") == []  # UNCLASSIFIED


def test_block_tagged_global_and_other_show_is_redacted(client, monkeypatch, two_show_pdf):
    # The mock tags the Beta Cast block as both "Beta Cast" and GLOBAL.
    overlapping = {**STANDARD, "Beta Cast: 6": "GLOBAL"}
    document_id = upload_and_classify(
        client, monkeypatch, two_show_pdf, overlapping, ["Alpha Hour", "Beta Cast"]
    )
    resp = client.post(
        "/api/redact", json={"document_id": document_id, "selected_show": "Alpha Hour"}
    )
    assert find_leaks(resp.content, "Beta Cast") == []


def test_redact_before_classify_is_rejected(client, two_show_pdf):
    document_id = upload(client, two_show_pdf).json()["document_id"]
    resp = client.post(
        "/api/redact", json={"document_id": document_id, "selected_show": "Alpha Hour"}
    )
    assert resp.status_code == 400


def test_redact_unknown_show_is_rejected(client, monkeypatch, two_show_pdf):
    document_id = upload_and_classify(
        client, monkeypatch, two_show_pdf, STANDARD, ["Alpha Hour", "Beta Cast"]
    )
    resp = client.post(
        "/api/redact", json={"document_id": document_id, "selected_show": "Gamma"}
    )
    assert resp.status_code == 400


def test_redact_unknown_document_is_404(client):
    resp = client.post("/api/redact", json={"document_id": "nope", "selected_show": "Alpha"})
    assert resp.status_code == 404


def test_show_name_with_curly_apostrophe_downloads(client, monkeypatch):
    doc = new_doc()
    page = doc.new_page()
    page.insert_text((72, 72), "Shared terms")
    page.insert_text((72, 150), "Dont Panic spots")
    pdf = to_bytes(doc)

    document_id = upload_and_classify(
        client,
        monkeypatch,
        pdf,
        {"Shared": "GLOBAL", "Dont Panic": "Don’t Panic"},
        ["Don’t Panic"],
    )
    resp = client.post(
        "/api/redact", json={"document_id": document_id, "selected_show": "Don’t Panic"}
    )
    assert resp.status_code == 200
    assert "filename*=UTF-8''redacted_Don%E2%80%99t%20Panic.pdf" in resp.headers[
        "content-disposition"
    ]


def test_classify_without_api_key_is_503(client, monkeypatch, two_show_pdf):
    document_id = upload(client, two_show_pdf).json()["document_id"]
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    resp = client.post("/api/classify", json={"document_id": document_id})
    assert resp.status_code == 503
