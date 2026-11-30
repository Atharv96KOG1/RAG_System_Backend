from io import BytesIO

import pytest
from fastapi import BackgroundTasks, HTTPException
from starlette.datastructures import UploadFile

from src.api.routes import documents


@pytest.fixture
def isolated_upload_state(tmp_path, monkeypatch):
    monkeypatch.setattr(documents.state, "documents", {})
    monkeypatch.setattr(documents.state, "active_hashes", [])
    monkeypatch.setattr(documents.settings, "data_dir", tmp_path)


def _upload(filename, contents):
    return documents.upload_document(
        UploadFile(filename=filename, file=BytesIO(contents)),
        BackgroundTasks(),
    )


def test_uploads_with_same_filename_keep_distinct_source_files(
    isolated_upload_state,
):
    _upload("report.pdf", b"first document")
    first_hash = next(iter(documents.state.documents))
    first_path = documents.state.documents[first_hash]["source_path"]

    _upload("report.pdf", b"second document")
    second_hash = next(file_hash for file_hash in documents.state.documents if file_hash != first_hash)
    second_path = documents.state.documents[second_hash]["source_path"]

    assert first_path != second_path
    assert first_path.read_bytes() == b"first document"
    assert second_path.read_bytes() == b"second document"


def test_upload_rejects_missing_filename(isolated_upload_state):
    with pytest.raises(HTTPException) as exc_info:
        _upload(None, b"document contents")

    assert exc_info.value.status_code == 400


def test_background_ingest_skips_document_removed_before_task_starts(
    isolated_upload_state,
    monkeypatch,
    tmp_path,
):
    doc = {"source_path": tmp_path / "report.pdf"}
    monkeypatch.setattr(documents.state, "documents", {})

    def fail_if_called(*args):
        raise AssertionError("removed documents should not be ingested")

    monkeypatch.setattr(documents, "ingest_document", fail_if_called)

    documents._ingest_in_background("removed-hash", doc["source_path"], doc)


def test_background_ingest_does_not_update_replacement_document(
    isolated_upload_state,
    monkeypatch,
    tmp_path,
):
    file_hash = "same-hash"
    original_doc = {
        "source_path": tmp_path / "report.pdf",
        "ingest_status": "pending",
        "graph_status": "pending",
        "error": None,
    }
    replacement_doc = {
        "source_path": tmp_path / "report.pdf",
        "ingest_status": "pending",
        "graph_status": "pending",
        "error": None,
    }
    monkeypatch.setattr(documents.state, "documents", {file_hash: original_doc})
    monkeypatch.setattr(documents.state, "_embeddings", object())

    def replace_document(*args):
        documents.state.documents[file_hash] = replacement_doc
        return {"graph": None}

    monkeypatch.setattr(documents, "ingest_document", replace_document)

    documents._ingest_in_background(file_hash, original_doc["source_path"], original_doc)

    assert documents.state.documents[file_hash] is replacement_doc
    assert replacement_doc["ingest_status"] == "pending"
