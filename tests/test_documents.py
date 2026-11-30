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
