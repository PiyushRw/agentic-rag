from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import numpy as np
import pytest
from sqlalchemy import create_engine

from backend.database import connection
from backend.retrieval import indexes
from backend.services import document_service as documents


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(documents.settings, 'documents_dir', tmp_path / 'documents')
    monkeypatch.setattr(documents.settings, 'indexes_dir', tmp_path / 'indexes')
    engine = create_engine(f'sqlite:///{tmp_path / "test.db"}')
    from sqlalchemy import event

    @event.listens_for(engine, 'connect')
    def foreign_keys(conn, _):
        conn.execute('PRAGMA foreign_keys=ON')

    monkeypatch.setattr(connection, 'engine', engine)
    monkeypatch.setattr(connection, 'SessionLocal', connection.sessionmaker(bind=engine, expire_on_commit=False))
    connection.init_db()
    manager = indexes.IndexManager()
    monkeypatch.setattr(documents, 'index_manager', manager)
    monkeypatch.setattr(indexes, 'embed_texts', vectors)
    monkeypatch.setattr(documents, 'embed_texts', vectors)
    yield manager
    engine.dispose()


def vectors(texts):
    return np.ones((len(texts), 3), dtype='float32')


def test_simultaneous_duplicate_keeps_the_original_file(workspace, monkeypatch):
    gate = Barrier(2)

    def embed(texts):
        gate.wait(timeout=5)
        return vectors(texts)

    monkeypatch.setattr(documents, 'embed_texts', embed)
    content = b'Synthetic shipment policy for Mars.'

    def upload():
        try:
            return documents.upload_document('policy.txt', content)
        except documents.DuplicateDocumentError:
            return None

    with ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(upload) for _ in range(2)]
        results = [job.result(timeout=10) for job in jobs]
    assert sum(doc is not None for doc in results) == 1
    files = list(documents.settings.documents_dir.iterdir())
    assert len(files) == 1
    assert files[0].read_bytes() == content
    assert len(documents.list_documents()) == 1


@pytest.mark.parametrize('store', ['faiss', 'bm25'])
def test_startup_rebuilds_corrupt_index_from_sqlite(workspace, store):
    documents.upload_document('policy.txt', b'Synthetic return policy.')
    getattr(workspace, store).path.write_bytes(b'incomplete index file')
    reopened = indexes.IndexManager()
    assert reopened.startup() == 'rebuilt'
    assert len(reopened.faiss.ids()) == 1
    assert set(reopened.bm25.ids) == reopened.faiss.ids()


def test_runtime_recovery_cleans_failed_upload(workspace, monkeypatch):
    documents.upload_document('keep.txt', b'Synthetic return policy.')
    first_ids = workspace.faiss.ids()
    save = workspace.faiss.save

    def fail_once():
        monkeypatch.setattr(workspace.faiss, 'save', save)
        raise OSError('simulated index write failure')

    monkeypatch.setattr(workspace.faiss, 'save', fail_once)
    with pytest.raises(indexes.IndexUnavailableError):
        documents.upload_document('discard.txt', b'Another synthetic policy.')
    assert workspace.faiss.ids() == first_ids
    assert set(workspace.bm25.ids) == first_ids
    assert [doc.filename for doc in documents.list_documents()] == ['keep.txt']
    assert len(list(documents.settings.documents_dir.iterdir())) == 1


def test_delete_recovers_index_and_removes_original(workspace, monkeypatch):
    doc = documents.upload_document('discard.txt', b'A synthetic policy.')
    save = workspace.faiss.save

    def fail_once():
        monkeypatch.setattr(workspace.faiss, 'save', save)
        raise OSError('simulated index write failure')

    monkeypatch.setattr(workspace.faiss, 'save', fail_once)
    documents.delete_document(doc.id)
    assert workspace.is_empty and not workspace.bm25.ids
    assert not documents.list_documents()
    assert not list(documents.settings.documents_dir.iterdir())
