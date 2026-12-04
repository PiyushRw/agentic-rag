import json
from time import sleep

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from backend.api import chat_stream
from backend.graph import builder, nodes


def test_stream_times_the_node_and_skips_provider_for_empty_library(monkeypatch):
    def slow_understand(state):
        sleep(0.05)
        return nodes.understand_query(state)

    monkeypatch.setattr(builder, 'understand_query', slow_understand)
    monkeypatch.setattr(nodes, 'get_llm', lambda: pytest.fail('Empty library cannot use a provider'))
    monkeypatch.setattr(chat_stream, 'rag_graph', builder.build_graph())
    app = FastAPI()
    app.include_router(chat_stream.router)
    response = TestClient(app).post('/chat/stream', json={'question': 'Synthetic question'})
    assert response.status_code == 200
    events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith('data: ')]
    assert events[0]['type'] == 'node_done'
    assert events[0]['node'] == 'understand_query'
    assert events[0]['duration_ms'] >= 45
    assert events[-1]['type'] == 'final'
    assert 'upload a document' in events[-1]['answer']
