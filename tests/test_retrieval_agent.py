from agents.retrieval_agent import retrieval_agent


def test_retrieval_reranker_prioritizes_definition_chunk(monkeypatch):
    class FakeDoc:
        def __init__(self, text):
            self.page_content = text

    class FakeRetriever:
        def __init__(self, docs):
            self._docs = docs

        def invoke(self, query):
            return self._docs

    class FakeDb:
        def __init__(self, docs):
            self._docs = docs

        def as_retriever(self, search_type=None, search_kwargs=None):
            return FakeRetriever(self._docs)

    docs = [
        FakeDoc("Chapter 3 Objectives of the project and design principles."),
        FakeDoc("Retrieval augmented generation (RAG) is a framework that combines retrieval with generation."),
        FakeDoc("Several chapter sections discuss scalability and implementation notes."),
    ]

    monkeypatch.setattr("agents.retrieval_agent.create_vector_db", lambda *args, **kwargs: FakeDb(docs))

    result = retrieval_agent("what is rag?", "pdf", "sample.pdf", k=1)

    assert len(result) == 1
    assert "retrieval augmented generation" in result[0].page_content.lower()


def test_retrieval_returns_empty_list_when_no_docs(monkeypatch):
    class FakeRetriever:
        def invoke(self, query):
            return []

    class FakeDb:
        def as_retriever(self, search_type=None, search_kwargs=None):
            return FakeRetriever()

    monkeypatch.setattr("agents.retrieval_agent.create_vector_db", lambda *args, **kwargs: FakeDb())

    result = retrieval_agent("what is rag?", "pdf", "sample.pdf", k=3)

    assert result == []
