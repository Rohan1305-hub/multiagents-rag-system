from agents.orchestrator_agent import orchestrator_agent


def test_orchestrator_happy_path(monkeypatch):
    class FakeDoc:
        def __init__(self, text):
            self.page_content = text

    class FakeChain:
        def __init__(self, response):
            self.response = response

        def invoke(self, payload):
            return self.response

    def fake_retrieval(query, source_type, source_value, k=3):
        return [FakeDoc("Python is a programming language.")]

    monkeypatch.setattr("agents.orchestrator_agent.retrieval_agent", fake_retrieval)
    monkeypatch.setattr(
        "agents.orchestrator_agent.build_summary_chain",
        lambda: FakeChain("Python overview"),
    )
    monkeypatch.setattr(
        "agents.orchestrator_agent.build_generation_chain",
        lambda source_type, source_value, k=3: FakeChain("Python is a programming language."),
    )
    monkeypatch.setattr(
        "agents.orchestrator_agent.build_verification_chain",
        lambda: FakeChain("Fully supported\nConfidence: 0.9\nThe answer is supported by the context."),
    )

    result = orchestrator_agent("What is Python?", "text", "Python is a programming language.")

    assert result["status"] == "Verified"
    assert result["confidence"] == 0.9
    assert "Python" in result["answer"]
    assert "summary" in result
    assert "metrics" in result


def test_orchestrator_handles_retrieval_error(monkeypatch):
    def fake_retrieval(query, source_type, source_value, k=3):
        raise RuntimeError("vector db unavailable")

    monkeypatch.setattr("agents.orchestrator_agent.retrieval_agent", fake_retrieval)

    result = orchestrator_agent("What is Python?", "text", "Python is a programming language.")
    assert "error" in result
    assert "Retrieval failed" in result["error"]


def test_orchestrator_retries_on_low_confidence(monkeypatch):
    class FakeDoc:
        def __init__(self, text):
            self.page_content = text

    class FakeGenerationChain:
        def __init__(self):
            self.calls = 0

        def invoke(self, payload):
            self.calls += 1
            if self.calls == 1:
                return "I could not find direct evidence for this question."
            return "Python is a programming language."

    class FakeSummaryChain:
        def invoke(self, payload):
            return "Python overview"

    class FakeVerificationChain:
        def __init__(self):
            self.calls = 0

        def invoke(self, payload):
            self.calls += 1
            if self.calls == 1:
                return "Not supported\nConfidence: 0.2\nThe answer is not supported by the context."
            return "Fully supported\nConfidence: 0.9\nThe answer is supported by the context."

    calls = {"retrieval": 0}
    generation_chain = FakeGenerationChain()
    verification_chain = FakeVerificationChain()

    def fake_retrieval(query, source_type, source_value, k=3):
        calls["retrieval"] += 1
        if calls["retrieval"] == 1:
            return [FakeDoc("Weak context")]
        return [FakeDoc("Python is a programming language.")]

    monkeypatch.setattr("agents.orchestrator_agent.retrieval_agent", fake_retrieval)
    monkeypatch.setattr(
        "agents.orchestrator_agent.build_summary_chain",
        lambda: FakeSummaryChain(),
    )
    monkeypatch.setattr(
        "agents.orchestrator_agent.build_generation_chain",
        lambda source_type, source_value, k=3: generation_chain,
    )
    monkeypatch.setattr(
        "agents.orchestrator_agent.build_verification_chain",
        lambda: verification_chain,
    )

    result = orchestrator_agent("What is Python?", "text", "Python is a programming language.")

    assert calls["retrieval"] == 2
    assert result["status"] == "Verified"
    assert result["confidence"] == 0.9
    assert result["metrics"]["retries"] == 1
