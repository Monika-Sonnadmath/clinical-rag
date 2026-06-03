"""
Tests for clinical-rag pipeline logic.
Tests the config, response model and chunking behaviour
without requiring an OpenAI API key.
"""

import pytest
from unittest.mock import MagicMock, patch
from src.rag_pipeline import RAGConfig, RAGResponse, ClinicalRAG


class TestRAGConfig:

    def test_defaults(self):
        config = RAGConfig()
        assert config.temperature == 0.0
        assert config.chunk_size == 500
        assert config.retrieval_k == 4

    def test_temperature_zero_by_default(self):
        # Clinical accuracy requires deterministic responses
        config = RAGConfig()
        assert config.temperature == 0.0

    def test_custom_config(self):
        config = RAGConfig(model="gpt-4o", chunk_size=300, retrieval_k=6)
        assert config.model == "gpt-4o"
        assert config.chunk_size == 300
        assert config.retrieval_k == 6


class TestRAGResponse:

    def test_has_answer_true(self):
        r = RAGResponse(answer="The patient was prescribed amoxicillin 500mg.")
        assert r.has_answer is True

    def test_has_answer_false_when_not_in_context(self):
        r = RAGResponse(answer="This information is not in the context provided.")
        assert r.has_answer is False

    def test_has_answer_false_when_empty(self):
        r = RAGResponse(answer="")
        assert r.has_answer is False

    def test_sources_default_empty(self):
        r = RAGResponse(answer="Some answer")
        assert r.sources == []

    def test_confidence_levels(self):
        for level in ["high", "medium", "low"]:
            r = RAGResponse(answer="answer", confidence=level)
            assert r.confidence == level


class TestClinicalRAG:

    def test_raises_without_documents(self):
        rag = ClinicalRAG()
        with pytest.raises(RuntimeError, match="No documents loaded"):
            rag.ask("What medications were prescribed?")

    def test_load_existing_returns_false_when_no_store(self, tmp_path):
        config = RAGConfig(persist_directory=str(tmp_path / "nonexistent"))
        rag = ClinicalRAG(config=config)
        assert rag.load_existing() is False

    def test_config_applied(self):
        config = RAGConfig(model="gpt-4o", chunk_size=300)
        rag = ClinicalRAG(config=config)
        assert rag.config.model == "gpt-4o"
        assert rag.config.chunk_size == 300
