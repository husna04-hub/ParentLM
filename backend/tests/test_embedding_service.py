"""Tests for local CPU-only Sentence Transformers embedding service."""

from __future__ import annotations

import math

import numpy as np
import pytest

from backend.app.services.embedding_service import (
    EmbeddingError,
    LocalEmbeddingService,
    clear_embedding_model_cache,
)


class _FakeTokenizer:
    def encode(self, text: str, add_special_tokens: bool = True, truncation: bool = False) -> list[int]:
        tokens = text.split()
        return ([101] + list(range(len(tokens))) + [102]) if add_special_tokens else list(range(len(tokens)))


class _FakeSentenceTransformer:
    def __init__(self, dim: int = 384, max_seq_length: int = 512, *, normalize: bool = True, fail: bool = False) -> None:
        self._dim = dim
        self.max_seq_length = max_seq_length
        self.tokenizer = _FakeTokenizer()
        self._normalize = normalize
        self._fail = fail
        self.calls: list[list[str]] = []

    def get_sentence_embedding_dimension(self) -> int:
        return self._dim

    def encode(self, texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True):
        self.calls.append(list(texts))
        if self._fail:
            raise RuntimeError("boom")
        vectors = []
        for idx, text in enumerate(texts):
            vec = np.zeros(self._dim, dtype=np.float32)
            vec[idx % self._dim] = 1.0
            vec[(idx + len(text)) % self._dim] += 0.5
            if self._normalize and normalize_embeddings:
                vec = vec / np.linalg.norm(vec)
            vectors.append(vec)
        return np.stack(vectors)


def test_empty_input_returns_empty_list():
    service = LocalEmbeddingService(model=_FakeSentenceTransformer())
    assert service.embed_texts([]) == []


def test_batch_embedding_dimensions_and_normalization():
    fake = _FakeSentenceTransformer(dim=384)
    service = LocalEmbeddingService(model=fake)
    texts = [f"Academic sentence number {i}" for i in range(5)]

    vectors = service.embed_texts(texts, batch_size=2)

    assert len(vectors) == 5
    assert [len(batch) for batch in fake.calls] == [2, 2, 1]
    for vec in vectors:
        assert len(vec) == 384
        norm = math.sqrt(sum(v * v for v in vec))
        assert 0.99 <= norm <= 1.01


def test_rejects_whitespace_only_and_invalid_batch_size():
    service = LocalEmbeddingService(model=_FakeSentenceTransformer())
    with pytest.raises(EmbeddingError) as exc:
        service.embed_texts(["Valid chunk", "   \n\t "])
    assert exc.value.code == "empty_embedding_input"

    with pytest.raises(EmbeddingError) as exc:
        service.embed_texts(["Valid chunk"], batch_size=0)
    assert exc.value.code == "invalid_batch_size"


def test_rejects_input_exceeding_512_tokens_without_truncation():
    service = LocalEmbeddingService(model=_FakeSentenceTransformer(max_seq_length=512), max_input_tokens=512)
    too_long = " ".join(f"word{i}" for i in range(515))

    with pytest.raises(EmbeddingError) as exc:
        service.embed_texts([too_long])
    assert exc.value.code == "embedding_input_too_long"


def test_rejects_unnormalized_and_failed_embedding_generation():
    bad_norm_service = LocalEmbeddingService(model=_FakeSentenceTransformer(dim=384, normalize=False))
    with pytest.raises(EmbeddingError) as exc:
        bad_norm_service.embed_texts(["Test sentence"])
    assert exc.value.code == "embedding_not_normalized"

    failing_service = LocalEmbeddingService(model=_FakeSentenceTransformer(fail=True))
    with pytest.raises(EmbeddingError) as exc:
        failing_service.embed_texts(["Test sentence"])
    assert exc.value.code == "embedding_generation_failed"


def test_missing_local_model_fails_cleanly_without_fallback():
    clear_embedding_model_cache()
    service = LocalEmbeddingService(
        model_name="nonexistent-org/nonexistent-embedding-model",
        device="cpu",
        local_files_only=True,
    )
    with pytest.raises(EmbeddingError) as exc:
        service.embed_texts(["Hello world"])
    assert exc.value.code == "embedding_model_unavailable"


def test_real_cached_bge_small_model_loads_once_and_produces_normalized_384d_vectors():
    clear_embedding_model_cache()
    s1 = LocalEmbeddingService("BAAI/bge-small-en-v1.5", device="cpu", local_files_only=True)
    try:
        vectors = s1.embed_texts(
            [
                "Quadratic equations can be solved by factoring or the quadratic formula.",
                "गणित अभ्यास: समीकरण को हल करें।",
            ],
            batch_size=2,
        )
    except EmbeddingError as exc:
        if exc.code == "embedding_model_unavailable":
            pytest.skip("Local BAAI/bge-small-en-v1.5 model cache not available.")
        raise

    assert s1.embedding_dimension == 384
    assert s1.max_seq_length == 512
    assert len(vectors) == 2
    for vec in vectors:
        assert len(vec) == 384
        norm = math.sqrt(sum(v * v for v in vec))
        assert 0.99 <= norm <= 1.01

    # Second service instance reuses cached model object.
    s2 = LocalEmbeddingService("BAAI/bge-small-en-v1.5", device="cpu", local_files_only=True)
    assert s2.embedding_dimension == 384
    assert s1._model is s2._model
