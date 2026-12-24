"""Local CPU-only embedding generation using cached Sentence Transformers models."""

from __future__ import annotations

import logging
import math
import os
import threading
from typing import Any, Optional, Protocol, Sequence

logger = logging.getLogger(__name__)

_MODEL_CACHE_LOCK = threading.Lock()
_MODEL_CACHE: dict[tuple[str, str, bool], Any] = {}


class EmbeddingError(Exception):
    """Typed error raised when local embedding loading or generation fails."""

    def __init__(self, message: str, *, code: str = "embedding_error", status_code: int = 500) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code


class EmbeddingProvider(Protocol):
    """Protocol implemented by local SentenceTransformers embeddings and test fakes."""

    @property
    def model_name(self) -> str: ...

    @property
    def embedding_dimension(self) -> int: ...

    @property
    def max_seq_length(self) -> int: ...

    def embed_texts(self, texts: Sequence[str], *, batch_size: int = 32) -> list[list[float]]: ...


def _get_model_dimension(model: Any) -> Any:
    """Read embedding dimension without deprecated SentenceTransformers FutureWarnings."""
    if hasattr(model, "get_embedding_dimension"):
        return model.get_embedding_dimension()
    return model.get_sentence_embedding_dimension()


def _load_sentence_transformer(
    model_name: str,
    *,
    device: str = "cpu",
    local_files_only: bool = True,
) -> Any:
    """Load and cache a SentenceTransformer model strictly from local cache on CPU."""
    cache_key = (model_name, device, local_files_only)
    with _MODEL_CACHE_LOCK:
        cached = _MODEL_CACHE.get(cache_key)
        if cached is not None:
            return cached

        os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

        try:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(
                model_name,
                device=device,
                local_files_only=local_files_only,
            )
        except Exception as exc:
            raise EmbeddingError(
                f"Embedding model '{model_name}' could not be loaded locally on device '{device}'.",
                code="embedding_model_unavailable",
                status_code=503,
            ) from exc

        _MODEL_CACHE[cache_key] = model
        logger.info(
            "Loaded local embedding model=%s device=%s dimension=%s max_seq_length=%s",
            model_name,
            device,
            _get_model_dimension(model),
            getattr(model, "max_seq_length", None),
        )
        return model


def _validate_vector(vector: Sequence[float], *, expected_dim: int, normalize_check: bool = True) -> list[float]:
    if len(vector) != expected_dim:
        raise EmbeddingError(
            f"Embedding vector dimension mismatch (got {len(vector)}, expected {expected_dim}).",
            code="embedding_dimension_mismatch",
            status_code=500,
        )
    result = [float(x) for x in vector]
    norm_sq = 0.0
    for val in result:
        if not math.isfinite(val):
            raise EmbeddingError(
                "Embedding vector contains non-finite values.",
                code="invalid_embedding_vector",
                status_code=500,
            )
        norm_sq += val * val

    if normalize_check:
        norm = math.sqrt(norm_sq)
        if not (0.95 <= norm <= 1.05):
            raise EmbeddingError(
                f"Embedding vector is not properly normalized (L2 norm={norm:.4f}).",
                code="embedding_not_normalized",
                status_code=500,
            )
    return result


class LocalEmbeddingService:
    """CPU-only Sentence Transformers embedder with strict cache loading and token checks."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        *,
        device: str = "cpu",
        local_files_only: bool = True,
        max_input_tokens: int = 512,
        model: Optional[Any] = None,
    ) -> None:
        if not model_name or not str(model_name).strip():
            raise EmbeddingError("Embedding model name cannot be empty.", code="invalid_embedding_model", status_code=400)
        if max_input_tokens <= 0:
            raise EmbeddingError("max_input_tokens must be positive.", code="invalid_config", status_code=400)

        self._model_name = str(model_name).strip()
        self._device = device
        self._local_files_only = local_files_only
        self._max_input_tokens = max_input_tokens
        self._model: Optional[Any] = model
        self._dimension: Optional[int] = None
        self._max_seq_length: Optional[int] = None

        if self._model is not None:
            self._inspect_model_metadata(self._model)

    def _inspect_model_metadata(self, model: Any) -> None:
        dim = _get_model_dimension(model)
        if not isinstance(dim, int) or dim <= 0:
            raise EmbeddingError(
                f"Embedding model '{self._model_name}' reported an invalid dimension: {dim!r}.",
                code="invalid_embedding_model",
                status_code=500,
            )
        self._dimension = dim

        raw_max_len = getattr(model, "max_seq_length", None)
        if isinstance(raw_max_len, int) and raw_max_len > 0:
            self._max_seq_length = min(raw_max_len, self._max_input_tokens)
        else:
            self._max_seq_length = self._max_input_tokens

    def _ensure_loaded(self) -> Any:
        if self._model is None:
            loaded = _load_sentence_transformer(
                self._model_name,
                device=self._device,
                local_files_only=self._local_files_only,
            )
            self._inspect_model_metadata(loaded)
            self._model = loaded
        return self._model

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def device(self) -> str:
        return self._device

    @property
    def embedding_dimension(self) -> int:
        self._ensure_loaded()
        assert self._dimension is not None
        return self._dimension

    @property
    def max_seq_length(self) -> int:
        self._ensure_loaded()
        assert self._max_seq_length is not None
        return self._max_seq_length

    def _verify_token_lengths(self, model: Any, texts: Sequence[str]) -> None:
        tokenizer = getattr(model, "tokenizer", None)
        if tokenizer is None:
            return
        max_len = self._max_seq_length or self._max_input_tokens
        for idx, text in enumerate(texts):
            token_ids = tokenizer.encode(text, add_special_tokens=True, truncation=False)
            if len(token_ids) > max_len:
                raise EmbeddingError(
                    f"Input chunk at index {idx} has {len(token_ids)} tokens, exceeding "
                    f"the model limit of {max_len} tokens (silent truncation is disabled).",
                    code="embedding_input_too_long",
                    status_code=422,
                )

    def embed_texts(self, texts: Sequence[str], *, batch_size: int = 32) -> list[list[float]]:
        """Generate L2-normalized CPU embeddings in batches without silently truncating."""
        if batch_size <= 0:
            raise EmbeddingError("batch_size must be a positive integer.", code="invalid_batch_size", status_code=400)
        if not texts:
            return []

        cleaned_texts: list[str] = []
        for idx, text in enumerate(texts):
            if not isinstance(text, str) or not text.strip():
                raise EmbeddingError(
                    f"Cannot embed empty or whitespace-only text at index {idx}.",
                    code="empty_embedding_input",
                    status_code=400,
                )
            cleaned_texts.append(text)

        model = self._ensure_loaded()
        assert self._dimension is not None

        # Validate every input fits within the model's 512-token limit before encoding.
        self._verify_token_lengths(model, cleaned_texts)

        vectors: list[list[float]] = []
        for start in range(0, len(cleaned_texts), batch_size):
            batch = cleaned_texts[start : start + batch_size]
            try:
                raw_embeddings = model.encode(
                    batch,
                    batch_size=len(batch),
                    normalize_embeddings=True,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                )
            except EmbeddingError:
                raise
            except Exception as exc:
                raise EmbeddingError(
                    "Local embedding generation failed for a chunk batch.",
                    code="embedding_generation_failed",
                    status_code=500,
                ) from exc

            if len(raw_embeddings) != len(batch):
                raise EmbeddingError(
                    f"Embedding model returned {len(raw_embeddings)} vectors for {len(batch)} inputs.",
                    code="embedding_count_mismatch",
                    status_code=500,
                )

            for raw_vec in raw_embeddings:
                vectors.append(
                    _validate_vector(
                        raw_vec.tolist() if hasattr(raw_vec, "tolist") else raw_vec,
                        expected_dim=self._dimension,
                        normalize_check=True,
                    )
                )

        logger.info(
            "Generated embeddings model=%s count=%d dim=%d batch_size=%d",
            self._model_name,
            len(vectors),
            self._dimension,
            batch_size,
        )
        return vectors


def clear_embedding_model_cache() -> None:
    """Clear the in-process cached embedding model instances (primarily for tests)."""
    with _MODEL_CACHE_LOCK:
        _MODEL_CACHE.clear()
