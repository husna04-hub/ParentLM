"""Token-aware parent-child chunking preserving page citations and embedding token limits."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Any, Optional, Protocol

from .pdf_extractor import ExtractedDocument

# Cache successfully loaded local Hugging Face tokenizers to avoid repeated disk reloads.
_TOKENIZER_CACHE: dict[tuple[str, bool], "HuggingFaceTokenCounter"] = {}

# Splits text into non-whitespace tokens (words, numbers, punctuation) cleanly for Unicode.
_SIMPLE_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
_PARAGRAPH_SPLIT_RE = re.compile(r"\n{2,}")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


class TokenCounter(Protocol):
    """Protocol for counting and slicing text in model tokens."""

    def count_tokens(self, text: str) -> int: ...

    def split_text_to_windows(
        self,
        text: str,
        *,
        max_tokens: int,
        overlap_tokens: int,
    ) -> list[str]: ...


class SimpleTokenCounter:
    """Fast, deterministic offline token counter (word/punctuation approximation)."""

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        return len(_SIMPLE_TOKEN_RE.findall(text))

    def split_text_to_windows(
        self,
        text: str,
        *,
        max_tokens: int,
        overlap_tokens: int,
    ) -> list[str]:
        matches = list(_SIMPLE_TOKEN_RE.finditer(text))
        if not matches:
            return []
        if len(matches) <= max_tokens:
            return [text.strip()]

        step = max(1, max_tokens - overlap_tokens)
        windows: list[str] = []
        start_idx = 0
        while start_idx < len(matches):
            end_idx = min(len(matches), start_idx + max_tokens)
            char_start = matches[start_idx].start()
            char_end = matches[end_idx - 1].end()
            piece = text[char_start:char_end].strip()
            if piece:
                windows.append(piece)
            if end_idx >= len(matches):
                break
            start_idx += step
        return windows


class HuggingFaceTokenCounter:
    """Exact token counter backed by the locally cached Hugging Face model tokenizer."""

    def __init__(self, model_name: str, *, local_files_only: bool = True) -> None:
        os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        from transformers import AutoTokenizer

        self._model_name = model_name
        self._tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            local_files_only=local_files_only,
        )

    @property
    def model_name(self) -> str:
        return self._model_name

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        # Account for special tokens ([CLS], [SEP]) added when the embedding model encodes text.
        encoded = self._tokenizer.encode(text, add_special_tokens=True, truncation=False)
        return len(encoded)

    def _special_token_overhead(self) -> int:
        return len(self._tokenizer.encode("", add_special_tokens=True, truncation=False))

    def split_text_to_windows(
        self,
        text: str,
        *,
        max_tokens: int,
        overlap_tokens: int,
    ) -> list[str]:
        if not text.strip():
            return []
        overhead = self._special_token_overhead()
        content_budget = max(1, max_tokens - overhead)
        token_ids = self._tokenizer.encode(text, add_special_tokens=False, truncation=False)
        if not token_ids:
            return []
        if len(token_ids) <= content_budget:
            return [text.strip()]

        effective_overlap = min(overlap_tokens, max(0, content_budget - 1))
        windows: list[str] = []
        start = 0
        while start < len(token_ids):
            end = min(len(token_ids), start + content_budget)
            window_text = self._tokenizer.decode(
                token_ids[start:end],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            ).strip()
            # Guard against WordPiece/subword re-tokenization inflating decoded text past max_tokens.
            while end > start + 1 and window_text and self.count_tokens(window_text) > max_tokens:
                end -= max(1, min(8, end - start - 1))
                window_text = self._tokenizer.decode(
                    token_ids[start:end],
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                ).strip()
            if window_text:
                windows.append(window_text)
            if end >= len(token_ids):
                break
            consumed = end - start
            next_start = max(start + 1, end - effective_overlap)
            if consumed <= effective_overlap:
                next_start = end
            start = next_start
        return windows


def load_token_counter(
    model_name: str,
    *,
    local_files_only: bool = True,
    fallback_to_simple: bool = False,
) -> TokenCounter:
    """Load exact Hugging Face tokenizer from local cache, optionally falling back."""
    cache_key = (model_name, local_files_only)
    if cache_key in _TOKENIZER_CACHE:
        return _TOKENIZER_CACHE[cache_key]
    try:
        counter = HuggingFaceTokenCounter(model_name, local_files_only=local_files_only)
        _TOKENIZER_CACHE[cache_key] = counter
        return counter
    except Exception:
        if fallback_to_simple:
            return SimpleTokenCounter()
        raise


@dataclass(frozen=True)
class ChunkingConfig:
    """Option A parent-child token-aware chunking parameters."""

    child_chunk_tokens: int = 400
    child_chunk_overlap_tokens: int = 80
    parent_chunk_tokens: int = 1_000
    embedding_max_tokens: int = 512
    preview_chars: int = 240

    def __post_init__(self) -> None:
        if self.embedding_max_tokens <= 0:
            raise ValueError("embedding_max_tokens must be positive.")
        if self.child_chunk_tokens <= 0:
            raise ValueError("child_chunk_tokens must be positive.")
        if self.child_chunk_tokens > self.embedding_max_tokens:
            raise ValueError(
                f"child_chunk_tokens ({self.child_chunk_tokens}) must be <= "
                f"embedding_max_tokens ({self.embedding_max_tokens})."
            )
        if self.child_chunk_overlap_tokens < 0:
            raise ValueError("child_chunk_overlap_tokens cannot be negative.")
        if self.child_chunk_overlap_tokens >= self.child_chunk_tokens:
            raise ValueError("child_chunk_overlap_tokens must be < child_chunk_tokens.")
        if self.parent_chunk_tokens < self.child_chunk_tokens:
            raise ValueError("parent_chunk_tokens must be >= child_chunk_tokens.")
        if self.preview_chars < 20:
            raise ValueError("preview_chars must be at least 20.")


@dataclass(frozen=True)
class ParentChunk:
    """Parent context window (up to 1,000 tokens) scoped strictly to one page."""

    id: str
    document_id: str
    document_name: str
    page_number: int
    parent_index: int
    token_count: int
    char_count: int
    content: str
    char_start: int
    char_end: int


@dataclass(frozen=True)
class ChildChunk:
    """Child retrieval chunk (target 400 tokens, overlap 80, strictly <= 512 tokens)."""

    id: str
    document_id: str
    parent_chunk_id: str
    document_name: str
    page_number: int
    child_index: int
    token_count: int
    char_start: int
    char_end: int
    char_count: int
    content: str
    text_preview: str


@dataclass(frozen=True)
class ChunkedDocument:
    """Result of parent-child chunking for an extracted document."""

    document_id: str
    document_name: str
    page_count: int
    parents: list[ParentChunk]
    children: list[ChildChunk]
    tokenizer_model: Optional[str] = None
    extraction_status: str = "extracted"
    extraction_metadata: dict[str, Any] = field(default_factory=dict)


def _make_preview(text: str, max_chars: int) -> str:
    compact = " ".join(text.split())
    if len(compact) <= max_chars:
        return compact
    trimmed = compact[: max_chars - 1].rsplit(" ", 1)[0]
    if not trimmed:
        trimmed = compact[: max_chars - 1]
    return f"{trimmed}…"


def _split_atomic_units(text: str, counter: TokenCounter, max_tokens: int) -> list[str]:
    """Split text hierarchically (paragraphs -> lines -> sentences -> words -> token slices)."""
    stripped = text.strip()
    if not stripped:
        return []
    if counter.count_tokens(stripped) <= max_tokens:
        return [stripped]

    units: list[str] = []
    paragraphs = [p.strip() for p in _PARAGRAPH_SPLIT_RE.split(stripped) if p.strip()]
    for para in paragraphs:
        if counter.count_tokens(para) <= max_tokens:
            units.append(para)
            continue

        lines = [ln.strip() for ln in para.split("\n") if ln.strip()]
        for line in lines:
            if counter.count_tokens(line) <= max_tokens:
                units.append(line)
                continue

            sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(line) if s.strip()]
            for sentence in sentences:
                if counter.count_tokens(sentence) <= max_tokens:
                    units.append(sentence)
                    continue

                words = sentence.split()
                current_words: list[str] = []
                for word in words:
                    candidate = " ".join([*current_words, word]) if current_words else word
                    if counter.count_tokens(candidate) <= max_tokens:
                        current_words.append(word)
                        continue
                    if current_words:
                        units.append(" ".join(current_words))
                        current_words = []
                    if counter.count_tokens(word) <= max_tokens:
                        current_words.append(word)
                    else:
                        # Unbreakable string longer than max_tokens: split by token budget.
                        slices = counter.split_text_to_windows(
                            word,
                            max_tokens=max_tokens,
                            overlap_tokens=0,
                        )
                        units.extend(slices)
                if current_words:
                    units.append(" ".join(current_words))
    return units


def _pack_units_without_overlap(
    units: list[str],
    counter: TokenCounter,
    *,
    max_tokens: int,
    separator: str = "\n\n",
) -> list[str]:
    packed: list[str] = []
    current: list[str] = []
    for unit in units:
        if not unit:
            continue
        candidate = separator.join([*current, unit]) if current else unit
        if counter.count_tokens(candidate) <= max_tokens:
            current.append(unit)
        else:
            if current:
                packed.append(separator.join(current).strip())
            current = [unit]
    if current:
        packed.append(separator.join(current).strip())
    return packed


def _locate_span(haystack: str, needle: str, search_from: int) -> tuple[int, int]:
    """Find best-effort `(char_start, char_end)` of a chunk inside its page text."""
    idx = haystack.find(needle, search_from)
    if idx >= 0:
        return idx, idx + len(needle)

    probe = needle[: min(48, len(needle))].strip()
    if probe:
        idx = haystack.find(probe, search_from)
        if idx >= 0:
            return idx, min(len(haystack), idx + len(needle))
        idx = haystack.find(probe)
        if idx >= 0:
            return idx, min(len(haystack), idx + len(needle))

    fallback_start = min(search_from, len(haystack))
    return fallback_start, min(len(haystack), fallback_start + len(needle))


def _tail_overlap_text(text: str, counter: TokenCounter, overlap_tokens: int) -> str:
    if overlap_tokens <= 0 or not text:
        return ""
    words = text.split()
    if not words:
        return ""
    kept: list[str] = []
    for word in reversed(words):
        candidate = " ".join([word, *kept]) if kept else word
        if counter.count_tokens(candidate) <= overlap_tokens:
            kept.insert(0, word)
        else:
            break
    if kept:
        return " ".join(kept)
    # Fallback when a single trailing token sequence lacks whitespace.
    windows = counter.split_text_to_windows(text, max_tokens=overlap_tokens, overlap_tokens=0)
    return windows[-1] if windows else ""


def _split_parent_into_children(
    parent_text: str,
    counter: TokenCounter,
    config: ChunkingConfig,
) -> list[str]:
    """Split a parent window into overlapping child chunks strictly <= embedding_max_tokens."""
    parent_tokens = counter.count_tokens(parent_text)
    if parent_tokens <= config.child_chunk_tokens:
        if parent_tokens > config.embedding_max_tokens:
            raise ValueError(
                f"Child chunk exceeded embedding token ceiling ({parent_tokens} > {config.embedding_max_tokens})."
            )
        return [parent_text]

    # Prefer natural unit packing with word-safe tail overlap.
    units = _split_atomic_units(parent_text, counter, config.child_chunk_tokens)
    chunks: list[str] = []
    current_parts: list[str] = []

    for unit in units:
        candidate = "\n\n".join([*current_parts, unit]) if current_parts else unit
        if counter.count_tokens(candidate) <= config.child_chunk_tokens:
            current_parts.append(unit)
            continue

        if current_parts:
            completed = "\n\n".join(current_parts).strip()
            chunks.append(completed)
            overlap = _tail_overlap_text(completed, counter, config.child_chunk_overlap_tokens)
            # Carry full overlap when it fits; otherwise trim overlap so context continuity is preserved.
            if overlap and counter.count_tokens(f"{overlap}\n\n{unit}") <= config.child_chunk_tokens:
                current_parts = [overlap, unit]
            elif overlap:
                unit_tokens = counter.count_tokens(unit)
                # Leave room for separator and potential special-token overhead.
                trimmed_budget = config.child_chunk_tokens - unit_tokens - 1
                trimmed_overlap = (
                    _tail_overlap_text(completed, counter, trimmed_budget)
                    if trimmed_budget > 4
                    else ""
                )
                if (
                    trimmed_overlap
                    and counter.count_tokens(f"{trimmed_overlap}\n\n{unit}") <= config.child_chunk_tokens
                ):
                    current_parts = [trimmed_overlap, unit]
                else:
                    current_parts = [unit]
            else:
                current_parts = [unit]
        else:
            current_parts = [unit]

    if current_parts:
        chunks.append("\n\n".join(current_parts).strip())

    # Guarantee every produced child strictly satisfies the hard embedding ceiling.
    verified: list[str] = []
    for chunk in chunks:
        tok_count = counter.count_tokens(chunk)
        if tok_count <= config.child_chunk_tokens and tok_count <= config.embedding_max_tokens:
            verified.append(chunk)
        else:
            windows = counter.split_text_to_windows(
                chunk,
                max_tokens=config.child_chunk_tokens,
                overlap_tokens=config.child_chunk_overlap_tokens,
            )
            for window in windows:
                w_tokens = counter.count_tokens(window)
                if w_tokens > config.embedding_max_tokens:
                    raise ValueError(
                        f"Child chunk exceeded embedding token ceiling ({w_tokens} > {config.embedding_max_tokens})."
                    )
                verified.append(window)
    return verified


def validate_chunked_document(
    chunked: ChunkedDocument,
    config: ChunkingConfig,
    token_counter: Optional[TokenCounter] = None,
) -> None:
    """Validate chunk token limits, page alignment, and parent-child relationships."""
    parent_by_id: dict[str, ParentChunk] = {}
    for parent in chunked.parents:
        if parent.id in parent_by_id:
            raise ValueError(f"Duplicate parent chunk ID detected: {parent.id}")
        if parent.document_id != chunked.document_id:
            raise ValueError(f"Parent chunk {parent.id} does not match document ID.")
        if parent.page_number < 1:
            raise ValueError(f"Parent chunk {parent.id} has invalid page number {parent.page_number}.")
        if parent.token_count > config.parent_chunk_tokens:
            raise ValueError(
                f"Parent chunk {parent.id} exceeded max parent tokens "
                f"({parent.token_count} > {config.parent_chunk_tokens})."
            )
        if parent.char_count != len(parent.content):
            raise ValueError(f"Parent chunk {parent.id} char_count mismatch.")
        parent_by_id[parent.id] = parent

    seen_child_ids: set[str] = set()
    for child in chunked.children:
        if child.id in seen_child_ids:
            raise ValueError(f"Duplicate child chunk ID detected: {child.id}")
        seen_child_ids.add(child.id)
        if child.document_id != chunked.document_id:
            raise ValueError(f"Child chunk {child.id} does not match document ID.")
        parent = parent_by_id.get(child.parent_chunk_id)
        if parent is None:
            raise ValueError(
                f"Child chunk {child.id} references missing parent {child.parent_chunk_id}."
            )
        if child.page_number != parent.page_number:
            raise ValueError(
                f"Child chunk {child.id} page {child.page_number} != parent page {parent.page_number}."
            )
        if child.char_start < 0 or child.char_end < child.char_start:
            raise ValueError(
                f"Child chunk {child.id} has invalid character offsets ({child.char_start}, {child.char_end})."
            )
        if child.char_count != len(child.content):
            raise ValueError(f"Child chunk {child.id} char_count mismatch.")
        if child.token_count > config.embedding_max_tokens:
            raise ValueError(
                f"Child chunk {child.id} exceeded embedding max tokens "
                f"({child.token_count} > {config.embedding_max_tokens})."
            )
        if child.token_count > config.child_chunk_tokens:
            raise ValueError(
                f"Child chunk {child.id} exceeded child chunk tokens "
                f"({child.token_count} > {config.child_chunk_tokens})."
            )
        if token_counter is not None:
            recounted = token_counter.count_tokens(child.content)
            if recounted > config.embedding_max_tokens:
                raise ValueError(
                    f"Child chunk {child.id} exceeded embedding max tokens on verification "
                    f"({recounted} > {config.embedding_max_tokens})."
                )


def chunk_document_parent_child(
    extracted: ExtractedDocument,
    *,
    config: ChunkingConfig | None = None,
    token_counter: TokenCounter | None = None,
) -> ChunkedDocument:
    """Build page-scoped parent context windows and overlapping child retrieval chunks."""
    resolved_config = config or ChunkingConfig()
    counter: TokenCounter = token_counter or SimpleTokenCounter()

    parents: list[ParentChunk] = []
    children: list[ChildChunk] = []
    parent_counter = 0
    child_counter = 0

    for page in extracted.pages:
        if page.is_empty or not page.text.strip():
            continue

        page_text = page.text
        parent_units = _split_atomic_units(page_text, counter, resolved_config.parent_chunk_tokens)
        parent_texts = _pack_units_without_overlap(
            parent_units,
            counter,
            max_tokens=resolved_config.parent_chunk_tokens,
            separator="\n\n",
        )

        parent_search_pos = 0
        for p_text in parent_texts:
            p_start, p_end = _locate_span(page_text, p_text, parent_search_pos)
            parent_search_pos = max(parent_search_pos, p_start)

            parent_id = f"{extracted.document_id}:p{page.page_number}:parent{parent_counter}"
            p_tokens = counter.count_tokens(p_text)
            parents.append(
                ParentChunk(
                    id=parent_id,
                    document_id=extracted.document_id,
                    document_name=extracted.document_name,
                    page_number=page.page_number,
                    parent_index=parent_counter,
                    token_count=p_tokens,
                    char_count=len(p_text),
                    content=p_text,
                    char_start=p_start,
                    char_end=p_end,
                )
            )
            parent_counter += 1

            child_texts = _split_parent_into_children(p_text, counter, resolved_config)
            child_search_pos = p_start
            for c_text in child_texts:
                c_tokens = counter.count_tokens(c_text)
                if c_tokens > resolved_config.embedding_max_tokens:
                    raise ValueError(
                        f"Child chunk exceeded embedding max tokens ({c_tokens} > {resolved_config.embedding_max_tokens})."
                    )
                c_start, c_end = _locate_span(page_text, c_text, child_search_pos)
                child_search_pos = max(child_search_pos, c_start)

                child_id = f"{extracted.document_id}:p{page.page_number}:child{child_counter}"
                children.append(
                    ChildChunk(
                        id=child_id,
                        document_id=extracted.document_id,
                        parent_chunk_id=parent_id,
                        document_name=extracted.document_name,
                        page_number=page.page_number,
                        child_index=child_counter,
                        token_count=c_tokens,
                        char_start=c_start,
                        char_end=c_end,
                        char_count=len(c_text),
                        content=c_text,
                        text_preview=_make_preview(c_text, resolved_config.preview_chars),
                    )
                )
                child_counter += 1

    tokenizer_model = getattr(counter, "model_name", None)
    chunked = ChunkedDocument(
        document_id=extracted.document_id,
        document_name=extracted.document_name,
        page_count=extracted.page_count,
        parents=parents,
        children=children,
        tokenizer_model=tokenizer_model,
        extraction_status=extracted.status,
        extraction_metadata=dict(extracted.metadata),
    )
    validate_chunked_document(chunked, resolved_config)
    return chunked
