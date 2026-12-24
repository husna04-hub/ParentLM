"""Tests for token-aware parent-child chunking and embedding token ceiling enforcement."""

from __future__ import annotations

import uuid

from dataclasses import replace

import pytest

from backend.app.services.chunking_service import (
    ChunkingConfig,
    HuggingFaceTokenCounter,
    SimpleTokenCounter,
    chunk_document_parent_child,
    load_token_counter,
    validate_chunked_document,
)
from backend.app.services.pdf_extractor import ExtractedDocument, ExtractedPage


def _make_doc(pages: list[str], *, doc_name: str = "Biology_Handbook.pdf") -> ExtractedDocument:
    extracted_pages = [
        ExtractedPage(
            page_number=i,
            text=text,
            char_count=len(text),
            is_empty=(not text.strip()),
        )
        for i, text in enumerate(pages, start=1)
    ]
    return ExtractedDocument(
        document_id=str(uuid.uuid4()),
        document_name=doc_name,
        file_ext=".pdf",
        page_count=len(extracted_pages),
        pages=extracted_pages,
        total_chars=sum(p.char_count for p in extracted_pages),
        empty_page_numbers=[p.page_number for p in extracted_pages if p.is_empty],
    )


def _make_paragraphs(num_paragraphs: int, words_per_para: int, *, prefix: str = "para") -> str:
    paras = []
    for i in range(1, num_paragraphs + 1):
        words = [f"{prefix}{i}w{j}" for j in range(1, words_per_para + 1)]
        paras.append(" ".join(words) + ".")
    return "\n\n".join(paras)


def test_chunking_config_defaults_and_validation():
    cfg = ChunkingConfig()
    assert cfg.child_chunk_tokens == 400
    assert cfg.child_chunk_overlap_tokens == 80
    assert cfg.parent_chunk_tokens == 1_000
    assert cfg.embedding_max_tokens == 512

    with pytest.raises(ValueError, match="embedding_max_tokens"):
        ChunkingConfig(child_chunk_tokens=600, embedding_max_tokens=512, parent_chunk_tokens=1_000)

    with pytest.raises(ValueError, match="child_chunk_overlap_tokens"):
        ChunkingConfig(child_chunk_tokens=400, child_chunk_overlap_tokens=400)

    with pytest.raises(ValueError, match="parent_chunk_tokens"):
        ChunkingConfig(child_chunk_tokens=400, parent_chunk_tokens=300)


def test_short_page_creates_single_linked_parent_and_child():
    extracted = _make_doc(["Mathematics Midterm Exam is on October 18. Chapters 1 through 4."])
    counter = SimpleTokenCounter()
    chunked = chunk_document_parent_child(extracted, token_counter=counter)

    assert len(chunked.parents) == 1
    assert len(chunked.children) == 1
    parent = chunked.parents[0]
    child = chunked.children[0]

    assert child.parent_chunk_id == parent.id
    assert child.document_id == extracted.document_id
    assert child.document_name == "Biology_Handbook.pdf"
    assert child.page_number == 1
    assert parent.page_number == 1
    assert child.token_count <= 400
    assert child.token_count <= 512
    assert child.char_start == 0
    assert child.char_end == len(extracted.pages[0].text)


def test_multipage_document_never_merges_pages_and_skips_empty_pages():
    extracted = _make_doc(
        [
            "Page one covers photosynthesis and chlorophyll.",
            "",
            "Page three covers cellular respiration and ATP.",
        ]
    )
    chunked = chunk_document_parent_child(extracted, token_counter=SimpleTokenCounter())

    assert [p.page_number for p in chunked.parents] == [1, 3]
    assert [c.page_number for c in chunked.children] == [1, 3]
    assert chunked.children[0].parent_chunk_id == chunked.parents[0].id
    assert chunked.children[1].parent_chunk_id == chunked.parents[1].id


def test_long_page_builds_bounded_parents_and_overlapping_children():
    # ~20 paragraphs x ~100 tokens = ~2000 tokens -> multiple parents (<=1000) and children (<=400).
    long_page = _make_paragraphs(20, 95)
    counter = SimpleTokenCounter()
    cfg = ChunkingConfig(
        child_chunk_tokens=400,
        child_chunk_overlap_tokens=80,
        parent_chunk_tokens=1_000,
        embedding_max_tokens=512,
    )
    extracted = _make_doc([long_page])
    chunked = chunk_document_parent_child(extracted, config=cfg, token_counter=counter)

    assert len(chunked.parents) >= 2
    assert len(chunked.children) >= 5

    parent_ids = {p.id for p in chunked.parents}
    for parent in chunked.parents:
        assert parent.page_number == 1
        assert parent.token_count <= 1_000
        assert counter.count_tokens(parent.content) <= 1_000

    for child in chunked.children:
        assert child.parent_chunk_id in parent_ids
        assert child.page_number == 1
        assert child.token_count <= 400
        assert child.token_count <= 512
        assert counter.count_tokens(child.content) <= 512
        assert len(child.text_preview) <= cfg.preview_chars

    # Confirm real token overlap between consecutive children inside the same parent.
    first_parent_children = [c for c in chunked.children if c.parent_chunk_id == chunked.parents[0].id]
    assert len(first_parent_children) >= 2
    c0_words = set(first_parent_children[0].content.split())
    c1_words = set(first_parent_children[1].content.split())
    shared = c0_words.intersection(c1_words)
    assert len(shared) >= 50


def test_giant_unbroken_text_respects_embedding_ceiling():
    # Single paragraph with >900 words and no paragraph/line/sentence breaks.
    huge_sentence = " ".join(f"token{i}" for i in range(950))
    counter = SimpleTokenCounter()
    chunked = chunk_document_parent_child(_make_doc([huge_sentence]), token_counter=counter)

    assert len(chunked.parents) >= 1
    assert len(chunked.children) >= 3
    for parent in chunked.parents:
        assert parent.token_count <= 1_000
    for child in chunked.children:
        assert child.token_count <= 400
        assert child.token_count <= 512


def test_unicode_content_preserved_across_chunks():
    text = ("समीकरण और ज्यामिति (α + β = γ) का अध्ययन करें। " * 80).strip()
    chunked = chunk_document_parent_child(_make_doc([text]), token_counter=SimpleTokenCounter())

    assert len(chunked.children) >= 1
    for child in chunked.children:
        assert child.token_count <= 400
        assert "समीकरण" in child.content
        assert "α + β = γ" in child.content


def test_empty_input_produces_no_chunks():
    extracted = _make_doc(["", "   \n\t  "])
    chunked = chunk_document_parent_child(extracted, token_counter=SimpleTokenCounter())
    assert chunked.parents == []
    assert chunked.children == []


def test_large_paragraphs_still_preserve_partial_overlap():
    # Two ~340-token paragraphs: full 80-token overlap exceeds 400, so trimmed overlap (~55 tokens) is kept.
    para1 = " ".join(f"alpha{i}" for i in range(340))
    para2 = " ".join(f"beta{i}" for i in range(340))
    extracted = _make_doc([f"{para1}\n\n{para2}"])
    counter = SimpleTokenCounter()
    cfg = ChunkingConfig(
        child_chunk_tokens=400,
        child_chunk_overlap_tokens=80,
        parent_chunk_tokens=1_000,
        embedding_max_tokens=512,
    )
    chunked = chunk_document_parent_child(extracted, config=cfg, token_counter=counter)
    assert len(chunked.children) == 2
    assert chunked.children[0].token_count <= 400
    assert chunked.children[1].token_count <= 400
    overlap_words = set(chunked.children[0].content.split()) & set(chunked.children[1].content.split())
    assert len(overlap_words) >= 30


def test_validate_chunked_document_catches_bad_relationships_and_limits():
    extracted = _make_doc(["Mathematics exam covers fractions and geometry."])
    cfg = ChunkingConfig()
    chunked = chunk_document_parent_child(extracted, config=cfg, token_counter=SimpleTokenCounter())

    bad_child = replace(chunked.children[0], parent_chunk_id="missing-parent")
    with pytest.raises(ValueError, match="missing parent"):
        validate_chunked_document(replace(chunked, children=[bad_child]), cfg)

    wrong_page_child = replace(chunked.children[0], page_number=99)
    with pytest.raises(ValueError, match="page"):
        validate_chunked_document(replace(chunked, children=[wrong_page_child]), cfg)

    oversized_child = replace(chunked.children[0], token_count=600)
    with pytest.raises(ValueError, match="embedding max tokens"):
        validate_chunked_document(replace(chunked, children=[oversized_child]), cfg)


def test_fallback_token_counter_when_model_cache_unavailable():
    counter = load_token_counter(
        "nonexistent-org/nonexistent-model-for-test",
        local_files_only=True,
        fallback_to_simple=True,
    )
    assert isinstance(counter, SimpleTokenCounter)


def test_guard_rejects_oversized_child_token_count():
    class _LyingTokenCounter(SimpleTokenCounter):
        def __init__(self) -> None:
            self.calls = 0

        def count_tokens(self, text: str) -> int:
            self.calls += 1
            # Pretend text fits during splitting/packing, then report >512 on child verification.
            return 10 if self.calls < 5 else 999

    extracted = _make_doc(["Short sentence that should trigger guard."])
    with pytest.raises(ValueError, match="embedding"):
        chunk_document_parent_child(
            extracted,
            config=ChunkingConfig(
                child_chunk_tokens=400,
                child_chunk_overlap_tokens=80,
                parent_chunk_tokens=1_000,
                embedding_max_tokens=512,
            ),
            token_counter=_LyingTokenCounter(),
        )


def test_real_cached_bge_tokenizer_enforces_512_limit_and_handles_unicode():
    try:
        counter = load_token_counter("BAAI/bge-small-en-v1.5", local_files_only=True)
    except Exception:
        pytest.skip("Local BAAI/bge-small-en-v1.5 tokenizer cache not available.")

    assert isinstance(counter, HuggingFaceTokenCounter)
    assert counter.model_name == "BAAI/bge-small-en-v1.5"

    # Indian language words expand to many subword tokens under bge-small-en-v1.5.
    hindi_sample = "गणित अभ्यास समीकरण ज्यामिति"
    assert counter.count_tokens(hindi_sample) > len(hindi_sample.split()) * 2

    # Mix English academic prose, formulas, and Hindi across two long pages (>1200 tokens each).
    long_page = (
        "Chapter 4 covers linear equations, polynomials, and quadratic functions (ax^2 + bx + c = 0). "
        "गणित अभ्यास: समीकरण को हल करें। "
    ) * 65
    extracted = _make_doc([long_page, long_page])
    cfg = ChunkingConfig(
        child_chunk_tokens=400,
        child_chunk_overlap_tokens=80,
        parent_chunk_tokens=1_000,
        embedding_max_tokens=512,
    )
    chunked = chunk_document_parent_child(extracted, config=cfg, token_counter=counter)

    assert chunked.tokenizer_model == "BAAI/bge-small-en-v1.5"
    assert len(chunked.parents) >= 4
    assert len(chunked.children) >= 8

    # Re-verify using the raw Hugging Face tokenizer with special tokens ([CLS], [SEP]).
    validate_chunked_document(chunked, cfg, counter)
    for parent in chunked.parents:
        assert counter.count_tokens(parent.content) <= 1_000
    for child in chunked.children:
        exact_tokens = counter.count_tokens(child.content)
        assert exact_tokens == child.token_count
        assert exact_tokens <= 400
        assert exact_tokens <= 512
