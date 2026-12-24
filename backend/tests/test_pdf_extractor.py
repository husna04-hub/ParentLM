"""Tests for page-aware PDF and text extraction with safe normalization."""

from __future__ import annotations

import io
import uuid

import pytest
from pypdf import PdfWriter

from backend.app.services.pdf_extractor import (
    DocumentExtractionError,
    extract_document_text,
    extract_pdf_pages,
    normalize_extracted_text,
)


def _escape_pdf_text(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def build_text_pdf_bytes(page_texts: list[str]) -> bytes:
    """Create a valid pure-Python multi-page PDF with extractable Helvetica text."""
    objects: list[bytes] = []

    def add_obj(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    catalog_id = add_obj(b"")  # placeholder
    pages_id = add_obj(b"")  # placeholder
    font_id = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    page_ids: list[int] = []
    for text in page_texts:
        if text:
            lines = text.split("\n")
            commands = ["BT", "/F1 12 Tf", "72 720 Td", "14 TL"]
            for idx, line in enumerate(lines):
                escaped = _escape_pdf_text(line)
                commands.append(f"({escaped}) Tj" if idx == 0 else f"T* ({escaped}) Tj")
            commands.append("ET")
            stream = "\n".join(commands).encode("latin-1", errors="replace")
        else:
            stream = b""
        content_id = add_obj(
            f"<< /Length {len(stream)} >>\nstream\n".encode("ascii")
            + stream
            + b"\nendstream"
        )
        page_id = add_obj(
            (
                f"<< /Type /Page /Parent {pages_id} 0 R "
                f"/MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 {font_id} 0 R >> >> "
                f"/Contents {content_id} 0 R >>"
            ).encode("ascii")
        )
        page_ids.append(page_id)

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[catalog_id - 1] = f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode("ascii")
    objects[pages_id - 1] = (
        f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode("ascii")
    )

    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for idx, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out.extend(f"{idx} 0 obj\n".encode("ascii"))
        out.extend(body)
        out.extend(b"\nendobj\n")

    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode("ascii")
    )
    return bytes(out)


def _make_encrypted_pdf_bytes(password: str = "locked123") -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    writer.encrypt(password)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def test_extracts_multipage_pdf_preserving_id_name_and_page_numbers(tmp_path):
    pdf_path = tmp_path / "sample.pdf"
    pdf_path.write_bytes(
        build_text_pdf_bytes(
            [
                "Term 1 Mathematics Report\nScore: 85 out of 100",
                "Science Syllabus Overview\nChapters 1 to 4 covered.",
                "Teacher Remarks:\nConsistent participation in lab sessions.",
            ]
        )
    )
    doc_id = str(uuid.uuid4())

    extracted = extract_document_text(
        pdf_path,
        document_id=doc_id,
        document_name="Term1_Academic_Pack.pdf",
        file_ext=".pdf",
    )

    assert extracted.document_id == doc_id
    assert extracted.document_name == "Term1_Academic_Pack.pdf"
    assert extracted.page_count == 3
    assert extracted.status == "extracted"
    assert extracted.empty_page_numbers == []
    assert extracted.metadata["format_parser"] == "pypdf"
    assert extracted.metadata["non_empty_page_count"] == 3
    assert extracted.metadata["empty_page_count"] == 0
    assert [p.page_number for p in extracted.pages] == [1, 2, 3]
    assert "Score: 85 out of 100" in extracted.pages[0].text
    assert "Chapters 1 to 4" in extracted.pages[1].text
    assert "Consistent participation" in extracted.pages[2].text


def test_handles_empty_pages_without_shifting_page_numbers(tmp_path):
    pdf_path = tmp_path / "with_blank.pdf"
    pdf_path.write_bytes(
        build_text_pdf_bytes(
            [
                "Introduction page with academic schedule details.",
                "",
                "Final page containing exam instructions and timings.",
            ]
        )
    )

    extracted = extract_document_text(
        pdf_path,
        document_id=str(uuid.uuid4()),
        document_name="Schedule.pdf",
        file_ext=".pdf",
    )

    assert extracted.page_count == 3
    assert extracted.status == "partial"
    assert extracted.empty_page_numbers == [2]
    assert extracted.metadata["empty_page_count"] == 1
    assert extracted.metadata["non_empty_page_count"] == 2
    assert extracted.pages[1].is_empty is True
    assert extracted.pages[1].text == ""
    assert extracted.pages[2].page_number == 3
    assert "exam instructions" in extracted.pages[2].text


def test_rejects_scanned_empty_corrupted_encrypted_and_overlimit_pdfs(tmp_path):
    scanned = tmp_path / "scanned.pdf"
    scanned.write_bytes(build_text_pdf_bytes(["", "   "]))
    with pytest.raises(DocumentExtractionError) as exc:
        extract_pdf_pages(scanned)
    assert exc.value.code == "no_extractable_text"

    zero_byte = tmp_path / "zero.pdf"
    zero_byte.write_bytes(b"")
    with pytest.raises(DocumentExtractionError) as exc:
        extract_pdf_pages(zero_byte)
    assert exc.value.code == "invalid_pdf"

    writer = PdfWriter()
    zero_page_pdf = tmp_path / "zero_pages.pdf"
    with zero_page_pdf.open("wb") as fh:
        writer.write(fh)
    with pytest.raises(DocumentExtractionError) as exc:
        extract_pdf_pages(zero_page_pdf)
    assert exc.value.code == "empty_pdf"

    corrupted = tmp_path / "corrupted.pdf"
    corrupted.write_bytes(b"%PDF-1.4\nnot valid pdf data")
    with pytest.raises(DocumentExtractionError) as exc:
        extract_pdf_pages(corrupted)
    assert exc.value.code == "invalid_pdf"

    encrypted = tmp_path / "encrypted.pdf"
    encrypted.write_bytes(_make_encrypted_pdf_bytes())
    with pytest.raises(DocumentExtractionError) as exc:
        extract_pdf_pages(encrypted)
    assert exc.value.code == "pdf_encrypted"

    overlimit = tmp_path / "overlimit.pdf"
    overlimit.write_bytes(
        build_text_pdf_bytes(["Page 1 content text", "Page 2 content text", "Page 3 content text"])
    )
    with pytest.raises(DocumentExtractionError) as exc:
        extract_pdf_pages(overlimit, max_pdf_pages=2)
    assert exc.value.code == "too_many_pages"
    assert exc.value.status_code == 413


def test_missing_file_and_unsupported_extension_raise_typed_errors(tmp_path):
    with pytest.raises(DocumentExtractionError) as exc:
        extract_pdf_pages(tmp_path / "missing.pdf")
    assert exc.value.code == "file_not_found"

    txt = tmp_path / "file.exe"
    txt.write_text("hello", encoding="utf-8")
    with pytest.raises(DocumentExtractionError) as exc:
        extract_document_text(
            txt,
            document_id=str(uuid.uuid4()),
            document_name="file.exe",
            file_ext=".exe",
        )
    assert exc.value.code == "unsupported_file_type"


def test_normalize_text_preserves_formatting_and_unicode():
    raw = "\ufeffHeading\t\tOne\r\n\r\n\r\n- Item\u00ad alpha (α + β = Σ)\x00\u200b\r\n- गणित अभ्यास\n"
    cleaned = normalize_extracted_text(raw)

    assert cleaned == "Heading One\n\n- Item alpha (α + β = Σ)\n- गणित अभ्यास"
    assert "\x00" not in cleaned
    assert "\u00ad" not in cleaned
    assert "\ufeff" not in cleaned
    assert "\u200b" not in cleaned
    assert "\r" not in cleaned


def test_text_md_csv_extraction_handles_utf8_bom_and_unicode(tmp_path):
    md_path = tmp_path / "notes.md"
    md_path.write_bytes(
        "\ufeff# Physics Notes\r\n\r\n- Force: F = m × a\r\n  - Nested: गणित: समीकरण | தமிழ் | తెలుగు\r\n".encode("utf-8")
    )

    extracted = extract_document_text(
        md_path,
        document_id=str(uuid.uuid4()),
        document_name="notes.md",
        file_ext=".md",
    )
    assert extracted.page_count == 1
    assert extracted.status == "extracted"
    assert extracted.empty_page_numbers == []
    assert extracted.metadata["format_parser"] == "markdown"
    assert extracted.metadata["encoding"] == "utf-8-sig"
    assert extracted.metadata["utf8_bom_detected"] is True
    assert extracted.metadata["had_decoding_replacements"] is False
    assert "# Physics Notes" in extracted.pages[0].text
    assert "  - Nested: गणित: समीकरण | தமிழ் | తెలుగు" in extracted.pages[0].text
    assert "F = m × a" in extracted.pages[0].text

    # Binary content masquerading as text is rejected.
    bin_txt = tmp_path / "binary.txt"
    bin_txt.write_bytes(b"hello\x00\x01\x02world")
    with pytest.raises(DocumentExtractionError) as exc:
        extract_document_text(
            bin_txt,
            document_id=str(uuid.uuid4()),
            document_name="binary.txt",
            file_ext=".txt",
        )
    assert exc.value.code == "invalid_text_file"

    # Malformed UTF-8 bytes are decoded gracefully and flagged in metadata.
    bad_utf8 = tmp_path / "bad_utf8.txt"
    bad_utf8.write_bytes(b"Report summary \xff\xfe end.")
    bad_res = extract_document_text(
        bad_utf8,
        document_id=str(uuid.uuid4()),
        document_name="bad_utf8.txt",
        file_ext=".txt",
    )
    assert bad_res.metadata["had_decoding_replacements"] is True
    assert "Report summary" in bad_res.pages[0].text

    blank_txt = tmp_path / "blank.txt"
    blank_txt.write_text("   \n\t  ", encoding="utf-8")
    with pytest.raises(DocumentExtractionError) as exc:
        extract_document_text(
            blank_txt,
            document_id=str(uuid.uuid4()),
            document_name="blank.txt",
            file_ext=".txt",
        )
    assert exc.value.code == "no_extractable_text"


def test_csv_extraction_preserves_row_column_relationships_and_handles_edge_cases(tmp_path):
    csv_path = tmp_path / "grades.csv"
    csv_content = (
        "\ufeffSubject,Score,Remarks\r\n"
        'Mathematics,92,"Strong algebra, great pace"\r\n'
        'Science,88,"Good lab notes\nneeds clearer graphs"\r\n'
        "Hindi,95,\r\n"
        ",,\r\n"
    )
    csv_path.write_bytes(csv_content.encode("utf-8"))

    extracted = extract_document_text(
        csv_path,
        document_id=str(uuid.uuid4()),
        document_name="grades.csv",
        file_ext=".csv",
    )
    text = extracted.pages[0].text
    assert extracted.page_count == 1
    assert extracted.status == "extracted"
    assert extracted.metadata["format_parser"] == "csv"
    assert extracted.metadata["csv_headers"] == ["Subject", "Score", "Remarks"]
    assert extracted.metadata["csv_row_count"] == 3
    assert extracted.metadata["utf8_bom_detected"] is True
    assert "Columns: Subject | Score | Remarks" in text
    assert "Row 1: Subject: Mathematics | Score: 92 | Remarks: Strong algebra, great pace" in text
    assert "Row 2: Subject: Science | Score: 88 | Remarks: Good lab notes needs clearer graphs" in text
    assert "Row 3: Subject: Hindi | Score: 95" in text

    # Single-row CSV
    single_csv = tmp_path / "single.csv"
    single_csv.write_text("Math,Science,English\n", encoding="utf-8")
    single_res = extract_document_text(
        single_csv,
        document_id=str(uuid.uuid4()),
        document_name="single.csv",
        file_ext=".csv",
    )
    assert "Math | Science | English" in single_res.pages[0].text
    assert single_res.metadata["csv_row_count"] == 1


def test_long_multipage_document_extraction(tmp_path):
    page_texts = [f"Academic Chapter {i}: " + ("concept detail " * 80) for i in range(1, 26)]
    pdf_path = tmp_path / "long_book.pdf"
    pdf_path.write_bytes(build_text_pdf_bytes(page_texts))

    extracted = extract_document_text(
        pdf_path,
        document_id=str(uuid.uuid4()),
        document_name="long_book.pdf",
        file_ext=".pdf",
    )
    assert extracted.page_count == 25
    assert extracted.status == "extracted"
    assert extracted.empty_page_numbers == []
    assert "Academic Chapter 1:" in extracted.pages[0].text
    assert "Academic Chapter 25:" in extracted.pages[24].text
