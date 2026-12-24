"""Tests for context-aware prompts supporting students, parents, and neutral users."""

from __future__ import annotations

import json

import httpx
import pytest

from backend.app.schemas.chat import ChatTurn, DocumentPayload
from backend.app.services.gemini_service import (
    DEFAULT_SYSTEM_PROMPT,
    NO_DOCUMENTS_GUIDANCE,
    ROLE_GUIDANCE,
    SECURITY_RULE,
    WITH_DOCUMENTS_GUIDANCE,
    build_system_instruction,
    infer_user_role,
)

from .conftest import make_gemini_success, make_settings


def test_student_asking_academic_question_uses_student_context(client_factory):
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return make_gemini_success("Here is how Newton's second law works step by step.")

    client, _ = client_factory(handler=handler)
    response = client.post(
        "/api/chat",
        json={"message": "I am a student in grade 10. Explain Newton's second law with an example."},
    )

    assert response.status_code == 200
    assert response.json()["reply"] == "Here is how Newton's second law works step by step."

    sys_text = captured["body"]["systemInstruction"]["parts"][0]["text"]
    assert ROLE_GUIDANCE["student"] in sys_text
    assert "speak directly to the student" in sys_text.lower()
    assert "younger siblings" in sys_text.lower()
    assert "practice questions" in sys_text.lower()
    assert "non-patronising" in sys_text.lower()
    assert 'do not refer to "your child"' in sys_text.lower()
    assert NO_DOCUMENTS_GUIDANCE in sys_text
    assert "Do not invent" in sys_text
    assert SECURITY_RULE in sys_text


def test_parent_asking_about_academic_performance_uses_parent_context(client_factory):
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return make_gemini_success(
            "The numerical scores differ (Mathematics 65 and Science 88). "
            "Without the grading scale or maximum marks, those numbers alone do not define a grade level."
        )

    client, _ = client_factory(handler=handler)
    response = client.post(
        "/api/chat",
        json={
            "message": "I'm a parent. My child got 65 in Mathematics and 88 in Science. How are they doing?",
            "documents": [
                {
                    "name": "term1-report.txt",
                    "content": "Mathematics: 65\nScience: 88",
                    "content_type": "text/plain",
                }
            ],
        },
    )

    assert response.status_code == 200
    assert "numerical scores differ" in response.json()["reply"]

    sys_text = captured["body"]["systemInstruction"]["parts"][0]["text"]
    assert ROLE_GUIDANCE["parent"] in sys_text
    assert "parent-oriented language" in sys_text.lower()
    assert "never infer academic proficiency" in sys_text.lower()
    assert "grading scale" in sys_text.lower()
    assert "distinguish observed facts" in sys_text.lower()
    assert "intelligence, effort" in sys_text.lower()
    assert "evidence-based suggestions" in sys_text.lower()
    assert WITH_DOCUMENTS_GUIDANCE in sys_text
    assert "<<<DOCUMENT 1 START: term1-report.txt>>>" in sys_text
    assert "Mathematics: 65" in sys_text
    assert SECURITY_RULE in sys_text


def test_parent_marks_without_documents_avoids_unsupported_grade_interpretation(client_factory):
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return make_gemini_success(
            "Mathematics is 65 and Science is 88, so the numerical scores differ. "
            "To interpret them accurately, please share the maximum marks or grading scale."
        )

    client, _ = client_factory(handler=handler)
    response = client.post(
        "/api/chat",
        json={"message": "I am a parent. My son scored Mathematics 65 and Science 88. Is he weak in Math?"},
    )

    assert response.status_code == 200
    sys_text = captured["body"]["systemInstruction"]["parts"][0]["text"]
    assert ROLE_GUIDANCE["parent"] in sys_text
    assert "mathematics 65 and science 88" in sys_text.lower()
    assert "foundational gaps" in sys_text.lower()
    assert "grading scale or context only when it is necessary" in sys_text.lower()
    assert SECURITY_RULE in sys_text


def test_unknown_role_user_uses_neutral_context(client_factory):
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return make_gemini_success("Math score is A- based on the uploaded report card.")

    client, _ = client_factory(handler=handler)
    response = client.post(
        "/api/chat",
        json={
            "message": "What does the report card say about Math performance?",
            "documents": [
                {
                    "name": "report.txt",
                    "content": "Mathematics: A-\nAttendance: 98%",
                }
            ],
        },
    )

    assert response.status_code == 200
    sys_text = captured["body"]["systemInstruction"]["parts"][0]["text"]
    assert ROLE_GUIDANCE["unknown"] in sys_text
    assert "role is not specified" in sys_text.lower()
    assert "neutral language" in sys_text.lower()
    assert "without asking the user to identify their role" in sys_text.lower()


def test_general_knowledge_question_without_uploaded_documents(client_factory):
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return make_gemini_success("Based on general knowledge, photosynthesis converts light into glucose.")

    client, _ = client_factory(handler=handler)
    response = client.post(
        "/api/chat",
        json={"message": "Explain photosynthesis step by step with an example."},
    )

    assert response.status_code == 200
    sys_text = captured["body"]["systemInstruction"]["parts"][0]["text"]
    assert ROLE_GUIDANCE["unknown"] in sys_text
    assert NO_DOCUMENTS_GUIDANCE in sys_text
    assert "No documents have been uploaded yet." in sys_text
    assert "without adding disclaimers about missing documents" in sys_text.lower()
    assert "only when they are actually necessary" in sys_text.lower()
    assert "examples, comparisons/analogies, and step-by-step explanations" in sys_text.lower()
    assert "Never ask or repeatedly prompt the user to identify" in sys_text
    assert "unnecessary disclaimers about missing documents" in sys_text.lower()


def test_question_about_uploaded_documents_includes_grounding_and_delimiters(client_factory):
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return make_gemini_success("Based on syllabus.txt, the midterm exam covers Chapters 1-3.")

    client, _ = client_factory(handler=handler)
    response = client.post(
        "/api/chat",
        json={
            "message": "According to the syllabus, what topics are on the midterm?",
            "documents": [
                {
                    "name": "syllabus.txt",
                    "content": "Midterm Exam: May 12\nTopics: Chapters 1-3 (Linear Equations, Quadratics)",
                }
            ],
        },
    )

    assert response.status_code == 200
    sys_text = captured["body"]["systemInstruction"]["parts"][0]["text"]
    assert WITH_DOCUMENTS_GUIDANCE in sys_text
    assert "clearly distinguish general knowledge" in sys_text.lower()
    assert "Do not invent missing document details" in sys_text
    assert "<<<DOCUMENT 1 START: syllabus.txt>>>" in sys_text
    assert "Midterm Exam: May 12" in sys_text
    assert "<<<DOCUMENT 1 END>>>" in sys_text
    assert SECURITY_RULE in sys_text


@pytest.mark.parametrize(
    "history,message,expected_role",
    [
        ([], "Explain mitosis.", "unknown"),
        ([], "I'm a student preparing for biology.", "student"),
        ([], "Help me understand my child's homework.", "parent"),
        (
            [
                ChatTurn(role="user", text="I am a parent reviewing term results."),
                ChatTurn(role="model", text="Happy to help review those results."),
            ],
            "What about Science?",
            "parent",
        ),
        (
            [
                ChatTurn(role="user", text="I am a student in grade 9."),
                ChatTurn(role="model", text="Got it. What topic would you like to cover?"),
            ],
            "Actually, I'm a parent asking about my daughter's grades.",
            "parent",
        ),
        (
            [
                ChatTurn(role="model", text="How is your child doing?"),
            ],
            "What is the Pythagorean theorem?",
            "unknown",
        ),
    ],
)
def test_infer_user_role_edge_cases(history, message, expected_role):
    assert infer_user_role(history, message) == expected_role


def test_custom_system_prompt_override_preserves_security_and_context(client_factory):
    captured = {}
    custom_prompt = "You are a concise academic tutor for ParentLM."

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return make_gemini_success("Concise reply.")

    client, _ = client_factory(
        settings=make_settings(gemini_system_prompt=custom_prompt),
        handler=handler,
    )
    response = client.post(
        "/api/chat",
        json={
            "message": "I am a student. Define velocity.",
            "documents": [{"name": "notes.txt", "content": "Velocity is speed with direction."}],
        },
    )

    assert response.status_code == 200
    sys_text = captured["body"]["systemInstruction"]["parts"][0]["text"]
    assert sys_text.startswith(custom_prompt)
    assert DEFAULT_SYSTEM_PROMPT not in sys_text
    assert SECURITY_RULE in sys_text
    assert ROLE_GUIDANCE["student"] in sys_text
    assert WITH_DOCUMENTS_GUIDANCE in sys_text
    assert "<<<DOCUMENT 1 START: notes.txt>>>" in sys_text


def test_build_system_instruction_defaults_cleanly_for_legacy_call():
    text = build_system_instruction([DocumentPayload(name="doc.txt", content="Sample")])
    assert DEFAULT_SYSTEM_PROMPT in text
    assert ROLE_GUIDANCE["unknown"] in text
    assert WITH_DOCUMENTS_GUIDANCE in text
    assert SECURITY_RULE in text
    assert "<<<DOCUMENT 1 START: doc.txt>>>" in text


def test_markdown_long_words_lists_and_tables_not_split_across_parts(client_factory):
    """Multi-part Gemini replies must concatenate without inserting mid-word newlines."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code=200,
            json={
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [
                                {"text": "Decid"},
                                {"text": "ing how to review\u00ad results:\r\n\r\n"},
                                {"text": "| Subject | Score |\r\n| --- | --- |\r\n"},
                                {"text": "| Mathematics | 65 |\r\n| Science | 88 |\r\n\r\n"},
                                {"text": "- Review marked papers\r\n- Try **practice questions**"},
                            ],
                        }
                    }
                ]
            },
        )

    client, _ = client_factory(handler=handler)
    response = client.post("/api/chat", json={"message": "Compare these study notes."})

    assert response.status_code == 200
    reply = response.json()["reply"]
    assert "Deciding how to review results:" in reply
    assert "Decid\ning" not in reply
    assert "\u00ad" not in reply
    assert "\r" not in reply
    assert "| Subject | Score |" in reply
    assert "| Mathematics | 65 |" in reply
    assert "- Review marked papers\n- Try **practice questions**" in reply


def test_frontend_markdown_rendering_and_dompurify_sanitisation_active(client_factory):
    """Verify Markdown renderer settings, table/word CSS, and DOMPurify protections stay intact."""
    client, _ = client_factory()
    response = client.get("/")

    assert response.status_code == 200
    html = response.text

    # Markdown parsing avoids hard-breaking single newlines and enables GFM tables/lists.
    assert "breaks: false" in html
    assert "gfm: true" in html
    assert "overflow-wrap: break-word; word-break: normal; hyphens: none;" in html
    assert ".prose .table-wrapper" in html
    assert ".prose table" in html
    assert "table-wrapper" in html

    # Security sanitisation and fail-closed fallback remain active.
    assert "DOMPurify.sanitize(rawHtml, DOMPURIFY_CONFIG)" in html
    assert "FORBID_TAGS" in html
    assert "FORBID_ATTR" in html
    assert "ALLOW_DATA_ATTR: false" in html
    assert 'rel\', \'noopener noreferrer\'' in html
    assert "container.textContent = normalized;" in html
