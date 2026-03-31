"""
Recommendation Engine API
──────────────────────────
POST /recommend  →  returns AI-generated Bengali questions for a given subject.

The engine reads sample questions from JSON files as reference,
then uses the Groq API (LLaMA 3.3 70B) to generate new, similar-style
questions for competitive exam preparation.

Usage:
    uvicorn main:app --reload
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import os
import json
from pathlib import Path
from typing import Any
import requests
from recommendation import recommend_questions

app = FastAPI(
    title="Bengali Question Recommendation Engine",
    description=(
        "Send a subject name and receive AI-generated Bengali exam questions "
        "powered by Groq (LLaMA 3.3 70B). Reference data from JSON files is "
        "used to guide the style and format of the generated questions."
    ),
    version="2.0.0",
)

# Allow all origins so any frontend can call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

TELEGRAM_API_BASE = "https://api.telegram.org"

_ENV_FILE = Path(__file__).resolve().parent / ".env"
if _ENV_FILE.exists():
    for line in _ENV_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip())


def _escape_markdown_v2(text: Any) -> str:
    s = "" if text is None else str(text)
    escape_chars = r"_*[]()~`>#+-=|{}.!\\"
    return "".join("\\" + ch if ch in escape_chars else ch for ch in s)


def format_questions(questions: list[dict], top_n: int = 10) -> str:
    selected = (questions or [])[:top_n]

    lines: list[str] = []
    lines.append("📘 Daily Quiz")
    lines.append("")

    for idx, q in enumerate(selected, start=1):
        q_text = _escape_markdown_v2(q.get("question", ""))

        options = q.get("options") or {}
        a_text = q.get("A") or options.get("a") or options.get("A") or ""
        b_text = q.get("B") or options.get("b") or options.get("B") or ""
        c_text = q.get("C") or options.get("c") or options.get("C") or ""
        d_text = q.get("D") or options.get("d") or options.get("D") or ""

        a = _escape_markdown_v2(a_text)
        b = _escape_markdown_v2(b_text)
        c = _escape_markdown_v2(c_text)
        d = _escape_markdown_v2(d_text)

        raw_answer = q.get("answer", "")
        answer_text = ""
        if isinstance(raw_answer, str):
            key = raw_answer.strip()
            key_lower = key.lower()
            if key_lower in {"a", "b", "c", "d"}:
                answer_text = {
                    "a": str(a_text),
                    "b": str(b_text),
                    "c": str(c_text),
                    "d": str(d_text),
                }.get(key_lower, "")
            elif key in {"A", "B", "C", "D"}:
                answer_text = {
                    "A": str(a_text),
                    "B": str(b_text),
                    "C": str(c_text),
                    "D": str(d_text),
                }.get(key, "")
            else:
                answer_text = key

        if not answer_text:
            answer_text = "(Answer not provided)"

        ans = _escape_markdown_v2(answer_text)

        lines.append(f"Q{idx}\\. {q_text}")
        lines.append(f"A\\) {a}")
        lines.append(f"B\\) {b}")
        lines.append(f"C\\) {c}")
        lines.append(f"D\\) {d}")
        lines.append("")
        lines.append(f"Answer: ||{ans}||")
        lines.append("")

    lines.append("🚀 Only 10 questions here")
    lines.append("👉 Full 50 MCQs \\+ PDF:")
    lines.append("`https://yourwebsite.com/daily-quiz`")

    return "\n".join(lines).strip() + "\n"


def _split_telegram_message(message: str, max_len: int = 3900) -> list[str]:
    msg = message.strip()
    if len(msg) <= max_len:
        return [msg]

    parts: list[str] = []
    current: list[str] = []
    current_len = 0

    for block in msg.split("\n\n"):
        block = block.strip()
        if not block:
            continue

        candidate_len = current_len + (2 if current else 0) + len(block)
        if candidate_len <= max_len:
            if current:
                current.append("")
            current.append(block)
            current_len = candidate_len
            continue

        if current:
            parts.append("\n".join(current).strip())
            current = []
            current_len = 0

        if len(block) <= max_len:
            current = [block]
            current_len = len(block)
            continue

        start = 0
        while start < len(block):
            chunk = block[start : start + max_len]
            parts.append(chunk)
            start += max_len

    if current:
        parts.append("\n".join(current).strip())

    return [p for p in parts if p]


def send_to_telegram(message: str, token: str | None = None, chat_id: str | None = None) -> dict:
    resolved_token = (token or os.getenv("TELEGRAM_TOKEN") or "").strip()
    resolved_chat_id = (chat_id or os.getenv("TELEGRAM_CHAT_ID") or "").strip()

    if not resolved_token:
        raise ValueError("TELEGRAM_TOKEN is not set")
    if not resolved_chat_id:
        raise ValueError("TELEGRAM_CHAT_ID is not set")

    if not resolved_chat_id.startswith("@") and not resolved_chat_id.startswith("-"):
        if resolved_chat_id.isdigit() and resolved_chat_id.startswith("100"):
            resolved_chat_id = f"-{resolved_chat_id}"

    if not (resolved_chat_id.startswith("@") or resolved_chat_id.startswith("-")):
        raise ValueError(
            "TELEGRAM_CHAT_ID must be a numeric id like -100XXXXXXXXXX (channel/supergroup) "
            "or a public @channelusername"
        )

    url = f"{TELEGRAM_API_BASE}/bot{resolved_token}/sendMessage"
    responses: list[dict] = []
    for part in _split_telegram_message(message):
        payload = {
            "chat_id": resolved_chat_id,
            "text": part,
            "parse_mode": "MarkdownV2",
            "disable_web_page_preview": True,
        }
        resp = requests.post(url, json=payload, timeout=30)

        try:
            data = resp.json()
        except ValueError:
            data = {"ok": False, "status_code": resp.status_code, "text": resp.text}

        print(json.dumps(data, ensure_ascii=False, indent=2))
        resp.raise_for_status()
        if isinstance(data, dict) and not data.get("ok", False):
            raise RuntimeError(f"Telegram API error: {data}")
        responses.append(data)

    return {"ok": True, "parts": len(responses), "responses": responses}


def run_daily_post(
    subject: str | None = None,
    num_questions: int = 50,
    top_n: int = 10,
    token: str | None = None,
    chat_id: str | None = None,
) -> dict:
    resolved_subject = (subject or os.getenv("QUIZ_SUBJECT") or "police").strip()

    result = recommend_questions(subject=resolved_subject, num_questions=num_questions)
    questions = result.get("questions", [])
    message = format_questions(questions, top_n=top_n)
    return send_to_telegram(message, token=token, chat_id=chat_id)


# ── Request / Response schemas ───────────────────────────────────────


class RecommendRequest(BaseModel):
    subject: str = Field(
        ...,
        description=(
            "The subject/exam name. This should match the last segment of "
            "a folder name, e.g. 'police' matches 'sample-data-police'."
        ),
        examples=["police"],
    )
    num_questions: int = Field(
        default=85,
        ge=1,
        le=500,
        description="Number of questions to generate (default 85).",
    )


class QuestionOut(BaseModel):
    q_no: str | None = None
    question: str
    options: dict | None = None

    class Config:
        extra = "allow"


class RecommendResponse(BaseModel):
    subject: str
    total_available: int
    total_recommended: int
    message: str
    questions: list[dict]


class DailyPostRequest(BaseModel):
    subject: str = Field(default="police", examples=["police"])
    num_questions: int = Field(default=50, ge=1, le=500)
    top_n: int = Field(default=10, ge=1, le=50)


class TelegramTestRequest(BaseModel):
    text: str = Field(default="✅ Telegram test message")


@app.post("/telegram-test")
def telegram_test(req: TelegramTestRequest):
    try:
        message = _escape_markdown_v2(req.text)
        return send_to_telegram(message)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc





@app.post("/recommend", response_model=RecommendResponse)
def recommend(req: RecommendRequest):
    """Return AI-generated Bengali questions for the requested subject."""
    result = recommend_questions(
        subject=req.subject,
        num_questions=req.num_questions,
    )

    if result["total_available"] == 0:
        raise HTTPException(
            status_code=404,
            detail=result["message"],
        )

    return result


@app.post("/daily-post")
def daily_post(req: DailyPostRequest):
    try:
        return run_daily_post(
            subject=req.subject,
            num_questions=req.num_questions,
            top_n=req.top_n,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/")
def root():
    return {
        "service": "Bengali Question Recommendation Engine (AI-Powered)",
        "version": "2.0.0",
        "model": "Groq / LLaMA 3.3 70B",
        "usage": 'POST /recommend with JSON body: {"subject": "police"}',
    }
