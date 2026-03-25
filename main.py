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


# ── Endpoints ────────────────────────────────────────────────────────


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


@app.get("/")
def root():
    return {
        "service": "Bengali Question Recommendation Engine (AI-Powered)",
        "version": "2.0.0",
        "model": "Groq / LLaMA 3.3 70B",
        "usage": 'POST /recommend with JSON body: {"subject": "police"}',
    }
