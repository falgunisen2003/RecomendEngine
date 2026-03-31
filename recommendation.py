"""
Recommendation Engine Module
------------------------------
Loads Bengali questions from JSON files as reference samples,
then uses the Groq API (LLaMA 3.3 70B) to generate new,
similar-style questions for competitive exam preparation.
"""

import os
import json
import math
import random
import logging
import urllib.request
import urllib.error
from pathlib import Path
from typing import List, Dict, Any

# ── Load .env manually (no dependency needed) ───────────────────────

_ENV_FILE = Path(__file__).resolve().parent / ".env"
if _ENV_FILE.exists():
    for line in _ENV_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip())

logger = logging.getLogger(__name__)

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
GROQ_MODEL = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"

BASE_DIR = Path(__file__).resolve().parent

# Maximum questions to generate per API call
BATCH_SIZE = 30


# ── helpers ──────────────────────────────────────────────────────────


def find_subject_folders(subject: str) -> List[Path]:
    """
    Return every top-level directory whose name ends with the given
    subject string (case-insensitive).
    e.g. subject="police" matches "sample-data-police"
    """
    subject_lower = subject.lower().strip()
    folders: List[Path] = []
    for entry in BASE_DIR.iterdir():
        if entry.is_dir() and entry.name.lower().endswith(subject_lower):
            folders.append(entry)
    return folders


def load_questions_from_folder(folder: Path) -> List[Dict[str, Any]]:
    """Read every .json file inside *folder* and collect all questions."""
    questions: List[Dict[str, Any]] = []
    for json_file in sorted(folder.glob("*.json")):
        try:
            with open(json_file, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue

        # Support both top-level list and {"questions": [...]} formats
        if isinstance(data, list):
            questions.extend(data)
        elif isinstance(data, dict):
            exam_title = data.get("exam_title", json_file.stem)
            source = data.get("source", "")
            for q in data.get("questions", []):
                q_copy = dict(q)
                q_copy.setdefault("exam_title", exam_title)
                q_copy.setdefault("source", source)
                questions.append(q_copy)
    return questions


def load_all_questions(subject: str) -> List[Dict[str, Any]]:
    """Load questions from every folder that matches the subject."""
    folders = find_subject_folders(subject)
    if not folders:
        return []
    all_questions: List[Dict[str, Any]] = []
    for folder in folders:
        all_questions.extend(load_questions_from_folder(folder))
    return all_questions


# ── Groq API interaction ────────────────────────────────────────────

# Topic groups rotated across batches to ensure diversity
_TOPIC_GROUPS = [
    "Focus on: ইতিহাস (History), ভূগোল (Geography), বিজ্ঞান (Science), গণিত (Mathematics).",
    "Focus on: সাধারণ জ্ঞান (General Knowledge), কারেন্ট অ্যাফেয়ার্স (Current Affairs), রাষ্ট্রবিজ্ঞান (Political Science), অর্থনীতি (Economics).",
    "Focus on: বাংলা ভাষা ও সাহিত্য (Bengali Language & Literature), কম্পিউটার (Computer), পরিবেশ বিদ্যা (Environmental Science), ভারতীয় সংবিধান (Indian Constitution).",
]


def _build_prompt(
    sample_questions: List[Dict],
    num_to_generate: int,
    subject: str,
    batch_index: int = 0,
) -> str:
    """Build a prompt for the LLM to generate similar questions."""
    num_samples = min(8, len(sample_questions))
    samples = random.sample(sample_questions, num_samples)

    sample_items = []
    for s in samples:
        sample_items.append({
            "question": s.get("question", ""),
            "options": s.get("options", {}),
        })
    sample_text = json.dumps(sample_items, ensure_ascii=False, indent=2)

    topic_hint = _TOPIC_GROUPS[batch_index % len(_TOPIC_GROUPS)]

    prompt = f"""You are an expert exam question generator for Bengali ({subject}) competitive exams.

Below are sample questions from a "{subject}" exam. Study their style, difficulty, and format.

SAMPLE QUESTIONS:
{sample_text}

Generate exactly {num_to_generate} NEW and UNIQUE multiple-choice questions in Bengali.
{topic_hint}

RULES:
1. ALL questions and options MUST be in Bengali (বাংলা)
2. Each question must have exactly 4 options: a, b, c, d
3. Questions must be diverse across different topics
4. Do NOT repeat any sample questions
5. Make questions appropriate for competitive exam preparation

Return a JSON object with this exact structure:
{{
  "questions": [
    {{
      "q_no": "Q1",
      "question": "প্রশ্ন বাংলায়",
      "options": {{
        "a": "বিকল্প ক",
        "b": "বিকল্প খ",
        "c": "বিকল্প গ",
        "d": "বিকল্প ঘ"
      }},
      "answer": "সঠিক উত্তরের সম্পূর্ণ টেক্সট (অবশ্যই options-এর একটি মানের সাথে হুবহু মিলে যেতে হবে)"
    }}
  ]
}}

Generate exactly {num_to_generate} questions. Return ONLY valid JSON."""

    return prompt


def _call_groq_batch_sync(
    sample_questions: List[Dict],
    num_to_generate: int,
    subject: str,
    batch_index: int = 0,
) -> List[Dict]:
    """Call Groq API using the official groq package."""
    try:
        from groq import Groq
    except ImportError:
        logger.error("groq package not installed. Run: pip install groq")
        return []
    
    prompt = _build_prompt(sample_questions, num_to_generate, subject, batch_index)
    
    client = Groq(api_key=GROQ_API_KEY)
    
    try:
        completion = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a Bengali competitive exam question generator. "
                        "You output ONLY valid JSON. No markdown fences, no explanation."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.85,
            max_completion_tokens=8192,
        )
        content = completion.choices[0].message.content
        logger.info("Groq API response received (length: %d)", len(content) if content else 0)
    except Exception as exc:
        logger.error("Groq API error: %s", exc, exc_info=True)
        return []

    if not content:
        logger.warning("Groq API returned empty content")
        return []

    # Strip markdown code fences if present
    content = content.strip()
    if content.startswith("```json"):
        content = content[7:]  # Remove ```json
    elif content.startswith("```"):
        content = content[3:]  # Remove ```
    
    if content.endswith("```"):
        content = content[:-3]  # Remove trailing ```
    
    content = content.strip()

    # Try to extract JSON object - handle cases where there might be extra text
    start_idx = content.find('{')
    end_idx = content.rfind('}')
    
    if start_idx >= 0 and end_idx > start_idx:
        content = content[start_idx:end_idx+1]
    
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError as e:
        logger.error("Failed to parse Groq response as JSON. Error: %s. Content: %s", str(e), content[:500])
        return []

    # Handle both {"questions": [...]} and raw [...] formats
    if isinstance(parsed, dict):
        questions = parsed.get("questions", [])
    elif isinstance(parsed, list):
        questions = parsed
    else:
        questions = []

    logger.info("Parsed %d questions from Groq response", len(questions))
    return questions


# ── recommendation logic ─────────────────────────────────────────────


def recommend_questions(
    subject: str,
    num_questions: int = 85,
) -> Dict[str, Any]:
    """
    Main entry-point.
    1. Load reference questions for the subject from JSON files.
    2. Use Groq API to generate similar-style new questions.
    3. Return the AI-generated questions.
    """

    if not GROQ_API_KEY:
        return {
            "subject": subject,
            "total_available": 0,
            "total_recommended": 0,
            "questions": [],
            "message": "GROQ_API_KEY is not configured. Set it in the .env file.",
        }

    # Load reference questions from JSON files
    sample_questions = load_all_questions(subject)

    if not sample_questions:
        return {
            "subject": subject,
            "total_available": 0,
            "total_recommended": 0,
            "questions": [],
            "message": (
                f"No reference data found for subject '{subject}'. "
                f"Make sure a folder ending with '{subject}' exists with JSON files."
            ),
        }

    # Generate questions in batches via Groq API
    num_batches = math.ceil(num_questions / BATCH_SIZE)
    all_generated: List[Dict] = []

    for batch_idx in range(num_batches):
        remaining = num_questions - len(all_generated)
        count = min(BATCH_SIZE, remaining)
        if count <= 0:
            break

        try:
            batch = _call_groq_batch_sync(
                sample_questions, count, subject, batch_idx
            )
            all_generated.extend(batch)
            logger.info(
                "Batch %d: generated %d questions (total so far: %d)",
                batch_idx + 1,
                len(batch),
                len(all_generated),
            )
        except Exception as exc:
            logger.error("Error in batch %d: %s", batch_idx + 1, exc)
            break

    # Trim to exact count requested
    all_generated = all_generated[:num_questions]

    # Re-number sequentially
    for i, q in enumerate(all_generated, 1):
        q["q_no"] = f"Q{i}"

    return {
        "subject": subject,
        "total_available": len(sample_questions),
        "total_recommended": len(all_generated),
        "questions": all_generated,
        "message": (
            f"Generated {len(all_generated)} AI-powered questions based on "
            f"{len(sample_questions)} reference samples using {GROQ_MODEL}."
        ),
    }
