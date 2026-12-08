import instructor
from dotenv import load_dotenv
from openai import AsyncOpenAI
import os
from pathlib import Path
from .schemas import TextAnalysisResponse

# Locate the .env file in the project root
env_path = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=env_path, override=True)

API_KEY = os.getenv("GROQ_KEY", "").strip()
MODEL = os.getenv("MODEL", "openai/gpt-oss-20b")

if not API_KEY:
    raise RuntimeError("GROQ_KEY is not set in the .env")

raw_client = AsyncOpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key=API_KEY,
)

SYSTEM_PROMPT = """You are a precision NLP data extraction engine. Analyze the user's paragraph and populate the required JSON schema.

STRICT GROUNDING RULES:
1. Rely ONLY on facts explicitly stated in the provided text. Never infer unmentioned dates, people, or facts.
2. If no named entities are present, return an empty list for `entities`.
3. Keep `key_points` strictly factual and grounded in the source text.
4. Keep `summary` under 300 characters and end with standard punctuation.

EDGE-CASE CALIBRATION EXAMPLE:
Input: "Acme Corp posted record Q3 revenue of $4.2B, though ongoing supply chain delays forced management to cut Q4 guidance."
Expected Sentiment: label="Mixed", confidence=0.88
Expected Entities: [{"name": "Acme Corp", "type": "Organization"}, {"name": "Q3", "type": "Date"}, {"name": "Q4", "type": "Date"}]
"""

# Initializes an async openai client wrapped with Instructor for schema enforcement and retries
client = instructor.from_openai( raw_client,
    mode=instructor.Mode.JSON
)


async def analyze_paragraph(text: str) -> TextAnalysisResponse:
    return await client.chat.completions.create(
        model=MODEL,
        response_model=TextAnalysisResponse,
        max_retries=2,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ],
        temperature= 0.1, max_tokens= 4096, reasoning_effort="low"
    )