import os
from functools import lru_cache
from pathlib import Path

import httpx
import httpx2
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

from llm.prompts import sentiment_analysis_prompt

LABELS = ("positive", "negative", "neutral")
DEFAULT_MODEL = "gemini-flash-latest"

load_dotenv(Path(__file__).resolve().parents[1] / ".env")


class SentimentError(RuntimeError):
    """The sentiment service could not return a classification."""


@lru_cache(maxsize=1)
def _client(api_key: str) -> genai.Client:
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=30_000),
    )


def predict_sentiment(review: str) -> str:
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise SentimentError("Set GEMINI_API_KEY in the project's .env file to enable predictions.")

    try:
        response = _client(api_key).models.generate_content(
            model=os.getenv("GEMINI_MODEL") or DEFAULT_MODEL,
            contents=sentiment_analysis_prompt.format(review=review),
            config=types.GenerateContentConfig(
                response_mime_type="text/x.enum",
                response_schema={"type": "STRING", "enum": list(LABELS)},
            ),
        )
    except (errors.APIError, httpx.HTTPError, httpx2.HTTPError) as exc:
        raise SentimentError(
            "Gemini could not analyze the review. Check your API key, model, and quota, then retry."
        ) from exc

    sentiment = (response.text or "").strip().lower()
    if sentiment not in LABELS:
        raise SentimentError("Gemini did not return a sentiment label for this review.")
    return sentiment
