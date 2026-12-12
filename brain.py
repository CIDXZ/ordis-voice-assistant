"""Groq LLM call wrapped with a per-persona system prompt.

Uses the openai client pointed at Groq's OpenAI-compatible endpoint, so no
extra dep needed. Persona prompts live in personas.py.
"""
import os

from openai import OpenAI

from config import (
    GROQ_BASE_URL, LLM_MODEL, LLM_TEMPERATURE, LLM_MAX_TOKENS,
    LLM_REASONING_EFFORT,
)


def _client() -> OpenAI:
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY not set — copy .env.example to .env and add your key")
    return OpenAI(api_key=api_key, base_url=GROQ_BASE_URL)


def _extra() -> dict:
    """Model-specific request extras (reasoning knob for gpt-oss etc.)."""
    if LLM_REASONING_EFFORT:
        return {"extra_body": {"reasoning_effort": LLM_REASONING_EFFORT}}
    return {}


def chat(history: list[dict], system_prompt: str) -> str:
    """Blocking call - returns full reply text. Used when streaming isn't needed."""
    resp = _client().chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "system", "content": system_prompt}] + history,
        temperature=LLM_TEMPERATURE,
        max_tokens=LLM_MAX_TOKENS,
        **_extra(),
    )
    return resp.choices[0].message.content.strip()


def chat_stream(history: list[dict], system_prompt: str):
    """Yields token chunks as they arrive. Caller can pipe sentences into TTS as soon as ready.

    Note: reasoning models surface their thinking under delta.reasoning, not
    delta.content, so filtering on .content keeps the stream clean."""
    stream = _client().chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "system", "content": system_prompt}] + history,
        temperature=LLM_TEMPERATURE,
        max_tokens=LLM_MAX_TOKENS,
        stream=True,
        **_extra(),
    )
    for chunk in stream:
        delta = chunk.choices[0].delta.content if chunk.choices else None
        if delta:
            yield delta
