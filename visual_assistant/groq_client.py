"""Thin wrapper around the Groq API."""

from __future__ import annotations

import os
from io import BytesIO
from typing import Iterable

from groq import Groq

from .groq_settings import get_setting


class GroqClient:
    def __init__(self, api_key: str | None = None) -> None:
        key = api_key or os.getenv("GROQ_API_KEY") or get_setting("api_key")
        if not key:
            raise EnvironmentError("GROQ_API_KEY is not configured.")
        self._client = Groq(api_key=key)

    def chat(self, prompt: str, model: str, system_prompt: str | None = None) -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        completion = self._client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.2,
            max_tokens=300,
        )
        return completion.choices[0].message.content

    def transcribe(self, audio: BytesIO, model: str) -> str:
        payload = ("speech.wav", audio.read())
        audio.seek(0)
        response = self._client.audio.transcriptions.create(
            model=model,
            file=payload,
            response_format="verbose_json",
        )
        return response.get("text", "").strip()

    def summarize_detections(self, detections: Iterable[str], model: str) -> str:
        joined = "\n".join(detections)
        prompt = (
            "Narrate the following scene updates succinctly."
            " Focus on motion, proximity, and user-requested items.\n"
            f"Detections:\n{joined}"
        )
        return self.chat(prompt=prompt, model=model)
