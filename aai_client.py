"""Thin async HTTP client for AssemblyAI's public APIs.

Wraps three endpoints used by the pipeline:
  POST /v2/upload                 — upload local audio, returns an upload_url.
  POST /v2/transcript + polling   — async transcription with diarization.
  POST /v1/chat/completions       — LLM Gateway (used for speaker unification).
"""

import asyncio
import sys
from pathlib import Path

import httpx

from config import AAI_BASE, LLMGW_BASE, POLL_INTERVAL_S, SPEECH_MODEL


UPLOAD_WARNING = (
    "[aai_client] NOTE: uploading a local file via POST /v2/upload. For best "
    "turnaround time, host your audio on cloud storage (S3, GCS, etc.) and pass a "
    "pre-signed URL directly to AAI — the upload step is a per-file network round-trip "
    "that can dominate overall latency on large files."
)


class AssemblyAIClient:
    """Async wrapper around AssemblyAI's HTTP API. Use as an async context manager."""

    def __init__(self, api_key: str):
        if not api_key:
            raise ValueError("api_key is required")
        timeout = httpx.Timeout(connect=10.0, read=300.0, write=600.0, pool=10.0)
        self._http = httpx.AsyncClient(
            timeout=timeout,
            headers={"Authorization": api_key},
            limits=httpx.Limits(max_connections=50),
        )
        # Print the upload warning at most once per client instance.
        self._upload_warning_emitted = False

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        await self._http.aclose()

    async def upload(self, path: Path) -> str:
        """Upload local audio file. Returns the resulting upload_url."""
        if not self._upload_warning_emitted:
            sys.stderr.write(UPLOAD_WARNING + "\n")
            self._upload_warning_emitted = True
        with open(path, "rb") as f:
            data = f.read()
        resp = await self._http.post(
            f"{AAI_BASE}/v2/upload",
            content=data,
            headers={"Content-Type": "application/octet-stream"},
        )
        resp.raise_for_status()
        return resp.json()["upload_url"]

    async def download(self, url: str, out_path: Path) -> None:
        """Stream a remote audio URL to a local file (used when input is a pre-signed URL
        and we need a local copy for ffmpeg chunking)."""
        async with self._http.stream("GET", url) as r:
            r.raise_for_status()
            with open(out_path, "wb") as f:
                async for chunk in r.aiter_bytes():
                    f.write(chunk)

    async def transcribe(self, audio_url: str) -> dict:
        """POST a transcription request and poll until completion."""
        submit = await self._http.post(
            f"{AAI_BASE}/v2/transcript",
            json={
                "audio_url": audio_url,
                "speech_models": [SPEECH_MODEL],
                "speaker_labels": True,
                "language_detection": True,
            },
        )
        submit.raise_for_status()
        transcript_id = submit.json()["id"]

        while True:
            poll = await self._http.get(f"{AAI_BASE}/v2/transcript/{transcript_id}")
            poll.raise_for_status()
            body = poll.json()
            if body["status"] == "completed":
                return body
            if body["status"] == "error":
                raise RuntimeError(f"transcript {transcript_id} errored: {body.get('error')}")
            await asyncio.sleep(POLL_INTERVAL_S)

    async def chat_completion(self, payload: dict) -> dict:
        """POST a chat completion to LLM Gateway."""
        resp = await self._http.post(f"{LLMGW_BASE}/v1/chat/completions", json=payload)
        resp.raise_for_status()
        return resp.json()
