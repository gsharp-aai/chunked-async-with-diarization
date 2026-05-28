"""Thin async HTTP client for AssemblyAI's public APIs.

Wraps three endpoints used by the pipeline:
  POST /v2/upload                 — upload local audio, returns an upload_url.
  POST /v2/transcript + polling   — async transcription with diarization.
  POST /v1/chat/completions       — LLM Gateway (used for speaker unification).

All POST/GET calls go through `_request_with_retry`, which retries transient failures
(5xx and 429) with jittered exponential backoff. Upload is kept simple (whole-file read);
for high-throughput batch workloads, prefer pre-signed audio URLs over uploading via this
client — see UPLOAD_WARNING below.
"""

import asyncio
import random
import sys
from pathlib import Path
from typing import Optional

import httpx

from config import (
    AAI_BASE,
    HTTP_BACKOFF_BASE_S,
    HTTP_MAX_CONNECTIONS,
    HTTP_MAX_KEEPALIVE_CONNECTIONS,
    HTTP_MAX_RETRIES,
    LLMGW_BASE,
    MAX_CONCURRENT_UPLOADS,
    POLL_INTERVAL_S,
    SPEECH_MODEL,
)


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
            limits=httpx.Limits(
                max_connections=HTTP_MAX_CONNECTIONS,
                max_keepalive_connections=HTTP_MAX_KEEPALIVE_CONNECTIONS,
            ),
        )
        # Cap concurrent uploads so peak RAM stays bounded regardless of how many input
        # files the customer hands the script. Each upload reads its chunk fully into
        # memory before POSTing; without a cap, dozens of large wav chunks in flight at
        # once can OOM a typical laptop. See MAX_CONCURRENT_UPLOADS docstring in config.py.
        self._upload_semaphore = asyncio.Semaphore(MAX_CONCURRENT_UPLOADS)
        # Print the upload warning at most once per client instance.
        self._upload_warning_emitted = False

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        await self._http.aclose()

    async def _request_with_retry(self, method: str, url: str,
                                   *, json: Optional[dict] = None,
                                   content=None,
                                   headers: Optional[dict] = None) -> httpx.Response:
        """Issue one HTTP request with retries on transient failures (5xx, 429, connection errors).

        IMPORTANT: when `content` is a generator (for streaming uploads), retries can't replay
        the body. Callers using streaming uploads should pass a callable that produces a fresh
        iterable per attempt — see `_request_with_retry_factory` below.
        """
        last_exc: Optional[Exception] = None
        for attempt in range(HTTP_MAX_RETRIES + 1):
            try:
                resp = await self._http.request(method, url, json=json, content=content,
                                                headers=headers)
                if resp.status_code == 429 or 500 <= resp.status_code < 600:
                    if attempt < HTTP_MAX_RETRIES:
                        await asyncio.sleep(
                            HTTP_BACKOFF_BASE_S * (2 ** attempt) + random.random()
                        )
                        continue
                resp.raise_for_status()
                return resp
            except (httpx.RequestError, httpx.HTTPStatusError) as e:
                last_exc = e
                if attempt < HTTP_MAX_RETRIES:
                    await asyncio.sleep(
                        HTTP_BACKOFF_BASE_S * (2 ** attempt) + random.random()
                    )
                    continue
                raise
        if last_exc:
            raise last_exc
        raise RuntimeError("retry loop exited unexpectedly")

    async def upload(self, path: Path) -> str:
        """Upload local audio file. Returns the upload_url.

        Pre-signed URLs to your own cloud storage are strongly preferred over this — see
        the printed warning. This endpoint is retained as a fallback for local-file flows.

        Concurrent uploads are bounded by the client's upload semaphore (default cap from
        MAX_CONCURRENT_UPLOADS in config.py) so peak RAM stays predictable even when the
        customer hands the script many files at once.
        """
        if not self._upload_warning_emitted:
            sys.stderr.write(UPLOAD_WARNING + "\n")
            self._upload_warning_emitted = True

        # If we can't acquire the semaphore immediately, log so the customer can see this
        # upload is queued (not stuck). Avoids the "why isn't anything happening" question.
        if self._upload_semaphore.locked():
            sys.stderr.write(
                f"[aai_client] upload queued — {MAX_CONCURRENT_UPLOADS} uploads already in flight, "
                f"waiting for a slot ({path.name})\n"
            )

        async with self._upload_semaphore:
            with open(path, "rb") as f:
                data = f.read()
            resp = await self._request_with_retry(
                "POST",
                f"{AAI_BASE}/v2/upload",
                content=data,
                headers={"Content-Type": "application/octet-stream"},
            )
            return resp.json()["upload_url"]

    async def download(self, url: str, out_path: Path) -> None:
        """Stream a remote audio URL to a local file."""
        async with self._http.stream("GET", url) as r:
            r.raise_for_status()
            with open(out_path, "wb") as f:
                async for chunk in r.aiter_bytes():
                    f.write(chunk)

    async def transcribe(self, audio_url: str) -> dict:
        """POST a transcription request and poll until completion."""
        submit = await self._request_with_retry(
            "POST",
            f"{AAI_BASE}/v2/transcript",
            json={
                "audio_url": audio_url,
                "speech_models": [SPEECH_MODEL],
                "speaker_labels": True,
                "language_detection": True,
            },
        )
        transcript_id = submit.json()["id"]

        while True:
            poll = await self._request_with_retry(
                "GET", f"{AAI_BASE}/v2/transcript/{transcript_id}"
            )
            body = poll.json()
            if body["status"] == "completed":
                return body
            if body["status"] == "error":
                raise RuntimeError(f"transcript {transcript_id} errored: {body.get('error')}")
            await asyncio.sleep(POLL_INTERVAL_S)

    async def chat_completion(self, payload: dict) -> dict:
        """POST a chat completion to LLM Gateway."""
        resp = await self._request_with_retry(
            "POST", f"{LLMGW_BASE}/v1/chat/completions", json=payload
        )
        return resp.json()
