"""Cross-chunk speaker label unification via LLM Gateway.

Each chunk was independently diarized, so the same physical person can be Speaker A in
chunk 1 and Speaker B in chunk 2. This module disambiguates the per-chunk labels
(A → A1, B → B1, A → A2, ...), renders the full multi-chunk dialogue as
`[label] text` lines, and asks an LLM to return a single global mapping that resolves
identity across chunks and assigns each label to a role from the configured vocabulary.
"""

import json

from aai_client import AssemblyAIClient
from config import (
    LLM_MAX_TOKENS,
    LLM_MODEL,
    LLM_SYSTEM_PROMPT,
    LLM_TEMPERATURE,
    LLM_USER_PROMPT_TEMPLATE,
    ROLE_VOCAB,
)


class SpeakerUnifier:
    """Builds the LLM prompt, calls LLM Gateway, returns a {chunk-suffixed label → role} mapping."""

    def __init__(self, role_vocab: list[str] = ROLE_VOCAB,
                 system_prompt: str = LLM_SYSTEM_PROMPT,
                 user_prompt_template: str = LLM_USER_PROMPT_TEMPLATE):
        if not role_vocab:
            raise ValueError("role_vocab must have at least one entry")
        self.role_vocab = role_vocab
        self.anchor_role = role_vocab[0]
        self.system_prompt = system_prompt
        self.user_prompt_template = user_prompt_template

    @staticmethod
    def _disambiguate(speaker: str, chunk_idx: int) -> str:
        """Suffix a chunk-local speaker label with its 1-based chunk index (A in chunk 0 → A1)."""
        return f"{speaker}{chunk_idx + 1}"

    def render_utterances(self, chunk_transcripts: list[dict]) -> str:
        """Render all utterances across chunks as `[label] text` lines."""
        lines: list[str] = []
        for chunk_idx, tr in enumerate(chunk_transcripts):
            for u in (tr.get("utterances") or []):
                label = self._disambiguate(u["speaker"], chunk_idx)
                text = u.get("text", "").replace("\n", " ").strip()
                if text:
                    lines.append(f"[{label}] {text}")
        return "\n".join(lines)

    def _build_payload(self, transcript_body: str) -> dict:
        user_prompt = self.user_prompt_template.format(
            role_vocab=json.dumps(self.role_vocab),
            anchor_role=self.anchor_role,
            transcript_body=transcript_body,
        )
        return {
            "model": LLM_MODEL,
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": LLM_TEMPERATURE,
            "max_tokens": LLM_MAX_TOKENS,
            # Force the model to return a parseable JSON object matching our schema.
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "speaker_mapping",
                    "schema": {
                        "type": "object",
                        "properties": {
                            "mapping": {
                                "type": "object",
                                "additionalProperties": {"type": "string"},
                            },
                        },
                        "required": ["mapping"],
                        "additionalProperties": False,
                    },
                    "strict": True,
                },
            },
        }

    async def unify(self, client: AssemblyAIClient, chunk_transcripts: list[dict]) -> tuple[dict[str, str], dict]:
        """Returns (global_mapping, usage). global_mapping looks like {"A1": "Therapist", "B2": "Client 1", ...}."""
        transcript_body = self.render_utterances(chunk_transcripts)
        payload = self._build_payload(transcript_body)
        body = await client.chat_completion(payload)
        content = body["choices"][0]["message"]["content"]
        mapping = json.loads(content).get("mapping") or {}
        usage = body.get("usage", {})
        return mapping, usage
