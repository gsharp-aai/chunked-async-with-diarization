"""Reassemble chunked transcripts into a single transcript on the original timeline.

Steps:
  1. Split the global {chunk-suffixed label → role} mapping into per-chunk submaps.
  2. Apply each chunk's submap to its words/utterances; offset timestamps by chunk start.
  3. For each adjacent chunk pair, word-align the 5-second overlap region with
     difflib.SequenceMatcher, pick a seam inside the longest matching block (preferring an
     utterance boundary if one exists in that block), and trim duplicate words.
  4. Rebuild utterances from the surviving word stream by grouping consecutive same-speaker
     runs.
"""

import difflib
import re

from chunker import ChunkInfo


_WORD_NORMALIZE_RE = re.compile(r"[^\w']+")


class Reassembler:
    """Merges per-chunk transcripts back into one transcript using a global speaker mapping."""

    def __init__(self, min_match_words: int = 3):
        # Minimum number of matching words required to anchor a seam at a content match;
        # below this we fall back to a midpoint cut.
        self.min_match_words = min_match_words

    # ─── helpers ───────────────────────────────────────────────────────────────────

    @staticmethod
    def _normalize_word(s: str) -> str:
        return _WORD_NORMALIZE_RE.sub("", s.lower()).strip()

    @staticmethod
    def _split_global_mapping(mapping: dict[str, str], n_chunks: int) -> list[dict[str, str]]:
        """Split {A1: Therapist, B2: ...} into n_chunks per-chunk {A: Therapist, ...} dicts."""
        per_chunk: list[dict[str, str]] = [{} for _ in range(n_chunks)]
        for label, role in mapping.items():
            if not label or not label[-1].isdigit():
                continue
            idx = int(label[-1]) - 1
            if 0 <= idx < n_chunks:
                per_chunk[idx][label[:-1]] = role
        return per_chunk

    @staticmethod
    def _offset_chunk(transcript: dict, offset_ms: int, mapping: dict[str, str]) -> dict:
        """Return a chunk with timestamps offset to the original timeline and speakers rewritten."""
        out: dict = {"words": [], "utterances": []}
        for w in (transcript.get("words") or []):
            out["words"].append({
                "text": w["text"],
                "start": int(w["start"]) + offset_ms,
                "end": int(w["end"]) + offset_ms,
                "speaker": mapping.get(w.get("speaker"), w.get("speaker")),
                "confidence": w.get("confidence"),
            })
        for u in (transcript.get("utterances") or []):
            out["utterances"].append({
                "start": int(u["start"]) + offset_ms,
                "end": int(u["end"]) + offset_ms,
                "speaker": mapping.get(u.get("speaker"), u.get("speaker")),
                "text": u.get("text", ""),
            })
        return out

    def _find_seam(self, tail_words: list[dict], head_words: list[dict],
                   tail_utt_ends: set[int], head_utt_starts: set[int]) -> tuple[int, int]:
        """Find a seam between chunk k's tail and chunk k+1's head.

        Returns (tail_keep_n, head_drop_n):
          - keep the first `tail_keep_n` of tail_words.
          - drop the first `head_drop_n` of head_words.
        """
        tail_norm = [self._normalize_word(w.get("text", "")) for w in tail_words]
        head_norm = [self._normalize_word(w.get("text", "")) for w in head_words]
        sm = difflib.SequenceMatcher(a=tail_norm, b=head_norm, autojunk=False)
        blocks = sm.get_matching_blocks()
        best = max(blocks, key=lambda b: b.size)

        # No useful match → cut at midpoint between last tail word and first head word.
        if best.size < self.min_match_words:
            if tail_words and head_words:
                seam = (tail_words[-1]["end"] + head_words[0]["start"]) // 2
            else:
                seam = 0
            tail_keep = sum(1 for w in tail_words if w["end"] <= seam)
            head_drop = sum(1 for w in head_words if w["start"] < seam)
            return tail_keep, head_drop

        # Try positions inside the matching block, preferring an utterance boundary at the seam.
        best_p, best_score = best.size // 2, -1
        for p in range(best.size + 1):
            tail_keep = best.a + p
            head_drop = best.b + p
            tail_end = tail_words[tail_keep - 1]["end"] if tail_keep > 0 else None
            head_start = head_words[head_drop]["start"] if head_drop < len(head_words) else None
            is_utt_boundary = (tail_end in tail_utt_ends) or (head_start in head_utt_starts)
            # Prefer utterance-boundary seams; among those, prefer closer to block center.
            score = (1 if is_utt_boundary else 0) * 100 - abs(p - best.size // 2)
            if score > best_score:
                best_score = score
                best_p = p

        return best.a + best_p, best.b + best_p

    @staticmethod
    def _build_utterances_from_words(words: list[dict]) -> list[dict]:
        """Group consecutive same-speaker words into utterances."""
        if not words:
            return []
        utts = []
        cur_speaker = words[0].get("speaker")
        cur: list[dict] = []
        for w in words:
            if w.get("speaker") != cur_speaker and cur:
                utts.append({
                    "speaker": cur_speaker,
                    "start": cur[0]["start"],
                    "end": cur[-1]["end"],
                    "text": " ".join(x["text"] for x in cur),
                    "words": cur,
                })
                cur = []
                cur_speaker = w.get("speaker")
            cur.append(w)
        if cur:
            utts.append({
                "speaker": cur_speaker,
                "start": cur[0]["start"],
                "end": cur[-1]["end"],
                "text": " ".join(x["text"] for x in cur),
                "words": cur,
            })
        return utts

    # ─── public API ────────────────────────────────────────────────────────────────

    def reassemble(self, chunk_transcripts: list[dict], chunk_infos: list[ChunkInfo],
                   global_mapping: dict[str, str]) -> dict:
        """Merge per-chunk transcripts into one reassembled transcript dict."""
        n = len(chunk_transcripts)
        per_chunk_mappings = self._split_global_mapping(global_mapping, n)
        offset_chunks = [
            self._offset_chunk(tr, int(round(ci.start_s * 1000)), m)
            for tr, ci, m in zip(chunk_transcripts, chunk_infos, per_chunk_mappings)
        ]

        merged_words = list(offset_chunks[0]["words"])
        for i in range(n - 1):
            next_chunk = offset_chunks[i + 1]
            # The overlap region on the unified timeline:
            boundary_lo = int(round(chunk_infos[i + 1].start_s * 1000))
            boundary_hi = int(round(chunk_infos[i].end_s * 1000))

            tail_idx = next((j for j, w in enumerate(merged_words) if w["end"] >= boundary_lo),
                            len(merged_words))
            tail_words = merged_words[tail_idx:]
            head_words = [w for w in next_chunk["words"] if w["start"] <= boundary_hi]

            tail_utt_ends = {u["end"] for u in offset_chunks[i]["utterances"]
                             if u["end"] >= boundary_lo and u["start"] <= boundary_hi}
            head_utt_starts = {u["start"] for u in next_chunk["utterances"]
                               if u["start"] <= boundary_hi and u["end"] >= boundary_lo}

            tail_keep, head_drop = self._find_seam(tail_words, head_words,
                                                   tail_utt_ends, head_utt_starts)
            # Keep chunk i's words up to the seam, drop chunk i+1's words before the seam,
            # then append everything past the overlap region from chunk i+1.
            kept_head = head_words[head_drop:]
            merged_words = (
                merged_words[:tail_idx]
                + tail_words[:tail_keep]
                + kept_head
                + next_chunk["words"][len(head_words):]
            )

        return {
            "text": " ".join(w["text"] for w in merged_words),
            "words": merged_words,
            "utterances": self._build_utterances_from_words(merged_words),
            "audio_duration": chunk_transcripts[-1].get("audio_duration"),
            "language_code": chunk_transcripts[0].get("language_code"),
            "speech_model_used": chunk_transcripts[0].get("speech_model_used"),
        }
