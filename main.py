"""CLI entrypoint.

Usage:
    export ASSEMBLYAI_API_KEY=your_key_here
    python main.py file1.mp3 file2.wav https://example.com/audio.mp3

For each input, the pipeline:
  1. Chunks the audio (Chunker) into N pieces with overlap at silence boundaries.
  2. Uploads chunks concurrently and transcribes them concurrently (AssemblyAIClient).
  3. Sends all diarized chunks through one LLM Gateway call to resolve speakers across
     chunks (SpeakerUnifier).
  4. Reassembles the chunks into a single transcript on the original timeline
     (Reassembler), then writes `<basename>_reassembled.json`.

Turnaround time is measured from the first POST /v2/transcript through the end of
reassembly, matching the standard async-API TAT definition (excludes upload time).
"""

import argparse
import asyncio
import json
import os
import sys
import tempfile
import time
from pathlib import Path

from aai_client import AssemblyAIClient
from chunker import Chunker
from config import INPUT_COST_PER_M, MAX_CONCURRENT_INPUTS, OUTPUT_COST_PER_M
from progress import ProgressLogger
from reassembler import Reassembler
from speaker_unifier import SpeakerUnifier


def _is_url(s: str) -> bool:
    return s.startswith("http://") or s.startswith("https://")


async def _transcribe_chunk_with_timing(
    client: AssemblyAIClient, chunk_url: str, chunk_idx: int, log: ProgressLogger,
) -> tuple[dict, float]:
    """Wrap client.transcribe so we can log per-chunk completion time."""
    t0 = time.perf_counter()
    log.log(f"chunk {chunk_idx}: POST /v2/transcript submitted; polling for completion")
    transcript = await client.transcribe(chunk_url)
    elapsed = time.perf_counter() - t0
    log.log(f"chunk {chunk_idx}: completed in {elapsed:.2f}s (transcript_id={transcript.get('id')})")
    return transcript, elapsed


async def process_input(
    client: AssemblyAIClient,
    chunker: Chunker,
    unifier: SpeakerUnifier,
    reassembler: Reassembler,
    audio_input: str,
) -> tuple[str, float, float]:
    """Run the full pipeline on one input. Returns (output_path, tat_s, token_cost_usd)."""
    label = Path(audio_input).stem or "input"
    log = ProgressLogger(label)

    with tempfile.TemporaryDirectory(prefix="aai_chunks_") as workdir:
        workdir_path = Path(workdir)

        # Resolve to a local file. For URL inputs we download first because ffmpeg needs
        # a local file to chunk. NOTE: passing a pre-signed URL to AAI's /v2/transcript
        # endpoint is faster than uploading via /v2/upload — but to chunk a URL input
        # locally we still have to download it first, which negates the win. If your
        # audio already lives at a pre-signed URL, the fastest path is to pass that URL
        # directly to /v2/transcript without going through this script.
        if _is_url(audio_input):
            log.log(f"input is a URL; downloading to local temp dir for chunking")
            local_audio = workdir_path / f"input{Path(audio_input).suffix or '.mp3'}"
            t_dl = time.perf_counter()
            await client.download(audio_input, local_audio)
            log.log(f"download complete ({time.perf_counter() - t_dl:.2f}s)")
        else:
            local_audio = Path(audio_input)
            if not local_audio.exists():
                raise FileNotFoundError(f"audio input not found: {audio_input}")

        # Chunk locally.
        log.log(f"chunking audio with ffmpeg (n_chunks={chunker.n_chunks}, overlap={chunker.overlap_s}s)")
        t_chunk = time.perf_counter()
        chunks = chunker.chunk(local_audio, workdir_path)
        log.log(f"chunking complete ({time.perf_counter() - t_chunk:.2f}s); "
                f"chunk durations: {[round(c.duration_s, 1) for c in chunks]}s")

        # Upload chunks concurrently.
        log.log(f"uploading {len(chunks)} chunks to AAI concurrently")
        t_upload = time.perf_counter()
        chunk_urls = await asyncio.gather(*(client.upload(c.path) for c in chunks))
        log.log(f"chunk uploads complete ({time.perf_counter() - t_upload:.2f}s)")

        # Start the TAT timer right before the first POST /v2/transcript (matches the
        # standard async TAT definition: from submit through completion of post-processing).
        log.log("starting TAT timer: firing transcribe requests concurrently")
        t0 = time.perf_counter()
        results = await asyncio.gather(*(
            _transcribe_chunk_with_timing(client, u, i, log)
            for i, u in enumerate(chunk_urls)
        ))
        chunk_transcripts = [r[0] for r in results]
        per_chunk_tats = [r[1] for r in results]
        log.log(
            f"all {len(chunk_transcripts)} chunks transcribed: "
            f"min={min(per_chunk_tats):.2f}s mean={sum(per_chunk_tats)/len(per_chunk_tats):.2f}s "
            f"max={max(per_chunk_tats):.2f}s"
        )

        log.log("sending diarized chunks to LLM Gateway for cross-chunk speaker unification")
        t_llm = time.perf_counter()
        mapping, usage = await unifier.unify(client, chunk_transcripts)
        log.log(f"LLM Gateway returned mapping ({time.perf_counter() - t_llm:.2f}s, "
                f"{len(mapping)} labels mapped)")

        log.log("reassembling chunks into single transcript")
        t_reassemble = time.perf_counter()
        result = reassembler.reassemble(chunk_transcripts, chunks, mapping)
        log.log(f"reassembly complete ({time.perf_counter() - t_reassemble:.2f}s)")

        tat_s = time.perf_counter() - t0

        input_tokens = int(usage.get("input_tokens") or 0)
        output_tokens = int(usage.get("output_tokens") or 0)
        token_cost = (
            input_tokens * INPUT_COST_PER_M / 1_000_000
            + output_tokens * OUTPUT_COST_PER_M / 1_000_000
        )

        result["transcript_ids"] = [tr.get("id") for tr in chunk_transcripts]
        result["turnaround_time_s"] = round(tat_s, 3)
        result["token_cost_usd"] = round(token_cost, 6)

        out_path = Path.cwd() / f"{label}_reassembled.json"
        out_path.write_text(json.dumps(result, indent=2))
        log.log(f"pipeline complete: TAT={tat_s:.2f}s, cost=${token_cost:.6f}, wrote {out_path.name}")
        return str(out_path), tat_s, token_cost


async def main() -> int:
    parser = argparse.ArgumentParser(
        description="Chunked async transcription with cross-chunk speaker unification."
    )
    parser.add_argument(
        "inputs", nargs="+",
        help="local audio file paths and/or HTTP(S) URLs (any mix)",
    )
    parser.add_argument(
        "--max-concurrent", type=int, default=MAX_CONCURRENT_INPUTS,
        help=(
            f"max audio inputs processed concurrently (default: {MAX_CONCURRENT_INPUTS}). "
            "Each input runs its N chunks in parallel internally, so total concurrent "
            "transcribes = max_concurrent * N_CHUNKS. Tune to your hardware: higher "
            "values use more memory and CPU, lower values queue inputs."
        ),
    )
    args = parser.parse_args()

    api_key = os.environ.get("ASSEMBLYAI_API_KEY", "").strip()
    if not api_key:
        sys.stderr.write("ERROR: ASSEMBLYAI_API_KEY environment variable is not set.\n")
        sys.stderr.write("Set it before running this script, e.g.:\n")
        sys.stderr.write("    export ASSEMBLYAI_API_KEY=your_api_key_here\n")
        sys.stderr.write("You can get an API key from https://www.assemblyai.com/dashboard/api-keys\n")
        return 1

    if args.max_concurrent < 1:
        sys.stderr.write("ERROR: --max-concurrent must be >= 1\n")
        return 1

    chunker = Chunker()
    unifier = SpeakerUnifier()
    reassembler = Reassembler()
    sem = asyncio.Semaphore(args.max_concurrent)

    async with AssemblyAIClient(api_key) as client:

        async def _run_one(audio_input: str):
            async with sem:
                return await process_input(client, chunker, unifier, reassembler, audio_input)

        results = await asyncio.gather(
            *(_run_one(x) for x in args.inputs),
            return_exceptions=True,
        )

    first = True
    for inp, res in zip(args.inputs, results):
        if not first:
            print()
        first = False
        if isinstance(res, Exception):
            print(f"ERROR processing {inp}: {res}")
            continue
        out_path, tat_s, token_cost = res
        print(Path(out_path).name)
        print(f"Script Time: {tat_s:.2f} seconds || Token Cost: ${token_cost:.6f}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
