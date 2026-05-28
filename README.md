# chunked-async-with-diarization

Chunked async transcription with cross-chunk speaker unification via AssemblyAI's HTTP API and LLM Gateway.

Splits an audio file into N overlapping chunks, transcribes them concurrently with diarization, then makes one LLM call to resolve speaker identity across chunks before stitching the chunks back into a single transcript. Cuts turnaround time roughly in half on typical multi-speaker recordings while preserving the speaker structure of an unchunked single-request transcription.

## How it works

```
audio file              chunks (n=3, 5s overlap)              diarized chunks
─────────       ffmpeg ────────────────────────  AAI POST   ─────────────────
                                                /v2/transcript
                                                (concurrent)

diarized chunks            global mapping           reassembled transcript
─────────────── LLM GW ──────────────────── stitch ──────────────────────
                                            words at
                                            overlap
                                            seams
```

1. **Chunking** — `ffmpeg silencedetect` finds silent regions, then chunks are cut at the silence closest to each `i/N` boundary so cuts never land mid-utterance. Adjacent chunks share `OVERLAP_S` seconds of audio at each seam (default 5s).
2. **Transcription** — each chunk is uploaded and transcribed concurrently with `speaker_labels=true`. No per-chunk speaker identification.
3. **Speaker unification** — all chunk utterances are concatenated with chunk-suffixed labels (`A` in chunk 1 → `A1`, `A` in chunk 2 → `A2`, etc.) and sent to LLM Gateway. The LLM returns a mapping that resolves which chunk-suffixed labels refer to the same physical person, and assigns each to a role from the configured vocabulary.
4. **Reassembly** — per-chunk speaker labels are rewritten using the global mapping, timestamps are offset to the original timeline, and adjacent chunks are stitched at their overlap by word-level alignment (`difflib.SequenceMatcher` finds the longest matching word block; the seam prefers an utterance boundary inside that block). Utterances are rebuilt from the stitched word stream.

## Setup

```bash
pip install -r requirements.txt
# requires: ffmpeg + ffprobe on PATH
export ASSEMBLYAI_API_KEY=your_api_key_here
```

Get an API key at <https://www.assemblyai.com/dashboard/api-keys>.

A starter `.env.example` is provided — copy it to `.env`, fill in your key, then `set -a; source .env; set +a` before running.

## Usage

```bash
python main.py audio.mp3
python main.py session1.mp3 session2.wav
python main.py https://example.com/recording.mp3
python main.py local.wav https://example.com/another.mp3   # mix freely

# control how many inputs run end-to-end in parallel (default: 250):
python main.py --max-concurrent 32 *.mp3
```

Inputs may be local file paths or HTTP(S) URLs in any combination. Each input is processed as its own independent pipeline; the script never combines audio from different inputs into one transcript. Multiple inputs run concurrently up to `--max-concurrent`. The script writes `<basename>_reassembled.json` to the current directory per input.

## Output

```jsonc
{
  "text": "Full reassembled transcript text...",
  "words":      [{ "text": "...", "start": 0, "end": 320, "speaker": "Therapist", "confidence": 0.94 }, ...],
  "utterances": [{ "speaker": "Therapist", "start": 0, "end": 4200, "text": "...", "words": [...] }, ...],
  "audio_duration": 2361,
  "language_code": "en",
  "speech_model_used": "universal-2",

  // Pipeline metadata:
  "transcript_ids":     ["...", "...", "..."],   // underlying chunk transcript IDs
  "turnaround_time_s":  16.42,                   // POST → completion (excludes upload)
  "token_cost_usd":     0.00098                  // LLM Gateway call cost
}
```

Stdout summary per input:

```
audio_reassembled.json
Script Time: 16.42 seconds || Token Cost: $0.000980
```

## Configuration

All knobs live as CAPITAL constants in [`config.py`](config.py):

| Constant | Default | Purpose |
|---|---|---|
| `N_CHUNKS` | `3` | Number of chunks per audio file |
| `OVERLAP_S` | `5.0` | Seconds of overlap between adjacent chunks |
| `SILENCE_WINDOW_S` | `30.0` | Width of the ffmpeg silence-detect scan window around each cut point |
| `SPEECH_MODEL` | `"universal-2"` | AAI speech model — set to `"universal-3-pro"` to use Universal-3 Pro instead |
| `LLM_MODEL` | `"gemini-2.5-flash-lite"` | LLMGW model used for unification |
| `ROLE_VOCAB` | `["Therapist", "Client 1", "Client 2", "Client 3"]` | Roles the LLM assigns to speakers |
| `LLM_SYSTEM_PROMPT` | (see file) | System message |
| `LLM_USER_PROMPT_TEMPLATE` | (see file) | User prompt template |
| `MAX_CONCURRENT_INPUTS` | `250` | Max audio inputs processed concurrently (also `--max-concurrent` flag) |
| `HTTP_MAX_RETRIES` | `3` | Retry attempts for transient (5xx/429) HTTP failures |
| `HTTP_MAX_CONNECTIONS` | `1500` | httpx connection pool size |

### Adapting to other domains

The default prompt is written for a session where one speaker leads (a "session leader" role) and others fill numbered follower roles. To adapt:

- **Customer support:** `ROLE_VOCAB = ["Agent", "Customer 1", "Customer 2"]`
- **Podcast:** `ROLE_VOCAB = ["Host", "Guest 1", "Guest 2", "Guest 3"]`
- **Interview:** `ROLE_VOCAB = ["Interviewer", "Interviewee"]`

The first entry is treated as the unique session-leader role; the prompt template references `{anchor_role}` when describing it. The remaining entries are filled in encounter order. No prompt changes are required for most cases — just swap the vocabulary.

If your audio doesn't have one obvious leader (e.g. a panel discussion among equals), edit `LLM_USER_PROMPT_TEMPLATE` to remove the anchor-role language.

## Production deployment

A few notes on running this at sustained high throughput:

- **Pre-signed URLs are strongly recommended** at any scale. If your audio already lives on cloud storage, pass URLs instead of local file paths — the script downloads once for chunking, then uploads the chunks. Uploading source files directly through this script is supported as a fallback but adds significant per-file wall-clock time.
- **`--max-concurrent` is the main knob.** Default is `250`, comfortably handling the ~70 files/minute peak with pre-signed URL inputs on a 16-core, 32 GB host. Lower it on smaller machines (rough rule: `RAM_GB * 8`). If you push high concurrency with **local-file** inputs, expect upload time to dominate.
- **ffmpeg silence detection only scans a 30s window** around each candidate cut point, not the whole file — chunking a 4-hour file does ~2s of CPU work instead of ~40s.
- **Transient errors retry automatically.** Uploads, transcribe POSTs, polling GETs, and the LLMGW call all retry up to 3 times with jittered exponential backoff on 5xx / 429 / connection errors.
- **httpx connection pool is sized for `MAX_CONCURRENT_INPUTS`.** Each in-flight input holds ~3 long-lived polling connections. If you raise `MAX_CONCURRENT_INPUTS` significantly, also raise `HTTP_MAX_CONNECTIONS` proportionally.
- **Each input uses its own temp directory** for chunks, cleaned up automatically on completion. Disk usage scales linearly with `MAX_CONCURRENT_INPUTS * audio_size / N_CHUNKS`.

## File structure

```
.
├── main.py              # CLI entrypoint; orchestrates the pipeline
├── chunker.py           # Chunker: ffmpeg silence detection + audio splitting
├── aai_client.py        # AssemblyAIClient: HTTP wrapper (upload, transcribe, LLMGW)
├── speaker_unifier.py   # SpeakerUnifier: builds the LLM prompt, returns global mapping
├── reassembler.py       # Reassembler: applies mapping, stitches chunks at overlaps
├── config.py            # Tunable constants + prompt strings
├── requirements.txt
└── README.md
```

Each module is self-contained and can be imported and reused independently if you want to plug part of the pipeline into another system (e.g. use just `Chunker` for chunking, or just `SpeakerUnifier` for an existing multi-transcript flow).

## Requirements

- Python 3.10+
- `ffmpeg` + `ffprobe` on PATH
- `httpx` (Python package — see `requirements.txt`)
- AssemblyAI API key with LLM Gateway access
