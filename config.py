"""Tunable constants for the chunked transcription pipeline.

Edit these to adapt the workflow to different audio domains (call center, podcast,
interviews, etc.). The defaults are tuned for ~30-60 minute multi-speaker conversations
where one speaker leads the session.
"""

# ─── Chunking ──────────────────────────────────────────────────────────────────────────

N_CHUNKS = 3                       # how many chunks to split each audio into
OVERLAP_S = 5.0                    # seconds of overlap between adjacent chunks
SILENCE_NOISE_DB = "-25dB"         # ffmpeg silencedetect noise threshold
SILENCE_MIN_DUR_S = 0.5            # ffmpeg silencedetect minimum silence duration
# Instead of running silencedetect over the entire file (slow for multi-hour audio), only
# scan a window of this width centered on each candidate cut point. Long enough to almost
# always contain a usable silence, short enough to keep CPU work bounded.
SILENCE_WINDOW_S = 30.0


# ─── AssemblyAI transcription ──────────────────────────────────────────────────────────

AAI_BASE = "https://api.assemblyai.com"
SPEECH_MODEL = "universal-2"       # universal-2 or universal-3-pro
POLL_INTERVAL_S = 1.0              # how often to poll transcript status

# Retry/backoff for transient upload + transcribe failures (5xx, 429).
HTTP_MAX_RETRIES = 3
HTTP_BACKOFF_BASE_S = 2.0          # delay = HTTP_BACKOFF_BASE_S * (2 ** attempt) + jitter


# ─── Batch concurrency ─────────────────────────────────────────────────────────────────

# Max audio inputs processed concurrently. Each input runs its own N chunks in parallel
# internally, so total concurrent transcribes ≈ MAX_CONCURRENT_INPUTS * N_CHUNKS.
#
# Default is sized for high-throughput production use (e.g. ~70 recordings/minute with
# mostly ~1-hour audio and occasional ~4-hour outliers) when inputs are pre-signed URLs
# (no per-file upload step). With windowed ffmpeg silence-detection (built in) the
# per-input resource footprint is small enough that 250 in-flight is comfortable on a
# 16-core, 32 GB host. Override via --max-concurrent on the CLI.
MAX_CONCURRENT_INPUTS = 250

# httpx connection pool. Sized so the pool is never the bottleneck at the default
# MAX_CONCURRENT_INPUTS level: each in-flight input holds ~3 long-lived polling GETs plus
# transient connections, so we provision well above MAX_CONCURRENT_INPUTS * 4.
HTTP_MAX_CONNECTIONS = 1500
HTTP_MAX_KEEPALIVE_CONNECTIONS = 300

# Cap on concurrent chunk uploads. Only applies to the local-file path (pre-signed URL
# inputs skip upload entirely). Each upload reads the full chunk file into memory before
# POSTing — capping concurrent uploads bounds peak RAM. With a worst-case 150 MB chunk
# (4-hour wav), 32 concurrent uploads = ~5 GB peak RAM, safe on any modern machine. Lower
# this on very small machines or when handling large WAV files; raise it if you have
# plenty of RAM and want to push more parallel uploads on a fast uplink.
MAX_CONCURRENT_UPLOADS = 32


# ─── LLM Gateway speaker unification ───────────────────────────────────────────────────

LLMGW_BASE = "https://llm-gateway.assemblyai.com"
LLM_MODEL = "gemini-2.5-flash-lite"
LLM_TEMPERATURE = 0.1
LLM_MAX_TOKENS = 1024
INPUT_COST_PER_M = 0.10            # USD per 1M input tokens
OUTPUT_COST_PER_M = 0.40           # USD per 1M output tokens

# Role vocabulary the LLM will assign each speaker label to. The first entry is treated
# as the "anchor" role (one speaker per session); the rest are numbered followers.
# For other domains, swap these — e.g. ["Agent", "Customer 1", "Customer 2"],
# ["Host", "Guest 1", "Guest 2", "Guest 3"], ["Interviewer", "Interviewee"].
ROLE_VOCAB = ["Therapist", "Client 1", "Client 2", "Client 3"]

# System message — kept generic so it applies to any chunked diarized conversation.
LLM_SYSTEM_PROMPT = (
    "Analyze a diarized conversation transcript that was split into multiple chunks. "
    "Identify speakers and resolve which chunk-suffixed labels refer to the same person across chunks."
)

# User prompt template. Placeholders:
#   {role_vocab}        — JSON list of allowed role labels
#   {anchor_role}       — first entry of ROLE_VOCAB (the unique session-leader role)
#   {transcript_body}   — bracket-prefixed lines: "[A1] utterance text"
LLM_USER_PROMPT_TEMPLATE = """You are given a single conversation that was split into multiple audio chunks and transcribed separately. Each chunk was independently diarized, so within a chunk the speakers are labeled A, B, C, ... — but those letters mean NOTHING across chunks. The same physical person might be A in chunk 1, B in chunk 2, and A again in chunk 3, depending on the order the diarizer encountered them in that chunk.

To make the chunk source unambiguous, every speaker label below has been suffixed with its chunk index. So:
- A1 means "Speaker A as labeled in chunk 1"
- B1 means "Speaker B as labeled in chunk 1"
- A2 means "Speaker A as labeled in chunk 2" (which may or may not be the same person as A1)
- and so on.

Each line below is one utterance, prefixed by the speaker's chunk-suffixed label in square brackets.

Your job: read the entire conversation and decide which chunk-suffixed labels refer to the same physical person, then assign each one a role from this fixed vocabulary: {role_vocab}.

Rules:
1. Labels referring to the same physical person MUST receive the same role. For example, if you determine that A1, B2, and A3 are all the same speaker, they must all map to the same role.
2. There is exactly ONE "{anchor_role}" across the entire session. This is the speaker who leads the session — asks questions, paraphrases or reflects what others say, and controls the flow of conversation. Their chunk labels (potentially different letters in different chunks) all map to "{anchor_role}".
3. All other speakers fill the remaining roles, in order of their FIRST appearance across the entire conversation (chunk 1 first, then chunk 2, etc.).
4. Use signals from the conversation itself — names mentioned, speaking style, who is being addressed, conversational role — to determine identity across chunks. Voice/audio is not available to you; only the text.
5. If you cannot confidently identify a speaker label, omit it from the mapping.

Transcript:
{transcript_body}
"""
