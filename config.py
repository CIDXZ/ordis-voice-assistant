"""Tuning knobs and paths for the Ordis assistant."""
from pathlib import Path

# LLM
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
LLM_MODEL = "openai/gpt-oss-120b"      # better instruction-following than llama-3.3-70b
LLM_REASONING_EFFORT = "low"           # gpt-oss is a reasoning model; keep it snappy
LLM_TEMPERATURE = 0.85                 # higher = quirkier, more glitchy lines
LLM_MAX_TOKENS = 512                   # gpt-oss counts hidden reasoning tokens against this

# Memory
HISTORY_TURNS = 12                     # last N user+assistant pairs included in context

# Duet mode (Ordis and Cy talking to each other)
DUET_TURNS = 6                         # default lines per duet (override: `duet 10 <topic>`)
WORKDIR = Path(__file__).parent
MEMORY_DB = WORKDIR / "memory.db"

# Voice input (Phase 2 - Whisper STT)
VOICE_INPUT_ENABLED = True
PUSH_TO_TALK_KEY = "ctrl"              # hold this key to record (use "right ctrl" if regular ctrl conflicts)
WHISPER_MODEL = "base"                 # tiny/base/small/medium/large-v3
WHISPER_DEVICE = "cpu"                 # "cpu" or "cuda"; cpu fine for base/tiny
WHISPER_COMPUTE = "int8"               # "int8" (cpu) or "float16" (cuda)
SAMPLE_RATE = 16000                    # Whisper expects 16kHz mono
MIN_RECORDING_SECONDS = 0.3            # ignore accidental hotkey taps

# Voice output (Phase 3 - GPT-SoVITS TTS via local Gradio server)
VOICE_OUTPUT_ENABLED = True
TTS_GRADIO_URL = "http://127.0.0.1:9872"   # GPT-SoVITS default; change if you set a different port
# Auto-start the inference server when main.py runs (launcher.py).
# TTS_SERVER_DIR must point at the extracted GPT-SoVITS portable folder
# (the one containing runtime\python.exe and GPT_SoVITS\inference_webui.py).
TTS_AUTOLAUNCH = True
TTS_SERVER_DIR = str(WORKDIR / "GPT-SoVITS-v3lora-20250228" / "GPT-SoVITS-v3lora-20250228")
TTS_LAUNCH_TIMEOUT = 180                   # seconds to wait for the server (first boot is slow)
# Per-persona weight paths + reference clips now live in personas.py.
# (Weight paths there must be resolvable BY THE GPT-SoVITS PROCESS, i.e.
# relative to its own folder; reference wavs are absolute local paths.)
TTS_LANGUAGE = "English"
# Inference knobs - bumped from Niranj's defaults for slightly more dynamic prosody
TTS_TOP_K = 20
TTS_TOP_P = 1.0
TTS_TEMPERATURE = 0.9
TTS_SPEED = 1.0
# Replacements applied to the LLM reply text BEFORE sending to TTS.
# G2P mispronounces some Warframe-specific words; respellings nudge the right phonemes.
# Global fixes apply to every voice; per-voice overrides live in the persona's
# tts profile under "pronunciation" (e.g. Cy's model never saw the word "Ordis").
# NOTE: "Ordis" is deliberately NOT respelled globally - the ordis_v2 model
# trained on hundreds of clips of Ordis saying his own name.
PRONUNCIATION_FIXES = {
    r"\bCy\b": "Sigh",         # G2P garbles the bare "Cy"; "Sigh" = correct phonemes
    r"\bTenno\b": "Teno",      # avoid Japanese "tennō" (ten-NOH) reading
    r"\bTennos\b": "Tenos",
    r"\bTenno's\b": "Teno's",
}

# Soundboard (route voice into Discord VC via a virtual audio cable)
# Install VB-CABLE (vb-audio.com/Cable), then in Discord set Input Device to
# "CABLE Output". Toggle with the `soundboard` command in the chat.
SOUNDBOARD_DEVICE = "CABLE Input"      # substring match against output device names
SOUNDBOARD_LOCAL_ECHO = True           # also play on your speakers so you hear it

# Terminal
GREEN = "\033[92m"
YELLOW = "\033[93m"
CYAN = "\033[96m"
DIM = "\033[2m"
BOLD = "\033[1m"
RESET = "\033[0m"
