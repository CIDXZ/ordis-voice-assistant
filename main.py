"""Ordis terminal client. Text input + push-to-talk voice + spoken replies.

Two personas live here now: Ordis and Cy (personas.py). Talk to the current
persona normally, address the other with @name, or run `duet <topic>` to
watch them talk to each other.

Replies stream sentence-by-sentence: as soon as the LLM finishes a sentence,
TTS starts generating that sentence's audio. The audio worker plays them in
order while the next sentences are still being generated.
"""
import queue
import re
import sys
import threading
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")

import brain
import memory
import personas
from config import (
    YELLOW, CYAN, DIM, BOLD, RESET,
    VOICE_INPUT_ENABLED, VOICE_OUTPUT_ENABLED, PUSH_TO_TALK_KEY,
    DUET_TURNS,
)

_CHUNK_BOUNDARY = re.compile(r'(?<=[.!?,;:…])\s+')  # sentence + clause boundaries
_MIN_CHUNK_LETTERS = 50  # bigger chunks so TTS comfortably out-paces playback (no audible gaps)

# Model output sometimes echoes its own speaker tag despite the prompt; strip it.
_SELF_TAG = re.compile(r"^\s*\[?(?:Ordis|Cy)\]?\s*[:\-]\s*", re.IGNORECASE)

# Normalize unicode punctuation the LLM emits: cmd renders it as garbage
# (cp1252) and the cephalon voices read dashes as "minus".
_PUNCT_MAP = str.maketrans({"—": "-", "–": "-", "‘": "'",
                            "’": "'", "“": '"', "”": '"',
                            "…": "...", " ": " ", " ": " ",
                            "⁠": ""})
# ...and sometimes tries to write the OTHER persona's next line. Cut it off there.
_CROSSTALK = re.compile(r"(?:\n|\s)\[?(?:Ordis|Cy)\]?\s*:", re.IGNORECASE)

_current_persona_key = personas.DEFAULT_PERSONA


def _next_flushable_sentence(buf: str) -> int | None:
    """Index after a punctuation boundary where the preceding chunk has >= min letters.
    Skips past short fragments (like 'Or dis...') until we have enough content to
    make a worthwhile TTS request. Splits on clause-ends (comma) too, not just
    sentence-ends, for faster time-to-first-audio.
    """
    pos = 0
    while True:
        m = _CHUNK_BOUNDARY.search(buf, pos)
        if not m:
            return None
        chunk = buf[:m.end()]
        # never split inside a *glitch* span - the pair must reach the TTS
        # router intact so it can voice it with the glitch profile
        if chunk.count("*") % 2 == 1:
            pos = m.end()
            continue
        if sum(1 for c in chunk if c.isalpha()) >= _MIN_CHUNK_LETTERS:
            return m.end()
        pos = m.end()

sys.stdout.reconfigure(line_buffering=True)


BANNER = f"""{CYAN}{BOLD}
   ___          _ _
  / _ \\ _ __ __| (_)___
 | | | | '__/ _` | / __|
 | |_| | | | (_| | \\__ \\
  \\___/|_|  \\__,_|_|___/
{RESET}{DIM}  Cephalon deck - Ordis + Cy
  type to chat | @cy / @ordis one-off | switch cy | duet <topic> | forget | quit{RESET}
"""


_print_lock = threading.Lock()  # so voice + text threads don't interleave


def _tts_worker(text_q: "queue.Queue", audio_q: "queue.Queue", persona: dict) -> None:
    """Pull text chunks, synthesize in the persona's voice(s), push audio to playback."""
    import voice
    while True:
        item = text_q.get()
        if item is None:
            audio_q.put(None)
            return
        audio = voice.synth_line(item, persona)
        if audio is not None:
            audio_q.put(audio)


def _audio_worker(audio_q: "queue.Queue") -> None:
    """Play audio chunks in order. Stops on None sentinel."""
    import voice
    while True:
        item = audio_q.get()
        if item is None:
            return
        voice.play(item)


def _history_for(persona: dict) -> list[dict]:
    """Shared memory -> this persona's point of view.

    Its own past lines become assistant turns (tag stripped); the other
    cephalon's lines stay tagged but arrive as user turns, so the model treats
    them as incoming dialogue rather than things it said itself.
    """
    tag = f"[{persona['display']}]"
    out = []
    for m in memory.recent_history():
        if m["role"] != "assistant":
            out.append(m)
        elif m["content"].startswith(tag):
            out.append({"role": "assistant", "content": m["content"][len(tag):].strip()})
        else:
            out.append({"role": "user", "content": m["content"]})
    return out


def _stream_reply(persona: dict, duet: bool = False) -> str:
    """Stream one LLM reply for `persona`, speaking it in their voice.

    In duet mode the persona's duet addendum is appended to its system prompt:
    same character, but addressing the other cephalon instead of the user.

    Three-stage pipeline so each stage runs independently:
    LLM consumer (this thread) -> text_q -> TTS worker -> audio_q -> audio worker.
    Returns the full reply text (untagged)."""
    system_prompt = persona["system_prompt"]
    if duet:
        system_prompt += persona.get("duet_prompt", "")
    # The model loves glitching every turn no matter what the base prompt says.
    # Enforce spacing in code: if this persona's previous reply glitched,
    # explicitly forbid one now.
    tag = f"[{persona['display']}]"
    for m in reversed(memory.recent_history()):
        if m["role"] == "assistant" and m["content"].startswith(tag):
            if "*" in m["content"]:
                system_prompt += ("\n\nIMPORTANT: Your previous reply contained a "
                                  "glitch outburst. This reply must contain NO glitch "
                                  "and no asterisks. Speak plainly.")
            break
    text_q: "queue.Queue | None" = None
    tts_thread: "threading.Thread | None" = None
    audio_thread: "threading.Thread | None" = None
    if VOICE_OUTPUT_ENABLED and personas.voice_available(persona):
        text_q = queue.Queue()
        audio_q = queue.Queue()
        tts_thread = threading.Thread(target=_tts_worker,
                                      args=(text_q, audio_q, persona), daemon=True)
        audio_thread = threading.Thread(target=_audio_worker, args=(audio_q,), daemon=True)
        tts_thread.start()
        audio_thread.start()

    def submit(sentence: str) -> None:
        sentence = sentence.strip()
        if sentence and text_q is not None:
            text_q.put(sentence)

    full_reply = ""
    sentence_buf = ""
    tag_checked = False
    try:
        with _print_lock:
            print(f"{persona['color']}{persona['display']}>{RESET} ", end="", flush=True)
        for token in brain.chat_stream(_history_for(persona), system_prompt):
            token = token.translate(_PUNCT_MAP)
            if not tag_checked:
                # buffer until we can strip a leading self-tag like "[Cy]: "
                sentence_buf += token
                if len(sentence_buf) > 12 or "\n" in sentence_buf:
                    sentence_buf = _SELF_TAG.sub("", sentence_buf)
                    full_reply = sentence_buf
                    print(sentence_buf, end="", flush=True)
                    tag_checked = True
                continue
            candidate = full_reply + token
            ct = _CROSSTALK.search(candidate)
            if ct:
                # model started writing the other persona's line - keep only
                # what came before the tag and stop consuming the stream
                keep = candidate[:ct.start()]
                new_part = keep[len(full_reply):]
                if new_part:
                    print(new_part, end="", flush=True)
                sentence_buf += new_part
                full_reply = keep
                break
            full_reply = candidate
            sentence_buf += token
            print(token, end="", flush=True)
            while True:
                end = _next_flushable_sentence(sentence_buf)
                if end is None:
                    break
                done, sentence_buf = sentence_buf[:end], sentence_buf[end:]
                submit(done)
        if not tag_checked:  # very short reply, never crossed the buffer threshold
            sentence_buf = _SELF_TAG.sub("", sentence_buf)
            full_reply = sentence_buf
            print(sentence_buf, end="", flush=True)
        if sentence_buf.strip():
            submit(sentence_buf)
        print()
    except Exception as e:
        with _print_lock:
            print(f"\n{DIM}(error: {e}){RESET}")
    finally:
        # signal end of stream and wait for both workers to drain
        if text_q is not None:
            text_q.put(None)
        if tts_thread is not None:
            tts_thread.join()
        if audio_thread is not None:
            audio_thread.join()

    return full_reply.strip()


def _handle_turn(user_text: str, source: str, persona_key: str | None = None) -> None:
    persona = personas.get(persona_key or _current_persona_key)
    if source == "voice":
        with _print_lock:
            print(f"\n{BOLD}you (voice)>{RESET} {user_text}")
    memory.append("user", user_text)
    reply = _stream_reply(persona)
    if reply:
        memory.append("assistant", f"[{persona['display']}] {reply}")


def _run_duet(topic: str, turns: int = DUET_TURNS) -> None:
    """Ordis and Cy talk to each other. Ctrl+C stops the duet, not the app."""
    print(f"{DIM}(duet: {turns} lines, Ctrl+C to cut them off){RESET}")
    memory.append("user", f"Ordis, Cy — talk to each other about this: {topic}")
    order = ("ordis", "cy")
    try:
        for i in range(turns):
            persona = personas.get(order[i % 2])
            reply = _stream_reply(persona, duet=True)
            if not reply:
                break
            memory.append("assistant", f"[{persona['display']}] {reply}")
    except KeyboardInterrupt:
        print(f"\n{DIM}(duet interrupted){RESET}")


def _start_voice_input() -> None:
    """Wire up push-to-talk: hold key to record, release to transcribe + send."""
    try:
        import keyboard
        from ears import Recorder
    except Exception as e:
        print(f"{YELLOW}(voice input disabled: {e}){RESET}")
        return

    print(f"{DIM}(voice input: hold {PUSH_TO_TALK_KEY.upper()} to talk){RESET}")
    recorder = Recorder()

    def _on_release(_event) -> None:
        text = recorder.stop()
        if not text:
            return
        threading.Thread(target=_handle_turn, args=(text, "voice"), daemon=True).start()

    keyboard.on_press_key(PUSH_TO_TALK_KEY, lambda _e: recorder.start(), suppress=False)
    keyboard.on_release_key(PUSH_TO_TALK_KEY, _on_release, suppress=False)


def _dispatch(user: str) -> None:
    """Route a typed line: commands, @persona one-offs, duet, or normal chat."""
    global _current_persona_key
    lower = user.lower()

    if lower.startswith("switch "):
        target = lower.split(None, 1)[1].strip()
        if target in personas.PERSONAS:
            _current_persona_key = target
            p = personas.get(target)
            print(f"{DIM}(now talking to {p['display']}){RESET}")
        else:
            print(f"{DIM}(unknown persona '{target}' — options: "
                  f"{', '.join(personas.PERSONAS)}){RESET}")
        return

    if lower.startswith("duet"):
        rest = user[4:].strip()
        turns = DUET_TURNS
        m = re.match(r"^(\d+)\s+(.*)$", rest)
        if m:
            turns, rest = min(int(m.group(1)), 20), m.group(2)
        if not rest:
            print(f"{DIM}(usage: duet [turns] <topic>){RESET}")
            return
        _run_duet(rest, turns)
        return

    m = re.match(r"^@(\w+)\s+(.*)$", user, re.DOTALL)
    if m:
        target, text = m.group(1).lower(), m.group(2)
        if target in personas.PERSONAS:
            _handle_turn(text, "text", persona_key=target)
        else:
            print(f"{DIM}(unknown persona '@{target}'){RESET}")
        return

    _handle_turn(user, "text")


def main() -> None:
    print(BANNER)
    if VOICE_INPUT_ENABLED:
        _start_voice_input()
    if VOICE_OUTPUT_ENABLED:
        # Boot GPT-SoVITS in the background if it isn't running yet; text chat
        # works immediately and voice kicks in once the server is up.
        from launcher import ensure_tts_server
        threading.Thread(target=ensure_tts_server, daemon=True,
                         name="tts-autolaunch").start()
        if not personas.voice_available(personas.get("cy")):
            print(f"{DIM}(Cy is text-only: his reference clip "
                  f"cy_voice/cand_targets.wav is missing){RESET}")
    print()

    while True:
        try:
            user = input(f"{BOLD}you> {RESET}").strip()
        except (EOFError, KeyboardInterrupt):
            print(f"\n{CYAN}Ordis: Until next time, Operator.{RESET}")
            return

        if not user:
            continue
        if user.lower() in ("quit", "exit"):
            print(f"{CYAN}Ordis: Until next time, Operator.{RESET}")
            return
        if user.lower() == "forget":
            from config import MEMORY_DB
            MEMORY_DB.unlink(missing_ok=True)
            print(f"{DIM}(memory wiped){RESET}")
            continue

        _dispatch(user)


if __name__ == "__main__":
    main()
