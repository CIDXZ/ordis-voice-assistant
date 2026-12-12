"""Cephalon soundboard: type a line, it plays into Discord VC in the trained voice.

Standalone from main.py - no LLM, no memory, pure TTS. Requires VB-CABLE
(vb-audio.com/Cable) installed; in Discord set Input Device to "CABLE Output".

Usage:
    python soundboard.py

    > hello squad, mission parameters uploaded          (current persona speaks)
    > @cy Ramsleds inbound. Buckle up.                  (one-off as Cy)
    > switch cy                                         (change default persona)
    > ordis is delighted to- *SMASH. IT. UP* -assist!   (glitch markers work)
    > mute                                              (toggle local echo off/on)
    > quit
"""
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")

import personas
import voice
from config import CYAN, DIM, BOLD, YELLOW, RESET
from launcher import ensure_tts_server

sys.stdout.reconfigure(line_buffering=True)


def main() -> None:
    print(f"{CYAN}{BOLD}Cephalon Soundboard{RESET}")
    print(f"{DIM}type to speak | @cy / @ordis one-off | switch <name> | mute | quit{RESET}\n")

    print(f"{DIM}(starting TTS server if needed...){RESET}")
    if not ensure_tts_server():
        print(f"{YELLOW}TTS server unavailable - fix that first, then rerun.{RESET}")
        return

    status = voice.toggle_soundboard()
    print(f"{DIM}({status}){RESET}")
    if "unavailable" in status:
        print(f"{DIM}(continuing with local speakers only){RESET}")
    print()

    current = personas.DEFAULT_PERSONA
    while True:
        try:
            line = input(f"{BOLD}{personas.get(current)['display']} says> {RESET}").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not line:
            continue
        low = line.lower()
        if low in ("quit", "exit"):
            return
        if low == "mute":
            import config
            config.SOUNDBOARD_LOCAL_ECHO = not config.SOUNDBOARD_LOCAL_ECHO
            print(f"{DIM}(local echo {'on' if config.SOUNDBOARD_LOCAL_ECHO else 'off'}){RESET}")
            continue
        if low.startswith("switch "):
            target = low.split(None, 1)[1].strip()
            if target in personas.PERSONAS:
                current = target
                print(f"{DIM}(voice: {personas.get(current)['display']}){RESET}")
            else:
                print(f"{DIM}(unknown persona '{target}'){RESET}")
            continue

        persona = personas.get(current)
        text = line
        if line.startswith("@"):
            head, _, rest = line[1:].partition(" ")
            if head.lower() in personas.PERSONAS and rest.strip():
                persona, text = personas.get(head.lower()), rest.strip()

        audio = voice.synth_line(text, persona)
        if audio is None:
            print(f"{YELLOW}(synth failed){RESET}")
            continue
        voice.play(audio)


if __name__ == "__main__":
    main()
