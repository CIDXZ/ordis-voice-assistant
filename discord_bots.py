"""Ordis + Cy as Discord voice-channel bots, owner-locked.

Each persona runs as its own bot account (two tokens), so they appear as two
named participants in the VC. Both bots:
  - only obey the owner (DISCORD_OWNER_ID in .env)
  - auto-join whatever voice channel the owner is in, follow moves, and
    leave when the owner leaves
  - speak lines typed into the local REPL (no LLM, pure TTS - the trained
    voices, including Ordis *GLITCH* routing)

Setup (once per bot, at discord.com/developers/applications):
  1. New Application -> Bot -> Reset Token -> copy into .env
  2. Invite with: https://discord.com/oauth2/authorize?client_id=<APP_ID>&scope=bot&permissions=3145728
     (3145728 = Connect + Speak)
.env keys: DISCORD_OWNER_ID, DISCORD_ORDIS_TOKEN, DISCORD_CY_TOKEN
(either token may be omitted - that bot just won't run)

Run:  python discord_bots.py
REPL: type to speak as Ordis | @cy <line> / @ordis <line> | switch cy | quit
"""
import asyncio
import logging
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")

import discord
import soundfile as sf

# Full discord.py logs to file - voice handshake failures (4006 etc.) show here
_log_handler = logging.FileHandler(
    Path(__file__).parent / "discord_bots.log", encoding="utf-8", mode="w")
_log_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
logging.basicConfig(level=logging.INFO, handlers=[_log_handler])

import personas
import voice as tts
from config import CYAN, DIM, BOLD, YELLOW, GREEN, RESET
from launcher import ensure_tts_server

sys.stdout.reconfigure(line_buffering=True)

OWNER_ID = int(os.environ.get("DISCORD_OWNER_ID", "0"))


class CephalonBot(discord.Client):
    """One persona's presence in Discord. Follows the owner between VCs."""

    def __init__(self, persona_key: str):
        intents = discord.Intents.none()
        intents.guilds = True
        intents.voice_states = True
        super().__init__(intents=intents)
        self.persona = personas.get(persona_key)
        self._connect_lock = asyncio.Lock()
        self._last_fail = 0.0  # monotonic ts of last failed connect

    # -- lifecycle --
    async def on_ready(self):
        print(f"{GREEN}[{self.persona['display']}] online as {self.user}{RESET}")
        # If the owner is already sitting in a VC, join right away.
        for guild in self.guilds:
            for channel in guild.voice_channels:
                if any(m.id == OWNER_ID for m in channel.members):
                    await self._join(channel)
                    return

    async def on_voice_state_update(self, member, before, after):
        if member.id != OWNER_ID:
            return
        if after.channel is not None:
            await self._join(after.channel)
        elif before.channel is not None:
            await self._leave()

    async def _join(self, channel):
        async with self._connect_lock:
            # cooldown: a failed voice handshake must not spin into a join/leave loop
            if time.monotonic() - self._last_fail < 15:
                return
            vc = channel.guild.voice_client
            if vc is not None and vc.is_connected() and vc.channel == channel:
                return  # already there (mute/deafen events land here too)
            try:
                if vc is not None and not vc.is_connected():
                    # zombie client from a failed handshake - clear it first
                    await vc.disconnect(force=True)
                    vc = None
                if vc is None:
                    await channel.connect(self_deaf=True, timeout=20)
                    print(f"{DIM}[{self.persona['display']}] joined #{channel.name}{RESET}")
                elif vc.channel != channel:
                    await vc.move_to(channel)
                    print(f"{DIM}[{self.persona['display']}] moved to #{channel.name}{RESET}")
            except Exception as e:
                self._last_fail = time.monotonic()
                print(f"{YELLOW}[{self.persona['display']}] join failed: "
                      f"{type(e).__name__}: {e} (cooling down 15s; "
                      f"details in discord_bots.log){RESET}")

    async def _leave(self):
        for vc in list(self.voice_clients):
            try:
                await vc.disconnect(force=True)
            except Exception:
                pass
        print(f"{DIM}[{self.persona['display']}] left (owner left){RESET}")

    # -- speaking --
    async def speak_file(self, wav_path: str):
        vc = self.voice_clients[0] if self.voice_clients else None
        if vc is None or not vc.is_connected():
            print(f"{YELLOW}[{self.persona['display']}] not in a VC - join one first{RESET}")
            return
        while vc.is_playing():
            await asyncio.sleep(0.1)
        done = asyncio.Event()
        loop = asyncio.get_running_loop()
        vc.play(discord.FFmpegPCMAudio(wav_path),
                after=lambda _e: loop.call_soon_threadsafe(done.set))
        await done.wait()
        try:
            os.unlink(wav_path)
        except OSError:
            pass


def _repl(bots: dict, loop: asyncio.AbstractEventLoop):
    """Blocking stdin loop in its own thread. Synth here, playback on the bot loop."""
    current = personas.DEFAULT_PERSONA
    print(f"\n{CYAN}{BOLD}Cephalon VC deck{RESET}")
    print(f"{DIM}type to speak | @cy / @ordis one-off | switch <name> | quit{RESET}\n")
    while True:
        try:
            line = input(f"{BOLD}{personas.get(current)['display']} says> {RESET}").strip()
        except EOFError:
            return  # stdin closed (piped/headless) - leave the bots running
        except KeyboardInterrupt:
            line = "quit"
        if not line:
            continue
        low = line.lower()
        if low in ("quit", "exit"):
            for bot in bots.values():
                asyncio.run_coroutine_threadsafe(bot.close(), loop)
            return
        if low.startswith("switch "):
            target = low.split(None, 1)[1].strip()
            if target in bots:
                current = target
                print(f"{DIM}(speaking as {personas.get(current)['display']}){RESET}")
            else:
                print(f"{DIM}(no bot for '{target}' - options: {', '.join(bots)}){RESET}")
            continue

        key, text = current, line
        if line.startswith("@"):
            head, _, rest = line[1:].partition(" ")
            if head.lower() in bots and rest.strip():
                key, text = head.lower(), rest.strip()

        persona = personas.get(key)
        audio = tts.synth_line(text, persona)
        if audio is None:
            print(f"{YELLOW}(synth failed - TTS server down?){RESET}")
            continue
        data, sr = audio
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        sf.write(tmp.name, data, sr)
        tmp.close()
        asyncio.run_coroutine_threadsafe(bots[key].speak_file(tmp.name), loop)


async def main():
    if not OWNER_ID:
        print(f"{YELLOW}DISCORD_OWNER_ID not set in .env - add your Discord user ID "
              f"(Settings > Advanced > Developer Mode, then right-click yourself > Copy User ID){RESET}")
        return

    tokens = {
        "ordis": os.environ.get("DISCORD_ORDIS_TOKEN", ""),
        "cy": os.environ.get("DISCORD_CY_TOKEN", ""),
    }
    tokens = {k: v for k, v in tokens.items() if v}
    if not tokens:
        print(f"{YELLOW}No bot tokens in .env - set DISCORD_ORDIS_TOKEN and/or "
              f"DISCORD_CY_TOKEN (see header of this file for setup){RESET}")
        return

    # Boot GPT-SoVITS in the background (same as main.py): bots connect to
    # Discord immediately, voice lines work once the server is up. A line
    # typed too early just prints "synth failed" - retry a moment later.
    threading.Thread(target=ensure_tts_server, daemon=True,
                     name="tts-autolaunch").start()

    bots = {key: CephalonBot(key) for key in tokens}
    loop = asyncio.get_running_loop()
    if sys.stdin.isatty():
        threading.Thread(target=_repl, args=(bots, loop), daemon=True).start()
    else:
        print(f"{DIM}(no terminal - running follow-only, no REPL){RESET}")
    await asyncio.gather(*(bot.start(tok) for key, tok in tokens.items()
                           for bot in [bots[key]]))


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
