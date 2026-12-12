# Ordis Voice Assistant

A personal voice assistant in the character of Cephalon Ordis from Warframe, with a second persona, Cy. You hold a key
and talk, it answers in character and speaks back in a voice model I fine-tuned. The two personas can also argue with
each other in duet mode, or join a Discord voice channel as bots.

Everything runs on free tools: Groq for the language model, faster-whisper for speech to text, GPT-SoVITS for text to
speech and SQLite for memory. Built with Claude Code as my coding assistant.

## How it works

| File | Job |
|---|---|
| `main.py` | Entry point: text and voice chat, `@persona` routing, persona switching and duet mode |
| `personas.py` | Registry of characters: system prompt, voice weights and reference clips per persona |
| `brain.py` | Groq call with the active persona's prompt and recent history |
| `memory.py` | SQLite conversation history, tagged by speaker |
| `ears.py` | Push-to-talk recording and Whisper transcription |
| `voice.py` | GPT-SoVITS synthesis, switching weights automatically between voices |
| `launcher.py` | Boots the local GPT-SoVITS server if it isn't already running |
| `discord_bots.py` | Both personas as Discord voice-channel bots, locked to their owner |
| `soundboard.py` | Routes the voices into Discord through a virtual audio cable |

A few details I like:

- **Adding a character is one dictionary entry** in `personas.py` plus a reference clip. Nothing else in the code knows
  which characters exist.
- **The glitch.** Ordis has a corrupted memory and now and then breaks into a short angry outburst mid-sentence. The
  model marks the outburst, and `voice.py` voices that part with a separate, distorted reference clip.
- **Pronunciation fixes.** The text-to-phoneme step mangles some game words ("Tenno", "Cy"), so the reply is respelled
  before synthesis, globally or per voice.
- **Duet mode.** `duet 10 <topic>` has Ordis and Cy discuss a topic with each other for ten lines.

## The voices

Both voices are GPT-SoVITS fine-tunes I trained: Ordis on 358 lines (about 49 minutes) and Cy on 450 lines (about 36
minutes), each with exact transcripts. My Ordis model replaced a community model after beating it in an A/B test.

**The voice weights, reference clips and training audio are not included.** The voices belong to the game's studio and
voice actors, so the repo has the code only.

## Commands

- Type to chat, or hold the push-to-talk key to speak
- `@cy <message>` or `@ordis <message>` sends one message to the other persona
- `switch cy` or `switch ordis` changes who you're talking to
- `duet <topic>` or `duet 10 <topic>` starts a conversation between the two
- `forget` wipes memory, and `quit` exits

## License

All rights reserved. You're welcome to read the code; please don't copy or reuse it. See [LICENSE](LICENSE).
