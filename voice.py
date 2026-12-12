"""TTS via a locally-running GPT-SoVITS Gradio server, multi-voice.

Each persona (personas.py) carries a TTS profile: weight paths + reference
clip. The server holds one set of weights at a time, so we swap weights when
the speaking persona changes and skip the swap when it hasn't - back-to-back
lines from the same character cost nothing extra.

If the server isn't reachable, synth() degrades to a no-op + one warning so
text chat keeps working.
"""
import re
from pathlib import Path

import sounddevice as sd
import soundfile as sf
from gradio_client import Client, handle_file

import config
from config import (
    TTS_GRADIO_URL, TTS_LANGUAGE,
    TTS_TOP_K, TTS_TOP_P, TTS_TEMPERATURE, TTS_SPEED, PRONUNCIATION_FIXES,
    SOUNDBOARD_DEVICE,
    YELLOW, RESET,
)
from personas import PERSONAS, DEFAULT_PERSONA

# When set (device index), play() ALSO streams to this output device -
# point it at a virtual cable and Discord can use it as a microphone.
soundboard_device: int | None = None


def find_output_device(name_substring: str) -> int | None:
    """Return the index of the first output device whose name contains the substring."""
    for idx, dev in enumerate(sd.query_devices()):
        if dev["max_output_channels"] > 0 and \
                name_substring.lower() in dev["name"].lower():
            return idx
    return None


def toggle_soundboard() -> str:
    """Flip soundboard routing on/off. Returns a status message for the UI."""
    global soundboard_device
    if soundboard_device is not None:
        soundboard_device = None
        return "soundboard OFF - voice on speakers only"
    idx = find_output_device(SOUNDBOARD_DEVICE)
    if idx is None:
        return (f"soundboard unavailable: no output device matching "
                f"'{SOUNDBOARD_DEVICE}' - install VB-CABLE (vb-audio.com/Cable)")
    soundboard_device = idx
    dev_name = sd.query_devices(idx)["name"]
    return f"soundboard ON -> {dev_name} (set Discord input to 'CABLE Output')"


def _fix_pronunciation(text: str, profile: dict | None = None) -> str:
    """Apply global + per-voice regex respellings so G2P stresses match."""
    fixes = dict(PRONUNCIATION_FIXES)
    if profile:
        fixes.update(profile.get("pronunciation", {}))
    for pattern, replacement in fixes.items():
        text = re.sub(pattern, replacement, text)
    return text


def _clean_for_tts(text: str) -> str:
    """Strip markdown-ish markers so TTS doesn't pronounce them literally.

    *...* blocks are removed entirely (TTS would read glitchy ALL CAPS like
    *BURN THE FLESH* letter-by-letter; user already sees them in the printed
    reply). _..._ italics: markers dropped, content preserved. -- becomes a
    comma pause. Bare ALL-CAPS words >=3 chars are lowercased (shouting
    glitches outside asterisks would otherwise also be read as initials,
    while genuine acronyms like AI / ID stay intact).
    """
    text = re.sub(r"\*[^*]*\*", "", text)                       # *foo* -> (removed)
    text = re.sub(r"_([^_]+)_", r"\1", text)                    # _foo_ -> foo
    text = re.sub(r"\s*--+\s*", ", ", text)                     # -- -> , (pause)
    # cephalon voices read "-" as "minus": split compounds, drop the rest
    text = re.sub(r"(?<=\w)-(?=\w)", " ", text)                 # well-placed -> well placed
    text = re.sub(r"\s*-\s*", " ", text)                        # stray hyphens -> gone
    text = re.sub(r"\b[A-Z]{3,}\b",
                  lambda m: m.group().lower(), text)            # SHOUTING -> shouting
    text = re.sub(r"(?:\s*,\s*){2,}", ", ", text)               # ", , ," -> ", "
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)                # "  ." -> "."
    text = re.sub(r"\s+", " ", text).strip()
    return text


_client: Client | None = None
_loaded_tts_key: str | None = None
_warned = False


def _connect() -> Client | None:
    global _client, _warned
    if _client is not None:
        return _client
    try:
        _client = Client(TTS_GRADIO_URL, verbose=False)
        return _client
    except Exception as e:
        if not _warned:
            print(f"{YELLOW}(voice output unavailable: {e}; start GPT-SoVITS first - see README Phase 3){RESET}")
            _warned = True
        return None


def _ensure_weights(client: Client, profile: dict) -> None:
    """Swap server-side weights when the required weight files change.

    Keyed on the weight paths, not the profile name: a persona's normal and
    glitch profiles share weights and differ only by reference clip, so
    switching between them must not trigger a reload."""
    global _loaded_tts_key
    if _loaded_tts_key == (profile["sovits"], profile["gpt"]):
        return
    client.predict(
        sovits_path=profile["sovits"],
        prompt_language=TTS_LANGUAGE,
        text_language=TTS_LANGUAGE,
        api_name="/change_sovits_weights",
    )
    client.predict(
        gpt_path=profile["gpt"],
        api_name="/change_gpt_weights",
    )
    _loaded_tts_key = (profile["sovits"], profile["gpt"])


def synth(text: str, tts_profile: dict | None = None):
    """Generate audio for `text` in the given persona voice.

    Returns (numpy_array, sample_rate) or None on error / missing ref clip.
    """
    profile = tts_profile or PERSONAS[DEFAULT_PERSONA]["tts"]
    if not Path(profile["ref_wav"]).exists():
        return None  # persona has no reference clip yet -> text-only
    client = _connect()
    if client is None:
        return None
    try:
        _ensure_weights(client, profile)
        result = client.predict(
            ref_wav_path=handle_file(profile["ref_wav"]),
            prompt_text=profile["ref_text"],
            prompt_language=TTS_LANGUAGE,
            text=_fix_pronunciation(_clean_for_tts(text), profile),
            text_language=TTS_LANGUAGE,
            how_to_cut="Slice by English punct",
            top_k=profile.get("top_k", TTS_TOP_K),
            top_p=profile.get("top_p", TTS_TOP_P),
            temperature=profile.get("temperature", TTS_TEMPERATURE),
            ref_free=False,
            speed=profile.get("speed", TTS_SPEED),
            if_freeze=False,
            inp_refs=None,  # disabled - gradio 4.24 server vs newer client wire mismatch hangs the call
            api_name="/get_tts_wav",
        )
        wav_path = result if isinstance(result, str) else result[0]
        return sf.read(wav_path)
    except Exception as e:
        print(f"{YELLOW}(voice error: {e}){RESET}")
        return None


def synth_line(text: str, persona: dict):
    """Synthesize one text chunk for a persona, routing *glitch* segments.

    If the persona has a tts_glitch profile (Ordis), text wrapped in
    asterisks is voiced with the glitch reference clip - the corrupted
    outburst delivery - and everything else with the normal one, then the
    audio is stitched back together in order. Personas without a glitch
    profile keep the old behavior (synth strips *...* from the text).
    """
    normal = persona["tts"]
    glitch = persona.get("tts_glitch")
    if not (glitch and "*" in text and Path(glitch["ref_wav"]).exists()):
        return synth(text, normal)

    audios = []
    for part in re.split(r"(\*[^*]+\*)", text):
        seg = part.strip()
        if not seg:
            continue
        if seg.startswith("*") and seg.endswith("*"):
            audio = synth(seg.strip("*").strip(), glitch)
        else:
            audio = synth(seg, normal)
        if audio is not None:
            audios.append(audio)
    if not audios:
        return None
    import numpy as np
    sr = audios[0][1]
    return (np.concatenate([a[0] for a in audios]), sr)


def play(audio) -> None:
    """Play (data, sr) tuple from synth(). Blocks until done.

    With soundboard routing active, audio streams to the virtual cable
    (Discord's mic) and optionally echoes on the local speakers too."""
    if audio is None:
        return
    data, sr = audio
    if soundboard_device is None:
        sd.play(data, sr)
        sd.wait()
        return

    import threading as _t

    def _out(device):
        try:
            with sd.OutputStream(samplerate=sr, device=device,
                                 channels=1 if data.ndim == 1 else data.shape[1]) as stream:
                stream.write(data.astype("float32"))
        except Exception as e:
            print(f"{YELLOW}(playback error on device {device}: {e}){RESET}")

    threads = [_t.Thread(target=_out, args=(soundboard_device,))]
    if config.SOUNDBOARD_LOCAL_ECHO:  # read dynamically - soundboard.py's `mute` toggles it
        threads.append(_t.Thread(target=_out, args=(None,)))  # None = default device
    for t in threads:
        t.start()
    for t in threads:
        t.join()


def speak(text: str, tts_profile: dict | None = None) -> None:
    """Convenience: synth + play in one call. For non-streaming callers."""
    play(synth(text, tts_profile))
