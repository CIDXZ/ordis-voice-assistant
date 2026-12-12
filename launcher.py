r"""Auto-launch the GPT-SoVITS inference server if it isn't already running.

Instead of go-webui.bat (which only opens the *main* webui on port 9874 and
requires clicking a checkbox to start the inference UI), we launch the
inference server directly with the portable build's bundled Python:

    <TTS_SERVER_DIR>\runtime\python.exe GPT_SoVITS\inference_webui.py

That serves the Gradio API voice.py needs on port 9872. The process gets its
own console window so its logs stay visible, and it survives Ordis exiting -
next Ordis run finds the port already up and skips the launch.
"""
import socket
import subprocess
import time
from pathlib import Path
from urllib.parse import urlparse

from config import (
    TTS_GRADIO_URL, TTS_SERVER_DIR, TTS_AUTOLAUNCH, TTS_LAUNCH_TIMEOUT,
    YELLOW, DIM, GREEN, RESET,
)


def _port_open(url: str, timeout: float = 1.5) -> bool:
    parsed = urlparse(url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 9872
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def ensure_tts_server() -> bool:
    """Start GPT-SoVITS if needed. Returns True when the server is reachable.

    Safe to call from a background thread - only prints, never raises.
    """
    if _port_open(TTS_GRADIO_URL):
        return True

    if not TTS_AUTOLAUNCH:
        return False

    server_dir = Path(TTS_SERVER_DIR)
    python_exe = server_dir / "runtime" / "python.exe"
    inference_script = server_dir / "GPT_SoVITS" / "inference_webui.py"

    if not python_exe.exists() or not inference_script.exists():
        print(f"{YELLOW}(TTS autolaunch: GPT-SoVITS not found at {server_dir} - "
              f"set TTS_SERVER_DIR in config.py; voice output stays off until "
              f"the server is started manually){RESET}")
        return False

    print(f"{DIM}(TTS autolaunch: starting GPT-SoVITS inference server...){RESET}")
    try:
        subprocess.Popen(
            [str(python_exe), str(inference_script)],
            cwd=str(server_dir),
            creationflags=subprocess.CREATE_NEW_CONSOLE,
        )
    except Exception as e:
        print(f"{YELLOW}(TTS autolaunch failed: {e}){RESET}")
        return False

    # First launch loads ~2GB of models; give it a generous window.
    deadline = time.monotonic() + TTS_LAUNCH_TIMEOUT
    while time.monotonic() < deadline:
        if _port_open(TTS_GRADIO_URL):
            print(f"{GREEN}(TTS server ready - voice output enabled){RESET}")
            return True
        time.sleep(2)

    print(f"{YELLOW}(TTS autolaunch: server didn't come up within "
          f"{TTS_LAUNCH_TIMEOUT}s - check the GPT-SoVITS console window){RESET}")
    return False
