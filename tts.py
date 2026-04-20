"""
tts.py — Text-to-Speech rendering for DataVoice episodes.

Priority chain:
  1. ElevenLabs (highest quality, requires ELEVENLABS_API_KEY)
  2. OpenAI TTS  (great quality, requires OPENAI_API_KEY)
  3. pyttsx3     (offline fallback, no quality guarantees)

The public API is:
    render_episode(ssml_script: str, output_path: str) -> str
        Strips SSML tags that the chosen backend can't handle, renders audio,
        saves to output_path, and returns the path.
"""

import os
import re
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# SSML helpers
# ---------------------------------------------------------------------------

_SSML_TAG_RE = re.compile(r"<[^>]+>")
_BREAK_RE     = re.compile(r'<break\s+time="(\d+(?:\.\d+)?)s"\s*/>', re.IGNORECASE)
_EMPHASIS_RE  = re.compile(r'<emphasis[^>]*>(.*?)</emphasis>', re.IGNORECASE | re.DOTALL)


def _ssml_to_plain(ssml: str) -> str:
    """Strip SSML tags for backends that only accept plain text."""
    text = _BREAK_RE.sub(" ", ssml)
    text = _EMPHASIS_RE.sub(r"\1", text)
    text = _SSML_TAG_RE.sub("", text)
    text = re.sub(r"\s{2,}", " ", text).strip()
    return text


def _extract_plain_from_speak_block(raw: str) -> str:
    """Pull content between <speak>...</speak> if present, then strip tags."""
    speak_match = re.search(r"<speak>(.*?)</speak>", raw, re.DOTALL | re.IGNORECASE)
    inner = speak_match.group(1) if speak_match else raw
    return _ssml_to_plain(inner)


# ---------------------------------------------------------------------------
# Backend: ElevenLabs
# ---------------------------------------------------------------------------

def _render_elevenlabs(text: str, output_path: str) -> str:
    """Render via ElevenLabs REST API (v1 text-to-speech)."""
    import requests  # local import to avoid hard dep when not used

    api_key   = os.environ["ELEVENLABS_API_KEY"]
    voice_id  = os.getenv("ELEVENLABS_VOICE_ID", "21m00Tcm4TlvDq8ikWAM")  # Rachel
    model_id  = os.getenv("ELEVENLABS_MODEL_ID", "eleven_turbo_v2_5")

    url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"
    headers = {
        "xi-api-key": api_key,
        "Content-Type": "application/json",
        "Accept": "audio/mpeg",
    }
    payload = {
        "text": text,
        "model_id": model_id,
        "voice_settings": {
            "stability": float(os.getenv("EL_STABILITY", "0.50")),
            "similarity_boost": float(os.getenv("EL_SIMILARITY", "0.75")),
            "style": float(os.getenv("EL_STYLE", "0.30")),
            "use_speaker_boost": True,
        },
    }

    resp = requests.post(url, json=payload, headers=headers, timeout=120)
    resp.raise_for_status()

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as fh:
        fh.write(resp.content)

    logger.info("ElevenLabs audio saved → %s (%d bytes)", output_path, len(resp.content))
    return output_path


# ---------------------------------------------------------------------------
# Backend: OpenAI TTS
# ---------------------------------------------------------------------------

def _render_openai_tts(text: str, output_path: str) -> str:
    """Render via OpenAI Audio Speech API (tts-1-hd)."""
    from openai import OpenAI  # local import

    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    voice  = os.getenv("OPENAI_TTS_VOICE", "alloy")   # alloy | echo | fable | onyx | nova | shimmer
    model  = os.getenv("OPENAI_TTS_MODEL", "tts-1-hd")

    # OpenAI TTS doesn't accept SSML — plain text only
    response = client.audio.speech.create(
        model=model,
        voice=voice,
        input=text,
        response_format="mp3",
    )

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    response.stream_to_file(output_path)

    logger.info("OpenAI TTS audio saved → %s", output_path)
    return output_path


# ---------------------------------------------------------------------------
# Backend: pyttsx3 (offline fallback)
# ---------------------------------------------------------------------------

def _render_pyttsx3(text: str, output_path: str) -> str:
    """Render using the local pyttsx3 engine (platform TTS)."""
    import pyttsx3  # local import

    engine = pyttsx3.init()
    rate   = int(os.getenv("PYTTSX3_RATE", "150"))   # words per minute
    engine.setProperty("rate", rate)

    voices = engine.getProperty("voices")
    pref   = os.getenv("PYTTSX3_VOICE_INDEX", "0")
    try:
        engine.setProperty("voice", voices[int(pref)].id)
    except (IndexError, TypeError):
        pass

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    engine.save_to_file(text, output_path)
    engine.runAndWait()

    logger.info("pyttsx3 audio saved → %s", output_path)
    return output_path


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def render_episode(ssml_script: str, output_path: str) -> str:
    """
    Render the episode to an audio file.

    Parameters
    ----------
    ssml_script : str
        The full SSML script (may include a <speak> wrapper).
    output_path : str
        Desired output file path (e.g. 'output/audio/episode_2025-04-19.mp3').

    Returns
    -------
    str
        Absolute path to the rendered audio file.

    Raises
    ------
    RuntimeError
        If all TTS backends fail.
    """
    plain_text = _extract_plain_from_speak_block(ssml_script)

    errors: list[str] = []

    # --- Try ElevenLabs ---
    if os.getenv("ELEVENLABS_API_KEY"):
        try:
            return _render_elevenlabs(plain_text, output_path)
        except Exception as exc:
            logger.warning("ElevenLabs failed: %s — trying OpenAI TTS", exc)
            errors.append(f"ElevenLabs: {exc}")

    # --- Try OpenAI TTS ---
    if os.getenv("OPENAI_API_KEY"):
        try:
            return _render_openai_tts(plain_text, output_path)
        except Exception as exc:
            logger.warning("OpenAI TTS failed: %s — trying pyttsx3", exc)
            errors.append(f"OpenAI TTS: {exc}")

    # --- Fallback: pyttsx3 ---
    try:
        # pyttsx3 saves as .wav; rename output if mp3 was requested
        wav_path = re.sub(r"\.mp3$", ".wav", output_path, flags=re.IGNORECASE)
        return _render_pyttsx3(plain_text, wav_path)
    except Exception as exc:
        errors.append(f"pyttsx3: {exc}")

    raise RuntimeError(
        "All TTS backends failed.\n" + "\n".join(errors)
    )


# ---------------------------------------------------------------------------
# CLI helper for quick manual tests
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    script_path = sys.argv[1] if len(sys.argv) > 1 else None
    out_path    = sys.argv[2] if len(sys.argv) > 2 else "output/audio/test.mp3"

    if script_path:
        with open(script_path, encoding="utf-8") as f:
            content = f.read()
    else:
        content = (
            "<speak>Welcome to DataVoice. "
            "This is a test of the audio rendering pipeline. "
            "<break time='1s'/> Niagara Region data journalism, fully automated."
            "</speak>"
        )

    result = render_episode(content, out_path)
    print(f"Audio rendered → {result}")
