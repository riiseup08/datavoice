"""
main.py — DataVoice episode orchestrator.

Usage
-----
    # Standard weekly run
    python main.py

    # Back-fill a specific date
    python main.py --date 2025-04-12

    # Skip TTS (script + charts only)
    python main.py --no-audio

    # Demo mode: use hard-coded demo data, no live API calls
    python main.py --demo

Environment variables (see .env.example):
    OLLAMA_BASE_URL, OLLAMA_MODEL, ELEVENLABS_API_KEY, ONTARIO_511_API_KEY, etc.
"""

import argparse
import json
import logging
import os
import re
import sys
from datetime import date, datetime
from pathlib import Path

from dotenv import load_dotenv, find_dotenv

# Load local .env and allow it to override any existing shell env vars
load_dotenv(find_dotenv(), override=True)

# Log selected LLM provider/model early so runs are easier to diagnose
import os as _os
_llp = _os.getenv("LLM_PROVIDER", _os.getenv("OLLAMA_PROVIDER", "ollama"))
_llm = _os.getenv("LLM_MODEL", _os.getenv("OLLAMA_MODEL", "qwen3-coder:latest"))
print(f"DataVoice LLM selection → provider={_llp}; model={_llm}")

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("datavoice")

# ---------------------------------------------------------------------------
# Validate environment
# ---------------------------------------------------------------------------

def _check_env() -> None:
    """Warn if Ollama is not reachable on the configured base URL."""
    import urllib.request
    ollama_base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    try:
        with urllib.request.urlopen(f"{ollama_base}/api/tags", timeout=3):
            pass
        logger.info("Ollama reachable at %s", ollama_base)
    except Exception:
        logger.warning(
            "Ollama does not appear to be running at %s. "
            "Start it with: ollama serve",
            ollama_base,
        )


# ---------------------------------------------------------------------------
# CrewAI run
# ---------------------------------------------------------------------------

def run_crew(episode_date: str) -> dict:
    """
    Instantiate and kick off the CrewAI pipeline.
    Returns the production manifest dict.
    """
    from crewai import Crew, Process
    from agents import (
        data_harvester, correlation_agent, causal_reasoner,
        story_writer, novelty_judge, audio_director,
    )
    from tasks import (
        task_harvest, task_correlate, task_causal,
        task_write_script, task_novelty, task_audio,
    )

    # Inject the episode date into task descriptions that reference {episode_date}
    for task in [task_write_script, task_audio]:
        task.description = task.description.replace("{episode_date}", episode_date)

    crew = Crew(
        agents=[
            data_harvester, correlation_agent, causal_reasoner,
            story_writer, novelty_judge, audio_director,
        ],
        tasks=[
            task_harvest, task_correlate, task_causal,
            task_write_script, task_novelty, task_audio,
        ],
        process=Process.sequential,
        verbose=True,
        memory=False,    # set True to enable CrewAI long-term memory
    )

    logger.info("Starting DataVoice crew for episode date: %s", episode_date)
    result = crew.kickoff()
    return result


# ---------------------------------------------------------------------------
# Output parsing helpers
# ---------------------------------------------------------------------------

def _extract_ssml(raw: str) -> str:
    """Pull the SSML block out of the audio_director's combined output."""
    m = re.search(r"=== SSML SCRIPT ===(.*?)(?:=== PRODUCTION MANIFEST|$)",
                  raw, re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else raw.strip()


def _extract_manifest(raw: str) -> dict:
    """Pull and parse the JSON manifest from the audio_director's output."""
    m = re.search(r"=== PRODUCTION MANIFEST \(JSON\) ===(.*?)$",
                  raw, re.DOTALL | re.IGNORECASE)
    if m:
        try:
            return json.loads(m.group(1).strip())
        except json.JSONDecodeError:
            pass

    # Fallback: grab the first {...} block
    m2 = re.search(r"\{[\s\S]+\}", raw)
    if m2:
        try:
            return json.loads(m2.group(0))
        except json.JSONDecodeError:
            pass

    return {}


# ---------------------------------------------------------------------------
# Demo mode
# ---------------------------------------------------------------------------

def _demo_manifest(episode_date: str) -> tuple[str, dict]:
    """Return a hard-coded SSML + manifest for smoke-testing without API calls."""
    ssml = (
        "<speak>"
        "Welcome to DataVoice — your automated weekly data story for Niagara Region. "
        "<break time='1s'/> "
        "This is a demo episode. "
        "In a live run, our crew of AI agents would harvest weather, housing, "
        "crime, transit, and social signals, then write and narrate this script "
        "entirely on their own. "
        "<break time='1s'/> "
        "Stay tuned — Niagara's data has stories to tell."
        "</speak>"
    )
    manifest = {
        "episode_date": episode_date,
        "episode_title": f"This Week in Niagara — {episode_date} (DEMO)",
        "script_file":  f"output/stories/episode_{episode_date}.txt",
        "audio_file":   f"output/audio/episode_{episode_date}.mp3",
        "chart_files":  [],
        "charts": [],
        "word_count": 60,
        "estimated_runtime_seconds": 30,
    }
    return ssml, manifest


# ---------------------------------------------------------------------------
# Save artifacts
# ---------------------------------------------------------------------------

def _save_script(ssml: str, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(ssml)
    logger.info("Script saved → %s", path)


def _save_manifest(manifest: dict, episode_date: str) -> str:
    out = f"output/stories/manifest_{episode_date}.json"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=False)
    logger.info("Manifest saved → %s", out)
    return out


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="DataVoice — autonomous Niagara Region audio data story generator"
    )
    parser.add_argument(
        "--date",
        default=date.today().isoformat(),
        help="Episode date in YYYY-MM-DD format (default: today)",
    )
    parser.add_argument(
        "--no-audio",
        action="store_true",
        help="Skip TTS rendering — produce script and charts only",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Use demo data (no live API calls, no CrewAI run)",
    )
    parser.add_argument(
        "--charts-only",
        action="store_true",
        help="Re-render demo charts from charts.py DEMO_CHARTS",
    )
    args = parser.parse_args()

    episode_date = args.date
    logger.info("=" * 60)
    logger.info("DataVoice  |  Episode: %s", episode_date)
    logger.info("=" * 60)

    # --- Charts-only shortcut ---
    if args.charts_only:
        from charts import render_all_charts, DEMO_CHARTS
        paths = render_all_charts(DEMO_CHARTS, episode_date)
        logger.info("Charts rendered: %d files", len(paths))
        for p in paths:
            logger.info("  %s", p)
        return

    # --- Demo mode ---
    if args.demo:
        logger.info("Running in DEMO mode — no live API calls.")
        ssml, manifest = _demo_manifest(episode_date)
    else:
        _check_env()
        raw_output = run_crew(episode_date)
        # CrewAI returns the last task's output
        raw_text = str(raw_output)
        ssml     = _extract_ssml(raw_text)
        manifest = _extract_manifest(raw_text)

        if not manifest:
            logger.warning("Could not parse production manifest from crew output.")
            manifest = {
                "episode_date": episode_date,
                "episode_title": f"This Week in Niagara — {episode_date}",
                "script_file":  f"output/stories/episode_{episode_date}.txt",
                "audio_file":   f"output/audio/episode_{episode_date}.mp3",
                "chart_files":  [],
                "charts": [],
            }

    # --- Save script ---
    script_path = manifest.get("script_file",
                               f"output/stories/episode_{episode_date}.txt")
    _save_script(ssml, script_path)

    # --- Render charts ---
    charts_spec = manifest.get("charts", [])
    if charts_spec:
        from charts import render_all_charts
        chart_paths = render_all_charts(charts_spec, episode_date)
        manifest["chart_files"] = chart_paths
        logger.info("Charts rendered: %d", len(chart_paths))
    elif args.demo:
        # In demo mode, always render demo charts so there's visible output
        from charts import render_all_charts, DEMO_CHARTS
        chart_paths = render_all_charts(DEMO_CHARTS, episode_date)
        manifest["chart_files"] = chart_paths
        logger.info("Demo charts rendered: %d", len(chart_paths))

    # --- Render audio ---
    if not args.no_audio:
        from tts import render_episode
        audio_path = manifest.get("audio_file",
                                  f"output/audio/episode_{episode_date}.mp3")
        try:
            rendered = render_episode(ssml, audio_path)
            manifest["audio_file"] = rendered
            logger.info("Audio rendered → %s", rendered)
        except RuntimeError as exc:
            logger.error("TTS rendering failed: %s", exc)
            logger.warning("Episode will have no audio this run.")
    else:
        logger.info("--no-audio flag set — skipping TTS.")

    # --- Save manifest ---
    manifest_path = _save_manifest(manifest, episode_date)

    # --- Summary ---
    logger.info("-" * 60)
    logger.info("Episode complete!")
    logger.info("  Script   : %s", manifest.get("script_file", "—"))
    logger.info("  Audio    : %s", manifest.get("audio_file", "— (skipped)"))
    logger.info("  Charts   : %d file(s)", len(manifest.get("chart_files", [])))
    logger.info("  Manifest : %s", manifest_path)
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
