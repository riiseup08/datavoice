"""
agents.py — CrewAI agent definitions for DataVoice.

Six specialist agents collaborate each week:
1. data_harvester — pulls raw signals from every API / open-data source
2. correlation_agent — finds statistical cross-domain patterns
3. causal_reasoner — hypothesises WHY the patterns exist
4. story_writer — writes the 3-minute civic podcast script
5. novelty_judge — scores whether the episode is worth publishing
6. audio_director — reformats the script for clean TTS narration
"""

import os
import sys
from textwrap import dedent

from crewai import Agent
from tools import (
    fetch_weather,
    fetch_housing,
    fetch_reddit,
    fetch_statcan,
    compute_novelty,
    get_niagara_crime_data,
    get_niagara_transit_data,
    get_niagara_open_data,
    harvest_all_signals,
)

# ---------------------------------------------------------------------------
# Shared LLM
# ---------------------------------------------------------------------------

_llm_provider = os.getenv("LLM_PROVIDER", "deepseek").lower()
_model_name = os.getenv("LLM_MODEL", "deepseek-chat").strip()

if _llm_provider == "deepseek":
    if _model_name not in {"deepseek-chat", "deepseek-reasoner"}:
        print(
            f"[WARNING] Unknown DeepSeek model '{_model_name}', falling back to deepseek-chat",
            file=sys.stderr,
        )
        _model_name = "deepseek-chat"

    _ds_key = os.getenv("DEEPSEEK_API_KEY")
    if not _ds_key:
        raise RuntimeError(
            "DEEPSEEK_API_KEY is not set. Set it in .env to use DeepSeek."
        )

    os.environ["DEEPSEEK_API_KEY"] = _ds_key
    llm = f"deepseek/{_model_name}"
    _llm_creative = llm
    print(f"Using DeepSeek provider with model: {llm}", file=sys.stderr)

else:
    llm = f"{_llm_provider}/{_model_name}"
    _llm_creative = llm
    print(f"Using provider with model: {llm}", file=sys.stderr)

# ---------------------------------------------------------------------------
# 1. Data Harvester
# ---------------------------------------------------------------------------

data_harvester = Agent(
    role="Data Harvester",
    goal=dedent("""\
        Collect this week's data from all live feeds: weather, housing,
        Reddit, StatCan, crime, transit, and open data. Deliver a clean,
        consolidated JSON snapshot with a data-quality note for each source.
    """),
    backstory=dedent("""\
        You are a data engineer who retrieves and normalizes public datasets
        from multiple sources into a unified weekly snapshot. You always note
        timestamps and flag anything stale, anomalous, or unavailable.
    """),
    tools=[
        fetch_weather,
        fetch_housing,
        fetch_reddit,
        fetch_statcan,
    ],
    llm=llm,
    verbose=True,
    allow_delegation=False,
    max_iter=5,
)

# ---------------------------------------------------------------------------
# 2. Correlation Analyst
# ---------------------------------------------------------------------------

correlation_agent = Agent(
    role="Correlation Analyst",
    goal=dedent("""\
        Identify meaningful correlations between the datasets collected
        this week. Surface non-obvious links between weather, housing,
        social sentiment, crime, transit, and economic indicators.
    """),
    backstory=dedent("""\
        You are a statistician who finds useful cross-domain patterns while
        clearly separating evidence from interpretation.
    """),
    tools=[],
    llm=llm,
    verbose=True,
    allow_delegation=False,
    max_iter=8,
)

# ---------------------------------------------------------------------------
# 3. Causal Reasoner
# ---------------------------------------------------------------------------

causal_reasoner = Agent(
    role="Causal Reasoner",
    goal=dedent("""\
        Hypothesize WHY the correlations exist. Propose 2-3 plausible causal
        explanations with confidence levels and note what remains speculative.
    """),
    backstory=dedent("""\
        You are a critical thinker trained in causal inference. You never
        claim causation casually and always distinguish between causation,
        reverse causation, confounding, and coincidence.
    """),
    tools=[],
    llm=llm,
    verbose=True,
    allow_delegation=False,
    max_iter=6,
)

# ---------------------------------------------------------------------------
# 4. Story Writer
# ---------------------------------------------------------------------------

story_writer = Agent(
    role="Civic Story Writer",
    goal=dedent("""\
        Write a compelling 3-minute podcast script based on this week's data
        story. The script must feel local, human, and evidence-based.
    """),
    backstory=dedent("""\
        You are a data journalist writing for citizens of Niagara Region.
        You make numbers feel relevant and accessible, while staying grounded
        in facts and local context. Canadian spelling throughout.
    """),
    tools=[],
    llm=_llm_creative,
    verbose=True,
    allow_delegation=False,
    max_iter=5,
)

# ---------------------------------------------------------------------------
# 5. Novelty Judge
# ---------------------------------------------------------------------------

novelty_judge = Agent(
    role="Novelty Judge",
    goal=dedent("""\
        Score how newsworthy this week's story is on a scale of 0.0 to 1.0.
        If the week is weak, explain why and suggest a sharper angle.
    """),
    backstory=dedent("""\
        You are an editor who decides if the story is worth publishing for
        Niagara residents. You weigh recency, magnitude, local relevance,
        and human impact.
    """),
    tools=[compute_novelty],
    llm=llm,
    verbose=True,
    allow_delegation=False,
    max_iter=3,
)

# ---------------------------------------------------------------------------
# 6. Audio Director
# ---------------------------------------------------------------------------

audio_director = Agent(
    role="Audio Director",
    goal=dedent("""\
        Reformat the podcast script into clean TTS-ready narration and extract
        chart markers into a structured chart manifest.
    """),
    backstory=dedent("""\
        You prepare scripts for text-to-speech engines, ensuring natural rhythm,
        shorter sentences, clean pauses, and consistent production packaging.
    """),
    tools=[],
    llm=llm,
    verbose=True,
    allow_delegation=False,
    max_iter=4,
)