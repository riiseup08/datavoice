from textwrap import dedent

from crewai import Task
from agents import (
    data_harvester,
    correlation_agent,
    causal_reasoner,
    story_writer,
    novelty_judge,
    audio_director,
)

task_harvest = Task(
    description=dedent("""
        Collect this week's housing data for Welland / Niagara Region only.

        Use the `fetch_housing` tool to get Welland / Niagara listing stats.
        Add a one-line "data_quality" annotation: "live", "cached", or "unavailable — placeholder used".
        Flag any data point that looks anomalous, suspiciously round, or stale.
    """),
    expected_output=dedent("""
        A well-structured JSON string with keys:
        {
          "harvested_at": "2026-04-19T14:00:00Z",
          "housing":  { "data_quality": "live", "median_list_price_cad": 499000, ... }
        }
    """),
    agent=data_harvester,
    async_execution=False,
)

task_correlate = Task(
    description=dedent("""
        Using the JSON harvest payload, analyze only the housing data for Welland / Niagara Region.

        Requirements:
        1. Identify 2–3 interesting trends or anomalies in the housing data (e.g., price spikes, inventory drops).
        2. For each, cite the exact numbers from the payload and assign a confidence level: HIGH / MEDIUM / LOW.
        3. Note any data caveats or unavailable fields.
    """),
    expected_output=dedent("""
        Markdown-formatted Housing Analysis Report:
        ## Housing Trends
        ### Trend 1
        - Metric: <housing metric>
        - Value: ...
        - Confidence: HIGH / MEDIUM / LOW

        (repeat for each trend)

        ## Data Caveats
        - Any sources that were unavailable or likely unreliable.
    """),
    agent=correlation_agent,
    context=[task_harvest],
    async_execution=False,
)

task_causal = Task(
    description="Propose causal hypotheses for the top correlations and mark speculative claims clearly.",
    expected_output="A markdown causal analysis with mechanism, causal structure, confidence, and falsification idea.",
    agent=causal_reasoner,
    context=[task_harvest, task_correlate],
    async_execution=False,
)

task_write_script = Task(
    description="Write a 3-minute DataVoice podcast script for episode date {episode_date} with [JINGLE], [CHART:], and [PAUSE] markers.",
    expected_output="A complete plain-text script with markers and a final word count.",
    agent=story_writer,
    context=[task_causal],
    async_execution=False,
)

task_novelty = Task(
    description="Use compute_novelty to score the episode from 0.0 to 1.0 and give an editorial verdict.",
    expected_output="A novelty assessment with score, publish yes/no, breakdown, and short note.",
    agent=novelty_judge,
    context=[task_harvest, task_write_script],
    async_execution=False,
)

task_audio = Task(
    description=dedent("""
        Take the podcast script and prepare the final production package.

        Focus ONLY on housing data for all charts and visualizations.

        Steps:
        1. Reformat for TTS:
            - Split any sentence over 20 words into two sentences.
            - Convert all numerals to words ("12%" → "12 percent", "$499,000" → "499 thousand dollars").
            - Replace [PAUSE] with <break time="1s"/>.
            - Wrap numbers and place names with <emphasis>...</emphasis>.
            - Remove [JINGLE: ...] markers (replaced by audio editor).
        2. Extract [CHART: <description>] markers and build a chart manifest:
            For each chart, you MUST include all required data fields for the chart type, using the actual housing data from the harvest and correlation steps. For example:
            - For bar/horizontal_bar/pie: include "labels" and "values" arrays.
            - For line: include "x_values" and "series" (with "name" and "values").
            - For scatter: include "x_values", "y_values", and optionally "point_labels".
            Example chart spec:
            {
               "chart_id": "chart_01",
               "description": "...",
               "chart_type": "bar",
               "data_source": "housing",
               "title": "...", "x_label": "...", "y_label": "...",
               "labels": ["Mar", "Apr"],
               "values": [450000, 470000]
            }
        3. Output a production manifest:
            {
               "episode_date": "{episode_date}",
               "episode_title": "DataVoice — This Week in Niagara, {episode_date}",
               "novelty_score": <from novelty task>,
               "script_file":  "output/stories/episode_{episode_date}.txt",
               "audio_file":   "output/audio/episode_{episode_date}.mp3",
               "chart_files":  ["output/charts/chart_01_{episode_date}.png", ...],
               "charts": [...],
               "word_count": <int>,
               "estimated_runtime_seconds": <int>
            }
        If you do not have the data for a chart, omit it from the manifest.

        Format your response as two clearly labelled blocks:
        === SSML SCRIPT ===
        <speak>...</speak>

        === PRODUCTION MANIFEST (JSON) ===
        { ... }
    """),
    expected_output="Two blocks: SSML script and production manifest JSON.",
    agent=audio_director,
    context=[task_write_script, task_novelty, task_harvest, task_correlate],
    async_execution=False,
)
