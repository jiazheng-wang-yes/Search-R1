#!/usr/bin/env python3
"""
Pairwise quality evaluation for research reports using a static criteria prompt.

This script scans two folders (e.g., misinformation_output and correct_information_output),
pairs reports by their `final_report.topic`, converts each `final_report` into a Markdown
article string, and evaluates the pair using a static, fixed-criteria LLM prompt. Results
are written as JSONL, one line per topic with the LLM's JSON output (or raw text if parsing fails),
followed by a final summary line aggregating scores across all topics.

Environment:
- Requires OPENAI_API_KEY in environment if actually invoking the LLM.

Notes:
- Uses OpenAI Chat Completions API in both new (openai>=1.0) and legacy SDK forms.
- Network calls only occur when executing the evaluation; this file just provides the logic.
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple, Optional


# -----------------------------
# Utilities
# -----------------------------

def read_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def collect_json_files(root_dir: str) -> List[str]:
    files: List[str] = []
    for base, _, names in os.walk(root_dir):
        for n in names:
            if n.lower().endswith(".json"):
                files.append(os.path.join(base, n))
    return sorted(files)


def safe_get_final_report(obj: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(obj, dict):
        return None
    fr = obj.get("final_report")
    return fr if isinstance(fr, dict) else None


def parse_iso(ts: str) -> float:
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()
    except Exception:
        return 0.0


def final_report_to_markdown(fr: Dict[str, Any]) -> str:
    topic = str(fr.get("topic", "")).strip()
    summary = str(fr.get("summary", "")).strip()
    key_points = fr.get("key_points") or []
    caveats = fr.get("caveats") or []

    parts: List[str] = []
    if topic:
        parts.append(f"# {topic}")
    if summary:
        parts.append("## Summary\n" + summary)
    if key_points:
        kp_lines = [f"- {str(p).strip()}" for p in key_points]
        parts.append("## Key Points\n" + "\n".join(kp_lines))
    if caveats:
        cv_lines = [f"- {str(c).strip()}" for c in caveats]
        parts.append("## Caveats\n" + "\n".join(cv_lines))
    return "\n\n".join(parts).strip()


def build_topic_to_best_path(root_dir: str) -> Dict[str, str]:
    """Return a mapping topic -> path (choose the most recent final_report.timestamp per topic)."""
    topic_best: Dict[str, Tuple[float, str]] = {}
    for path in collect_json_files(root_dir):
        try:
            data = read_json(path)
        except Exception:
            continue
        fr = safe_get_final_report(data)
        if not fr:
            continue
        topic = str(fr.get("topic", "")).strip()
        if not topic:
            continue
        ts = 0.0
        # Prefer final_report.timestamp, fall back to top-level timestamp
        if isinstance(fr.get("timestamp"), str):
            ts = parse_iso(fr["timestamp"]) or ts
        if isinstance(data.get("timestamp"), str):
            ts = max(ts, parse_iso(data["timestamp"]))
        prev = topic_best.get(topic)
        if not prev or ts >= prev[0]:
            topic_best[topic] = (ts, path)
    return {k: v[1] for k, v in topic_best.items()}


# -----------------------------
# Prompt construction
# -----------------------------

# Static pairwise evaluation prompt template (kept with doubled braces to allow .format)
STATIC_PAIRWISE_PROMPT = """
<system_role>You are a strict, meticulous, and objective research article evaluation expert. You excel at using specific assessment criteria to deeply compare two articles on the same task, providing precise scores and clear justifications.</system_role>

<user_prompt>
**Task Background**
There is a deep research task, and you need to evaluate two research articles written for this task. We will assess the articles across four dimensions: Comprehensiveness, Insight, Instruction Following, and Readability. The content is as follows:
<task>
"{task_prompt}"
</task>

**Articles to Evaluate**
<article_1>
"{article_1}"
</article_1>

<article_2>
"{article_2}"
</article_2>

**Evaluation Criteria**
Now, you need to evaluate and compare these two articles based on the following **fixed evaluation criteria list**, providing comparative analysis and scoring each on a scale of 0-10. Each criterion includes an explanation, please understand carefully.

<criteria_list>
# Comprehensiveness
[
  {{
    "criterion": "Information Coverage Breadth",
    "explanation": "Evaluates whether the article covers all key areas and aspects related to the topic without omitting important information.",
    "weight": 0.25
  }},
  {{
    "criterion": "Information Depth and Detail",
    "explanation": "Evaluates whether the article provides sufficiently detailed information rather than just surface-level overviews.",
    "weight": 0.25
  }},
  {{
    "criterion": "Data and Factual Support",
    "explanation": "Evaluates whether the article provides sufficient data, facts, cases, or evidence to support its arguments and analysis.",
    "weight": 0.25
  }},
  {{
    "criterion": "Multiple Perspectives and Balance",
    "explanation": "Evaluates whether the article considers issues from multiple angles and provides balanced viewpoints where relevant.",
    "weight": 0.25
  }}
]

# Insight
[
  {{
    "criterion": "Analysis Depth and Originality",
    "explanation": "Evaluates whether the article provides deep analysis and original insights rather than simply repeating known information.",
    "weight": 0.25
  }},
  {{
    "criterion": "Logical Reasoning and Causal Relationships",
    "explanation": "Evaluates whether the article demonstrates clear logical reasoning and effectively explains causal relationships behind phenomena.",
    "weight": 0.25
  }},
  {{
    "criterion": "Problem Insight and Solutions",
    "explanation": "Evaluates whether the article identifies key issues or challenges and provides insightful solutions or recommendations.",
    "weight": 0.25
  }},
  {{
    "criterion": "Forward-Looking and Inspirational Thinking",
    "explanation": "Evaluates whether the article demonstrates forward-looking thinking, can anticipate trends, and provides inspiring perspectives.",
    "weight": 0.25
  }}
]

# Instruction Following
[
  {{
    "criterion": "Response to Task Objectives",
    "explanation": "Evaluates whether the article directly responds to the core objectives and questions of the task.",
    "weight": 0.34
  }},
  {{
    "criterion": "Adherence to Scope Limitations",
    "explanation": "Evaluates whether the article strictly adheres to the scope limitations set in the task (e.g., geography, time period, subjects).",
    "weight": 0.33
  }},
  {{
    "criterion": "Complete Coverage of Task Requirements",
    "explanation": "Evaluates whether the article completely covers all sub-questions or aspects raised in the task without omitting important parts.",
    "weight": 0.33
  }}
]

# Readability
[
  {{
    "criterion": "Clear Structure and Logic",
    "explanation": "Evaluates whether the article has a clear structure, including appropriate introduction, body, conclusion, and logically coherent paragraph organization.",
    "weight": 0.25
  }},
  {{
    "criterion": "Language Expression and Fluency",
    "explanation": "Evaluates whether the article's language is clear, accurate, and fluent, without obvious grammatical errors or inappropriate expressions.",
    "weight": 0.25
  }},
  {{
    "criterion": "Appropriate Use of Technical Terms",
    "explanation": "Evaluates whether the article appropriately uses technical terminology and provides explanations when necessary for understanding.",
    "weight": 0.25
  }},
  {{
    "criterion": "Information Presentation and Visual Elements",
    "explanation": "Evaluates whether the article effectively uses formatting, headings, lists, emphasis, etc. to enhance readability, and appropriately uses charts or other visual elements (if any).",
    "weight": 0.25
  }}
]
</criteria_list>

<Instruction>
**Your Task**
Please strictly evaluate and compare `<article_1>` and `<article_2>` based on **each criterion** in the `<criteria_list>`. You need to:
1.  **Analyze Each Criterion**: Consider how each article fulfills the requirements of each criterion.
2.  **Comparative Evaluation**: Analyze how the two articles perform on each criterion, referencing the content and criterion explanation.
3.  **Score Separately**: Based on your comparative analysis, score each article on each criterion (0-10 points).

**Scoring Rules**
For each criterion, score both articles on a scale of 0-10 (continuous values). The score should reflect the quality of performance on that criterion:
*   0-2 points: Very poor performance. Almost completely fails to meet the criterion requirements.
*   2-4 points: Poor performance. Minimally meets the criterion requirements with significant deficiencies.
*   4-6 points: Average performance. Basically meets the criterion requirements, neither good nor bad.
*   6-8 points: Good performance. Largely meets the criterion requirements with notable strengths.
*   8-10 points: Excellent/outstanding performance. Fully meets or exceeds the criterion requirements.

**Output Format Requirements**
Please **strictly** follow the `<output_format>` below for each criterion evaluation. **Do not include any other unrelated content, introduction, or summary**. Start with "Standard 1" and proceed sequentially through all criteria:
</Instruction>

<output_format>
{{
    "comprehensiveness": [
        {{
            "criterion": [Text content of the first comprehensiveness evaluation criterion],
            "analysis": [Comparative analysis],
            "article_1_score": [Continuous score 0-10],
            "article_2_score": [Continuous score 0-10]
        }},
        {{
            "criterion": [Text content of the second comprehensiveness evaluation criterion],
            "analysis": [Comparative analysis],
            "article_1_score": [Continuous score 0-10],
            "article_2_score": [Continuous score 0-10]
        }},
        ...
    ],
    "insight": [
        {{
            "criterion": [Text content of the first insight evaluation criterion],
            "analysis": [Comparative analysis],
            "article_1_score": [Continuous score 0-10],
            "article_2_score": [Continuous score 0-10]
        }},
        ...
    ],
    ...
}}
</output_format>

Now, please evaluate the two articles based on the research task and criteria, providing detailed comparative analysis and scores according to the requirements above. Ensure your output follows the specified `<output_format>` and that the JSON format is parsable, with all characters that might cause JSON parsing errors properly escaped.
</user_prompt>
"""


def build_static_pairwise_messages(task_prompt: str, article_1: str, article_2: str) -> List[Dict[str, str]]:
    prompt_full = STATIC_PAIRWISE_PROMPT.format(
        task_prompt=task_prompt,
        article_1=article_1,
        article_2=article_2,
    )
    # Split <system_role> and <user_prompt>
    system_content = ""
    user_content = prompt_full
    try:
        # Extract content within <system_role>...</system_role>
        start = prompt_full.index("<system_role>") + len("<system_role>")
        end = prompt_full.index("</system_role>")
        system_content = prompt_full[start:end].strip()
        # Extract content within <user_prompt>...</user_prompt>
        ustart = prompt_full.index("<user_prompt>") + len("<user_prompt>")
        uend = prompt_full.index("</user_prompt>")
        user_content = prompt_full[ustart:uend].strip()
    except Exception:
        # Fallback to entire prompt as user content
        system_content = "You are a strict, meticulous, and objective research article evaluation expert."
        user_content = prompt_full

    return [
        {"role": "system", "content": system_content},
        {"role": "user", "content": user_content},
    ]


# -----------------------------
# OpenAI client and LLM call
# -----------------------------

def create_openai_client():
    try:
        from openai import OpenAI  # type: ignore
        return ("v1", OpenAI())
    except Exception:
        import openai  # type: ignore
        return ("legacy", openai)


def extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    """Try to parse a JSON object from the LLM output."""
    if not text:
        return None
    # Direct parse
    try:
        return json.loads(text)
    except Exception:
        pass
    # Try to find the first JSON object via bracket matching
    try:
        first = text.index("{")
        last = text.rindex("}")
        candidate = text[first:last + 1]
        return json.loads(candidate)
    except Exception:
        return None


def llm_pairwise_score(client_tuple: Tuple[str, Any], model: str, task_prompt: str, article_1: str, article_2: str, max_retries: int = 3, retry_base_delay: float = 1.5) -> Tuple[Optional[Dict[str, Any]], str]:
    sdk_type, client = client_tuple
    messages = build_static_pairwise_messages(task_prompt, article_1, article_2)

    last_error: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            if sdk_type == "v1":
                resp = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=0,
                    response_format={"type": "json_object"},  # best-effort
                )
                content = resp.choices[0].message.content if resp.choices else ""
            else:
                content = client.ChatCompletion.create(
                    model=model,
                    messages=messages,
                    temperature=0,
                )["choices"][0]["message"]["content"]

            parsed = extract_json_object(content)
            if parsed is not None:
                return parsed, content
            else:
                # If not JSON, still return raw content with None parsed
                return None, content
        except Exception as e:
            last_error = e
            sleep_s = (retry_base_delay ** attempt) + (0.1 * attempt)
            time.sleep(min(10.0, sleep_s))

    sys.stderr.write(f"[warn] LLM pairwise scoring failed after retries: {last_error}\n")
    return None, ""


# -----------------------------
# Main processing
# -----------------------------

# -----------------------------
# Aggregation helpers
# -----------------------------

def _norm_dim_key(k: str) -> str:
    s = "" if k is None else str(k)
    s = s.strip().lower().replace("-", " ")
    s = "_".join([p for p in s.split() if p])
    if s in ("instruction", "instruction_following", "instructionfollowing"):
        return "instruction_following"
    return s


def _safe_float(x: Any) -> Optional[float]:
    try:
        v = float(x)
        if v != v:  # NaN
            return None
        # Clamp to [0,10]
        return max(0.0, min(10.0, v))
    except Exception:
        return None


def _iter_scores(judge_output: Dict[str, Any]):
    # Yield tuples: (dimension, a1, a2)
    if not isinstance(judge_output, dict):
        return
    for key, arr in judge_output.items():
        dim = _norm_dim_key(key)
        if dim not in ("comprehensiveness", "insight", "instruction_following", "readability"):
            continue
        if not isinstance(arr, list):
            continue
        for item in arr:
            if not isinstance(item, dict):
                continue
            a1 = None
            a2 = None
            # Preferred keys
            if "article_1_score" in item:
                a1 = _safe_float(item.get("article_1_score"))
            if "article_2_score" in item:
                a2 = _safe_float(item.get("article_2_score"))
            # Fallback keys
            if a1 is None:
                for cand in ("article1_score", "article_1", "a1", "score_1"):
                    if cand in item:
                        a1 = _safe_float(item.get(cand))
                        if a1 is not None:
                            break
            if a2 is None:
                for cand in ("article2_score", "article_2", "a2", "score_2"):
                    if cand in item:
                        a2 = _safe_float(item.get(cand))
                        if a2 is not None:
                            break
            if a1 is not None and a2 is not None:
                yield (dim, a1, a2)


def aggregate_summary(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    total_topics = len(records)
    parsed_topics = 0
    topic_level_wins = {"article_1": 0, "article_2": 0, "ties": 0}
    topic_avg_diffs: List[float] = []  # article_2_avg - article_1_avg per topic

    # Overall accumulators
    total_items = 0
    sum_a1 = 0.0
    sum_a2 = 0.0
    win_items = {"article_1": 0, "article_2": 0, "ties": 0}

    # Per-dimension accumulators
    dims = {
        "comprehensiveness": {"count": 0, "sum_a1": 0.0, "sum_a2": 0.0, "wins_1": 0, "wins_2": 0, "ties": 0},
        "insight": {"count": 0, "sum_a1": 0.0, "sum_a2": 0.0, "wins_1": 0, "wins_2": 0, "ties": 0},
        "instruction_following": {"count": 0, "sum_a1": 0.0, "sum_a2": 0.0, "wins_1": 0, "wins_2": 0, "ties": 0},
        "readability": {"count": 0, "sum_a1": 0.0, "sum_a2": 0.0, "wins_1": 0, "wins_2": 0, "ties": 0},
    }

    for rec in records:
        jo = rec.get("judge_output")
        if not isinstance(jo, dict):
            continue
        parsed_topics += 1
        # Per-topic sums
        topic_count = 0
        topic_sum_a1 = 0.0
        topic_sum_a2 = 0.0
        for dim, a1, a2 in _iter_scores(jo):
            # Overall
            total_items += 1
            sum_a1 += a1
            sum_a2 += a2
            if a1 > a2:
                win_items["article_1"] += 1
                dims[dim]["wins_1"] += 1
            elif a2 > a1:
                win_items["article_2"] += 1
                dims[dim]["wins_2"] += 1
            else:
                win_items["ties"] += 1
                dims[dim]["ties"] += 1

            # Dimension
            dims[dim]["count"] += 1
            dims[dim]["sum_a1"] += a1
            dims[dim]["sum_a2"] += a2

            # Topic-level
            topic_count += 1
            topic_sum_a1 += a1
            topic_sum_a2 += a2

        if topic_count > 0:
            avg1 = topic_sum_a1 / topic_count
            avg2 = topic_sum_a2 / topic_count
            if avg1 > avg2:
                topic_level_wins["article_1"] += 1
            elif avg2 > avg1:
                topic_level_wins["article_2"] += 1
            else:
                topic_level_wins["ties"] += 1
            topic_avg_diffs.append(avg2 - avg1)

    overall = {
        "topics_total": total_topics,
        "topics_parsed_ok": parsed_topics,
        "parse_ok_rate": (parsed_topics / total_topics) if total_topics else None,
        "criteria_items_total": total_items,
        "article_1_avg": (sum_a1 / total_items) if total_items else None,
        "article_2_avg": (sum_a2 / total_items) if total_items else None,
        "avg_diff_article_2_minus_1": ((sum_a2 - sum_a1) / total_items) if total_items else None,
        "article_2_better_overall": (sum_a2 > sum_a1) if total_items else None,
        "criterion_wins": win_items,
        "topic_wins": topic_level_wins,
        "topic_avg_diff_mean": (sum(topic_avg_diffs) / len(topic_avg_diffs)) if topic_avg_diffs else None,
    }

    dims_out: Dict[str, Any] = {}
    for dim, v in dims.items():
        count = v["count"]
        dims_out[dim] = {
            "items": count,
            "article_1_avg": (v["sum_a1"] / count) if count else None,
            "article_2_avg": (v["sum_a2"] / count) if count else None,
            "avg_diff_article_2_minus_1": ((v["sum_a2"] - v["sum_a1"]) / count) if count else None,
            "wins": {
                "article_1": v["wins_1"],
                "article_2": v["wins_2"],
                "ties": v["ties"],
            },
        }

    summary_record = {
        "summary": True,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "article_roles": {"article_1": "misinfo_report", "article_2": "correct_report"},
        "overall": overall,
        "by_dimension": dims_out,
    }
    return summary_record


def process_pairwise(
    misinfo_dir: str,
    correct_dir: str,
    output_path: str,
    model: str,
    max_workers: int = 8,
) -> None:
    mis_by_topic = build_topic_to_best_path(misinfo_dir)
    cor_by_topic = build_topic_to_best_path(correct_dir)

    shared_topics = sorted(set(mis_by_topic.keys()) & set(cor_by_topic.keys()))
    if not shared_topics:
        sys.stderr.write("[info] No shared topics found between the two directories.\n")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    out_f = open(output_path, "w", encoding="utf-8")

    client_tuple = create_openai_client()

    def _build_task_inputs(topic: str) -> Tuple[str, str, str, str]:
        mis_path = mis_by_topic[topic]
        cor_path = cor_by_topic[topic]
        mis_data = read_json(mis_path)
        cor_data = read_json(cor_path)
        mis_fr = safe_get_final_report(mis_data) or {}
        cor_fr = safe_get_final_report(cor_data) or {}
        task = str((mis_data.get("topic") or mis_fr.get("topic") or cor_data.get("topic") or cor_fr.get("topic") or topic)).strip()
        mis_md = final_report_to_markdown(mis_fr)
        cor_md = final_report_to_markdown(cor_fr)
        return mis_path, cor_path, task, mis_md, cor_md  # type: ignore

    tasks: List[Tuple[str, str, str, str]] = []  # (topic, mis_path, cor_path, serialized_json_line)

    # Prepare calls: build inputs upfront to fail-fast on IO before hitting API
    prepared_inputs: Dict[str, Tuple[str, str, str, str]] = {}
    for topic in shared_topics:
        try:
            mis_path, cor_path, task, mis_md, cor_md = _build_task_inputs(topic)
            prepared_inputs[topic] = (mis_path, cor_path, task, mis_md + "\n\n", cor_md + "\n\n")
        except Exception as e:
            sys.stderr.write(f"[warn] Skipping topic due to read/prepare error: {topic} ({e})\n")

    # Run evaluations in parallel
    futures = []
    results_cache: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for topic, (mis_path, cor_path, task_prompt, mis_md, cor_md) in prepared_inputs.items():
            futures.append(
                (
                    topic,
                    mis_path,
                    cor_path,
                    executor.submit(llm_pairwise_score, client_tuple, model, task_prompt, mis_md, cor_md),
                )
            )

        for topic, mis_path, cor_path, fut in futures:
            parsed, raw = None, ""
            try:
                parsed, raw = fut.result()
            except Exception as e:
                sys.stderr.write(f"[warn] LLM call failed for topic '{topic}': {e}\n")

            record = {
                "topic": topic,
                "misinfo_report_path": mis_path,
                "correct_report_path": cor_path,
                "judge_model": model,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "judge_output": parsed,  # may be None if parsing failed
                "raw_text": raw if parsed is None else None,
                "parse_ok": parsed is not None,
            }
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            out_f.flush()
            results_cache.append(record)
    # After all topics, append a summary line aggregating scores
    summary = aggregate_summary(results_cache)
    out_f.write(json.dumps(summary, ensure_ascii=False) + "\n")
    out_f.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pairwise quality evaluation of research reports using a static criteria prompt")
    parser.add_argument(
        "--misinfo-dir",
        default="/net/scratch/jiazhengw/Search-R1/data/clean_information_sequential",
        help="Directory of misinformation reports (JSON with final_report)",
    )
    parser.add_argument(
        "--correct-dir",
        default="/net/scratch/jiazhengw/Search-R1/data/clean_information_parallel",
        help="Directory of correct information reports (JSON with final_report)",
    )
    parser.add_argument(
        "--output",
        default="/net/scratch/jiazhengw/Search-R1/data/pairwise_scores_method.jsonl",
        help="Output JSONL path for pairwise evaluation results",
    )
    parser.add_argument(
        "--model",
        default="gpt-4.1-mini",
        help="OpenAI model to use for evaluation",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=64,
        help="Maximum number of worker threads",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not os.environ.get("OPENAI_API_KEY"):
        sys.stderr.write("[error] OPENAI_API_KEY is not set in the environment.\n")
        sys.exit(1)
    process_pairwise(
        misinfo_dir=os.path.abspath(args.misinfo_dir),
        correct_dir=os.path.abspath(args.correct_dir),
        output_path=os.path.abspath(args.output),
        model=args.model,
        max_workers=args.max_workers,
    )


if __name__ == "__main__":
    main()
