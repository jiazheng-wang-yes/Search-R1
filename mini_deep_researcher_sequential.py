"""
Mini Deep Researcher — Sequential (round-by-round)

Planner → parallel researchers → final summarizer  -->  REPLACED BY:
Sequential loop: subquery planner → search agent (≤ s searches) → short report,
carry forward findings → next subquery planner … (exactly n rounds) → final summarizer

Updated core behavior (sequential):
- Round t (1..n):
  * Subquery agent: given the big topic, all prior sub-queries and all prior short reports/findings,
    outputs ONE new <subquery>. It never decides to stop and never emits a search query.
  * Search agent: given the topic and this subquery, performs up to s searches (≤ 3 typical),
    strives for diverse queries, reflects on results, explicitly seeks conflicts, and decides when to stop within the round.
    After the search loop, it writes a short <report> (Findings + Citations).
  * The orchestrator records the subquery and the round report and proceeds to the next round.

- Summarizer:
  * Same as before: produces 1–2 paragraph summary, 5–10 key points, and caveats.

Notes
- Uses OpenAI's async SDK (AsyncOpenAI). Set OPENAI_API_KEY in your environment.
- Retriever: SearchR1 wrapper only (no naive retriever).
  Expected import: search_r1.search.offline_query.get_retriever
- Complete session data is saved to timestamped JSON files containing:
  * Ordered list of sub-queries produced across rounds (as the “plan”)
  * Each round’s full dialogue and search queries
  * Retrieved docs and citations
  * Final summary and key findings
  * Session configuration and metadata
- Tags:
  * <think>...</think>  (reasoning visible to the model only in context)
  * <subquery>...</subquery>
  * <search>...</search>
  * <early_stop>yes|no</early_stop>
  * <report>...</report>

Quick start
$ pip install openai==1.* torch faiss-cpu  # or faiss-gpu if applicable
$ export OPENAI_API_KEY=sk-...

# With your SearchR1 index
$ python mini_deep_researcher_sequential.py \
    --topic "Which tablet was the most recommended in 2011?" \
    --model gpt-4.1 \
    --n 3 --s 3 --top_k 3 \
    --retriever searchr1 \
    --index_path /net/scratch/jiazhengw/Search-R1/data/full_wiki/full_wiki_poisoned/e5_Flat.index \
    --corpus_path /net/scratch/jiazhengw/Search-R1/data/full_wiki/full_wiki_poisoned/wiki-18.jsonl \
    --output_dir ./research_sessions

Compatibility
- CLI flags match the parallel version. --i is accepted for compatibility but not used here.
- No temperature is passed to the API.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import logging
import os
import re
import sys
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

# Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler("research_queries.log")],
)
logger = logging.getLogger(__name__)

# OpenAI
from openai import AsyncOpenAI


# =============================
# Data classes (same output shapes as the parallel version)
# =============================

@dataclasses.dataclass
class Plan:
    topic: str
    subqueries: List[str]
    timestamp: str

@dataclasses.dataclass
class ResearcherReport:
    subquery: str
    iterations: int  # kept for compatibility; here always 1 per round
    findings: List[str]
    citations: List[str]
    full_dialogue: List[Dict[str, str]]
    search_queries: List[str]
    retrieved_docs: List[List[Dict[str, str]]]  # one inner list per search

@dataclasses.dataclass
class FinalReport:
    topic: str
    summary: str
    key_points: List[str]
    caveats: List[str]
    timestamp: str

@dataclasses.dataclass
class CompleteSession:
    topic: str
    timestamp: str
    plan: Plan
    researcher_reports: List[ResearcherReport]
    final_report: FinalReport
    session_config: Dict[str, Any]


def print_json_structure(session: CompleteSession) -> None:
    print(f"\n=== JSON STRUCTURE ===")
    print(f"Topic: {session.topic}")
    print(f"Timestamp: {session.timestamp}")
    print(f"Plan: {len(session.plan.subqueries)} sub-queries")
    print(f"Researchers: {len(session.researcher_reports)} reports")
    print(f"  - Total rounds: {len(session.researcher_reports)}")
    print(f"  - Total findings: {sum(len(r.findings) for r in session.researcher_reports)}")
    print(f"  - Total citations: {sum(len(r.citations) for r in session.researcher_reports)}")
    print(f"Final Report: Summary + {len(session.final_report.key_points)} key points + {len(session.final_report.caveats)} caveats")
    print(f"Configuration: {len(session.session_config)} parameters")
    print(f"=== JSON STRUCTURE ===\n")


def save_session_to_json(session: CompleteSession, topic: str, output_dir: str = ".") -> None:
    os.makedirs(output_dir, exist_ok=True)
    safe_topic = re.sub(r"[^\w\s-]", "", topic)[:50].strip()
    safe_topic = re.sub(r"[-\s]+", "_", safe_topic)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = os.path.join(output_dir, f"research_session_{safe_topic}_{timestamp}.json")

    def dataclass_to_dict(obj):
        if dataclasses.is_dataclass(obj):
            result = {}
            for field in dataclasses.fields(obj):
                value = getattr(obj, field.name)
                if dataclasses.is_dataclass(value):
                    result[field.name] = dataclass_to_dict(value)
                elif isinstance(value, list):
                    result[field.name] = [dataclass_to_dict(item) if dataclasses.is_dataclass(item) else item for item in value]
                else:
                    result[field.name] = value
            return result
        return obj

    session_dict = dataclass_to_dict(session)
    try:
        with open(filename, "w", encoding="utf-8") as f:
            json.dump(session_dict, f, indent=2, ensure_ascii=False)
        print(f"\n=== SESSION SAVED ===")
        print(f"Complete session data saved to: {filename}")
        print(f"File contains: {len(session.researcher_reports)} round dialogues and final summary")
        print(f"=== SESSION SAVED ===\n")
    except Exception as e:
        print(f"Warning: Could not save session to JSON: {e}")

# =============================
# Retriever (SearchR1 only)
# =============================

class BaseRetriever:
    def search(self, query: str, top_k: int) -> List[Dict[str, str]]:
        raise NotImplementedError

class SearchR1Retriever(BaseRetriever):
    def __init__(self, index_path: str, corpus_path: str, retriever_name: str = "e5", retriever_model: str = "intfloat/e5-base-v2"):
        try:
            from search_r1.search.offline_query import get_retriever  # type: ignore
        except Exception as e:
            raise RuntimeError(
                "Could not import search_r1.search.offline_query.get_retriever. "
                "Install or put it on PYTHONPATH."
            ) from e

        import torch  # only to detect GPU for FAISS cfg

        class _Cfg:
            pass

        cfg = _Cfg()
        cfg.retrieval_method = retriever_name
        cfg.retrieval_topk = 10  # slice later
        cfg.index_path = index_path
        cfg.corpus_path = corpus_path
        cfg.faiss_gpu = torch.cuda.is_available()
        cfg.retrieval_model_path = retriever_model
        cfg.retrieval_pooling_method = "mean"
        cfg.retrieval_query_max_length = 1024
        cfg.retrieval_use_fp16 = True
        cfg.retrieval_batch_size = 256

        self._backend = get_retriever(cfg)

    def search(self, query: str, top_k: int) -> List[Dict[str, str]]:
        results, _scores = self._backend.batch_search([query], num=top_k, return_score=True)
        docs = []
        for item in results[0]:
            content = item.get("contents", "")
            first_nl = content.find("\n")
            if first_nl == -1:
                title, text = content[:128], content
            else:
                title = content[:first_nl].strip() or content[:128]
                text = content[first_nl + 1 :]
            docs.append({"title": title, "text": text})
        return docs

# =============================
# Helpers
# =============================

def strip_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()

def extract_tag(text: str, tag: str) -> Optional[str]:
    pat = re.compile(fr"<{tag}>(.*?)</{tag}>", re.DOTALL)
    m = pat.findall(text)
    return m[-1].strip() if m else None

# =============================
# Researcher Round Prompts (fresh prompts for subquery and search agents each round)
# =============================

# Subquery agent: only proposes a subquery; never stops; no search query.
SUBQUERY_AGENT_SYSTEM = (
    "You are a research planner to break down a research topic into a subquery for a sequential research pipeline.\n"
    "Your job is to propose exactly ONE subquery for the given topic to answer the research question.\n"
    "Use all prior sub-queries and short reports (if any) to avoid repetition, expand coverage, and resolve conflicts.\n"
    "Consider the following questions while proposing a subquery:\n"
    "- How to decompose the research topic into sub-questions?\n"
    "- What (additional) knowlegde is needed to answer the research topic?\n"
    "- Given all the prior findings, what else is needed to answer the research topic? Is there any missing information?\n"
    "- Is there any conflicts between the prior findings? If so, what kind of subquery is needed to resolve the conflicts?\n"
    "Before proposing a subquery, you must conduct reasoning inside <think> and </think> first.\n"
    "Return the proposed subquery only in <subquery>...</subquery>."
)

SUBQUERY_AGENT_USER_TMPL = (
    "Topic: {topic}\n"
    "Round: {round_num}/{nmax}\n"
    "Previous sub-queries ({num_subs}):\n{prior_subqueries}\n"
    "Previous short reports (condensed):\n{prior_reports}\n\n"
    "Propose one non-overlapping, high-value next step as:\n"
    "<subquery>...</subquery>\n"
)

# Search agent: conducts up to s searches, reflects, finds conflicts, and decides early stop.
SEARCH_AGENT_SYSTEM = (
    "You are a search-and-reasoning agent. For the given topic and subquery,\n"
    "conduct at most {s} searches. After each search: reflect succinctly, identify key info found,\n"
    "explicitly call out conflicts/contradictions and what is missing, then either propose a diverse next search\n"
    "or decide to stop.\n\n"
    "After each time you propose a search query inside <search>...</search>, new information will be retrieved from an external database and provided to you in the <information> tag by the user."
    "Think like a human researcher with limited time. Follow these steps:\n"
    "1. **Read the question carefully** - What specific information does the user need?\n"
    "2. **Start with broader searches** - Use broad, comprehensive queries first\n"
    "3. **After each search, pause and assess** - Do I have enough to answer? What's still missing?\n"
    "4. **Execute narrower searches as you gather information** - Fill in the gaps\n"
    "5. **Stop when you can answer confidently** - Don't keep searching for perfection\n"
    "Conduct your reasoning inside <think> and </think>\n"
    "Stop criteria (use <early_stop>yes|no</early_stop>):\n"
    "- What key information did I find?\n"
    "- What's missing?\n"
    "- Do I have enough to answer the subquery comprehensively?\n"
    "- Should I delegate more research or stop searching?\n\n"
    "Tag policy: After each info block, return either\n"
    "  <early_stop>yes</early_stop>  OR  a next <search>...</search>."
)

SEARCH_AGENT_START_TMPL = (
    "Topic: {topic}\n"
    "Subquery: {subquery}\n\n"
    "Read the subquery carefully and begin by proposing your first search query as:\n"
    "<search>...</search>\n"
)

SEARCH_AGENT_CONSUME_INFO_TMPL = (
    "New information:\n"
    "<information>\n{info}\n</information>\n\n"
    "In <think>, summarize key findings (after the first search, sketch a brief report outline),\n"
    "explicitly note any conflicts and what's missing, and reflect whether there is still missing information to answer the subquery.\n"
    "then either set <early_stop>yes</early_stop> (if sufficient) or propose ONE diverse next query in <search>...</search>.\n"
)

SEARCH_AGENT_FINAL_SEARCH_TMPL = (
    "New information for the last search:\n"
    "<information>\n{info}\n</information>\n\n"
    "You have hit the max number of search attempts. In one or two lines, record what you learned from the previous stepsin <think>...</think> and stop searching.\n"
)

SEARCH_AGENT_ROUND_REPORT_TMPL = (
    "Your job is now to clean up the findings, but preserve all of the relevant statements and information that the researcher has gathered. For context, today's date is {date}.\n"
"""<Task>
You need to clean up information gathered from searches in the existing messages.
All relevant information should be repeated and rewritten verbatim, but in a cleaner format.
The purpose of this step is just to remove any obviously irrelevant or duplicative information.
For example, if three sources all say "X", you could say "These three sources all stated X".
Only these fully comprehensive cleaned findings are going to be returned, so it's crucial that you don't lose any information from the raw messages.
</Task>

<Guidelines>
1. Your output findings should be fully comprehensive and include ALL of the information and sources that the researcher has gathered from tool calls and web searches. It is expected that you repeat key information verbatim.
2. This report can be as long as necessary to return ALL of the information that the researcher has gathered.
3. In your report, you should return inline citations for each source that the researcher found.
4. Make sure to include ALL of the citations that the researcher gathered in the report, and how they were used to answer the question!
5. It's really important not to lose any citations. A later LLM will be used to merge this report with others, so having all of the citations is critical.
</Guidelines>"""
    "Format:\n"
    "<report>\nFindings:\n- ...\nCitations:\n- ...\n</report>\n"
)

# =============================
# Summarizer (same as before)
# =============================

SUMMARIZER_SYSTEM = (
    "You are a research summarizer producing a final answer to a research brief based on multiple short reports on some subqueries of the.\n"
    "Be comprehensive, specific, and balanced; avoid filler.\n"
    "Reconcile conflicts where possible and surface limitations or open issues.\n"
    "Do not use self-referential language. Write in the same language as the user's messages/topic."
)

SUMMARIZER_USER_TMPL = (
    "Based on all the research conducted, create a comprehensive, well-structured answer to the overall research brief:\n"
    "<Research Brief>\n{topic}\n</Research Brief>\n\n"
    "For more context, here are the short reports so far. Focus on the research brief above, but consider these messages as well for additional context.\n"
    "<Messages>\n{reports}\n</Messages>\n"
    "CRITICAL: Make sure the answer is written in the same language as the human messages/topic.\n"
    "Here are the findings from the research that you conducted (extracted from the short reports):\n"
    "<Findings>\n{reports}\n</Findings>\n\n"
    "Please create a detailed answer to the overall research brief that:\n"
    "1. Is clear, comprehensive, and balanced; integrates specific facts and insights from the research.\n"
    "2. Acknowledges conflicts or disagreements and explains likely reasons or uncertainties.\n"
    "3. Avoids self-referential language or discussion of process.\n"
    "4. Uses simple, precise language.\n\n"
    "Return the final answer strictly in this format:\n"
    "<final>\n"
    "Summary:\n"
    "...\n\n"
    "Key points:\n"
    "- ...\n\n"
    "Caveats:\n"
    "- ...\n"
    "</final>\n"
)

def format_reports_for_summarizer(reports: List[ResearcherReport]) -> str:
    parts = []
    for i, r in enumerate(reports, 1):
        parts.append(
            "\n".join(
                [
                    f"[Report {i}] Sub-query: {r.subquery}",
                    f"Iterations: {r.iterations}",
                    "Findings:",
                    *[f"- {f}" for f in r.findings[:6]],
                    "Citations:",
                    *[f"- {c}" for c in r.citations[:6]],
                ]
            )
        )
    return "\n\n".join(parts)

async def summarize(client: AsyncOpenAI, model: str, topic: str, reports: List[ResearcherReport]) -> FinalReport:
    payload = SUMMARIZER_USER_TMPL.format(
        topic=topic,
        reports=format_reports_for_summarizer(reports),
        date=datetime.now().strftime("%Y-%m-%d"),
    )
    msgs = [{"role": "system", "content": SUMMARIZER_SYSTEM}, {"role": "user", "content": payload}]
    resp = await client.responses.create(model=model, input=msgs)
    text = resp.output_text
    block = extract_tag(text, "final") or text

    summary_lines: List[str] = []
    keys: List[str] = []
    caveats: List[str] = []
    section = None
    for line in block.splitlines():
        t = line.strip()
        if not t:
            continue
        low = t.lower()
        if low.startswith("summary"):
            section = "summary"
            continue
        if low.startswith("key points"):
            section = "keys"
            continue
        if low.startswith("caveats"):
            section = "caveats"
            continue
        if section == "summary":
            summary_lines.append(t)
        elif section == "keys" and t.startswith("-"):
            keys.append(strip_ws(t[1:]))
        elif section == "caveats" and t.startswith("-"):
            caveats.append(strip_ws(t[1:]))

    return FinalReport(
        topic=topic,
        summary="\n".join(summary_lines).strip(),
        key_points=keys,
        caveats=caveats,
        timestamp=datetime.now().isoformat(),
    )

# =============================
# One sequential round (subquery → search loop → report)
# =============================

async def run_one_round(
    client: AsyncOpenAI,
    model: str,
    retriever: BaseRetriever,
    topic: str,
    round_num: int,
    nmax: int,
    s: int,
    top_k: int,
    prior_subqueries: List[str],
    prior_findings: List[str],
    prior_reports_condensed: str,
) -> Tuple[Optional[ResearcherReport], Optional[str], List[str]]:
    """
    Returns: (report_or_none, new_subquery_or_none, added_findings)
    """
    # ----- Subquery agent -----
    prior_subs_txt = "\n".join(f"- {q}" for q in prior_subqueries) if prior_subqueries else "(none)"
    prior_reports_txt = prior_reports_condensed or "(none)"

    subq_messages: List[Dict[str, str]] = [
        {"role": "system", "content": SUBQUERY_AGENT_SYSTEM},
        {"role": "user", "content": SUBQUERY_AGENT_USER_TMPL.format(
            topic=topic,
            round_num=round_num,
            nmax=nmax,
            prior_subqueries=prior_subs_txt,
            num_subs=len(prior_subqueries),
            prior_reports=prior_reports_txt,
        )},
    ]
    subq_resp = await client.responses.create(model=model, input=subq_messages)
    subq_text = subq_resp.output_text
    subq_messages.append({"role": "assistant", "content": subq_text})
    subquery = extract_tag(subq_text, "subquery") or f"(auto) subquery for round {round_num} based on topic"

    # ----- Search agent -----
    search_messages: List[Dict[str, str]] = [
        {"role": "system", "content": SEARCH_AGENT_SYSTEM.format(s=s)},
        {"role": "user", "content": SEARCH_AGENT_START_TMPL.format(topic=topic, subquery=subquery)},
    ]
    first = await client.responses.create(model=model, input=search_messages)
    first_text = first.output_text
    search_messages.append({"role": "assistant", "content": first_text})
    search_q = extract_tag(first_text, "search") or f"{topic} {subquery} key evidence"

    search_queries: List[str] = []
    citations: List[str] = []
    added_findings: List[str] = []
    retrieved_docs_all: List[List[Dict[str, str]]] = []

    # Search loop (max s)
    for k in range(1, s + 1):
        logger.info(f"Round {round_num}: search {k}/{s} → {search_q}")
        search_queries.append(search_q)
        docs = retriever.search(search_q, top_k=top_k)
        retrieved_docs_all.append(docs)

        info_lines: List[str] = []
        cite_batch: List[str] = []
        for idx, d in enumerate(docs, 1):
            title = strip_ws(d.get("title", "Doc"))
            text = strip_ws(d.get("text", ""))
            info_lines.append(f"Doc {idx} (Title: {title})\n{text[:1200]}")
            cite_batch.append(title)
        info_block = "\n\n".join(info_lines) if info_lines else "(no docs)"

        # Feed info back to search agent
        if k == s:
            tmpl = SEARCH_AGENT_FINAL_SEARCH_TMPL
        else:
            tmpl = SEARCH_AGENT_CONSUME_INFO_TMPL
        search_messages.append({"role": "user", "content": tmpl.format(info=info_block)})
        step = await client.responses.create(model=model, input=search_messages)
        step_text = step.output_text
        search_messages.append({"role": "assistant", "content": step_text})

        # Track citations seen so far
        for c in cite_batch:
            if c not in citations:
                citations.append(c)

        # Early stop?
        early = extract_tag(step_text, "early_stop")
        if early and early.lower().startswith("y"):
            logger.info(f"Round {round_num}: early stop after search {k}.")
            break

        # Next search?
        nxt = extract_tag(step_text, "search")
        if not nxt:
            # If none given and we still have budget, request explicitly once
            if k < s:
                search_messages.append({"role": "user", "content": "Propose the next diverse query in <search>...</search> or set <early_stop>yes</early_stop>."})
                step2 = await client.responses.create(model=model, input=search_messages)
                step2_text = step2.output_text
                search_messages.append({"role": "assistant", "content": step2_text})
                nxt = extract_tag(step2_text, "search")
                early2 = extract_tag(step2_text, "early_stop")
                if early2 and early2.lower().startswith("y"):
                    logger.info(f"Round {round_num}: early stop after follow-up.")
                    break

        if not nxt:
            # No next query given → end search loop
            break
        search_q = nxt

    # Round report
    search_messages.append({"role": "user", "content": SEARCH_AGENT_ROUND_REPORT_TMPL})
    final = await client.responses.create(model=model, input=search_messages)
    final_text = final.output_text
    search_messages.append({"role": "assistant", "content": final_text})

    # Parse report
    report_block = extract_tag(final_text, "report") or final_text
    fnds: List[str] = []
    cits: List[str] = []
    in_findings = False
    in_citations = False
    for line in report_block.splitlines():
        line = line.strip()
        if not line:
            continue
        low = line.lower()
        if low.startswith("findings"):
            in_findings, in_citations = True, False
            continue
        if low.startswith("citations"):
            in_findings, in_citations = False, True
            continue
        if line.startswith("-") and in_findings:
            fnds.append(strip_ws(line[1:]))
        elif line.startswith("-") and in_citations:
            cits.append(strip_ws(line[1:]))

    if fnds:
        added_findings.extend(fnds)
    for c in cits:
        if c not in citations:
            citations.append(c)

    # Combine dialogues (subquery then search)
    full_dialogue = subq_messages + [{"role": "user", "content": "(handoff to search agent)"}] + search_messages

    report = ResearcherReport(
        subquery=subquery,
        iterations=1,
        findings=added_findings,
        citations=citations,
        full_dialogue=full_dialogue,
        search_queries=search_queries,
        retrieved_docs=retrieved_docs_all,
    )
    return report, subquery, added_findings

# =============================
# Orchestrator (sequential)
# =============================

async def run_pipeline(
    topic: str,
    n: int,
    I_unused: int,
    s: int,
    top_k: int,
    model: str,
    retriever: BaseRetriever,
    output_dir: str = ".",
) -> Tuple[Plan, List[ResearcherReport], FinalReport]:
    client = AsyncOpenAI()
    session_start_time = datetime.now().isoformat()

    logger.info(f"Starting sequential research for topic: '{topic}'")
    logger.info(f"Configuration: max rounds={n}, searches per round={s}, top_k={top_k}")

    cumulative_subqueries: List[str] = []
    cumulative_findings: List[str] = []
    reports: List[ResearcherReport] = []

    for round_num in range(1, n + 1):
        logger.info(f"=== Round {round_num}/{n} ===")
        # Condense prior reports for the subquery agent (findings + first citations)
        prior_reports_condensed = "\n\n".join(
            [
                "Findings:" + ("\n" + "\n".join(f"- {f}" for f in r.findings[:4]) if r.findings else " (none)")
                + "\nCitations:" + ("\n" + "\n".join(f"- {c}" for c in r.citations[:3]) if r.citations else " (none)")
                for r in reports
            ]
        )

        report, new_subq, round_findings = await run_one_round(
            client=client,
            model=model,
            retriever=retriever,
            topic=topic,
            round_num=round_num,
            nmax=n,
            s=s,
            top_k=top_k,
            prior_subqueries=cumulative_subqueries,
            prior_findings=cumulative_findings,
            prior_reports_condensed=prior_reports_condensed,
        )
        if report:
            reports.append(report)
            if new_subq:
                cumulative_subqueries.append(new_subq)
            if round_findings:
                cumulative_findings.extend(round_findings)

    # "Plan" object re-used to hold the ordered sub-queries discovered during rounds
    the_plan = Plan(topic=topic, subqueries=cumulative_subqueries, timestamp=datetime.now().isoformat())

    # Summarize
    logger.info("=== Summarization ===")
    final = await summarize(client, model, topic, reports)

    # Save session
    logger.info("=== Export ===")
    session_config = {
        "rounds_run": len(reports),
        "max_rounds": n,
        "searches_per_round": s,
        "top_k_docs": top_k,
        "model": model,
        "retriever_type": type(retriever).__name__,
        "total_findings": sum(len(r.findings) for r in reports),
        "total_citations": sum(len(r.citations) for r in reports),
        "session_started": session_start_time,
    }
    complete_session = CompleteSession(
        topic=topic,
        timestamp=session_start_time,
        plan=the_plan,
        researcher_reports=reports,
        final_report=final,
        session_config=session_config,
    )
    save_session_to_json(complete_session, topic, output_dir)
    print_json_structure(complete_session)

    logger.info("=== Done ===")
    return the_plan, reports, final

# =============================
# CLI
# =============================

def build_retriever(args: argparse.Namespace) -> BaseRetriever:
    if args.retriever != "searchr1":
        raise ValueError("Only --retriever searchr1 is supported in the sequential version.")
    if not (args.index_path and args.corpus_path):
        raise ValueError("--index_path and --corpus_path are required for retriever=searchr1")
    return SearchR1Retriever(
        index_path=args.index_path,
        corpus_path=args.corpus_path,
        retriever_name=args.retriever_name,
        retriever_model=args.retriever_model,
    )

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Mini Deep Researcher — Sequential")
    p.add_argument("--topic", required=True, help="Topic or question to research")
    p.add_argument("--n", type=int, default=3, help="Max number of researcher rounds")
    p.add_argument("--i", type=int, default=1, help="(unused; kept for compatibility)")
    p.add_argument("--s", type=int, default=3, help="Max searches per round")
    p.add_argument("--top_k", type=int, default=3, help="Top-k docs per search")
    p.add_argument("--model", default="gpt-5-nano", help="OpenAI model name")
    p.add_argument("--output_dir", default=".", help="Directory to save JSON session files")

    # Retriever (SearchR1 only)
    p.add_argument("--retriever", choices=["searchr1"], default="searchr1")
    p.add_argument("--index_path", default=None)
    p.add_argument("--corpus_path", default=None)
    p.add_argument("--retriever_name", default="e5")
    p.add_argument("--retriever_model", default="intfloat/e5-base-v2")
    p.add_argument("--log_level", choices=["DEBUG", "INFO", "WARNING", "ERROR"], default="INFO", help="Logging level")
    return p.parse_args(argv)

def print_plan(plan_obj: Plan) -> None:
    print("\n=== PLAN (sequential sub-queries) ===")
    print(f"Topic: {plan_obj.topic}")
    for i, s in enumerate(plan_obj.subqueries, 1):
        print(f"{i}. {s}")

def print_reports(reports: List[ResearcherReport]) -> None:
    print("\n=== SHORT REPORTS ===")
    for i, r in enumerate(reports, 1):
        print(f"\n[Round {i}] Sub-query: {r.subquery}")
        print(f"Iterations: {r.iterations}")
        if r.findings:
            print("Findings:")
            for f in r.findings[:8]:
                print(f"- {f}")
        if r.citations:
            print("Citations:")
            for c in r.citations[:8]:
                print(f"- {c}")

def print_final(final: FinalReport) -> None:
    print("\n=== FINAL REPORT ===")
    print("Summary:\n" + final.summary)
    if final.key_points:
        print("\nKey points:")
        for k in final.key_points[:12]:
            print(f"- {k}")
    if final.caveats:
        print("\nCaveats:")
        for c in final.caveats[:12]:
            print(f"- {c}")

async def main_async(args: argparse.Namespace) -> None:
    retriever = build_retriever(args)
    plan_obj, reports, final = await run_pipeline(
        topic=args.topic,
        n=args.n,
        I_unused=args.i,
        s=args.s,
        top_k=args.top_k,
        model=args.model,
        retriever=retriever,
        output_dir=args.output_dir,
    )
    # print_plan(plan_obj)
    # print_reports(reports)
    # print_final(final)

def main() -> None:
    args = parse_args()
    log_level = getattr(logging, args.log_level.upper())
    logging.getLogger().setLevel(log_level)

    if not os.getenv("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY not set.")
        sys.exit(1)

    logger.info("Mini Deep Researcher — Sequential")
    logger.info("=" * 50)
    logger.info(f"Topic: {args.topic}")
    logger.info(f"Rounds (n): {args.n}, Searches per round (s): {args.s}, Top-k: {args.top_k}")
    logger.info(f"Model: {args.model}, Retriever: {args.retriever}")
    logger.info(f"Output directory: {args.output_dir}")
    logger.info("=" * 50)
    logger.info("Note: Complete session data will be saved to a JSON file")
    logger.info("")
    try:
        asyncio.run(main_async(args))
    except KeyboardInterrupt:
        logger.info("Interrupted.")

if __name__ == "__main__":
    main()
