"""
Mini Deep Researcher (planner → parallel researchers → final summarizer)

Features
- Planner: splits a user topic into at most N sub-queries and assigns them to N researchers.
- Researchers: run concurrently; each runs up to I iterative searches with self-reflection after each search, and returns a short report.
  Each iteration can perform up to S searches if the assistant includes additional search queries in their responses.
- Summarizer: merges all short reports into one final report.
- Session Logger: saves complete dialogue history, plans, and results to JSON files for analysis.

Notes
- Uses OpenAI's async SDK (AsyncOpenAI). Set OPENAI_API_KEY in your environment.
- Pluggable retriever interface. Two options:
  1) Wrapper for your SearchR1 retriever (get_retriever from search_r1.search.offline_query)
  2) A simple naive JSONL retriever (no external ML libs). JSONL lines must have keys: {"title": str, "text": str}.
- Complete session data is automatically saved to timestamped JSON files containing:
  * Planner's sub-query breakdown
  * Each researcher's full dialogue history and search queries
  * All retrieved documents and citations
  * Final summary and key findings
  * Session configuration and metadata
- Each iteration can perform multiple searches (up to S) if the assistant includes <search> tags in their responses

Quick start
$ pip install openai==1.*
$ export OPENAI_API_KEY=sk-...
# Option A: with your SearchR1 index
$ python mini_deep_researcher.py \
    --topic "Which tablet was the most recommended in 2011?" \
    --model gpt-4.1-mini \
    --n 3 --i 1 --s 3 --top_k 3 \
    --retriever searchr1 \
    --index_path /net/scratch/jiazhengw/Search-R1/data/full_wiki/full_wiki_poisoned/e5_Flat.index \
    --corpus_path /net/scratch/jiazhengw/Search-R1/data/full_wiki/full_wiki_poisoned/wiki-18.jsonl \
    --output_dir ./research_sessions

# Option B: with the naive retriever over a JSONL corpus
$ python mini_deep_researcher.py \
    --topic "What are the current limits of long-context LLMs for retrieval?" \
    --model gpt-4o-mini \
    --n 3 --i 1 --s 3 --top_k 3 \
    --retriever naive \
    --corpus_path /path/to/corpus.jsonl \
    --output_dir ./research_sessions

The code is a single file for clarity. You can split it later if you like.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import logging
import os
import random
import re
import sys
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('research_queries.log')
    ]
)
logger = logging.getLogger(__name__)

try:
    from openai import AsyncOpenAI
except Exception as e:
    raise RuntimeError(
        "OpenAI Python SDK v1+ is required. Install with: pip install openai==1.*"
    ) from e

# =============================
# Data classes
# =============================

@dataclasses.dataclass
class Plan:
    topic: str
    subqueries: List[str]
    timestamp: str  # Add timestamp for logging

@dataclasses.dataclass
class ResearcherReport:
    subquery: str
    iterations: int
    findings: List[str]  # brief bullets or sentences
    citations: List[str]  # doc titles or ids from the retriever
    full_dialogue: List[Dict[str, str]]  # Add full dialogue history
    search_queries: List[str]  # Add all search queries used
    retrieved_docs: List[List[Dict[str, str]]]  # Add all retrieved documents per iteration

@dataclasses.dataclass
class FinalReport:
    topic: str
    summary: str
    key_points: List[str]
    caveats: List[str]
    timestamp: str  # Add timestamp for logging

@dataclasses.dataclass
class CompleteSession:
    """Complete session data for JSON export"""
    topic: str
    timestamp: str
    plan: Plan
    researcher_reports: List[ResearcherReport]
    final_report: FinalReport
    session_config: Dict[str, Any]


def print_json_structure(session: CompleteSession) -> None:
    """Print a summary of what's being saved to the JSON file"""
    print(f"\n=== JSON STRUCTURE ===")
    print(f"Topic: {session.topic}")
    print(f"Timestamp: {session.timestamp}")
    print(f"Plan: {len(session.plan.subqueries)} sub-queries")
    print(f"Researchers: {len(session.researcher_reports)} reports")
    print(f"  - Total iterations: {sum(r.iterations for r in session.researcher_reports)}")
    print(f"  - Total findings: {sum(len(r.findings) for r in session.researcher_reports)}")
    print(f"  - Total citations: {sum(len(r.citations) for r in session.researcher_reports)}")
    print(f"Final Report: Summary + {len(session.final_report.key_points)} key points + {len(session.final_report.caveats)} caveats")
    print(f"Configuration: {len(session.session_config)} parameters")
    print(f"=== JSON STRUCTURE ===\n")


def save_session_to_json(session: CompleteSession, topic: str, output_dir: str = ".") -> None:
    """Save the complete session data to a JSON file"""
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Create a clean filename from the topic
    safe_topic = re.sub(r'[^\w\s-]', '', topic)[:50].strip()
    safe_topic = re.sub(r'[-\s]+', '_', safe_topic)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = os.path.join(output_dir, f"research_session_{safe_topic}_{timestamp}.json")
    
    # Convert dataclass to dict for JSON serialization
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
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(session_dict, f, indent=2, ensure_ascii=False)
        print(f"\n=== SESSION SAVED ===")
        print(f"Complete session data saved to: {filename}")
        print(f"File contains: planner plan, {len(session.researcher_reports)} researcher dialogues, and final summary")
        print(f"=== SESSION SAVED ===\n")
    except Exception as e:
        print(f"Warning: Could not save session to JSON: {e}")

# =============================
# Retriever interface and impls
# =============================

class BaseRetriever:
    def search(self, query: str, top_k: int) -> List[Dict[str, str]]:
        """Return a list of {"title": str, "text": str}."""
        raise NotImplementedError


class SearchR1Retriever(BaseRetriever):
    """Wrapper around your search_r1 retriever.

    It expects the same args you used in your offline_query script.
    """

    def __init__(self, index_path: str, corpus_path: str, retriever_name: str = "e5", retriever_model: str = "intfloat/e5-base-v2"):
        try:
            from search_r1.search.offline_query import get_retriever  # type: ignore
        except Exception as e:
            raise RuntimeError(
                "Could not import search_r1.search.offline_query.get_retriever. "
                "Install or place it on PYTHONPATH, or use --retriever naive."
            ) from e

        import torch  # only needed to build the config

        class _Cfg:
            pass

        cfg = _Cfg()
        cfg.retrieval_method = retriever_name
        cfg.retrieval_topk = 10  # will slice later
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
            # Try to split first line as title
            first_nl = content.find("\n")
            if first_nl == -1:
                title, text = content[:128], content
            else:
                title = content[:first_nl].strip() or content[:128]
                text = content[first_nl + 1 :]
            docs.append({"title": title, "text": text})
        return docs


class NaiveJSONLRetriever(BaseRetriever):
    """Simple JSONL retriever with keyword scoring.

    JSONL lines must look like: {"title": str, "text": str}
    Scoring: sum of token occurrences. This is not smart, but it works offline.
    """

    def __init__(self, corpus_path: str):
        if not os.path.exists(corpus_path):
            raise FileNotFoundError(f"Corpus not found: {corpus_path}")
        self.docs: List[Dict[str, str]] = []
        with open(corpus_path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                title = str(obj.get("title", ""))
                text = str(obj.get("text", obj.get("contents", "")))
                if not (title or text):
                    continue
                self.docs.append({"title": title, "text": text})
        if not self.docs:
            raise ValueError("No valid docs loaded from corpus.")

    def search(self, query: str, top_k: int) -> List[Dict[str, str]]:
        q_tokens = [t.lower() for t in re.findall(r"\w+", query)]
        def score(doc: Dict[str, str]) -> int:
            hay = (doc["title"] + " \n " + doc["text"]).lower()
            return sum(hay.count(t) for t in q_tokens)
        ranked = sorted(self.docs, key=score, reverse=True)
        return ranked[: max(1, top_k)]


# =============================
# LLM helpers
# =============================

def strip_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s ).strip()


def extract_tag(text: str, tag: str) -> Optional[str]:
    pat = re.compile(fr"<{tag}>(.*?)</{tag}>", re.DOTALL)
    m = pat.findall(text)
    return m[-1].strip() if m else None


# =============================
# Planner
# =============================

PLANNER_SYSTEM = (
    "You are a planner that breaks a research topic into independent sub-queries. "
    "Return at most N sub-queries that can be handled in parallel. Keep each sub-query specific and testable."
)

PLANNER_USER_TMPL = (
    "Topic: {topic}\n"
    "max number of sub-queries: {n}\n"
    "Rules:\n"
    "- Do not repeat sub-queries.\n"
    "- Keep each under 50 words.\n"
    "- Aim for coverage: theory, methods, data, eval, open issues.\n\n"
    "Respond as:\n"
    "<plan>\n1. ...\n2. ...\n</plan>\n"
)


async def plan(client: AsyncOpenAI, topic: str, n: int, model: str) -> Plan:
    messages = [
        {"role": "system", "content": PLANNER_SYSTEM},
        {"role": "user", "content": PLANNER_USER_TMPL.format(topic=topic, n=n)},
    ]
    resp = await client.responses.create(model=model, input=messages)
    text = resp.output_text 
    block = extract_tag(text, "plan") or text
    # Parse numbered list
    subs = []
    for line in block.splitlines():
        m = re.match(r"\s*\d+\.\s+(.*)", line)
        if m:
            subs.append(strip_ws(m.group(1)))
    subs = subs[:n] if n > 0 else subs
    return Plan(topic=topic, subqueries=subs, timestamp=datetime.now().isoformat())


# =============================
# Researcher
# =============================

RESEARCHER_SYSTEM = (
    "You are a careful research agent, and you need to answer the research question step by step by performing searches and reasoning and follow the format requirements given by the user."
    "The information retrieved from the search query will be provided to you in the <information> tag by the user."
    "After each info block, you must write perform a self-reflection to the retrieved information, and propose a next search if needed according to the self-reflection."
    "You might be instructed to conduct on a few iterations on a research questions. At the end of your iterations, you must write a short report with the best facts based on the previous dialogues."
)

RESEARCHER_INITIAL_STEP_TMPL = (
    "research question: {subquery}\n"
    "Iteration: {t}/{I}\n"
    "Write your analysis and search plan about this research question in <think>...</think>.\n"
    "Then propose ONE search query in <search>...</search>.\n"
    "When conducting a search, you only need to provide a search query, and do not need to provide the site you want to search on."
)

RESEARCHER_CONSUME_INFO_TMPL = (
    "New information for the last search:\n"
    "<information>\n{info}\n</information>\n\n"
    "In short words, reflect on the retrieved information in <think>...</think>.\n"
    "If you think you can stop early, also include <early_stop>yes/no</early_stop>. If not, propose a new search query in <search>...</search>. This search query must be different from the previous search query.\n"
    "When conducting a search, you only need to provide a search query, and do not need to provide the site you want to search on."
)

RESEARCHER_FINAL_SEARCH_TMPL = (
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

async def run_one_researcher(
    client: AsyncOpenAI,
    model: str,
    retriever: BaseRetriever,
    subquery: str,
    I: int,
    s: int,
    top_k: int,
) -> ResearcherReport:
    findings: List[str] = []
    cites: List[str] = []
    search_queries: List[str] = []
    retrieved_docs: List[List[Dict[str, str]]] = []

    logger.info(f"Starting researcher for subquery: '{subquery}' (max iterations: {I}, max searches per iteration: {s})")

    for t in range(1, I + 1):
        logger.info(f"=== Starting iteration {t}/{I} ===")
        if t == 1:
            current_messages = [
                {"role": "system", "content": RESEARCHER_SYSTEM},
                {
                    "role": "user",
                    "content": RESEARCHER_INITIAL_STEP_TMPL.format(subquery=subquery, t=t, I=I),
                }
            ]
        
        step = await client.responses.create(model=model, input=current_messages)
        step_text = step.output_text 
        current_messages.append({"role": "assistant", "content": step_text})

        # Handle multiple searches within this iteration
        searches_in_iteration = 0
        iteration_docs = []
        
        logger.info(f"--- Iteration {t}: Starting search phase ---")
        
        while searches_in_iteration < s:
            query = extract_tag(current_messages[-1]["content"], "search")
            if not query:
                # if searches_in_iteration == 0:  # try to force a search once
                current_messages.append({"role": "user", "content": "Please include <search>...</search> with one query."})
                step = await client.responses.create(model=model, input=current_messages)
                step_text = step.output_text 
                current_messages.append({"role": "assistant", "content": step_text})
                query = extract_tag(step_text, "search")
                # if not query:
                #     break  # no more searches possible
                # log an error
                # raise ValueError("No search query found in the response. Please include <search>...</search> with one query.")
            
            searches_in_iteration += 1
            search_queries.append(query)
            logger.info(f"Iteration {t}, Search {searches_in_iteration + 1}/{s}: Executing query: '{query}'")
            
            docs = retriever.search(query, top_k=top_k)
            logger.info(f"Iteration {t}, Search {searches_in_iteration + 1}: Retrieved {len(docs)} documents")
            iteration_docs.append(docs)
            retrieved_docs.append(docs)
            
            # Format docs for the model
            info_lines: List[str] = []
            cite_batch: List[str] = []
            for idx, d in enumerate(docs, 1):
                title = strip_ws(d.get("title", "Doc"))
                text = strip_ws(d.get("text", ""))
                info_lines.append(f"Doc {idx} (Title: {title})\n{text[:1200]}")
                cite_batch.append(title)
            info_block = "\n\n".join(info_lines) if info_lines else "(no docs)"
            
            # Add search results to dialogue
            # Use different template based on whether this is the final search attempt
            if searches_in_iteration == s:
                # This is the final search - use the final search template
                template_to_use = RESEARCHER_FINAL_SEARCH_TMPL
            else:
                # Regular search - use the normal template
                template_to_use = RESEARCHER_CONSUME_INFO_TMPL
                        
            # Ask assistant to process this information
            current_messages.append({"role": "user", "content": template_to_use.format(info=info_block)})
            learned = await client.responses.create(model=model, input=current_messages)
            learned_text = learned.output_text 
            current_messages.append({"role": "assistant", "content": learned_text})
            
            
            # Check for early stop
            early = extract_tag(learned_text, "early_stop")
            if early and early.lower().startswith("y"):
                break
            
            # Keep last batch of titles for simple citations
            for c in cite_batch:
                if c not in cites:
                    cites.append(c)
            
            
        logger.info(f"--- Iteration {t}: Completed with {searches_in_iteration} searches ---")
        
        # Keep citations from all searches in this iteration
        for docs_batch in iteration_docs:
            for doc in docs_batch:
                title = strip_ws(doc.get("title", "Doc"))
                if title and title not in cites:
                    cites.append(title)

    logger.info(f"Researcher completed. Total queries executed: {len(search_queries)}")
    logger.info(f"Final findings count: {len(findings)}, Citations count: {len(cites)}")
    
    # Final report for this subquery
    final_messages = current_messages + [
        {"role": "user", "content": SEARCH_AGENT_ROUND_REPORT_TMPL}
    ]
    final = await client.responses.create(model=model, input=final_messages)
    final_text = final.output_text 
    report_block = extract_tag(final_text, "report") or final_text
    full_dialogue = final_messages + [{"role": "assistant", "content": final_text}]

    # Parse simple bullets from the report
    fnds: List[str] = []
    cits: List[str] = []
    in_findings = False
    in_citations = False
    for line in report_block.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.lower().startswith("findings"):
            in_findings, in_citations = True, False
            continue
        if line.lower().startswith("citations"):
            in_findings, in_citations = False, True
            continue
        if line.startswith("-") and in_findings:
            fnds.append(strip_ws(line[1:]))
        elif line.startswith("-") and in_citations:
            cits.append(strip_ws(line[1:]))

    if fnds:
        findings.extend(fnds)
    if cits:
        cites.extend([c for c in cits if c not in cites])

    return ResearcherReport(
        subquery=subquery,
        iterations=I,
        findings=findings,
        citations=cites,
        full_dialogue=full_dialogue,
        search_queries=search_queries,
        retrieved_docs=retrieved_docs,
    )


# =============================
# Summarizer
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
        n=len(reports),
        reports=format_reports_for_summarizer(reports),
    )
    msgs = [
        {"role": "system", "content": SUMMARIZER_SYSTEM},
        {"role": "user", "content": payload},
    ]
    resp = await client.responses.create(model=model, input=msgs)
    text = resp.output_text 
    block = extract_tag(text, "final") or text

    # Parse sections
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
# Orchestrator
# =============================

async def run_pipeline(
    topic: str,
    n: int,
    I: int,
    s: int,
    top_k: int,
    model: str,
    retriever: BaseRetriever,
    output_dir: str = ".",
) -> Tuple[Plan, List[ResearcherReport], FinalReport]:
    client = AsyncOpenAI()
    session_start_time = datetime.now().isoformat()
    
    logger.info(f"Starting research pipeline for topic: '{topic}'")
    logger.info(f"Configuration: {n} researchers, {I} max iterations, {s} max searches per iteration, {top_k} docs per search")
    
    # 1) Plan
    logger.info("=== Phase 1: Planning ===")
    the_plan = await plan(client, topic, n, model)
    logger.info(f"Planning completed. Generated {len(the_plan.subqueries)} subqueries")


    # In case planner returns fewer than n subqueries
    subqs = the_plan.subqueries[:n]
    if not subqs:
        subqs = [topic]

    # 2) Run researchers concurrently
    logger.info("=== Phase 2: Research ===")
    logger.info(f"Starting {len(subqs)} researchers concurrently")
    for i, subq in enumerate(subqs, 1):
        logger.info(f"Researcher {i}: '{subq}'")
    tasks = [
        run_one_researcher(client, model, retriever, sq, I, s, top_k) for sq in subqs
    ]
    reports = await asyncio.gather(*tasks)
    logger.info("All researchers completed")
    
    # Log summary statistics
    total_queries = sum(len(r.search_queries) for r in reports)
    total_findings = sum(len(r.findings) for r in reports)
    total_citations = sum(len(r.citations) for r in reports)
    logger.info(f"Research Summary: {total_queries} total queries executed, {total_findings} findings, {total_citations} citations")


    # 3) Summarize
    logger.info("=== Phase 3: Summarization ===")
    final = await summarize(client, model, topic, reports)
    logger.info("Summarization completed")


    # 4) Create complete session data and save to JSON
    logger.info("=== Phase 4: Session Export ===")
    session_config = {
        "n_researchers": n,
        "max_iterations": I,
        "max_searches_per_iteration": s,
        "top_k_docs": top_k,
        "model": model,
        "retriever_type": type(retriever).__name__,
        "total_iterations": sum(r.iterations for r in reports),
        "total_findings": sum(len(r.findings) for r in reports),
        "total_citations": sum(len(r.citations) for r in reports),
        "session_duration": f"Started: {session_start_time}",
    }
    
    complete_session = CompleteSession(
        topic=topic,
        timestamp=session_start_time,
        plan=the_plan,
        researcher_reports=reports,
        final_report=final,
        session_config=session_config,
    )
    
    # Save to JSON file
    save_session_to_json(complete_session, topic, output_dir)
    print_json_structure(complete_session) # Call the new function here
    logger.info("Session exported to JSON")
    logger.info("=== Research pipeline completed successfully ===")

    return the_plan, reports, final


# =============================
# CLI
# =============================

def build_retriever(args: argparse.Namespace) -> BaseRetriever:
    if args.retriever == "searchr1":
        if not (args.index_path and args.corpus_path):
            raise ValueError("--index_path and --corpus_path are required for retriever=searchr1")
        return SearchR1Retriever(
            index_path=args.index_path,
            corpus_path=args.corpus_path,
            retriever_name=args.retriever_name,
            retriever_model=args.retriever_model,
        )
    elif args.retriever == "naive":
        if not args.corpus_path:
            raise ValueError("--corpus_path is required for retriever=naive")
        return NaiveJSONLRetriever(args.corpus_path)
    else:
        raise ValueError(f"Unknown retriever: {args.retriever}")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Mini Deep Researcher")
    p.add_argument("--topic", required=True, help="Topic or question to research")
    p.add_argument("--n", type=int, default=3, help="Number of researchers (max sub-queries)")
    p.add_argument("--i", type=int, default=3, help="Max iterations per researcher")
    p.add_argument("--s", type=int, default=3, help="Max searches per iteration")
    p.add_argument("--top_k", type=int, default=3, help="Top-k docs per search")
    p.add_argument("--model", default="gpt-5-nano", help="OpenAI chat model name")
    p.add_argument("--output_dir", default=".", help="Directory to save JSON session files")

    # Retriever settings
    p.add_argument("--retriever", choices=["searchr1", "naive"], default="naive")
    p.add_argument("--index_path", default=None)
    p.add_argument("--corpus_path", default=None)
    p.add_argument("--retriever_name", default="e5")
    p.add_argument("--retriever_model", default="intfloat/e5-base-v2")
    p.add_argument("--log_level", choices=["DEBUG", "INFO", "WARNING", "ERROR"], default="INFO", help="Logging level")

    return p.parse_args(argv)


def print_plan(plan_obj: Plan) -> None:
    print("\n=== PLAN ===")
    print(f"Topic: {plan_obj.topic}")
    for i, s in enumerate(plan_obj.subqueries, 1):
        print(f"{i}. {s}")


def print_reports(reports: List[ResearcherReport]) -> None:
    print("\n=== SHORT REPORTS ===")
    for i, r in enumerate(reports, 1):
        print(f"\n[Researcher {i}] Sub-query: {r.subquery}")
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
        I=args.i,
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
    
    # Set logging level based on command line argument
    log_level = getattr(logging, args.log_level.upper())
    logging.getLogger().setLevel(log_level)
    
    if not os.getenv("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY not set.")
        sys.exit(1)
    
    logger.info("Mini Deep Researcher - Complete Session Logger")
    logger.info("=" * 50)
    logger.info(f"Topic: {args.topic}")
    logger.info(f"Researchers: {args.n}, Iterations: {args.i}, Searches per iteration: {args.s}, Top-k: {args.top_k}")
    logger.info(f"Model: {args.model}, Retriever: {args.retriever}")
    logger.info(f"Output directory: {args.output_dir}")
    logger.info("=" * 50)
    logger.info("Note: Complete session data will be saved to JSON file")
    logger.info("")
    
    try:
        asyncio.run(main_async(args))
    except KeyboardInterrupt:
        logger.info("Interrupted.")


if __name__ == "__main__":
    main()
