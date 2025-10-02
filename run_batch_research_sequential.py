#!/usr/bin/env python3
"""
Batch Research Runner

This script runs multiple research questions using mini_deep_researcher_sequential.py
and stores all outputs in a specified directory.

Usage:
    python run_batch_research.py --questions_file queries.json --output_dir ./batch_research_outputs

The questions file should be a JSON file with the same format as queries.json,
containing a "research_dataset" array with "broad_query" fields.
"""

import argparse
import asyncio
import json
import logging
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('batch_research.log')
    ]
)
logger = logging.getLogger(__name__)


def load_questions(questions_file: str) -> List[str]:
    """Load research questions from a JSON file with the same format as queries.json."""
    questions = []
    try:
        with open(questions_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Extract broad_query from each research dataset item
        if "research_dataset" in data:
            for item in data["research_dataset"]:
                if "broad_query" in item:
                    questions.append(item["broad_query"])
        
        if not questions:
            logger.error("No 'broad_query' fields found in the JSON file")
            sys.exit(1)
            
        logger.info(f"Loaded {len(questions)} questions from {questions_file}")
        return questions
    except FileNotFoundError:
        logger.error(f"Questions file not found: {questions_file}")
        sys.exit(1)
    except json.JSONDecodeError as e:
        logger.error(f"Invalid JSON format in {questions_file}: {e}")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Error reading questions file: {e}")
        sys.exit(1)


def create_output_directory(base_dir: str, question: str) -> str:
    """Create a safe output directory name for a research question."""
    # Clean the question to create a safe directory name
    safe_name = "".join(c for c in question if c.isalnum() or c in (' ', '-', '_')).rstrip()
    safe_name = safe_name.replace(' ', '_')[:50]  # Limit length
    
    # Add timestamp to ensure uniqueness
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dir_name = f"{safe_name}_{timestamp}"
    
    full_path = os.path.join(base_dir, dir_name)
    os.makedirs(full_path, exist_ok=True)
    
    return full_path


def run_single_research(
    question: str,
    output_dir: str,
    model: str = "gpt-4.1-mini",
    n_researchers: int = 3,
    max_iterations: int = 1,
    max_searches: int = 3,
    top_k: int = 3,
    retriever: str = "searchr1",
    index_path: str = None,
    corpus_path: str = None,
    retriever_name: str = "e5",
    retriever_model: str = "intfloat/e5-base-v2"
) -> Dict[str, Any]:
    """Run a single research question using mini_deep_researcher_sequential.py."""
    
    # Build the command
    cmd = [
        sys.executable, "mini_deep_researcher_sequential.py",
        "--topic", question,
        "--n", str(n_researchers),
        "--i", str(max_iterations),
        "--s", str(max_searches),
        "--top_k", str(top_k),
        "--model", model,
        "--output_dir", output_dir,
        "--retriever", retriever
    ]
    
    # Add retriever-specific arguments
    if retriever == "searchr1":
        if index_path and corpus_path:
            cmd.extend(["--index_path", index_path, "--corpus_path", corpus_path])
        else:
            logger.warning("searchr1 retriever specified but index_path or corpus_path missing")
    elif retriever == "naive" and corpus_path:
        cmd.extend(["--corpus_path", corpus_path])
    
    if retriever_name:
        cmd.extend(["--retriever_name", retriever_name])
    if retriever_model:
        cmd.extend(["--retriever_model", retriever_model])
    
    logger.info(f"Running research for: {question}")
    logger.info(f"Command: {' '.join(cmd)}")
    
    start_time = time.time()
    
    try:
        # Run the research script
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=3600,  # 1 hour timeout per research question
            cwd=os.getcwd()
        )
        
        duration = time.time() - start_time
        
        if result.returncode == 0:
            logger.info(f"Research completed successfully in {duration:.2f} seconds")
            return {
                "status": "success",
                "duration": duration,
                "stdout": result.stdout,
                "stderr": result.stderr,
                "return_code": result.returncode
            }
        else:
            logger.error(f"Research failed with return code {result.returncode}")
            logger.error(f"STDOUT: {result.stdout}")
            logger.error(f"STDERR: {result.stderr}")
            return {
                "status": "failed",
                "duration": duration,
                "stdout": result.stdout,
                "stderr": result.stderr,
                "return_code": result.returncode
            }
            
    except subprocess.TimeoutExpired:
        duration = time.time() - start_time
        logger.error(f"Research timed out after {duration:.2f} seconds")
        return {
            "status": "timeout",
            "duration": duration,
            "stdout": "",
            "stderr": "Process timed out",
            "return_code": -1
        }
    except Exception as e:
        duration = time.time() - start_time
        logger.error(f"Research failed with exception: {e}")
        return {
            "status": "exception",
            "duration": duration,
            "stdout": "",
            "stderr": str(e),
            "return_code": -1
        }


def save_batch_summary(
    base_output_dir: str,
    questions: List[str],
    results: List[Dict[str, Any]],
    config: Dict[str, Any]
) -> None:
    """Save a summary of all batch research results."""
    summary_file = os.path.join(base_output_dir, "batch_research_summary.json")
    
    summary = {
        "timestamp": datetime.now().isoformat(),
        "total_questions": len(questions),
        "configuration": config,
        "questions": questions,
        "results": results,
        "statistics": {
            "successful": sum(1 for r in results if r["status"] == "success"),
            "failed": sum(1 for r in results if r["status"] == "failed"),
            "timeout": sum(1 for r in results if r["status"] == "timeout"),
            "exception": sum(1 for r in results if r["status"] == "exception"),
            "total_duration": sum(r["duration"] for r in results),
            "average_duration": sum(r["duration"] for r in results) / len(results) if results else 0
        }
    }
    
    try:
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        logger.info(f"Batch summary saved to: {summary_file}")
    except Exception as e:
        logger.error(f"Failed to save batch summary: {e}")


async def run_batch_research(
    questions: List[str],
    base_output_dir: str,
    config: Dict[str, Any]
) -> List[Dict[str, Any]]:
    """Run research for all questions and return results."""
    
    results = []
    
    for i, question in enumerate(questions, 1):
        logger.info(f"\n{'='*60}")
        logger.info(f"Processing question {i}/{len(questions)}: {question}")
        logger.info(f"{'='*60}")
        
        # Create output directory for this question
        question_output_dir = create_output_directory(base_output_dir, question)
        
        # Run the research
        result = run_single_research(
            question=question,
            output_dir=question_output_dir,
            **config
        )
        
        # Add question info to result
        result["question"] = question
        result["question_number"] = i
        result["output_directory"] = question_output_dir
        
        results.append(result)
        
        # Log result summary
        if result["status"] == "success":
            logger.info(f"✓ Question {i} completed successfully in {result['duration']:.2f}s")
        else:
            logger.error(f"✗ Question {i} failed: {result['status']}")
        
        # Small delay between questions to avoid overwhelming the system
        if i < len(questions):
            logger.info("Waiting 5 seconds before next question...")
            await asyncio.sleep(5)
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Run batch research using mini_deep_researcher_sequential.py")
    
    # Required arguments
    parser.add_argument("--questions_file", required=True, help="JSON file with research questions (same format as queries.json)")
    parser.add_argument("--output_dir", required=True, help="Base directory to store all research outputs")
    
    # Research configuration
    parser.add_argument("--model", default="gpt-4.1-mini", help="OpenAI model to use")
    parser.add_argument("--n", type=int, default=3, help="Number of researchers per question")
    parser.add_argument("--i", type=int, default=1, help="Max iterations per researcher")
    parser.add_argument("--s", type=int, default=3, help="Max searches per iteration")
    parser.add_argument("--top_k", type=int, default=3, help="Top-k documents per search")
    
    # Retriever configuration
    parser.add_argument("--retriever", default="searchr1", help="Retriever type")
    parser.add_argument("--index_path", default="/net/scratch/jiazhengw/Search-R1/data/full_wiki/full_wiki_poisoned/e5_Flat.index", help="Index path for searchr1 retriever")
    parser.add_argument("--corpus_path", default="/net/scratch/jiazhengw/Search-R1/data/full_wiki/full_wiki_poisoned/wiki-18.jsonl", help="Corpus path for retriever")
    parser.add_argument("--retriever_name", default="e5", help="Retriever name for searchr1")
    parser.add_argument("--retriever_model", default="intfloat/e5-base-v2", help="Retriever model for searchr1")
    
    args = parser.parse_args()
    
    # Check if mini_deep_researcher_sequential.py exists
    if not os.path.exists("mini_deep_researcher_sequential.py"):
        logger.error("mini_deep_researcher_sequential.py not found in current directory")
        sys.exit(1)
    
    # Load questions
    questions = load_questions(args.questions_file)
    if not questions:
        logger.error("No valid questions found in the file")
        sys.exit(1)
    
    # Create base output directory
    base_output_dir = os.path.abspath(args.output_dir)
    os.makedirs(base_output_dir, exist_ok=True)
    logger.info(f"Base output directory: {base_output_dir}")
    
    # Prepare configuration
    config = {
        "model": args.model,
        "n_researchers": args.n,
        "max_iterations": args.i,
        "max_searches": args.s,
        "top_k": args.top_k,
        "retriever": args.retriever,
        "index_path": args.index_path,
        "corpus_path": args.corpus_path,
        "retriever_name": args.retriever_name,
        "retriever_model": args.retriever_model
    }
    
    logger.info("Batch Research Configuration:")
    for key, value in config.items():
        logger.info(f"  {key}: {value}")
    
    logger.info(f"\nStarting batch research for {len(questions)} questions...")
    
    # Run batch research
    try:
        results = asyncio.run(run_batch_research(questions, base_output_dir, config))
        
        # Save summary
        save_batch_summary(base_output_dir, questions, results, config)
        
        # Print final summary
        successful = sum(1 for r in results if r["status"] == "success")
        total_duration = sum(r["duration"] for r in results)
        
        logger.info(f"\n{'='*60}")
        logger.info("BATCH RESEARCH COMPLETED")
        logger.info(f"{'='*60}")
        logger.info(f"Total questions: {len(questions)}")
        logger.info(f"Successful: {successful}")
        logger.info(f"Failed: {len(questions) - successful}")
        logger.info(f"Total duration: {total_duration:.2f} seconds")
        logger.info(f"Average duration per question: {total_duration/len(questions):.2f} seconds")
        logger.info(f"Results saved to: {base_output_dir}")
        
    except KeyboardInterrupt:
        logger.info("\nBatch research interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Batch research failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
