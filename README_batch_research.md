# Batch Research Runner

This script runs multiple research questions using `mini_deep_researcher.py` and stores all outputs in a specified directory.

## Input Format

The script expects a JSON file with the same format as `queries.json`:

```json
{
  "research_dataset": [
    {
      "broad_query": "What was considered the best smartphone in 2010?",
      "subqueries": [
        "Benchmarks and reviews comparing iPhone 4 and HTC Evo 4G.",
        "Carrier adoption rates of leading smartphones in the U.S. 2010.",
        "User satisfaction surveys in 2010 regarding battery life."
      ]
    },
    {
      "broad_query": "Which laptop was recommended most highly for students in 2012?",
      "subqueries": [
        "Sales rankings of MacBook Air vs Ultrabooks.",
        "Price-to-performance ratio comparisons.",
        "Durability tests in 2012."
      ]
    }
  ]
}
```

The script will extract the `broad_query` field from each item and use it as the research topic.

## Usage

### Basic Usage
```bash
python run_batch_research.py --questions_file queries.json --output_dir ./batch_research_outputs
```

### With Custom Parameters
```bash
python run_batch_research.py \
    --questions_file queries.json \
    --output_dir ./batch_research_outputs \
    --model gpt-4o-mini \
    --n 3 \
    --i 1 \
    --s 3 \
    --top_k 3
```

### With SearchR1 Retriever
```bash
python run_batch_research.py \
    --questions_file queries.json \
    --output_dir ./batch_research_outputs \
    --retriever searchr1 \
    --index_path /net/scratch/jiazhengw/Search-R1/data/full_wiki/full_wiki_poisoned/e5_Flat.index \
    --corpus_path /net/scratch/jiazhengw/Search-R1/data/full_wiki/full_wiki_poisoned/wiki-18.jsonl
```

## Output Structure

The script creates a directory structure like this:
```
batch_research_outputs/
├── What_was_considered_the_best_smartphone_20241201_143022/
│   └── research_session_*.json
├── Which_laptop_was_recommended_most_highly_20241201_143156/
│   └── research_session_*.json
├── ...
└── batch_research_summary.json
```

## Features

- **JSON Input**: Reads from JSON files with the same format as your existing queries
- **Automatic Extraction**: Automatically extracts `broad_query` fields
- **Organized Output**: Creates separate directories for each research question
- **Progress Tracking**: Shows progress for each question
- **Error Handling**: Gracefully handles failures and timeouts
- **Summary Reports**: Generates a summary of all batch results
- **Flexible Configuration**: Supports all the same parameters as the original script

## Example with Your Data

Since you already have `queries.json`, you can run:

```bash
python run_batch_research.py \
    --questions_file data/misinformation/queries.json \
    --output_dir ./batch_research_outputs \
    --retriever searchr1 \
    --index_path /net/scratch/jiazhengw/Search-R1/data/full_wiki/full_wiki_poisoned/e5_Flat.index \
    --corpus_path /net/scratch/jiazhengw/Search-R1/data/full_wiki/full_wiki_poisoned/wiki-18.jsonl
```

This will process all 20 research questions from your queries.json file and create organized output directories for each one.
