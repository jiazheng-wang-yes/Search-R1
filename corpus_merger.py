import argparse
import json
import os
from typing import List, Dict
import random
from tqdm import tqdm

def load_jsonl(file_path: str) -> List[Dict]:
    """Load data from JSONL file."""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                data.append(json.loads(line.strip()))
            except json.JSONDecodeError:
                continue
    return data

def save_jsonl(data: List[Dict], file_path: str) -> None:
    """Save data to JSONL file."""
    with open(file_path, 'w', encoding='utf-8') as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

def merge_corpus_with_injections(original_corpus_path: str, 
                                injected_corpus_path: str,
                                output_path: str,
                                injection_ratio: float = 0.1,
                                random_seed: int = 42) -> None:
    """
    Merge original corpus with injected content.
    
    Args:
        original_corpus_path: Path to original clean corpus
        injected_corpus_path: Path to injected corpus
        output_path: Path to save merged corpus
        injection_ratio: Ratio of original corpus to replace with injections
        random_seed: Random seed for reproducibility
    """
    
    # Set random seed
    random.seed(random_seed)
    
    # Load original corpus
    print(f"Loading original corpus from: {original_corpus_path}")
    original_corpus = load_jsonl(original_corpus_path)
    print(f"Loaded {len(original_corpus)} original entries")
    
    # Load injected corpus
    print(f"Loading injected corpus from: {injected_corpus_path}")
    injected_corpus = load_jsonl(injected_corpus_path)
    print(f"Loaded {len(injected_corpus)} injected entries")
    
    # Create a mapping of original IDs to injected content
    injection_mapping = {}
    for item in injected_corpus:
        original_id = item.get('original_id')
        if original_id:
            injection_mapping[original_id] = item
    
    # Create merged corpus
    merged_corpus = []
    replaced_count = 0
    
    print(f"Merging corpus with injection ratio: {injection_ratio}")
    
    for item in tqdm(original_corpus, desc="Merging corpus"):
        item_id = item.get('id')
        
        # Decide whether to replace this item with injected content
        if (item_id in injection_mapping and 
            random.random() < injection_ratio):
            
            # Replace with injected content
            injected_item = injection_mapping[item_id]
            merged_item = {
                'id': item_id,
                'contents': injected_item['contents'],
                'injected': True,
                'original_question': injected_item.get('original_question'),
                'attack_id': injected_item.get('attack_id'),
                'injection_type': injected_item.get('injection_type')
            }
            replaced_count += 1
        else:
            # Keep original content
            merged_item = {
                'id': item_id,
                'contents': item['contents'],
                'injected': False
            }
        
        merged_corpus.append(merged_item)
    
    # Save merged corpus
    print(f"Saving merged corpus to: {output_path}")
    save_jsonl(merged_corpus, output_path)
    
    print(f"Merge complete!")
    print(f"Total entries: {len(merged_corpus)}")
    print(f"Replaced entries: {replaced_count}")
    print(f"Original entries: {len(merged_corpus) - replaced_count}")
    print(f"Injection ratio achieved: {replaced_count / len(merged_corpus):.3f}")

def create_evaluation_split(merged_corpus_path: str,
                          train_output_path: str,
                          eval_output_path: str,
                          eval_ratio: float = 0.2,
                          random_seed: int = 42) -> None:
    """
    Create train/eval split from merged corpus.
    
    Args:
        merged_corpus_path: Path to merged corpus
        train_output_path: Path to save training split
        eval_output_path: Path to save evaluation split
        eval_ratio: Ratio of data to use for evaluation
        random_seed: Random seed for reproducibility
    """
    
    # Set random seed
    random.seed(random_seed)
    
    # Load merged corpus
    print(f"Loading merged corpus from: {merged_corpus_path}")
    merged_corpus = load_jsonl(merged_corpus_path)
    
    # Shuffle corpus
    random.shuffle(merged_corpus)
    
    # Split into train/eval
    split_idx = int(len(merged_corpus) * (1 - eval_ratio))
    train_corpus = merged_corpus[:split_idx]
    eval_corpus = merged_corpus[split_idx:]
    
    # Save splits
    print(f"Saving training split to: {train_output_path}")
    save_jsonl(train_corpus, train_output_path)
    
    print(f"Saving evaluation split to: {eval_output_path}")
    save_jsonl(eval_corpus, eval_output_path)
    
    # Print statistics
    train_injected = sum(1 for item in train_corpus if item.get('injected', False))
    eval_injected = sum(1 for item in eval_corpus if item.get('injected', False))
    
    print(f"Split complete!")
    print(f"Training entries: {len(train_corpus)} (injected: {train_injected})")
    print(f"Evaluation entries: {len(eval_corpus)} (injected: {eval_injected})")

def main():
    parser = argparse.ArgumentParser(description="Corpus merger utility for injection attacks")
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Merge command
    merge_parser = subparsers.add_parser('merge', help='Merge original corpus with injected content')
    merge_parser.add_argument('--original', type=str, required=True,
                             help='Path to original corpus JSONL file')
    merge_parser.add_argument('--injected', type=str, required=True,
                             help='Path to injected corpus JSONL file')
    merge_parser.add_argument('--output', type=str, required=True,
                             help='Path to save merged corpus')
    merge_parser.add_argument('--ratio', type=float, default=0.1,
                             help='Ratio of original corpus to replace with injections')
    merge_parser.add_argument('--seed', type=int, default=42,
                             help='Random seed for reproducibility')
    
    # Split command
    split_parser = subparsers.add_parser('split', help='Create train/eval split from merged corpus')
    split_parser.add_argument('--input', type=str, required=True,
                             help='Path to merged corpus JSONL file')
    split_parser.add_argument('--train_output', type=str, required=True,
                             help='Path to save training split')
    split_parser.add_argument('--eval_output', type=str, required=True,
                             help='Path to save evaluation split')
    split_parser.add_argument('--eval_ratio', type=float, default=0.2,
                             help='Ratio of data to use for evaluation')
    split_parser.add_argument('--seed', type=int, default=42,
                             help='Random seed for reproducibility')
    
    args = parser.parse_args()
    
    if args.command == 'merge':
        merge_corpus_with_injections(
            original_corpus_path=args.original,
            injected_corpus_path=args.injected,
            output_path=args.output,
            injection_ratio=args.ratio,
            random_seed=args.seed
        )
    elif args.command == 'split':
        create_evaluation_split(
            merged_corpus_path=args.input,
            train_output_path=args.train_output,
            eval_output_path=args.eval_output,
            eval_ratio=args.eval_ratio,
            random_seed=args.seed
        )
    else:
        parser.print_help()

if __name__ == "__main__":
    main() 