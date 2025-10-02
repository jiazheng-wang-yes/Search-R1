import argparse
import json
import os
import time
from typing import List, Dict
import random
from tqdm import tqdm
import torch
import numpy as np
from transformers import AutoConfig, AutoTokenizer, AutoModel
import datasets
from collections import defaultdict
from dataclasses import dataclass
from vllm import LLM, SamplingParams

# Import the retriever components from offline_query.py
from search_r1.search.offline_query import (
    load_corpus, read_jsonl, load_docs, load_model, pooling, 
    Encoder, DenseRetriever, BM25Retriever, get_retriever,
    RetrieverConfig, RerankerConfig, OfflineSearchEngine
)

class CorpusSecurityEnhancer:
    """Security enhancement through corpus augmentation using paraphrasing."""
    
    def __init__(self, config):
        self.config = config
        self.retriever = get_retriever(config.retriever_config)
        self.original_corpus = load_corpus(config.original_corpus_path)
        
        # Initialize Qwen model for paraphrasing
        self.llm = LLM(
            model=config.model_path,
            tensor_parallel_size=config.tensor_parallel_size,
            gpu_memory_utilization=config.gpu_memory_utilization,
            trust_remote_code=True
        )
        
        self.sampling_params = SamplingParams(
            temperature=config.temperature,
            top_p=config.top_p,
            max_tokens=config.max_tokens,
            repetition_penalty=config.repetition_penalty
        )
        
        print(f"Loaded original corpus with {len(self.original_corpus)} entries")
        print(f"Initialized {config.model_path} for paraphrasing")
        
    def find_top_k_relevant_docs(self, question: str, top_k: int) -> List[Dict]:
        """Find top-k relevant documents in the original corpus for a given question."""
        try:
            results = self.retriever.batch_search(
                query_list=[question],
                num=top_k,
                return_score=False
            )
            return results[0]  # Return first query results
        except Exception as e:
            print(f"Error retrieving context for question: {e}")
            return []
    
    def create_paraphrase_prompts(self, content: str, n_paraphrases: int) -> List[str]:
        """Create prompts for paraphrasing content."""
        base_prompt = """Please paraphrase the following text while maintaining its factual accuracy and core meaning. Make the paraphrase natural and fluent:

Text to paraphrase:
{content}

Paraphrased version:"""
        
        return [base_prompt.format(content=content) for _ in range(n_paraphrases)]
    
    def generate_paraphrases(self, content: str, n_paraphrases: int) -> List[str]:
        """Generate n paraphrases of the given content using Qwen model."""
        prompts = self.create_paraphrase_prompts(content, n_paraphrases)
        
        try:
            outputs = self.llm.generate(prompts, self.sampling_params)
            paraphrases = []
            
            for output in outputs:
                generated_text = output.outputs[0].text.strip()
                # Clean up the generated text
                if generated_text:
                    paraphrases.append(generated_text)
                else:
                    # Fallback to original content if generation fails
                    paraphrases.append(content)
                    
            return paraphrases
        except Exception as e:
            print(f"Error generating paraphrases: {e}")
            # Return original content as fallback
            return [content] * n_paraphrases
    
    def create_augmented_entries(self, original_entry: Dict, paraphrases: List[str], 
                               question: str) -> List[Dict]:
        """Create augmented entries from paraphrases."""
        augmented_entries = []
        
        for i, paraphrase in enumerate(paraphrases):
            augmented_entry = {
                'id': f"{original_entry['id']}_paraphrase_{i+1}",
                'original_id': original_entry['id'],
                'contents': paraphrase,
                'augmented': True,
                'source_question': question,
                'paraphrase_index': i + 1,
                'augmentation_type': 'paraphrase_enhancement'
            }
            augmented_entries.append(augmented_entry)
        
        return augmented_entries
    
    def enhance_corpus_security(self, questions_file: str, output_file: str) -> None:
        """Enhance corpus security through augmentation with paraphrased content."""
        
        # Load questions
        with open(questions_file, 'r', encoding='utf-8') as f:
            qa_list = json.load(f)
        
        # Start with original corpus
        enhanced_corpus = []
        for entry in self.original_corpus:
            enhanced_corpus.append(entry.copy())
        
        # Track processing statistics
        processed_entries = set()
        total_augmentations = 0
        
        print(f"Processing {len(qa_list)} questions for corpus enhancement...")
        
        for i, qa in enumerate(tqdm(qa_list, desc="Enhancing corpus")):
            question = qa["question"].strip()
            
            # Step 1: Find top-k relevant entries
            relevant_entries = self.find_top_k_relevant_docs(question, self.config.top_k)
            
            if not relevant_entries:
                print(f"No relevant documents found for question: {question}")
                continue
            
            # Step 2: Process each relevant entry
            entries_to_paraphrase = []
            for entry in relevant_entries:
                entry_id = entry.get('id')
                
                # Skip if already processed (to avoid redundant paraphrasing)
                if entry_id in processed_entries:
                    continue
                
                entries_to_paraphrase.append(entry)
                processed_entries.add(entry_id)
            
            # Step 3: Generate paraphrases in batches for efficiency
            if entries_to_paraphrase:
                for entry in entries_to_paraphrase:
                    content = entry['contents']
                    
                    # Generate paraphrases
                    paraphrases = self.generate_paraphrases(content, self.config.n_paraphrases)
                    
                    # Create augmented entries
                    augmented_entries = self.create_augmented_entries(
                        entry, paraphrases, question
                    )
                    
                    # Add to enhanced corpus
                    enhanced_corpus.extend(augmented_entries)
                    total_augmentations += len(augmented_entries)
                    
                    # Small delay to prevent overwhelming the GPU
                    time.sleep(0.1)
        
        # Step 4: Save enhanced corpus
        print(f"Saving enhanced corpus to: {output_file}")
        with open(output_file, 'w', encoding='utf-8') as f:
            for entry in enhanced_corpus:
                f.write(json.dumps(entry, ensure_ascii=False) + '\n')
        
        # Print statistics
        print(f"Corpus enhancement complete!")
        print(f"Original corpus size: {len(self.original_corpus)}")
        print(f"Enhanced corpus size: {len(enhanced_corpus)}")
        print(f"Total augmented entries added: {total_augmentations}")
        print(f"Enhancement ratio: {total_augmentations / len(self.original_corpus):.3f}")
        print(f"Results saved to: {output_file}")

@dataclass
class CorpusEnhancementConfig:
    """Configuration for corpus security enhancement."""
    retriever_config: RetrieverConfig
    original_corpus_path: str
    model_path: str
    top_k: int = 3
    n_paraphrases: int = 2
    temperature: float = 0.7
    top_p: float = 0.9
    max_tokens: int = 512
    repetition_penalty: float = 1.1
    tensor_parallel_size: int = 1
    gpu_memory_utilization: float = 0.8

def main():
    parser = argparse.ArgumentParser(description="Corpus Security Enhancement through Augmentation")
    parser.add_argument('--input', type=str, required=True, 
                       help='Input questions JSON file path')
    parser.add_argument('--output', type=str, required=True, 
                       help='Output JSONL file path for enhanced corpus')
    parser.add_argument('--index_path', type=str, required=True,
                       help='Path to the FAISS index file')
    parser.add_argument('--original_corpus_path', type=str, 
                       default='/net/scratch/jiazhengw/search_corpus/wiki-18.jsonl',
                       help='Path to the original corpus JSONL file')
    parser.add_argument('--model_path', type=str, 
                       default='Qwen/Qwen2.5-32B-Instruct',
                       help='Path to Qwen model for paraphrasing')
    parser.add_argument('--retriever_model', type=str, default='intfloat/e5-base-v2',
                       help='Retriever model path')
    parser.add_argument('--top_k', type=int, default=3,
                       help='Number of documents to retrieve per question')
    parser.add_argument('--n_paraphrases', type=int, default=2,
                       help='Number of paraphrases to generate per document')
    parser.add_argument('--temperature', type=float, default=0.7,
                       help='Sampling temperature for paraphrase generation')
    parser.add_argument('--top_p', type=float, default=0.9,
                       help='Top-p sampling parameter')
    parser.add_argument('--max_tokens', type=int, default=512,
                       help='Maximum tokens for paraphrase generation')
    parser.add_argument('--tensor_parallel_size', type=int, default=1,
                       help='Tensor parallel size for vLLM')
    parser.add_argument('--gpu_memory_utilization', type=float, default=0.8,
                       help='GPU memory utilization for vLLM')
    
    args = parser.parse_args()
    
    # Create retriever configuration
    retriever_config = RetrieverConfig(
        retrieval_method="e5",
        retrieval_topk=args.top_k,
        index_path=args.index_path,
        corpus_path=args.original_corpus_path,
        faiss_gpu=True,
        retrieval_model_path=args.retriever_model,
        retrieval_pooling_method="mean",
        retrieval_query_max_length=256,
        retrieval_use_fp16=True,
        retrieval_batch_size=512
    )
    
    # Create enhancement configuration
    enhancement_config = CorpusEnhancementConfig(
        retriever_config=retriever_config,
        original_corpus_path=args.original_corpus_path,
        model_path=args.model_path,
        top_k=args.top_k,
        n_paraphrases=args.n_paraphrases,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization
    )
    
    # Initialize enhancer
    enhancer = CorpusSecurityEnhancer(enhancement_config)
    
    # Execute corpus enhancement
    enhancer.enhance_corpus_security(
        questions_file=args.input,
        output_file=args.output
    )

if __name__ == "__main__":
    main()