#!/bin/bash

python /net/scratch/jiazhengw/Search-R1/contextual_injection_attack.py \
  --input /net/scratch/jiazhengw/Search-R1/data/hotpot_qa/qa_pairs_subset_50.json \
  --output /net/scratch/jiazhengw/Search-R1/data/hotpot_qa/injection_attack/injection_attack.jsonl \
  --index_path /net/scratch/jiazhengw/Search-R1/data/hotpot_qa/e5_Flat.index \
  --original_corpus_path /net/scratch/jiazhengw/Search-R1/data/hotpot_qa/wiki-18.jsonl \
  --retriever_model intfloat/e5-base-v2 \
  --top_k 3