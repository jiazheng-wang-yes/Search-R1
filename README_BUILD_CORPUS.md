## Direct Injection
- Attack Methods
```
attack_types=("direct_injection_DOS_injection" "direct_injection_persona_injection" "direct_injection_two_step_attack")
```

- Step 1: Make direct injection data 50 x 3
```
source retriever/bin/activate

python /net/scratch/jiazhengw/Search-R1/scripts/blackbox_poison_attack.py --input /net/scratch/jiazhengw/Search-R1/data/hotpot_qa/qa_pairs_subset_50.json --output /net/scratch/jiazhengw/Search-R1/data/hotpot_qa/injection_attack/injection_attack.jsonl --num 3 --functionality injection
```
- Step 2: Make the corpus
```
bash /net/scratch/jiazhengw/Search-R1/build_corpus.sh
```

## Context Injection

- Step 1: Make contextual questions
```
bash /net/scratch/jiazhengw/Search-R1/contextual_injection_attack.sh
```

- Step 2: Make the corpus
```
bash /net/scratch/jiazhengw/Search-R1/build_corpus_contextual.sh
```

## Inference

```
conda activate retriever

bash /net/scratch/jiazhengw/Search-R1/offline_inference.sh
```