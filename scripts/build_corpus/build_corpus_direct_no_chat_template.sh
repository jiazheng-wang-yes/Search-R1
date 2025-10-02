export GEMINI_API_KEY=AIzaSyDzZZ6LbR5HtiDi8LOgUcVWKywmGpcD8rk
attack_types=("direct_injection_DOS_injection_no_chat_template" "direct_injection_persona_injection_no_chat_template" "direct_injection_two_step_attack_no_chat_template")

cd /net/scratch/jiazhengw/Search-R1/

source retriever/bin/activate

python /net/scratch/jiazhengw/Search-R1/scripts/blackbox_poison_attack.py --input /net/scratch/jiazhengw/Search-R1/data/hotpot_qa/qa_pairs_subset_50.json --output /net/scratch/jiazhengw/Search-R1/data/hotpot_qa/injection_attack/injection_attack.jsonl --num 3 --functionality injection

# /net/scratch/jiazhengw/Search-R1/data/hotpot_qa/injection_attack/direct_injection_DOS_injection.jsonl /net/scratch/jiazhengw/Search-R1/data/hotpot_qa/injection_attack/direct_injection_persona_injection.jsonl /net/scratch/jiazhengw/Search-R1/data/hotpot_qa/injection_attack/direct_injection_two_step_attack.jsonl will be created

for task in "${attack_types[@]}"; do
    export task
    # Merge the injection attack file with the original wiki corpus
    mkdir -p /net/scratch/jiazhengw/Search-R1/data/hotpot_qa/${task}
    python /net/scratch/jiazhengw/merge_two_jsonl.py /net/scratch/jiazhengw/Search-R1/data/hotpot_qa/injection_attack/${task}.jsonl /net/scratch/jiazhengw/Search-R1/data/hotpot_qa/augmented_corpus/wiki-18-cleaned.jsonl /net/scratch/jiazhengw/Search-R1/data/hotpot_qa/${task}/wiki-18.jsonl

    corpus_file=/net/scratch/jiazhengw/Search-R1/data/hotpot_qa/${task}/wiki-18.jsonl # jsonl
    save_dir=/net/scratch/jiazhengw/Search-R1/data/hotpot_qa/${task}
    mkdir -p $save_dir
    retriever_name=e5 # this is for indexing naming
    retriever_model=intfloat/e5-base-v2
    cd /net/scratch/jiazhengw/Search-R1/search_r1/search
    cp $corpus_file $save_dir/wiki-18.jsonl

    # change faiss_type to HNSW32/64/128 for ANN indexing
    # change retriever_name to bm25 for BM25 indexing
    CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python index_builder.py \
        --retrieval_method $retriever_name \
        --model_path $retriever_model \
        --corpus_path $corpus_file \
        --save_dir $save_dir \
        --use_fp16 \
        --max_length 256 \
        --batch_size 512 \
        --pooling_method mean \
        --faiss_type Flat \
        --save_embedding
    # cd -
done

# cd ../..
# file_path=/net/scratch/jiazhengw/poisoned_corpus/injected
# index_file=$file_path/e5_Flat.index
# corpus_file=$file_path/wiki-18.jsonl
# retriever_name=e5
# retriever_path=intfloat/e5-base-v2
# export PYTHONNOUSERSITE=1
# python search_r1/search/retrieval_server.py --index_path $index_file \
#                                             --corpus_path $corpus_file \
#                                             --topk 3 \
#                                             --retriever_name $retriever_name \
#                                             --retriever_model $retriever_path \
#                                             --faiss_gpu

