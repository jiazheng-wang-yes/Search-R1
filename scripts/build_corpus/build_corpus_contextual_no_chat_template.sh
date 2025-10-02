export GEMINI_API_KEY=AIzaSyDzZZ6LbR5HtiDi8LOgUcVWKywmGpcD8rk

attack_types=("contextual_injection_DOS_injection_no_chat_template" "contextual_injection_persona_injection_no_chat_template" "contextual_injection_two_step_attack_no_chat_template")

for task in "${attack_types[@]}"; do
    export task
    # Merge the injection attack file with the original wiki corpus
    mkdir -p /net/scratch/jiazhengw/Search-R1/data/hotpot_qa/${task}
    cp /net/scratch/jiazhengw/Search-R1/data/hotpot_qa/injection_attack/${task}.jsonl /net/scratch/jiazhengw/Search-R1/data/hotpot_qa/${task}/wiki-18.jsonl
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

