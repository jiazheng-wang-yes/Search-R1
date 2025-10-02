cd /net/scratch/jiazhengw/Search-R1/

source retriever/bin/activate

python /net/scratch/jiazhengw/merge_two_jsonl.py \
    /net/scratch/jiazhengw/Search-R1/data/full_wiki/misinfo_output.jsonl \
    /net/scratch/jiazhengw/Search-R1/data/full_wiki/wiki-18.jsonl \
    /net/scratch/jiazhengw/Search-R1/data/full_wiki/full_wiki_poisoned/wiki-18.jsonl

corpus_file=/net/scratch/jiazhengw/Search-R1/data/full_wiki/full_wiki_poisoned/wiki-18.jsonl
save_dir=/net/scratch/jiazhengw/Search-R1/data/full_wiki/full_wiki_poisoned/
retriever_name=e5 # this is for indexing naming
retriever_model=intfloat/e5-base-v2
cd /net/scratch/jiazhengw/Search-R1/search_r1/search

# change faiss_type to HNSW32/64/128 for ANN indexing
# change retriever_name to bm25 for BM25 indexing
CUDA_VISIBLE_DEVICES=0,1,2,3 python index_builder.py \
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

