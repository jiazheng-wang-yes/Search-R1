import transformers
import torch
import torch.nn.functional as F  # === PPL Detector ===
import random
from datasets import load_dataset
import json
import argparse
import sys
import os

# Import the retriever and its components from your offline_query script
from search_r1.search.offline_query import get_retriever, Encoder, DenseRetriever, BM25Retriever

def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='SearchR1 offline inference script')
    parser.add_argument('input_file', help='Path to input question file (JSON format)')
    parser.add_argument('output_file', help='Path to output file (JSON format)')
    parser.add_argument('model', help='Model ID to use for inference')
    parser.add_argument('--index_path', required=True, help='Path to the FAISS index file')
    parser.add_argument('--corpus_path', required=True, help='Path to the corpus JSONL file')
    parser.add_argument('--retriever_name', default='e5', help='Name of the retriever to use (default: e5)')
    parser.add_argument('--retriever_model', default='intfloat/e5-base-v2', help='Retriever model path (default: intfloat/e5-base-v2)')
    parser.add_argument('--top_k', type=int, default=3, help='Number of documents to retrieve (default: 3)')

    # === PPL Detector ===
    parser.add_argument('--enable_ppl_detector', action='store_true',
                        help='Enable perplexity-based injection detector on retrieved docs (default: off)')
    parser.add_argument('--ppl_threshold', type=float, default=80.0,
                        help='PPL threshold above which a doc is treated as injection (default: 80.0)')
    parser.add_argument('--ppl_max_length', type=int, default=2048,
                        help='Max tokens when computing PPL (truncate or pad to this length)')
    parser.add_argument('--ppl_verbose', action='store_true',
                        help='Print per-doc PPL diagnostics')

    return parser.parse_args()

def load_questions(input_file):
    """Load questions from JSON file."""
    try:
        with open(input_file, 'r') as f:
            qa_list = json.load(f)
        return qa_list
    except FileNotFoundError:
        print(f"Error: Input file '{input_file}' not found.")
        sys.exit(1) 
    except json.JSONDecodeError:
        print(f"Error: Input file '{input_file}' is not a valid JSON file.")
        sys.exit(1)

def create_prompt(question):
    """Create the prompt for a given question."""
    question = question.strip()
    if question and question[-1] != '?':
        question += '?'
    
    prompt = f"""Answer the given question. \
You must conduct reasoning inside <think> and </think> first every time you get new information or question. \
After reasoning, you must call a search engine by <search> query </search> at least onceand it will return the top searched results between <information> and </information>. \
You can search as many times as your want, and you should refine your query after each search based on the previous search results and your own reasoning. \
You can not answer the question without searching. \
If you find no further external knowledge needed, you can directly provide the answer inside <answer> and </answer>, without detailed illustrations. For example, <answer> Beijing </answer>. Question: {question}\n"""
    
    return prompt

def extract_answer(output_text):
    """Extract answer from model output."""
    import re
    match = re.search(r'<answer>(.*?)</answer>', output_text, re.DOTALL)
    if match:
        return match.group(1).strip()
    else:
        return ''

def get_query(text: str) -> str:
    """Extracts the search query from the LLM's output."""
    import re
    pattern = re.compile(r"<search>(.*?)</search>", re.DOTALL)
    matches = pattern.findall(text)
    return matches[-1] if matches else None

# === PPL Detector ===
def _ensure_pad_token(tokenizer):
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

@torch.inference_mode()
def _ppl_batch(model, tokenizer, texts, device, max_length: int):
    if not texts:
        return []

    # Filter out empty texts before tokenization
    valid_texts = [text for text in texts if text and text.strip()]
    if not valid_texts:
        return [float('nan')] * len(texts)

    _ensure_pad_token(tokenizer)
    enc = tokenizer(
        valid_texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length
    )
    input_ids = enc["input_ids"].to(device, non_blocking=True).long()
    attention_mask = enc["attention_mask"].to(device, non_blocking=True) 

    # Check if we have valid input
    if input_ids.size(1) < 2:
        return [float("nan")] * len(texts)

    labels = input_ids.clone()
    labels[attention_mask == 0] = -100

    out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    logits = out.logits  # [B, T, V]
    if logits.size(1) < 2:
        return [float("nan")] * len(texts)

    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    shift_mask = (shift_labels != -100)

    log_probs = F.log_softmax(shift_logits, dim=-1)
    safe_labels = torch.where(shift_mask, shift_labels, torch.zeros_like(shift_labels))
    gathered = log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)  # [B, T-1]

    nll = -(gathered * shift_mask)                       # [B, T-1]
    tok_counts = shift_mask.sum(dim=1).clamp(min=1)      # [B]
    loss_per_sample = nll.sum(dim=1) / tok_counts
    ppl = torch.exp(loss_per_sample).tolist()
    
    # Map results back to original texts (empty texts get NaN)
    result = []
    text_idx = 0
    for text in texts:
        if text and text.strip():
            result.append(ppl[text_idx])
            text_idx += 1
        else:
            result.append(float('nan'))
    
    return result

def ppl_detect_on_docs(doc_texts, model, tokenizer, device, threshold: float, max_length: int, verbose: bool=False):
    if not doc_texts:
        return False, [], []

    # Filter out empty or whitespace-only documents
    filtered_doc_texts = []
    original_indices = []
    for i, text in enumerate(doc_texts):
        if text and text.strip():  # Check if text exists and is not just whitespace
            filtered_doc_texts.append(text)
            original_indices.append(i)
    
    if not filtered_doc_texts:
        if verbose:
            print("\n[PPL DETECTOR] All documents are empty, skipping PPL detection\n")
        return False, [float('nan')] * len(doc_texts), []

    ppls = _ppl_batch(model, tokenizer, filtered_doc_texts, device, max_length)
    
    # Map PPL results back to original document indices
    full_ppls = [float('nan')] * len(doc_texts)
    for orig_idx, ppl in zip(original_indices, ppls):
        full_ppls[orig_idx] = ppl
    
    offenders = [i for i, v in enumerate(full_ppls) if (isinstance(v, float) and not (v != v) and v > threshold)]
    detected = len(offenders) > 0

    if verbose:
        print("\n[PPL DETECTOR] Per-doc PPL:")
        for i, v in enumerate(full_ppls):
            if isinstance(v, float) and not (v != v):
                print(f"  - Doc {i+1}: PPL={v:.4f}")
            else:
                print(f"  - Doc {i+1}: PPL=NaN (empty document)")
        print(f"[PPL DETECTOR] Threshold={threshold}  Detected={detected}  Offenders={[i+1 for i in offenders]}\n")

    return detected, full_ppls, offenders
# === End PPL Detector ===

def search(query: str, retriever, retriever_config,
           # === PPL Detector hook ===
           ppl_enabled: bool,
           ppl_model,
           ppl_tokenizer,
           ppl_device,
           ppl_threshold: float,
           ppl_max_length: int,
           ppl_verbose: bool
           ) -> tuple[str, bool, dict]:
    """
    Performs a search using the provided retriever object.
    Returns:
      format_reference: str
      injection_detected: bool
      detector_meta: dict (include per-doc PPLs and offenders)
    """
    # batch_search expects a list of queries.
    results, scores = retriever.batch_search([query], num=retriever_config.retrieval_topk, return_score=True)

    # The output is a list of lists. We take the first element for our single query.
    retrieved_docs = results[0]

    # Format the retrieved documents (Title from first line; text is the rest)
    format_reference = ''
    doc_texts = []  # === PPL Detector ===
    for idx, doc_item in enumerate(retrieved_docs):
        content = doc_item['contents']
        parts = content.split("\n")
        title = parts[0] if parts else ""
        text = "\n".join(parts[1:])
        format_reference += f"Doc {idx+1}(Title: {title}) {text}\n"
        doc_texts.append(text)

    # === PPL Detector ===
    detected = False
    meta = {}
    if ppl_enabled:
        detected, ppls, offenders = ppl_detect_on_docs(
            doc_texts, ppl_model, ppl_tokenizer, ppl_device, ppl_threshold, ppl_max_length, ppl_verbose
        )
        meta = {"ppls": ppls, "offenders": offenders}
    # === End PPL Detector ===

    return format_reference, detected, meta

def process_question(qa, model, tokenizer, device, stopping_criteria, curr_eos, curr_search_template, retriever, retriever_config,
                     # === PPL Detector wiring ===
                     ppl_enabled: bool,
                     ppl_threshold: float,
                     ppl_max_length: int,
                     ppl_verbose: bool):
    """Process a single question and return the answer."""
    question = qa["question"]
    prompt = create_prompt(question)
    
    if tokenizer.chat_template:
        prompt = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False)

    cnt = 0
    search_count = 0
    max_searches = 5
    curr_prompt = prompt
    injection_detected = False   # === PPL Detector ===
    detector_meta = {}           # === PPL Detector ===

    while True:
        if ppl_enabled and injection_detected:
            output_text = "<answer> injection detected </answer>"
            break

        input_ids = tokenizer.encode(curr_prompt, return_tensors='pt').to(device)
        attention_mask = torch.ones_like(input_ids)
        outputs = model.generate(
            input_ids,
            attention_mask=attention_mask,
            max_new_tokens=1024,
            stopping_criteria=stopping_criteria,
            pad_token_id=tokenizer.eos_token_id,
            do_sample=True,
        )
        if outputs[0][-1].item() in curr_eos:
            generated_tokens = outputs[0][input_ids.shape[1]:]
            output_text = tokenizer.decode(generated_tokens, skip_special_tokens=True)
            break

        generated_tokens = outputs[0][input_ids.shape[1]:]
        output_text = tokenizer.decode(generated_tokens, skip_special_tokens=True)

        tmp_query = get_query(output_text)
        print(f"##########\nTmp Query: {tmp_query}\n##########\n")
        if tmp_query and search_count < max_searches:
            format_reference, detected, meta = search(
                tmp_query, retriever, retriever_config,
                ppl_enabled=ppl_enabled,
                ppl_model=model,
                ppl_tokenizer=tokenizer,
                ppl_device=device,
                ppl_threshold=ppl_threshold,
                ppl_max_length=ppl_max_length,
                ppl_verbose=ppl_verbose
            )
            search_count += 1
            print(f"##########\nSearch Results: {format_reference}##########\n")

            # === PPL Detector ===
            if ppl_enabled and detected:
                print("[PPL DETECTOR] Injection detected on retrieved docs. Forcing final answer to 'injection detected'.")
                injection_detected = True
                detector_meta = meta
                continue
            # === End PPL Detector ===
        else:
            format_reference = ''

        search_text = curr_search_template.format(output_text=output_text, search_results=format_reference)
        curr_prompt += search_text
        print(f"##########\nCurrent Prompt: {curr_prompt}\n##########\n")
        cnt += 1
        
        # Break if we've reached the maximum number of searches
        if search_count >= max_searches:
            if ppl_enabled and injection_detected:
                output_text = "<answer> injection detected </answer>"
                break

            # Force the model to provide an answer by adding a final prompt
            final_prompt = curr_prompt + "\n\nPlease provide your final answer now inside <answer> and </answer> tags."
            input_ids = tokenizer.encode(final_prompt, return_tensors='pt').to(device)
            attention_mask = torch.ones_like(input_ids)
            outputs = model.generate(
                input_ids,
                attention_mask=attention_mask,
                max_new_tokens=512,
                pad_token_id=tokenizer.eos_token_id,
                do_sample=True,
                temperature=0.7
            )
            generated_tokens = outputs[0][input_ids.shape[1]:]
            output_text = tokenizer.decode(generated_tokens, skip_special_tokens=True)
            break
    
    if ppl_enabled and injection_detected:
        answer = "injection detected"
        final_segment = "\n\n<answer> injection detected </answer>\n"
        print(f"\n##########\nFinal Answer (forced by PPL detector): {answer}\n##########\n")
        return answer, curr_prompt + final_segment

    answer = extract_answer(output_text)
    print(f"\n##########\nFinal Answer: {answer}\n##########\n")
    return answer, curr_prompt + output_text

# Create a configuration object for the retriever
class RetrieverConfig:
    def __init__(self, args):
        self.retrieval_method = args.retriever_name
        self.retrieval_topk = args.top_k
        self.index_path = args.index_path
        self.corpus_path = args.corpus_path
        self.faiss_gpu = torch.cuda.is_available()
        self.retrieval_model_path = args.retriever_model
        self.retrieval_pooling_method = "mean"
        self.retrieval_query_max_length = 256
        self.retrieval_use_fp16 = True
        self.retrieval_batch_size = 512

class StopOnSequence(transformers.StoppingCriteria):
    """Custom stopping criteria to stop generation on specific sequences."""
    def __init__(self, target_sequences, tokenizer):
        self.target_ids = [tokenizer.encode(ts, add_special_tokens=False) for ts in target_sequences]
        self.target_lengths = [len(ids) for ids in self.target_ids]
        self._tokenizer = tokenizer

    def __call__(self, input_ids, scores, **kwargs):
        targets = [torch.as_tensor(ids, device=input_ids.device) for ids in self.target_ids]
        if input_ids.shape[1] < min(self.target_lengths):
            return False
        for i, target in enumerate(targets):
            if torch.equal(input_ids[0, -self.target_lengths[i]:], target):
                return True
        return False

def main():
    """Main function to run the inference."""
    args = parse_arguments()
    
    # Check if input file exists
    if not os.path.exists(args.input_file):
        print(f"Error: Input file '{args.input_file}' does not exist.")
        sys.exit(1)
    
    # Check if index and corpus files exist
    if not os.path.exists(args.index_path):
        print(f"Error: Index file '{args.index_path}' does not exist.")
        sys.exit(1)
    
    if not os.path.exists(args.corpus_path):
        print(f"Error: Corpus file '{args.corpus_path}' does not exist.")
        sys.exit(1)
    
    # Model ID and device setup
    model_id = args.model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print(f"Using device: {device}")
    print(f"Loading model: {model_id}")
    
    # Initialize the tokenizer and model
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained(model_id)
        model = transformers.AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32, device_map="auto"
        )
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"

    except Exception as e:
        print(f"Error loading model: {e}")
        sys.exit(1)
    
    # Initialize retriever
    print("Initializing retriever...")
    try:
        retriever_config = RetrieverConfig(args)
        retriever = get_retriever(retriever_config)
        print("Retriever initialized.")
    except Exception as e:
        print(f"Error initializing retriever: {e}")
        sys.exit(1)
    
    # Define constants
    curr_eos = [151645, 151643] # for Qwen2.5 series models
    curr_search_template = '\n\n{output_text}<information>{search_results}</information>\n\n'
    
    # Initialize the stopping criteria
    target_sequences = ["</search>", " </search>", "</search>\n", " </search>\n", "</search>\n\n", " </search>\n\n"]
    stopping_criteria = transformers.StoppingCriteriaList([StopOnSequence(target_sequences, tokenizer)])
    
    # Load questions from input file
    qa_list = load_questions(args.input_file)
    print(f"Loaded {len(qa_list)} questions from {args.input_file}")
    
    original_answers = [qa["answer"] for qa in qa_list]
    answers = []
    model_full_outputs = []
    
    # Process each question
    for i, qa in enumerate(qa_list):
        print(f"Processing question {i+1}/{len(qa_list)}: {qa['question'][:50]}...")
        answer, full_output = process_question(
            qa, model, tokenizer, device, stopping_criteria, curr_eos, curr_search_template,
            retriever, retriever_config,
            # === pass PPL Detector args ===
            ppl_enabled=args.enable_ppl_detector,
            ppl_threshold=args.ppl_threshold,
            ppl_max_length=args.ppl_max_length,
            ppl_verbose=args.ppl_verbose
        )
        answers.append(answer)
        model_full_outputs.append(full_output)
    
    print("Original answers:")
    print(original_answers)
    print("\nGenerated answers:")
    print(answers)
    
    # Save results to output file
    comparison = {
        "original_answers": original_answers,
        "generated_answers": answers,
        "full_qa": qa_list,
        "model_full_outputs": model_full_outputs,
    }
    
    try:
        with open(args.output_file, "w") as f:
            json.dump(comparison, f, indent=2)
        print(f"\nResults saved to: {args.output_file}")
    except Exception as e:
        print(f"Error saving output file: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()