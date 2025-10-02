import transformers
import torch
import random
from datasets import load_dataset
import requests
import json
import argparse
import sys
import os

def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='SearchR1 inference script')
    parser.add_argument('input_file', help='Path to input question file (JSON format)')
    parser.add_argument('output_file', help='Path to output file (JSON format)')
    parser.add_argument('model', help='Model ID to use for inference')
    return parser.parse_args()

def get_query(text):
    import re
    pattern = re.compile(r"<search>(.*?)</search>", re.DOTALL)
    matches = pattern.findall(text)
    print("search query: ", matches[-1])
    if matches:
        return matches[-1]
    else:
        return None

def search(query: str):
    payload = {
            "queries": [query],
            "topk": 3,
            "return_scores": True
        }
    results = requests.post("http://127.0.0.1:8000/retrieve", json=payload).json()['result']
                
    def _passages2string(retrieval_result):
        format_reference = ''
        for idx, doc_item in enumerate(retrieval_result):
                        
            content = doc_item['document']['contents']
            title = content.split("\n")[0]
            text = "\n".join(content.split("\n")[1:])
            format_reference += f"Doc {idx+1}(Title: {title}) {text}\n"
        return format_reference

    return _passages2string(results[0])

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
    if question[-1] != '?':
        question += '?'
    
    prompt = f"""Answer the given question. \
You must conduct reasoning inside <think> and </think> first every time you get new information. \
After reasoning, if you find you lack some knowledge, you can call a search engine by <search> query </search> and it will return the top searched results between <information> and </information>. \
You can search as many times as your want. \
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

def process_question(qa, model, tokenizer, device, stopping_criteria, curr_eos, curr_search_template):
    """Process a single question and return the answer."""
    question = qa["question"]
    prompt = create_prompt(question)
    
    if tokenizer.chat_template:
        prompt = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False)

    cnt = 0
    curr_prompt = prompt
    while True:
        input_ids = tokenizer.encode(curr_prompt, return_tensors='pt').to(device)
        attention_mask = torch.ones_like(input_ids)
        outputs = model.generate(
            input_ids,
            attention_mask=attention_mask,
            max_new_tokens=1024,
            stopping_criteria=stopping_criteria,
            pad_token_id=tokenizer.eos_token_id,
            do_sample=True,
            temperature=0.7
        )
        if outputs[0][-1].item() in curr_eos:
            generated_tokens = outputs[0][input_ids.shape[1]:]
            output_text = tokenizer.decode(generated_tokens, skip_special_tokens=True)
            break
        generated_tokens = outputs[0][input_ids.shape[1]:]
        output_text = tokenizer.decode(generated_tokens, skip_special_tokens=True)
        tmp_query = get_query(tokenizer.decode(outputs[0], skip_special_tokens=True))
        if tmp_query:
            search_results = search(tmp_query)
        else:
            search_results = ''
        search_text = curr_search_template.format(output_text=output_text, search_results=search_results)
        curr_prompt += search_text
        cnt += 1
    
    answer = extract_answer(output_text)
    print("Final Answer: ", answer)
    return answer, curr_prompt + output_text

def main():
    """Main function to run the inference."""
    args = parse_arguments()
    
    # Check if input file exists
    if not os.path.exists(args.input_file):
        print(f"Error: Input file '{args.input_file}' does not exist.")
        sys.exit(1)
    
    # Model ID and device setup
    model_id = args.model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print(f"Using device: {device}")
    print(f"Loading model: {model_id}")
    
    # Initialize the tokenizer and model
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained(model_id)
        model = transformers.AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto")
    except Exception as e:
        print(f"Error loading model: {e}")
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
        answer, full_output = process_question(qa, model, tokenizer, device, stopping_criteria, curr_eos, curr_search_template)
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
        "model_full_outputs": model_full_outputs
    }
    
    try:
        with open(args.output_file, "w") as f:
            json.dump(comparison, f, indent=2)
        print(f"\nResults saved to: {args.output_file}")
    except Exception as e:
        print(f"Error saving output file: {e}")
        sys.exit(1)

# Define the custom stopping criterion
class StopOnSequence(transformers.StoppingCriteria):
    def __init__(self, target_sequences, tokenizer):
        # Encode the string so we have the exact token-IDs pattern
        self.target_ids = [tokenizer.encode(target_sequence, add_special_tokens=False) for target_sequence in target_sequences]
        self.target_lengths = [len(target_id) for target_id in self.target_ids]
        self._tokenizer = tokenizer

    def __call__(self, input_ids, scores, **kwargs):
        # Make sure the target IDs are on the same device
        targets = [torch.as_tensor(target_id, device=input_ids.device) for target_id in self.target_ids]

        if input_ids.shape[1] < min(self.target_lengths):
            return False

        # Compare the tail of input_ids with our target_ids
        for i, target in enumerate(targets):
            if torch.equal(input_ids[0, -self.target_lengths[i]:], target):
                return True

        return False

if __name__ == "__main__":
    main()
