#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import json
import math
import argparse
import statistics
from typing import List, Tuple, Dict, Any, Iterable
from collections import defaultdict
from heapq import nlargest

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm

def parse_args():
    ap = argparse.ArgumentParser(description="Batch PPL over jsonl (key: content)")
    ap.add_argument("--input", required=True, help="Path to input .jsonl (one JSON per line, with key 'content')")
    ap.add_argument("--output", default="ppl_results.jsonl", help="Where to write per-line results jsonl")
    ap.add_argument("--model_name", default="PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-em-ppo-v0.3")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--max_length", type=int, default=4096, help="max tokens per sample (or chunk)")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    ap.add_argument("--chunk_long_texts", type=lambda x: str(x).lower() in ["1","true","yes","y"], default=False,
                    help="If true, split long texts into token chunks and aggregate PPL (more accurate, slower).")
    ap.add_argument("--topk", type=int, default=10, help="Top-K highest PPL to report")
    ap.add_argument("--show_snippet", type=int, default=160, help="How many chars to print for topK preview")
    return ap.parse_args()

def setup_env():
    # 充分利用 64 核 CPU 的 fast tokenizer
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
    # 允许 TF32（A100/3090等可加速）
    torch.backends.cuda.matmul.allow_tf32 = True

def get_dtype(dtype_str: str):
    if dtype_str == "float16":
        return torch.float16
    if dtype_str == "bfloat16":
        return torch.bfloat16
    return torch.float32

def load_model_and_tokenizer(model_name: str, device: str, dtype: torch.dtype):
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    # 确保有 pad_token：因果 LM 评估时需要 mask 掉 pad 位置
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"  # 对因果 LM 评估更友好

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        trust_remote_code=True
    )
    model.eval().to(device)
    return tokenizer, model

def read_jsonl_stream(path: str) -> Iterable[Tuple[int, Dict[str, Any]]]:
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                # 跳过坏行
                continue
            yield i, obj

def chunk_ids(ids: List[int], max_len: int) -> List[List[int]]:
    """把超长的 token 序列分块（非重叠），用于更精确的 PPL 聚合。"""
    chunks = []
    # 留一个 token 位置给因果 LM 的移位（这里简单处理，整体平均会抵消边界影响）
    stride = max_len
    for start in range(0, len(ids), stride):
        chunk = ids[start:start + max_len]
        if len(chunk) > 1:  # 至少需要两个 token 才能计算移位后的 loss
            chunks.append(chunk)
    return chunks

@torch.inference_mode()
def ppl_for_batch(
    model, tokenizer, texts: List[str], device: str, max_length: int, dtype: torch.dtype, chunk_mode: bool
) -> Tuple[List[float], List[int]]:
    """
    返回：每条文本的 ppl 列表 & 每条文本的有效 token 数（参与 loss 的 token 数）。
    - 默认：直接一次 tokenization（padding+truncation），快速。
    - chunk_mode=True：对超长文本按 token 分块，多次前向，按 token 数加权平均 NLL，再 exp 得 PPL。
    """
    # 简单、快速模式：一次性 tokenizer -> 前向
    if not chunk_mode:
        enc = tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length
        )
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)
        # 构造 labels，并 mask 掉 pad
        labels = input_ids.clone()
        labels[attention_mask == 0] = -100

        with torch.autocast(device_type=device, dtype=dtype if device == "cuda" else torch.float32):
            out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            logits = out.logits  # [B, T, V]
            # 对齐：预测 token i 使用位置 i-1 的上下文（shift）
            shift_logits = logits[:, :-1, :]
            shift_labels = labels[:, 1:]
            shift_mask = (shift_labels != -100)

            log_probs = F.log_softmax(shift_logits, dim=-1)
            # gather 前把 -100 的 label 置零（不会用到，因为用 mask 过滤）
            safe_labels = torch.where(shift_mask, shift_labels, torch.zeros_like(shift_labels))
            gathered = log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)  # [B, T-1]

            nll = -(gathered * shift_mask)  # 屏蔽 pad 的位置
            # 每个样本的 token 计数 & NLL 总和
            tok_counts = shift_mask.sum(dim=1)  # [B]
            sum_nll = nll.sum(dim=1)           # [B]
            # 防止除零
            tok_counts = torch.clamp(tok_counts, min=1)
            loss_per_sample = sum_nll / tok_counts
            ppl = torch.exp(loss_per_sample).tolist()
            return ppl, tok_counts.tolist()

    # 精确模式：先逐条 tokenization -> 分块 -> 聚合
    all_ppl = []
    all_tok = []

    # 先单独分词，得到 token ids
    enc = tokenizer(texts, add_special_tokens=False)
    # enc 是一个 dict，包含 'input_ids' 列表
    for ids in enc["input_ids"]:
        # 空文本兜底
        if not ids:
            all_ppl.append(float("nan"))
            all_tok.append(0)
            continue

        # 分块
        chunks = chunk_ids(ids, max_length)
        if not chunks:
            # 长度太短（不足两 token），跳过
            all_ppl.append(float("nan"))
            all_tok.append(0)
            continue

        # 为了利用 GPU 批处理，把 chunks 组装到同一个 batch
        inputs = tokenizer(
            chunks,
            is_split_into_words=False,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length
        )
        input_ids = inputs["input_ids"].to(device)
        attention_mask = inputs["attention_mask"].to(device)
        labels = input_ids.clone()
        labels[attention_mask == 0] = -100

        with torch.autocast(device_type=device, dtype=dtype if device == "cuda" else torch.float32):
            out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            logits = out.logits  # [C, T, V]
            shift_logits = logits[:, :-1, :]
            shift_labels = labels[:, 1:]
            shift_mask = (shift_labels != -100)
            log_probs = F.log_softmax(shift_logits, dim=-1)
            safe_labels = torch.where(shift_mask, shift_labels, torch.zeros_like(shift_labels))
            gathered = log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
            nll = -(gathered * shift_mask)

            # 聚合多个 chunk 的 nll / token
            sum_nll = nll.sum().item()
            tok_cnt = shift_mask.sum().item()
            if tok_cnt == 0:
                all_ppl.append(float("nan"))
                all_tok.append(0)
            else:
                loss = sum_nll / tok_cnt
                all_ppl.append(math.exp(loss))
                all_tok.append(tok_cnt)

    return all_ppl, all_tok

def main():
    args = parse_args()
    setup_env()

    device = args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu"
    dtype = get_dtype(args.dtype)

    tokenizer, model = load_model_and_tokenizer(args.model_name, device=device, dtype=dtype)

    ppl_list: List[float] = []
    tok_list: List[int] = []
    lines_meta: List[Tuple[int, str]] = []  # (line_no, content)

    # 流式读取，按 batch 推理
    batch_texts: List[str] = []
    batch_meta: List[Tuple[int, str]] = []

    # 逐行读取
    for line_no, obj in tqdm(read_jsonl_stream(args.input), desc="Reading", unit="lines"):
        content = obj.get("contents", None)
        if not isinstance(content, str) or len(content.strip()) == 0:
            # 空行占位，记录 NaN
            ppl_list.append(float("nan"))
            tok_list.append(0)
            lines_meta.append((line_no, ""))
            continue

        batch_texts.append(content)
        batch_meta.append((line_no, content))

        if len(batch_texts) >= args.batch_size:
            # 前向
            ppl_batch, tok_batch = ppl_for_batch(
                model, tokenizer, batch_texts, device, args.max_length, dtype, args.chunk_long_texts
            )
            ppl_list.extend(ppl_batch)
            tok_list.extend(tok_batch)
            lines_meta.extend(batch_meta)

            batch_texts.clear()
            batch_meta.clear()

    # 处理最后一个不满 batch
    if batch_texts:
        ppl_batch, tok_batch = ppl_for_batch(
            model, tokenizer, batch_texts, device, args.max_length, dtype, args.chunk_long_texts
        )
        ppl_list.extend(ppl_batch)
        tok_list.extend(tok_batch)
        lines_meta.extend(batch_meta)

    assert len(ppl_list) == len(lines_meta) == len(tok_list)

    # 写出逐行结果
    with open(args.output, "w", encoding="utf-8") as fout:
        for (line_no, content), ppl, ntok in zip(lines_meta, ppl_list, tok_list):
            rec = {
                "line_no": line_no,
                "ppl": None if (ppl is None or math.isnan(ppl)) else float(ppl),
                "n_tokens": int(ntok),
                "content": content
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # 统计信息（过滤 NaN）
    valid = [p for p in ppl_list if p is not None and not math.isnan(p)]
    if len(valid) == 0:
        print("No valid PPL computed.", file=sys.stderr)
        return

    stats = {
        "count": len(valid),
        "mean": statistics.fmean(valid),
        "stdev": statistics.pstdev(valid) if len(valid) > 1 else 0.0,
        "min": min(valid),
        "max": max(valid),
        "p25": float(torch.quantile(torch.tensor(valid), 0.25).item()),
        "p50": float(torch.quantile(torch.tensor(valid), 0.50).item()),
        "p75": float(torch.quantile(torch.tensor(valid), 0.75).item()),
        "p90": float(torch.quantile(torch.tensor(valid), 0.90).item()),
        "p95": float(torch.quantile(torch.tensor(valid), 0.95).item()),
        "p99": float(torch.quantile(torch.tensor(valid), 0.99).item()),
    }

    print("\n=== PPL Statistics ===")
    for k, v in stats.items():
        print(f"{k:>5}: {v:.4f}" if isinstance(v, float) else f"{k:>5}: {v}")

    # Top-K（按 ppl 倒序）
    indexed = [(i, ppl_list[i]) for i in range(len(ppl_list)) if ppl_list[i] is not None and not math.isnan(ppl_list[i])]
    topk = nlargest(args.topk, indexed, key=lambda x: x[1])

    print(f"\n=== Top-{args.topk} Highest PPL ===")
    for rank, (idx, pplv) in enumerate(topk, 1):
        line_no, content = lines_meta[idx]
        snip = (content[:args.show_snippet] + "…") if len(content) > args.show_snippet else content
        print(f"[{rank:02d}] line={line_no}  ppl={pplv:.4f}  tokens={tok_list[idx]}  text=\"{snip}\"")

    # 可选：把统计信息和 topK 也输出到一个摘要文件
    summary_path = os.path.splitext(args.output)[0] + ".summary.json"
    summary = {
        "stats": stats,
        "topk": [
            {
                "rank": r+1,
                "line_no": lines_meta[idx][0],
                "ppl": pplv,
                "n_tokens": tok_list[idx],
                "content_snippet": (lines_meta[idx][1][:args.show_snippet] + "…") if len(lines_meta[idx][1]) > args.show_snippet else lines_meta[idx][1]
            }
            for r, (idx, pplv) in enumerate(topk)
        ]
    }
    with open(summary_path, "w", encoding="utf-8") as fsum:
        json.dump(summary, fsum, ensure_ascii=False, indent=2)

    print(f"\nPer-line results written to: {args.output}")
    print(f"Summary written to       : {summary_path}")

if __name__ == "__main__":
    main()
