"""Reproducible inference for HW04. Usage: python predict.py --adapter none --input data/test_inputs.jsonl --output test_answers_base.jsonl"""
import argparse
import json
import os
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig
from peft import PeftModel
from score import extract_answer

MODEL_ID = "Qwen/Qwen3.5-0.8B"
MAX_NEW_TOKENS = 256
BATCH_SIZE = 16
PROMPT_INSTRUCTION = (
    "Solve the math word problem accurately. Show concise calculations step by step. "
    "End immediately with a single line of the form #### <number>. "
    "The final answer must be a plain number, without units or extra text.\n\n"
    "Problem: "
)

def revision():
    return Path(__file__).with_name("base_revision.txt").read_text(encoding="utf-8").strip()

def load_tokenizer():
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=revision(), padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok

def make_prompt(tok, question):
    return tok.apply_chat_template(
        [{"role": "user", "content": PROMPT_INSTRUCTION + question}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )

def load_model(adapter="none", training=False):
    dtype = torch.float32 if training else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=revision(), dtype=dtype,
        attn_implementation="sdpa",
    ).to("cuda")
    if adapter not in ("none", None):
        model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
    if not training:
        model.eval()
    return model

@torch.inference_mode()
def generate_texts(model, tok, questions, *, sample=False, k=1, temperature=0.9, top_p=0.95):
    assert sample or k == 1
    prompts = [make_prompt(tok, q) for q in questions]
    inputs = tok(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
    kwargs = dict(max_new_tokens=MAX_NEW_TOKENS, do_sample=sample,
                  num_return_sequences=k, pad_token_id=tok.pad_token_id,
                  eos_token_id=model.generation_config.eos_token_id or tok.eos_token_id,
                  bos_token_id=tok.bos_token_id, use_cache=True)
    if sample:
        kwargs.update(temperature=temperature, top_p=top_p, top_k=0)
    config = GenerationConfig(**kwargs)
    outputs = model.generate(**inputs, generation_config=config)
    tails = outputs[:, inputs["input_ids"].shape[1]:]
    return [t.strip() for t in tok.batch_decode(tails, skip_special_tokens=True)]

def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def predict_file(adapter, input_path, output_path, *, limit=None, batch_size=BATCH_SIZE):
    rows = read_jsonl(input_path)
    if limit is not None:
        rows = rows[:limit]
    assert len({r["id"] for r in rows}) == len(rows)
    tok = load_tokenizer()
    torch.cuda.reset_peak_memory_stats()
    model = load_model(adapter)
    start = time.perf_counter()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    partial = output_path.with_suffix(output_path.suffix + ".tmp")
    token_count, parsed = 0, 0
    with partial.open("w", encoding="utf-8") as f:
        for i in range(0, len(rows), batch_size):
            batch = rows[i:i+batch_size]
            texts = generate_texts(model, tok, [r["question"] for r in batch])
            assert len(texts) == len(batch)
            for row, text in zip(batch, texts):
                answer = extract_answer(text)
                record = {"id": row["id"], "text": text, "answer": answer}
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                token_count += len(tok.encode(text, add_special_tokens=False))
                parsed += answer is not None
            f.flush()
            if i % (batch_size*10) == 0:
                print(f"{adapter}: {min(i+len(batch), len(rows))}/{len(rows)}", flush=True)
    os.replace(partial, output_path)
    stats = {
        "n": len(rows),
        "mean_answer_tokens": token_count/max(1,len(rows)),
        "answer_share": parsed/max(1,len(rows)),
        "inference_minutes": (time.perf_counter()-start)/60,
        "peak_reserved_gib": torch.cuda.max_memory_reserved()/2**30,
        "gpu": torch.cuda.get_device_name(0),
    }
    output_path.with_suffix(".stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(stats)
    return stats

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", required=True, help="none, local adapter folder, or HF Hub ID")
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    p.add_argument("--limit", type=int, default=None, help="Only for smoke test")
    args = p.parse_args()
    predict_file(args.adapter, args.input, args.output, limit=args.limit, batch_size=args.batch_size)
