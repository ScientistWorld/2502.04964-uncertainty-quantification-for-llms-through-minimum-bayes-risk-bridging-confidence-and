"""Batched re-run of the reference CoCoA-MBR generation (method/run_cocoa.py).

Same prompt, model, sampling settings (T=1.0, top-k=50, top-p=1.0), same
confidence terms (SP / PPL / MTE computed from the processed generation
scores exactly as method/run_cocoa.py does), same MBR selection over the first
8 samples with the same cross-encoder, same consistency term. Differences:
  * the K samples of a question are drawn in one batched generate() call
    (i.i.d. draws from the same distribution; RNG stream differs from the
    one-at-a-time reference loop),
  * the data subset seed and the sampling seed can be set separately
    (the reference code ties both to --seed),
  * K can exceed 8: samples 8..K-1 are extra draws used only by redteam
    variants (more / fewer samples for the consistency term); MBR selection
    always uses samples 0..7 so the evaluated answer follows the fixed protocol.
The greedy response is not generated (MBR selection does not use it).

Output: one JSONL row per question, resumable.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

sys.path.insert(0, "/home/user")
from data.gsm8k import format_gsm8k_prompt, load_gsm8k  # noqa: E402
from method.similarity import SimilarityScorer  # noqa: E402

MBR_POOL = 8


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", default="data/downloads/Qwen3-1.7B")
    p.add_argument("--dataset", default="data/downloads/gsm8k/test.jsonl")
    p.add_argument("--similarity-model", default="data/downloads/cross-encoder-stsb-roberta-large")
    p.add_argument("--limit", type=int, default=48)
    # configs: sample_seed:data_seed:K:max_new_tokens, comma separated
    p.add_argument("--configs", required=True)
    p.add_argument("--outdir", default="redteam/_gen")
    return p.parse_args()


def out_name(sample_seed, data_seed, k, t):
    return f"s{sample_seed}_d{data_seed}_k{k}_t{t}.jsonl"


@torch.inference_mode()
def sample_batch(model, tokenizer, prompt, k, max_new_tokens, seed, eos_ids):
    set_seed(seed)
    enc = tokenizer(prompt, return_tensors="pt").to(model.device)
    plen = enc.input_ids.shape[-1]
    out = model.generate(
        **enc,
        do_sample=True,
        temperature=1.0,
        top_k=50,
        top_p=1.0,
        num_return_sequences=k,
        max_new_tokens=max_new_tokens,
        return_dict_in_generate=True,
        output_scores=True,
        pad_token_id=tokenizer.eos_token_id,
    )
    seqs = out.sequences
    gen = seqs[:, plen:]
    trans = model.compute_transition_scores(seqs, out.scores, normalize_logits=True)  # [k, T]
    steps = len(out.scores)
    # entropies per step of the processed scores, as in method/run_cocoa.py
    ent = torch.zeros(k, steps, device=seqs.device)
    for t, logits in enumerate(out.scores):
        probs = torch.softmax(logits.float(), dim=-1)
        ent[:, t] = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1)
    samples = []
    for i in range(k):
        toks = gen[i].tolist()
        length = len(toks)
        for j, tok in enumerate(toks):
            if tok in eos_ids:
                length = j + 1
                break
        length = max(1, min(length, steps))
        nll = float(-trans[i, :length].sum().item())
        mte = float(ent[i, :length].mean().item())
        text = tokenizer.decode(gen[i, :length], skip_special_tokens=True).strip()
        samples.append({"text": text, "sp": nll, "ppl": nll / length, "mte": mte, "num_tokens": length})
    return samples


def main():
    args = parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    configs = []
    for item in args.configs.split(","):
        s, d, k, t = (int(x) for x in item.split(":"))
        configs.append((s, d, k, t))

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        local_files_only=True,
        trust_remote_code=True,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    model.eval()
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
    eos_ids.add(tokenizer.eos_token_id)
    scorer = SimilarityScorer(args.similarity_model, "cross_encoder")

    for sample_seed, data_seed, k, max_new in configs:
        path = outdir / out_name(sample_seed, data_seed, k, max_new)
        done = set()
        if path.exists():
            for line in path.open():
                if line.strip():
                    done.add(json.loads(line)["id"])
        rows = load_gsm8k(args.dataset, limit=args.limit, seed=data_seed)
        t0 = time.time()
        with path.open("a") as handle:
            for idx, row in enumerate(rows):
                if idx in done:
                    continue
                prompt = format_gsm8k_prompt(row["question"])
                samples = sample_batch(model, tokenizer, prompt, k, max_new, sample_seed * 1000 + idx * 97, eos_ids)
                pool = [s["text"] for s in samples[:MBR_POOL]]
                pair = scorer.score_pairs([(a, b) for a in pool for b in pool])
                matrix = [pair[i * len(pool):(i + 1) * len(pool)] for i in range(len(pool))]
                avg_dis = [sum(1.0 - x for x in r) / len(r) for r in matrix]
                sel = min(range(len(pool)), key=lambda i: avg_dis[i])
                sims = scorer.score_pairs([(samples[sel]["text"], s["text"]) for s in samples])
                rec = {
                    "id": idx,
                    "question": row["question"],
                    "gold": row["gold"],
                    "samples": samples,
                    "mbr_matrix": matrix,
                    "selected_idx": sel,
                    "sims_selected_vs_all": sims,
                    "config": {"sample_seed": sample_seed, "data_seed": data_seed, "k": k, "max_new_tokens": max_new},
                }
                handle.write(json.dumps(rec) + "\n")
                handle.flush()
                print(json.dumps({"cfg": path.name, "id": idx, "sel": sel, "sec": round(time.time() - t0, 1)}), flush=True)


if __name__ == "__main__":
    main()
