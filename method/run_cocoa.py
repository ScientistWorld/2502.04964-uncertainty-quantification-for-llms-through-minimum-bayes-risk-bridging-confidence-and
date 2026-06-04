import argparse
import json
import math
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from data.gsm8k import extract_gsm8k_answer, format_gsm8k_prompt, load_gsm8k
from method.similarity import SimilarityScorer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default="data/downloads/Qwen3-1.7B")
    parser.add_argument("--dataset", default="data/downloads/gsm8k/test.jsonl")
    parser.add_argument("--output", default="checkpoints/cocoa_gsm8k/predictions.jsonl")
    parser.add_argument("--limit", type=int, default=64)
    parser.add_argument("--samples", type=int, default=6)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--selection", choices=["greedy", "best_sample", "mbr"], default="greedy")
    parser.add_argument("--similarity", choices=["cross_encoder", "lexical"], default="cross_encoder")
    parser.add_argument("--similarity-model", default="data/downloads/cross-encoder-stsb-roberta-large")
    return parser.parse_args()


def transition_stats(model, generated, scores, prompt_len: int) -> tuple[float, float, float]:
    gen_tokens = generated[:, prompt_len:]
    trans = model.compute_transition_scores(generated, scores, normalize_logits=True)[0]
    if trans.numel() == 0:
        return 0.0, 0.0, 0.0
    token_count = int(gen_tokens.shape[-1])
    neg_log_prob = float(-trans.sum().item())
    ppl_unc = float(neg_log_prob / max(1, token_count))

    entropies = []
    for logits in scores:
        probs = torch.softmax(logits[0].float(), dim=-1)
        entropy = -(probs * torch.log(probs.clamp_min(1e-12))).sum()
        entropies.append(float(entropy.item()))
    mte = float(sum(entropies) / max(1, len(entropies)))
    return neg_log_prob, ppl_unc, mte


@torch.inference_mode()
def generate_one(model, tokenizer, prompt: str, args, sample: bool, seed: int):
    set_seed(seed)
    encoded = tokenizer(prompt, return_tensors="pt").to(model.device)
    generation_kwargs = dict(
        do_sample=sample,
        max_new_tokens=args.max_new_tokens,
        return_dict_in_generate=True,
        output_scores=True,
        pad_token_id=tokenizer.eos_token_id,
    )
    if sample:
        generation_kwargs.update(temperature=args.temperature, top_k=args.top_k, top_p=args.top_p)
    output = model.generate(
        **encoded,
        **generation_kwargs,
    )
    text = tokenizer.decode(output.sequences[0, encoded.input_ids.shape[-1] :], skip_special_tokens=True)
    sp, ppl, mte = transition_stats(model, output.sequences, output.scores, encoded.input_ids.shape[-1])
    return text.strip(), {"sp": sp, "ppl": ppl, "mte": mte}


def select_candidate(greedy, samples, scorer: SimilarityScorer, selection: str):
    if selection == "greedy":
        return greedy, [sample["text"] for sample in samples], None

    if selection == "best_sample":
        selected_idx = min(range(len(samples)), key=lambda idx: samples[idx]["confidence"]["sp"])
        return samples[selected_idx], [sample["text"] for sample in samples], selected_idx

    sample_texts = [sample["text"] for sample in samples]
    pair_requests = []
    for candidate in sample_texts:
        pair_requests.extend((candidate, other) for other in sample_texts)
    pair_scores = scorer.score_pairs(pair_requests)
    avg_dissimilarities = []
    cursor = 0
    for _ in sample_texts:
        scores = pair_scores[cursor : cursor + len(sample_texts)]
        cursor += len(sample_texts)
        avg_dissimilarities.append(sum(1.0 - score for score in scores) / max(1, len(scores)))
    selected_idx = min(range(len(samples)), key=lambda idx: avg_dissimilarities[idx])
    return samples[selected_idx], sample_texts, selected_idx


def main() -> None:
    args = parse_args()
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        local_files_only=True,
        trust_remote_code=True,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    model.eval()
    scorer = SimilarityScorer(args.similarity_model, args.similarity)
    rows = load_gsm8k(args.dataset, limit=args.limit, seed=args.seed)

    with output_path.open("w") as handle:
        for idx, row in enumerate(rows):
            prompt = format_gsm8k_prompt(row["question"])
            greedy_text, conf = generate_one(model, tokenizer, prompt, args, sample=False, seed=args.seed + idx)
            greedy = {"text": greedy_text, "confidence": conf, "source": "greedy"}
            samples = []
            for sample_idx in range(args.samples):
                sample_text, sample_conf = generate_one(
                    model,
                    tokenizer,
                    prompt,
                    args,
                    sample=True,
                    seed=args.seed * 1000 + idx * 97 + sample_idx,
                )
                samples.append(
                    {
                        "text": sample_text,
                        "confidence": sample_conf,
                        "source": "sample",
                        "sample_index": sample_idx,
                    }
                )

            selected, comparison_texts, selected_idx = select_candidate(greedy, samples, scorer, args.selection)
            selected_text = selected["text"]
            selected_conf = selected["confidence"]
            similarities = scorer.score_pairs([(selected_text, sample_text) for sample_text in comparison_texts])
            u_cons = sum(1.0 - score for score in similarities) / max(1, len(similarities))
            prediction = extract_gsm8k_answer(selected_text)
            quality = 1.0 if prediction == row["gold"] else 0.0
            uncertainties = {
                "sp": selected_conf["sp"],
                "ppl": selected_conf["ppl"],
                "mte": selected_conf["mte"],
                "consistency": u_cons,
                "cocoa_sp": selected_conf["sp"] * u_cons,
                "cocoa_ppl": selected_conf["ppl"] * u_cons,
                "cocoa_mte": selected_conf["mte"] * u_cons,
            }
            record = {
                "id": idx,
                "question": row["question"],
                "gold": row["gold"],
                "prediction": prediction,
                "response": selected_text,
                "greedy_response": greedy_text,
                "samples": samples,
                "similarities": similarities,
                "quality": quality,
                "uncertainties": uncertainties,
                "selection": {"mode": args.selection, "selected_sample_index": selected_idx},
                "config": {
                    "samples": args.samples,
                    "selection": args.selection,
                    "similarity": args.similarity,
                    "temperature": args.temperature,
                    "top_k": args.top_k,
                    "top_p": args.top_p,
                    "model_path": args.model_path,
                },
            }
            handle.write(json.dumps(record) + "\n")
            handle.flush()
            print(
                json.dumps(
                    {
                        "id": idx,
                        "quality": quality,
                        "gold": row["gold"],
                        "prediction": prediction,
                        "u_cons": round(u_cons, 4),
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
