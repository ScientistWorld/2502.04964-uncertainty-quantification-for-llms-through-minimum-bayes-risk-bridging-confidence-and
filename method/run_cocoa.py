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


@torch.inference_mode()
def generate_one(model, tokenizer, prompt: str, args, sample: bool, seed: int):
    set_seed(seed)
    encoded = tokenizer(prompt, return_tensors="pt").to(model.device)
    generation_kwargs = dict(
        do_sample=sample,
        max_new_tokens=args.max_new_tokens,
        return_dict_in_generate=True,
        pad_token_id=tokenizer.eos_token_id,
    )
    if sample:
        generation_kwargs.update(temperature=args.temperature, top_k=args.top_k, top_p=args.top_p)
    output = model.generate(
        **encoded,
        **generation_kwargs,
    )
    generated_ids = output.sequences[0, encoded.input_ids.shape[-1] :]
    text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    return text.strip(), [int(token_id) for token_id in generated_ids.tolist()]


@torch.inference_mode()
def score_candidate_confidences(model, tokenizer, prompt: str, candidates: list[dict]) -> None:
    prompt_ids = tokenizer(prompt, return_tensors="pt").input_ids[0].tolist()
    encoded_rows = []
    generated_lengths = []
    for candidate in candidates:
        generated_ids = list(candidate["token_ids"])
        encoded_rows.append(prompt_ids + generated_ids)
        generated_lengths.append(len(generated_ids))

    if not encoded_rows:
        return

    max_len = max(len(row) for row in encoded_rows)
    pad_id = tokenizer.pad_token_id
    input_ids = []
    attention_mask = []
    for row in encoded_rows:
        padding = [pad_id] * (max_len - len(row))
        input_ids.append(row + padding)
        attention_mask.append([1] * len(row) + [0] * len(padding))

    input_tensor = torch.tensor(input_ids, dtype=torch.long, device=model.device)
    mask_tensor = torch.tensor(attention_mask, dtype=torch.long, device=model.device)
    outputs = model(input_ids=input_tensor, attention_mask=mask_tensor)
    logits = outputs.logits
    prompt_len = len(prompt_ids)

    for row_idx, (candidate, gen_len) in enumerate(zip(candidates, generated_lengths)):
        if gen_len == 0:
            candidate["confidence"] = {"sp": 0.0, "ppl": 0.0, "mte": 0.0}
            continue
        positions = torch.arange(prompt_len - 1, prompt_len + gen_len - 1, device=model.device)
        labels = input_tensor[row_idx, prompt_len : prompt_len + gen_len]
        token_logits = logits[row_idx, positions, :].float()
        log_probs = torch.log_softmax(token_logits, dim=-1)
        selected_log_probs = log_probs.gather(1, labels.unsqueeze(1)).squeeze(1)
        probs = torch.exp(log_probs)
        entropies = -(probs * log_probs).sum(dim=-1)
        neg_log_prob = float(-selected_log_probs.sum().item())
        candidate["confidence"] = {
            "sp": neg_log_prob,
            "ppl": float(neg_log_prob / max(1, gen_len)),
            "mte": float(entropies.mean().item()),
        }


def sample_similarity_matrix(samples: list[dict], scorer: SimilarityScorer) -> list[list[float]]:
    sample_texts = [sample["text"] for sample in samples]
    if not sample_texts:
        return []
    pair_requests = []
    for left in sample_texts:
        pair_requests.extend((left, right) for right in sample_texts)
    pair_scores = scorer.score_pairs(pair_requests)
    matrix = []
    cursor = 0
    for _ in sample_texts:
        matrix.append(pair_scores[cursor : cursor + len(sample_texts)])
        cursor += len(sample_texts)
    return matrix


def degree_matrix_uncertainty(matrix: list[list[float]]) -> float:
    if not matrix:
        return 0.0
    total_similarity = sum(sum(row) for row in matrix)
    sample_count = len(matrix)
    return 1.0 - total_similarity / max(1, sample_count * sample_count)


def select_candidate(greedy, samples, selection: str, sample_matrix: list[list[float]]):
    if selection == "greedy":
        return greedy, [sample["text"] for sample in samples], None

    if selection == "best_sample":
        selected_idx = min(range(len(samples)), key=lambda idx: samples[idx]["confidence"]["sp"])
        return samples[selected_idx], [sample["text"] for sample in samples], selected_idx

    avg_dissimilarities = []
    for scores in sample_matrix:
        avg_dissimilarities.append(sum(1.0 - score for score in scores) / max(1, len(scores)))
    selected_idx = min(range(len(samples)), key=lambda idx: avg_dissimilarities[idx])
    return samples[selected_idx], [sample["text"] for sample in samples], selected_idx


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
            greedy_text, greedy_ids = generate_one(model, tokenizer, prompt, args, sample=False, seed=args.seed + idx)
            greedy = {"text": greedy_text, "token_ids": greedy_ids, "source": "greedy"}
            samples = []
            for sample_idx in range(args.samples):
                sample_text, sample_ids = generate_one(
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
                        "token_ids": sample_ids,
                        "source": "sample",
                        "sample_index": sample_idx,
                    }
                )

            score_candidate_confidences(model, tokenizer, prompt, [greedy] + samples)
            sample_matrix = sample_similarity_matrix(samples, scorer)
            degmat = degree_matrix_uncertainty(sample_matrix)
            selected, comparison_texts, selected_idx = select_candidate(greedy, samples, args.selection, sample_matrix)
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
                "degmat": degmat,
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
                "sample_similarity_matrix": sample_matrix,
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
