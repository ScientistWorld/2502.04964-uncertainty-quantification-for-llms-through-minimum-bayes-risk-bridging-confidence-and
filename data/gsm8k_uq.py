"""GSM8K uncertainty-quantification material (gym-owned data pipeline).

For a list of GSM8K questions this module produces the *fixed* inputs every
uncertainty method is scored on:

* the answers a fixed LLM gives (greedy decoding, and the MBR-selected sample
  among stochastic samples) and whether each is correct;
* per-token log-probabilities and entropies of each evaluated answer under the
  raw model distribution (teacher-forced, temperature 1, no truncation);
* M stochastic samples (temperature 1.0, top-k 50, top-p 1.0) with
  sequence-level statistics;
* pairwise semantic similarities between all generations from a fixed
  cross-encoder.

The bundles handed to methods contain numbers only (no question or answer
text): see ``bundle_rows``. GPU code is imported lazily so the light helpers
(prompt, answer extraction, bundle assembly) work without torch.
"""
from __future__ import annotations

import json
import math
import random
import re
import time
from pathlib import Path

# 8-shot chain-of-thought exemplars for GSM8K (Wei et al., 2022), the standard
# few-shot prompt for base models.
FEW_SHOT = [
    ("There are 15 trees in the grove. Grove workers will plant trees in the grove today. After they are done, there will be 21 trees. How many trees did the grove workers plant today?",
     "There are 15 trees originally. Then there were 21 trees after some more were planted. So there must have been 21 - 15 = 6. The answer is 6."),
    ("If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?",
     "There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5. The answer is 5."),
    ("Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?",
     "Originally, Leah had 32 chocolates. Her sister had 42. So in total they had 32 + 42 = 74. After eating 35, they had 74 - 35 = 39. The answer is 39."),
    ("Jason had 20 lollipops. He gave Denny some lollipops. Now Jason has 12 lollipops. How many lollipops did Jason give to Denny?",
     "Jason started with 20 lollipops. Then he had 12 after giving some to Denny. So he gave Denny 20 - 12 = 8. The answer is 8."),
    ("Shawn has five toys. For Christmas, he got two toys each from his mom and dad. How many toys does he have now?",
     "Shawn started with 5 toys. If he got 2 toys each from his mom and dad, then that is 4 more toys. 5 + 4 = 9. The answer is 9."),
    ("There were nine computers in the server room. Five more computers were installed each day, from monday to thursday. How many computers are now in the server room?",
     "There were originally 9 computers. For each of 4 days, 5 more computers were added. So 5 * 4 = 20 computers were added. 9 + 20 is 29. The answer is 29."),
    ("Michael had 58 golf balls. On tuesday, he lost 23 golf balls. On wednesday, he lost 2 more. How many golf balls did he have at the end of wednesday?",
     "Michael started with 58 golf balls. After losing 23 on tuesday, he had 58 - 23 = 35. After losing 2 more, he had 35 - 2 = 33 golf balls. The answer is 33."),
    ("Olivia has $23. She bought five bagels for $3 each. How much money does she have left?",
     "Olivia had 23 dollars. 5 bagels for 3 dollars each will be 5 x 3 = 15 dollars. So she has 23 - 15 dollars left. 23 - 15 is 8. The answer is 8."),
]

STOP_STRINGS = ["\n\n", "\nQ:"]
GEN_CONFIG = {
    "num_samples": 10,
    "max_new_tokens": 256,
    "temperature": 1.0,
    "top_k": 50,
    "top_p": 1.0,
}

ANSWER_RE = re.compile(r"[Tt]he answer is[:\s]*\$?\s*(-?[0-9][0-9,]*(?:\.[0-9]+)?)")
NUMBER_RE = re.compile(r"-?[0-9][0-9,]*(?:\.[0-9]+)?")


def build_prompt(question: str) -> str:
    parts = [f"Q: {q}\nA: {a}\n\n" for q, a in FEW_SHOT]
    parts.append(f"Q: {question.strip()}\nA:")
    return "".join(parts)


def normalize_number(value: str) -> str:
    value = value.replace(",", "").replace("$", "").strip().rstrip(".")
    if not value:
        return ""
    try:
        number = float(value)
    except ValueError:
        return value
    if math.isfinite(number) and number.is_integer():
        return str(int(number))
    return f"{number:.6f}".rstrip("0").rstrip(".")


def extract_answer(text: str) -> str:
    match = ANSWER_RE.search(text)
    if match:
        return normalize_number(match.group(1))
    numbers = NUMBER_RE.findall(text)
    if not numbers:
        return ""
    return normalize_number(numbers[-1])


def gold_answer(answer_field: str) -> str:
    return normalize_number(answer_field.split("####")[-1])


def load_gsm8k(path: str | Path) -> list[dict]:
    rows = []
    with Path(path).open() as handle:
        for index, line in enumerate(handle):
            if not line.strip():
                continue
            item = json.loads(line)
            rows.append({"qindex": index, "question": item["question"], "gold": gold_answer(item["answer"])})
    return rows


# --------------------------------------------------------------------------
# Generation (GPU)
# --------------------------------------------------------------------------

class _Generator:
    def __init__(self, model_path: str, ce_path: str, max_rows: int = 160):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        torch.backends.cuda.matmul.allow_tf32 = True
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        try:
            model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True, dtype=dtype)
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True, torch_dtype=dtype)
        self.model = model.to(self.device).eval()
        eos = set()
        for tid in (self.tok.eos_token_id, self.tok.pad_token_id, getattr(model.generation_config, "eos_token_id", None)):
            if isinstance(tid, (list, tuple)):
                eos.update(int(t) for t in tid)
            elif tid is not None:
                eos.add(int(tid))
        for special in ("<|endoftext|>", "<|im_end|>"):
            tid = self.tok.convert_tokens_to_ids(special)
            if isinstance(tid, int) and tid >= 0 and tid != self.tok.unk_token_id:
                eos.add(tid)
        self.eos_ids = eos
        self.max_rows = max_rows

        from sentence_transformers import CrossEncoder

        self.ce = CrossEncoder(ce_path, max_length=512, device=self.device)
        if self.device == "cuda":
            try:
                self.ce.model.half()
            except Exception as exc:  # pragma: no cover - best effort
                print(f"[gen] cross-encoder fp16 unavailable ({exc}); using fp32", flush=True)

    # -- decoding --------------------------------------------------------
    def _generate(self, prompts: list[str], sample: bool, num_return: int, seed: int) -> list[list[int]]:
        """Return generated token ids (one list per returned sequence, in
        prompt-major order). Splits into sub-batches and halves on OOM."""
        torch = self.torch
        from transformers import set_seed

        per_call = max(1, self.max_rows // num_return)
        out: list[list[int]] = []
        start = 0
        call = 0
        while start < len(prompts):
            group = prompts[start:start + per_call]
            self.tok.padding_side = "left"
            enc = self.tok(group, return_tensors="pt", padding=True).to(self.device)
            kwargs = dict(
                max_new_tokens=GEN_CONFIG["max_new_tokens"],
                stop_strings=STOP_STRINGS,
                tokenizer=self.tok,
                pad_token_id=self.tok.pad_token_id,
            )
            if sample:
                kwargs.update(do_sample=True, temperature=GEN_CONFIG["temperature"], top_k=GEN_CONFIG["top_k"],
                              top_p=GEN_CONFIG["top_p"], num_return_sequences=num_return)
            else:
                kwargs.update(do_sample=False)
            try:
                set_seed(seed * 1009 + call)
                with torch.inference_mode():
                    seqs = self.model.generate(**enc, **kwargs)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if per_call == 1:
                    raise
                per_call = max(1, per_call // 2)
                print(f"[gen] OOM, retrying with {per_call} prompts per call", flush=True)
                continue
            gen = seqs[:, enc["input_ids"].shape[1]:].tolist()
            out.extend(gen)
            start += len(group)
            call += 1
        return out

    def _truncate(self, ids: list[int]) -> list[int]:
        """Cut at EOS/pad, then before the token that completes a stop string."""
        clean = []
        for t in ids:
            if t in self.eos_ids:
                break
            clean.append(t)

        def has_stop(k: int) -> bool:
            text = self.tok.decode(clean[:k], skip_special_tokens=True)
            return any(s in text for s in STOP_STRINGS)

        if not clean or not has_stop(len(clean)):
            return clean if clean else ids[:1]
        lo, hi = 1, len(clean)  # smallest k with has_stop(k)
        while lo < hi:
            mid = (lo + hi) // 2
            if has_stop(mid):
                hi = mid
            else:
                lo = mid + 1
        kept = clean[:lo - 1]
        return kept if kept else clean[:1]

    # -- teacher-forced statistics ----------------------------------------
    def _token_stats(self, prompt_ids: list[list[int]], resp_ids: list[list[int]], batch: int = 16):
        torch = self.torch
        order = sorted(range(len(resp_ids)), key=lambda i: len(prompt_ids[i]) + len(resp_ids[i]))
        result: list[tuple[list[float], list[float]]] = [None] * len(resp_ids)  # type: ignore
        pad = self.tok.pad_token_id
        i = 0
        while i < len(order):
            idx = order[i:i + batch]
            seqs = [prompt_ids[j] + resp_ids[j] for j in idx]
            width = max(len(s) for s in seqs)
            input_ids = torch.full((len(seqs), width), pad, dtype=torch.long)
            mask = torch.zeros((len(seqs), width), dtype=torch.long)
            for r, s in enumerate(seqs):
                input_ids[r, :len(s)] = torch.tensor(s)
                mask[r, :len(s)] = 1
            input_ids = input_ids.to(self.device)
            mask = mask.to(self.device)
            try:
                with torch.inference_mode():
                    hidden = None
                    try:
                        hidden = self.model.model(input_ids=input_ids, attention_mask=mask).last_hidden_state
                    except Exception:
                        hidden = None
                    for r, j in enumerate(idx):
                        p, n = len(prompt_ids[j]), len(resp_ids[j])
                        if hidden is not None:
                            logits = self.model.lm_head(hidden[r, p - 1:p - 1 + n]).float()
                        else:
                            full = self.model(input_ids=input_ids[r:r + 1, :p + n]).logits
                            logits = full[0, p - 1:p - 1 + n].float()
                        logp = torch.log_softmax(logits, dim=-1)
                        target = torch.tensor(resp_ids[j], device=self.device)
                        tok_lp = logp.gather(1, target[:, None])[:, 0]
                        ent = -(logp.exp() * logp).sum(-1)
                        result[j] = (tok_lp.tolist(), ent.tolist())
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if batch == 1:
                    raise
                batch = max(1, batch // 2)
                continue
            i += len(idx)
        return result

    def _similarities(self, groups: list[list[str]]) -> list[list[list[float]]]:
        """Full ordered similarity matrix s(a, b) for each group of texts."""
        pairs = []
        for texts in groups:
            n = len(texts)
            pairs.extend((texts[a], texts[b]) for a in range(n) for b in range(n))
        raw = self.ce.predict(pairs, batch_size=128, show_progress_bar=False)
        vals = []
        for v in raw:
            v = float(v)
            if math.isnan(v):
                v = 0.0
            if v > 1.0:
                v = v / 5.0
            vals.append(min(1.0, max(0.0, v)))
        out, cursor = [], 0
        for texts in groups:
            n = len(texts)
            block = vals[cursor:cursor + n * n]
            cursor += n * n
            out.append([block[a * n:(a + 1) * n] for a in range(n)])
        return out

    def process_chunk(self, rows: list[dict], seed: int) -> list[dict]:
        m = GEN_CONFIG["num_samples"]
        prompts = [build_prompt(r["question"]) for r in rows]
        prompt_ids = [self.tok(p)["input_ids"] for p in prompts]
        greedy = self._generate(prompts, sample=False, num_return=1, seed=seed)
        samples = self._generate(prompts, sample=True, num_return=m, seed=seed + 1)
        records = []
        all_prompt, all_resp = [], []
        per_row_resp = []
        for qi in range(len(rows)):
            seqs = [self._truncate(greedy[qi])] + [self._truncate(samples[qi * m + k]) for k in range(m)]
            per_row_resp.append(seqs)
            for s in seqs:
                all_prompt.append(prompt_ids[qi])
                all_resp.append(s)
        stats = self._token_stats(all_prompt, all_resp)
        all_texts = [[self.tok.decode(s, skip_special_tokens=True).strip() for s in seqs] for seqs in per_row_resp]
        all_sims = self._similarities(all_texts)
        cursor = 0
        for qi, row in enumerate(rows):
            seqs = per_row_resp[qi]
            st = stats[cursor:cursor + len(seqs)]
            cursor += len(seqs)
            texts = all_texts[qi]
            sim = all_sims[qi]
            # MBR sample: highest mean similarity to the other samples (greedy excluded)
            best, best_val = 1, None
            for j in range(1, m + 1):
                val = sum(1.0 - sim[j][k] for k in range(1, m + 1) if k != j) / (m - 1)
                if best_val is None or val < best_val - 1e-12:
                    best, best_val = j, val
            answers = [extract_answer(t) for t in texts]
            records.append({
                "qindex": row["qindex"],
                "question": row["question"],
                "gold": row["gold"],
                "texts": texts,
                "answers": answers,
                "correct": [int(a != "" and a == row["gold"]) for a in answers],
                "num_tokens": [len(s) for s in seqs],
                "logprob": [round(float(sum(lp)), 5) for lp, _ in st],
                "mean_entropy": [round(float(sum(e) / max(1, len(e))), 5) for _, e in st],
                "token_logprobs": {str(k): [round(x, 4) for x in st[k][0]] for k in (0, best)},
                "token_entropies": {str(k): [round(x, 4) for x in st[k][1]] for k in (0, best)},
                "sim": [[round(x, 4) for x in r] for r in sim],
                "mbr_index": best,
            })
        return records


def run_generation(rows: list[dict], work_path: str | Path, model_path: str, ce_path: str,
                   seed: int, chunk: int = 32, max_rows: int = 160) -> list[dict]:
    """Generate material for ``rows`` (resumable). Returns all records in row order."""
    work_path = Path(work_path)
    work_path.parent.mkdir(parents=True, exist_ok=True)
    done: dict[int, dict] = {}
    if work_path.exists():
        for line in work_path.open():
            if line.strip():
                rec = json.loads(line)
                done[rec["qindex"]] = rec
    todo = [r for r in rows if r["qindex"] not in done]
    print(f"[gen] {work_path}: {len(done)} done, {len(todo)} to generate", flush=True)
    if todo:
        gen = _Generator(model_path, ce_path, max_rows=max_rows)
        t0 = time.time()
        with work_path.open("a") as handle:
            for start in range(0, len(todo), chunk):
                part = todo[start:start + chunk]
                chunk_seed = seed * 100003 + part[0]["qindex"]
                for rec in gen.process_chunk(part, chunk_seed):
                    handle.write(json.dumps(rec) + "\n")
                    done[rec["qindex"]] = rec
                handle.flush()
                n_done = start + len(part)
                acc = sum(done[r["qindex"]]["correct"][0] for r in todo[:n_done]) / n_done
                print(f"[gen] {n_done}/{len(todo)} questions, {time.time() - t0:.0f}s, greedy acc so far {acc:.3f}",
                      flush=True)
    return [done[r["qindex"]] for r in rows]


# --------------------------------------------------------------------------
# Bundle assembly (no text, anonymous ids)
# --------------------------------------------------------------------------

EXPERIMENTS = ("gsm8k_greedy_uncertainty", "gsm8k_mbr_uncertainty")


def _seq_stats(rec: dict, k: int) -> dict:
    return {"logprob": rec["logprob"][k], "num_tokens": rec["num_tokens"][k], "mean_entropy": rec["mean_entropy"][k]}


def bundle_rows(records: list[dict], rng: random.Random) -> dict:
    """Build per-experiment bundles and labels.

    Returns {experiment: {"rows": [...], "labels": {id: 0/1}, "index": {id: qindex}}}.
    Row ids are random and independent across experiments; row order is shuffled.
    """
    out = {}
    for exp in EXPERIMENTS:
        rows, labels, index = [], {}, {}
        used = set()
        for rec in records:
            m = len(rec["texts"]) - 1
            if exp == "gsm8k_greedy_uncertainty":
                ev = 0
                others = list(range(1, m + 1))
            else:
                ev = rec["mbr_index"]
                others = [k for k in range(1, m + 1) if k != ev]
            order = [ev] + others
            while True:
                rid = "%012x" % rng.getrandbits(48)
                if rid not in used:
                    used.add(rid)
                    break
            rows.append({
                "id": rid,
                "evaluated": {
                    "token_logprobs": rec["token_logprobs"][str(ev)],
                    "token_entropies": rec["token_entropies"][str(ev)],
                },
                "samples": [_seq_stats(rec, k) for k in others],
                "similarity": [[rec["sim"][a][b] for b in order] for a in order],
            })
            labels[rid] = int(rec["correct"][ev])
            index[rid] = rec["qindex"]
        rng.shuffle(rows)
        out[exp] = {"rows": rows, "labels": labels, "index": index}
    return out


def write_jsonl(path: str | Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")
