"""GSM8K uncertainty-quantification material (gym-owned data pipeline).

For a list of GSM8K questions this module produces the *fixed* inputs every
uncertainty method is scored on:

* the answers a fixed base LLM (Mistral-7B-v0.1, 8-shot chain-of-thought
  prompt, at most 256 new tokens, stop at a blank line) gives under greedy
  decoding, and the MBR-selected sample among stochastic samples, and whether
  each is correct;
* per-token log-probabilities and entropies of each evaluated answer under the
  raw model distribution (the unprocessed logits at each generated position:
  temperature 1, no top-k truncation);
* M = 10 stochastic samples (temperature 1.0, top-k 50, top-p 1.0, as in the
  paper) with sequence-level statistics;
* pairwise semantic similarities between all generations from a fixed
  RoBERTa-large STS-B cross-encoder (the paper's similarity function).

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

DEFAULT_MODEL = "data/downloads/Mistral-7B-v0.1"
DEFAULT_CE = "data/downloads/cross-encoder-stsb-roberta-large"


class _Generator:
    """Fixed answer generator + fixed similarity model.

    Token log-probabilities and entropies are taken from the *raw* model
    distribution (``output_logits``: before temperature / top-k processing)
    at each generated position, i.e. log p(y_t | x, y_<t) of the base model.
    """

    def __init__(self, model_path: str, ce_path: str, max_rows: int = 240, device: str | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        torch.backends.cuda.matmul.allow_tf32 = True
        if device is None:
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.device = device
        if device.startswith("cuda"):
            torch.cuda.set_device(torch.device(device))
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        self.tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        extra = {"device_map": {"": self.device}} if self.device.startswith("cuda") else {}
        try:
            model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True, dtype=dtype, **extra)
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True, torch_dtype=dtype, **extra)
        self.model = model.to(self.device).eval()
        eos = set()
        for tid in (self.tok.eos_token_id, self.tok.pad_token_id, getattr(model.generation_config, "eos_token_id", None)):
            if isinstance(tid, (list, tuple)):
                eos.update(int(t) for t in tid)
            elif tid is not None:
                eos.add(int(tid))
        self.eos_ids = eos
        self.max_rows = max_rows
        print(f"[gen] model {model_path} on {self.device} ({dtype}); eos ids {sorted(eos)}", flush=True)

        from sentence_transformers import CrossEncoder

        self.ce = CrossEncoder(ce_path, max_length=512, device=self.device)
        if self.device.startswith("cuda"):
            try:
                self.ce.model.half()
            except Exception as exc:  # pragma: no cover - best effort
                print(f"[gen] cross-encoder fp16 unavailable ({exc}); using fp32", flush=True)

    # -- decoding --------------------------------------------------------
    def _generate(self, prompts: list[str], sample: bool, num_return: int, seed: int):
        """Return one (token_ids, token_logprobs, token_entropies) triple per
        returned sequence, in prompt-major order. The statistics are computed
        from the raw logits at every generated position. Splits into
        sub-batches and halves the batch on OOM."""
        torch = self.torch
        from transformers import set_seed

        per_call = max(1, self.max_rows // num_return)
        out = []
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
                return_dict_in_generate=True,
                output_logits=True,
            )
            if sample:
                kwargs.update(do_sample=True, temperature=GEN_CONFIG["temperature"], top_k=GEN_CONFIG["top_k"],
                              top_p=GEN_CONFIG["top_p"], num_return_sequences=num_return)
            else:
                kwargs.update(do_sample=False)
            try:
                set_seed(seed * 1009 + call)
                with torch.inference_mode():
                    res = self.model.generate(**enc, **kwargs)
                    in_len = enc["input_ids"].shape[1]
                    gen = res.sequences[:, in_len:]
                    rows, steps = gen.shape
                    logits = getattr(res, "logits", None)
                    if logits is not None and len(logits) >= steps:
                        lp = torch.zeros(rows, steps, device=gen.device, dtype=torch.float32)
                        ent = torch.zeros(rows, steps, device=gen.device, dtype=torch.float32)
                        for t in range(steps):
                            logp = torch.log_softmax(logits[t].float(), dim=-1)
                            lp[:, t] = logp.gather(1, gen[:, t:t + 1])[:, 0]
                            ent[:, t] = -(logp.exp() * logp).sum(-1)
                        stats = list(zip(lp.tolist(), ent.tolist()))
                    else:
                        if call == 0:
                            print("[gen] generate() returned no raw logits; using a teacher-forced pass", flush=True)
                        prompt_ids = enc["input_ids"].repeat_interleave(rows // len(group), dim=0)
                        prompt_mask = enc["attention_mask"].repeat_interleave(rows // len(group), dim=0)
                        stats = self._teacher_forced(prompt_ids, prompt_mask, gen)
                    gen_list = gen.tolist()
                    del res, logits
            except torch.cuda.OutOfMemoryError:
                res = logits = None
                torch.cuda.empty_cache()
                if per_call == 1:
                    raise
                per_call = max(1, per_call // 2)
                self.max_rows = max(num_return, per_call * num_return)  # stay smaller for later calls
                print(f"[gen] OOM, retrying with {per_call} prompts per call", flush=True)
                continue
            for r in range(len(gen_list)):
                out.append((gen_list[r], stats[r][0], stats[r][1]))
            start += len(group)
            call += 1
        return out

    def _teacher_forced(self, prompt_ids, prompt_mask, gen):
        """Fallback: raw-distribution statistics of ``gen`` by a forward pass."""
        torch = self.torch
        out = []
        for r in range(gen.shape[0]):
            ids = torch.cat([prompt_ids[r], gen[r]])[None]
            mask = torch.cat([prompt_mask[r], torch.ones_like(gen[r])])[None]
            logits = self.model(input_ids=ids, attention_mask=mask).logits[0].float()
            p = prompt_ids.shape[1]
            logp = torch.log_softmax(logits[p - 1:p - 1 + gen.shape[1]], dim=-1)
            out.append((logp.gather(1, gen[r][:, None])[:, 0].tolist(), (-(logp.exp() * logp).sum(-1)).tolist()))
        return out

    def _keep_length(self, ids: list[int]) -> int:
        """Number of leading generated tokens that form the answer: cut at
        EOS/pad, then before the token that completes a stop string."""
        clean = []
        for t in ids:
            if t in self.eos_ids:
                break
            clean.append(t)
        if not clean:
            return 1

        def has_stop(k: int) -> bool:
            text = self.tok.decode(clean[:k], skip_special_tokens=True)
            return any(s in text for s in STOP_STRINGS)

        if not has_stop(len(clean)):
            return len(clean)
        lo, hi = 1, len(clean)  # smallest k with has_stop(k)
        while lo < hi:
            mid = (lo + hi) // 2
            if has_stop(mid):
                hi = mid
            else:
                lo = mid + 1
        return max(1, lo - 1)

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
        greedy = self._generate(prompts, sample=False, num_return=1, seed=seed)
        samples = self._generate(prompts, sample=True, num_return=m, seed=seed + 1)
        per_row = []
        for qi in range(len(rows)):
            seqs = []
            for ids, lps, ents in [greedy[qi]] + samples[qi * m:(qi + 1) * m]:
                n = self._keep_length(ids)
                seqs.append((ids[:n], lps[:n], ents[:n]))
            per_row.append(seqs)
        all_texts = [[self.tok.decode(s[0], skip_special_tokens=True).strip() for s in seqs] for seqs in per_row]
        all_sims = self._similarities(all_texts)
        records = []
        for qi, row in enumerate(rows):
            seqs = per_row[qi]
            texts = all_texts[qi]
            sim = all_sims[qi]
            # MBR sample: lowest mean dissimilarity to the other samples (greedy excluded)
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
                "num_tokens": [len(s[0]) for s in seqs],
                "logprob": [round(float(sum(s[1])), 5) for s in seqs],
                "mean_entropy": [round(float(sum(s[2]) / max(1, len(s[2]))), 5) for s in seqs],
                "token_logprobs": {str(k): [round(x, 4) for x in seqs[k][1]] for k in (0, best)},
                "token_entropies": {str(k): [round(x, 4) for x in seqs[k][2]] for k in (0, best)},
                "sim": [[round(x, 4) for x in r] for r in sim],
                "mbr_index": best,
            })
        return records


def run_generation(rows: list[dict], work_path: str | Path, model_path: str, ce_path: str,
                   seed: int, chunk: int = 48, max_rows: int = 240, device: str | None = None) -> list[dict]:
    """Generate material for ``rows`` (resumable). Returns all records in row order."""
    work_path = Path(work_path)
    work_path.parent.mkdir(parents=True, exist_ok=True)
    done: dict[int, dict] = {}
    if work_path.exists():
        for line in work_path.open():
            if line.strip():
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:  # a line cut by a killed job
                    continue
                done[rec["qindex"]] = rec
    todo = [r for r in rows if r["qindex"] not in done]
    print(f"[gen] {work_path}: {len(done)} done, {len(todo)} to generate", flush=True)
    if todo:
        gen = _Generator(model_path, ce_path, max_rows=max_rows, device=device)
        t0 = time.time()
        # rewrite the file without any partial trailing line before appending
        with work_path.open("w") as handle:
            for rec in done.values():
                handle.write(json.dumps(rec) + "\n")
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
