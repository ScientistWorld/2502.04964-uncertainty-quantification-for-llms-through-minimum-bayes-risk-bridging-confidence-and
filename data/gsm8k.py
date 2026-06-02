import json
import random
import re
from pathlib import Path


FINAL_ANSWER_RE = re.compile(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)")
NUMBER_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")


def extract_gsm8k_answer(text: str) -> str:
    match = FINAL_ANSWER_RE.search(text)
    if match:
        return _normalize_number(match.group(1))
    numbers = NUMBER_RE.findall(text.replace(",", ""))
    if not numbers:
        return ""
    return _normalize_number(numbers[-1])


def _normalize_number(value: str) -> str:
    value = value.replace(",", "").strip()
    try:
        number = float(value)
    except ValueError:
        return value
    if number.is_integer():
        return str(int(number))
    return f"{number:.6f}".rstrip("0").rstrip(".")


def load_gsm8k(path: str | Path, limit: int | None = None, seed: int = 0) -> list[dict]:
    path = Path(path)
    rows = []
    with path.open() as handle:
        for line in handle:
            item = json.loads(line)
            rows.append(
                {
                    "question": item["question"],
                    "answer": item["answer"],
                    "gold": extract_gsm8k_answer(item["answer"]),
                }
            )
    if limit is not None and limit < len(rows):
        rng = random.Random(seed)
        rows = rows[:]
        rng.shuffle(rows)
        rows = rows[:limit]
    return rows


def format_gsm8k_prompt(question: str) -> str:
    return (
        "Solve the grade-school math problem. Give the reasoning briefly, "
        "then end with a line of the form '#### <number>'.\n\n"
        f"Question: {question}\nAnswer:"
    )
