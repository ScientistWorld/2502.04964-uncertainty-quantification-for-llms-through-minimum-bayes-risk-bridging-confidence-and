import math
import re
from pathlib import Path


TOKEN_RE = re.compile(r"[a-z0-9]+")


def lexical_similarity(a: str, b: str) -> float:
    left = set(TOKEN_RE.findall(a.lower()))
    right = set(TOKEN_RE.findall(b.lower()))
    if not left and not right:
        return 1.0
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


class SimilarityScorer:
    def __init__(self, model_path: str | None = None, mode: str = "cross_encoder"):
        self.mode = mode
        self.model = None
        if mode == "cross_encoder":
            try:
                from sentence_transformers import CrossEncoder

                if model_path is None:
                    model_path = "data/downloads/cross-encoder-stsb-roberta-large"
                self.model = CrossEncoder(str(Path(model_path)), max_length=256)
            except Exception as exc:
                raise RuntimeError(
                    "Cross-encoder similarity requested but unavailable. "
                    "Use --similarity lexical only for smoke tests."
                ) from exc
        elif mode != "lexical":
            raise ValueError(f"Unknown similarity mode: {mode}")

    def score_pairs(self, pairs: list[tuple[str, str]], batch_size: int = 16) -> list[float]:
        if self.mode == "lexical":
            return [lexical_similarity(a, b) for a, b in pairs]

        raw_scores = self.model.predict(pairs, batch_size=batch_size, show_progress_bar=False)
        scores = []
        for score in raw_scores:
            value = float(score)
            if value > 1.0:
                value = value / 5.0
            if math.isnan(value):
                value = 0.0
            scores.append(max(0.0, min(1.0, value)))
        return scores
