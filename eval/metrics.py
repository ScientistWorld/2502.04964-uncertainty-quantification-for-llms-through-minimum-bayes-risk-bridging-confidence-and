import math


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def trapezoid(xs: list[float], ys: list[float]) -> float:
    area = 0.0
    for i in range(1, len(xs)):
        area += (xs[i] - xs[i - 1]) * (ys[i] + ys[i - 1]) / 2.0
    return area


def prr(qualities: list[float], uncertainties: list[float], max_reject: float = 0.5) -> float:
    n = len(qualities)
    if n < 2:
        return float("nan")
    steps = [i / 100 for i in range(0, int(max_reject * 100) + 1, 5)]

    def curve(order: list[int]) -> list[float]:
        values = []
        for rejection in steps:
            keep = max(1, n - int(math.floor(rejection * n)))
            selected = order[:keep]
            values.append(mean([qualities[i] for i in selected]))
        return values

    uq_order = sorted(range(n), key=lambda i: uncertainties[i])
    oracle_order = sorted(range(n), key=lambda i: qualities[i], reverse=True)
    random_curve = [mean(qualities)] * len(steps)

    auc_uq = trapezoid(steps, curve(uq_order))
    auc_oracle = trapezoid(steps, curve(oracle_order))
    auc_random = trapezoid(steps, random_curve)
    denom = auc_oracle - auc_random
    if abs(denom) < 1e-12:
        return 0.0
    return (auc_uq - auc_random) / denom


def auroc(errors: list[int], scores: list[float]) -> float:
    positives = [s for y, s in zip(errors, scores) if y == 1]
    negatives = [s for y, s in zip(errors, scores) if y == 0]
    if not positives or not negatives:
        return 0.5
    wins = 0.0
    total = len(positives) * len(negatives)
    for pos in positives:
        for neg in negatives:
            if pos > neg:
                wins += 1.0
            elif pos == neg:
                wins += 0.5
    return wins / total


def top_reject_error_rate(qualities: list[float], uncertainties: list[float], fraction: float = 0.25) -> float:
    if not qualities:
        return float("nan")
    count = max(1, math.ceil(len(qualities) * fraction))
    order = sorted(range(len(qualities)), key=lambda i: uncertainties[i], reverse=True)
    return mean([1.0 - qualities[i] for i in order[:count]])


def top_reject_error_lift(qualities: list[float], uncertainties: list[float], fraction: float = 0.25) -> float:
    return top_reject_error_rate(qualities, uncertainties, fraction) - (1.0 - mean(qualities))


def uncertainty_error_margin(qualities: list[float], uncertainties: list[float]) -> float:
    errors = [float(quality < 0.5) for quality in qualities]
    error_scores = [score for score, error in zip(uncertainties, errors) if error]
    correct_scores = [score for score, error in zip(uncertainties, errors) if not error]
    if not error_scores or not correct_scores:
        return 0.0
    center = mean(uncertainties)
    variance = mean([(score - center) ** 2 for score in uncertainties])
    scale = math.sqrt(variance)
    if scale < 1e-12:
        return 0.0
    return (mean(error_scores) - mean(correct_scores)) / scale
