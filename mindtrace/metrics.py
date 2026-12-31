import numpy as np


def clean_token(token: str) -> str:
    return (
        str(token)
        .replace("\u0120", "\u2420")
        .replace("\u2581", "\u2420")
        .replace("\u010a", "\u21b5")
        .replace("\n", "\u21b5")
        .replace("\t", "\u21e5")
    )


def compute_attention_entropy(attention_layers: list[np.ndarray]) -> list[float]:
    values: list[float] = []
    for layer in attention_layers:
        probabilities = np.clip(layer, 1e-12, 1.0)
        entropy = -(probabilities * np.log(probabilities)).sum(axis=-1)
        sequence_length = probabilities.shape[-1]
        denominator = np.log(np.maximum(np.arange(1, sequence_length + 1), 2))
        normalized = entropy / denominator[None, :]
        values.append(float(normalized.mean()))
    return values


def compute_representation_drift(hidden_states: list[np.ndarray]) -> list[float]:
    final_state = hidden_states[-1]
    similarities: list[float] = []
    final_norms = np.linalg.norm(final_state, axis=-1)
    for layer_state in hidden_states:
        numerator = np.sum(layer_state * final_state, axis=-1)
        denominator = np.linalg.norm(layer_state, axis=-1) * final_norms + 1e-12
        similarities.append(float(np.mean(numerator / denominator)))
    return similarities


def compute_jensen_shannon_divergence(p_probs: np.ndarray, q_probs: np.ndarray) -> float:
    p = np.clip(np.asarray(p_probs, dtype=np.float64), 1e-12, 1.0)
    q = np.clip(np.asarray(q_probs, dtype=np.float64), 1e-12, 1.0)
    p = p / p.sum()
    q = q / q.sum()
    midpoint = 0.5 * (p + q)
    js = 0.5 * np.sum(p * np.log2(p / midpoint)) + 0.5 * np.sum(q * np.log2(q / midpoint))
    return float(max(0.0, js))
