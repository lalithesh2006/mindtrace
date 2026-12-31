from typing import Any, Callable

import numpy as np
import plotly.graph_objects as go
from sklearn.decomposition import PCA

from .metrics import (
    clean_token,
    compute_attention_entropy,
    compute_representation_drift,
)


def build_attention_figure(bundle: dict[str, Any], layer: int, head: int) -> go.Figure:
    matrix = bundle["attention"][layer][head]
    fig = go.Figure(
        data=go.Heatmap(
            z=matrix,
            x=bundle["labels"],
            y=bundle["labels"],
            colorscale=[
                [0.0, "rgb(8,15,22)"],
                [0.3, "rgb(18,75,65)"],
                [0.65, "rgb(25,160,115)"],
                [1.0, "rgb(175,255,190)"],
            ],
            colorbar=dict(title="Attention"),
            hovertemplate="Query: %{y}<br>Key: %{x}<br>Weight: %{z:.4f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=f"ATTENTION X-RAY | Layer {layer + 1} | Head {head + 1}",
        template="plotly_dark",
        height=570,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgb(8,15,22)",
        font=dict(color="white"),
        xaxis_title="Key tokens",
        yaxis_title="Query tokens",
        margin=dict(l=100, r=30, t=70, b=130),
    )
    fig.update_xaxes(tickangle=-55)
    fig.update_yaxes(autorange="reversed")
    return fig


def build_entropy_figure(bundle: dict[str, Any]) -> go.Figure:
    values = compute_attention_entropy(bundle["attention"])
    fig = go.Figure(
        go.Scatter(
            x=[f"Layer {i + 1}" for i in range(len(values))],
            y=values,
            mode="lines+markers",
            line=dict(color="rgb(92,235,170)", width=3),
            marker=dict(size=8, color="rgb(75,220,155)"),
            fill="tozeroy",
            fillcolor="rgba(65,220,150,0.12)",
        )
    )
    fig.update_layout(
        title="ATTENTION ENTROPY ACROSS TRANSFORMER LAYERS",
        template="plotly_dark",
        height=350,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgb(8,15,22)",
        yaxis_title="Normalized entropy",
        margin=dict(l=40, r=25, t=65, b=70),
    )
    return fig


def build_drift_figure(bundle: dict[str, Any]) -> go.Figure:
    similarities = compute_representation_drift(bundle["hidden"])
    labels = ["Embedding"] + [f"Block {i}" for i in range(1, len(similarities))]
    fig = go.Figure(
        go.Scatter(
            x=labels,
            y=similarities,
            mode="lines+markers",
            line=dict(color="rgb(0,205,235)", width=3),
            marker=dict(size=8),
            fill="tozeroy",
            fillcolor="rgba(0,205,235,0.10)",
        )
    )
    fig.update_layout(
        title="REPRESENTATION EVOLUTION THROUGH THE MODEL",
        template="plotly_dark",
        height=350,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgb(8,15,22)",
        yaxis_title="Cosine similarity to final layer",
        margin=dict(l=40, r=25, t=65, b=70),
    )
    return fig


def build_probability_figure(
    probabilities: np.ndarray,
    decode_fn: Callable[[int], str],
    title: str,
    top_k: int = 12,
) -> go.Figure:
    indices = np.argsort(probabilities)[-top_k:][::-1]
    labels = [decode_fn(int(i)) for i in indices]
    values = [float(probabilities[i] * 100.0) for i in indices]
    fig = go.Figure(
        go.Bar(
            x=values[::-1],
            y=labels[::-1],
            orientation="h",
            marker=dict(color=values[::-1], colorscale="Teal", line=dict(width=0)),
            text=[f"{v:.2f}%" for v in values[::-1]],
            textposition="outside",
        )
    )
    fig.update_layout(
        title=title,
        template="plotly_dark",
        height=390,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgb(8,15,22)",
        xaxis_title="Next-token probability (%)",
        margin=dict(l=115, r=65, t=65, b=45),
    )
    return fig


def build_prompt_sensitivity_figure(
    p_probs: np.ndarray,
    q_probs: np.ndarray,
    decode_fn: Callable[[int], str],
    top_k: int = 10,
) -> go.Figure:
    p = np.clip(p_probs, 1e-12, 1.0)
    q = np.clip(q_probs, 1e-12, 1.0)
    first = set(np.argsort(p)[-top_k:].tolist())
    second = set(np.argsort(q)[-top_k:].tolist())
    selected = sorted(first | second, key=lambda i: p[i] + q[i], reverse=True)
    comparison_labels = [decode_fn(int(i)) for i in selected]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Prompt A",
            x=comparison_labels,
            y=[float(p[i] * 100.0) for i in selected],
            marker_color="rgb(65,225,150)",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Prompt B",
            x=comparison_labels,
            y=[float(q[i] * 100.0) for i in selected],
            marker_color="rgb(0,185,235)",
        )
    )
    fig.update_layout(
        title="PROMPT SENSITIVITY | HOW CONTEXT CHANGES PREDICTIONS",
        template="plotly_dark",
        barmode="group",
        height=430,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgb(8,15,22)",
        yaxis_title="Probability (%)",
        xaxis_title="Candidate next token",
        margin=dict(l=45, r=25, t=65, b=100),
    )
    fig.update_xaxes(tickangle=-35)
    return fig


def build_representation_figure(bundle: dict[str, Any]) -> go.Figure:
    vectors = bundle["hidden"][-1]
    labels = bundle["labels"]
    if vectors.shape[0] >= 2 and vectors.shape[1] >= 2:
        coordinates = PCA(n_components=2).fit_transform(vectors)
    else:
        coordinates = np.zeros((vectors.shape[0], 2), dtype=np.float64)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=coordinates[:, 0],
            y=coordinates[:, 1],
            mode="lines+markers+text",
            text=[clean_token(t) for t in bundle["raw_tokens"]],
            textposition="top center",
            customdata=labels,
            marker=dict(
                size=12,
                color=list(range(len(labels))),
                colorscale="Teal",
                showscale=True,
                colorbar=dict(title="Token order"),
            ),
            line=dict(color="rgba(100,200,170,0.45)", width=1),
            hovertemplate="%{customdata}<extra></extra>",
        )
    )
    fig.update_layout(
        title="NEURAL SPACE | TOKEN REPRESENTATION MAP",
        template="plotly_dark",
        height=480,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgb(8,15,22)",
        xaxis_title="Principal Component 1",
        yaxis_title="Principal Component 2",
        margin=dict(l=40, r=35, t=65, b=45),
    )
    return fig
