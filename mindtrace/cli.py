import argparse
import html
import time
from pathlib import Path

from .engine import DEFAULT_MODEL_ID, MindTraceEngine
from .metrics import clean_token, compute_jensen_shannon_divergence
from .visuals import (
    build_attention_figure,
    build_drift_figure,
    build_entropy_figure,
    build_probability_figure,
    build_prompt_sensitivity_figure,
    build_representation_figure,
)


def export_html_report(
    engine: MindTraceEngine,
    prompt_a: str,
    prompt_b: str | None,
    layer: int,
    head: int,
    output_path: Path,
) -> None:
    start = time.time()
    bundle = engine.run_inference(prompt_a, deep=True)
    contrast_bundle = engine.run_inference(prompt_b, deep=False) if prompt_b else None
    continuation = engine.generate_continuation(prompt_a)
    elapsed = time.time() - start

    safe_layer = max(0, min(layer, engine.num_layers - 1))
    safe_head = max(0, min(head, engine.num_heads - 1))

    sections: list[str] = []
    tokens_html = "".join(
        f'<span class="tok"><small>{i}</small>{html.escape(clean_token(tok))}</span>'
        for i, tok in enumerate(bundle["raw_tokens"])
    )
    sections.append(
        f'<div class="card"><div class="kicker">TOKENIZATION ENGINE</div>'
        f'<h3>How the model reads your sentence ({len(bundle["token_ids"])} tokens)</h3>'
        f'<div class="tok-row">{tokens_html}</div></div>'
    )

    prob_fig = build_probability_figure(
        bundle["probabilities"], engine.decode_token, "NEXT-TOKEN RADAR | PROMPT A"
    )
    sections.append(f'<div class="card">{prob_fig.to_html(full_html=False, include_plotlyjs="cdn")}</div>')

    if contrast_bundle is not None:
        js = compute_jensen_shannon_divergence(bundle["probabilities"], contrast_bundle["probabilities"])
        comp_fig = build_prompt_sensitivity_figure(
            bundle["probabilities"], contrast_bundle["probabilities"], engine.decode_token
        )
        sections.append(
            f'<div class="card"><div class="kicker">CONTEXT EXPERIMENT</div>'
            f'<h3>Jensen-Shannon divergence: {js:.4f} bits</h3>'
            f'<p class="muted">Measures how different the two next-token probability distributions are.</p>'
            f'{comp_fig.to_html(full_html=False, include_plotlyjs=False)}</div>'
        )

    sections.append(
        f'<div class="card"><div class="kicker">LIVE GENERATION</div>'
        f'<h3>What the model generated next</h3>'
        f'<p style="line-height:1.8">{html.escape(continuation)}</p></div>'
    )

    for fig in [
        build_entropy_figure(bundle),
        build_drift_figure(bundle),
        build_representation_figure(bundle),
        build_attention_figure(bundle, safe_layer, safe_head),
    ]:
        sections.append(f'<div class="card">{fig.to_html(full_html=False, include_plotlyjs=False)}</div>')

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>MINDTRACE — The LLM X-Ray Experience</title>
<style>
  body {{ margin:0; padding:28px 18px 60px; background:#070d11; color:#e6f4ee; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Inter,sans-serif; }}
  .wrap {{ max-width:1080px; margin:0 auto; }}
  .hero {{ background:linear-gradient(120deg,rgb(8,15,20),rgb(13,36,29)); padding:26px; border-radius:16px; border:1px solid rgba(119,235,163,0.25); margin-bottom:20px; }}
  .kicker {{ font-size:12px; letter-spacing:3px; color:rgb(119,235,163); font-weight:700; }}
  .card {{ background:rgb(10,22,18); border:1px solid rgba(119,235,163,0.16); padding:18px; border-radius:14px; margin-bottom:18px; }}
  .tok-row {{ display:flex; flex-wrap:wrap; gap:8px; margin-top:10px; }}
  .tok {{ display:inline-flex; flex-direction:column; background:rgb(22,43,36); border:1px solid rgba(119,235,163,0.3); padding:6px 10px; border-radius:8px; font-family:ui-monospace,monospace; }}
  .tok small {{ color:rgb(135,205,150); font-size:10px; }}
  .muted {{ color:rgb(170,190,180); font-size:13px; }}
</style>
</head>
<body>
  <div class="wrap">
    <div class="hero">
      <div class="kicker">MODEL INTELLIGENCE LAB</div>
      <h1 style="margin:8px 0 4px;font-size:36px;">MINDTRACE</h1>
      <div style="font-size:17px;color:rgb(166,237,190);">THE LLM X-RAY EXPERIENCE</div>
      <div class="muted" style="margin-top:12px;">Model: {html.escape(engine.model_id)} &middot; Layers: {engine.num_layers} &middot; Heads: {engine.num_heads} &middot; Device: {html.escape(engine.device)} &middot; Runtime: {elapsed:.2f}s</div>
    </div>
    {"".join(sections)}
    <p class="muted" style="text-align:center;">Attention weights are model-internal signals, not complete explanations of reasoning.</p>
  </div>
</body>
</html>"""
    output_path.write_text(page, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="mindtrace",
        description="MINDTRACE — The LLM X-Ray Experience CLI.",
    )
    parser.add_argument(
        "prompt",
        nargs="?",
        default="A robot entered the warehouse, detected an obstacle, and changed its route because",
    )
    parser.add_argument(
        "--contrast",
        default="A robot entered the warehouse, detected a low battery, and changed its route because",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL_ID)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--head", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("mindtrace_report.html"))
    args = parser.parse_args()

    print(f"Loading {args.model}...")
    engine = MindTraceEngine(model_id=args.model)
    export_html_report(engine, args.prompt, args.contrast, args.layer, args.head, args.output)
    print(f"MINDTRACE X-Ray report saved -> {args.output}")
