"""Reproduce the Price-Call report metrics and figures.

Run from the repository root:
    python report/reproduce_report_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "artifacts_part3" / "prediction_log.csv"
OUT = Path(__file__).resolve().parent / "figures"


def metric_block(actual: pd.Series, predicted: pd.Series) -> dict[str, float | int]:
    aligned = pd.concat((actual, predicted), axis=1).dropna()
    y = aligned.iloc[:, 0].astype(float)
    yhat = aligned.iloc[:, 1].astype(float)
    error = yhat - y
    return {
        "n": int(len(aligned)),
        "mae": float(error.abs().mean()),
        "rmse": float(np.sqrt((error**2).mean())),
        "bias": float(error.mean()),
        "mape_pct": float((error.abs() / y.abs()).mean() * 100),
        "correlation": float(yhat.corr(y)),
    }


def score_prices(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    realized = df.dropna(subset=["px_voo_realized", "px_ief_realized"]).copy()
    anchor_cols = ["px_voo_outcome_anchor", "px_ief_outcome_anchor"]
    anchors = realized.reindex(columns=anchor_cols).apply(pd.to_numeric, errors="raise")
    has_anchors = anchors.notna().all(axis=1)
    if (anchors.notna().any(axis=1) != has_anchors).any():
        raise ValueError("Incomplete VOO/IEF outcome anchor pair")
    if ((anchors <= 0) | np.isinf(anchors)).any().any():
        raise ValueError("Invalid outcome anchor price")
    metrics = {"realized_with_outcome_anchors": int(has_anchors.sum()),
               "realized_without_outcome_anchors": int((~has_anchors).sum())}
    for ticker in ("voo", "ief"):
        issued = realized[f"px_{ticker}_t"]
        target = realized[f"px_{ticker}_realized"].copy().astype(float)
        target.loc[has_anchors] *= issued[has_anchors] / anchors.loc[has_anchors, f"px_{ticker}_outcome_anchor"]
        realized[f"{ticker}_comparable"] = target
        metrics[ticker.upper()] = metric_block(target, realized[f"px_{ticker}_call_1d"])
    issued = realized["px_voo_t"]
    predicted_move = realized["px_voo_call_1d"] - issued
    actual_move = realized["voo_comparable"] - issued
    valid = predicted_move.notna() & actual_move.notna()
    metrics["direction_hit_rate"] = float(
        (np.sign(predicted_move[valid]) == np.sign(actual_move[valid])).mean()
    )
    return realized, metrics


def main() -> None:
    import matplotlib.pyplot as plt

    df = pd.read_csv(LOG)
    df["target_date"] = pd.to_datetime(df["target_date"], format="mixed")
    df = df.sort_values("target_date")
    realized, metrics = score_prices(df)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    colors = {"VOO": ("#d97706", "#0e7490"), "IEF": ("#7c3aed", "#059669")}
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for ax, ticker in zip(axes, ("VOO", "IEF"), strict=True):
        lower = ticker.lower()
        predicted_color, realized_color = colors[ticker]
        ax.plot(df["target_date"], df[f"px_{lower}_call_1d"], label=f"{ticker} predicted",
                color=predicted_color, marker="o", linewidth=2)
        ax.plot(realized["target_date"], realized[f"{lower}_comparable"],
                label=f"{ticker} realized", color=realized_color, marker="s", linewidth=2)
        ax.set_ylabel(f"{ticker} close ($)")
        ax.grid(alpha=0.25)
        ax.legend(frameon=False)
    axes[-1].set_xlabel("Target date")
    fig.tight_layout()
    fig.savefig(OUT / "actual_vs_predicted.png", dpi=220)
    plt.close(fig)

    realized["voo_error"] = realized["px_voo_call_1d"] - realized["voo_comparable"]
    realized["ief_error"] = realized["px_ief_call_1d"] - realized["ief_comparable"]
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    axes[0].plot(realized["target_date"], realized["voo_error"], color="#d97706", marker="o")
    axes[1].plot(realized["target_date"], realized["ief_error"], color="#0e7490", marker="s")
    for ax, ticker in zip(axes, ("VOO", "IEF"), strict=True):
        ax.axhline(0, color="#64748b", linewidth=1)
        ax.set_ylabel(f"{ticker} error ($)")
        ax.grid(alpha=0.25)
    axes[-1].set_xlabel("Target date")
    fig.tight_layout()
    fig.savefig(OUT / "signed_errors.png", dpi=220)
    plt.close(fig)

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
