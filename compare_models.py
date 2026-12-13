"""
Junta os resultados de todos os modelos já treinados numa tabela e num gráfico.

Lê results/3class/*/metrics.json (ou results/binary/ com --binary) e acrescenta
a referência "prever sempre a classe maioritária".

Uso:
    python training/compare_models.py
    python training/compare_models.py --binary

Saídas em results/3class/ (ou results/binary/):
    comparison.csv      todas as métricas
    comparison.md       tabela resumida para o relatório
    comparison.png      gráfico de barras (macro-F1 e recall por classe)
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import RESULTS_DIR, compute_metrics, get_labels, read_split


def to_markdown(df: pd.DataFrame) -> str:
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(
            f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", action="store_true")
    args = ap.parse_args()
    labels = get_labels(args.binary)
    root = RESULTS_DIR / ("binary" if args.binary else "3class")

    rows = []
    for f in sorted(root.glob("*/metrics.json")):
        m = json.loads(f.read_text(encoding="utf-8"))
        m.pop("por_fonte", None)
        rows.append(m)
    if not rows:
        raise SystemExit(f"Nenhum resultado em {root}. Treina primeiro algum modelo.")

    # referência trivial calculada no mesmo teste
    test = read_split(args.binary).query("split == 'test'")
    train = read_split(args.binary).query("split == 'train'")
    majority = train["label"].value_counts().idxmax()
    rows.insert(0, {"modelo": f"Classe maioritária ({majority})", "hiperparametro": "-",
                    **compute_metrics(test["label"].values,
                                      np.full(len(test), majority), labels)})

    comp = pd.DataFrame(rows)
    first = ["modelo", "hiperparametro", "accuracy", "precision_macro", "recall_macro",
             "f1_macro", "f1_weighted"] + [f"recall_{l}" for l in labels] + \
            [f"f1_{l}" for l in labels]
    comp = comp[first + [c for c in comp.columns if c not in first]]
    comp = comp.sort_values("f1_macro", ascending=False)
    comp.to_csv(root / "comparison.csv", index=False, encoding="utf-8")

    short = comp[["modelo", "accuracy", "precision_macro", "recall_macro", "f1_macro"]
                 + [f"recall_{l}" for l in labels]]
    (root / "comparison.md").write_text(to_markdown(short), encoding="utf-8")

    pd.set_option("display.width", 200)
    print(short.round(3).to_string(index=False))

    # gráfico: macro-F1 + recall de cada classe, por modelo
    plot = comp[~comp["modelo"].str.startswith("Classe maioritária")]
    metrics = ["f1_macro"] + [f"recall_{l}" for l in labels]
    names = ["macro-F1"] + [f"recall {l}" for l in labels]
    x = np.arange(len(plot))
    w = 0.8 / len(metrics)
    fig, ax = plt.subplots(figsize=(max(7, 1.6 * len(plot)), 4.5))
    for i, (m, n) in enumerate(zip(metrics, names)):
        bars = ax.bar(x + (i - (len(metrics) - 1) / 2) * w, plot[m], w, label=n)
        ax.bar_label(bars, fmt="%.2f", fontsize=7, padding=1)
    ax.set_xticks(x, plot["modelo"], rotation=15, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("score (teste)")
    ax.set_title("Comparação de modelos" + (" (binário)" if args.binary else " (3 classes)"))
    ax.legend(ncol=len(metrics), fontsize=8, loc="upper center",
              bbox_to_anchor=(0.5, -0.25), frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(root / "comparison.png", dpi=150)
    plt.close(fig)
    print(f"\nTabela e gráfico em: {root}")


if __name__ == "__main__":
    main()
