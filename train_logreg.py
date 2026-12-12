"""
TF-IDF + Regressão Logística.

Modelo linear probabilístico. class_weight="balanced" dá mais peso aos erros
nas classes raras (negativo/neutro). Hiperparâmetro: C (inverso da regularização).

Uso:
    python training/train_logreg.py
    python training/train_logreg.py --binary
"""
from sklearn.linear_model import LogisticRegression

from common import SEED, run_sklearn_model

if __name__ == "__main__":
    run_sklearn_model(
        name="logreg",
        pretty="Regressão Logística",
        make_model=lambda C: LogisticRegression(C=C, class_weight="balanced",
                                                max_iter=2000, random_state=SEED),
        grid=[0.5, 2.0, 8.0],
        param_name="C",
    )
