"""
TF-IDF + SVM linear (LinearSVC).

Procura o hiperplano com maior margem entre classes (one-vs-rest para 3 classes).
Escala bem para muitos documentos e features esparsas. Hiperparâmetro: C.

Uso:
    python training/train_svm.py
    python training/train_svm.py --binary
"""
from sklearn.svm import LinearSVC

from common import SEED, run_sklearn_model

if __name__ == "__main__":
    run_sklearn_model(
        name="svm",
        pretty="SVM linear (LinearSVC)",
        make_model=lambda C: LinearSVC(C=C, class_weight="balanced", random_state=SEED),
        grid=[0.1, 0.5, 2.0],
        param_name="C",
    )
