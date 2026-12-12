"""
TF-IDF + Multinomial Naive Bayes.

Modelo generativo: assume que as palavras são independentes dada a classe.
Muito rápido, bom ponto de comparação. Não aceita class_weight, por isso o
desequilíbrio é compensado com sample_weight. Hiperparâmetro: alpha (suavização).

Uso:
    python training/train_naive_bayes.py
    python training/train_naive_bayes.py --binary
"""
from sklearn.naive_bayes import MultinomialNB

from common import run_sklearn_model

if __name__ == "__main__":
    run_sklearn_model(
        name="naive_bayes",
        pretty="Multinomial NB",
        make_model=lambda a: MultinomialNB(alpha=a),
        grid=[0.01, 0.1, 0.5],
        param_name="alpha",
        use_sample_weight=True,
    )
