"""
Fine-tuning de um transformer (BERT/RoBERTa) para análise de sentimentos.

Pensado para o Google Colab com GPU (Runtime > Change runtime type > T4 GPU).
No CPU de um portátil demoraria muitas horas.

Usa o MESMO split que os modelos clássicos (data/splits/split.csv), por isso
a comparação é justa. Se o split ainda não existir, é criado aqui.

Uso (no Colab, com a pasta do projeto copiada):
    !pip install -q transformers accelerate
    !python training/train_bert.py                                   # distilroberta-base
    !python training/train_bert.py --model bert-base-uncased
    !python training/train_bert.py --max-per-class 5000 --epochs 1   # teste rápido

Desequilíbrio: limite de exemplos por classe + cross-entropy ponderada.
"""
import time

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, Trainer, TrainingArguments,
                          set_seed)

from common import (MODELS_DIR, SEED, base_parser, get_labels, load_splits,
                    results_dir, save_evaluation)


class ReviewDataset(torch.utils.data.Dataset):
    def __init__(self, texts, labels, tokenizer, max_len):
        self.enc = tokenizer(list(texts), truncation=True, max_length=max_len)
        self.labels = list(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        item["labels"] = self.labels[i]
        return item


class WeightedTrainer(Trainer):
    """Trainer com cross-entropy ponderada pelas classes."""

    def __init__(self, class_weights=None, **kw):
        super().__init__(**kw)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        w = self.class_weights.to(outputs.logits.device)
        loss = torch.nn.functional.cross_entropy(outputs.logits, labels, weight=w)
        return (loss, outputs) if return_outputs else loss


def main():
    ap = base_parser("Fine-tuning de um transformer", max_per_class=20_000)
    ap.add_argument("--model", default="distilroberta-base",
                    help="modelo do Hugging Face (ex.: bert-base-uncased, roberta-base)")
    ap.add_argument("--max-eval", type=int, default=10_000,
                    help="tamanho da validação usada para escolher a época")
    ap.add_argument("--max-len", type=int, default=256, help="tokens por review")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    args = ap.parse_args()
    set_seed(SEED)

    labels = get_labels(args.binary)
    lab2id = {l: i for i, l in enumerate(labels)}
    short = args.model.rstrip("/").split("/")[-1]
    out = results_dir(f"bert_{short}", args.binary)

    train_df, val_df, test_df = load_splits(args.binary, args.max_per_class, args.resplit)
    if len(val_df) > args.max_eval:
        val_df = val_df.sample(args.max_eval, random_state=SEED)
    print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available()
          else "NENHUMA (vai ser muito lento!)")

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(labels),
        id2label=dict(enumerate(labels)), label2id=lab2id)

    enc = lambda d: ReviewDataset(d["text"], d["label"].map(lab2id), tok, args.max_len)
    ds_train, ds_val, ds_test = enc(train_df), enc(val_df), enc(test_df)

    weights = compute_class_weight("balanced", classes=np.arange(len(labels)),
                                   y=train_df["label"].map(lab2id).values)
    print("Pesos por classe:", {l: round(float(w), 2) for l, w in zip(labels, weights)}, "\n")

    def metrics_fn(p):
        pred = p.predictions.argmax(-1)
        return {"f1_macro": f1_score(p.label_ids, pred, average="macro"),
                "accuracy": accuracy_score(p.label_ids, pred)}

    steps_per_epoch = int(np.ceil(len(ds_train) / args.batch_size))
    targs = TrainingArguments(
        output_dir=str(MODELS_DIR / "checkpoints" / short),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        learning_rate=args.lr,
        weight_decay=0.01,
        warmup_steps=int(0.06 * steps_per_epoch * args.epochs),  # 6% dos passos
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,        # fica com a melhor época (pela validação)
        metric_for_best_model="f1_macro",
        fp16=torch.cuda.is_available(),
        logging_steps=100,
        report_to="none",
        seed=SEED,
    )
    trainer = WeightedTrainer(
        class_weights=torch.tensor(weights, dtype=torch.float),
        model=model, args=targs, train_dataset=ds_train, eval_dataset=ds_val,
        data_collator=DataCollatorWithPadding(tok), compute_metrics=metrics_fn,
    )

    t0 = time.time()
    trainer.train()
    train_s = time.time() - t0

    best_val = trainer.evaluate()["eval_f1_macro"]
    pred = np.array(labels)[trainer.predict(ds_test).predictions.argmax(-1)]
    save_evaluation(out, f"Transformer ({short})", test_df, pred, labels, {
        "hiperparametro": f"lr={args.lr}, epochs={args.epochs}, max_len={args.max_len}",
        "f1_macro_val": float(best_val),
        "treino_s": round(train_s, 1),
        "n_train": len(train_df),
    })

    model_dir = MODELS_DIR / f"bert_{short}{'_binary' if args.binary else ''}"
    trainer.save_model(str(model_dir))
    tok.save_pretrained(str(model_dir))
    print(f"Modelo em: {model_dir}")


if __name__ == "__main__":
    main()
