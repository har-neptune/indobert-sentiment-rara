"""Latih IndoBERT dari komentar yang sudah dilabeli manual (jalankan di Colab GPU)."""
import numpy as np
import pandas as pd
from datasets import Dataset
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, Trainer, TrainingArguments, set_seed)

MODEL = "indobenchmark/indobert-base-p1"
# Bobot safetensors dari bot konversi Hugging Face (PR #5); main hanya punya format pickle lama.
REVISI_BOBOT = "586591854cf699c0458277be22d0749c7476e3eb"
LABELS = ["negatif", "netral", "positif"]
SEED = 42


def metrik(hasil):
    prediksi = np.argmax(hasil.predictions, axis=1)
    return {"accuracy": accuracy_score(hasil.label_ids, prediksi),
            "macro_f1": f1_score(hasil.label_ids, prediksi, average="macro")}


def main() -> None:
    set_seed(SEED)
    df = pd.read_csv("data/komentar.csv", encoding="utf-8-sig")
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df = df[df["label"].isin(LABELS)]
    print(df["label"].value_counts())
    if df["label"].nunique() < 3 or df["label"].value_counts().min() < 10:
        raise SystemExit("Labeli dulu minimal 10 komentar untuk tiap label.")
    df["labels"] = df["label"].map(LABELS.index)

    latih, sisa = train_test_split(df, test_size=0.2, stratify=df["labels"], random_state=SEED)
    validasi, uji = train_test_split(sisa, test_size=0.5, stratify=sisa["labels"], random_state=SEED)

    tokenizer = AutoTokenizer.from_pretrained(MODEL)

    def siapkan(bagian):
        data = Dataset.from_pandas(bagian[["text", "labels"]], preserve_index=False)
        return data.map(lambda b: tokenizer(b["text"], truncation=True, max_length=96), batched=True)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, revision=REVISI_BOBOT, use_safetensors=True, num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)), label2id={l: i for i, l in enumerate(LABELS)})

    args = TrainingArguments(
        output_dir="hasil", num_train_epochs=4, learning_rate=2e-5,
        per_device_train_batch_size=4, gradient_accumulation_steps=4,
        per_device_eval_batch_size=8, gradient_checkpointing=True,
        eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
        load_best_model_at_end=True, metric_for_best_model="macro_f1",
        report_to="none", seed=SEED)

    trainer = Trainer(model=model, args=args, train_dataset=siapkan(latih),
                      eval_dataset=siapkan(validasi), compute_metrics=metrik,
                      data_collator=DataCollatorWithPadding(tokenizer))
    trainer.train()

    hasil = trainer.predict(siapkan(uji))
    print(classification_report(uji["labels"], np.argmax(hasil.predictions, axis=1),
                                labels=[0, 1, 2], target_names=LABELS))
    trainer.save_model("model")
    tokenizer.save_pretrained("model")


if __name__ == "__main__":
    main()
