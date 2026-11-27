"""Partie 6.B – Fine-tuning d'un Transformer pour l'analyse de sentiments en français (CPU).

Modèle : distilbert-base-multilingual-cased (~135 M paramètres)
Données : tblard/allocine (critiques de films, 0 = négatif, 1 = positif)
Durée indicative sur CPU (4 cœurs) : 10 à 20 minutes avec 2 000 exemples et max_length = 128.
Avec GPU (Google Colab / Kaggle) : utiliser tout le jeu de données et 2 à 3 époques.
"""
import time
import numpy as np
import torch
from datasets import load_dataset
from transformers import (AutoTokenizer, AutoModelForSequenceClassification, Trainer,
                          TrainingArguments, DataCollatorWithPadding)

CKPT, N_TRAIN, N_TEST, MAX_LEN = "distilbert-base-multilingual-cased", 2000, 500, 128
torch.manual_seed(0)

ds = load_dataset("tblard/allocine")
train = ds["train"].shuffle(seed=0).select(range(N_TRAIN))
test = ds["test"].shuffle(seed=0).select(range(N_TEST))
tok = AutoTokenizer.from_pretrained(CKPT)


def encoder(lot):
    return tok(lot["review"], truncation=True, max_length=MAX_LEN)


train = train.map(encoder, batched=True).rename_column("label", "labels")
test = test.map(encoder, batched=True).rename_column("label", "labels")
model = AutoModelForSequenceClassification.from_pretrained(CKPT, num_labels=2, id2label={0: "négatif", 1: "positif"},
                                                           label2id={"négatif": 0, "positif": 1})
print("Paramètres entraînables :", sum(p.numel() for p in model.parameters() if p.requires_grad))


def metriques(pred):
    y_pred = np.argmax(pred.predictions, -1)
    return {"accuracy": (y_pred == pred.label_ids).mean()}


args = TrainingArguments(output_dir="sortie_ft", num_train_epochs=1, per_device_train_batch_size=16,
                         per_device_eval_batch_size=32, learning_rate=5e-5, weight_decay=0.01,
                         logging_steps=20, report_to="none", seed=0)
trainer = Trainer(model=model, args=args, train_dataset=train, eval_dataset=test,
                  data_collator=DataCollatorWithPadding(tok), compute_metrics=metriques)

print("Avant fine-tuning :", trainer.evaluate())        # tête aléatoire -> ~50 %
t0 = time.time(); trainer.train(); print(f"Durée d'entraînement : {time.time() - t0:.0f} s")
print("Après fine-tuning :", trainer.evaluate())

exemples = ["Un film magnifique, les acteurs sont bouleversants.", "Scénario ennuyeux, je me suis endormi au bout de vingt minutes.",
            "Pas mal, mais la fin est vraiment décevante."]
x = tok(exemples, return_tensors="pt", padding=True, truncation=True)
with torch.no_grad():
    p = torch.softmax(model(**x).logits, -1)
for e, pi in zip(exemples, p):
    print(f"{model.config.id2label[int(pi.argmax())]:8s} ({pi.max():.2f}) <- {e}")
trainer.save_model("modele_sentiments_fr")

# ---- Pour aller plus loin : LoRA avec la bibliothèque PEFT (pip install peft)
# from peft import LoraConfig, get_peft_model
# cfg = LoraConfig(r=8, lora_alpha=16, target_modules=["q_lin", "v_lin"], lora_dropout=0.1, task_type="SEQ_CLS")
# model = get_peft_model(model, cfg); model.print_trainable_parameters()
