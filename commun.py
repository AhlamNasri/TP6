"""Fonctions partagées par les scripts du TP 1 (chargement des prénoms, vocabulaire)."""
import random
import torch

FICHIER = "data/prenoms.txt"
FIN = "."  # caractère spécial : début ET fin de prénom


def charger_prenoms(chemin=FICHIER):
    with open(chemin, encoding="utf-8") as f:
        return [l.strip().lower() for l in f if l.strip()]


def construire_vocabulaire(mots):
    chars = sorted(set("".join(mots)))
    itos = [FIN] + chars                 # indice 0 réservé au caractère spécial
    stoi = {c: i for i, c in enumerate(itos)}
    return stoi, itos


def separer(mots, ratio=0.85, seed=42):
    mots = mots[:]
    random.Random(seed).shuffle(mots)
    n = int(ratio * len(mots))
    return mots[:n], mots[n:]


def construire_dataset(mots, stoi, contexte=3):
    """Paires (contexte de `contexte` caractères -> caractère suivant)."""
    X, Y = [], []
    for m in mots:
        ctx = [0] * contexte
        for c in m + FIN:
            X.append(ctx)
            Y.append(stoi[c])
            ctx = ctx[1:] + [stoi[c]]
    return torch.tensor(X), torch.tensor(Y)
