"""Partie 2.B – MLP autorégressif (Bengio et al. 2003) : 3 caractères -> caractère suivant."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from commun import charger_prenoms, construire_vocabulaire, separer, construire_dataset

CONTEXTE, D_EMB, D_CACHE = 3, 16, 128
torch.manual_seed(42)

mots = charger_prenoms()
stoi, itos = construire_vocabulaire(mots)
V = len(itos)
train, test = separer(mots)
Xtr, Ytr = construire_dataset(train, stoi, CONTEXTE)
Xte, Yte = construire_dataset(test, stoi, CONTEXTE)


class MLPAutoregressif(nn.Module):
    def __init__(self, V, contexte, d_emb, d_cache):
        super().__init__()
        self.emb = nn.Embedding(V, d_emb)                    # (V x d_emb)
        self.reseau = nn.Sequential(
            nn.Linear(contexte * d_emb, d_cache), nn.Tanh(), nn.Linear(d_cache, V))

    def forward(self, x):                                    # x : (B, contexte)
        e = self.emb(x)                                      # (B, contexte, d_emb)
        return self.reseau(e.flatten(1))                     # (B, contexte*d_emb) -> (B, V)


model = MLPAutoregressif(V, CONTEXTE, D_EMB, D_CACHE)
print("Nombre de paramètres :", sum(p.numel() for p in model.parameters()))  # Q4.2

opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
for etape in range(6001):
    idx = torch.randint(0, len(Xtr), (64,))                  # mini-batch aléatoire
    logits = model(Xtr[idx])
    perte = F.cross_entropy(logits, Ytr[idx])
    opt.zero_grad()
    perte.backward()                                         # gradients de la perte (Q4.3)
    opt.step()                                               # mise à jour des poids
    if etape % 1000 == 0:
        print(f"étape {etape:5d} | perte (batch) = {perte.item():.4f}")

with torch.no_grad():
    nll_test = F.cross_entropy(model(Xte), Yte).item()
print(f"NLL test = {nll_test:.4f} | perplexité = {math.exp(nll_test):.2f}")   # Q4.4


@torch.no_grad()
def generer(n=10, T=1.0):
    res = []
    for _ in range(n):
        ctx, nom = [0] * CONTEXTE, ""
        while True:
            logits = model(torch.tensor([ctx]))[0] / T       # température
            j = torch.multinomial(F.softmax(logits, -1), 1).item()
            if j == 0 or len(nom) > 25:
                break
            nom += itos[j]
            ctx = ctx[1:] + [j]
        res.append(nom)
    return res


for T in (0.5, 1.0, 1.5):                                    # Q4.5
    print(f"T = {T} :", generer(12, T))
