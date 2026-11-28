"""Partie 2.B – Modèle autorégressif neuronal (MLP de Bengio et al., 2003) en PyTorch."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from commun import charger_prenoms, construire_vocabulaire, separer, construire_dataset

torch.manual_seed(0)
CONTEXTE, D_EMB, D_CACHE = 3, 16, 128

mots = charger_prenoms()
stoi, itos = construire_vocabulaire(mots)
V = len(itos)
train, test = separer(mots)
Xtr, Ytr = construire_dataset(train, stoi, CONTEXTE)
Xte, Yte = construire_dataset(test, stoi, CONTEXTE)
print("Exemples d'entraînement :", Xtr.shape, "| exemple :", [itos[i] for i in Xtr[5]], "->", itos[Ytr[5]])


class MLPAutoregressif(nn.Module):
    def __init__(self, V, contexte, d_emb, d_cache):
        super().__init__()
        self.emb = nn.Embedding(V, d_emb)            # table d'embeddings (V x d_emb)
        self.reseau = nn.Sequential(nn.Linear(contexte * d_emb, d_cache), nn.Tanh(), nn.Linear(d_cache, V))

    def forward(self, x):                             # x : (B, contexte) indices
        e = self.emb(x)                               # (B, contexte, d_emb)
        return self.reseau(e.flatten(1))              # (B, contexte*d_emb) -> (B, V)

model = MLPAutoregressif(V, CONTEXTE, D_EMB, D_CACHE)
print("Nombre de paramètres :", sum(p.numel() for p in model.parameters()))   # Q4.2
opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
for etape in range(6001):
    idx = torch.randint(0, len(Xtr), (64,))           # mini-batch aléatoire
    logits = model(Xtr[idx])
    perte = F.cross_entropy(logits, Ytr[idx])
    opt.zero_grad()
    perte.backward()                                  # gradients de la perte (Q4.3)
    opt.step()                                        # mise à jour des poids


model.eval()
with torch.no_grad():
    nll_tr = F.cross_entropy(model(Xtr), Ytr).item()
    nll_te = F.cross_entropy(model(Xte), Yte).item()
print(f"NLL train = {nll_tr:.3f} | NLL test = {nll_te:.3f} | perplexité test = {math.exp(nll_te):.2f}")


@torch.no_grad()
def generer(n=12, temperature=1.0, g=torch.Generator().manual_seed(3)):
    res = []
    for _ in range(n):
        ctx, s = [0] * CONTEXTE, []
        while len(s) < 20:
            logits = model(torch.tensor([ctx]))[0] / temperature
            i = torch.multinomial(F.softmax(logits, -1), 1, generator=g).item()
            if i == 0:
                break
            s.append(itos[i]); ctx = ctx[1:] + [i]
        res.append("".join(s))
    return res


print("Prénoms générés (T=1.0) :", generer())
print("Prénoms générés (T=0.5) :", generer(temperature=0.5))
torch.save(model.state_dict(), "mlp_prenoms.pt")
