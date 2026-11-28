"""Partie 4.B – Mini-GPT (Transformer décodeur) au niveau caractère, entraîné sur les prénoms."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from commun import charger_prenoms, construire_vocabulaire, separer, construire_dataset

torch.manual_seed(0)
BLOC, D_MODEL, TETES, COUCHES, DROPOUT = 13, 64, 4, 2, 0.2

mots = charger_prenoms()
stoi, itos = construire_vocabulaire(mots)
V = len(itos)
train, test = separer(mots)


def sequences(liste):
    """Entrée = '.' + prénom ; cible = prénom + '.', complétées à BLOC (cible -1 = ignorée)."""
    X, Y = [], []
    for m in liste:
        ids = [0] + [stoi[c] for c in m[:BLOC - 1]] + [0]
        x, y = ids[:-1], ids[1:]
        X.append(x + [0] * (BLOC - len(x))); Y.append(y + [-1] * (BLOC - len(y)))
    return torch.tensor(X), torch.tensor(Y)


Xtr, Ytr = sequences(train); Xte, Yte = sequences(test)


class Bloc(nn.Module):
    """Bloc Transformer Pre-LN."""
    def __init__(self, d, h):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, h, dropout=DROPOUT, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d), nn.Dropout(DROPOUT))

    def forward(self, x):
        n = x.size(1)
        masque = torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)   # True = futur interdit
        h = self.ln1(x)
        a, poids = self.attn(h, h, h, attn_mask=masque, need_weights=True, average_attn_weights=False)
        x = x + a                                     # connexion résiduelle autour de l'attention
        x = x + self.ffn(self.ln2(x))                 # connexion résiduelle autour du FFN (avec ln2)
        return x, poids


class MiniGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok = nn.Embedding(V, D_MODEL)
        self.pos = nn.Embedding(BLOC, D_MODEL)                       # positions apprises (comme GPT-2)
        self.blocs = nn.ModuleList([Bloc(D_MODEL, TETES) for _ in range(COUCHES)])
        self.ln_f = nn.LayerNorm(D_MODEL)
        self.tete = nn.Linear(D_MODEL, V)

    def forward(self, idx):
        n = idx.size(1)
        x = self.tok(idx) + self.pos(torch.arange(n))
        attentions = []
        for b in self.blocs:
            x, a = b(x); attentions.append(a)
        return self.tete(self.ln_f(x)), attentions


model = MiniGPT()
print("Paramètres du mini-GPT :", sum(p.numel() for p in model.parameters()))
opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.1)


def perte(X, Y):
    logits, _ = model(X)
    return F.cross_entropy(logits.reshape(-1, V), Y.reshape(-1), ignore_index=-1)


for it in range(1501):
    model.train()
    idx = torch.randint(0, len(Xtr), (64,))
    loss = perte(Xtr[idx], Ytr[idx])
    opt.zero_grad(); loss.backward(); opt.step()
    if it % 300 == 0:
        model.eval()
        with torch.no_grad():
            print(f"it {it:4d} | train = {perte(Xtr, Ytr):.3f} | test = {perte(Xte, Yte):.3f}")

model.eval()
with torch.no_grad():
    nll_te = perte(Xte, Yte).item()
print(f"NLL test mini-GPT = {nll_te:.3f} | perplexité = {math.exp(nll_te):.2f}")


@torch.no_grad()
def generer(n=12, temperature=1.0, g=torch.Generator().manual_seed(5)):
    res = []
    for _ in range(n):
        idx = torch.zeros(1, 1, dtype=torch.long)
        while idx.size(1) < BLOC:
            logits, _ = model(idx)
            p = F.softmax(logits[0, -1] / temperature, -1)
            i = torch.multinomial(p, 1, generator=g)
            if i.item() == 0:
                break
            idx = torch.cat([idx, i.view(1, 1)], 1)
        res.append("".join(itos[i] for i in idx[0, 1:].tolist()))
    return res


print("Prénoms générés :", generer())

# Carte d'attention de la dernière couche pour un prénom
mot = "chaimae"
ids = torch.tensor([[0] + [stoi[c] for c in mot]])
with torch.no_grad():
    _, att = model(ids)
lab = ["."] + list(mot)
fig, axs = plt.subplots(1, TETES, figsize=(4 * TETES, 4))
for h in range(TETES):
    axs[h].imshow(att[-1][0, h], cmap="YlOrBr", vmin=0, vmax=1)
    axs[h].set_xticks(range(len(lab))); axs[h].set_xticklabels(lab); axs[h].set_yticks(range(len(lab))); axs[h].set_yticklabels(lab)
    axs[h].set_title(f"Couche {COUCHES}, tête {h + 1}")
plt.tight_layout(); plt.savefig("attention_minigpt.png", dpi=110)
print("Figure enregistrée : attention_minigpt.png")
