"""Partie 4.B – Mini-GPT au niveau caractère (~104 k paramètres)."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from commun import charger_prenoms, construire_vocabulaire, separer

torch.manual_seed(0)
T_MAX, D_MODEL, N_TETES, N_BLOCS, DROPOUT = 13, 64, 4, 2, 0.1
UTILISER_POSITIONS = True            # Q8.4 : mettre False pour supprimer l'embedding positionnel
ETAPES, BATCH, LR = 3000, 64, 3e-3

mots = charger_prenoms()
stoi, itos = construire_vocabulaire(mots)
V = len(itos)
train, test = separer(mots)


def encoder(liste):
    """Séquence [.]+prénom+[.] tronquée, entrées (n, T_MAX), cibles décalées (-100 = padding ignoré)."""
    X = torch.zeros(len(liste), T_MAX, dtype=torch.long)
    Y = torch.full((len(liste), T_MAX), -100, dtype=torch.long)
    for i, m in enumerate(liste):
        seq = ([0] + [stoi[c] for c in m] + [0])[:T_MAX + 1]
        X[i, :len(seq) - 1] = torch.tensor(seq[:-1])
        Y[i, :len(seq) - 1] = torch.tensor(seq[1:])
    return X, Y


Xtr, Ytr = encoder(train)
Xte, Yte = encoder(test)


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
        x = x + a                                          # résiduelle autour de l'attention
        x = x + self.ffn(self.ln2(x))                      # résiduelle autour du FFN
        return x, poids


class MiniGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok = nn.Embedding(V, D_MODEL)
        self.pos = nn.Embedding(T_MAX, D_MODEL)
        self.blocs = nn.ModuleList([Bloc(D_MODEL, N_TETES) for _ in range(N_BLOCS)])
        self.ln_f = nn.LayerNorm(D_MODEL)
        self.tete = nn.Linear(D_MODEL, V)

    def forward(self, idx):
        if UTILISER_POSITIONS:
            x = self.tok(idx) + self.pos(torch.arange(idx.size(1)))
        else:
            x = self.tok(idx)
        tous_poids = []
        for b in self.blocs:
            x, w = b(x)
            tous_poids.append(w)
        return self.tete(self.ln_f(x)), tous_poids


model = MiniGPT()
nb_param = sum(p.numel() for p in model.parameters())
print("Paramètres :", nb_param, "| positions :", UTILISER_POSITIONS)


@torch.no_grad()
def perte_sur(X, Y):
    model.eval()
    logits, _ = model(X)
    p = F.cross_entropy(logits.reshape(-1, V), Y.reshape(-1), ignore_index=-100).item()
    model.train()
    return p


opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-2)
for etape in range(ETAPES + 1):
    idx = torch.randint(0, len(Xtr), (BATCH,))
    logits, _ = model(Xtr[idx])
    perte = F.cross_entropy(logits.reshape(-1, V), Ytr[idx].reshape(-1), ignore_index=-100)
    opt.zero_grad(); perte.backward(); opt.step()
    if etape % 250 == 0:                                   # Q8.3 : suivre l'écart train / test
        print(f"étape {etape:5d} | train = {perte_sur(Xtr[:2000], Ytr[:2000]):.4f} | test = {perte_sur(Xte, Yte):.4f}")

nll = perte_sur(Xte, Yte)
print(f"\nMini-GPT : params = {nb_param} | NLL test = {nll:.4f} | perplexité = {math.exp(nll):.2f}")   # Q8.2

# Q8.5 : cartes d'attention sur un mot
mot = "mohamed"
x = torch.tensor([[0] + [stoi[c] for c in mot]])
model.eval()
with torch.no_grad():
    _, poids = model(x)
etiq = ["."] + list(mot)
fig, ax = plt.subplots(N_BLOCS, N_TETES, figsize=(14, 7))
for l in range(N_BLOCS):
    for h in range(N_TETES):
        ax[l, h].imshow(poids[l][0, h], cmap="viridis")
        ax[l, h].set_title(f"bloc {l+1} – tête {h+1}", fontsize=9)
        ax[l, h].set_xticks(range(len(etiq))); ax[l, h].set_xticklabels(etiq)
        ax[l, h].set_yticks(range(len(etiq))); ax[l, h].set_yticklabels(etiq)
plt.tight_layout(); plt.savefig("attention_minigpt.png", dpi=120); plt.close()
print("Figure : attention_minigpt.png")
