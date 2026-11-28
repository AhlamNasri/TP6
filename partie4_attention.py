"""Partie 4.A – Self-attention et multi-head attention codées à la main."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)


def attention(Q, K, V, causal=False):
    """softmax(Q K^T / sqrt(d_k)) V ; renvoie (sortie, matrice d'attention)."""
    d_k = Q.size(-1)
    scores = Q @ K.transpose(-2, -1) / math.sqrt(d_k)
    if causal:
        n, m = scores.size(-2), scores.size(-1)
        futur = torch.triu(torch.ones(n, m, dtype=torch.bool), diagonal=1)   # au-dessus de la diagonale
        scores = scores.masked_fill(futur, float("-inf"))
    A = torch.softmax(scores, dim=-1)
    return A @ V, A


# 1) Exemple numérique du cours : chat=[1,0], dort=[0,1], il=[1,1], Q = K = V = X
X = torch.tensor([[1., 0.], [0., 1.], [1., 1.]])
Z, A = attention(X, X, X)
print("Matrice d'attention :\n", A.round(decimals=2))
print("Sortie pour « il » :", Z[2].round(decimals=2).tolist())
print("Somme des lignes :", A.sum(-1).tolist())

# 2) Vérification avec l'implémentation optimisée de PyTorch
Q, K, V = torch.randn(3, 2, 5, 16).unbind(0)                    # (B=2, n=5, d=16)
for causal in (False, True):
    z_main, _ = attention(Q, K, V, causal)
    z_torch = F.scaled_dot_product_attention(Q, K, V, is_causal=causal)
    print(f"causal={causal} : écart max avec PyTorch = {(z_main - z_torch).abs().max():.2e}")

# 3) Effet du facteur 1/sqrt(d_k) sur la saturation du softmax
for d_k in (4, 64, 512):
    q, k = torch.randn(1000, d_k), torch.randn(1000, d_k)
    brut = (q * k).sum(-1)
    print(f"d_k={d_k:3d} : var(q·k) = {brut.var():7.1f} | var(q·k/√d_k) = {(brut / math.sqrt(d_k)).var():.2f}")


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, h):
        super().__init__()
        self.h, self.d_k = h, d_model // h
        self.W_q, self.W_k = nn.Linear(d_model, d_model), nn.Linear(d_model, d_model)
        self.W_v, self.W_o = nn.Linear(d_model, d_model), nn.Linear(d_model, d_model)

    def forward(self, x, causal=False):
        B, n, d = x.shape
        def separer(t):                                   # (B, n, d) -> (B, h, n, d_k)
            return t.view(B, n, self.h, self.d_k).transpose(1, 2)
        q, k, v = separer(self.W_q(x)), separer(self.W_k(x)), separer(self.W_v(x))
        sortie, A = attention(q, k, v, causal)            # (B, h, n, d_k), (B, h, n, n)
        sortie = sortie.transpose(1, 2).contiguous().view(B, n, d)   # recoller les têtes
        return self.W_o(sortie), A


mha = MultiHeadAttention(d_model=512, h=8)
x = torch.randn(2, 10, 512)
y, A = mha(x, causal=True)
print("Sortie MHA :", tuple(y.shape), "| attention :", tuple(A.shape))
nb = sum(p.numel() for p in mha.parameters())
ref = sum(p.numel() for p in nn.MultiheadAttention(512, 8).parameters())
print(f"Paramètres : notre MHA = {nb:,} | nn.MultiheadAttention = {ref:,} | formule 4d²+4d = {4 * 512**2 + 4 * 512:,}")
print("Le masque causal est-il respecté ?", bool((A[0, 0].triu(1) == 0).all()))
