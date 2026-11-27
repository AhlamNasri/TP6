"""Partie 4.A – Attention et multi-head attention à la main."""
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


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, h):
        super().__init__()
        self.h, self.d_k = h, d_model // h
        self.W_q, self.W_k = nn.Linear(d_model, d_model), nn.Linear(d_model, d_model)
        self.W_v, self.W_o = nn.Linear(d_model, d_model), nn.Linear(d_model, d_model)

    def forward(self, x, causal=False):
        B, n, d = x.shape
        def separer(t):                                       # (B, n, d) -> (B, h, n, d_k)
            return t.view(B, n, self.h, self.d_k).transpose(1, 2)
        q, k, v = separer(self.W_q(x)), separer(self.W_k(x)), separer(self.W_v(x))
        sortie, _ = attention(q, k, v, causal)                # (B, h, n, d_k)
        sortie = sortie.transpose(1, 2).contiguous().view(B, n, d)   # recoller les têtes
        return self.W_o(sortie)


# 7.1 / 7.2 : petit exemple et comparaison avec PyTorch
Q, K, V = torch.randn(1, 4, 8), torch.randn(1, 4, 8), torch.randn(1, 4, 8)
for causal in (False, True):
    s, A = attention(Q, K, V, causal)
    ref = F.scaled_dot_product_attention(Q, K, V, is_causal=causal)
    print(f"causal={causal} | écart max avec PyTorch = {(s - ref).abs().max().item():.2e}")
print("Matrice d'attention causale (lignes = positions) :\n", attention(Q, K, V, True)[1][0].round(decimals=3))

# 7.3 : variance du produit scalaire q.k avant / après division par sqrt(d_k)
print("\n d_k | var(q.k) | var(q.k/sqrt(d_k))")
for d_k in (4, 64, 512):
    q, k = torch.randn(100000, d_k), torch.randn(100000, d_k)
    p = (q * k).sum(-1)
    print(f"{d_k:4d} | {p.var().item():8.2f} | {(p / math.sqrt(d_k)).var().item():.2f}")

# 7.4 : dimensions et nombre de paramètres (d_model = 512, h = 8)
mha = MultiHeadAttention(512, 8)
x = torch.randn(2, 10, 512)
print("\nSortie :", mha(x, causal=True).shape, "(attendu : (2, 10, 512))")
print("Paramètres :", sum(p.numel() for p in mha.parameters()), "| théorique : 4*(512*512+512) =", 4 * (512 * 512 + 512))
