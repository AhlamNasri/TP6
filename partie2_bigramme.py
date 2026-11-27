"""Partie 2.A – Modèle autorégressif bigramme (comptage)."""
import math
import torch
from commun import charger_prenoms, construire_vocabulaire, separer, FIN

mots = charger_prenoms()
stoi, itos = construire_vocabulaire(mots)
V = len(itos)
train, test = separer(mots)

# 1) Matrice de comptage N[i, j] : nombre de fois où le caractère j suit i
N = torch.zeros((V, V), dtype=torch.int32)
for m in train:
    seq = [FIN] + list(m) + [FIN]
    for a, b in zip(seq, seq[1:]):
        N[stoi[a], stoi[b]] += 1

# 2) Probabilités avec lissage de Laplace (+1)
P = (N + 1).float()
P = P / P.sum(1, keepdim=True)   # chaque ligne somme à 1

# 3) Log-vraisemblance négative moyenne
def nll(mots_eval, proba=None):
    proba = P if proba is None else proba
    total, n = 0.0, 0
    for m in mots_eval:
        seq = [FIN] + list(m) + [FIN]
        for a, b in zip(seq, seq[1:]):
            total += -torch.log(proba[stoi[a], stoi[b]]).item()
            n += 1
    return total / n

# 4) Échantillonnage autorégressif
def generer(n=10):
    res = []
    for _ in range(n):
        i, nom = 0, ""                      # on part de '.' (indice 0)
        while True:
            j = torch.multinomial(P[i], 1).item()
            if j == 0:                      # '.' tiré : fin du prénom
                break
            nom += itos[j]
            i = j
        res.append(nom)
    return res

nll_test = nll(test)
print("NLL test =", nll_test, "| perplexité =", math.exp(nll_test))
print("Modèle uniforme : NLL =", math.log(V), "| perplexité =", V)   # Q3.2

# Q3.3 : sans lissage (à observer, puis tu peux supprimer ces 3 lignes)
P_sans = N.float() / N.float().sum(1, keepdim=True)
print("NLL test sans lissage =", nll(test, P_sans))

print(generer(12))                                                   # Q3.4