"""Partie 3 – GAN sur 8 gaussiennes + processus direct de diffusion."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.manual_seed(0)
Z_DIM, B, ETAPES = 8, 256, 3000
LR, BETAS = 2e-4, (0.5, 0.999)       # Q5.4 : essayer LR = 5e-3 et BETAS = (0.9, 0.999) (défaut Adam)

CENTRES = torch.tensor([[2 * math.cos(2 * math.pi * k / 8), 2 * math.sin(2 * math.pi * k / 8)]
                        for k in range(8)])


def echantillon_reel(n, sigma=0.1):
    """Mélange de 8 gaussiennes disposées en cercle (rayon 2)."""
    k = torch.randint(0, 8, (n,))
    return CENTRES[k] + sigma * torch.randn(n, 2)


G = nn.Sequential(nn.Linear(Z_DIM, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 2))
D = nn.Sequential(nn.Linear(2, 64), nn.LeakyReLU(0.2), nn.Linear(64, 64), nn.LeakyReLU(0.2), nn.Linear(64, 1))
opt_G = torch.optim.Adam(G.parameters(), lr=LR, betas=BETAS)
opt_D = torch.optim.Adam(D.parameters(), lr=LR, betas=BETAS)


def bce(logits, cible):               # D renvoie des logits ; bce_with_logits = sigmoïde + BCE (stable)
    return F.binary_cross_entropy_with_logits(logits, torch.full_like(logits, float(cible)))


historique, instantanes = [], {}
for it in range(ETAPES + 1):
    # ---- 1) Discriminateur
    x = echantillon_reel(B)
    z = torch.randn(B, Z_DIM)
    faux = G(z).detach()                                   # detach : pas de gradient vers G (Q5.2)
    loss_D = bce(D(x), 1) + bce(D(faux), 0)
    opt_D.zero_grad(); loss_D.backward(); opt_D.step()

    # ---- 2) Générateur : perte non saturante
    z = torch.randn(B, Z_DIM)
    loss_G = bce(D(G(z)), 1)                               # = -log D(G(z))
    opt_G.zero_grad(); loss_G.backward(); opt_G.step()

    historique.append((loss_D.item(), loss_G.item()))
    if it in (0, 500, 1500, ETAPES):
        with torch.no_grad():
            instantanes[it] = G(torch.randn(1000, Z_DIM))
    if it % 500 == 0:
        print(f"it {it:5d} | loss_D = {loss_D.item():.3f} | loss_G = {loss_G.item():.3f}")

print("loss_D moyenne sur les 500 dernières étapes :",
      sum(h[0] for h in historique[-500:]) / 500, "(équilibre théorique : 2 log 2 =", 2 * math.log(2), ")")

# Nombre de modes couverts (Q5.4) : un mode est couvert si >= 1 % des points tombent à < 0.3 de son centre
pts = instantanes[ETAPES]
d = torch.cdist(pts, CENTRES)
proches = (d < 0.3).sum(0)
print("Points par mode :", proches.tolist())
print("Modes couverts :", int((proches >= 10).sum()), "/ 8")

fig, ax = plt.subplots(1, 5, figsize=(20, 4))
ax[0].scatter(*echantillon_reel(1000).T, s=3); ax[0].set_title("Données réelles")
for a, (it, p) in zip(ax[1:], instantanes.items()):
    a.scatter(*p.T, s=3); a.set_title(f"G à l'étape {it}")
for a in ax:
    a.set_xlim(-3.5, 3.5); a.set_ylim(-3.5, 3.5); a.set_aspect("equal")
plt.tight_layout(); plt.savefig("gan_instantanes.png", dpi=120); plt.close()

plt.plot([h[0] for h in historique], label="loss_D", alpha=.7)
plt.plot([h[1] for h in historique], label="loss_G", alpha=.7)
plt.legend(); plt.xlabel("étape"); plt.savefig("gan_pertes.png", dpi=120); plt.close()

# ----- Diffusion : processus direct
T = 1000
betas = torch.linspace(1e-4, 0.02, T)
alphas_bar = torch.cumprod(1 - betas, dim=0)               # produit cumulé de (1 - beta)


def q_echantillon(x0, t):
    """x_t = sqrt(ab_t) x0 + sqrt(1 - ab_t) eps ; t : entier ou tenseur (B,)."""
    eps = torch.randn_like(x0)
    ab = alphas_bar[t]
    ab = ab.view(-1, 1) if torch.is_tensor(ab) and ab.dim() > 0 else ab
    return torch.sqrt(ab) * x0 + torch.sqrt(1 - ab) * eps, eps


x0 = echantillon_reel(2000)
x999, _ = q_echantillon(x0, 999)
print("alpha_bar_T =", alphas_bar[-1].item())              # Q6.2
print("x_999 : moyenne =", x999.mean().item(), "| variance =", x999.var().item())

temps = [0, 50, 150, 400, 999]
fig, ax = plt.subplots(1, 5, figsize=(20, 4))
for a, t in zip(ax, temps):
    xt, _ = q_echantillon(x0, t)
    a.scatter(*xt.T, s=3); a.set_title(f"t = {t}")
    a.set_xlim(-4, 4); a.set_ylim(-4, 4); a.set_aspect("equal")
plt.tight_layout(); plt.savefig("diffusion_direct.png", dpi=120); plt.close()
print("Figures : gan_instantanes.png, gan_pertes.png, diffusion_direct.png")
