"""Partie 3 – GAN sur une distribution 2D (8 gaussiennes) + processus direct de diffusion."""
import math
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

torch.manual_seed(0)


def echantillon_reel(n):
    """Mélange de 8 gaussiennes disposées sur un cercle de rayon 2."""
    k = torch.randint(0, 8, (n,))
    angle = 2 * math.pi * k / 8
    centres = torch.stack([2 * torch.cos(angle), 2 * torch.sin(angle)], 1)
    return centres + 0.05 * torch.randn(n, 2)


Z_DIM = 2
G = nn.Sequential(nn.Linear(Z_DIM, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 2))
D = nn.Sequential(nn.Linear(2, 128), nn.LeakyReLU(0.2), nn.Linear(128, 128), nn.LeakyReLU(0.2), nn.Linear(128, 1))
opt_G = torch.optim.Adam(G.parameters(), lr=1e-3, betas=(0.5, 0.999))
opt_D = torch.optim.Adam(D.parameters(), lr=1e-3, betas=(0.5, 0.999))
bce = nn.BCEWithLogitsLoss()           # D renvoie des logits : sigmoïde incluse dans la perte
B, ETAPES = 256, 4000
instantanes, historique = {}, []

for it in range(ETAPES + 1):
    # ---- 1) Discriminateur : maximiser log D(x) + log(1 - D(G(z)))
    x = echantillon_reel(B)
    z = torch.randn(B, Z_DIM)
    faux = G(z).detach()
    loss_D = bce(D(x), torch.ones(B, 1)) + bce(D(faux), torch.zeros(B, 1))
    opt_D.zero_grad(); loss_D.backward(); opt_D.step()

    # ---- 2) Générateur : perte non saturante, maximiser log D(G(z))
    z = torch.randn(B, Z_DIM)
    loss_G = bce(D(G(z)), torch.ones(B, 1))      # = -log D(G(z)) (perte non saturante)
    opt_G.zero_grad(); loss_G.backward(); opt_G.step()

    # (fourni) suivi des pertes et instantanés pour les figures
    historique.append((loss_D.item(), loss_G.item()))
    if it in (0, 500, 1500, ETAPES):
        with torch.no_grad():
            instantanes[it] = G(torch.randn(1000, Z_DIM))


reel = echantillon_reel(1000)
fig, axs = plt.subplots(1, 5, figsize=(20, 4))
for ax, (it, pts) in zip(axs, instantanes.items()):
    ax.scatter(*reel.T, s=3, c="lightgray", label="réel"); ax.scatter(*pts.T, s=3, c="tab:orange", label="généré")
    ax.set_title(f"itération {it}"); ax.set_xlim(-3, 3); ax.set_ylim(-3, 3)
axs[0].legend()
h = torch.tensor(historique)
axs[4].plot(h[:, 0], label="loss_D", alpha=0.7); axs[4].plot(h[:, 1], label="loss_G", alpha=0.7)
axs[4].axhline(2 * math.log(2), ls="--", c="k", label="2·log 2 (D = 1/2)"); axs[4].legend(); axs[4].set_title("Pertes")
plt.tight_layout(); plt.savefig("gan_2d.png", dpi=110)

# Nombre de modes couverts : un mode est « couvert » si au moins 2 % des points en sont proches
with torch.no_grad():
    pts = instantanes[ETAPES]
    angles = 2 * math.pi * torch.arange(8) / 8
    centres = torch.stack([2 * torch.cos(angles), 2 * torch.sin(angles)], 1)
    dist = torch.cdist(pts, centres)
    proche = dist.min(1).values < 0.3
    modes = torch.bincount(dist.argmin(1)[proche], minlength=8)
print("Points par mode :", modes.tolist(), "-> modes couverts :", int((modes > 20).sum()), "/ 8")

# ------------------------------------------------------------------ Diffusion : processus direct

T = 1000
betas = torch.linspace(1e-4, 0.02, T)
alphas_bar = torch.cumprod(1 - betas, dim=0)   # produit cumulé de (1 - beta)

def q_echantillon(x0, t):
    """Renvoie x_t et le bruit eps (forme fermée du cours)."""
    eps = torch.randn_like(x0)
    ab = alphas_bar[t]
    return torch.sqrt(ab) * x0 + torch.sqrt(1 - ab) * eps, eps


x0 = echantillon_reel(2000)
fig, axs = plt.subplots(1, 5, figsize=(20, 4))
for ax, t in zip(axs, [0, 50, 200, 500, 999]):
    xt, _ = q_echantillon(x0, t)
    ax.scatter(*xt.T, s=2); ax.set_xlim(-4, 4); ax.set_ylim(-4, 4)
    ax.set_title(f"t = {t}  ᾱ_t = {alphas_bar[t]:.3f}\nmoy = {xt.mean():.2f}, var = {xt.var():.2f}")
plt.tight_layout(); plt.savefig("diffusion_forward.png", dpi=110)
print("ᾱ_T =", alphas_bar[-1].item(), "-> x_T est (presque) un bruit N(0, I)")
print("Figures enregistrées : gan_2d.png, diffusion_forward.png")
