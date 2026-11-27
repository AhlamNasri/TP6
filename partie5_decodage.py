"""Partie 5.B – Température, top-k, top-p implémentés à la main."""
import math
import torch
import torch.nn.functional as F


def filtrer_logits(logits, temperature=1.0, top_k=0, top_p=1.0):
    """Ordre : temperature -> top-k -> top-p. Les tokens exclus reçoivent -inf. logits : (V,)"""
    logits = logits / max(temperature, 1e-8)
    if top_k > 0:
        k = min(top_k, logits.size(-1))
        seuil = torch.topk(logits, k).values[-1]
        logits = logits.masked_fill(logits < seuil, float("-inf"))
    if top_p < 1.0:
        tries, idx = torch.sort(logits, descending=True)
        probs = F.softmax(tries, dim=-1)
        cumul = torch.cumsum(probs, dim=-1)
        retirer = (cumul - probs) >= top_p            # on garde le plus petit ensemble de masse >= top_p
        tries = tries.masked_fill(retirer, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, idx, tries)   # ordre initial
    return logits


def echantillonner(logits, temperature=1.0, top_k=0, top_p=1.0):
    probs = F.softmax(filtrer_logits(logits, temperature, top_k, top_p), dim=-1)
    return torch.multinomial(probs, 1).item()


def entropie(p):
    p = p[p > 0]
    return -(p * p.log()).sum().item()


if __name__ == "__main__":
    torch.manual_seed(0)
    # --- Distribution jouet « Dans le salon, le petit ... » (valeurs à comparer à celles du cours :
    #     remplacer les logits ci-dessous par ceux du cours s'ils diffèrent)
    mots = ["chat", "chien", "garçon", "enfant", "robot", "ballon", "chaton", "soleil"]
    logits = torch.tensor([2.5, 1.8, 1.4, 1.0, 0.2, 0.0, -0.5, -1.5])
    p = F.softmax(logits, -1)
    print("p initiale :", {m: round(v, 3) for m, v in zip(mots, p.tolist())}, "| entropie =", round(entropie(p), 3))
    for T, k, tp in [(1.0, 0, 1.0), (0.5, 0, 1.0), (1.0, 3, 1.0), (1.0, 0, 0.8)]:
        f = F.softmax(filtrer_logits(logits, T, k, tp), -1)
        print(f"T={T} top_k={k} top_p={tp} | p(chat)={f[0]:.3f} | gardés={(f > 0).sum().item()} | entropie={entropie(f):.3f}")

    # --- 10.2 : vérification empirique (5000 tirages, top-p = 0.8)
    N = 5000
    tirages = torch.tensor([echantillonner(logits, 1.0, 0, 0.8) for _ in range(N)])
    freq = torch.bincount(tirages, minlength=len(mots)).float() / N
    theo = F.softmax(filtrer_logits(logits, 1.0, 0, 0.8), -1)
    print("\nFréquences empiriques :", [round(v, 3) for v in freq.tolist()])
    print("Probabilités théoriques:", [round(v, 3) for v in theo.tolist()])

    # --- 10.3 : GPT-2 (téléchargement ~500 Mo au premier lancement)
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained("gpt2")
    gpt = AutoModelForCausalLM.from_pretrained("gpt2").eval()
    prompt = "The future of artificial intelligence is"

    @torch.no_grad()
    def generer(n_tokens=40, **kw):
        ids = tok(prompt, return_tensors="pt").input_ids
        for _ in range(n_tokens):
            lg = gpt(ids).logits[0, -1]
            nxt = echantillonner(lg, **kw)
            ids = torch.cat([ids, torch.tensor([[nxt]])], dim=1)
        return tok.decode(ids[0])

    configs = {"T -> 0 (glouton)": dict(temperature=1e-8),
               "T=0.7, top-k=50": dict(temperature=0.7, top_k=50),
               "T=1.0, top-p=0.9": dict(temperature=1.0, top_p=0.9),
               "T=1.8": dict(temperature=1.8)}
    for nom, kw in configs.items():
        print(f"\n=== {nom} ===")
        for s in range(2):                               # 2 tirages pour juger la diversité
            torch.manual_seed(s)
            print(f"[{s}]", generer(**kw).replace("\n", " "))
