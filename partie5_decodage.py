"""Partie 5.B – Paramètres de génération : temperature, top-k, top-p (codés à la main) + GPT-2."""
import torch
import torch.nn.functional as F


def filtrer_logits(logits, temperature=1.0, top_k=0, top_p=1.0):
    """Ordre : temperature -> top-k -> top-p. Les tokens exclus reçoivent -inf."""
    logits = logits / max(temperature, 1e-8)
    if top_k > 0:
        k = min(top_k, logits.size(-1))
        seuil = torch.topk(logits, k).values[-1]
        logits = logits.masked_fill(logits < seuil, float("-inf"))
    if top_p < 1.0:
        tries, idx = torch.sort(logits, descending=True)
        probs = F.softmax(tries, dim=-1)
        cumul = torch.cumsum(probs, dim=-1)
        retirer = (cumul - probs) >= top_p            # plus petit ensemble de masse >= top_p
        tries = tries.masked_fill(retirer, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, idx, tries)   # ordre initial
    return logits


def echantillonner(logits, **kw):
    p = F.softmax(filtrer_logits(logits, **kw), -1)
    return torch.multinomial(p, 1).item(), p


# 1) Démonstration sur la distribution jouet du cours
vocab = ["chat", "chien", "oiseau", "matin", "jardin", "livre", "nuage", "piano", "camion", "zèbre"]
z = torch.tensor([3.2, 2.9, 2.1, 1.6, 1.4, 1.0, 0.6, 0.3, 0.0, -0.4])
for kw in [dict(temperature=0.5), dict(temperature=1.0), dict(temperature=1.8), dict(top_k=3), dict(top_p=0.8)]:
    p = F.softmax(filtrer_logits(z, **kw), -1)
    H = -(p[p > 0] * p[p > 0].log()).sum()
    gardes = [v for v, pi in zip(vocab, p) if pi > 0]
    print(f"{str(kw):22s} -> {len(gardes):2d} tokens, p(chat) = {p[0]:.2f}, entropie = {H:.2f}")

# Vérification : fréquences empiriques ~ probabilités théoriques
torch.manual_seed(0)
tirages = torch.tensor([echantillonner(z, top_p=0.8)[0] for _ in range(5000)])
print("Fréquences empiriques top-p=0.8 :", (torch.bincount(tirages, minlength=10) / 5000).round(decimals=2).tolist())

# 2) Application à GPT-2 (nécessite Internet au premier lancement, ~500 Mo)
try:
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained("gpt2")
    model = AutoModelForCausalLM.from_pretrained("gpt2").eval()
    prompt = "Artificial intelligence will"

    @torch.no_grad()
    def generer(prompt, n=30, **kw):
        ids = tok(prompt, return_tensors="pt")["input_ids"]
        for _ in range(n):
            logits = model(ids).logits[0, -1]
            i, _ = echantillonner(logits, **kw)
            ids = torch.cat([ids, torch.tensor([[i]])], 1)
        return tok.decode(ids[0])

    torch.manual_seed(42)
    for kw in [dict(temperature=1e-6), dict(temperature=0.7, top_k=50), dict(temperature=1.0, top_p=0.9), dict(temperature=1.8)]:
        print(f"\n{kw}\n  ->", generer(prompt, **kw).replace("\n", " "))

    # Comparaison avec la méthode intégrée generate()
    x = tok(prompt, return_tensors="pt")
    out = model.generate(**x, do_sample=True, temperature=0.7, top_k=50, top_p=0.95,
                         max_new_tokens=30, pad_token_id=tok.eos_token_id)
    print("\ngenerate() ->", tok.decode(out[0], skip_special_tokens=True))
except Exception as e:
    print("\n(Partie GPT-2 ignorée :", type(e).__name__, ")")
