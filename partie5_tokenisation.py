"""Partie 5.A – Tokenisation : BPE codé à la main + tokenizers Hugging Face."""
from collections import Counter


# ------------------------------------------------------------------ 1) BPE à la main
def paires(corpus):
    """corpus : dict {tuple de symboles: fréquence}. Renvoie un Counter des paires adjacentes."""
    c = Counter()
    for mot, freq in corpus.items():
        for a, b in zip(mot, mot[1:]):
            c[(a, b)] += freq
    return c

def fusionner(corpus, paire):
    """Remplace chaque occurrence de la paire (a, b) par le symbole a+b."""
    a, b = paire
    nouveau = {}
    for mot, freq in corpus.items():
        res, i = [], 0
        while i < len(mot):
            if i < len(mot) - 1 and mot[i] == a and mot[i + 1] == b:
                res.append(a + b); i += 2
            else:
                res.append(mot[i]); i += 1
        nouveau[tuple(res)] = nouveau.get(tuple(res), 0) + freq
    return nouveau

def apprendre_bpe(texte, n_fusions):
    corpus = Counter(tuple(m) + ("</w>",) for m in texte.split())
    fusions = []
    for k in range(n_fusions):
        p = paires(corpus)
        meilleure = max(p, key=p.get)
        corpus = fusionner(corpus, meilleure)
        fusions.append(meilleure)
    return fusions, corpus


def tokeniser(mot, fusions):
    symb = list(mot) + ["</w>"]
    for paire in fusions:
        symb = list(fusionner({tuple(symb): 1}, paire))[0]
    return list(symb)


texte = "low low low low low lower lower newest newest newest newest newest newest widest widest widest"
fusions, corpus = apprendre_bpe(texte, 10)
print("Corpus final :", list(corpus))
for m in ["lowest", "newer", "wider"]:
    print(f"{m:8s} ->", tokeniser(m, fusions))

# ------------------------------------------------------------------ 2) Tokenizers réels (Hugging Face)
try:
    from transformers import AutoTokenizer
    phrases = {"fr": "Les modèles de langue génèrent du texte token par token.",
               "en": "Language models generate text token by token.",
               "ar": "تولد النماذج اللغوية النص رمزا برمز."}
    for nom in ["gpt2", "bert-base-multilingual-cased"]:
        tok = AutoTokenizer.from_pretrained(nom)
        print(f"\n=== {nom} (|V| = {tok.vocab_size}) ===")
        for langue, p in phrases.items():
            ids = tok(p)["input_ids"]
            print(f"[{langue}] {len(ids):3d} tokens :", tok.convert_ids_to_tokens(ids)[:12], "...")
except Exception as e:                       # pas d'Internet / transformers absent
    print("\n(Partie Hugging Face ignorée :", type(e).__name__, ")")
