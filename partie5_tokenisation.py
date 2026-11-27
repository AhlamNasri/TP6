"""Partie 5.A – Byte-Pair Encoding à la main + comparaison de tokenizers réels."""
from collections import Counter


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
    """Applique les fusions apprises, dans l'ordre, à un mot nouveau."""
    corpus = {tuple(mot) + ("</w>",): 1}
    for f in fusions:
        corpus = fusionner(corpus, f)
    return list(next(iter(corpus)))


if __name__ == "__main__":
    texte = "low lower newest widest"
    fusions, corpus = apprendre_bpe(texte, 10)
    print("Fusions apprises :")
    for i, f in enumerate(fusions, 1):
        print(f"  {i:2d}. {f[0]} + {f[1]}")
    print("Corpus final :", list(corpus))
    for mot in ("lowest", "newer", "wider"):                     # Q9.2
        print(f"{mot:8s} ->", tokeniser(mot, fusions))

    # Q9.3 : tokenizers réels (nécessite transformers + connexion internet)
    from transformers import AutoTokenizer
    phrases = {
        "FR": "Les modèles de langage génèrent du texte mot après mot.",
        "EN": "Language models generate text one word after another.",
        "AR": "نماذج اللغة تولد النص كلمة بعد كلمة.",
    }
    print("\nNombre de tokens :")
    for nom in ("gpt2", "bert-base-multilingual-cased"):
        tok = AutoTokenizer.from_pretrained(nom)
        for langue, ph in phrases.items():
            ids = tok.encode(ph, add_special_tokens=False)
            print(f"{nom:30s} {langue} : {len(ids):3d} tokens | {len(ph.split())} mots")
