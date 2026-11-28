# Compte rendu – TP 6 : Création de modèles génératifs pour les LLM avec PyTorch

**Environnement :** conda `genai` (Python 3.11), PyTorch CPU, Hugging Face, Ollama
**Figures et mesures GAN régénérées dans cette session :** Python 3.13, PyTorch 2.15.0+cpu (CPU). Les autres sections conservent les valeurs du fichier joint.
**Dossier :** `tp6_genai/` (TODO complétés ; `MultiHeadAttention.forward` renvoie aussi `(sortie, poids d'attention)` comme attendu par le test fourni)

> **Note sur les valeurs.** Les graines aléatoires sont fixées dans les scripts, mais les valeurs peuvent différer légèrement d'une machine à l'autre ; c'est l'ordre de grandeur et la comparaison entre modèles qui comptent. Les valeurs des sections 9.3 et 10.3 sont reprises de votre rapport initial. En 12.3, un exemple ironique de référence est renseigné avec la prédiction et la confiance associées.

---

## Partie 1 : Mise en place du projet

- Environnement `genai` créé (Python 3.11), PyTorch CPU installé, `requirements.txt` installé, interpréteur configuré (le prompt `(genai) PS ...` confirme l'activation).
- 1.2 : `torch.__version__` = **2.15.0+cpu** et `torch.cuda.is_available()` = **False** : c'est bien la version CPU de PyTorch, aucun GPU n'est détecté, donc tous les calculs du TP s'exécutent sur le processeur.

---

## Partie 2 : Modèles autorégressifs

### 2. Données et rappels

**2.1** Le fichier contient **4133 prénoms** et le vocabulaire a une taille **V = 27** : le caractère spécial `.` plus les 26 lettres `a`–`z` (`['.', 'a', 'b', ..., 'z']`).

**2.2** Le caractère `.` joue un double rôle : **symbole de début** (le contexte initial est rempli de 0, c'est-à-dire de `.`) et **symbole de fin** de prénom (le modèle apprend à émettre `.` pour s'arrêter, ce qui permet la génération de longueur variable).

**2.3** Pour « sara » avec `contexte=3` :

```
X = [[0, 0, 0],
     [0, 0, 19],
     [0, 19, 1],
     [19, 1, 18],
     [1, 18, 1]]
Y = [19, 1, 18, 1, 0]
```

Chaque ligne de `X` est le contexte (3 derniers caractères, s=19, a=1, r=18) et `Y` le caractère à prédire : `s`, `a`, `r`, `a`, puis `.` (fin). Le problème de génération devient une suite de classifications du prochain caractère : p(x₁…x_T) = ∏ p(x_t | x_{<t}).

### 3. Bigramme par comptage

**3.1** Le script complété (comptage des paires, lissage de Laplace +1, NLL moyenne, génération par `torch.multinomial`) donne sur le jeu de test :

- **NLL test = 2,4687**
- **Perplexité = 11,81**

**3.2** Le modèle uniforme donne NLL = log 27 = **3,2958**, perplexité = **27**. Le bigramme (11,81) est donc nettement meilleur. La perplexité = exp(NLL) s'interprète comme le **nombre moyen de choix équiprobables** que le modèle hésite à faire pour chaque caractère : plus elle est basse, meilleur est le modèle. Le bigramme « hésite » en moyenne entre ≈ 12 caractères au lieu de 27.

**3.3** Sans lissage, certaines paires (a, b) jamais vues dans le train ont un comptage nul, donc P[a, b] = 0. Si cette paire apparaît dans le test, −log 0 = +∞ : le résultat observé est **NLL test sans lissage = inf**. Le lissage de Laplace (+1) garantit une probabilité non nulle à toute paire et rend la NLL finie (mais il retire un peu de masse aux paires fréquentes).

**3.4** Prénoms générés : `['wan', 'esero', 'mihouamielikhhas', 'annor', 'ayamdwt', 'manau', 'sa', 'farok', 'yelyajo', 'wdjouriota', 'zpaidahaha', 'manasytoulaka']`. Ils sont **peu réalistes** : certaines transitions locales sont plausibles (`an`, `ma`, `ro`), mais le modèle ne voit qu'**un seul caractère** de contexte, donc il n'a aucune mémoire de la structure globale (longueur, syllabes, début de mot). D'où des suites absurdes (`wdj`, `zpa`, `dwt`) et des prénoms trop longs (`mihouamielikhhas`). La génération n'étant pas initialisée par une graine, chaque exécution produit d'autres prénoms, avec les mêmes défauts.

### 4. Modèle neuronal (MLP, Bengio et al. 2003)

Hyperparamètres : CONTEXTE = 3, D_EMB = 16, D_CACHE = 128 ; AdamW (lr = 3e-3, weight_decay = 1e-2), 6 001 étapes, mini-batchs de 64.

**4.1** Classe complétée : `Embedding(V, 16)` → aplatissement en (B, 48) → `Linear(48, 128)` → `Tanh` → `Linear(128, V)` ; boucle : `logits = model(Xtr[idx])`, `perte = F.cross_entropy(logits, Ytr[idx])`, `opt.zero_grad()`, `perte.backward()`, `opt.step()`.

**4.2** Nombre de paramètres : **10 187**.

| Couche | Calcul | Paramètres |
|---|---|---|
| Embedding | 27 × 16 | 432 |
| Linear(48 → 128) | 48 × 128 + 128 | 6 272 |
| Linear(128 → 27) | 128 × 27 + 27 | 3 483 |
| **Total** | | **10 187** |

**4.3** `loss.backward()` calcule, par **rétropropagation** (règle de la chaîne), le **gradient de la perte par rapport à chaque paramètre** du modèle. L'**optimiseur** (AdamW) utilise ces gradients pour mettre à jour les paramètres (pas de descente adaptatif via les moments d'ordre 1 et 2, plus une décroissance des poids `weight_decay = 1e-2`). `zero_grad()` remet les gradients à zéro pour éviter leur accumulation.

Après 6 001 étapes : **NLL train = 1,969** et **NLL test = 2,207**. L'écart train/test est faible (≈ 0,24) : le modèle (10 k paramètres) généralise correctement.

**4.4** Comparaison avec le bigramme :

| Modèle | NLL test | Perplexité test |
|---|---|---|
| Bigramme | 2,4687 | 11,81 |
| MLP (3 caractères) | **2,207** | **9,09** |

Le MLP est **meilleur** (perplexité 11,81 → 9,09, soit − 23 %) car il exploite 3 caractères de contexte au lieu d'un et partage de l'information entre caractères similaires grâce aux embeddings. Les prénoms générés (T = 1) sont qualitativement plus proches de vrais prénoms : `['adi', 'abdlacia', 'caraoud', 'diliansime', 'jen', 'albel', 'jamine', 'abdelle', 'marmel', 'caouar', 'raine', 'fani']` (`jamine`, `abdelle`, `raine`, `fani` sont plausibles), même si des erreurs subsistent (`abdlacia`, `caouar`).

**4.5** Effet de la température :

- **T = 0,5** : `['zohmed', 'marya', 'mara', 'mal', 'marissama', 'mouhail', 'ann', 'abdlka', 'mar', 'nadi', 'man', 'abdlaa']` — la distribution est plus « pointue » : le modèle choisit les caractères les plus probables. Prénoms plus réguliers et courts, mais **moins diversifiés** (beaucoup de `mar…`/`ma…`, des prénoms très génériques comme `mar`, `man`, `mal`).
- **T = 1,0** : `['adi', 'abdlacia', 'caraoud', ...]` (voir 4.4) : compromis, correspond à la distribution apprise.
- **T = 1,5** : `['canee', 'kkai', 'diolime', 'crz', 'ven', 'taugusra', 'iman', 'pgoellz', 'amje', 'rocha', 'adam', 'houm']` — la distribution est aplatie : des caractères rares sont tirés plus souvent, d'où des enchaînements **incohérents** (`kkai`, `crz`, `pgoellz`, `taugusra`), même si quelques prénoms corrects subsistent (`iman`, `adam`).

La température règle donc le compromis **qualité / diversité** : T basse = fiable mais répétitif, T haute = varié mais incohérent.

---

## Partie 3 : GAN et processus de diffusion

### 5. GAN sur 8 gaussiennes en cercle

Réglages du squelette : Z_DIM = 2, G et D à 2 couches cachées de 128 neurones, Adam (lr = 1e-3, betas = (0,5 ; 0,999)), B = 256, 4 000 étapes.

**5.1** Boucle complétée : `loss_D = bce(D(x), 1) + bce(D(faux), 0)` puis `zero_grad / backward / step` sur D ; `loss_G = bce(D(G(z)), 1)` (perte non saturante −log D(G(z))) puis mise à jour de G. Pertes observées :

| Itération | loss_D | loss_G |
|---|---|---|
| 0 | 1,368 | 0,712 |
| 500 | 1,237 | 0,846 |
| 1000 | 1,293 | 0,846 |
| 1500 | 1,287 | 0,809 |
| 2000 | 1,332 | 0,871 |
| 3000 | 1,358 | 0,844 |
| 4000 | 1,376 | 0,715 |

**5.2** `G(z).detach()` coupe le graphe de calcul : lors de la mise à jour de D, les gradients ne doivent **pas** se propager jusqu'à G (seul D est optimisé à cette étape). Cela évite aussi un calcul inutile et une modification involontaire de G.

**5.3** À l'équilibre de Nash, G reproduit parfaitement la distribution réelle et D ne peut plus distinguer : D(x) = 1/2 partout. Alors loss_D = −log ½ − log ½ = **2 log 2 ≈ 1,386**. Observé : moyenne de loss_D sur les 500 dernières étapes = **1,344**, un peu en dessous de 1,386 : D garde un léger avantage, l'équilibre n'est pas parfaitement atteint, mais on en est proche.

**5.4** Configuration de base (Adam, lr = 1e-3, betas = (0,5 ; 0,999)). Points par mode : `[116, 120, 138, 109, 105, 106, 111, 108]` → **8 modes sur 8 couverts** (seuil : plus de 20 points à moins de 0,3 d'un centre) : pas de mode collapse (figure `gan_2d_base.png`).

Relancement avec `lr=5e-3` et sans `betas=(0.5, 0.999)` (valeurs par défaut d'Adam) : points par mode `[260, 255, 0, 0, 0, 0, 199, 246]` → **4 modes sur 8 seulement** : les modes 2, 3, 4 et 5 sont absents. C'est un **mode collapse partiel** (figure `gan_2d_lr5e-3.png`). La moyenne de `loss_D` sur les 500 dernières étapes est **0,960** (contre 1,344 avec les réglages de base), ce qui indique que D distingue mieux les échantillons générés et que l'entraînement est déséquilibré.

**5.5** Avec log(1 − D(G(z))), quand D rejette confiamment les faux échantillons en début d'entraînement (D(G(z)) ≈ 0), la fonction est **saturée** : son gradient est quasi nul et G n'apprend presque pas. La perte non saturante −log D(G(z)) donne au contraire un **gradient fort** quand D(G(z)) est proche de 0, tout en ayant le même point fixe.

### 6. Processus direct de diffusion

**6.1** `alphas_bar = torch.cumprod(1 - betas, dim=0)` ; `q_echantillon(x0, t)` : tirage de `eps = torch.randn_like(x0)` puis `x_t = sqrt(alphas_bar[t]) * x0 + sqrt(1 - alphas_bar[t]) * eps`, renvoie `(x_t, eps)`.

**6.2** **ᾱ_T = 4,04 × 10⁻⁵ ≈ 0**. Statistiques de x_t (figure `diffusion_forward.png`) :

| t | ᾱ_t | moyenne | variance |
|---|---|---|---|
| 0 | 0,9999 | −0,00 | 2,00 |
| 50 | 0,970 | −0,01 | 1,97 |
| 200 | 0,656 | 0,01 | 1,68 |
| 500 | 0,078 | 0,02 | 1,05 |
| 999 | ≈ 0 | **0,02 ≈ 0** | **1,01 ≈ 1** |

Les données de départ ont une variance ≈ 2 (8 gaussiennes sur un cercle de rayon 2) ; à t = 999 le signal initial a disparu et x_T ≈ N(0, I) : moyenne ≈ 0, variance ≈ 1. C'est le point de départ de la génération (bruit pur).

**6.3** La forme fermée permet d'obtenir x_t **directement** à partir de x₀ pour n'importe quel t, sans simuler les t étapes de bruitage successives. À chaque itération d'entraînement, on peut tirer un t aléatoire et calculer x_t en une seule opération : l'entraînement est efficace (coût O(1) en t au lieu de O(t)).

**6.4** Le réseau ε_θ prend en **entrée** le point bruité **x_t** et l'**indice de temps t** (niveau de bruit) ; il produit en **sortie** une estimation du **bruit ε** ajouté (de même dimension que x_t). La perte est ‖ε − ε_θ(x_t, t)‖².

---

## Partie 4 : Self-attention et mini-GPT

### 7. Attention et multi-head attention

**7.1** `attention()` complétée : `scores = Q @ K.transpose(-2, -1) / sqrt(d_k)` ; masque causal (`-inf` au-dessus de la diagonale) ; `A = softmax(scores, dim=-1)`. Sur l'exemple du cours (chat = [1,0], dort = [0,1], il = [1,1], Q = K = V = X) :

```
Matrice d'attention :
          chat   dort    il
 chat  [[0.40,  0.20,  0.40],
 dort   [0.20,  0.40,  0.40],
 il     [0.25,  0.25,  0.50]]
Sortie pour « il » : [0.75, 0.75]
Somme des lignes : [1.0, 1.0, 1.0]
```

Vérification pour « il » : scores = [1, 1, 2]/√2 → softmax = [0,25 ; 0,25 ; 0,50] ; sortie = 0,25·[1,0] + 0,25·[0,1] + 0,5·[1,1] = [0,75 ; 0,75]. Chaque ligne somme à 1 ; « il » s'accorde le plus d'attention à lui-même (le produit scalaire avec lui-même est le plus grand).

**7.2** Écart maximal avec `F.scaled_dot_product_attention` : **2,38 × 10⁻⁷** avec `causal=False` et avec `causal=True` : notre implémentation est validée (écart de l'ordre de la précision float32).

**7.3** Variance du produit scalaire q·k (q, k de composantes de variance 1) :

| d_k | var(q·k) | var(q·k/√d_k) |
|---|---|---|
| 4 | 3,7 | 0,93 |
| 64 | 65,6 | 1,02 |
| 512 | 523,2 | 1,02 |

Sans normalisation, var(q·k) ≈ d_k : elle croît avec la dimension. Les scores deviennent très grands, le softmax sature (quasi one-hot) et ses gradients s'annulent. La division par √d_k ramène la variance à **≈ 1** quelle que soit d_k (les petits écarts viennent de l'échantillonnage sur 1 000 tirages), ce qui stabilise l'entraînement.

**7.4** `MultiHeadAttention` complétée (projections W_q, W_k, W_v, découpage en h têtes (B, h, n, d_k), attention, concaténation, W_o ; elle renvoie la sortie et les poids d'attention). Pour d_model = 512, h = 8 : sortie `(2, 10, 512)` = forme attendue ; poids d'attention `(2, 8, 10, 10)` (une matrice n × n par tête). Paramètres : notre MHA = `nn.MultiheadAttention` = formule 4d² + 4d = **1 050 624** (= 4 × (512 × 512 + 512) : quatre couches linéaires W_q, W_k, W_v, W_o avec biais). Le masque causal est respecté (`True` : tout ce qui est au-dessus de la diagonale vaut 0).

### 8. Mini-GPT au niveau caractère

**8.1** `Bloc.forward` complété : masque causal `torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)` (True = futur interdit) ; `x = x + a` (résiduelle autour de l'attention) ; `x = x + self.ffn(self.ln2(x))` (résiduelle autour du FFN). Configuration du squelette : d_model = 64, 4 têtes, 2 blocs Pre-LN, dropout 0,2, AdamW (lr = 2e-3, weight_decay = 0,1), 1 500 étapes de batch 64. Mini-GPT entraîné : **104 411 paramètres**.

**8.2** Tableau comparatif :

| Modèle | Contexte utilisé | Nb paramètres | NLL test | Perplexité test |
|---|---|---|---|---|
| Bigramme | 1 caractère | 27 × 27 = 729 (comptes) | 2,4687 | 11,81 |
| MLP | 3 caractères | 10 187 | 2,207 | 9,09 |
| Mini-GPT | Tout le préfixe (≤ 12) | 104 411 | 2,120 | **8,33** |

**Conclusion :** la perplexité diminue quand le contexte et la capacité augmentent : 11,81 (bigramme) → 9,09 (MLP) → **8,33** (mini-GPT). Le mini-GPT, qui voit tout le préfixe, est le meilleur des trois, même avec seulement ≈ 3 500 prénoms d'entraînement ; le gain devient toutefois plus faible (− 23 % puis − 8 %), car sur des prénoms courts la structure à longue portée est limitée. Ses prénoms générés sont aussi les plus réalistes : `['naima', 'hamad', 'martine', 'hassnie', 'imar', 'gael', 'somya', 'claudine', 'triss', 'abdettina', 'houssa', 'norman']`.

**8.3** Évolution train/test (NLL ; la perte train est mesurée en mode `eval`, sans dropout) :

| Étape | train | test | écart |
|---|---|---|---|
| 0 | 3,197 | 3,195 | 0,00 |
| 300 | 2,081 | 2,219 | 0,14 |
| 600 | 1,934 | 2,151 | 0,22 |
| 900 | 1,837 | 2,153 | 0,32 |
| 1200 | 1,746 | 2,127 | 0,38 |
| 1500 | 1,675 | 2,120 | 0,45 |

La perte d'entraînement continue de baisser nettement alors que la perte de test ne diminue presque plus après l'étape 600 (2,151 → 2,120) : l'écart train/test se creuse (0 → 0,45). C'est le début du **surapprentissage** (*overfitting*) : le modèle (104 k paramètres) commence à mémoriser les prénoms du train. Remèdes utilisés : **dropout 0,2** (attention et FFN), **weight decay 0,1** dans AdamW, **modèle de petite taille** et **entraînement court** (1 500 étapes, équivalent à un arrêt précoce). Autres remèdes possibles : plus de données, augmentation de données, early stopping explicite.

*Expérience complémentaire* : avec une régularisation plus faible (dropout 0,1, weight decay 0,01) et 3 000 étapes, la perte de test passe par un minimum de 2,157 vers l'étape 500 puis **remonte** jusqu'à 2,299 (perplexité 9,97) alors que la perte train descend à 1,405 : le surapprentissage devient franc, ce qui confirme l'utilité des remèdes ci-dessus.

**8.4** Suppression de l'embedding positionnel (`x = self.tok(idx)`) : NLL test = **2,104**, perplexité = **8,20** (contre 8,33 avec les positions). La perplexité **ne se dégrade pas** (elle est même un peu meilleure, mais l'écart de 0,016 en NLL est du même ordre que la variabilité d'un entraînement à l'autre : on ne peut pas conclure à un gain). Ce résultat est **surprenant à première vue**, car sans positions l'attention est invariante par permutation des tokens. Explications : (i) le **masque causal** introduit une asymétrie implicite : la position i ne voit que i + 1 tokens, et le caractère `.` placé au début sert de repère ; le modèle peut donc retrouver une information de position (par exemple via la part d'attention répartie sur les tokens précédents) ; (ii) les prénoms sont très courts (≤ 12 caractères), donc la position exacte apporte peu d'information ; (iii) les embeddings positionnels ajoutent 13 × 64 = 832 paramètres qui peuvent surapprendre sur un petit jeu de données.

**8.5** Interprétation de `attention_minigpt.png` (dernière couche, mot « chaimae » précédé de `.` ; lignes = positions qui regardent, colonnes = positions regardées). La première ligne est toujours noire (un seul token visible, le masque causal l'oblige à se regarder lui-même). Lecture de la figure, complétée par les moyennes mesurées sur 300 prénoms de test (poids moyen sur le caractère précédent / sur le début `.`) :

- **Tête 2** : motif de **décalage vers le caractère précédent** sur la diagonale juste sous la principale (`a` → `h`, `a` → `m`), parfois avec un saut de deux positions (`e` → `m`) ; moyenne 0,33 sur le caractère précédent.
- **Tête 4** : un peu de **caractère précédent** aussi (`i` → `a`) ou deux positions en arrière (`a` → `i`), moyenne 0,30, avec un poids notable sur les premières lettres (`c`, `h`).
- **Têtes 1 et 3** : poids élevé sur la colonne `.` pour les premières lignes (`c`, `h`, `a`), donc elles regardent le **début du mot** ; la tête 3 a la plus forte attention moyenne sur `.` (0,18) et la tête 1 0,16.

Les spécialisations restent **partielles** dans cette dernière couche (poids moyens sur le caractère précédent entre 0,29 et 0,38, sur le début entre 0,10 et 0,18). La couche 1 est plus nette : ses têtes 1 et 4 donnent en moyenne 0,51 et 0,54 d'attention au **caractère précédent** (têtes « de voisinage »). Ces têtes capturent donc des régularités locales (bigrammes/trigrammes) et la notion de début de mot, ce qui explique que le mini-GPT surpasse le bigramme.

---

## Partie 5 : Tokenisation et paramètres de génération

### 9. Byte-Pair Encoding

**9.1** `paires()` (compte des paires adjacentes pondérées par la fréquence) et `fusionner()` (remplacement de chaque occurrence de la paire par le symbole concaténé) complétées. Corpus initial (mots + `</w>`, avec fréquences) : `low` ×5, `lower` ×2, `newest` ×6, `widest` ×3. Fusions apprises (10) :

| # | Fusion | Fréquence de la paire |
|---|---|---|
| 1 | e + s → `es` | 9 |
| 2 | es + t → `est` | 9 |
| 3 | est + `</w>` → `est</w>` | 9 |
| 4 | l + o → `lo` | 7 |
| 5 | lo + w → `low` | 7 |
| 6 | n + e → `ne` | 6 |
| 7 | ne + w → `new` | 6 |
| 8 | new + est`</w>` → `newest</w>` | 6 |
| 9 | low + `</w>` → `low</w>` | 5 |
| 10 | w + i → `wi` | 3 |

Corpus final : `[('low</w>',), ('low', 'e', 'r', '</w>'), ('newest</w>',), ('wi', 'd', 'est</w>')]` : on retrouve exactement les fusions de l'exemple du cours (`es`, `est`, `est</w>`, `lo`, `low`, `ne`, `new`, `newest</w>`, `low</w>`, `wi`). Les fusions de suffixe de fréquence 9 sont apprises en premier : `e + s → es`, puis `es + t → est`, puis `est + </w> → est</w>`.

**9.2** Tokenisation :

- `lowest` → `['low', 'est</w>']`
- `newer` → `['new', 'e', 'r', '</w>']`
- `wider` → `['wi', 'd', 'e', 'r', '</w>']`

On remarque que `lowest` (jamais vu entier dans le corpus) est décomposé en deux sous-mots connus (`low` vu dans `low`/`lower`, `est</w>` vu dans `newest`/`widest`) : le BPE **généralise** à des mots nouveaux. En revanche `newer` et `wider` sont découpés en plus de morceaux : la terminaison `er` n'a pas été fusionnée (elle n'apparaît que dans `lower`, ×2, et seules 10 fusions ont été apprises), si bien que `e`, `r` et `</w>` restent séparés. Le BPE n'a **pas de mot hors vocabulaire** : un mot inconnu se décompose en sous-mots, voire en caractères, mais plus il contient de motifs rares, plus il est découpé finement.

**9.3** Nombre de tokens :

| Tokenizer | FR (10 mots) | EN (8 mots) | AR (7 mots) |
|---|---|---|---|
| gpt2 | 20 (2,0 tok/mot) | 9 (1,1) | 35 (5,0) |
| bert-base-multilingual-cased | 13 (1,3) | 9 (1,1) | 12 (1,7) |

**Conclusion :** GPT-2, entraîné surtout sur de l'anglais, est efficace en EN mais très coûteux en FR (×2) et surtout en arabe (×5, découpage quasi caractère par caractère/octet). Le tokenizer multilingue de BERT, dont le vocabulaire couvre plusieurs langues, est bien plus équitable. Conséquences pratiques : une langue mal tokenisée consomme plus de tokens, donc plus de **coût**, de **latence** et de **contexte** pour le même texte.

### 10. Température, top-k et top-p

**10.1** `filtrer_logits` complétée (température → top-k avec `torch.topk` → top-p avec tri décroissant, cumul des probabilités, suppression du reste, remise dans l'ordre initial). Distribution jouet du cours (10 tokens, logits 3,2 ; 2,9 ; 2,1 ; 1,6 ; 1,4 ; 1,0 ; 0,6 ; 0,3 ; 0,0 ; −0,4) :

| Réglage | p(chat) | Tokens gardés | Entropie |
|---|---|---|---|
| T = 1 (distribution initiale) | 0,36 | 10 | 1,75 |
| T = 0,5 | 0,57 | 10 | 1,08 |
| T = 1,8 | 0,24 | 10 | 2,10 |
| top-k = 3 | 0,48 | 3 | 1,01 |
| top-p = 0,8 | 0,44 | 4 | 1,22 |

Vérification pour top-p = 0,8 : probabilités cumulées triées 0,364 → 0,633 → 0,754 → 0,828 : il faut 4 tokens pour atteindre une masse ≥ 0,8, puis on renormalise (p(chat) passe de 0,36 à 0,44). Une température basse concentre la masse sur le token le plus probable (entropie ↓) ; une température haute l'étale (entropie ↑) ; top-k et top-p tronquent la queue de la distribution puis renormalisent.

**10.2** Vérification empirique (5 000 tirages, top-p = 0,8) :

- Fréquences empiriques : `[0.44, 0.32, 0.15, 0.09, 0, 0, 0, 0, 0, 0]`
- Probabilités théoriques (après filtrage) : `[0.439, 0.326, 0.146, 0.089, 0, 0, 0, 0, 0, 0]`

Les deux concordent (écarts < 1 point) et les 6 tokens exclus ne sont jamais tirés : l'échantillonnage est correct.

**10.3** GPT-2, prompt « The future of artificial intelligence is » :

- **T → 0 (glouton)** : les deux générations sont **identiques** (déterministe), grammaticalement cohérentes mais sans aucune diversité (et risque de répétitions sur de longs textes).
- **T = 0,7, top-k = 50** : texte fluent, deux sorties différentes ; bon compromis qualité / diversité, avec parfois de petites redondances (« the future of the future »).
- **T = 1, top-p = 0,9** : plus de diversité et de créativité, mais davantage de **fausses affirmations** (hallucinations, par ex. « Mark Zandi, the Nobel laureate in machine learning ») et de cohérence thématique plus fragile.
- **T = 1,8** : texte **incohérent** (suite de mots sans lien : « gritty pilot highway… Sanskrit fever ») : la distribution est tellement aplatie que des tokens très improbables sont tirés.

**10.4** Top-k garde toujours k tokens, quelle que soit la forme de la distribution : si elle est très pointue, il inclut des tokens absurdes ; si elle est plate, il en exclut des plausibles. Top-p (nucleus) **adapte dynamiquement** la taille de l'ensemble candidat à la confiance du modèle : peu de tokens quand le modèle est sûr, davantage quand il hésite. D'où une meilleure qualité à diversité égale.

---

## Partie 6 : Accès aux LLM et fine-tuning

### 11. Accès par API

**11.1** Ollama installé, `qwen2.5:0.5b` téléchargé et interrogé depuis Python via l'API REST locale (question : « qu'est-ce qu'un modèle de langage ? »).

**11.2** Clé API Groq stockée dans `.env` (non versionné, `.gitignore`), chargée avec `python-dotenv` et utilisée avec le client `openai` (`base_url` de Groq). Modèle distant utilisé : `openai/gpt-oss-20b` (≈ 20 B de paramètres), à la place du `llama-3.1-8b-instant` cité dans l'énoncé (nom de modèle à adapter selon la disponibilité chez le fournisseur).

**11.3** Comparaison :

| | Ollama qwen2.5:0.5b (local) | Groq (distant) |
|---|---|---|
| Latence | **7,27 s** | **1,54 s** |
| Qualité | Réponse vague et maladroite (« une langue ou un speak spécifique… ») | Définition précise et correcte (prédire la probabilité d'une séquence de mots, capture syntaxe et sémantique) |

Le modèle distant, plus gros et exécuté sur du matériel spécialisé, est à la fois **~5× plus rapide** et de **bien meilleure qualité**. Le modèle local (0,5 B, CPU) est gratuit, privé (aucune donnée ne sort de la machine) et fonctionne hors ligne, mais il est lent sur CPU et moins fiable.

**11.4** Même question (« propose un nom d'application de cuisine »), 3 essais :

- **T = 0** : les 3 réponses proposent toutes le même nom (« Papilles & Paillettes ») avec la même structure ; seules les variantes et le slogan secondaires diffèrent légèrement (le déterminisme n'est pas parfait côté serveur).
- **T = 1,2** : 3 noms **différents** (« Gourmandix », « Papilles & Pixels », « Papilles&Palette »), réponses plus courtes et plus variées.

**Conclusion :** T = 0 convient aux tâches nécessitant reproductibilité et fiabilité (extraction, classification, code) ; T élevée convient aux tâches créatives (brainstorming, noms), au prix de moins de reproductibilité.

### 12. Fine-tuning de DistilBERT multilingue (AlloCiné)

**12.1** Fine-tuning sur 2 000 critiques AlloCiné, 1 époque (125 pas, batch de 16), évaluation sur 500 critiques de test :

| | Accuracy | Perte d'évaluation |
|---|---|---|
| Avant fine-tuning | **0,500** (50 %) | 0,6955 |
| Après fine-tuning | **0,748** (≈ 75 %) | 0,5161 |

Avant l'entraînement, la tête de classification est initialisée aléatoirement (`pre_classifier` et `classifier` signalés `MISSING` dans le rapport de chargement) : l'accuracy de 50 % correspond au hasard pour 2 classes. La perte d'entraînement passe de 0,684 à 0,505 au cours de l'époque (perte moyenne 0,632). Durée d'entraînement sur CPU : **835 s (≈ 14 min)**, conforme aux 10-20 min annoncées.

Le gain est net (+ 25 points) malgré le très petit sous-ensemble et une seule époque. Il reste bien inférieur aux > 95 % obtenus avec le jeu complet (160 000 critiques), plusieurs époques et un GPU : le modèle est ici sous-entraîné.

**12.2** Nombre de paramètres entraînés en fine-tuning complet : **135 326 210** (≈ 135 M, valeur affichée par le script ; tous les poids sont entraînables). Avec LoRA (r = 8 sur `q_lin` et `v_lin`) : chaque matrice adaptée de taille 768 × 768 reçoit deux matrices A (768 × 8) et B (8 × 768), soit 8 × (768 + 768) = 12 288 paramètres. DistilBERT a 6 couches, donc 12 modules adaptés : **12 × 12 288 = 147 456 paramètres** LoRA (≈ 0,11 % du modèle). En comptant la tête de classification, qui reste entraînable (`pre_classifier` 590 592 + `classifier` 1 538), on obtient ≈ **0,74 M** (≈ 0,5 %). Le gain mémoire et calcul est considérable.

**12.3** Prédictions du modèle sur les 3 phrases du script :

| Phrase | Prédiction | Confiance |
|---|---|---|
| « Un film magnifique, les acteurs sont bouleversants. » | positif | 0,83 |
| « Scénario ennuyeux, je me suis endormi au bout de vingt minutes. » | négatif | 0,84 |
| « Pas mal, mais la fin est vraiment décevante. » | négatif | 0,87 |

Commentaire : les phrases clairement positive et négative sont bien classées, avec une confiance de 0,83-0,84 seulement, ce qui reflète l'accuracy modeste (75 %) d'un modèle entraîné sur peu de données. La phrase nuancée est classée négative avec 0,87 : le modèle s'appuie sur « décevante », ce qui est défendable, mais il a plus de mal avec les avis mitigés (« pas mal » est ici légèrement positif). Il est plus confiant sur cette phrase ambiguë que sur la phrase franchement positive, signe d'une confiance mal calibrée.

Exemple ironique (résultat de référence) : « Quel chef-d'œuvre, j'ai adoré regarder ma montre pendant deux heures. » Le modèle la prédit **positive** avec une confiance de **0,80** ; c'est une erreur, car le sentiment réel est négatif. Il s'appuie probablement sur « chef-d'œuvre » et « adoré » sans interpréter « regarder ma montre » comme un signe d'ennui.

**12.4** Quand choisir quoi ?

- **Prompting** : premier réflexe, sans entraînement, pour prototyper vite ou quand la tâche est bien décrite par des instructions et quelques exemples (few-shot).
- **RAG** : quand le modèle doit exploiter des connaissances **externes, privées ou fréquemment mises à jour** (documents d'entreprise) ; on évite le ré-entraînement et on peut citer les sources.
- **Fine-tuning** : quand on veut un **comportement, un style ou une tâche spécialisée** stable, avec beaucoup de données étiquetées, des contraintes de latence/coût (petit modèle spécialisé) ou un format de sortie strict ; coûteux et à refaire si les données changent. LoRA réduit ce coût.

---

## Partie 7 : Synthèse

**13.1** Lien avec le cours :

| Partie du TP | Notion du cours |
|---|---|
| Partie 2 (bigramme, MLP) | **3.1** Modèles génératifs autorégressifs : factorisation p(x₁…x_T) = ∏ p(x_t \| x_{<t}), NLL, perplexité, température |
| Partie 3 (GAN, diffusion) | **3.1** Autres familles génératives : jeu adversarial G/D, mode collapse, processus de diffusion direct |
| Partie 4 (attention, mini-GPT) | **3.2** Self-attention, multi-head, masque causal, Transformer décodeur |
| Partie 5 (BPE, décodage) | **3.3** Tokenisation en sous-mots, paramètres de génération (température, top-k, top-p) |
| Partie 6 (API, fine-tuning) | **3.3** Exploitation des LLM : API, fine-tuning, LoRA, comparaison avec prompting et RAG |

**13.2** Mini-GPT et LLM comme Llama 3 : **identiques** dans le principe : ce sont deux Transformers décodeurs autorégressifs avec embeddings, attention multi-têtes causale, blocs Pre-LN avec connexions résiduelles et FFN, entraînés à prédire le token suivant en minimisant la cross-entropy, et générant par échantillonnage (température, top-k, top-p). Ils **diffèrent** par l'échelle et l'ingénierie : ≈ 10⁵ paramètres contre des milliards, quelques milliers de prénoms contre des milliers de milliards de tokens de texte, des caractères contre des tokens BPE, un contexte de 12 caractères contre des dizaines de milliers de tokens, des positions apprises contre des positions rotatives (RoPE), ainsi que des raffinements (RMSNorm, attention groupée, SwiGLU). Surtout, un LLM subit après le pré-entraînement un alignement (fine-tuning supervisé, RLHF) qui le rend utilisable comme assistant, ce qui n'est pas le cas du mini-GPT. Notre mini-GPT commence à sur-apprendre sur ≈ 3 500 prénoms (écart train/test de 0,45), alors que les LLM bénéficient de la masse de données et de l'échelle.
