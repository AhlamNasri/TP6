# Compte rendu – TP 6 : Création de modèles génératifs pour les LLM avec PyTorch

**Module :** CI GI – Intelligence artificielle générative et modèles de langues
**Environnement :** conda `genai` (Python 3.11), PyTorch CPU, Hugging Face, Ollama
**Dossier :** `tp6_genai/`

> Les passages marqués **[À COMPLÉTER]** correspondent à des résultats absents de la sortie console fournie (à relancer ou à observer vous-même avant le rendu).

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

**3.1** Résultats sur le jeu de test :

- **NLL test = 2,4687**
- **Perplexité = 11,81**

**3.2** Le modèle uniforme donne NLL = log 27 = **3,2958**, perplexité = **27**. Le bigramme (11,81) est donc nettement meilleur. La perplexité = exp(NLL) s'interprète comme le **nombre moyen de choix équiprobables** que le modèle hésite à faire pour chaque caractère : plus elle est basse, meilleur est le modèle. Le bigramme « hésite » en moyenne entre ≈ 12 caractères au lieu de 27.

**3.3** Sans lissage, certaines paires (a, b) jamais vues dans le train ont un comptage nul, donc P[a, b] = 0. Si cette paire apparaît dans le test, −log 0 = +∞ : le résultat observé est **NLL test sans lissage = inf**. Le lissage de Laplace (+1) garantit une probabilité non nulle à toute paire et rend la NLL finie (mais il retire un peu de masse aux paires fréquentes).

**3.4** Prénoms générés : `['wan', 'esero', 'mihouamielikhhas', 'annor', 'ayamdwt', 'manau', 'sa', 'farok', 'yelyajo', 'wdjouriota', 'zpaidahaha', 'manasytoulaka']`. Ils sont **peu réalistes** : certaines transitions locales sont plausibles (`an`, `ma`, `ro`), mais le modèle ne voit qu'**un seul caractère** de contexte, donc il n'a aucune mémoire de la structure globale (longueur, syllabes, début de mot). D'où des suites absurdes (`wdj`, `zpa`, `dwt`) et des prénoms trop longs (`mihouamielikhhas`).

### 4. Modèle neuronal (MLP, Bengio et al. 2003)

Hyperparamètres : CONTEXTE = 3, D_EMB = 16, D_CACHE = 128.

**4.1** Classe complétée : `Embedding(V, 16)` → aplatissement en (B, 48) → `Linear(48, 128)` → `Tanh` → `Linear(128, V)` ; boucle : `logits = model(Xtr[idx])`, `loss = F.cross_entropy(logits, Ytr[idx])`, `opt.zero_grad()`, `loss.backward()`, `opt.step()`.

**4.2** Nombre de paramètres : **10 187**.

| Couche | Calcul | Paramètres |
|---|---|---|
| Embedding | 27 × 16 | 432 |
| Linear(48 → 128) | 48 × 128 + 128 | 6 272 |
| Linear(128 → 27) | 128 × 27 + 27 | 3 483 |
| **Total** | | **10 187** |

**4.3** `loss.backward()` calcule, par **rétropropagation** (règle de la chaîne), le **gradient de la perte par rapport à chaque paramètre** du modèle. L'**optimiseur** (AdamW) utilise ces gradients pour mettre à jour les paramètres (pas de descente adaptatif via les moments d'ordre 1 et 2, plus une décroissance des poids `weight_decay = 1e-2`). `zero_grad()` remet les gradients à zéro pour éviter leur accumulation.

Évolution de la perte (batch) : 3,328 (étape 0) → 2,253 (1000) → 2,030 (2000) → 2,458 (3000) → 1,647 (4000) → 2,123 (5000). Elle est bruitée car calculée sur des mini-batchs de 64 exemples, mais décroît nettement.

**4.4** Comparaison avec le bigramme :

| Modèle | NLL test | Perplexité |
|---|---|---|
| Bigramme | 2,4687 | 11,81 |
| MLP | 2,2401 | 9,39 |

Le MLP est **meilleur** car il exploite 3 caractères de contexte au lieu d'un et partage de l'information entre caractères similaires grâce aux embeddings. Les prénoms générés sont qualitativement plus proches de vrais prénoms (`abdela`, `maysam`, `mohmed`, `annah`, `kama`), même si des erreurs subsistent.

**4.5** Effet de la température :

- **T = 0,5** : distribution plus « pointue » → le modèle choisit les caractères les plus probables. Prénoms plus réguliers et plausibles (`abdela`, `alexan`, `maysam`, `kama`), mais **moins diversifiés** (plusieurs prénoms commencent par `abd`, répétitions de motifs).
- **T = 1,5** : distribution aplatie → caractères rares tirés plus souvent. Prénoms plus variés mais **incohérents et trop longs** (`jiczakimador`, `snicbaoumimathomesette`, `dgwlla`).
- **T = 1,0** : compromis, correspond à la distribution apprise.

La température règle donc le compromis **qualité / diversité**.

---

## Partie 3 : GAN et processus de diffusion

### 5. GAN sur 8 gaussiennes en cercle

**5.1** Boucle complétée : `loss_D = bce(D(x), 1) + bce(D(faux), 0)` puis mise à jour de D ; `loss_G = bce(D(G(z)), 1)` (perte non saturante) puis mise à jour de G.

Pertes observées :

| Itération | loss_D | loss_G |
|---|---|---|
| 0 | 1,391 | 0,573 |
| 500 | 1,068 | 1,188 |
| 1000 | 1,465 | 0,682 |
| 1500 | 1,374 | 0,752 |
| 2000 | 1,229 | 0,813 |

**5.2** `G(z).detach()` coupe le graphe de calcul : lors de la mise à jour de D, les gradients ne doivent **pas** se propager jusqu'à G (seul D est optimisé à cette étape). Cela évite aussi un calcul inutile et une modification involontaire de G.

**5.3** À l'équilibre de Nash, G reproduit parfaitement la distribution réelle et D ne peut plus distinguer : D(x) = 1/2 partout. Alors loss_D = −log ½ − log ½ = **2 log 2 ≈ 1,386**. Observé : moyenne de loss_D sur les 500 dernières étapes = **1,147**, un peu en dessous de 1,386 : D garde un léger avantage, l'équilibre n'est pas parfaitement atteint, mais on en est proche.

**5.4** Points par mode : `[23, 31, 41, 23, 32, 31, 31, 22]` → **8 modes sur 8 couverts** : pas de mode collapse avec la configuration de base (Adam, betas = (0.5, 0.999)).
Relancement avec `lr=5e-3` et sans `betas=(0.5, 0.999)` : **[À COMPLÉTER : nombre de modes couverts, présence ou non d'un mode collapse, figure correspondante]**. (En théorie, un taux d'apprentissage élevé et un momentum par défaut déstabilisent l'entraînement et favorisent l'oscillation ou l'effondrement sur quelques modes.)

**5.5** Avec log(1 − D(G(z))), quand D rejette confiamment les faux échantillons en début d'entraînement (D(G(z)) ≈ 0), la fonction est **saturée** : son gradient est quasi nul et G n'apprend presque pas. La perte non saturante −log D(G(z)) donne au contraire un **gradient fort** quand D(G(z)) est proche de 0, tout en ayant le même point fixe.

### 6. Processus direct de diffusion

**6.1** `alphas_bar = torch.cumprod(1 - betas, dim=0)` ; `q_echantillon(x0, t)` : tirage de `eps = torch.randn_like(x0)` puis `x_t = sqrt(alphas_bar[t]) * x0 + sqrt(1 - alphas_bar[t]) * eps`, renvoie `(x_t, eps)`.

**6.2** Résultats : **ᾱ_T = 4,04 × 10⁻⁵ ≈ 0**, et pour x_999 : moyenne = **−0,0213 ≈ 0**, variance = **1,0022 ≈ 1**. À t = T, le signal initial a quasiment disparu et x_T ≈ N(0, I) : c'est le point de départ de la génération (bruit pur).

**6.3** La forme fermée permet d'obtenir x_t **directement** à partir de x₀ pour n'importe quel t, sans simuler les t étapes de bruitage successives. À chaque itération d'entraînement, on peut tirer un t aléatoire par exemple et calculer x_t en une seule opération : l'entraînement est efficace (coût O(1) en t).

**6.4** Le réseau ε_θ prend en **entrée** le point bruité **x_t** et l'**indice de temps t** (niveau de bruit) ; il produit en **sortie** une estimation du **bruit ε** ajouté (de même dimension que x_t). La perte est ‖ε − ε_θ(x_t, t)‖².

---

## Partie 4 : Self-attention et mini-GPT

### 7. Attention et multi-head attention

**7.1** `attention()` complétée : `scores = Q @ K.transpose(-2, -1) / sqrt(d_k)` ; masque causal (`-inf` au-dessus de la diagonale) ; `A = softmax(scores, dim=-1)`. Matrice d'attention causale obtenue :

```
[[1.0000, 0.0000, 0.0000, 0.0000],
 [0.4930, 0.5070, 0.0000, 0.0000],
 [0.6220, 0.0320, 0.3460, 0.0000],
 [0.2030, 0.6230, 0.1020, 0.0710]]
```

Chaque ligne somme à 1 et la partie au-dessus de la diagonale est nulle : une position ne regarde que le passé et elle-même.

**7.2** Écart maximal avec `F.scaled_dot_product_attention` : **2,38 × 10⁻⁷** avec `causal=False` et avec `causal=True` : notre implémentation est validée (écart de l'ordre de la précision float32).

**7.3** Variance du produit scalaire q·k (q, k de composantes de variance 1) :

| d_k | var(q·k) | var(q·k/√d_k) |
|---|---|---|
| 4 | 3,99 | 1,00 |
| 64 | 64,12 | 1,00 |
| 512 | 512,53 | 1,00 |

Sans normalisation, var(q·k) ≈ d_k : elle croît avec la dimension. Les scores deviennent très grands, le softmax sature (quasi one-hot) et ses gradients s'annulent. La division par √d_k ramène la variance à **1** quelle que soit d_k, ce qui stabilise l'entraînement.

**7.4** `MultiHeadAttention` complétée (projections W_q, W_k, W_v, découpage en h têtes (B, h, n, d_k), attention, concaténation, W_o). Sortie : `torch.Size([2, 10, 512])` = forme attendue (2, 10, 512). Paramètres : **1 050 624 = 4 × (512 × 512 + 512)** (quatre couches linéaires W_q, W_k, W_v, W_o avec biais) : valeur théorique retrouvée.

### 8. Mini-GPT au niveau caractère

**8.1** `Bloc.forward` complété : masque causal `torch.triu(torch.ones(n, n), diagonal=1).bool()` ; `x = x + a` (résiduelle autour de l'attention) ; `x = x + self.ffn(self.ln2(x))` (résiduelle autour du FFN). Mini-GPT entraîné : **104 411 paramètres**, positions apprises actives (`positions : True`).

**8.2** Tableau comparatif :

| Modèle | Contexte utilisé | Nb paramètres | NLL test | Perplexité test |
|---|---|---|---|---|
| Bigramme | 1 caractère | 27 × 27 = 729 (comptes) | 2,4687 | 11,81 |
| MLP | 3 caractères | 10 187 | 2,2401 | 9,39 |
| Mini-GPT | Tout le préfixe (≤ 12) | 104 411 | 2,2991 | 9,97 |

**Conclusion :** passer du bigramme au MLP améliore nettement la perplexité (11,81 → 9,39) : plus de contexte aide. Le mini-GPT, pourtant 10× plus gros et avec un contexte plus long, n'est **pas meilleur** que le MLP en fin d'entraînement (9,97) : avec seulement ≈ 3 500 prénoms d'entraînement, il **sur-apprend**. Son meilleur point sur le test est atteint vers l'étape 500 (NLL = 2,1568, soit perplexité ≈ 8,64), meilleur que le MLP : avec un arrêt précoce (*early stopping*), le mini-GPT surpasserait les deux autres modèles.

**8.3** Évolution train/test :

| Étape | train | test |
|---|---|---|
| 0 | 3,110 | 3,112 |
| 250 | 2,047 | 2,224 |
| 500 | 1,871 | **2,157** (minimum) |
| 1000 | 1,654 | 2,186 |
| 2000 | 1,470 | 2,248 |
| 3000 | 1,405 | 2,299 |

La perte d'entraînement continue de baisser alors que la perte de test **remonte après l'étape 500** : c'est du **surapprentissage** (*overfitting*) : le modèle mémorise les prénoms du train au lieu de généraliser. Remèdes utilisés ou possibles : **dropout** (paramètre `DROPOUT` dans le bloc), petite taille de modèle ; autres remèdes : régularisation par `weight_decay`, arrêt précoce, plus de données, augmentation de données.

**8.4** Suppression de l'embedding positionnel (`x = self.tok(idx)`) : perplexité obtenue = **[À COMPLÉTER]**. Pour interpréter : sans positions, l'attention est invariante par permutation des tokens ; cependant le masque causal introduit une asymétrie implicite (la position i voit exactement i+1 tokens), ce qui permet au modèle de retrouver partiellement l'information de position. Un résultat peu dégradé n'est donc pas surprenant sur ce problème (mots très courts) ; **[À COMPLÉTER avec votre mesure]**.

**8.5** Interprétation de `attention_minigpt.png` : **[À COMPLÉTER après observation de la figure]**. À identifier : les têtes dont la diagonale juste sous la diagonale principale est lumineuse regardent le **caractère précédent** ; les têtes dont la colonne 0 est lumineuse regardent le **début du mot** (le symbole `.`).

---

## Partie 5 : Tokenisation et paramètres de génération

### 9. Byte-Pair Encoding

**9.1** `paires()` (compte des paires adjacentes pondérées par la fréquence) et `fusionner()` (remplacement de chaque occurrence de la paire par le symbole concaténé) complétées. Fusions apprises sur « low lower newest widest » :

1. l + o
2. lo + w
3. e + s
4. es + t
5. est + `</w>`
6. low + `</w>`
7. low + e
8. lowe + r
9. lower + `</w>`
10. n + e

Corpus final : `[('low</w>',), ('lower</w>',), ('ne', 'w', 'est</w>'), ('w', 'i', 'd', 'est</w>')]` : on retrouve les fusions de l'exemple du cours.

**9.2** Tokenisation :

- `lowest` → `['low', 'est</w>']`
- `newer` → `['ne', 'w', 'e', 'r', '</w>']`
- `wider` → `['w', 'i', 'd', 'e', 'r', '</w>']`

On remarque que `lowest` (jamais vu entier dans le corpus) est bien décomposé en sous-mots connus, alors que `newer` et `wider` sont découpés en presque autant de symboles que de caractères, car leurs fréquences dans le corpus sont faibles et seules 10 fusions ont été apprises. Le BPE n'a **pas de mot hors vocabulaire** : un mot inconnu se décompose en sous-mots, voire en caractères, mais plus un mot est rare, plus il est découpé finement.

**9.3** Nombre de tokens :

| Tokenizer | FR (10 mots) | EN (8 mots) | AR (7 mots) |
|---|---|---|---|
| gpt2 | 20 (2,0 tok/mot) | 9 (1,1) | 35 (5,0) |
| bert-base-multilingual-cased | 13 (1,3) | 9 (1,1) | 12 (1,7) |

**Conclusion :** GPT-2, entraîné surtout sur de l'anglais, est efficace en EN mais très coûteux en FR (×2) et surtout en arabe (×5, découpage quasi caractère par caractère/octet). Le tokenizer multilingue de BERT, dont le vocabulaire couvre plusieurs langues, est bien plus équitable. Conséquences pratiques : une langue mal tokenisée consomme plus de tokens, donc plus de **coût**, de **latence** et de **contexte** pour le même texte.

### 10. Température, top-k et top-p

**10.1** `filtrer_logits` complétée (température → top-k avec `torch.topk` → top-p avec tri, cumul des probabilités et remise dans l'ordre initial). Résultats sur la distribution jouet (« Dans le salon, le petit … ») :

| Réglage | p(chat) | Tokens gardés | Entropie |
|---|---|---|---|
| Distribution initiale (T=1) | 0,434 | 8 | 1,575 |
| T = 0,5 | 0,701 | 8 | 0,941 |
| top-k = 3 | 0,547 | 3 | 0,994 |
| top-p = 0,8 | 0,487 | 4 | 1,230 |

Vérification pour top-p = 0,8 : probabilités cumulées 0,434 → 0,650 → 0,795 → 0,892 : il faut 4 tokens pour atteindre une masse ≥ 0,8. Une température basse concentre la masse sur le token le plus probable (entropie ↓) ; top-k et top-p tronquent la queue de la distribution puis renormalisent.

**10.2** Vérification empirique (5 000 tirages, top-p = 0,8) :

- Fréquences empiriques : `[0.49, 0.235, 0.162, 0.113, 0, 0, 0, 0]`
- Probabilités théoriques : `[0.487, 0.242, 0.162, 0.109, 0, 0, 0, 0]`

Les deux concordent (écarts < 1 point) et les 4 tokens exclus ne sont jamais tirés : l'échantillonnage est correct.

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

**11.2** Clé API Groq stockée dans `.env` (non versionné, `.gitignore`), chargée avec `python-dotenv` et utilisée avec le client `openai` (`base_url` de Groq).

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

Phrase ironique de mon choix : **[À COMPLÉTER : phrase, prédiction, confiance]**. L'ironie (par ex. un éloge apparent qui exprime en réalité une critique) est le cas typiquement difficile : le modèle se fie aux mots de surface et, avec seulement 2 000 exemples et des textes tronqués à 128 tokens, il est probable qu'il se trompe.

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

**13.2** Mini-GPT et LLM comme Llama 3 : **identiques** dans le principe : ce sont deux Transformers décodeurs autorégressifs avec embeddings, attention multi-têtes causale, blocs Pre-LN avec connexions résiduelles et FFN, entraînés à prédire le token suivant en minimisant la cross-entropy, et générant par échantillonnage (température, top-k, top-p). Ils **diffèrent** par l'échelle et l'ingénierie : ≈ 10⁵ paramètres contre des milliards, des centaines de prénoms contre des milliers de milliards de tokens de texte, des caractères contre des tokens BPE, un contexte de 12 caractères contre des dizaines de milliers de tokens, des positions apprises contre des positions rotatives (RoPE), ainsi que des raffinements (RMSNorm, attention groupée, SwiGLU). Surtout, un LLM subit après le pré-entraînement un alignement (fine-tuning supervisé, RLHF) qui le rend utilisable comme assistant, ce qui n'est pas le cas du mini-GPT. Notre mini-GPT sur-apprend sur ≈ 3 500 prénoms, alors que les LLM bénéficient de la masse de données et de l'échelle.
