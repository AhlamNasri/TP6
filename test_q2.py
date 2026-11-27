from commun import charger_prenoms, construire_vocabulaire, construire_dataset

mots = charger_prenoms()
stoi, itos = construire_vocabulaire(mots)

print("Number of names:", len(mots))
print("Vocabulary size V:", len(itos))
print("Vocabulary:", itos)

X, Y = construire_dataset(["sara"], stoi, contexte=3)
print("X =", X)
print("Y =", Y)

# Convert indices back to letters to read it easily
for ctx, cible in zip(X, Y):
    print([itos[i] for i in ctx], "->", itos[cible])