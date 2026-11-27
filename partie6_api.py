"""Partie 6.A – Interroger un LLM local (Ollama) et distant (Groq / Gemini) via API."""
import os
import time
import requests
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()                                            # lit le fichier .env (ne jamais le partager)
QUESTION = "Explique en deux phrases ce qu'est un modèle de langage."

# ---------- 11.1 Ollama (local) : `ollama pull qwen2.5:0.5b` puis Ollama doit tourner
def ask_ollama(question, temperature=0.7, modele="qwen2.5:0.5b"):
    t0 = time.time()
    r = requests.post("http://localhost:11434/api/generate", timeout=300,
                      json={"model": modele, "prompt": question, "stream": False,
                            "options": {"temperature": temperature}})
    r.raise_for_status()
    return r.json()["response"], time.time() - t0


# ---------- 11.2 API distante compatible OpenAI (Groq par défaut)
PROVIDER = "groq"          # ou "gemini"
CONFIG = {
    "groq": dict(base_url="https://api.groq.com/openai/v1", cle="GROQ_API_KEY", modele="openai/gpt-oss-20b"),
    "gemini": dict(base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
                   cle="GEMINI_API_KEY", modele="gemini-2.0-flash"),
}   # les noms de modèles évoluent : vérifier la liste dans la console du fournisseur


def ask_distant(question, temperature=0.7):
    c = CONFIG[PROVIDER]
    client = OpenAI(api_key=os.environ[c["cle"]], base_url=c["base_url"])
    t0 = time.time()
    rep = client.chat.completions.create(model=c["modele"], temperature=temperature,
                                         messages=[{"role": "user", "content": question}])
    return rep.choices[0].message.content, time.time() - t0


if __name__ == "__main__":
    # 11.3 : latence et qualité
    for nom, f in (("Ollama qwen2.5:0.5b", ask_ollama), (f"{PROVIDER} (distant)", ask_distant)):
        try:
            texte, dt = f(QUESTION)
            print(f"\n--- {nom} | {dt:.2f} s ---\n{texte}")
        except Exception as e:
            print(f"\n--- {nom} : erreur -> {e}")

    # 11.4 : même question 3 fois, T = 0 puis T = 1.2
    q = "Donne-moi un nom original pour une application de cuisine."
    for T in (0.0, 1.2):
        print(f"\n===== Température {T} =====")
        for i in range(3):
            try:
                print(f"[{i + 1}]", ask_distant(q, T)[0].strip().replace("\n", " "))
            except Exception as e:
                print("erreur ->", e); break
