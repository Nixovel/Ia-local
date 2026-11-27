# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Banc de comparaison : mesure un serveur compatible OpenAI (le vrai Strata, puis notre moteur) sur les mêmes
questions, en mode déterministe (température 0), et compare deux mesures.

  Mesurer :  .venv/bin/python outils/banc.py --url http://127.0.0.1:8080 --nom strata
  Comparer : .venv/bin/python outils/banc.py --comparer mesures/strata-….json mesures/lumen-….json

Pour chaque test : jetons du prompt, délai avant le premier mot, jetons/s en écriture, texte produit et,
pour les 32 premiers jetons, les 5 jetons les plus probables (pour vérifier que notre moteur calcule pareil).
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
from datetime import datetime
from pathlib import Path

ICI = Path(__file__).resolve().parent.parent
LONG = (ICI / "README.md").read_text(encoding="utf-8")

TESTS = [
    {"id": "court", "max": 300,
     "messages": [{"role": "user", "content": "Explique en 5 phrases simples comment fonctionne un moteur à combustion."}]},
    {"id": "histoire", "max": 500,
     "messages": [{"role": "user", "content": "Écris une courte histoire (environ 300 mots) sur un robot qui apprend à jardiner."}]},
    {"id": "code", "max": 600,
     "messages": [{"role": "user", "content": "Écris une fonction Python qui vérifie si une chaîne est un palindrome, en ignorant "
                                               "les espaces, la ponctuation et les accents. Ajoute 3 tests."}]},
    # Long prompt (≈ 2 000 jetons) : mesure la lecture du prompt, comme le mode Agent de Lumen
    {"id": "long", "max": 120,
     "messages": [{"role": "system", "content": "Tu es un assistant technique. Voici le document de référence :\n\n" + LONG * 3},
                  {"role": "user", "content": "Résume ce document en trois points."}]},
    # Même début que « long » + un tour de plus : mesure la réutilisation de ce qui a déjà été lu
    {"id": "suite", "max": 120,
     "messages": [{"role": "system", "content": "Tu es un assistant technique. Voici le document de référence :\n\n" + LONG * 3},
                  {"role": "user", "content": "Résume ce document en trois points."},
                  {"role": "assistant", "content": "D'accord."},
                  {"role": "user", "content": "Quel est le premier modèle visé ?"}]},
]


def _post(url: str, corps: dict, delai: float = 900):
    req = urllib.request.Request(url, data=json.dumps(corps).encode(), headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=delai)


def mesurer_un(url: str, test: dict, logprobs: bool, llama: bool = False) -> dict:
    corps = {
        "model": "x", "messages": test["messages"], "max_tokens": test["max"], "temperature": 0, "stream": True,
        "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False},
    }
    if logprobs:
        corps.update(logprobs=True, top_logprobs=5)
    if llama:
        # llama-server applique ses pénalités (DRY, répétition) AVANT la température : même à température 0, elles
        # changent le mot choisi. On les neutralise pour obtenir le vrai « mot le plus probable ».
        corps.update(dry_multiplier=0.0, repeat_penalty=1.0, presence_penalty=0.0, frequency_penalty=0.0)
    t0 = time.perf_counter()
    premier = None
    texte, reflexion, morceaux, probas, usage = "", "", 0, [], None
    with _post(url + "/v1/chat/completions", corps) as r:
        for ligne in r:
            ligne = ligne.decode().strip()
            if not ligne.startswith("data:") or ligne == "data: [DONE]":
                continue
            ev = json.loads(ligne[5:])
            usage = ev.get("usage") or usage
            for choix in ev.get("choices", []):
                delta = choix.get("delta") or {}
                bout = delta.get("content") or ""
                # Modèle qui réfléchit toujours (gabarit de CYBER-FROST) : la réflexion compte comme de l'écriture
                bout_r = delta.get("reasoning_content") or ""
                if bout or bout_r:
                    premier = premier or time.perf_counter()
                    texte += bout
                    reflexion += bout_r
                    morceaux += 1
                for lp in ((choix.get("logprobs") or {}).get("content") or []):
                    if len(probas) < 32:
                        probas.append({"jeton": lp.get("token"), "logprob": lp.get("logprob"),
                                       "top": [(t.get("token"), t.get("logprob")) for t in lp.get("top_logprobs", [])]})
    fin = time.perf_counter()
    sortie = (usage or {}).get("completion_tokens") or morceaux
    ecriture = fin - (premier or fin)
    return {
        "id": test["id"],
        "jetons_prompt": (usage or {}).get("prompt_tokens"),
        "jetons_reutilises": ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens"),
        "jetons_sortie": sortie,
        "premier_mot_s": round((premier or fin) - t0, 3),
        "jetons_par_s": round((sortie - 1) / ecriture, 2) if ecriture > 0 and sortie > 1 else None,
        "total_s": round(fin - t0, 2),
        "texte": texte,
        "reflexion": reflexion,
        "logprobs": probas,
    }


def texte_casse(texte: str) -> bool:
    """Une réponse vide, ou faite du seul jeton 0 (« ! ») répété, signale un calcul faux (NaN) : la mesure ne vaut
    rien (des jetons cassés sollicitent toujours les mêmes experts : taux de cache et vitesse trompeurs)."""
    t = texte.strip()
    return not t or set(t) <= {"!"} or t.count("!") > 0.5 * len(t)


def mesurer(url: str, nom: str, logprobs: bool, seulement: list[str] | None, llama: bool = False) -> Path:
    resultats, casses = [], []
    for test in TESTS:
        if seulement and test["id"] not in seulement:
            continue
        r = mesurer_un(url.rstrip("/"), test, logprobs, llama)
        r["texte_casse"] = texte_casse(r["reflexion"] + r["texte"])
        resultats.append(r)
        print(f"{r['id']:9s} prompt {r['jetons_prompt']!s:>5} (réutilisés {r['jetons_reutilises']!s:>5}) | "
              f"1er mot {r['premier_mot_s']:6.2f} s | {r['jetons_par_s']!s:>6} jetons/s | {r['jetons_sortie']} jetons"
              + ("  ← TEXTE CASSÉ (vide ou « !!! ») : mesure invalide" if r["texte_casse"] else ""))
        if r["texte_casse"]:
            casses.append(r["id"])
    dossier = ICI / "mesures"
    dossier.mkdir(exist_ok=True)
    chemin = dossier / f"{nom}-{datetime.now():%Y%m%d-%H%M%S}.json"
    chemin.write_text(json.dumps({"nom": nom, "url": url, "date": datetime.now().isoformat(timespec="seconds"),
                                  "tests": resultats}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"→ {chemin}")
    if casses:
        raise SystemExit(f"ÉCHEC : texte cassé pour {', '.join(casses)} (calcul faux) ; mesure à ne pas utiliser")
    return chemin


def comparer(a: str, b: str) -> None:
    A, B = (json.loads(Path(p).read_text(encoding="utf-8")) for p in (a, b))
    tb = {t["id"]: t for t in B["tests"]}
    print(f"{'test':9s} | {A['nom'][:14]:>14s} jetons/s | {B['nom'][:14]:>14s} jetons/s | 1er mot A / B   | même texte")
    for ta in A["tests"]:
        t2 = tb.get(ta["id"])
        if not t2:
            continue
        # Même texte : longueur du début commun (en caractères), le texte entier en mode déterministe
        commun = 0
        for x, y in zip(ta["texte"], t2["texte"]):
            if x != y:
                break
            commun += 1
        pareil = "oui" if ta["texte"] == t2["texte"] else f"{commun} premiers caractères"
        print(f"{ta['id']:9s} | {ta['jetons_par_s']!s:>23} | {t2['jetons_par_s']!s:>23} | "
              f"{ta['premier_mot_s']:5.2f} / {t2['premier_mot_s']:5.2f} s | {pareil}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://127.0.0.1:8080")
    p.add_argument("--nom", default="mesure")
    p.add_argument("--logprobs", action="store_true", help="relever les 5 jetons les plus probables des 32 premiers")
    p.add_argument("--tests", nargs="*", help="seulement ces tests (court, histoire, code, long, suite)")
    p.add_argument("--comparer", nargs=2, metavar=("A.json", "B.json"))
    p.add_argument("--llama", action="store_true",
                   help="serveur llama.cpp (llama-server) : neutralise ses pénalités (DRY, répétition) côté requête")
    a = p.parse_args()
    if a.comparer:
        comparer(*a.comparer)
    else:
        mesurer(a.url, a.nom, a.logprobs, a.tests, a.llama)
