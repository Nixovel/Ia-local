# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Mesure d'un modèle sur F-ggml, processeur seul ou avec la carte (lot P3), sans serveur : chargement, lecture d'une
question courte, puis N jetons en décodage glouton (argmax). Une ligne JSON sur la sortie : jetons produits (ids, à
comparer entre deux backends), vitesse de lecture et de génération, RAM du processus et mémoire de la carte.

  .venv\\Scripts\\python.exe outils\\mesure_carte.py --modele ~\\.lumen\\modeles\\x\\modele.gguf --calcul ggml-cpu
  .venv\\Scripts\\python.exe outils\\mesure_carte.py --modele … --calcul ggml-cuda [--couches-carte 40]
  .venv\\Scripts\\python.exe outils\\mesure_carte.py --comparer a.json b.json      mêmes premiers jetons ?

La tête MTP est coupée (--mtp pour la garder) : on mesure le décodage d'un jeton à la fois.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import time
from pathlib import Path

ICI = Path(__file__).resolve().parent.parent
QUESTION = "Explique en trois phrases simples pourquoi le ciel est bleu."


def _ram_processus() -> tuple[float, float]:
    """(mémoire privée, ensemble de travail) du processus, en Go (Windows : GetProcessMemoryInfo ; ailleurs : 0)."""
    if os.name != "nt":
        return 0.0, 0.0

    class Compteurs(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong), ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t), ("PrivateUsage", ctypes.c_size_t)]

    c = Compteurs()
    c.cb = ctypes.sizeof(c)
    noyau, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
    noyau.GetCurrentProcess.restype = ctypes.c_void_p
    psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
    psapi.GetProcessMemoryInfo(noyau.GetCurrentProcess(), ctypes.byref(c), c.cb)
    return c.PrivateUsage / 1e9, c.WorkingSetSize / 1e9


def mesurer(a) -> dict:
    os.environ["LUMEN_CALCUL"] = a.calcul
    if a.couches_carte is not None:
        os.environ["LUMEN_GGML_COUCHES_CARTE"] = str(a.couches_carte)
    sys.path.insert(0, str(ICI))
    import numpy as np

    from lumen_moteur import architectures, calcul
    from lumen_moteur.gabarit import Gabarit
    from lumen_moteur.gguf import ouvrir
    from lumen_moteur.tokeniseur import Tokeniseur

    t0 = time.perf_counter()
    g = ouvrir(os.path.expanduser(a.modele))
    F = calcul.charger(a.calcul)
    modele = architectures.ouvrir(g, F, architectures.Plan(contexte=a.contexte, mtp=a.mtp))
    charge = time.perf_counter() - t0
    tok, gabarit = Tokeniseur(g.meta), Gabarit(g.meta)
    question = a.question
    if a.long:                                               # lecture d'un long prompt : le README du moteur
        question = (ICI / "README.md").read_text(encoding="utf-8")[:a.long] + "\n\n" + question
    texte = gabarit.rendre([{"role": "user", "content": question}], reflexion=False)
    ids = tok.encoder_prompt(texte)
    etat = modele.etat_neuf()
    # --suivre : la suite d'une autre mesure est imposée (au lieu de l'argmax) et l'on note, à chaque pas, les 5 mots
    # les plus probables et leurs logits : on compare ainsi deux backends sur les mêmes entrées
    impose = _derniere_mesure(a.suivre)["ids"] if a.suivre else None
    tetes = []

    def choisir(logits) -> int:
        v = np.asarray(logits[-1] if logits.ndim > 1 else logits, dtype=np.float64)
        if impose is not None:
            haut = np.argsort(-v)[:5]
            tetes.append([[int(i), round(float(v[i]), 3)] for i in haut])
            return int(impose[len(tetes) - 1])
        return int(np.argmax(v))

    t1 = time.perf_counter()
    logits = modele.avancer(ids, etat)
    lecture = time.perf_counter() - t1
    sortie = [choisir(logits)]
    durees = []
    n = min(a.jetons, len(impose)) if impose is not None else a.jetons
    for _ in range(n - 1):
        t = time.perf_counter()
        logits = modele.avancer([sortie[-1]], etat)
        sortie.append(choisir(logits))
        durees.append(time.perf_counter() - t)
    privee, travail = _ram_processus()
    info = F.carte() if hasattr(F, "carte") else {}
    gen = durees[2:] if len(durees) > 4 else durees          # les premiers jetons chauffent (allocations, cuBLAS)
    return {
        "calcul": a.calcul, "modele": Path(a.modele).name, "carte": info.get("explication") or info.get("raison"),
        "couches_carte": (info.get("repartition") or {}).get("couches_carte", 0),
        "prompt_jetons": len(ids), "jetons": len(sortie), "ids": sortie, "texte": tok.decoder(sortie),
        "charge_s": round(charge, 1), "lecture_s": round(lecture, 2), "lecture_jetons_s": round(len(ids) / lecture, 1),
        "jetons_s": round(len(gen) / sum(gen), 2) if gen else None,
        "ms_par_jeton_median": round(1000 * sorted(gen)[len(gen) // 2], 1) if gen else None,
        "ram_privee_go": round(privee, 2), "ram_travail_go": round(travail, 2),
        "carte_occupee_go": round((info.get("totale", 0) - info.get("libre", 0)) / 1e9, 2) if info.get("totale") else 0,
        "arene_carte_go": round(info.get("octets_arene", 0) / 1e9, 2),
        "fils": getattr(F, "fils", None), "rearrangement": F.rearrangement().get("actif") if hasattr(F, "rearrangement") else None,
        "tetes": tetes or None,
    }


def _derniere_mesure(fichier: str) -> dict:
    """La dernière ligne JSON d'un fichier de mesure (BOM accepté : Out-File de PowerShell en met un)."""
    return json.loads(Path(fichier).read_text(encoding="utf-8-sig").strip().splitlines()[-1])


def comparer(fa: str, fb: str) -> int:
    a, b = (_derniere_mesure(f) for f in (fa, fb))
    n = 0
    for x, y in zip(a["ids"], b["ids"]):
        if x != y:
            break
        n += 1
    print(f"{n} premiers jetons identiques sur {min(len(a['ids']), len(b['ids']))} "
          f"({a['calcul']} {a.get('jetons_s')} jetons/s, {b['calcul']} {b.get('jetons_s')} jetons/s)")
    return 0 if n == min(len(a["ids"]), len(b["ids"])) else 1


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Mesure d'un modèle sur F-ggml (processeur ou carte), sans serveur.")
    p.add_argument("--modele")
    p.add_argument("--calcul", default="ggml-cuda", choices=("ggml-cpu", "ggml-cuda"))
    p.add_argument("--jetons", type=int, default=48)
    p.add_argument("--question", default=QUESTION)
    p.add_argument("--long", type=int, default=0, metavar="CARACTERES",
                   help="met d'abord ce nombre de caractères du README du moteur (vitesse de lecture d'un prompt)")
    p.add_argument("--contexte", type=int, default=4096)
    p.add_argument("--couches-carte", default=None, help="LUMEN_GGML_COUCHES_CARTE (nombre, ou « tout »)")
    p.add_argument("--mtp", action="store_true", help="garder la tête MTP (chargée, pas utilisée ici)")
    p.add_argument("--comparer", nargs=2, metavar="JSON")
    p.add_argument("--suivre", metavar="JSON", help="impose la suite d'une autre mesure et note les 5 meilleurs mots")
    a = p.parse_args(argv)
    if a.comparer:
        return comparer(*a.comparer)
    if not a.modele:
        p.error("--modele est obligatoire (ou --comparer)")
    print(json.dumps(mesurer(a), ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
