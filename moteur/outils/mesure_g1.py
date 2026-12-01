# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Mesures du lot G1 : Qwen3.5-397B-A17B (qwen35moe) avec ses experts lus sur le SSD, levier par levier, sans serveur.
Charge le modèle UNE fois sur la puce (F-mlx), puis, pour chaque réglage demandé (--series) et chaque question de
outils/banc.py (court, histoire, code ; prompt rendu sans réflexion, comme R0), lit le prompt puis génère --jetons
mots en mode déterministe, et relève :
  - mots/s en génération (médiane des ms par mot, et moyenne) et lecture du prompt (jetons/s) ;
  - le cache d'experts : taux de réussite, experts lus par mot, octets lus, attente des lectures, anticipations ;
  - la mémoire : active et pic de MLX, mémoire résidente, échange (sysctl vm.swapusage, vm_stat : pages sorties).
Les réglages s'enchaînent sur le même cache (chaud) ; --froid rend le cache vide avant chaque réglage.

  .venv/bin/python outils/mesure_g1.py --modele ~/modeles-geants/qwen3.5-397b-heretic-iq2_m/…IQ2_M.gguf \
      --budget 14 --series base recouvrement anticipation=4 --jetons 48 --sortie mesures/g1-….json
  … --long               en plus : lecture du prompt « long » (≈ 2 300 jetons) puis 32 mots
  … --trace FICHIER.npz  routages de toutes les générations (couche, jeton, k experts) : simulations hors ligne
  … --profil             écrit l'usage des experts relevé dans moteur/profils/<nom>.npy (préchauffage du cache)
  … --calibrer 48        relève l'usage des experts sur les questions de calibrage d'outils/profil.py (autres que celles
                         des mesures : mesures honnêtes), 48 mots chacune, l'écrit dans moteur/profils/ et s'arrête

Réglages (--series, appliqués dans l'ordre, chacun sur le précédent remis à zéro) :
  base               ni recouvrement ni anticipation
  recouvrement       experts présents calculés pendant la lecture des absents
  anticipation=N     N experts de la couche suivante lus d'avance (routeur l + 1 sur l'entrée du MoE l)
  seuil=P            anticipation des seuls experts de probabilité prédite ≥ P
  budget=G           arène de G Gio (redimensionnée sans recharger)
  decoupe            lectures alignées sur 16 Kio (F_NOCACHE ne garde rien dans le cache de fichiers)
  mixte              remplacement : le moins demandé parmi les 8 plus anciens du LRU (experts_ssd)
Plusieurs leviers d'un coup : « recouvrement+anticipation=4 ».

Verrou de la puce : à poser AVANT (outils hors de ce script, voir docs/multiplateforme.md § 11).
"""
from __future__ import annotations

import argparse
import json
import re
import resource
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ICI = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ICI))
sys.path.insert(0, str(ICI / "outils"))

from banc import TESTS  # noqa: E402

GIO = 1 << 30
CIBLE_LONG = 2300            # jetons du prompt « long » (R0, outils/profil.py, reference_llamacpp.py)


def echange() -> dict:
    """Échange et pages sorties (macOS)."""
    sortie = {}
    try:
        t = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, timeout=5).stdout
        m = re.search(r"used = ([\d.,]+)M", t)
        sortie["echange_utilise_mo"] = float(m.group(1).replace(",", ".")) if m else None
        v = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=5).stdout
        for cle, nom in (("Swapouts", "pages_echangees"), ("Pageouts", "pages_sorties"), ("Pages free", "pages_libres"),
                         ("Pages wired down", "pages_cablees")):
            m = re.search(rf"{cle}:\s+(\d+)", v)
            if m:
                sortie[nom] = int(m.group(1))
    except (OSError, subprocess.SubprocessError):
        pass
    return sortie


def residence(chemin: Path, tranche: int = 2 << 30) -> float | None:
    """Part des pages du fichier présentes dans le cache de fichiers de macOS (mmap en lecture seule + mincore)."""
    import ctypes
    import os
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        libc.mmap.restype = ctypes.c_void_p
        libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                              ctypes.c_longlong]
        libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
        fd = os.open(chemin, os.O_RDONLY)
        taille, a, presentes, pages = os.fstat(fd).st_size, 0, 0, 0
        while a < taille:
            n = min(tranche, taille - a)
            adr = libc.mmap(None, n, 1, 1, fd, a)
            vec = ctypes.create_string_buffer((n + 16383) // 16384)
            libc.mincore(adr, n, vec)
            libc.munmap(adr, n)
            v = np.frombuffer(vec.raw, np.uint8)
            presentes += int((v & 1).sum())
            pages += v.size
            a += n
        os.close(fd)
        return round(presentes / max(pages, 1), 4)
    except (OSError, AttributeError):
        return None


def memoire() -> dict:
    import mlx.core as mx
    return {"mlx_active_gio": round(mx.get_active_memory() / GIO, 2), "mlx_pic_gio": round(mx.get_peak_memory() / GIO, 2),
            "rss_max_gio": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / GIO, 2), **echange()}


def appliquer(arch, reglage: str) -> dict:
    """Applique un réglage (voir l'en-tête) sur l'architecture ; rend sa description."""
    arch.recouvrement, arch.anticipation, arch.seuil_anticipation = False, 0, 0.0
    ex = arch.experts
    ex.mode_lecture = "exact"
    ex.politique = "lru"
    decrit = {}
    for part in reglage.split("+"):
        if part == "base":
            continue
        if part == "recouvrement":
            arch.recouvrement = True
        elif part.startswith("anticipation="):
            arch.anticipation = int(part.split("=")[1])
        elif part.startswith("seuil="):
            arch.seuil_anticipation = float(part.split("=")[1])
        elif part.startswith("budget="):
            decrit["redimensionner"] = arch.redimensionner_experts(int(float(part.split("=")[1]) * GIO))
        elif part == "decoupe":
            ex.mode_lecture = "decoupe"
        elif part == "mixte":
            ex.politique = "mixte"
        else:
            raise SystemExit(f"réglage inconnu : {part}")
    decrit.update(recouvrement=arch.recouvrement, anticipation=arch.anticipation, seuil=arch.seuil_anticipation,
                  mode_lecture=ex.mode_lecture,
                  politique=ex.politique,
                  octets_arene=ex.octets_arene, places=sum(c.places for c in ex.classes))
    return decrit


def generer(arch, ids: list[int], jetons: int, arret: set[int]) -> dict:
    ex = arch.experts
    ex.remettre_compteurs()
    etat = arch.etat_neuf()
    t0 = time.perf_counter()
    z = arch.avancer(ids, etat)
    t1 = time.perf_counter()
    lecture = ex.stats()
    ex.remettre_compteurs()
    produits, durees = [], []
    for _ in range(jetons):
        j = int(np.argmax(np.asarray(z)[-1]))
        produits.append(j)
        if j in arret:
            break
        ta = time.perf_counter()
        z = arch.avancer([j], etat)
        np.asarray(z)
        durees.append(time.perf_counter() - ta)
    s = ex.stats()
    n = max(1, len(durees))
    return {
        "jetons_prompt": len(ids), "lecture_s": round(t1 - t0, 3), "lecture_par_s": round(len(ids) / (t1 - t0), 2),
        "lecture_experts_lus": lecture["lus"], "lecture_octets_lus_go": round(lecture["octets_lus"] / 1e9, 2),
        "mots": len(durees), "ms_par_mot_mediane": round(1000 * statistics.median(durees), 1) if durees else None,
        "ms_par_mot_moyenne": round(1000 * sum(durees) / n, 1),
        "mots_par_s": round(n / sum(durees), 2) if durees else None,
        "taux_cache": round(s["taux"], 4), "experts_lus_par_mot": round(s["lus"] / n, 1),
        "mo_lus_par_mot": round(s["octets_lus"] / n / 1e6, 1), "attente_ms_par_mot": round(1000 * s["attente_s"] / n, 1),
        "anticipes_lus_par_mot": round(s["anticipes_lus"] / n, 1),
        "anticipes_utiles_par_mot": round(s["anticipes_utiles"] / n, 1),
        "produits": produits,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modele", required=True)
    p.add_argument("--budget", type=float, default=None, help="Gio de l'arène des experts (défaut : mode --memoire)")
    p.add_argument("--memoire", default="rapide", choices=("rapide", "econome"))
    p.add_argument("--series", nargs="+", default=["base", "recouvrement"])
    p.add_argument("--tests", nargs="+", default=["court", "histoire", "code"])
    p.add_argument("--jetons", type=int, default=48)
    p.add_argument("--tours", type=int, default=1, help="passes de toute la série (A/B entrelacé)")
    p.add_argument("--froid", action="store_true", help="cache vide avant chaque réglage")
    p.add_argument("--long", action="store_true")
    p.add_argument("--trace", help="fichier .npz des routages")
    p.add_argument("--predictions", type=int, default=0, help="relever aussi les K experts prédits pour la couche "
                   "suivante (routeur l + 1 sur l'entrée du MoE l), dans le fichier --trace")
    p.add_argument("--profil", action="store_true")
    p.add_argument("--calibrer", type=int, default=0, help="mots par question de calibrage (0 : pas de calibrage)")
    p.add_argument("--sans-prechauffage", action="store_true", help="ne pas remplir le cache d'après le profil")
    p.add_argument("--contexte", type=int, default=8192)
    p.add_argument("--residence", action="store_true", help="part du GGUF restée dans le cache de fichiers de macOS")
    p.add_argument("--sortie")
    a = p.parse_args()

    from lumen_moteur import architectures as A
    from lumen_moteur import calcul
    from lumen_moteur.gabarit import Gabarit
    from lumen_moteur.gguf import ouvrir
    from lumen_moteur.tokeniseur import Tokeniseur

    chemin = Path(a.modele).expanduser()
    if a.sans_prechauffage or a.calibrer:
        from lumen_moteur.architectures.qwen35moe import Qwen35Moe
        Qwen35Moe.prechauffage = False
    avant = memoire()
    t0 = time.perf_counter()
    g = ouvrir(chemin)
    F = calcul.charger("mlx")
    arch = A.ouvrir(g, F, A.Plan(contexte=a.contexte, memoire=a.memoire, budget_experts_gio=a.budget))
    chargement = time.perf_counter() - t0
    tok, gab = Tokeniseur(g.meta), Gabarit(g.meta)
    arret = {int(g.meta["tokenizer.ggml.eos_token_id"])}
    for nom in ("<|im_end|>", "<|endoftext|>"):
        try:
            arret.add(list(g.meta["tokenizer.ggml.tokens"]).index(nom))
        except ValueError:
            pass
    prompts = {}
    for t in TESTS:
        if t["id"] in a.tests:
            prompts[t["id"]] = tok.encoder_prompt(gab.rendre(t["messages"], reflexion=False))
    if a.long:
        # « long » de banc.py, document coupé pour que le prompt fasse ≈ CIBLE_LONG jetons (comme
        # reference_llamacpp.couper_long et outils/profil.py)
        long = next(t for t in TESTS if t["id"] == "long")

        def ids_long(n: int) -> list[int]:
            m = [dict(x) for x in long["messages"]]
            m[0]["content"] = m[0]["content"][:n]
            return tok.encoder_prompt(gab.rendre(m, reflexion=False))
        bas, haut = 0, len(long["messages"][0]["content"])
        while haut - bas > 16:
            milieu = (bas + haut) // 2
            bas, haut = (milieu, haut) if len(ids_long(milieu)) < CIBLE_LONG else (bas, milieu)
        prompts["long"] = ids_long(bas)
    print(f"chargé en {chargement:.1f} s ; arène {arch.experts.octets_arene / GIO:.2f} Gio, "
          f"{sum(c.places for c in arch.experts.classes)} places ; {memoire()}", flush=True)
    if a.calibrer:
        from profil import CALIBRAGE
        from lumen_moteur.preparation import chemin_profil
        arch.experts.usage[:] = 0
        for i, q in enumerate(CALIBRAGE):
            ids = tok.encoder_prompt(gab.rendre([{"role": "user", "content": q}], reflexion=False))
            r = generer(arch, ids, a.calibrer, arret)
            print(f"calibrage {i + 1}/{len(CALIBRAGE)} : {r['mots_par_s']} mots/s, cache {100 * r['taux_cache']:.1f} %",
                  flush=True)
        cp = chemin_profil(chemin)
        cp.parent.mkdir(parents=True, exist_ok=True)
        np.save(cp, arch.experts.usage)
        print(f"profil écrit : {cp}")
        arch.fermer()
        return
    if a.trace:
        arch.trace = []
        if a.predictions:
            arch.predictions, arch.prediction_relevee = [], a.predictions
    resultats = []
    for tour in range(a.tours):
        for reglage in a.series:
            if a.froid:
                arch.experts.vider()
            decrit = appliquer(arch, reglage)
            for tid, ids in prompts.items():
                r = generer(arch, ids, 32 if tid == "long" else a.jetons, arret)
                r.update(tour=tour, reglage=reglage, test=tid, **{f"reglage_{k}": v for k, v in decrit.items()
                                                                if k != "redimensionner"})
                r["memoire"] = memoire()
                r["cache_fichiers_part"] = residence(chemin) if a.residence else None
                r["texte"] = tok.decoder(r["produits"])
                resultats.append(r)
                print(f"[{tour}] {reglage:28s} {tid:9s} prompt {r['jetons_prompt']:5d} {r['lecture_par_s']:7.1f} j/s | "
                      f"{r['mots_par_s']} mots/s (méd. {r['ms_par_mot_mediane']} ms) | cache {100 * r['taux_cache']:.1f} % "
                      f"{r['experts_lus_par_mot']} lus/mot {r['mo_lus_par_mot']} Mo/mot attente "
                      f"{r['attente_ms_par_mot']} ms | anticipés {r['anticipes_lus_par_mot']} (utiles "
                      f"{r['anticipes_utiles_par_mot']}) | échange {r['memoire'].get('echange_utilise_mo')} Mo"
                      + (f" | cache de fichiers {100 * r['cache_fichiers_part']:.1f} %" if r["cache_fichiers_part"] is not None
                         else ""),
                      flush=True)
    sortie = {"modele": str(chemin), "date": datetime.now().isoformat(timespec="seconds"), "budget_gio": a.budget,
              "prechauffage": not a.sans_prechauffage, "series": a.series, "tours": a.tours,
              "memoire": a.memoire, "chargement_s": round(chargement, 1), "memoire_avant": avant,
              "memoire_apres": memoire(), "classes": arch.experts.stats()["classes"], "resultats": resultats}
    if a.trace and arch.trace:
        couches = np.array([l for l, _ in arch.trace], np.int16)
        choix = [ids for _, ids in arch.trace]
        np.savez_compressed(a.trace, couches=couches, longueurs=np.array([len(c) for c in choix], np.int32),
                            choix=np.concatenate(choix).astype(np.int16))
        if arch.predictions:
            np.savez_compressed(a.trace, couches=couches, longueurs=np.array([len(c) for c in choix], np.int32),
                                choix=np.concatenate(choix).astype(np.int16),
                                pred_couches=np.array([l for l, _ in arch.predictions], np.int16),
                                pred=np.stack([p for _, p in arch.predictions]).astype(np.int16))
        sortie["trace"] = a.trace
    if a.profil:
        from lumen_moteur.preparation import chemin_profil
        cp = chemin_profil(chemin)
        cp.parent.mkdir(parents=True, exist_ok=True)
        np.save(cp, arch.experts.usage)
        sortie["profil"] = str(cp)
    nom = a.sortie or str(ICI / "mesures" / f"g1-{datetime.now():%Y%m%d-%H%M%S}.json")
    Path(nom).write_text(json.dumps(sortie, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"écrit : {nom}")
    arch.fermer()


if __name__ == "__main__":
    main()
