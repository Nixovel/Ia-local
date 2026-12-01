# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Profil de vitesse du moteur (sans serveur) : charge le modèle une fois, puis mesure

  1. la lecture d'un long prompt (≈ 2 300 jetons : le test « long » de outils/banc.py, document coupé pour tomber
     sur --long jetons), cache d'experts FROID ;
  2. la génération juste après (cache « froid » : rempli seulement par ce prompt) ;
  3. la génération sur d'autres questions après un échauffement (cache CHAUD), plusieurs passes ;
  4. le tour suivant d'une conversation (« suite » : reprise de l'état gardé après le long prompt) ;
  5. la mémoire : active et pic de MLX, mémoire résidente du processus.

Pour chaque génération : millisecondes par jeton (médiane et moyenne), jetons/s, taux de réussite du cache
d'experts et experts lus sur le SSD par jeton. Mode déterministe (le mot le plus probable), sans réflexion.

  .venv/bin/python outils/profil.py                      (tout, ~3 min)
  .venv/bin/python outils/profil.py --sans-long          (génération seulement)
  .venv/bin/python outils/profil.py --budget 16 --jetons 96 --json mesures/profil-….json
  .venv/bin/python outils/profil.py --calibrer      (relève l'usage des experts sur des questions variées, autres
                                                     que celles des mesures, et l'écrit dans moteur/profils/ : le
                                                     moteur s'en sert au chargement pour préchauffer son cache)
  .venv/bin/python outils/profil.py --sans-prechauffage   (mesure sans ce profil : cache vide au départ)
"""
from __future__ import annotations

import argparse
import json
import resource
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import mlx.core as mx
import numpy as np

ICI = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ICI))
sys.path.insert(0, str(ICI / "outils"))

from banc import TESTS, texte_casse  # noqa: E402
from lumen_moteur.architectures.qwen4exp import Qwen4Exp  # noqa: E402
from lumen_moteur.gabarit import Gabarit  # noqa: E402
from lumen_moteur.generateur import GenerateurLumen  # noqa: E402
from lumen_moteur.modele import Modele  # noqa: E402
from lumen_moteur.serveur import Echantillonnage  # noqa: E402
from lumen_moteur.tokeniseur import Tokeniseur  # noqa: E402

MODELE = "~/modeles-geants/flash-next-q2_0/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-Q2_0-00001-of-00002.gguf"
GIO = 2**30


def _test(nom: str) -> dict:
    return next(t for t in TESTS if t["id"] == nom)


# Questions de calibrage du profil d'experts : variées, et différentes de celles de banc.py (mesures honnêtes)
CALIBRAGE = [
    "Quelle est la capitale de l'Australie et pourquoi n'est-ce pas Sydney ?",
    "Écris un poème de huit vers sur l'automne en Bretagne.",
    "Explique la différence entre TCP et UDP, avec un exemple d'usage pour chacun.",
    "Donne une recette simple de crêpes pour quatre personnes.",
    "Résume l'histoire de la Révolution française en dix lignes.",
    "Write a short email to a colleague asking to move tomorrow's meeting to Friday.",
    "Écris une fonction JavaScript qui trie un tableau d'objets par date, puis explique-la.",
    "Combien font 17 × 23 ? Détaille le calcul, puis vérifie-le autrement.",
    "Quels sont les avantages et les inconvénients du télétravail ? Fais une liste.",
    "Explique comment fonctionne la photosynthèse à un enfant de dix ans.",
    "Traduis en anglais : « Le chat dort sur le canapé pendant que la pluie tombe. »",
    "Écris un script bash qui sauvegarde un dossier dans une archive datée.",
]


def calibrer(modele: Modele, tok: Tokeniseur, gab: Gabarit, jetons: int) -> Path:
    gen = GenerateurLumen(Qwen4Exp.envelopper(modele), "calibrage", debut_reponse=tok.ids.get("<|im_start|>"),
                          journal=lambda *_: None)
    modele.experts.usage[:] = 0
    for i, q in enumerate(CALIBRAGE):
        ids = tok.encoder(gab.rendre([{"role": "user", "content": q}], reflexion=False))
        n = sum(1 for _ in gen.generer(ids, jetons, Echantillonnage(temperature=0.0), arret=set()))
        print(f"calibrage {i + 1}/{len(CALIBRAGE)} : {n} mots", flush=True)
    chemin = modele.chemin_profil()
    chemin.parent.mkdir(exist_ok=True)
    np.save(chemin, modele.experts.usage)
    print(f"→ {chemin} ({int((modele.experts.usage > 0).sum())} experts vus)")
    return chemin


def empreinte() -> tuple[float, float]:
    """(empreinte physique, pic de l'empreinte) du processus en Gio, comme le « Mémoire » du Moniteur d'activité de
    macOS (proc_pid_rusage, champs ri_phys_footprint et ri_lifetime_max_phys_footprint)."""
    import ctypes
    import os
    import struct

    tampon = ctypes.create_string_buffer(512)
    lib = ctypes.CDLL("/usr/lib/libproc.dylib")
    if lib.proc_pid_rusage(os.getpid(), 4, tampon) != 0:                 # RUSAGE_INFO_V4
        return float("nan"), float("nan")
    # rusage_info_v4 : uuid[16] puis des uint64 ; phys_footprint = 8e, lifetime_max_phys_footprint = 29e
    actuelle = struct.unpack_from("<Q", tampon, 16 + 7 * 8)[0]
    pic = struct.unpack_from("<Q", tampon, 16 + 28 * 8)[0]
    return round(actuelle / GIO, 2), round(pic / GIO, 2)


def memoire() -> dict:
    actuelle, pic = empreinte()
    return {"active_gio": round(mx.get_active_memory() / GIO, 2), "pic_gio": round(mx.get_peak_memory() / GIO, 2),
            "cache_mlx_gio": round(mx.get_cache_memory() / GIO, 2),
            "rss_max_gio": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / GIO, 2),
            "empreinte_gio": actuelle, "empreinte_pic_gio": pic}


class Profil:
    def __init__(self, modele: Modele, tok: Tokeniseur, gab: Gabarit):
        self.m, self.tok, self.gab = modele, tok, gab
        self.gen = GenerateurLumen(Qwen4Exp.envelopper(modele), "profil", debut_reponse=tok.ids.get("<|im_start|>"),
                                   journal=lambda *_: None)
        self.fin = {tok.ids[s] for s in ("<|im_end|>", "<|endoftext|>") if s in tok.ids}
        self.long: dict[str, list] = {}
        self.casses: list[str] = []                 # mesures dont le texte est cassé (vide ou « !!! ») : invalides

    def _stats_cache(self):
        s = self.m.experts.stats()
        return s["trouves"], s["lus"]

    def couper_long(self, cible: int) -> None:
        """Messages « long » et « suite » de banc.py avec le document coupé pour que « long » fasse ≈ cible jetons."""
        doc = _test("long")["messages"][0]["content"]

        def messages(nom, n):
            m = [dict(x) for x in _test(nom)["messages"]]
            m[0]["content"] = doc[:n]
            return m

        bas, haut = 0, len(doc)
        while haut - bas > 16:                       # dichotomie sur le nombre de caractères gardés
            milieu = (bas + haut) // 2
            if len(self.tok.encoder(self.gab.rendre(messages("long", milieu), reflexion=False))) < cible:
                bas = milieu
            else:
                haut = milieu
        self.long = {"long": messages("long", bas), "suite": messages("suite", bas)}

    def ids(self, nom: str) -> list[int]:
        messages = self.long.get(nom) or _test(nom)["messages"]
        return self.tok.encoder(self.gab.rendre(messages, reflexion=False))

    def generer(self, nom: str, jetons: int, etiquette: str) -> dict:
        """Génère `jetons` mots pour le test `nom` (prompt repris si possible) ; mesure prompt et génération."""
        ids = self.ids(nom)
        ech = Echantillonnage(temperature=0.0)
        t0 = time.perf_counter()
        tr0, lu0 = self._stats_cache()
        temps, sortie = [], []
        it = self.gen.generer(ids, jetons, ech, arret=set())
        premier = next(it)
        t_prompt = time.perf_counter() - t0
        reutilises = self.gen.reutilises
        tr1, lu1 = self._stats_cache()
        sortie.append(premier)
        t = time.perf_counter()
        for j in it:
            u = time.perf_counter()
            temps.append(u - t)
            t = u
            sortie.append(j)
        tr2, lu2 = self._stats_cache()
        demandes = (tr2 - tr1) + (lu2 - lu1)
        ms = [1000 * x for x in temps]
        r = {
            "etiquette": etiquette, "test": nom, "jetons_prompt": len(ids), "reutilises": reutilises,
            "prompt_s": round(t_prompt, 2), "prompt_jetons_par_s": round((len(ids) - reutilises) / t_prompt, 1),
            "prompt_experts_lus": lu1 - lu0,
            "jetons": len(sortie), "ms_mediane": round(statistics.median(ms), 1) if ms else None,
            "ms_moyenne": round(statistics.fmean(ms), 1) if ms else None,
            "ms_p90": round(float(np.percentile(ms, 90)), 1) if ms else None,
            "ms_max": round(max(ms), 1) if ms else None,
            "jetons_par_s": round(1000 / statistics.fmean(ms), 2) if ms else None,
            "taux_cache": round((tr2 - tr1) / demandes, 3) if demandes else None,
            "lus_par_jeton": round((lu2 - lu1) / max(1, len(sortie) - 1), 1),
            "texte": self.tok.decoder(sortie)[:160],
        }
        r["texte_casse"] = texte_casse(self.tok.decoder(sortie))
        if r["texte_casse"]:
            self.casses.append(f"{etiquette} {nom}")
        print(f"{etiquette:22s} {nom:8s} prompt {len(ids):5d} j ({reutilises:5d} repris) en {r['prompt_s']:6.2f} s"
              f" ({r['prompt_experts_lus']:5d} experts lus) | génération {r['ms_mediane']!s:>6} ms/j (méd.)"
              f" (p90 {r['ms_p90']}, max {r['ms_max']}) {r['jetons_par_s']!s:>6} j/s | cache {r['taux_cache']} | {r['lus_par_jeton']} lus/j", flush=True)
        return r


def _architecture(chemin: str) -> str:
    """general.architecture du modèle (en-tête seulement)."""
    from lumen_moteur.gguf import ouvrir
    try:
        return str(ouvrir(Path(chemin).expanduser(), leger=True).meta.get("general.architecture", ""))
    except (OSError, ValueError):
        return ""


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modele", default=MODELE)
    p.add_argument("--budget", type=float, default=None, help="Gio réservés au cache d'experts (défaut du moteur)")
    p.add_argument("--jetons", type=int, default=64, help="mots générés par mesure")
    p.add_argument("--sans-long", action="store_true", help="sauter la lecture du long prompt")
    p.add_argument("--passes", type=int, default=2, help="passes de mesure cache chaud")
    p.add_argument("--long", type=int, default=2300, help="jetons du long prompt")
    p.add_argument("--json", help="fichier où écrire les résultats")
    p.add_argument("--calibrer", action="store_true", help="écrire le profil d'usage des experts (préchauffage)")
    p.add_argument("--sans-prechauffage", action="store_true", help="ne pas préchauffer le cache d'experts")
    p.add_argument("--memoire", choices=("rapide", "econome"), default="rapide", help="réglage de mémoire du moteur")
    a = p.parse_args()
    if a.calibrer and _architecture(a.modele) == "qwen35moe":
        # Lot G1 : Qwen3.5 à experts (architecture F) : son propre outil, même profil (moteur/profils/<nom>.npy)
        import subprocess
        commande = [sys.executable, str(ICI / "outils" / "mesure_g1.py"), "--modele", str(Path(a.modele).expanduser()),
                    "--memoire", a.memoire, "--calibrer", "48"] + ([] if a.budget is None else ["--budget", str(a.budget)])
        raise SystemExit(subprocess.call(commande))

    t0 = time.perf_counter()
    kw = {"memoire": a.memoire} if a.budget is None else {"budget_experts_gio": a.budget, "memoire": a.memoire}
    modele = Modele(str(Path(a.modele).expanduser()), **kw)
    tok, gab = Tokeniseur(modele.meta), Gabarit(modele.meta)
    modele.charger(journal=lambda s: print(s, flush=True), prechauffer=not (a.sans_prechauffage or a.calibrer))
    if a.calibrer:
        calibrer(modele, tok, gab, 128)
        return
    charge_s = time.perf_counter() - t0
    print(f"chargé en {charge_s:.1f} s | {memoire()} | cache d'experts : {modele.experts.stats()['places']} places",
          flush=True)
    pr = Profil(modele, tok, gab)
    resultats = {"date": datetime.now().isoformat(timespec="seconds"), "chargement_s": round(charge_s, 1),
                 "modele": Path(a.modele).name, "memoire_mode": a.memoire, "budget_gio": modele.budget_experts_gio,
                 "places": modele.experts.stats()["places"], "mesures": []}
    R = resultats["mesures"]
    if not a.sans_long:
        pr.couper_long(a.long)
        R.append(pr.generer("long", a.jetons, "long (cache froid)"))
        R.append(pr.generer("suite", 16, "suite (reprise)"))
    else:
        R.append(pr.generer("court", a.jetons, "court (cache froid)"))
    # Échauffement puis mesures « cache chaud » sur des questions différentes
    R.append(pr.generer("histoire", max(a.jetons, 96), "échauffement"))
    for i in range(a.passes):
        R.append(pr.generer("code", a.jetons, f"chaud {i + 1}"))
        R.append(pr.generer("court", a.jetons, f"chaud {i + 1}"))
    resultats["memoire"] = memoire()
    chaud = [r for r in R if r["etiquette"].startswith("chaud")]
    resultats["chaud_ms_mediane"] = round(statistics.median(r["ms_mediane"] for r in chaud), 1)
    resultats["chaud_jetons_par_s"] = round(statistics.fmean(r["jetons_par_s"] for r in chaud), 2)
    print(f"\nCACHE CHAUD : {resultats['chaud_jetons_par_s']} jetons/s (médiane {resultats['chaud_ms_mediane']} ms/j)"
          f" | mémoire {resultats['memoire']}")
    resultats["textes_casses"] = pr.casses
    if a.json:
        Path(a.json).write_text(json.dumps(resultats, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"→ {a.json}")
    if pr.casses:
        raise SystemExit(f"ÉCHEC : texte cassé (vide ou « !!! ») pour {', '.join(pr.casses)} : mesures invalides")


if __name__ == "__main__":
    main()
