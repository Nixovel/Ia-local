# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Vérifie que notre moteur calcule comme le vrai Strata : mêmes questions, mode déterministe (le mot le plus probable),
puis comparaison des 32 premiers mots et de leurs probabilités avec la référence relevée par outils/banc.py. Ou, avec
--llamacpp, contre un relevé de outils/reference_llamacpp.py (llama-server d'Ollama : Qwen4-35B-A3B, décembre 2026).

  .venv/bin/python outils/verifier.py                    (tests « court », « histoire », « code »)
  .venv/bin/python outils/verifier.py --tests court --mots 32
  .venv/bin/python outils/verifier.py --modele ~/modeles-geants/qwen4-…-00001-of-00002.gguf --llamacpp mesures/llamacpp-….json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

ICI = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ICI))
sys.path.insert(0, str(ICI / "outils"))

from banc import TESTS  # noqa: E402
from lumen_moteur.gabarit import Gabarit  # noqa: E402
from lumen_moteur.modele import Modele  # noqa: E402
from lumen_moteur.tokeniseur import Tokeniseur  # noqa: E402

MODELE = "~/modeles-geants/flash-next-q2_0/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-Q2_0-00001-of-00002.gguf"


def log_softmax(z: np.ndarray) -> np.ndarray:
    z = z.astype(np.float64)
    m = z.max()
    return z - m - np.log(np.exp(z - m).sum())


def contre_llamacpp(a) -> None:
    """--llamacpp FICHIER : contre un relevé de outils/reference_llamacpp.py (llama-server, déterministe, jetons du
    prompt et log-probabilités) : notre tokeniseur sur son prompt rendu, puis, sur SES jetons de prompt, chaque mot et
    sa log-probabilité, en suivant son chemin après un écart (critère de docs/multiplateforme.md § 11 : au moins 90 %
    de mots identiques, chaque écart une quasi-égalité chez la référence, écart moyen < 0,05)."""
    donnees = json.loads(Path(a.llamacpp).read_text(encoding="utf-8"))
    modele = Modele(str(Path(a.modele).expanduser()), memoire=a.memoire)
    tok = Tokeniseur(modele.meta)
    modele.charger()
    total = pareils = quasi = 0
    tous_ecarts = []
    for r in donnees["tests"]:
        if r["id"] not in a.tests:
            continue
        nos_ids = tok.encoder(r["prompt_rendu"])
        meme_tok = nos_ids == r["ids_prompt"] or nos_ids == r["ids_prompt"][1:]
        etat = modele.etat_neuf()
        t0 = time.perf_counter()
        logits = modele.avancer(r["ids_prompt"], etat)
        t_prompt = time.perf_counter() - t0
        ecarts, pareil, n = [], 0, 0
        for i, attendu in enumerate(r["logprobs"][: a.mots]):
            lp = log_softmax(np.array(logits[-1]))
            choisi = int(np.argmax(lp))
            ref_id = int(attendu["id"])
            n += 1
            if choisi == ref_id:
                pareil += 1
                ecarts.append(abs(float(lp[choisi]) - attendu["logprob"]))
            else:
                ref_lp = {t: v for t, v in attendu["top"]}
                notre = tok.decoder([choisi])
                proche = notre in ref_lp and attendu["logprob"] - ref_lp[notre] < 0.3
                quasi += proche
                print(f"   mot {i} : nous {notre!r} ({lp[choisi]:.3f}) | llama.cpp {attendu['jeton']!r} "
                      f"({attendu['logprob']:.3f}){' — quasi-égalité' if proche else ''}")
            logits = modele.avancer([ref_id], etat)
        total += n
        pareils += pareil
        tous_ecarts += ecarts
        print(f"{r['id']:9s} prompt {len(r['ids_prompt'])} jetons (tokeniseur {'identique' if meme_tok else 'DIFFÉRENT'}) "
              f"lu en {t_prompt:.1f} s | {pareil}/{n} mots identiques | écart moyen {np.mean(ecarts):.4f}")
        mx.clear_cache()
    print(f"TOTAL {pareils}/{total} mots identiques, {quasi} quasi-égalités, écart moyen {np.mean(tous_ecarts):.4f}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--modele", default=MODELE)
    p.add_argument("--llamacpp", help="relevé de outils/reference_llamacpp.py (jetons du prompt, log-probabilités)")
    p.add_argument("--memoire", default="rapide", choices=("rapide", "econome"))
    p.add_argument("--reference", help="mesures de référence relevées par banc.py --logprobs (par défaut : le plus "
                                       "récent strata-reference-*.json ; llama.cpp pour CYBER-FROST)")
    p.add_argument("--tests", nargs="*", default=["court", "histoire", "code"])
    p.add_argument("--mots", type=int, default=32)
    a = p.parse_args()
    if a.llamacpp:
        a.tests = a.tests if a.tests != ["court", "histoire", "code"] else ["court", "histoire", "code", "long"]
        contre_llamacpp(a)
        return

    ref_chemin = Path(a.reference) if a.reference else sorted((ICI / "mesures").glob("strata-reference-*.json"))[-1]
    donnees = json.loads(ref_chemin.read_text(encoding="utf-8"))
    ref = {t["id"]: t for t in donnees["tests"]}
    qui = donnees.get("nom", "référence")[:14]
    print(f"référence : {ref_chemin.name}")

    modele = Modele(str(Path(a.modele).expanduser()))
    tok, gab = Tokeniseur(modele.meta), Gabarit(modele.meta)
    modele.charger()

    for test in TESTS:
        if test["id"] not in a.tests:
            continue
        r = ref[test["id"]]
        ids = tok.encoder(gab.rendre(test["messages"], reflexion=False))
        etat = modele.etat_neuf()
        t0 = time.perf_counter()
        logits = modele.avancer(ids, etat)
        t_prompt = time.perf_counter() - t0
        nos, ecarts, pareil = [], [], 0
        t1 = time.perf_counter()
        for i in range(min(a.mots, len(r["logprobs"]))):
            lp = log_softmax(np.array(logits[-1]))
            choisi = int(np.argmax(lp))
            texte = tok.decoder([choisi])
            attendu = r["logprobs"][i]
            if texte == attendu["jeton"]:
                pareil += 1
                ecarts.append(abs(float(lp[choisi]) - attendu["logprob"]))
            else:
                top = [(tok.decoder([int(j)]), round(float(lp[j]), 3)) for j in np.argsort(-lp)[:3]]
                print(f"   mot {i} : nous {texte!r} ({lp[choisi]:.3f}) | {qui} {attendu['jeton']!r} ({attendu['logprob']:.3f}) "
                      f"| notre top {top} | top {qui} {[(x, round(y, 3)) for x, y in attendu['top'][:3]]}")
            nos.append(choisi)
            # On suit le chemin de Strata pour comparer mot à mot, même après une divergence
            suivant = tok.encoder(attendu["jeton"]) if texte != attendu["jeton"] else [choisi]
            logits = modele.avancer(suivant[:1], etat)
        dt = time.perf_counter() - t1
        print(f"{test['id']:9s} prompt {len(ids)} jetons lu en {t_prompt:.1f} s | {pareil}/{len(nos)} mots identiques à {qui}"
              f" | écart moyen de log-probabilité {np.mean(ecarts) if ecarts else float('nan'):.4f}"
              f" | {len(nos) / dt:.1f} jetons/s")
        print(f"   nous   : {tok.decoder(nos)!r}")
        attendu_texte = (r.get("reflexion") or "") + r["texte"]       # modèles qui réfléchissent toujours
        print(f"   {qui} : {attendu_texte[:len(tok.decoder(nos)) + 20]!r}")
        mx.clear_cache()


if __name__ == "__main__":
    main()
