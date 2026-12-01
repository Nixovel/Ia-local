# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
MTP (lot M1 de docs/multiplateforme.md) sur un vrai modèle, dans un créneau puce : justesse et vitesse de notre moteur
avec et sans MTP, puis Ollama avec et sans MTP remesuré juste après, dans les mêmes conditions. Un seul modèle chargé à
la fois : la phase « moteur » et la phase « ollama » sont deux lancements (deux processus) l'un après l'autre.

  .venv/bin/python outils/mesure_mtp.py moteur --modele hf.co/mradermacher/Qwen3.8-9B-Distill-uncensored-heretic-GGUF:Q6_K
  .venv/bin/python outils/mesure_mtp.py ollama --completer mesures/mtp-<modèle>-<date>.json
  … --tests court histoire code long suite      (défaut : les cinq de R0)
  … --passes 2                                   (moteur : la meilleure vitesse de chaque mode ; la 1re chauffe)

Moteur (F-mlx, cache KV f16, contexte 8 192) : pour chaque test, le prompt EXACT rendu par Ollama (R0, prompt_rendu),
puis la réponse en mode déterministe (température 0) jusqu'au jeton d'arrêt ou au num_predict de R0, par
GenerateurLumen sans MTP (mtp="non") puis avec (n automatique). On relève : les jetons (les deux modes doivent donner
EXACTEMENT les mêmes), le texte et son plus long préfixe commun avec celui d'Ollama (R0, « tests »), la vitesse de
génération ((jetons − 1) / temps depuis le premier jeton, comme banc.py) et le taux d'acceptation du brouillon.
Ollama : réglages « gpu » et « gpu_mtp » de R0 (num_ctx 16 384, num_batch 256, draft_num_predict 4 ; flash attention
et cache q8_0 du plist), mêmes messages, une requête de mise en route, puis keep_alive 0. Rapports : moteur / Ollama.

Garde-fous : refusé sans le verrou ~/.lumen/moteur/creneau-puce.verrou posé par nous (texte « lot M1 » ou « lot O3a ») ; refusé si un
autre gros modèle est chargé (Ollama, llama-server, moteur de Lumen) ; mémoire disponible relevée
(kern.memorystatus_level) et refus sous MEMOIRE_MIN_GO (27B : 22 Go).
"""
from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ICI = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ICI))
sys.path.insert(0, str(ICI / "outils"))

VERROU = Path("~/.lumen/moteur/creneau-puce.verrou").expanduser()
MARQUES = ("lot M1", "lot O3a")      # verrou posé par l'un de ces lots
TESTS = ("court", "histoire", "code", "long", "suite")
MAX = {"court": 300, "histoire": 500, "code": 600, "long": 120, "suite": 120}      # num_predict de R0 (banc.py)


def disponible_go() -> float:
    niveau = int(subprocess.run(["sysctl", "-n", "kern.memorystatus_level"], capture_output=True, text=True).stdout)
    total = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout)
    return round(total * niveau / 100 / 1e9, 1)


def conditions() -> dict:
    autres = subprocess.run(["pgrep", "-fl", "[r]eference_llamacpp|[l]lama-server|[l]umen_moteur --modele|ollama runner"],
                            capture_output=True, text=True).stdout.strip()
    return {"heure": f"{datetime.now():%H:%M:%S}", "disponible_go": disponible_go(), "autres_modeles": autres,
            "charge_1min": round(__import__("os").getloadavg()[0], 2)}


def garde_fous(min_go: float) -> dict:
    contenu = VERROU.read_text(errors="replace") if VERROU.exists() else ""
    if not any(m in contenu for m in MARQUES):
        raise SystemExit(f"créneau puce : le verrou {VERROU} doit être posé par le lot M1 ou O3a ({contenu.strip()!r})")
    c = conditions()
    if c["autres_modeles"]:
        raise SystemExit(f"un autre modèle est chargé : {c['autres_modeles']}")
    if c["disponible_go"] < min_go:
        raise SystemExit(f"{c['disponible_go']} Go disponibles, {min_go} demandés")
    return c


def prefixe_commun(a: str, b: str) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


# ---------------------------------------------------------------------------------------------------------------
# Moteur

def phase_moteur(a) -> Path:
    import numpy as np
    import verifier_r0 as V
    from lumen_moteur import architectures, calcul, outils_appel
    from lumen_moteur.generateur import GenerateurLumen
    from lumen_moteur.gguf import ouvrir
    from lumen_moteur.serveur import Echantillonnage
    from lumen_moteur.tokeniseur import Tokeniseur

    chemin_ref = V.trouver(a.modele)
    ref = json.loads(chemin_ref.read_text(encoding="utf-8"))
    gguf = V.fichier_gguf(ref)
    taille_go = gguf.stat().st_size / 1e9
    avant = garde_fous(22.0 if taille_go > 12 else 12.0)
    F = calcul.charger("mlx")
    g = ouvrir(gguf)
    t0 = time.perf_counter()
    arch = architectures.ouvrir(g, F, architectures.Plan(contexte=8192, type_kv="f16"))
    charge_s = time.perf_counter() - t0
    if arch.mtp is None:
        raise SystemExit(f"{gguf.name} : pas de tête MTP ({getattr(arch, 'mtp_raison', '')})")
    tok = Tokeniseur(g.meta)
    arret = set(outils_appel.analyseur(g.meta, tok).arrets)
    tests = {t["id"]: t for t in ref["tests"]}
    ech = Echantillonnage(temperature=0)
    sortie = {"titre": "MTP (lot M1) : moteur de Lumen avec et sans MTP, puis Ollama remesuré", "modele": ref["modele"],
              "reference": chemin_ref.name, "gguf": str(gguf), "date": datetime.now().isoformat(timespec="seconds"),
              "machine": ref.get("reglages", {}).get("machine"), "backend": "mlx", "type_kv": "f16",
              "chargement_s": round(charge_s, 1), "conditions_avant": avant, "regler": list(a.regler or []),
              "moteur": {}}
    print(f"{gguf.name} chargé en {charge_s:.1f} s ; tête MTP couche {arch.mtp.couche}", flush=True)

    def generer(ids, n, mode):
        gen = GenerateurLumen(arch, "mesure", 8192, mtp=mode, journal=lambda *x: None)
        temps, jetons = [], []
        for j in gen.generer(ids, n, ech, arret):
            temps.append(time.perf_counter())
            jetons.append(j)
        r = gen.reglage
        vitesse = (len(jetons) - 1) / (temps[-1] - temps[0]) if len(jetons) > 1 and temps[-1] > temps[0] else None
        return jetons, vitesse, {"proposes": r.proposes, "acceptes": r.acceptes, "tours": r.tours,
                                 "n": dict(sorted({str(T - 1): c for T, c in r.mesures.items()}.items())),
                                 "ms_brouillon": r.resume()["ms_brouillon"],
                                 "ms_verification": r.resume()["ms_verification"]}

    # mise en route : noyaux compilés, tampons de MLX
    ids0, _ = V.ids_du_prompt(tok, tests["court"]["prompt_rendu"], tests["court"].get("jetons_prompt"))
    generer(ids0, 24, "non")
    generer(ids0, 24, "auto")
    for ident in a.tests:
        t = tests.get(ident)
        if t is None or not t.get("prompt_rendu"):
            print(f"   {ident} : absent de R0", flush=True)
            continue
        ids, note = V.ids_du_prompt(tok, t["prompt_rendu"], t.get("jetons_prompt"))
        n = int(t.get("num_predict") or MAX[ident])
        res = {"jetons_prompt": len(ids), "num_predict": n, "note": note, "passes": {"non": [], "auto": []}}
        jetons = {}
        for passe in range(a.passes):
            for mode in ("non", "auto"):
                js, v, stats = generer(ids, n, mode)
                if mode in jetons and jetons[mode] != js:
                    res.setdefault("instable", []).append(f"passe {passe} {mode}")
                jetons[mode] = js
                res["passes"][mode].append({"generation_par_s": round(v, 2) if v else None, "jetons": len(js),
                                            **({"mtp": stats} if mode == "auto" else {})})
        # le jeton d'arrêt final (« <|im_end|> ») ne fait pas partie du texte d'Ollama
        texte = {m: tok.decoder(js[:-1] if js and js[-1] in arret else js) for m, js in jetons.items()}
        ref_texte = t.get("texte") or ""
        meilleure = {m: max((p["generation_par_s"] or 0) for p in res["passes"][m]) for m in ("non", "auto")}
        st = res["passes"]["auto"][-1]["mtp"]
        res.update({
            "identique_avec_et_sans_mtp": jetons["non"] == jetons["auto"],
            "jetons_sortie": len(jetons["auto"]),
            "texte": texte["auto"],
            "prefixe_commun_avec_r0": {m: prefixe_commun(texte[m], ref_texte) for m in texte},
            "texte_r0_caracteres": len(ref_texte),
            "identique_a_r0": {m: texte[m] == ref_texte for m in texte},
            "generation_par_s": meilleure,
            "acceleration_mtp": round(meilleure["auto"] / meilleure["non"], 3) if meilleure["non"] else None,
            "acceptation": round(st["acceptes"] / st["proposes"], 4) if st["proposes"] else None,
        })
        sortie["moteur"][ident] = res
        print(f"   {ident:9s} {len(ids):5d} jetons lus, {res['jetons_sortie']:4d} écrits | sans MTP "
              f"{meilleure['non']:6.2f} j/s | avec {meilleure['auto']:6.2f} j/s (×{res['acceleration_mtp']}) | "
              f"acceptation {res['acceptation']} | identique {res['identique_avec_et_sans_mtp']} | préfixe R0 "
              f"{res['prefixe_commun_avec_r0']['auto']}/{len(ref_texte)} car.", flush=True)
    sortie["conditions_apres"] = conditions()
    arch.fermer()
    del arch
    gc.collect()
    MESURES = ICI / "mesures"
    chemin = Path(a.sortie) if a.sortie else MESURES / f"mtp-{V._court(ref['modele'])}-{datetime.now():%Y%m%d-%H%M%S}.json"
    chemin.write_text(json.dumps(sortie, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"   écrit : {chemin}", flush=True)
    return chemin


# ---------------------------------------------------------------------------------------------------------------
# Ollama

def phase_ollama(a) -> Path:
    import reference_ollama as R
    chemin = Path(a.completer)
    d = json.loads(chemin.read_text(encoding="utf-8"))
    ref = json.loads((ICI / "mesures" / d["reference"]).read_text(encoding="utf-8"))
    nom = d["modele"]
    raison = R.occupe()
    if raison:
        raise SystemExit(f"puce occupée : {raison}")
    d["conditions_ollama_avant"] = garde_fous(22.0 if "27B" in nom else 12.0)
    info = R.infos_modele(nom)
    n_car = ref["coupe_long"]["caracteres"]
    d["ollama"] = {}
    for config in ("gpu_mtp", "gpu"):
        options = R.options_chargement(info, config)
        cfg = d["ollama"][config] = {"options": options, "mesures": {}}
        try:
            cfg["chargement"] = {k: v for k, v in R.charger(nom, options).items() if k != "fichiers"}
            R.discuter(nom, R._test("court")["messages"], options, 16, ident="mise en route")
            for ident in a.tests:
                messages = R.messages_long(ident, n_car) if ident in ("long", "suite") else R._test(ident)["messages"]
                r = R.discuter(nom, messages, options, MAX[ident], ident=ident, think=False)
                cfg["mesures"][ident] = {k: r.get(k) for k in ("jetons_prompt", "jetons_sortie", "generation_par_s",
                                                               "jetons_par_s", "lecture_par_s", "fin")}
                cfg["mesures"][ident]["texte_identique_a_r0"] = r.get("texte") == next(
                    (t.get("texte") for t in ref["tests"] if t["id"] == ident), None)
                print(f"   ollama {config:8s} {ident:9s} {r.get('jetons_sortie')!s:>4} jetons | "
                      f"{r.get('generation_par_s')} j/s", flush=True)
        finally:
            R.decharger(nom)
    d["conditions_ollama_apres"] = conditions()
    rapports = {}
    for ident, m in d.get("moteur", {}).items():
        o = d["ollama"]
        om, os_ = (o.get("gpu_mtp", {}).get("mesures", {}).get(ident) or {}), (o.get("gpu", {}).get("mesures", {})
                                                                             .get(ident) or {})
        rapports[ident] = {
            "moteur_mtp": m["generation_par_s"]["auto"], "moteur_sans": m["generation_par_s"]["non"],
            "ollama_mtp": om.get("generation_par_s"), "ollama_sans": os_.get("generation_par_s"),
            "mtp_contre_ollama_mtp": round(m["generation_par_s"]["auto"] / om["generation_par_s"], 3)
            if om.get("generation_par_s") else None,
            "sans_contre_ollama_sans": round(m["generation_par_s"]["non"] / os_["generation_par_s"], 3)
            if os_.get("generation_par_s") else None,
            "mtp_contre_moteur_sans": m.get("acceleration_mtp")}
    d["rapports"] = rapports
    chemin.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    for ident, r in rapports.items():
        print(f"   {ident:9s} moteur MTP {r['moteur_mtp']} j/s | Ollama MTP {r['ollama_mtp']} j/s → "
              f"{r['mtp_contre_ollama_mtp']} | sans MTP : {r['moteur_sans']} / {r['ollama_sans']} → "
              f"{r['sans_contre_ollama_sans']} | ×{r['mtp_contre_moteur_sans']} sur notre moteur", flush=True)
    print(f"   complété : {chemin}", flush=True)
    return chemin


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("phase", choices=("moteur", "ollama"))
    p.add_argument("--modele", help="nom Ollama (sa référence R0 la plus récente)")
    p.add_argument("--completer", help="phase ollama : le fichier mtp-*.json de la phase moteur")
    p.add_argument("--tests", nargs="*", default=list(TESTS))
    p.add_argument("--passes", type=int, default=2)
    p.add_argument("--sortie")
    p.add_argument("--regler", nargs="*", default=[], help="réglages module.CONSTANTE=valeur (mesures, lot O3a)")
    a = p.parse_args()
    for spec in a.regler:
        import importlib
        cle, val = spec.split("=", 1)
        mod, nom = cle.rsplit(".", 1)
        setattr(importlib.import_module(mod), nom, eval(val))
    if a.phase == "moteur":
        if not a.modele:
            p.error("--modele")
        phase_moteur(a)
    else:
        if not a.completer:
            p.error("--completer")
        phase_ollama(a)


if __name__ == "__main__":
    main()
