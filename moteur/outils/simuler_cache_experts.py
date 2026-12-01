# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Simulation hors ligne du cache d'experts (lot G1) sur une trace réelle de routage (outils/mesure_g1.py --trace) :
taux de réussite de plusieurs politiques de remplacement pour un nombre de places donné, et précision de
l'anticipation (routeur de la couche l + 1 appliqué à l'entrée du MoE de la couche l, --predictions).

  .venv/bin/python outils/simuler_cache_experts.py TRACE.npz --places 3000 3500 4000 --classes 0-3 4-59
      --classes : couches de chaque classe du cache (chaque classe a ses places, au prorata de ses couches, comme
                  experts_ssd.ExpertsSSD avec des experts de même taille dans la classe)

Politiques : lru (celle du moteur) ; lfu (fréquence, vieillie de moitié tous les N accès) ; mixte (LRU dont le
remplacé est, parmi les 8 plus anciens, le moins fréquent).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import OrderedDict

import numpy as np


def charger(chemin: str):
    z = np.load(chemin)
    couches, longueurs, choix = z["couches"], z["longueurs"], z["choix"]
    acces, i = [], 0
    for l, n in zip(couches, longueurs):
        acces.append((int(l), choix[i : i + n]))
        i += n
    pred = list(zip(z["pred_couches"].tolist(), z["pred"])) if "pred" in z else []
    return acces, pred


def simuler(acces, places: int, politique: str, demi_vie: int = 20000) -> float:
    od, freq, trouves, total, horloge = OrderedDict(), {}, 0, 0, 0
    for l, ids in acces:
        for e in np.unique(ids):
            cle = (l, int(e))
            total += 1
            horloge += 1
            freq[cle] = freq.get(cle, 0.0) + 1.0
            if politique == "lfu" and horloge % demi_vie == 0:
                for k in freq:
                    freq[k] *= 0.5
            if cle in od:
                trouves += 1
                od.move_to_end(cle)
                continue
            if len(od) >= places:
                if politique == "lru":
                    od.popitem(last=False)
                elif politique == "lfu":
                    victime = min(od, key=lambda k: freq[k])
                    del od[victime]
                else:                                        # mixte
                    vieux = [k for _, k in zip(range(8), od)]
                    del od[min(vieux, key=lambda k: freq[k])]
            od[cle] = True
    return trouves / max(total, 1)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("trace")
    p.add_argument("--places", type=int, nargs="+", required=True, help="places au total (toutes classes)")
    p.add_argument("--classes", nargs="+", default=None, help="« 0-3 4-59 » : couches de chaque classe")
    p.add_argument("--politiques", nargs="+", default=["lru", "mixte", "lfu"])
    p.add_argument("--json")
    a = p.parse_args()
    acces, pred = charger(a.trace)
    couches = sorted({l for l, _ in acces})
    groupes = [couches]
    if a.classes:
        groupes = []
        for c in a.classes:
            d, f = (int(v) for v in c.split("-"))
            groupes.append([l for l in couches if d <= l <= f])
    sortie = {"trace": a.trace, "acces": len(acces), "taux": {}}
    for n in a.places:
        for pol in a.politiques:
            trouves = total = 0
            for g in groupes:
                sous = [(l, ids) for l, ids in acces if l in g]
                k = int(n * len(g) / len(couches))
                t = simuler(sous, k, pol)
                m = sum(len(np.unique(ids)) for _, ids in sous)
                trouves += t * m
                total += m
            sortie["taux"][f"{pol}@{n}"] = round(trouves / max(total, 1), 4)
            print(f"{pol:6s} {n:6d} places : {100 * trouves / max(total, 1):.1f} %", flush=True)
    if pred:
        # précision de la prédiction : pour chaque (couche, prédits), les k vrais experts de cette couche au jeton suivant
        vrais = {}
        vus = {}
        for l, ids in acces:
            if len(ids) == 1:
                vus.setdefault(l, []).append(set(int(e) for e in ids[0]))
        rangs = {}
        rappel = {}
        for l, P in pred:
            i = rangs.get(l, 0)
            rangs[l] = i + 1
            if l not in vus or i >= len(vus[l]):
                continue
            v = vus[l][i]
            for r in (4, 8, 10, 16):
                rappel.setdefault(r, []).append(len(v & set(int(x) for x in P[:r])) / len(v))
        sortie["rappel_prediction"] = {r: round(float(np.mean(x)), 3) for r, x in rappel.items()}
        print("rappel des vrais experts dans les r premiers prédits :", sortie["rappel_prediction"])
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(sortie, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    sys.exit(main())
