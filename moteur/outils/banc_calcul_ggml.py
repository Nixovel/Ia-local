# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Banc du lot C2 (docs/multiplateforme.md § 11) : coût de construction plus lancement d'un graphe de GÉNÉRATION
(un jeton) écrit contre l'interface F et calculé par F-ggml sur le PROCESSEUR (jamais une puce graphique).

  .venv/bin/python outils/banc_calcul_ggml.py                                     (≈ 10 s)
  .venv/bin/python outils/banc_calcul_ggml.py --couches 28 --fils 1,2 --json mesures/ggml-c2-AAAAMMJJ.json

Le modèle : N couches d'un petit transformeur de type llama (rms_norm, projections q/k/v, RoPE neox, écriture du
cache KV par set_rows, attention sur une FENÊTRE FIXE du cache avec positions (masque calculé dans le graphe),
projection de sortie, FFN SwiGLU), poids Q8_0 minuscules (largeur 64) : le calcul ne pèse presque rien, on mesure
le cadre (Python, ctypes, fil de calcul, ordonnanceur).
  sans rejeu   l'étape Python construit le graphe à chaque jeton (F paresseux, puis vers_numpy)
  rejoué       F.rejouable(etape) : graphe tracé une fois ; à chaque jeton : 2 entrées (jeton, position),
               rebranchement, calcul dans le fil de calcul, lecture des logits
  Mesures par jeton (médianes) : appel (rend la main), total (logits lus), calcul (temps passé dans le fil de calcul,
  ordonnanceur compris), cadre = total − calcul. Critère du lot C2 : construction + lancement < 1 ms.
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ICI = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ICI))

from lumen_moteur.calcul.ggml.calcul import CalculGgml  # noqa: E402


def q8_0(rng, sorties: int, entrees: int) -> np.ndarray:
    v = (rng.standard_normal((sorties, entrees)) * 0.05).astype(np.float32).reshape(-1, 32)
    d = (np.abs(v).max(axis=1) / 127).astype(np.float32)
    q = np.round(v / d[:, None]).astype(np.int8)
    return np.concatenate([d.astype("<f2").view(np.uint8).reshape(-1, 2), q.view(np.uint8)], axis=1).reshape(-1)


class Mini:
    """Petit transformeur de type llama écrit contre F (poids Q8_0 aléatoires, cache KV f16)."""

    def __init__(self, F, couches: int, d: int = 64, tetes: int = 2, tetes_kv: int = 1, dim_tete: int = 32,
                 ffn: int = 128, vocab: int = 512, capacite: int = 256):
        self.F, self.n, self.d, self.h, self.hkv, self.hd = F, couches, d, tetes, tetes_kv, dim_tete
        self.ffn, self.vocab, self.cap = ffn, vocab, capacite
        r = np.random.default_rng(20261126)

        def w(s, e):
            return F.poids_octets(q8_0(r, s, e), "Q8_0", (s, e))

        def un(n):
            return F.entree(np.ones(n, np.float32))

        self.emb, self.norme, self.sortie = w(vocab, d), un(d), w(vocab, d)
        self.couches = [dict(na=un(d), wq=w(tetes * dim_tete, d), wk=w(tetes_kv * dim_tete, d),
                             wv=w(tetes_kv * dim_tete, d), wo=w(d, tetes * dim_tete), nf=un(d), wg=w(ffn, d),
                             wu=w(ffn, d), wd=w(d, ffn)) for _ in range(couches)]

    def caches(self):
        F = self.F
        return ([F.cache_kv(self.cap, self.hkv * self.hd, "f16") for _ in range(self.n)],
                [F.cache_kv(self.cap, self.hkv * self.hd, "f16") for _ in range(self.n)])

    def etape(self, ids, pos, K, V):
        """T jetons (ids et pos : (T,) i32) : rend (logits (T, vocab), caches K, caches V)."""
        F, h, hkv, hd, cap = self.F, self.h, self.hkv, self.hd, self.cap
        K, V = list(K), list(V)
        T = F.forme(ids)[0]
        x = F.get_rows(self.emb, ids)
        echelle = 1.0 / math.sqrt(hd)
        for l, c in enumerate(self.couches):
            a = F.rms_norm(x, c["na"])
            q = F.rope(F.reshape(F.lin(a, c["wq"]), (T, h, hd)), pos, dims=hd, mode="neox")
            k = F.rope(F.reshape(F.lin(a, c["wk"]), (T, hkv, hd)), pos, dims=hd, mode="neox")
            K[l] = F.set_rows(K[l], pos, F.reshape(k, (T, hkv * hd)))
            V[l] = F.set_rows(V[l], pos, F.lin(a, c["wv"]))
            kk = F.reshape(K[l], (cap, hkv, hd))                      # fenêtre fixe : tout le cache
            vv = F.reshape(V[l], (cap, hkv, hd))
            o = F.attention(q, kk, vv, echelle=echelle, pos_q=pos)    # places non écrites : cachées (pos_k > pos_q)
            x = F.add(x, F.lin(F.reshape(o, (T, h * hd)), c["wo"]))
            f = F.rms_norm(x, c["nf"])
            x = F.add(x, F.lin(F.swiglu(F.lin(f, c["wg"]), F.lin(f, c["wu"])), c["wd"]))
        return F.lin(F.rms_norm(x, self.norme), self.sortie), K, V


def mesurer(F, m: Mini, jetons: int, rejeu: bool) -> dict:
    K, V = m.caches()
    etape = F.rejouable(m.etape) if rejeu else m.etape
    appels, totaux, calculs = [], [], []
    for i in range(jetons):
        t0 = time.perf_counter()
        ids = F.entree(np.array([i % m.vocab], np.int32))
        pos = F.entree(np.array([i % m.cap], np.int32))
        logits, K, V = etape(ids, pos, K, V)
        t1 = time.perf_counter()
        F.vers_numpy(logits)
        t2 = time.perf_counter()
        appels.append(t1 - t0)
        totaux.append(t2 - t0)
        calculs.append(F.m.travailleur.dernier.duree)
        if (i + 1) % m.cap == 0:
            K, V = m.caches()
    debut = min(10, jetons // 4)                                       # le premier jeton trace le graphe
    med = lambda xs: round(statistics.median(xs[debut:]) * 1e6, 1)
    sortie = {"appel_us": med(appels), "total_us": med(totaux), "calcul_us": med(calculs),
              "cadre_us": round(med(totaux) - med(calculs), 1), "premier_jeton_us": round(totaux[0] * 1e6, 1)}
    if rejeu:
        trace = next(iter(etape.traces.values()))
        sortie["noeuds_ggml"] = trace.n_noeuds
        sortie["tracages"] = etape.tracages
    return sortie


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Coût d'un graphe de génération F-ggml (processeur seulement).")
    ap.add_argument("--couches", type=int, default=28)
    ap.add_argument("--fils", default="1,2")
    ap.add_argument("--jetons", type=int, default=300)
    ap.add_argument("--json", help="fichier de mesures à écrire (moteur/mesures/…)")
    a = ap.parse_args(argv)
    fils = [int(f) for f in a.fils.split(",")]
    F = CalculGgml(fils=fils[0])
    m = Mini(F, a.couches)
    resultats = {}
    for n in fils:
        F.regler_fils(n)
        r = {"sans_rejeu": mesurer(F, m, max(30, a.jetons // 10), False), "rejoue": mesurer(F, m, a.jetons, True)}
        resultats[f"fils={n}"] = r
        print(f"{n} fil(s) : sans rejeu {r['sans_rejeu']['total_us']} µs/jeton ; rejoué : appel "
              f"{r['rejoue']['appel_us']} µs, total {r['rejoue']['total_us']} µs (calcul "
              f"{r['rejoue']['calcul_us']} µs, cadre {r['rejoue']['cadre_us']} µs), {r['rejoue']['noeuds_ggml']} nœuds")
    if a.json:
        res = {"date": datetime.now().isoformat(timespec="seconds"), "machine": platform.machine(),
               "processeur": F.m.description, "python": platform.python_version(), "lot": "C2",
               "conditions": "nice -n 19, au plus 2 fils (mesures de la puce graphique en cours ailleurs)",
               "modele": {"couches": a.couches, "d": m.d, "tetes": m.h, "tetes_kv": m.hkv, "dim_tete": m.hd,
                          "ffn": m.ffn, "vocab": m.vocab, "fenetre_kv": m.cap, "poids": "Q8_0", "cache": "f16"},
               "jetons": a.jetons, "mesures": resultats,
               "critere": "construction + lancement d'un graphe de génération réutilisé < 1 ms (total_us rejoué)"}
        Path(a.json).write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"→ {a.json}")
    F.m.fermer()
    return 0


if __name__ == "__main__":
    sys.exit(main())
