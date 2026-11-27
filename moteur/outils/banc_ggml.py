# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Banc du coût de ctypes et du lancement des graphes ggml (lot S3 ; chiffres pour le lot C2, docs/multiplateforme.md
§ 11 et § 13), sur le PROCESSEUR seulement (backend CPU de ggml, jamais une puce graphique).

  .venv/bin/python outils/banc_ggml.py                         (≈ 20 s)
  .venv/bin/python outils/banc_ggml.py --couches 28 --fils 1,2,4 --json mesures/ggml-ctypes-2026-11-26.json

Mesures
  1. Un appel ctypes : fonction sans argument, à un pointeur, ggml_add (3 pointeurs, crée un nœud), ggml_rope_ext
     (13 arguments) ; à comparer à un appel de fonction Python vide.
  2. Un graphe de GÉNÉRATION (un jeton) de N couches d'un petit transformeur de type llama : rms_norm, projections
     q/k/v, rope, écriture du cache KV (set_rows), flash_attn_ext sur une fenêtre fixe du cache avec masque, sortie,
     FFN SwiGLU ; poids Q8_0 minuscules (largeur 64) pour que le calcul ne pèse presque rien : on mesure le cadre.
       construction    depuis Python : contexte, nœuds, graphe (nombre de nœuds, durée)
       reconstruit     construction + allocation (ggml_gallocr) + entrées + calcul, à chaque jeton
       réutilisé       graphe construit et alloué une fois ; à chaque jeton : 4 entrées écrites (jeton, position,
                       place dans le cache, masque) + ggml_backend_graph_compute + lecture des logits
       ordonnanceur    réutilisé, par ggml_backend_sched (reset, alloc_graph, entrées, calcul) : la voie multi-puces
     pour 1, 2 et 4 fils de calcul (ggml_backend_cpu_set_n_threads).
Critère du lot C2 : construction + lancement d'un graphe de génération de 28 couches réutilisé < 1 ms.
"""
from __future__ import annotations

import argparse
import ctypes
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

from lumen_moteur.calcul.ggml import _lib as L  # noqa: E402

G: L.Ggml


def _par_appel(f, n: int, repetitions: int = 5) -> float:
    """Meilleure durée par appel (ns) de f() répété n fois, sur `repetitions` séries."""
    meilleurs = []
    for _ in range(repetitions):
        t0 = time.perf_counter_ns()
        f(n)
        meilleurs.append((time.perf_counter_ns() - t0) / n)
    return min(meilleurs)


def banc_appels(be) -> dict:
    p = L.ggml_init_params(mem_size=G.ggml_tensor_overhead() * 20_000 + 1024, mem_buffer=None, no_alloc=True)
    ctx = G.ggml_init(p)
    a = G.ggml_new_tensor_1d(ctx, L.GGML_TYPE_F32, 64)
    x = G.ggml_new_tensor_3d(ctx, L.GGML_TYPE_F32, 64, 4, 1)
    pos = G.ggml_new_tensor_1d(ctx, L.GGML_TYPE_I32, 1)
    f_vide = G.ggml_time_us
    f_un = G.ggml_nelements
    f_add = G.ggml_add
    f_rope = G.ggml_rope_ext

    def python(n):
        def rien(_t):
            return 0
        for _ in range(n):
            rien(a)

    def vide(n):
        for _ in range(n):
            f_vide()

    def un(n):
        for _ in range(n):
            f_un(a)

    def add(n):
        for _ in range(n // 1000):
            G.ggml_reset(ctx)                  # le contexte se remplit : on le vide tous les 1000 nœuds
            b = G.ggml_new_tensor_1d(ctx, L.GGML_TYPE_F32, 64)
            for _ in range(1000):
                f_add(ctx, b, b)

    def rope(n):
        for _ in range(n // 1000):
            G.ggml_reset(ctx)
            y = G.ggml_new_tensor_3d(ctx, L.GGML_TYPE_F32, 64, 4, 1)
            q = G.ggml_new_tensor_1d(ctx, L.GGML_TYPE_I32, 1)
            for _ in range(1000):
                f_rope(ctx, y, q, None, 64, 2, 0, 10000.0, 1.0, 0.0, 1.0, 0.0, 0.0)

    sortie = {
        "fonction Python vide (référence)": _par_appel(python, 200_000),
        "ctypes, 0 argument (ggml_time_us)": _par_appel(vide, 200_000),
        "ctypes, 1 pointeur (ggml_nelements)": _par_appel(un, 200_000),
        "ctypes, ggml_add (3 pointeurs, crée un nœud)": _par_appel(add, 100_000),
        "ctypes, ggml_rope_ext (13 arguments)": _par_appel(rope, 100_000),
    }
    _ = (x, pos)
    G.ggml_free(ctx)
    return {k: round(v, 1) for k, v in sortie.items()}


class Modele:
    """Petit transformeur de type llama, poids Q8_0 aléatoires et cache KV f16, dans un tampon du backend."""

    def __init__(self, be, couches: int, d: int = 64, tetes: int = 2, tetes_kv: int = 1, dim_tete: int = 32,
                 ffn: int = 128, vocab: int = 512, capacite: int = 256):
        self.be, self.n, self.d, self.h, self.hkv, self.hd, self.ffn = be, couches, d, tetes, tetes_kv, dim_tete, ffn
        self.vocab, self.cap = vocab, capacite
        r = np.random.default_rng(20261126)
        n_t = 4 + couches * 11
        self.ctx = G.ggml_init(L.ggml_init_params(mem_size=G.ggml_tensor_overhead() * n_t, mem_buffer=None,
                                                  no_alloc=True))
        donnees = []

        def q8(sorties, entrees):
            t = G.ggml_new_tensor_2d(self.ctx, L.GGML_TYPE_Q8_0, entrees, sorties)
            v = (r.standard_normal((sorties, entrees)) * 0.05).astype(np.float32).reshape(-1, 32)
            dd = (np.abs(v).max(axis=1) / 127).astype(np.float32)
            q = np.round(v / dd[:, None]).astype(np.int8)
            donnees.append((t, np.concatenate([dd.astype("<f2").view(np.uint8).reshape(-1, 2), q.view(np.uint8)],
                                              axis=1).reshape(-1)))
            return t

        def f32(n):
            t = G.ggml_new_tensor_1d(self.ctx, L.GGML_TYPE_F32, n)
            donnees.append((t, np.ones(n, np.float32)))
            return t

        self.emb, self.norm_f, self.sortie = q8(vocab, d), f32(d), q8(vocab, d)
        self.couches = []
        for _ in range(couches):
            c = dict(norm_a=f32(d), wq=q8(tetes * dim_tete, d), wk=q8(tetes_kv * dim_tete, d),
                     wv=q8(tetes_kv * dim_tete, d), wo=q8(d, tetes * dim_tete), norm_f=f32(d), wg=q8(ffn, d),
                     wu=q8(ffn, d), wd=q8(d, ffn))
            for nom in ("K", "V"):
                t = G.ggml_new_tensor_2d(self.ctx, L.GGML_TYPE_F16, tetes_kv * dim_tete, capacite)
                donnees.append((t, np.zeros(tetes_kv * dim_tete * capacite, np.float16)))
                c[nom] = t
            self.couches.append(c)
        self.buf = G.ggml_backend_alloc_ctx_tensors(self.ctx, be)
        for t, a in donnees:
            G.ggml_backend_tensor_set(t, a.ctypes.data, 0, a.nbytes)

    def graphe(self):
        """Construit le graphe d'un jeton ; rend (contexte, graphe, entrées, logits)."""
        g, d, h, hkv, hd = G, self.d, self.h, self.hkv, self.hd
        n_max = 64 + 40 * self.n
        ctx = g.ggml_init(L.ggml_init_params(mem_size=g.ggml_tensor_overhead() * n_max +
                                             g.ggml_graph_overhead_custom(n_max, False), mem_buffer=None,
                                             no_alloc=True))
        tok = g.ggml_new_tensor_1d(ctx, L.GGML_TYPE_I32, 1)
        pos = g.ggml_new_tensor_1d(ctx, L.GGML_TYPE_I32, 1)
        place = g.ggml_new_tensor_1d(ctx, L.GGML_TYPE_I64, 1)
        masque = g.ggml_new_tensor_2d(ctx, L.GGML_TYPE_F16, self.cap, 1)
        for t in (tok, pos, place, masque):
            g.ggml_set_input(t)
        x = g.ggml_get_rows(ctx, self.emb, tok)
        echelle = 1.0 / math.sqrt(hd)
        rb = hkv * hd * 2                                           # octets d'une ligne du cache f16
        for c in self.couches:
            a = g.ggml_mul(ctx, g.ggml_rms_norm(ctx, x, 1e-6), c["norm_a"])
            q = g.ggml_reshape_3d(ctx, g.ggml_mul_mat(ctx, c["wq"], a), hd, h, 1)
            k = g.ggml_reshape_3d(ctx, g.ggml_mul_mat(ctx, c["wk"], a), hd, hkv, 1)
            v = g.ggml_mul_mat(ctx, c["wv"], a)
            q = g.ggml_rope_ext(ctx, q, pos, None, hd, L.GGML_ROPE_TYPE_NEOX, 0, 10000.0, 1.0, 0.0, 1.0, 0.0, 0.0)
            k = g.ggml_rope_ext(ctx, k, pos, None, hd, L.GGML_ROPE_TYPE_NEOX, 0, 10000.0, 1.0, 0.0, 1.0, 0.0, 0.0)
            kc = g.ggml_set_rows(ctx, c["K"], g.ggml_reshape_2d(ctx, k, hkv * hd, 1), place)
            vc = g.ggml_set_rows(ctx, c["V"], v, place)
            kv_k = g.ggml_view_3d(ctx, kc, hd, self.cap, hkv, rb, hd * 2, 0)    # ne [hd, cap, hkv]
            kv_v = g.ggml_view_3d(ctx, vc, hd, self.cap, hkv, rb, hd * 2, 0)
            qp = g.ggml_permute(ctx, q, 0, 2, 1, 3)                              # ne [hd, 1, h]
            o = g.ggml_flash_attn_ext(ctx, qp, kv_k, kv_v, masque, echelle, 0.0, 0.0)
            o = g.ggml_mul_mat(ctx, c["wo"], g.ggml_reshape_2d(ctx, o, h * hd, 1))
            x = g.ggml_add(ctx, x, o)
            f = g.ggml_mul(ctx, g.ggml_rms_norm(ctx, x, 1e-6), c["norm_f"])
            f = g.ggml_swiglu_split(ctx, g.ggml_mul_mat(ctx, c["wg"], f), g.ggml_mul_mat(ctx, c["wu"], f))
            x = g.ggml_add(ctx, x, g.ggml_mul_mat(ctx, c["wd"], f))
        x = g.ggml_mul(ctx, g.ggml_rms_norm(ctx, x, 1e-6), self.norm_f)
        logits = g.ggml_mul_mat(ctx, self.sortie, x)
        g.ggml_set_output(logits)
        gf = g.ggml_new_graph_custom(ctx, n_max, False)
        g.ggml_build_forward_expand(gf, logits)
        return ctx, gf, (tok, pos, place, masque), logits


def banc_graphe(be, couches: int, fils_liste, jetons: int = 300) -> dict:
    m = Modele(be, couches)
    sortie = {"couches": couches}
    # construction seule
    durees = []
    for _ in range(30):
        t0 = time.perf_counter_ns()
        ctx, gf, _, _ = m.graphe()
        durees.append(time.perf_counter_ns() - t0)
        noeuds = G.ggml_graph_n_nodes(gf)
        G.ggml_free(ctx)
    sortie["noeuds"] = noeuds
    sortie["construction_us"] = round(statistics.median(durees) / 1e3, 1)

    logits_np = np.empty(m.vocab, np.float32)
    tok_np, pos_np, place_np = np.zeros(1, np.int32), np.zeros(1, np.int32), np.zeros(1, np.int64)
    masque_np = np.full(m.cap, -np.inf, np.float16)

    def entrees(e, i):
        tok_np[0], pos_np[0], place_np[0] = i % m.vocab, i, i % m.cap
        masque_np[: (i % m.cap) + 1] = 0
        for t, a in zip(e, (tok_np, pos_np, place_np, masque_np)):
            G.ggml_backend_tensor_set(t, a.ctypes.data, 0, a.nbytes)

    buft = G.ggml_backend_get_default_buffer_type(be)
    for fils in fils_liste:
        G.ggml_backend_cpu_set_n_threads(be, fils)
        r = {}
        # reconstruit à chaque jeton
        galloc = G.ggml_gallocr_new(buft)
        durees = []
        for i in range(jetons // 3):
            masque_np[:] = -np.inf
            t0 = time.perf_counter_ns()
            ctx, gf, e, logits = m.graphe()
            assert G.ggml_gallocr_alloc_graph(galloc, gf)
            entrees(e, i)
            assert G.ggml_backend_graph_compute(be, gf) == L.GGML_STATUS_SUCCESS
            G.ggml_backend_tensor_get(logits, logits_np.ctypes.data, 0, logits_np.nbytes)
            durees.append(time.perf_counter_ns() - t0)
            G.ggml_free(ctx)
        r["reconstruit_us"] = round(statistics.median(durees) / 1e3, 1)
        G.ggml_gallocr_free(galloc)

        # réutilisé
        galloc = G.ggml_gallocr_new(buft)
        ctx, gf, e, logits = m.graphe()
        assert G.ggml_gallocr_alloc_graph(galloc, gf)
        durees, calcul = [], []
        masque_np[:] = -np.inf
        for i in range(jetons):
            t0 = time.perf_counter_ns()
            entrees(e, i)
            t1 = time.perf_counter_ns()
            assert G.ggml_backend_graph_compute(be, gf) == L.GGML_STATUS_SUCCESS
            t2 = time.perf_counter_ns()
            G.ggml_backend_tensor_get(logits, logits_np.ctypes.data, 0, logits_np.nbytes)
            durees.append(time.perf_counter_ns() - t0)
            calcul.append(t2 - t1)
        r["reutilise_us"] = round(statistics.median(durees) / 1e3, 1)
        r["dont_graph_compute_us"] = round(statistics.median(calcul) / 1e3, 1)
        r["par_noeud_us"] = round(statistics.median(calcul) / 1e3 / noeuds, 3)
        assert np.isfinite(logits_np).all()
        G.ggml_gallocr_free(galloc)
        G.ggml_free(ctx)

        # ordonnanceur multi-puces (un seul backend ici)
        tab = (ctypes.c_void_p * 1)(be)
        sched = G.ggml_backend_sched_new(tab, None, 1, 64 + 40 * couches, False, True)
        ctx, gf, e, logits = m.graphe()
        assert G.ggml_backend_sched_reserve(sched, gf)
        durees = []
        masque_np[:] = -np.inf
        for i in range(jetons):
            t0 = time.perf_counter_ns()
            G.ggml_backend_sched_reset(sched)
            assert G.ggml_backend_sched_alloc_graph(sched, gf)
            entrees(e, i)
            assert G.ggml_backend_sched_graph_compute(sched, gf) == L.GGML_STATUS_SUCCESS
            G.ggml_backend_tensor_get(logits, logits_np.ctypes.data, 0, logits_np.nbytes)
            durees.append(time.perf_counter_ns() - t0)
        r["ordonnanceur_us"] = round(statistics.median(durees) / 1e3, 1)
        G.ggml_backend_sched_free(sched)
        G.ggml_free(ctx)
        sortie[f"fils={fils}"] = r
    G.ggml_backend_buffer_free(m.buf)
    G.ggml_free(m.ctx)
    return sortie


def main(argv=None) -> int:
    global G
    ap = argparse.ArgumentParser(description="Coût de ctypes et des graphes ggml (processeur seulement).")
    ap.add_argument("--couches", type=int, default=28)
    ap.add_argument("--fils", default="1,2,4")
    ap.add_argument("--json", help="fichier de mesures à écrire (moteur/mesures/…)")
    a = ap.parse_args(argv)
    if not L.disponible():
        print(L.raison(), file=sys.stderr)
        return 2
    G = L.charger()
    G.backend("cpu")
    be = G.ggml_backend_dev_init(G.ggml_backend_dev_by_type(L.GGML_BACKEND_DEVICE_TYPE_CPU), None)
    fils = [int(f) for f in a.fils.split(",")]

    appels = banc_appels(be)
    print("Un appel (ns, meilleure série) :")
    for k, v in appels.items():
        print(f"  {k:<46} {v:8.1f}")
    graphe = banc_graphe(be, a.couches, fils)
    print(f"\nGraphe de génération : {graphe['couches']} couches, {graphe['noeuds']} nœuds ; construction depuis "
          f"Python {graphe['construction_us']} µs")
    print(f"  {'fils':>4}  {'reconstruit':>12}  {'réutilisé':>10}  {'dont calcul':>11}  {'par nœud':>9}  "
          f"{'ordonnanceur':>12}   (µs, médianes)")
    for f in fils:
        r = graphe[f"fils={f}"]
        print(f"  {f:>4}  {r['reconstruit_us']:>12}  {r['reutilise_us']:>10}  {r['dont_graph_compute_us']:>11}  "
              f"{r['par_noeud_us']:>9}  {r['ordonnanceur_us']:>12}")
    if a.json:
        resultat = {"date": datetime.now().isoformat(timespec="seconds"), "machine": platform.machine(),
                    "processeur": G.ggml_backend_dev_description(G.ggml_backend_dev_by_type(
                        L.GGML_BACKEND_DEVICE_TYPE_CPU)).decode(), "python": platform.python_version(),
                    "ggml": f"{L.ETIQUETTE_GGML} ({L.COMMIT_GGML[:12]})", "variante": G.module("cpu").name,
                    "appels_ns": appels, "graphe_generation": graphe}
        chemin = Path(a.json)
        chemin.write_text(json.dumps(resultat, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"\n→ {chemin}")
    G.ggml_backend_free(be)
    return 0


if __name__ == "__main__":
    sys.exit(main())
