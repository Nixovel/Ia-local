# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Chemins propres à F-mlx (lumen_moteur/calcul/mlx/, lot C1), en plus de tests/test_parite.py (qui compare déjà chaque
opération de F et l'architecture jouet à la référence NumPy) :

  TestProcesseur   mlx-cpu n'importe aucun noyau Metal (ni noyaux.py, ni poids.py, ni blocs/gdn.py, ni noyaux_gpu.py) :
                   le même code que les roues mlx-cpu de Linux et Windows ; une zone d'arène réécrite est vue au calcul
                   suivant ; cache q8_0 : vue convertie en f32 (agrandissement du cache par architectures/llama.py).
  TestPuce         noyaux de la puce contre la référence NumPy : règle delta générique (Dk 128 et 32), cœur GDN fusionné
                   de qwen35 (portes SiLU et sigmoïde), MoE fusionné (silu, gelu, gelu_erf ; porte et haut fusionnés de
                   Gemma 4), projections de tous les formats en génération (T ≤ NT_MAX) et en lecture de prompt (T >
                   NT_MAX), experts par lin_id, RoPE rapide aux grandes positions, attention sur cache float16.
                   Seulement dans un créneau puce : LUMEN_PARITE doit contenir « mlx » (règle des créneaux).

Lancer : cd moteur && .venv/bin/python -m unittest tests.test_calcul_mlx -v
         LUMEN_PARITE=numpy,mlx .venv/bin/python -m unittest tests.test_calcul_mlx -v      (créneau puce)
"""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

try:
    from tests.test_parite import FORMATS, GRAINE, REF, TOLERANCES, _ecart, _f, octets_aleatoires
except ImportError:                                  # unittest discover -s tests
    from test_parite import FORMATS, GRAINE, REF, TOLERANCES, _ecart, _f, octets_aleatoires

from lumen_moteur import calcul

MOTEUR = Path(__file__).resolve().parent.parent
AVEC_MLX = importlib.util.find_spec("mlx") is not None
CRENEAU = "mlx" in [n.strip() for n in os.environ.get("LUMEN_PARITE", "").split(",")]


@unittest.skipUnless(AVEC_MLX, "MLX absent de cette machine")
class TestProcesseur(unittest.TestCase):
    def test_aucun_noyau_metal(self):
        code = (
            "import sys, numpy as np\n"
            "from lumen_moteur import calcul\n"
            "F = calcul.charger('mlx-cpu')\n"
            "r = np.random.default_rng(0)\n"
            "from lumen_moteur.quants import decoder\n"
            "x = F.entree(r.standard_normal((3, 256)).astype(np.float32))\n"
            "for fmt in ('Q6_K', 'IQ4_XS', 'Q4_K', 'BF16'):\n"
            "    w = F.poids_octets(np.zeros(6 * 256 * 4, np.uint8)[:__import__('lumen_moteur.calcul.interface', "
            "fromlist=['x']).octets_attendus(fmt, (6, 256))], fmt, (6, 256))\n"
            "    F.vers_numpy(F.lin(x, w))\n"
            "q = F.entree(r.standard_normal((4, 2, 32)).astype(np.float32))\n"
            "F.vers_numpy(F.attention(q, q, q, echelle=0.2))\n"
            "F.vers_numpy(F.rope(q, F.entree(np.arange(4, dtype=np.int32)), dims=32, mode='neox'))\n"
            "S = F.zeros((2, 32, 32))\n"
            "o, S = F.delta_a_porte(q, q, q, F.zeros((4, 2)), F.zeros((4, 2)), S)\n"
            "F.calculer(o, S)\n"
            "print(sorted(m for m in sys.modules if m in ('lumen_moteur.noyaux', 'lumen_moteur.poids', "
            "'lumen_moteur.blocs.gdn', 'lumen_moteur.calcul.mlx.noyaux_gpu')))\n")
        sortie = subprocess.run([sys.executable, "-c", code], cwd=MOTEUR, capture_output=True, text=True, timeout=300)
        self.assertEqual(sortie.returncode, 0, sortie.stderr)
        self.assertEqual(sortie.stdout.strip(), "[]")

    def test_arene_reecrite(self):
        for nom in ["mlx-cpu"] + (["mlx"] if CRENEAU else []):
            with self.subTest(backend=nom):
                F, r = calcul.charger(nom), np.random.default_rng(GRAINE)
                E, Fi, D = 4, 32, 64
                a, b = (octets_aleatoires(r, "Q8_0", (E, Fi, D)) for _ in range(2))
                arene = F.arene(len(a))
                w = F.poids_arene(arene, 0, "Q8_0", (E, Fi, D))
                x, ids = _f(r, 2, 1, D), np.array([[3, 1], [0, 3]], np.int32)
                for octets in (a, b):
                    F.ecrire(arene, 0, octets)
                    attendu = REF.lin_id(x, REF.poids_octets(octets, "Q8_0", (E, Fi, D)), ids)
                    obtenu = F.vers_numpy(F.lin_id(F.entree(x), w, F.entree(ids)))
                    self.assertLess(_ecart(obtenu, attendu), TOLERANCES["poids"])

    def test_copie_lue_par_un_autre_fil(self):
        """Le serveur sert chaque requête dans un fil neuf : un instantané copié (F.copier) pendant une requête doit
        se lire dans la suivante. Une copie paresseuse gardait le flux MLX de son fil (« There is no Stream(…) in
        current thread », créneau puce du 27/11/2026) : copier rend une copie déjà calculée."""
        import threading
        for nom in ["mlx-cpu"] + (["mlx"] if CRENEAU else []):
            with self.subTest(backend=nom):
                F, r = calcul.charger(nom), np.random.default_rng(GRAINE)
                a, b = _f(r, 4, 32), _f(r, 4, 32)
                copies, sortie = {}, {}

                def ecrire():
                    x = F.add(F.entree(a), F.entree(b))                     # paresseux : rien n'est calculé
                    copies["etat"] = F.copier(x)
                    copies["q8"] = F.copier(F.set_rows(F.cache_kv(4, 32, "q8_0"),
                                                       F.entree(np.arange(4, dtype=np.int32)), x))

                def lire():
                    try:
                        sortie["etat"] = F.vers_numpy(F.add(copies["etat"], F.entree(b)))
                        sortie["q8"] = F.vers_numpy(F.convertir(copies["q8"], "f32"))
                    except RuntimeError as e:                               # le message de MLX, pour l'échec
                        sortie["erreur"] = str(e)

                for cible in (ecrire, lire):
                    fil = threading.Thread(target=cible)
                    fil.start()
                    fil.join()
                self.assertNotIn("erreur", sortie, sortie.get("erreur"))
                self.assertLess(_ecart(sortie["etat"], a + 2 * b), 1e-6)
                self.assertLess(_ecart(sortie["q8"], a + b), 2e-2)

    def test_vue_q8_0_en_f32(self):
        F, r = calcul.charger("mlx-cpu"), np.random.default_rng(GRAINE)
        v = _f(r, 5, 64)
        for G in (REF, F):
            c = G.set_rows(G.cache_kv(8, 64, "q8_0"), G.entree(np.arange(5, dtype=np.int32)), G.entree(v))
            vue = G.convertir(G.vue(c, 0, 0, 5), "f32")
            if G is REF:
                attendu = G.vers_numpy(vue)
            else:
                self.assertEqual((F.type_de(vue), F.forme(vue)), ("f32", (5, 64)))
                self.assertTrue(np.array_equal(F.vers_numpy(vue), attendu))


def _gdn_entrees(r, T, Hk, Hv, Dk, Dv):
    k = _f(r, T, Hk, Dk)
    k /= np.linalg.norm(k, axis=-1, keepdims=True)
    return (_f(r, T, Hk, Dk), k, _f(r, T, Hv, Dv), (-np.abs(_f(r, T, Hv)) * 0.3).astype(np.float32),
            r.uniform(0.1, 0.9, (T, Hv)).astype(np.float32), _f(r, Hv, Dk, Dv, echelle=0.1))


@unittest.skipUnless(AVEC_MLX and CRENEAU, "créneau puce seulement (LUMEN_PARITE=…,mlx)")
class TestPuce(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.F = calcul.charger("mlx")

    def proche(self, obtenu, attendu, tol, message=""):
        ecart = _ecart(obtenu, attendu)
        self.assertLessEqual(ecart, tol, f"{message} : écart relatif {ecart:.3g}")

    def test_delta_noyau(self):
        F, r = self.F, np.random.default_rng(GRAINE)
        for Hk, Hv, Dk, Dv, app, T in ((2, 4, 128, 128, "tuile", 5), (16, 48, 128, 128, "tuile", 3),
                                       (2, 6, 32, 8, "entrelace", 7), (4, 4, 64, 16, "tuile", 1)):
            with self.subTest(Hk=Hk, Hv=Hv, Dk=Dk, Dv=Dv, app=app, T=T):
                self.assertTrue(F._noyaux.delta_possible(Hk, Hv, Dk, Dv))
                E = _gdn_entrees(r, T, Hk, Hv, Dk, Dv)
                o_a, S_a = REF.delta_a_porte(*E, echelle=Dk ** -0.5, appariement=app)
                o, S = F.delta_a_porte(*(F.entree(a) for a in E), echelle=Dk ** -0.5, appariement=app)
                self.proche(F.vers_numpy(o), o_a, 1e-4, "sortie")
                self.proche(F.vers_numpy(S), S_a, 1e-4, "état")

    def test_gdn_coeur_qwen35(self):
        from lumen_moteur.architectures.qwen35 import gdn_generique
        F, r = self.F, np.random.default_rng(GRAINE)
        for Hk, Hv in ((2, 4), (16, 32)):
            for porte, par_tete in (("silu", False), ("sigmoid", True)):
                with self.subTest(Hk=Hk, Hv=Hv, porte=porte, par_tete=par_tete):
                    Dk = Dv = 128
                    C = 2 * Hk * Dk + Hv * Dv
                    dim = SimpleNamespace(tetes_k=Hk, dim_k=Dk, tetes_v=Hv, dim_v=Dv, canaux=C, interieur=Hv * Dv,
                                          eps=1e-6)
                    for T in (1, 6):
                        E = {"qkv": _f(r, T, C), "z": _f(r, T, Hv * Dv), "a": _f(r, T, Hv), "b": _f(r, T, Hv),
                             "conv": _f(r, 3, C), "S": _f(r, Hv, Dk, Dv, echelle=0.1)}
                        p = {"ssm_conv1d": _f(r, C, 4, echelle=0.5), "ssm_a": -np.exp(_f(r, Hv)).astype(np.float32),
                             "ssm_dt.bias": _f(r, Hv), "ssm_norm": _f(r, *((Hv, Dv) if par_tete else (Dv,)))}
                        attendu = gdn_generique(REF, *(E[c] for c in ("qkv", "z", "a", "b", "conv", "S")), p, dim=dim,
                                                porte=porte)
                        coeur = F.noyau("gdn_qwen35", gdn_generique)
                        self.assertIsNot(coeur, gdn_generique)
                        obtenu = coeur(F, *(F.entree(E[c]) for c in ("qkv", "z", "a", "b", "conv", "S")),
                                       {c: F.entree(v) for c, v in p.items()}, dim=dim, porte=porte)
                        for o, a, nom in zip(obtenu, attendu, ("y", "conv", "S")):
                            self.proche(F.vers_numpy(o), a, 1e-4, f"{nom}, T = {T}")

    def _moe(self, formats, T, activation, D=256, Fi=256, E_=8, k=3):
        F, r = self.F, np.random.default_rng(GRAINE)
        fg, fu, fd = formats
        brut = [octets_aleatoires(r, fg, (E_, Fi, D)), octets_aleatoires(r, fu, (E_, Fi, D)),
                octets_aleatoires(r, fd, (E_, D, Fi))]
        formes = ((E_, Fi, D), (E_, Fi, D), (E_, D, Fi))
        x = _f(r, T, D)
        ids = np.stack([r.permutation(E_)[:k] for _ in range(T)]).astype(np.int32)
        w = r.uniform(0.1, 1.0, (T, k)).astype(np.float32)
        attendu = REF.moe(x, [REF.poids_octets(b, f, s) for b, f, s in zip(brut, formats, formes)], ids, w,
                          activation=activation)
        obtenu = F.moe(F.entree(x), [F.poids_octets(b, f, s) for b, f, s in zip(brut, formats, formes)],
                       F.entree(ids), F.entree(w), activation=activation)
        return F.vers_numpy(obtenu), attendu

    def test_moe_fusionne_et_prompt(self):
        for formats in (("Q4_K", "Q4_K", "Q6_K"), ("IQ4_XS", "IQ4_XS", "Q8_0"), ("Q2_K", "Q2_K", "Q4_0"),
                        ("IQ3_S", "IQ3_S", "IQ4_NL"), ("Q5_K", "Q5_K", "Q3_K"), ("Q4_K", "Q4_K", "Q5_0"),
                        ("Q8_0", "Q8_0", "Q4_0"), ("Q4_0", "Q4_0", "Q5_K")):
            for activation in ("silu", "gelu", "gelu_erf"):
                for T, tol in ((1, TOLERANCES["poids"]), (3, TOLERANCES["poids"]), (24, TOLERANCES["f16"])):
                    with self.subTest(formats=formats, activation=activation, T=T):
                        self.proche(*self._moe(formats, T, activation), tol)

    def test_moe_porte_haut_gemma4(self):
        from lumen_moteur.architectures.gemma4 import moe_porte_haut
        F, r = self.F, np.random.default_rng(GRAINE)
        N, Fe, E, k = 6, 64, 256, 2
        ph, bas = octets_aleatoires(r, "Q4_K", (N, 2 * Fe, E)), octets_aleatoires(r, "Q8_0", (N, E, Fe))
        for T in (1, 4, 20):
            for approx in ("tanh", "erf"):
                with self.subTest(T=T, approx=approx):
                    x = _f(r, T, E)
                    ids = np.stack([r.permutation(N)[:k] for _ in range(T)]).astype(np.int32)
                    w = r.uniform(0.1, 1.0, (T, k)).astype(np.float32)
                    attendu = moe_porte_haut(REF, x, REF.poids_octets(ph, "Q4_K", (N, 2 * Fe, E)),
                                             REF.poids_octets(bas, "Q8_0", (N, E, Fe)), ids, w, approx)
                    fusion = F.noyau("moe_porte_haut", lambda *a: moe_porte_haut(F, *a))
                    obtenu = fusion(F.entree(x), F.poids_octets(ph, "Q4_K", (N, 2 * Fe, E)),
                                    F.poids_octets(bas, "Q8_0", (N, E, Fe)), F.entree(ids), F.entree(w), approx)
                    self.proche(F.vers_numpy(obtenu), attendu, TOLERANCES["poids"] if T <= 8 else TOLERANCES["f16"])

    def test_rope_qkv(self):
        """Extension « rope_qkv » (architectures/llama.py) : un jeton, noyau rope_qkv1, contre le repli calculé par la
        référence NumPy (angles exacts) ; modes normal et neox, RoPE partielle, facteurs de Llama 3, caches float16 et
        float32, grandes positions (le noyau reçoit cos et sin calculés en float64 : exacts à toute position)."""
        from types import SimpleNamespace
        from lumen_moteur.architectures.llama import Llama
        F, r = self.F, np.random.default_rng(GRAINE)
        for mode, dims, facteurs, type_kv, p in (("neox", 128, False, "f16", 2297), ("normal", 128, True, "f16", 5),
                                                 ("normal", 64, False, "f32", 40000), ("neox", 96, False, "f32", 0)):
            with self.subTest(mode=mode, dims=dims, facteurs=facteurs, type_kv=type_kv, p=p):
                H, Hkv, D, Dv = 8, 2, 128, 128
                ff = r.uniform(1.0, 8.0, dims // 2).astype(np.float32) if facteurs else None
                archs = {}
                for nom, B in (("puce", F), ("ref", REF)):
                    a = Llama()
                    a.F = B
                    a.h = SimpleNamespace(rope_dims=dims, rope_mode=mode, rope_base=500000.0, rope_echelle=1.0)
                    a.facteurs = None if ff is None else B.entree(ff)
                    archs[nom] = a
                q, k, v = _f(r, 1, H * D), _f(r, 1, Hkv * D), _f(r, 1, Hkv * Dv)
                reglages = dict(H=H, Hkv=Hkv, D=D, Dv=Dv, dims=dims, mode=mode, base=500000.0, echelle=1.0)
                a = archs["puce"]
                fusion = F.noyau("rope_qkv", a._rope_qkv_generique)
                self.assertIsNot(fusion, a._rope_qkv_generique)
                obtenu = fusion(F.entree(q), F.entree(k), F.entree(v), F.entree(np.array([p], np.int32)),
                                F.cache_kv(8, Hkv * D, type_kv), facteurs=a.facteurs, **reglages)
                b = archs["ref"]
                attendu = b._rope_qkv_generique(q, k, v, REF.entree(np.array([p], np.int32)), None,
                                                facteurs=b.facteurs, **reglages)
                tol = 2e-3 if type_kv == "f16" else 1e-5            # k et v au type du cache (float16 : arrondis)
                for o, e, nom in zip(obtenu, attendu, "qkv"):
                    self.proche(F.vers_numpy(o), np.asarray(REF.vers_numpy(e)), 1e-5 if nom == "q" else tol, nom)

    def test_moe_situ_inkling2(self):
        """Experts d'Inkling 2 (porte et haut fusionnés, activation situ) : noyaux moe1 (un jeton), noyaux MoE de
        noyaux.py (2 à 8 jetons), projections.moe_prompt (lecture de prompt), contre la référence."""
        from lumen_moteur.architectures.inkling2_ops import moe_situ
        F, r = self.F, np.random.default_rng(GRAINE)
        N, Fe, E, k = 8, 64, 256, 3
        for fg, fd in (("Q4_K", "Q5_0"), ("Q4_K", "Q8_0")):
            ph, bas = octets_aleatoires(r, fg, (N, 2 * Fe, E)), octets_aleatoires(r, fd, (N, E, Fe))
            for T in (1, 5, 24):
                with self.subTest(formats=(fg, fd), T=T):
                    x = _f(r, T, E)
                    ids = np.stack([r.permutation(N)[:k] for _ in range(T)]).astype(np.int32)
                    w = r.uniform(0.1, 1.0, (T, k)).astype(np.float32)
                    attendu = moe_situ(REF, x, REF.poids_octets(ph, fg, (N, 2 * Fe, E)),
                                       REF.poids_octets(bas, fd, (N, E, Fe)), ids, w, 4.0, 25.0)
                    obtenu = moe_situ(F, F.entree(x), F.poids_octets(ph, fg, (N, 2 * Fe, E)),
                                      F.poids_octets(bas, fd, (N, E, Fe)), F.entree(ids), F.entree(w), 4.0, 25.0)
                    self.proche(F.vers_numpy(obtenu), attendu, TOLERANCES["poids"] if T <= 8 else TOLERANCES["f16"])

    def test_projections_tous_formats(self):
        F, r = self.F, np.random.default_rng(GRAINE)
        for fmt in FORMATS:
            brut = octets_aleatoires(r, fmt, (40, 512))
            brut3 = octets_aleatoires(r, fmt, (5, 24, 256))
            for T in (1, 5, 8, 9, 16, 33):
                with self.subTest(fmt=fmt, T=T):
                    x = _f(r, T, 512)
                    attendu = REF.lin(x, REF.poids_octets(brut, fmt, (40, 512)))
                    w = F.poids_octets(brut, fmt, (40, 512))
                    obtenu = F.vers_numpy(F.lin(F.entree(x), w))
                    # blocs GGUF (« natif ») : GEMV exact jusqu'à NT_PAQUETS jetons (paquets de NT_MAX)
                    exact = T <= 8 or (w.prep[0] == "natif" and T <= 16)
                    self.proche(obtenu, attendu, TOLERANCES["poids"] if exact else TOLERANCES["f16"], "lin")
                    x3 = _f(r, T, 1, 256)
                    ids = r.integers(0, 5, (T, 3)).astype(np.int32)
                    attendu = REF.lin_id(x3, REF.poids_octets(brut3, fmt, (5, 24, 256)), ids)
                    obtenu = F.vers_numpy(F.lin_id(F.entree(x3), F.poids_octets(brut3, fmt, (5, 24, 256)),
                                                   F.entree(ids)))
                    self.proche(obtenu, attendu, TOLERANCES["poids"] if T <= 8 else TOLERANCES["f16"], "lin_id")

    def test_grandes_matrices_en_blocs_gguf(self):
        """Formats à affine exact au-delà de AFFINE_PUCE_MAX poids : blocs GGUF, GEMV jusqu'à 4 jetons, GEMV par
        paquets jusqu'à NT_PAQUETS jetons (exacts aussi), puis float16 ; en dessous : affine, sauf les formats des GEMV
        de génération de noyaux_gpu (FORMATS_V2 : Q4_K, Q4_0, Q8_0), toujours en blocs GGUF."""
        from lumen_moteur.calcul.mlx import projections
        F, r = self.F, np.random.default_rng(GRAINE)
        forme = (projections.AFFINE_PUCE_MAX // 2048, 2048)
        for fmt in ("Q4_K", "Q8_0", "Q4_0", "Q5_1", "Q2_0"):
            brut = octets_aleatoires(r, fmt, forme)
            w = F.poids_octets(brut, fmt, forme)
            ref = REF.poids_octets(brut, fmt, forme)
            for T in (1, 4, 5, 12, projections.NT_PAQUETS, 20):
                with self.subTest(fmt=fmt, T=T):
                    x = _f(r, T, 2048)
                    self.proche(F.vers_numpy(F.lin(F.entree(x), w)), REF.lin(x, ref),
                                TOLERANCES["poids"] if T <= projections.NT_PAQUETS else TOLERANCES["f16"])
            self.assertEqual(w.prep[0], "natif")
            petit = F.poids_octets(octets_aleatoires(r, fmt, (8, 2048)), fmt, (8, 2048))
            F.lin(F.entree(_f(r, 1, 2048)), petit)
            self.assertEqual(petit.prep[0], "natif" if fmt in F._noyaux.FORMATS_V2 else "affine")

    def test_rope_rapide_grandes_positions(self):
        F, r = self.F, np.random.default_rng(GRAINE)
        X = _f(r, 6, 4, 128)
        ff = r.uniform(1, 4, 64).astype(np.float32)
        for p0 in (0, 1000, 30000):
            for opts in (dict(mode="neox", base=1e6), dict(mode="normal"), dict(mode="neox", facteurs=ff, echelle=0.5),
                         dict(mode="neox", base=1e7, dims=64)):
                with self.subTest(p0=p0, **{c: v for c, v in opts.items() if c != "facteurs"}):
                    o = dict(opts)
                    dims = o.pop("dims", 128)
                    pos = np.arange(p0, p0 + 6, dtype=np.int32)
                    attendu = REF.rope(X, pos, dims=dims, **o)
                    if "facteurs" in o:
                        o["facteurs"] = F.entree(o["facteurs"])
                    obtenu = F.vers_numpy(F.rope(F.entree(X), F.entree(pos), dims=dims, **o))
                    self.proche(obtenu, attendu, 3e-5 if p0 == 0 else 5e-3)        # angles en float32 (comme ggml)

    def test_attention_cache_f16(self):
        F, r = self.F, np.random.default_rng(GRAINE)
        for Tq, Tk, opts in ((1, 40, {}), (7, 40, {}), (1, 40, {"fenetre": 16}), (5, 30, {"puits": _f(r, 8)}),
                             (3, 12, {"pos_q": np.array([20, 21, 22], np.int32),
                                      "pos_k": np.array([12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 11], np.int32),
                                      "fenetre": 8})):
            with self.subTest(Tq=Tq, Tk=Tk, opts=sorted(opts)):
                q, k, v = _f(r, Tq, 8, 128), _f(r, Tk, 2, 128).astype(np.float16), _f(r, Tk, 2, 128).astype(np.float16)
                attendu = REF.attention(q, k, v, echelle=128 ** -0.5, **opts)
                obtenu = F.attention(F.entree(q), F.entree(k), F.entree(v), echelle=128 ** -0.5,
                                     **{c: F.entree(a) for c, a in opts.items() if c != "fenetre"},
                                     **({"fenetre": opts["fenetre"]} if "fenetre" in opts else {}))
                self.proche(F.vers_numpy(obtenu), attendu, TOLERANCES["f16"])

    def test_attention_cache_q8_0(self):
        """Cache KV q8_0 lu tel quel par attention1 et attention_lignes (lot O3a, calcul.ATTENTION_Q8) : contre
        numpy_ref sur les valeurs décodées du cache, et contre le chemin général (cache décodé en float16, puis sdpa).
        G = 1, 2, 4, 8 ; D = 64 à 512 ; fenêtre glissante ; puits (chemin général) ; 1 à 4 000 clés ; 1 à 5 requêtes.
        Les formes que F.attention n'envoie pas à attention1 hors rejeu (G < 4, D = 512) passent par le noyau direct."""
        from unittest import mock
        from lumen_moteur.calcul.mlx import calcul as C, noyaux_gpu as NG, noyaux_multi as NM
        F, r = self.F, np.random.default_rng(GRAINE)

        def cache(valeurs):
            n, L = valeurs.shape[0], valeurs.shape[1] * valeurs.shape[2]
            c = F.set_rows(F.cache_kv(n + 7, L, "q8_0"), F.entree(np.arange(n, dtype=np.int32)),
                           F.entree(valeurs.reshape(n, L)))
            return F.reshape(F.vue(c, 0, 0, n), valeurs.shape)

        cas = [(G_, D, n, Tq, o) for G_, D in ((4, 64), (4, 128), (8, 128), (4, 256), (8, 256))
               for n, Tq, o in ((1, 1, {}), (37, 1, {}), (1100, 1, {}), (4000, 1, {}), (300, 1, {"fenetre": 128}),
                                (1100, 3, {}), (2300, 5, {}), (30, 4, {"puits": True}))]
        cas += [(G_, D, n, 1, {"direct": True}) for G_, D in ((1, 64), (1, 128), (2, 256), (8, 512), (2, 512))
                for n in (1, 700, 4000)]
        for G_, D, n, Tq, opts in cas:
            with self.subTest(G=G_, D=D, n=n, Tq=Tq, opts=sorted(opts)):
                Hkv = 2
                H = G_ * Hkv
                q, kf, vf = _f(r, Tq, H, D), _f(r, n, Hkv, D), _f(r, n, Hkv, D)
                K, V = cache(kf), cache(vf)
                kdec, vdec = (np.asarray(F.vers_numpy(F.convertir(c, "f32"))) for c in (K, V))
                fen = opts.get("fenetre")
                puits = _f(r, H) if opts.get("puits") else None
                attendu = REF.attention(q, kdec, vdec, echelle=D ** -0.5, fenetre=fen,
                                        **({"puits": puits} if puits is not None else {}))
                if opts.get("direct"):
                    obtenu = NG.attention1(F.entree(q), NG.CacheQ8(K.q, K.d, K.debut, K.forme),
                                           NG.CacheQ8(V.q, V.d, V.debut, V.forme), D ** -0.5)
                    self.proche(np.asarray(obtenu), attendu, TOLERANCES["f16"], "noyau direct")
                    continue
                arguments = dict(echelle=D ** -0.5, causale=True, fenetre=fen,
                                 **({"puits": F.entree(puits)} if puits is not None else {}))
                garde = C.ATTENTION_Q8
                try:
                    C.ATTENTION_Q8 = False
                    general = np.asarray(F.vers_numpy(F.attention(F.entree(q), K, V, **arguments)))
                    C.ATTENTION_Q8 = True
                    with mock.patch.object(NG, "attention1", wraps=NG.attention1) as a1, \
                            mock.patch.object(NM, "attention_lignes", wraps=NM.attention_lignes) as al:
                        obtenu = np.asarray(F.vers_numpy(F.attention(F.entree(q), K, V, **arguments)))
                    if puits is None:                     # le noyau q8_0 a bien servi (puits : chemin général)
                        appel = a1.call_args if Tq == 1 else al.call_args
                        self.assertIsNotNone(appel)
                        self.assertIsInstance(appel.args[1], NG.CacheQ8)
                finally:
                    C.ATTENTION_Q8 = garde
                self.proche(obtenu, attendu, TOLERANCES["f16"], "numpy_ref")
                self.proche(obtenu, general, TOLERANCES["f16"], "chemin général")

    # ---------- jeton rejoué (F.rejouable par mx.compile, lot O2)

    def test_rope_qkv_angles_sur_la_puce(self):
        """rope_qkv d'un jeton rejoué : angles calculés dans le noyau (p·θ en double-float) contre cos et sin calculés
        en float64 sur l'hôte (chemin ordinaire), jusqu'à 60 000 positions."""
        import mlx.core as mx
        from lumen_moteur.calcul.mlx import noyaux_gpu as NG
        F, r = self.F, np.random.default_rng(GRAINE)
        H, Hkv, D, Dv = 4, 2, 128, 128
        for mode, dims, base, p in (("neox", 128, 1e6, 0), ("neox", 128, 1e6, 2297), ("normal", 128, 5e5, 40000),
                                    ("neox", 64, 1e4, 60000), ("normal", 96, 1e4, 12345)):
            with self.subTest(mode=mode, dims=dims, p=p):
                q, k, v = (F.entree(_f(r, 1, n)) for n in (H * D, Hkv * D, Hkv * Dv))
                cs = F._cos_sin_jeton(F.entree(np.array([p], np.int32)), mode, dims, base, 1.0, None, D)
                th, tl = F._theta_hilo(mode, dims, base, 1.0, None, D)
                attendu = NG.rope_qkv1(q, k, v, cs[0], cs[1], H, Hkv, D, Dv, dims, mode == "neox", mx.float32)
                obtenu = NG.rope_qkv1(q, k, v, th, tl, H, Hkv, D, Dv, dims, mode == "neox", mx.float32,
                                      pos=F.entree(np.array([p], np.int32)))
                for o, a in zip(obtenu, attendu):
                    self.proche(np.array(o), np.array(a), 2e-6)

    def test_get_rows_sur_la_puce(self):
        """get_rows d'un Poids pendant une trace (lignes déquantifiées sur la puce) : bit à bit quants.decoder."""
        from lumen_moteur.calcul.mlx import projections as P
        F, r = self.F, np.random.default_rng(GRAINE)
        for fmt in ("Q4_K", "Q6_K", "Q8_0", "Q5_K", "Q4_0", "F16", "BF16", "IQ4_XS"):
            with self.subTest(fmt=fmt):
                w = F.poids_octets(octets_aleatoires(r, fmt, (24, 512)), fmt, (24, 512))
                ids = np.array([3, 0, 23, 7], np.int32)
                attendu = np.asarray(F.vers_numpy(F.get_rows(w, F.entree(ids))))
                obtenu = np.array(P.lignes_puce(w, F.entree(ids)))
                self.assertTrue(np.array_equal(obtenu, attendu), fmt)

    def test_norme_et_projections(self):
        """Extensions « norme_lin_groupe » et « norme_porte_haut » (un jeton : RMSNorm calculée dans le GEMV) contre la
        norme puis les projections, pour les formats des GEMV de génération, avec et sans biais."""
        F, r = self.F, np.random.default_rng(GRAINE)
        for fmt in ("Q4_K", "Q6_K", "Q8_0", "Q5_K", "Q4_0", "Q5_0"):
            with self.subTest(fmt=fmt):
                K = 512
                x = F.entree((_f(r, 1, K) * 7.0).astype(np.float32))
                wn = F.entree(r.uniform(0.5, 1.5, K).astype(np.float32))
                ws = [F.poids_octets(octets_aleatoires(r, fmt, (n, K)), fmt, (n, K)) for n in (64, 32, 32)]
                bs = [F.entree(_f(r, n)) for n in (64, 32, 32)]
                for biais in ((None, None, None), tuple(bs)):
                    repli = lambda x_, wn_, eps, poids, b_: [F.lin(F.rms_norm(x_, wn_, eps=eps), w, bb)
                                                            for w, bb in zip(poids, b_)]
                    obtenu = F.noyau("norme_lin_groupe", repli)(x, wn, 1e-5, ws, biais)
                    attendu = repli(x, wn, 1e-5, ws, biais)
                    for o, a in zip(obtenu, attendu):
                        self.proche(F.vers_numpy(o), F.vers_numpy(a), 2e-5, "norme_lin_groupe")
                p, h = (F.poids_octets(octets_aleatoires(r, fmt, (96, K)), fmt, (96, K)) for _ in range(2))
                repli = lambda x_, wn_, eps, porte, haut, act: F.swiglu(F.lin(F.rms_norm(x_, wn_, eps=eps), porte),
                                                                       F.lin(F.rms_norm(x_, wn_, eps=eps), haut))
                obtenu = F.noyau("norme_porte_haut", repli)(x, wn, 1e-6, p, h, "silu")
                self.proche(F.vers_numpy(obtenu), F.vers_numpy(repli(x, wn, 1e-6, p, h, "silu")), 2e-5,
                            "norme_porte_haut")

    def test_jeton_rejoue_architectures(self):
        """Un jeton de génération rejoué (mx.compile de _etape : caches de capacité fixe, positions en tenseurs) donne
        les logits de la passe ordinaire, à travers des agrandissements de cache (une trace par capacité), pour les
        architectures qui ont une étape rejouable ; et le rejeu n'est pas abandonné en route."""
        import tempfile
        from unittest import mock
        from lumen_moteur import architectures as A
        from lumen_moteur.architectures import gemma3 as G3, inkling2 as I2, llama as L, qwen3 as Q3
        from lumen_moteur.architectures import transformeur_kv as TK
        from lumen_moteur.gguf import ouvrir
        try:
            from tests import fabrique, fabrique_a7
        except ImportError:                              # unittest discover -s tests
            import fabrique
            import fabrique_a7
        F = self.F
        with tempfile.TemporaryDirectory(prefix="lumen-o2-") as d:
            cas = [("qwen2", fabrique.fabriquer("qwen2", ("Q4_K", "Q6_K", "Q8_0"), d, gabarit="maison")),
                   ("llama", fabrique.fabriquer("llama", ("Q6_K", "Q4_K"), d, gabarit="maison")),
                   ("qwen3", fabrique.fabriquer("qwen3", ("Q8_0", "Q4_K"), d, gabarit="maison")),
                   ("gemma3", fabrique.fabriquer("gemma3", ("Q8_0", "Q4_K"), d, gabarit="maison")),
                   ("gemma4", fabrique.fabriquer("gemma4", ("Q8_0", "Q4_K"), d, gabarit="maison")),
                   ("inkling2_loop", fabrique.fabriquer("inkling2_loop", ("Q8_0", "Q4_K"), d, gabarit="maison")),
                   ("phi3", fabrique_a7.fabriquer("phi3", d, "Q8_0")),
                   ("mistral3", fabrique_a7.fabriquer("mistral3", d, "Q4_K"))]
            for nom, chemin in cas:
                with self.subTest(architecture=nom), mock.patch.object(L, "PAS_CACHE", 8), \
                        mock.patch.object(Q3, "PAS_CACHE", 8), mock.patch.object(G3, "PAS_CACHE", 8), \
                        mock.patch.object(TK, "PAS_CACHE", 8), mock.patch.object(I2, "PAS_CACHE", 8):
                    g = ouvrir(chemin)
                    a = A.ouvrir(g, F, A.Plan(type_kv="f16", contexte=256))
                    b = A.ouvrir(g, F, A.Plan(type_kv="f16", contexte=256))
                    # le rejeu n'est pris par défaut que par gemma3 (F.rejeu_generation, REJEU_PUCE) : on l'impose ici
                    self.assertEqual(a.rejouer, nom == "gemma3")
                    a.rejouer = a._etape_rejouee.actif
                    self.assertTrue(a.rejouer)
                    b.rejouer = False
                    if nom in ("gemma4", "inkling2_loop"):       # caches à fenêtre circulaires dès quelques jetons
                        a.morceau = b.morceau = 4
                    ids = np.random.default_rng(7).integers(0, a.vocabulaire, 30).tolist()
                    ea, eb = a.etat_neuf(), b.etat_neuf()
                    a.avancer(ids[:3], ea), b.avancer(ids[:3], eb)
                    for i in ids[3:]:
                        # attention d'un jeton rejoué : noyau attention1 (q en float32) ; passe ordinaire : sdpa (q
                        # arrondi en float16) pour une GQA de moins de 4 têtes : écarts de cache float16, propagés
                        self.proche(np.asarray(a.avancer([i], ea)), np.asarray(b.avancer([i], eb)), 1e-2, nom)
                    rejeu = a._etape_rejouee
                    self.assertTrue(rejeu.actif, rejeu.raison)
                    self.assertGreaterEqual(rejeu.traces, 1 if nom.startswith(("gemma4", "inkling")) else 2)
                    self.assertLessEqual(rejeu.traces, 4)
                    anticipe = nom in ("qwen2", "llama", "qwen3", "phi3", "mistral3", "gemma4")   # sans récurrence
                    if anticipe:
                        self.assertEqual(a._anticipation.paris, 0)             # mots au hasard : aucun pari
                    # Choix glouton : le jeton suivant est lancé d'avance (anticipation.py), avec les mêmes logits ;
                    # puis un mot qui n'est pas le plus probable (pari perdu) : toujours les mêmes logits.
                    # Juge : la référence NumPy (float64, même cache float16). Le rejeu doit en être au moins aussi près
                    # que la passe ordinaire de F-mlx (à un facteur 2 près, ou à 5e-3) : les deux s'écartent d'elle
                    # par leurs arrondis float16, chacun à sa façon (miniatures à poids aléatoires, écarts propagés).
                    r = A.ouvrir(g, REF, A.Plan(type_kv="f16", contexte=256))
                    if nom in ("gemma4", "inkling2_loop"):
                        r.morceau = 4
                    ea, eb, er = a.etat_neuf(), b.etat_neuf(), r.etat_neuf()
                    za, zb, zr = a.avancer(ids[:3], ea), b.avancer(ids[:3], eb), r.avancer(ids[:3], er)
                    pire = 0.0
                    for k in range(80):                          # gemma4 : au-delà de Cf = W + 3 = 67 (circulaire)
                        j = int(np.argmax(np.asarray(zr)[-1]))
                        if k == 30:
                            j = (j + 1) % a.vocabulaire
                        za, zb, zr = a.avancer([j], ea), b.avancer([j], eb), r.avancer([j], er)
                        ea_r, eb_r = _ecart(np.asarray(za), np.asarray(zr)), _ecart(np.asarray(zb), np.asarray(zr))
                        pire = max(pire, ea_r)
                        self.assertLessEqual(ea_r, max(2 * eb_r, 5e-3),
                                             f"{nom} glouton, jeton {k} : rejeu {ea_r:.2e}, passe ordinaire {eb_r:.2e}")
                    if anticipe:
                        self.assertGreater(a._anticipation.reussis, 10)
                    self.assertEqual((ea.longueur, ea.ids), (eb.longueur, eb.ids))
                    # Le serveur sert chaque requête dans un fil neuf : le rejeu y est retracé (une trace garde le flux
                    # MLX de son fil), et les jetons suivants restent justes.
                    import threading
                    sorties = {}

                    def ailleurs():
                        try:
                            sorties["a"] = [np.asarray(a.avancer([j], ea)) for j in ids[3:7]]
                        except Exception as e:                   # noqa: BLE001
                            sorties["erreur"] = e
                    t = threading.Thread(target=ailleurs)
                    t.start(), t.join()
                    self.assertNotIn("erreur", sorties, sorties.get("erreur"))
                    for za, j in zip(sorties["a"], ids[3:7]):
                        zb, zr = np.asarray(b.avancer([j], eb)), np.asarray(r.avancer([j], er))
                        ea_r, eb_r = _ecart(za, zr), _ecart(zb, zr)
                        self.assertLessEqual(ea_r, max(2 * eb_r, 5e-3), f"{nom} autre fil : rejeu {ea_r:.2e}, "
                                                                         f"passe ordinaire {eb_r:.2e}")
                    a.fermer(), b.fermer()


if __name__ == "__main__":
    unittest.main()
