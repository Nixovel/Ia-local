# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
MTP sur la puce (lot M1) : la vérification d'un brouillon lit n + 1 jetons en une passe ; chaque ligne doit y être
calculée AU BIT PRÈS comme la passe d'un jeton seul, sinon la sortie change avec le MTP. Ces tests le vérifient pour
chaque opération de la passe de qwen35 sur F-mlx, puis pour le modèle entier (miniature aux formats du vrai 27B).

  TestNoyaux       calcul/mlx/noyaux_multi.py contre noyaux_gpu : gemvn = gemv1 (1 à 3 matrices), gemvn_porte_haut =
                   gemv1_porte_haut, attention_lignes = attention1, pour chaque format, T = 2 à 5
  TestOperations   F.lin, lin_groupe, porte_haut (tous les formats du 27B, y compris ceux de noyaux.py : IQ4_XS,
                   IQ4_NL, Q3_K, IQ3_S), rms_norm, rope multi-sections, attention : ligne t de T jetons = un jeton
  TestModele       qwen35 miniature (formats du 27B) sur F-mlx : verifier puis retenir(n) = lecture des n jetons un par
                   un (états GDN, caches KV, tête), et même sortie avec et sans MTP

Seulement dans un créneau puce (règle des créneaux, docs/multiplateforme.md § 11) : LUMEN_PARITE doit contenir « mlx ».
Lancer : cd moteur && LUMEN_PARITE=numpy,mlx .venv/bin/python -m unittest tests.test_mtp_puce -v
"""
from __future__ import annotations

import gc
import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

AVEC_MLX = importlib.util.find_spec("mlx") is not None
CRENEAU = "mlx" in [n.strip() for n in os.environ.get("LUMEN_PARITE", "").split(",")]
FORMATS_V2 = ("Q4_K", "Q5_K", "Q6_K", "Q4_0", "Q5_0", "Q8_0")
FORMATS_27B = ("Q5_K", "Q4_K", "Q6_K", "IQ4_XS", "IQ4_NL", "Q8_0", "Q3_K", "IQ3_S")


@unittest.skipUnless(AVEC_MLX and CRENEAU, "créneau puce seulement (LUMEN_PARITE=…,mlx)")
class _Puce(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import mlx.core as mx
        from test_parite import octets_aleatoires
        from lumen_moteur import calcul
        cls.mx, cls.octets = mx, staticmethod(octets_aleatoires)
        cls.F = calcul.charger("mlx")
        cls.r = np.random.default_rng(20261127)

    def poids(self, fmt: str, sorties: int, entrees: int):
        F = self.F
        w = F.poids_octets(np.frombuffer(self.octets(self.r, fmt, (sorties, entrees)), np.uint8), fmt,
                           (sorties, entrees), nom=f"essai.{fmt}")
        return w

    def x(self, T: int, K: int):
        return self.mx.array(self.r.standard_normal((T, K)).astype(np.float32))

    def egal(self, a, b, msg=""):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b), msg)


class TestNoyaux(_Puce):
    def test_gemvn_comme_gemv1(self):
        for ordre, rl in ((None, None), (4, 1), (4, 2), (4, 4)):          # réglage par défaut, puis l'ordre 4 (O3a)
            with self.subTest(ordre=ordre, rl=rl):
                self._gemvn_comme_gemv1(ordre, rl)

    def _gemvn_comme_gemv1(self, ordre, rl):
        from lumen_moteur.calcul.mlx import noyaux_gpu as G, noyaux_multi as M, projections as P
        garde = (M.ORDRE, M.RL_MULTI)
        M.ORDRE, M.RL_MULTI = ordre, rl
        try:
            self._gemvn_formats(G, M, P, M.FORMATS_K if ordre == 4 else FORMATS_V2)
        finally:
            M.ORDRE, M.RL_MULTI = garde

    def _gemvn_formats(self, G, M, P, formats):
        for fmt in formats:
            for K in (512, 8192):                                    # deux réglages de lignes par groupe SIMD
                ws = [self.poids(fmt, s, K) for s in (96, 40, 72)]
                for w in ws:
                    P._preparer(w, True)
                brut = [w.prep[1] for w in ws]
                for T in range(2, M.NT_MULTI + 1):
                    x = self.x(T, K)
                    for nm in (1, 3):
                        tailles = [w.forme[0] for w in ws[:nm]]
                        y = M.gemvn(fmt, x, brut[:nm], tailles, K)
                        for t in range(T):
                            un = G.gemv1(fmt, x[t : t + 1], brut[:nm], tailles, K)
                            self.egal(y[t : t + 1], un, f"{fmt} K {K} T {T} ligne {t} matrices {nm}")

    def test_porte_haut_comme_gemv1(self):
        from lumen_moteur.calcul.mlx import noyaux_multi as M
        for ordre, rl in ((None, None), (4, 1), (4, 2)):
            garde = (M.ORDRE, M.RL_MULTI)
            M.ORDRE, M.RL_MULTI = ordre, rl
            try:
                self._porte_haut_formats(M.FORMATS_K if ordre == 4 else FORMATS_V2)
            finally:
                M.ORDRE, M.RL_MULTI = garde

    def _porte_haut_formats(self, formats):
        from lumen_moteur.calcul.mlx import noyaux_gpu as G, noyaux_multi as M, projections as P
        for fmt in formats:
            g, u = self.poids(fmt, 136, 1024), self.poids(fmt, 136, 1024)
            P._preparer(g, True)
            P._preparer(u, True)
            for act in ("silu", "gelu", "gelu_erf"):
                for T in (2, 5):
                    x = self.x(T, 1024)
                    h = M.gemvn_porte_haut(fmt, x, g.prep[1], u.prep[1], 136, 1024, act)
                    for t in range(T):
                        self.egal(h[t : t + 1], G.gemv1_porte_haut(fmt, x[t : t + 1], g.prep[1], u.prep[1], 136, 1024,
                                                                    act), f"{fmt} {act} T {T} ligne {t}")

    def test_attention_lignes_comme_attention1(self):
        from lumen_moteur.calcul.mlx import noyaux_gpu as G, noyaux_multi as M
        mx = self.mx
        for n, (H, Hkv, D) in ((40, (16, 4, 256)), (1500, (24, 4, 256)), (300, (8, 2, 64)), (700, (32, 32, 96)),
                               (1030, (16, 8, 256)), (2300, (16, 2, 512))):
            k = mx.array(self.r.standard_normal((n, Hkv, D)).astype(np.float16))
            v = mx.array(self.r.standard_normal((n, Hkv, D)).astype(np.float16))
            for T in (2, 5):
                q = mx.array(self.r.standard_normal((T, H, D)).astype(np.float32))
                o = M.attention_lignes(q, k, v, 0.0625)
                for t in range(T):
                    m = n - T + t + 1
                    self.egal(o[t : t + 1], G.attention1(q[t : t + 1], k[:m], v[:m], 0.0625), f"n {n} T {T} ligne {t}")

    def test_gemv_iq4xs_comme_noyaux(self):
        """IQ4_XS de 2 à 5 jetons (noyaux_multi.gemv_iq4xs, lot O3a) : chaque ligne = le GEMV d'un jeton de noyaux.py."""
        from lumen_moteur import noyaux as N
        from lumen_moteur.calcul.mlx import noyaux_multi as M, projections as P
        for K in (512, 8192):
            w = self.poids("IQ4_XS", 72, K)
            P._preparer(w, True)
            for T in range(2, M.NT_MULTI + 1):
                x = self.x(T, K)
                for rl in (1, 2, 4):
                    y = M.gemv_iq4xs(x, w.prep[1], 72, K, rl)
                    for t in range(T):
                        self.egal(y[t : t + 1], N.gemv("IQ4_XS", x[t : t + 1], w.prep[1], 72, K), f"K {K} T {T} RL {rl}")

    def test_attention_lignes_q8_0(self):
        """Cache q8_0 lu tel quel (lot O3a) : attention_lignes = attention1, ligne par ligne, au bit près."""
        from lumen_moteur.calcul.mlx import noyaux_gpu as G, noyaux_multi as M
        F, mx = self.F, self.mx
        for n, (H, Hkv, D) in ((40, (16, 4, 256)), (1500, (24, 4, 256)), (2300, (24, 4, 256)), (300, (8, 2, 64))):
            caches = []
            for _ in range(2):
                c = F.set_rows(F.cache_kv(n + 5, Hkv * D, "q8_0"), F.entree(np.arange(n, dtype=np.int32)),
                               F.entree(self.r.standard_normal((n, Hkv * D)).astype(np.float32)))
                caches.append(c)
            k, v = (G.CacheQ8(c.q, c.d, c.debut, (n, Hkv, D)) for c in caches)
            for T in (2, 5):
                q = mx.array(self.r.standard_normal((T, H, D)).astype(np.float32))
                o = M.attention_lignes(q, k, v, 0.0625)
                for t in range(T):
                    m = n - T + t + 1
                    km, vm = (G.CacheQ8(c.q, c.d, c.debut, (m, Hkv, D)) for c in (k, v))
                    self.egal(o[t : t + 1], G.attention1(q[t : t + 1], km, vm, 0.0625), f"q8_0 n {n} T {T} ligne {t}")

    def test_argmax_tete(self):
        """F.noyau("argmax_tete") : le meilleur des candidats de la copie 2 bits, recalculés exactement. Avec tous les
        mots pour candidats, c'est l'argmax exact ; avec 32, un mot dont le logit exact (gemv1) domine les 31 autres."""
        from lumen_moteur.calcul.mlx import noyaux_multi as M
        F, mx = self.F, self.mx
        repli = lambda h, w: F.argmax(F.lin(h, w))                    # noqa: E731
        argmax = F.noyau("argmax_tete", repli)
        for fmt in ("Q6_K", "Q4_K", "Q8_0"):
            w = self.poids(fmt, 3000, 512)
            for _ in range(4):
                h = self.x(1, 512)
                exact = np.asarray(F.lin(h, w)).reshape(-1)
                choisi = int(np.asarray(argmax(h, w)).reshape(-1)[0])
                self.assertTrue(0 <= choisi < 3000)
                codes, ech, biais = w.grossiere
                z = np.asarray(mx.quantized_matmul(h.astype(mx.float16), codes, ech, biais, transpose=True,
                                                   group_size=M.GROUPE_GROSSIER, bits=M.BITS_GROSSIERS)).reshape(-1)
                # (les deux derniers candidats sont laissés de côté : égalités de z en float16 à la frontière)
                candidats = np.argsort(-z.astype(np.float64), kind="stable")[: M.K_CANDIDATS - 2]
                self.assertGreaterEqual(exact[choisi], exact[candidats].max(), fmt)
                M.K_CANDIDATS, garde = 3000, M.K_CANDIDATS
                try:
                    self.assertEqual(int(np.asarray(argmax(h, w)).reshape(-1)[0]), int(np.argmax(exact)), fmt)
                finally:
                    M.K_CANDIDATS = garde


class TestOperations(_Puce):
    def test_projections(self):
        F = self.F
        for fmt in FORMATS_27B:
            for K in (512, 1024):
                ws = [self.poids(fmt, 64, K), self.poids(fmt, 32, K), self.poids(fmt, 48, K), self.poids(fmt, 16, K)]
                haut = self.poids(fmt, 64, K)
                # les replis de qwen35.py (projections une à une ; porte, haut puis swiglu)
                groupe = F.noyau("lin_groupe", lambda x, poids, biais: [F.lin(x, w, b) for w, b in zip(poids, biais)])
                porte_haut = F.noyau("porte_haut", lambda x, p, h, act: F.swiglu(F.lin(x, p), F.lin(x, h)))
                for T in (2, 4, 5):
                    x = self.x(T, K)
                    y, g, ph = F.lin(x, ws[0]), groupe(x, ws, [None] * 4), porte_haut(x, ws[0], haut, "silu")
                    for t in range(T):
                        xt = x[t : t + 1]
                        self.egal(y[t : t + 1], F.lin(xt, ws[0]), f"lin {fmt} T {T} ligne {t}")
                        un = groupe(xt, ws, [None] * 4)
                        for i in range(4):
                            self.egal(g[i][t : t + 1], un[i], f"lin_groupe {fmt} T {T} ligne {t} matrice {i}")
                        self.egal(ph[t : t + 1], porte_haut(xt, ws[0], haut, "silu"), f"porte_haut {fmt} T {T} ligne {t}")

    def test_porte_haut_mixte(self):
        """Porte et haut de formats différents (couples du 27B) : un noyau (noyaux_multi.porte_haut_mixte), la ligne t
        de T jetons = le jeton seul, au bit près ; et proche du calcul exact (float64)."""
        from lumen_moteur.quants import decoder
        F = self.F
        porte_haut = F.noyau("porte_haut", lambda x, p, h, act: F.swiglu(F.lin(x, p), F.lin(x, h)))
        for fg, fu in (("IQ4_XS", "Q5_K"), ("Q4_K", "Q5_K"), ("Q4_K", "IQ4_XS"), ("IQ4_XS", "Q4_K"), ("Q6_K", "Q5_K"),
                       ("IQ4_XS", "IQ4_XS"), ("IQ4_XS", "Q3_K"), ("IQ4_NL", "Q5_K")):
            K = 1024
            g, u = self.poids(fg, 64, K), self.poids(fu, 64, K)
            for T in (2, 3, 5):
                x = self.x(T, K)
                ph = porte_haut(x, g, u, "silu")
                for t in range(T):
                    self.egal(ph[t : t + 1], porte_haut(x[t : t + 1], g, u, "silu"), f"{fg}/{fu} T {T} ligne {t}")
            xs = np.asarray(x, np.float64)
            zg = xs @ decoder(fg, g.brut).reshape(64, K).astype(np.float64).T
            zu = xs @ decoder(fu, u.brut).reshape(64, K).astype(np.float64).T
            attendu = zg / (1 + np.exp(-zg)) * zu
            np.testing.assert_allclose(np.asarray(ph), attendu, rtol=1e-4, atol=1e-4 * np.abs(attendu).max(),
                                       err_msg=f"{fg}/{fu}")

    def test_normes_rope_attention(self):
        F, mx = self.F, self.mx
        E, H, Hkv, D = 512, 8, 2, 256
        x = self.x(5, E)
        w = mx.array(self.r.standard_normal(E).astype(np.float32))
        n = F.rms_norm(x, w, eps=1e-6)
        q = mx.array(self.r.standard_normal((5, H, D)).astype(np.float32))
        p0 = 1234
        r = np.arange(p0, p0 + 5, dtype=np.int32)
        rope = dict(dims=64, mode="multi_entrelace", base=1e7, sections=(11, 11, 10, 0))
        tout = F.rope(q, F.entree(np.stack([r, r, r, np.zeros_like(r)])), **rope)
        cache = mx.array(self.r.standard_normal((p0 + 5, Hkv, D)).astype(np.float16))
        att = F.attention(q, cache, cache, echelle=D ** -0.5, causale=True)
        for t in range(5):
            self.egal(n[t : t + 1], F.rms_norm(x[t : t + 1], w, eps=1e-6), f"rms_norm ligne {t}")
            rt = r[t : t + 1]
            self.egal(tout[t : t + 1], F.rope(q[t : t + 1], F.entree(np.stack([rt, rt, rt, np.zeros_like(rt)])), **rope),
                      f"rope ligne {t}")
            m = p0 + t + 1
            self.egal(att[t : t + 1], F.attention(q[t : t + 1], cache[:m], cache[:m], echelle=D ** -0.5, causale=True),
                      f"attention ligne {t}")


class TestModele(_Puce):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        import fabrique
        from lumen_moteur.gguf import ouvrir
        cls._dossier = tempfile.TemporaryDirectory(prefix="lumen-mtp-puce-")
        cls.g = ouvrir(fabrique.fabriquer("qwen35", FORMATS_27B, cls._dossier.name, couches=8, rangs=6, tetes=8,
                                          plongement=512, dim_tete=256, tetes_kv=2, etat=128, groupes=2,
                                          interieur=768))

    @classmethod
    def tearDownClass(cls):
        gc.collect()
        cls.g.fermer()
        cls._dossier.cleanup()

    def arch(self):
        from lumen_moteur import architectures as A
        return A.ouvrir(self.g, self.F, A.Plan(contexte=512))

    def _etat(self, e):
        F = self.F
        sortie = [e.longueur, list(e.ids)]
        for c in e.couches:
            for cle in sorted(c):
                if c[cle] is not None:
                    a = np.asarray(F.vers_numpy(F.convertir(c[cle], "f32")))
                    sortie.append(a[: e.longueur] if cle in ("K", "V") else a)
        h = e.extra.get("mtp_h")
        if h is not None:
            sortie.append(np.asarray(F.vers_numpy(h)))
            for cle in ("K", "V"):
                sortie.append(np.asarray(F.vers_numpy(F.convertir(e.extra["mtp_kv"][cle], "f32")))[: e.longueur - 1])
        return sortie

    def test_verification_comme_pas_a_pas(self):
        arch = self.arch()
        self.assertIsNotNone(arch.mtp)
        V = arch.vocabulaire
        prompt = np.random.default_rng(1).integers(0, V, 40).tolist()
        lus = np.random.default_rng(2).integers(0, V, 5).tolist()
        for n in (1, 2, 4, 5):
            ref = arch.etat_neuf()
            arch.avancer(prompt, ref)
            spec = arch.copier_etat(ref)
            pas = [np.asarray(arch.avancer([i], ref))[0] for i in lus[:n]]
            v = np.asarray(arch.verifier(lus, spec))
            arch.retenir(spec, n)
            for t in range(n):
                self.egal(v[t], pas[t], f"n {n} logits {t}")
            for e in (spec, ref):                     # lignes de la tête encore en attente (lot O3a) : écrites
                arch.mtp.ecrire_attente(e)
            for i, (a, b) in enumerate(zip(self._etat(spec), self._etat(ref))):
                self.egal(np.asarray(a), np.asarray(b), f"n {n} élément d'état {i}")

    def test_meme_sortie_avec_et_sans_mtp(self):
        from lumen_moteur.generateur import GenerateurLumen
        from lumen_moteur.serveur import Echantillonnage
        arch = self.arch()
        ech = Echantillonnage(temperature=0)
        for graine in (3, 4):
            ids = np.random.default_rng(graine).integers(0, arch.vocabulaire, 30).tolist()
            sans = list(GenerateurLumen(arch, "m", 512, mtp="non", journal=lambda *a: None).generer(ids, 40, ech, set()))
            gen = GenerateurLumen(arch, "m", 512, journal=lambda *a: None)
            self.assertEqual(list(gen.generer(ids, 40, ech, set())), sans)
            self.assertGreater(gen.reglage.tours, 5)


if __name__ == "__main__":
    unittest.main()
