# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Vérifie les noyaux Metal maison (lumen_moteur/noyaux.py) et le cache d'experts sur les vrais poids (ignoré si le
modèle n'est pas sur cette machine) :
  - GEMV directs sur les formats GGUF (IQ4_XS, Q3_K, Q5_K, BF16, Q8_0, Q4_K) contre le décodage NumPy exact ;
  - déquantification complète bit à bit identique au décodage NumPy ;
  - MoE Q2_0 sur l'arène (noyaux.moe_q2) contre une référence float64 ;
  - experts_affines (prompt) identique à Experts.charger ;
  - choix des experts du routeur pour beaucoup de jetons (top-k sur la puce) identique au tri complet ;
  - lecture couche par couche du cache (zones tampon, préchauffage, prêt des zones).

Lancer : .venv/bin/python -m unittest discover -s tests
"""
import unittest

try:
    import mlx.core as mx
except ImportError:                     # Linux, Windows : MLX n'existe que sur Mac
    raise unittest.SkipTest("MLX absent : tests du calcul sur la puce Apple") from None
import numpy as np

from lumen_moteur import noyaux
from lumen_moteur.blocs import moe as M
from lumen_moteur.cache_experts import ExpertsEnCache
from lumen_moteur.gguf import ouvrir
from lumen_moteur.poids import Experts, Poids
from lumen_moteur.quants import decoder
from test_gguf import MODELE

NOMS = {"IQ4_XS": "blk.0.attn_qkv.weight", "Q3_K": "blk.0.ffn_up_shexp.weight", "Q5_K": "blk.3.attn_v.weight",
        "BF16": "blk.0.ffn_gate_inp.weight", "Q8_0": "blk.0.ffn_down_shexp.weight", "Q4_K": "blk.0.attn_gate.weight"}


def ecart(a, b) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


@unittest.skipUnless(MODELE.exists(), "modèle absent de cette machine")
class TestNoyaux(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = ouvrir(MODELE)
        cls.rng = np.random.default_rng(0)

    def test_gemv_et_dequantification(self):
        for ty, nom in NOMS.items():
            t = self.m.tenseurs[nom]
            if t.nom_type != ty:                       # le format d'un tenseur peut changer d'un modèle à l'autre
                continue
            K, L = t.dims
            brut = np.frombuffer(self.m.octets(nom), np.uint8).reshape(L, -1)
            W = decoder(ty, brut).reshape(L, K)
            wm = mx.array(brut)
            self.assertTrue(np.array_equal(np.array(noyaux.dequantifier(ty, wm, L, K, mx.float32)), W), ty)
            for T in (1, 3):
                x = self.rng.standard_normal((T, K)).astype(np.float32)
                y = noyaux.gemv(ty, mx.array(x), wm, L, K)
                self.assertLess(ecart(y, x.astype(np.float64) @ W.astype(np.float64).T), 1e-6, f"{ty} T={T}")

    def test_moe_q2(self):
        l, experts = 4, [3, 17, 100, 200, 311, 400, 450, 480, 500, 511]
        arene = mx.zeros((12, noyaux.PLACE), mx.uint8) + 0
        mx.eval(arene)
        vue = np.array(arene, copy=False)
        places = [5, 0, 7, 2, 9, 11, 1, 3, 10, 4]
        mats = {}
        for e, pl in zip(experts, places):
            for k, proj in enumerate(("gate", "up", "down")):
                o = self.m.octets(f"blk.{l}.ffn_{proj}_exps.weight")[e * noyaux.MAT:(e + 1) * noyaux.MAT]
                vue[pl, k * noyaux.MAT:(k + 1) * noyaux.MAT] = np.frombuffer(o, np.uint8)
                forme = (640, 2560) if proj != "down" else (2560, 640)
                mats[(e, proj)] = decoder("Q2_0", np.frombuffer(o, np.uint8)).reshape(forme).astype(np.float64)
        x = self.rng.standard_normal((2, 2560)).astype(np.float32)
        w = self.rng.random((2, 10)).astype(np.float32)
        y = noyaux.moe_q2(mx.array(x), arene, mx.array(np.array([places, places[::-1]], np.int32)), mx.array(w))
        ref = np.zeros((2, 2560))
        for t, ordre in enumerate((experts, experts[::-1])):
            for r, e in enumerate(ordre):
                g, u = mats[(e, "gate")] @ x[t], mats[(e, "up")] @ x[t]
                ref[t] += w[t, r] * (mats[(e, "down")] @ (g / (1 + np.exp(-g)) * u))
        self.assertLess(ecart(y, ref), 1e-5)

    def test_cache_experts_et_affines(self):
        ex = ExpertsEnCache(self.m, budget_gio=4)
        try:
            self.assertEqual(ex.zones, 2)
            l = 7
            ref = Experts(self.m).charger(l, list(range(512)))
            ex.liberer_zones()
            ex.places_de(l, [1, 2, 3])                                        # quelques experts déjà en cache
            ex.lancer_couche(l, 1)
            places = ex.places_couche(l, 1)
            poids = noyaux.experts_affines(ex.arene, mx.array(places))
            for proj in ("gate", "up", "down"):
                for a, b in zip(poids[proj], ref[proj]):
                    self.assertTrue(bool(mx.array_equal(a, b)), proj)
            ex.adopter(l, 1, [10, 11])
            self.assertTrue(ex.en_cache(l, 10))
            ex.rendre_zones()
            n = ex.nb_libres()
            u = np.zeros((48, 512), np.int64)
            u[0, :5] = [5, 4, 3, 2, 1]
            self.assertEqual(ex.prechauffer(u), 5)
            self.assertEqual(ex.nb_libres(), n - 5)
            self.assertEqual(ex.ordre()[-1], (0, 0))                     # le plus demandé : le plus récent
        finally:
            ex.fermer()

    def test_routeur_beaucoup_de_jetons(self):
        p = Poids(self.m, compact=True).couche(2)
        for T in (16, 600):
            x = mx.array(self.rng.standard_normal((T, 2560)).astype(np.float32))
            idx, w = M.router(x, p, 10)
            probs = np.array(mx.softmax(M._projection_f32(p["ffn_gate_inp"], x), axis=-1))
            i0 = np.argsort(-probs, axis=-1, kind="stable")[:, :10]
            w0 = np.take_along_axis(probs, i0, axis=-1)
            self.assertTrue(np.array_equal(idx, i0))
            self.assertTrue(np.array_equal(w, (w0 / w0.sum(-1, keepdims=True)).astype(np.float32)))


if __name__ == "__main__":
    unittest.main()
