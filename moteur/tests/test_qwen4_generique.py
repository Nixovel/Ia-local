# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
qwen4exp générique (décembre 2026) : Qwen4-35B-A3B (largeur 2048, 40 couches, 256 experts dont 8, 16 têtes, GDN de
16 têtes k et 32 têtes v, hyper-connexions de rang 256, tenseurs fusionnés) passe par le même code que Flash-Next.

  TestCatalogue   (partout) le vrai Qwen4-35B-A3B est accepté, son mmproj rattaché (ignoré s'il n'est pas là)
  TestDefusion    (créneau puce) Lineaire.lignes / colonnes et poids._defusionner : morceaux = tranches de la matrice
  TestGdn         (créneau puce) gdn() avec 16 têtes k et 32 têtes v contre une référence float64 jeton par jeton ;
                  et blocs/gdn.reprendre (retour à l'état après n jetons)

Créneau puce : cd moteur && LUMEN_PARITE=mlx .venv/bin/python -m unittest tests.test_qwen4_generique
"""
from __future__ import annotations

import importlib.util
import os
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

AVEC_MLX = importlib.util.find_spec("mlx") is not None
CRENEAU = "mlx" in [n.strip() for n in os.environ.get("LUMEN_PARITE", "").split(",")]
QWEN4 = Path("~/modeles-geants/qwen4-35b-a3b-abliterated-q6_k_xl/"
             "Qwen4-35B-A3B-abliterated-UD-Q6_K_XL-00001-of-00002.gguf").expanduser()


@unittest.skipUnless(QWEN4.exists(), "Qwen4-35B-A3B absent de cette machine")
class TestCatalogue(unittest.TestCase):
    def test_accepte(self):
        from lumen_moteur.catalogue import decrire
        d = decrire(QWEN4)
        self.assertTrue(d["pris_en_charge"], d["raison"])
        self.assertTrue(str(d["vision"] or "").endswith("mmproj-BF16.gguf"))
        self.assertIsNone(d["mtp"])                       # sa tête MTP est dans le GGUF même (couche « nextn »)


def reference_gdn(x, P, conv, S, tk, tv):
    """Passe avant exacte, jeton par jeton, en float64 (comme tests/test_gdn.reference), tk têtes k, tv têtes v."""
    conv, S = conv.copy(), S.copy()
    QKV, Z = x @ P["attn_qkv"].T, x @ P["attn_gate"].T
    B, A = x @ P["ssm_beta"].T, x @ P["ssm_alpha"].T
    apparie = np.arange(tv) % tk
    ys = []
    for t in range(x.shape[0]):
        fen = np.concatenate([conv, QKV[t][None]])
        c = (P["ssm_conv1d"] * fen.T).sum(axis=1)
        conv = fen[1:]
        c = c / (1 + np.exp(-c))
        q, k, v = c[: tk * 128].reshape(tk, 128), c[tk * 128 : 2 * tk * 128].reshape(tk, 128), \
            c[2 * tk * 128 :].reshape(tv, 128)
        q = q / np.sqrt((q ** 2).sum(-1, keepdims=True) + 1e-6) / np.sqrt(128)
        k = k / np.sqrt((k ** 2).sum(-1, keepdims=True) + 1e-6)
        beta = 1 / (1 + np.exp(-B[t]))
        u = A[t] + P["ssm_dt.bias"]
        gamma = np.exp(P["ssm_a"] * np.where(u > 20, u, np.log1p(np.exp(np.minimum(u, 20)))))
        qv, kv = q[apparie], k[apparie]
        S = gamma[:, None, None] * S
        err = v - np.einsum("jkd,jk->jd", S, kv)
        S = S + kv[:, :, None] * (beta[:, None] * err)[:, None, :]
        o = np.einsum("jkd,jk->jd", S, qv)
        o = o / np.sqrt((o ** 2).mean(-1, keepdims=True) + 1e-6) * P["ssm_norm"]
        o = o / (1 + np.exp(-Z[t].reshape(tv, 128)))
        ys.append(P["ssm_out"] @ o.reshape(-1))
    return np.array(ys), conv, S


@unittest.skipUnless(AVEC_MLX and CRENEAU, "créneau puce seulement (LUMEN_PARITE=…,mlx)")
class TestGdn(unittest.TestCase):
    def test_qwen4(self):
        import mlx.core as mx
        from lumen_moteur.blocs.gdn import EtatGDN, gdn, reprendre
        from lumen_moteur.poids import Lineaire
        tk, tv, D, T = 16, 32, 256, 6
        C = 2 * tk * 128 + tv * 128
        rng = np.random.default_rng(4)
        P = {"attn_qkv": rng.normal(0, 0.05, (C, D)), "attn_gate": rng.normal(0, 0.05, (tv * 128, D)),
             "ssm_beta": rng.normal(0, 0.05, (tv, D)), "ssm_alpha": rng.normal(0, 0.05, (tv, D)),
             "ssm_out": rng.normal(0, 0.05, (D, tv * 128)), "ssm_conv1d": rng.normal(0, 0.3, (C, 4)),
             "ssm_a": -np.exp(rng.normal(0, 0.5, tv)), "ssm_dt.bias": rng.normal(0, 0.5, tv),
             "ssm_norm": rng.normal(1, 0.1, 128)}
        p = {k: (Lineaire(W=mx.array(v.astype(np.float32))) if v.ndim == 2 and k != "ssm_conv1d"
                 else mx.array(v.astype(np.float32))) for k, v in P.items()}
        x = rng.normal(0, 1, (T, D))
        etat = EtatGDN.nouveau(tk, tv)
        y = np.array(gdn(mx.array(x.astype(np.float32)), p, etat))
        Pf = {k: np.array(v, dtype=np.float64) for k, v in P.items()}
        y0, c0, S0 = reference_gdn(x, Pf, np.zeros((3, C)), np.zeros((tv, 128, 128)), tk, tv)
        # les produits de MLX à plusieurs lignes ne sont pas en float32 exact (≈ 1e-3, blocs/gdn.py) : la récurrence,
        # elle, l'est ; l'état S est comparé plus finement
        self.assertLess(np.abs(y - y0).max() / np.abs(y0).max(), 5e-3)
        self.assertLess(np.abs(np.array(etat.S) - S0).max() / np.abs(S0).max(), 5e-3)
        self.assertLess(np.abs(np.array(etat.conv) - c0).max() / np.abs(c0).max(), 5e-3)
        # reprendre : l'état après 3 jetons, comme 3 jetons lus seuls
        e1, e2 = EtatGDN.nouveau(tk, tv), EtatGDN.nouveau(tk, tv)
        garde = []
        gdn(mx.array(x.astype(np.float32)), p, e1, garde)
        reprendre(garde[0], 3)
        gdn(mx.array(x[:3].astype(np.float32)), p, e2)
        self.assertTrue(mx.array_equal(e1.S, e2.S).item() and mx.array_equal(e1.conv, e2.conv).item())


@unittest.skipUnless(AVEC_MLX and CRENEAU, "créneau puce seulement (LUMEN_PARITE=…,mlx)")
class TestDefusion(unittest.TestCase):
    def test_lignes_colonnes(self):
        import mlx.core as mx
        from lumen_moteur.poids import Lineaire
        W = np.random.default_rng(1).normal(0, 0.1, (260, 512)).astype(np.float32)
        q = mx.quantize(mx.array(W).astype(mx.float16), group_size=32, bits=8)
        for lin in (Lineaire(W=mx.array(W)), Lineaire(affine=q, forme=(260, 512), bits=8, groupe=32)):
            d = np.array(lin.dense())
            np.testing.assert_array_equal(np.array(lin.lignes(slice(0, 256)).dense()), d[:256])
            np.testing.assert_array_equal(np.array(lin.lignes([3, 1, 259]).dense()), d[[3, 1, 259]])
            np.testing.assert_array_equal(np.array(lin.colonnes(256, 512).dense()), d[:, 256:])

    def test_defusionner(self):
        import mlx.core as mx
        from lumen_moteur import poids as P
        from lumen_moteur.poids import Lineaire
        rng = np.random.default_rng(2)
        tk, tv, D = 16, 32, 64
        C = 2 * tk * 128 + tv * 128
        p = {"hc_attn_down_inject": Lineaire(W=mx.array(rng.normal(size=(260, 8 * D)).astype(np.float32))),
             "attn_qkv_gate": Lineaire(W=mx.array(rng.normal(size=(C + tv * 128, D)).astype(np.float32))),
             "ssm_beta_alpha": Lineaire(W=mx.array(rng.normal(size=(2 * tv, D)).astype(np.float32))),
             "ssm_conv1d": mx.zeros((C, 4))}
        dense = {k: np.array(v.dense()) for k, v in p.items() if isinstance(v, Lineaire)}
        q = P._defusionner(dict(p), {"general.architecture": "qwen4exp", "qwen4exp.hyper_connection.count": 4})
        np.testing.assert_array_equal(np.array(q["hc_attn_down"].dense()), dense["hc_attn_down_inject"][:256])
        np.testing.assert_array_equal(np.array(q["hc_attn_inject"].dense()), dense["hc_attn_down_inject"][256:])
        np.testing.assert_array_equal(np.array(q["attn_qkv"].dense()), dense["attn_qkv_gate"][:C])
        np.testing.assert_array_equal(np.array(q["attn_gate"].dense()), dense["attn_qkv_gate"][C:])
        self.assertEqual((q["ssm_beta"].sorties, q["ssm_alpha"].sorties), (tv, tv))


if __name__ == "__main__":
    unittest.main()
