# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""Vérifie le bloc Gated DeltaNet (lumen_moteur/blocs/gdn.py) contre une référence NumPy float64 séquentielle écrite
d'après docs/attention.md §4.4, sur les vrais poids des couches 0 et 1 (ignoré si le modèle est absent).

Lancer : .venv/bin/python -m unittest discover -s tests
"""
import unittest

try:
    import mlx.core as mx
except ImportError:                     # Linux, Windows : MLX n'existe que sur Mac
    raise unittest.SkipTest("MLX absent : tests du calcul sur la puce Apple") from None
import numpy as np

from lumen_moteur.blocs.gdn import EtatGDN, gdn
from test_gguf import MODELE

T_TOTAL, COUPURE = 37, 20
# Écarts relatifs tolérés (max |écart| / max |référence|) : les projections passent en float16 (x et sorties
# arrondis à 2^-11 près), le reste est en float32. Mesuré sur 6 tirages et les couches 0 et 1 : 3e-4 à 1e-3.
TOL_SORTIE, TOL_ETAT = 2e-3, 2e-3


def _f64(a) -> np.ndarray:
    return np.array(a.astype(mx.float32), dtype=np.float64)


def reference(x: np.ndarray, P: dict, conv: np.ndarray, S: np.ndarray):
    """Passe avant exacte, jeton par jeton, en float64 (docs/attention.md §4.4). → (y (T, 2560), conv, S)."""
    conv, S = conv.copy(), S.copy()
    QKV, Z = x @ P["attn_qkv"].T, x @ P["attn_gate"].T
    B, A = x @ P["ssm_beta"].T, x @ P["ssm_alpha"].T
    apparie = np.arange(48) % 16                         # tête v j ↔ tête k j % 16
    ys = []
    for t in range(x.shape[0]):
        fen = np.concatenate([conv, QKV[t][None]])        # (4, 10240), la plus ancienne en premier
        c = (P["ssm_conv1d"] * fen.T).sum(axis=1)         # w[c, k], k = 3 = jeton courant
        conv = fen[1:]                                    # entrées BRUTES
        c = c / (1 + np.exp(-c))                          # SiLU
        q, k, v = c[:2048].reshape(16, 128), c[2048:4096].reshape(16, 128), c[4096:].reshape(48, 128)
        q = q / np.sqrt((q ** 2).sum(-1, keepdims=True) + 1e-6) / np.sqrt(128)
        k = k / np.sqrt((k ** 2).sum(-1, keepdims=True) + 1e-6)
        beta = 1 / (1 + np.exp(-B[t]))
        u = A[t] + P["ssm_dt.bias"]
        gamma = np.exp(P["ssm_a"] * np.where(u > 20, u, np.log1p(np.exp(np.minimum(u, 20)))))
        q48, k48 = q[apparie], k[apparie]
        S = gamma[:, None, None] * S                                       # S[j, dk, dv]
        err = v - np.einsum("jkd,jk->jd", S, k48)
        S = S + k48[:, :, None] * (beta[:, None] * err)[:, None, :]
        o = np.einsum("jkd,jk->jd", S, q48)                                # lecture après la mise à jour
        o = o / np.sqrt((o ** 2).mean(-1, keepdims=True) + 1e-6) * P["ssm_norm"]
        o = o / (1 + np.exp(-Z[t].reshape(48, 128)))                       # porte sigmoïde
        ys.append(P["ssm_out"] @ o.reshape(-1))
    return np.array(ys), conv, S


def _ecart(a, b) -> float:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(np.abs(a - b).max() / np.abs(b).max())


@unittest.skipUnless(MODELE.exists(), "modèle absent de cette machine")
class TestGdn(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from lumen_moteur.gguf import ouvrir
        from lumen_moteur.poids import Poids
        cls.m = ouvrir(MODELE)
        cls.poids = Poids(cls.m)

    @classmethod
    def tearDownClass(cls):
        cls.m.fermer()

    def _verifier(self, l: int):
        p = self.poids.couche(l)
        P = {cle: (_f64(val.dense()) if hasattr(val, "dense") else _f64(val)) for cle, val in p.items()
             if cle.startswith(("attn_qkv", "attn_gate", "ssm_"))}
        rng = np.random.default_rng(1000 + l)
        x = rng.standard_normal((T_TOTAL, 2560)).astype(np.float32)      # ordre de grandeur d'une sortie de RMSNorm
        y_ref, conv_ref, S_ref = reference(x.astype(np.float64), P, np.zeros((3, 10240)), np.zeros((48, 128, 128)))
        self.assertTrue(np.all(P["ssm_a"] < 0))

        def comparer(nom, y, etat):
            ecarts = (_ecart(y, y_ref), _ecart(etat.S, S_ref), _ecart(etat.conv, conv_ref))
            print(f"\n  couche {l}, {nom} : sortie {ecarts[0]:.1e}, S {ecarts[1]:.1e}, conv {ecarts[2]:.1e}", end="")
            self.assertLess(ecarts[0], TOL_SORTIE, nom)
            self.assertLess(ecarts[1], TOL_ETAT, nom)
            self.assertLess(ecarts[2], TOL_ETAT, nom)

        # T = 1 enchaîné
        etat = EtatGDN.nouveau()
        ys = []
        for t in range(T_TOTAL):
            ys.append(gdn(mx.array(x[t:t + 1]), p, etat))
            mx.eval(ys[-1], etat.conv, etat.S)
        comparer(f"{T_TOTAL} × T=1", np.concatenate([np.array(y) for y in ys]), etat)

        # T = 37 d'un coup
        etat = EtatGDN.nouveau()
        y = gdn(mx.array(x), p, etat)
        mx.eval(y, etat.conv, etat.S)
        self.assertEqual((y.shape, y.dtype, etat.conv.shape, etat.S.shape),
                         ((T_TOTAL, 2560), mx.float32, (3, 10240), (48, 128, 128)))
        comparer(f"T={T_TOTAL}", np.array(y), etat)

        # T = 37 en deux appels (20 + 17), avec une copie de l'état intermédiaire qui ne doit pas bouger
        etat = EtatGDN.nouveau()
        y1 = gdn(mx.array(x[:COUPURE]), p, etat)
        mx.eval(y1, etat.conv, etat.S)
        instantane = etat.copie()
        S_avant = np.array(instantane.S)
        y2 = gdn(mx.array(x[COUPURE:]), p, etat)
        mx.eval(y2, etat.conv, etat.S)
        comparer(f"{COUPURE} + {T_TOTAL - COUPURE}", np.concatenate([np.array(y1), np.array(y2)]), etat)
        self.assertTrue(np.array_equal(np.array(instantane.S), S_avant))
        del self.poids._couches[l]

    def test_couche_0(self):
        self._verifier(0)

    def test_couche_1(self):
        self._verifier(1)


if __name__ == "__main__":
    unittest.main()
