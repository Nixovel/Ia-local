# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""Vérifie le bloc d'attention QSA (lumen_moteur/blocs/qsa.py) sur les vrais poids de la couche 3, contre une
référence NumPy float64 écrite d'après docs/attention.md §5 (ignoré si le modèle n'est pas sur cette machine).

Lancer : .venv/bin/python -m unittest discover -s tests
"""
import unittest

try:
    import mlx.core as mx
except ImportError:                     # Linux, Windows : MLX n'existe que sur Mac
    raise unittest.SkipTest("MLX absent : tests du calcul sur la puce Apple") from None
import numpy as np

from lumen_moteur.blocs import qsa as module_qsa
from lumen_moteur.blocs.qsa import CacheQSA, qsa
from lumen_moteur.gguf import ouvrir
from lumen_moteur.poids import Poids
from test_gguf import MODELE

COUCHE = 3
TOL_DECOUPAGE = 1e-3      # même calcul MLX, découpé autrement (mesuré : 6e-4)
TOL_REFERENCE = 2e-3      # MLX (projections en float16, K/V en float16) contre NumPy float64 (mesuré : 7e-4)


def _rmsnorm(u, gain):
    return u / np.sqrt(np.mean(u * u, axis=-1, keepdims=True) + 1e-6) * gain


def _rope(u, pos):
    """§5.4 : pour i < 32, la paire (i, i + 32) tourne de pos · 1e7^(−2i/64) ; les dimensions ≥ 64 ne bougent pas."""
    u = u.copy()
    angle = pos * 1e7 ** (-2.0 * np.arange(32) / 64)
    c, s = np.cos(angle), np.sin(angle)
    a, b = u[..., :32].copy(), u[..., 32:64].copy()
    u[..., :32] = a * c - b * s
    u[..., 32:64] = b * c + a * s
    return u


class Reference:
    """Le bloc QSA en NumPy float64, jeton par jeton, directement d'après la spécification (§5.3 à §5.5)."""

    def __init__(self, p):
        f64 = lambda a: np.array(a, dtype=np.float64)
        self.Wq, self.Wk, self.Wv, self.Wo = (f64(p[k].dense()) for k in ("attn_q", "attn_k", "attn_v", "attn_output"))
        self.Wiq, self.Wik = f64(p["indexer.q_proj"].dense()), f64(p["indexer.k_proj"].dense())
        self.gq, self.gk = f64(p["attn_q_norm"]), f64(p["attn_k_norm"])
        self.giq, self.gik = f64(p["indexer.q_norm"]), f64(p["indexer.k_norm"])

    def __call__(self, X, blocs_max):
        """X (N, 2560) aux positions 0 … N − 1 → (Y (N, 2560), vus (N, N) booléen, plus petit écart de score entre
        le dernier bloc retenu et le premier écarté)."""
        X = np.asarray(X, dtype=np.float64)
        N = len(X)
        QG = (X @ self.Wq.T).reshape(N, 24, 512)                      # par tête : [q (256) | porte (256)]
        Q, G = _rmsnorm(QG[:, :, :256], self.gq), QG[:, :, 256:]
        K = _rmsnorm((X @ self.Wk.T).reshape(N, 2, 256), self.gk)
        V = (X @ self.Wv.T).reshape(N, 2, 256)
        QI = _rmsnorm((X @ self.Wiq.T).reshape(N, 4, 128), self.giq)
        brut = X @ self.Wik.T                                          # clés brutes, sans norme ni RoPE
        for t in range(N):
            Q[t], K[t], QI[t] = _rope(Q[t], t), _rope(K[t], t), _rope(QI[t], t)
        K_blocs = np.array([_rope(_rmsnorm(brut[4 * b : 4 * b + 4].mean(axis=0), self.gik), 4 * b)
                            for b in range(N // 4)]).reshape(-1, 128)

        Y, vus, marge = np.zeros((N, 2560)), np.zeros((N, N), dtype=bool), np.inf
        for t in range(N):
            n_c = (t + 1) // 4
            if n_c <= blocs_max:
                sel = np.arange(t + 1)
            else:
                score = np.maximum(QI[t] @ K_blocs[:n_c].T, 0).sum(axis=0) / np.sqrt(128)
                ordre = np.argsort(-score, kind="stable")             # égalités : indice croissant
                marge = min(marge, score[ordre[blocs_max - 1]] - score[ordre[blocs_max]])
                top = ordre[:blocs_max]
                sel = np.concatenate([(4 * top[:, None] + np.arange(4)).ravel(), np.arange(4 * n_c, t + 1)])
            vus[t, sel] = True
            O = np.empty((24, 256))
            for h in range(24):
                s = K[sel, h // 12] @ Q[t, h] / 16
                w = np.exp(s - s.max())
                O[h] = (w / w.sum()) @ V[sel, h // 12]
            Y[t] = self.Wo @ (O * (1 / (1 + np.exp(-G[t])))).reshape(6144)
        return Y, vus, marge


def entrees(N, graine):
    """N vecteurs comme en sortie d'une RMSNorm (RMS 1 par ligne), avec une part commune (des états voisins se
    ressemblent)."""
    rng = np.random.default_rng(graine)
    X = 0.5 * rng.standard_normal(2560) + rng.standard_normal((N, 2560))
    return (X / np.sqrt(np.mean(X * X, axis=-1, keepdims=True))).astype(np.float32)


def ecart(a, b):
    """Pire écart relatif ligne par ligne : max_t ‖a_t − b_t‖ / ‖b_t‖."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float((np.linalg.norm(a - b, axis=-1) / np.linalg.norm(b, axis=-1)).max())


def executer(p, X, morceaux, cache=None, **options):
    """Passe X (les jetons qui suivent ceux du cache, neuf par défaut) en appels de tailles `morceaux`.
    Renvoie (Y, vus) : vus est (fin, fin) booléen en positions absolues, rempli pour les lignes de X."""
    if cache is None:
        cache = CacheQSA.nouveau()
    debut = cache.longueur
    fin = debut + sum(morceaux)
    ys, vus, i = [], np.zeros((fin, fin), dtype=bool), 0
    for T in morceaux:
        traces = []
        y = qsa(mx.array(X[i : i + T]), p, cache, traces=traces, **options)
        mx.eval(y)
        ys.append(np.array(y))
        vus[debut + i : debut + i + T, : debut + i + T] = np.array(traces[0])
        i += T
    return np.concatenate(ys), vus


@unittest.skipUnless(MODELE.exists(), "modèle absent de cette machine")
class TestQSA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = ouvrir(MODELE)
        cls.p = Poids(cls.m).couche(COUCHE)
        cls.ref = Reference(cls.p)

    @classmethod
    def tearDownClass(cls):
        del cls.p, cls.ref
        cls.m.fermer()

    def test_decoupage_et_reference_dense(self):
        """29 jetons : un par un, d'un coup ou en 2 appels donnent la même chose, et la référence float64."""
        X = entrees(29, graine=1)
        y_un, vus_un = executer(self.p, X, [1] * 29)
        y_bloc, vus_bloc = executer(self.p, X, [29])
        y_deux, _ = executer(self.p, X, [13, 16])
        self.assertLess(ecart(y_un, y_bloc), TOL_DECOUPAGE)
        self.assertLess(ecart(y_deux, y_bloc), TOL_DECOUPAGE)
        causal = np.tril(np.ones((29, 29), dtype=bool))
        self.assertTrue((vus_un == causal).all() and (vus_bloc == causal).all())
        y_ref, vus_ref, _ = self.ref(X, blocs_max=512)
        self.assertTrue((vus_ref == causal).all())
        self.assertLess(ecart(y_bloc, y_ref), TOL_REFERENCE)
        self.assertLess(ecart(y_un, y_ref), TOL_REFERENCE)

    def test_indexeur_petit_budget(self):
        """Budget de 3 blocs sur 40 jetons : mêmes positions vues et mêmes sorties que la référence, en génération
        (un jeton à la fois) comme en lecture de prompt (d'un coup, ou en morceaux qui coupent un bloc)."""
        budget, N = 3, 40
        X = entrees(N, graine=2)
        # Avec les vrais poids, le bloc du jeton courant gagne presque toujours. Pour vérifier qu'il n'est pas
        # forcé, le dernier bloc vaut [a, −a, b, −b] : sa clé moyenne est nulle, son score aussi, il est écarté.
        X[37], X[39] = -X[36], -X[38]
        y_ref, vus_ref, marge = self.ref(X, blocs_max=budget)
        causal = np.tril(np.ones((N, N), dtype=bool))
        # Le test a du sens : dense jusqu'à p = 4·3 + 2 = 14, clairsemé ensuite, pas d'égalité ambiguë au seuil,
        # et la dernière ligne (queue vide) ne voit pas son propre jeton.
        self.assertTrue((vus_ref[:15] == causal[:15]).all())
        self.assertTrue(all((vus_ref[t] != causal[t]).any() for t in range(15, N)))
        self.assertGreater(marge, 1e-3)
        self.assertFalse(vus_ref[N - 1, N - 1])
        for morceaux in ([1] * N, [N], [10, 30], [17, 23], [17] + [1] * 23):
            with self.subTest(morceaux=morceaux if len(morceaux) < 5 else f"{len(morceaux)} appels"):
                y, vus = executer(self.p, X, morceaux, blocs_max=budget)
                self.assertTrue((vus == vus_ref).all(), np.argwhere(vus != vus_ref)[:5])
                self.assertLess(ecart(y, y_ref), TOL_REFERENCE)

    def test_retour_arriere(self):
        """Indexeur actif (budget 3) : 30 jetons, 10 autres, retour à 30, puis les 10 bons. Les clés des blocs
        touchés (7 à 9) doivent être recalculées : sinon les positions vues diffèrent de la référence."""
        budget = 3
        X, autre = entrees(40, graine=5), entrees(40, graine=6)
        y_ref, vus_ref, _ = self.ref(X, blocs_max=budget)
        c = CacheQSA.nouveau()
        executer(self.p, X[:30], [30], cache=c, blocs_max=budget)
        executer(self.p, autre[30:40], [1] * 10, cache=c, blocs_max=budget)
        c.longueur = 30
        y, vus = executer(self.p, X[30:40], [4, 1, 5], cache=c, blocs_max=budget)
        self.assertTrue((vus[30:] == vus_ref[30:]).all())
        self.assertLess(ecart(y, y_ref[30:]), TOL_REFERENCE)

    def test_copie_et_paliers(self):
        """Petit palier (8 jetons) pour forcer des agrandissements ; une copie évolue sans toucher l'original."""
        pas = module_qsa.PAS
        module_qsa.PAS = 8
        try:
            X, autre = entrees(20, graine=3), entrees(20, graine=4)
            y_ref = self.ref(X, blocs_max=512)[0]
            c = CacheQSA.nouveau()
            y_debut, _ = executer(self.p, X[:6], [6], cache=c)
            self.assertEqual((c.longueur, c.capacite), (6, 8))
            branche = c.copie()
            executer(self.p, autre[6:20], [5, 9], cache=branche)       # autre suite, agrandit la copie (24)
            self.assertEqual((branche.longueur, branche.capacite), (20, 24))
            self.assertEqual((c.longueur, c.capacite), (6, 8))
            y_suite, _ = executer(self.p, X[6:20], [1] * 14, cache=c)  # l'original n'a pas bougé
            self.assertEqual((c.longueur, c.capacite), (20, 24))
            self.assertLess(ecart(np.concatenate([y_debut, y_suite]), y_ref), TOL_REFERENCE)
        finally:
            module_qsa.PAS = pas


    # ---------- K et V sur 8 bits au-delà d'un seuil (piste 7, décembre 2026)

    def _avec_paliers(self, pas=8):
        avant = module_qsa.PAS
        module_qsa.PAS = pas
        self.addCleanup(setattr, module_qsa, "PAS", avant)

    def test_kv8_sous_le_seuil_rien_ne_change(self):
        """Seuil au-delà de la séquence : mêmes sorties AU BIT PRÈS que sans seuil (les mêmes tableaux float16)."""
        self._avec_paliers()
        X = entrees(40, graine=7)
        for morceaux in ([40], [13, 1, 1, 25]):
            y16, _ = executer(self.p, X, morceaux, cache=CacheQSA(None), blocs_max=3)
            y8, _ = executer(self.p, X, morceaux, cache=CacheQSA(64), blocs_max=3)
            self.assertTrue(np.array_equal(y16, y8))

    def test_kv8_au_dela_du_seuil(self):
        """Seuil 16, budget de 3 blocs, 48 jetons : positions vues identiques à la référence, sorties proches du
        float16 (8 bits par groupes de 64), chaque ligne quantifiée seule (le cache écrit sur 8 bits = le cache float16
        du même découpage quantifié après coup), copie et retour arrière."""
        self._avec_paliers()
        budget, N = 3, 48
        X = entrees(N, graine=8)
        y_ref, vus_ref, marge = self.ref(X, blocs_max=budget)
        y16, _ = executer(self.p, X, [N], cache=CacheQSA(None), blocs_max=budget)
        for morceaux in ([N], [1] * N, [10, 7, 31], [17] + [1] * 31):
            c = CacheQSA(16)
            y, vus = executer(self.p, X, morceaux, cache=c, blocs_max=budget)
            self.assertTrue((vus == vus_ref).all())
            self.assertLess(ecart(y, y16), 2e-2)
            self.assertLess(ecart(y, y_ref), 2e-2)
            self.assertEqual(c.K.shape[2], 16)                                  # float16 jusqu'au seuil seulement
            self.assertEqual(c.Kq.dtype, mx.uint32)
            seize = CacheQSA(None)
            executer(self.p, X, morceaux, cache=seize, blocs_max=budget)
            conv = seize.convertir(16)
            for a, b in zip(conv.cles(N), c.cles(N)):
                self.assertTrue(np.array_equal(np.array(a), np.array(b)), morceaux)
        K0, V0 = (np.array(a) for a in c.cles(N))
        pos = mx.array([47, 3, 16, 15, 20, 0], dtype=mx.int32)
        Kp, Vp = c.rassembler(pos, N)
        self.assertTrue(np.array_equal(np.array(Kp), K0[:, :, [47, 3, 16, 15, 20, 0]]))
        self.assertTrue(np.array_equal(np.array(Vp), V0[:, :, [47, 3, 16, 15, 20, 0]]))
        # copie indépendante, retour arrière au-delà puis en deçà du seuil
        branche = c.copie()
        executer(self.p, entrees(8, graine=9), [8], cache=branche, blocs_max=budget)
        self.assertEqual((c.longueur, branche.longueur), (N, N + 8))
        self.assertTrue(np.array_equal(np.array(c.cles(N)[0]), K0))
        c.longueur = 12
        y, _ = executer(self.p, X[12:], [36], cache=c, blocs_max=budget)
        self.assertLess(ecart(y, y_ref[12:]), 2e-2)

    def test_kv8_verification_exacte(self):
        """Vérification d'un brouillon (lignes_exactes.mode_exact) au-delà du seuil : chaque ligne AU BIT PRÈS celle
        du jeton seul (mêmes positions rassemblées, même déquantification)."""
        from lumen_moteur import lignes_exactes
        if lignes_exactes.disponible():
            self.skipTest(lignes_exactes.disponible())
        self._avec_paliers()
        X = entrees(40, graine=10)
        base = CacheQSA(16)
        executer(self.p, X[:34], [34], cache=base, blocs_max=3)
        un = base.copie()
        seuls = [np.array(qsa(mx.array(X[34 + t : 35 + t]), self.p, un, blocs_max=3)) for t in range(6)]
        lot = base.copie()
        with lignes_exactes.mode_exact():
            y = np.array(qsa(mx.array(X[34:40]), self.p, lot, blocs_max=3))
        for t in range(6):
            self.assertTrue(np.array_equal(y[t : t + 1], seuls[t]), f"ligne {t}")


if __name__ == "__main__":
    unittest.main()
