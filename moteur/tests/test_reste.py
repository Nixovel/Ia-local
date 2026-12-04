# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Vérifie les blocs hors attention sur le vrai modèle (ignoré si le fichier n'est pas sur cette machine) :
  - hachage PLE : vecteurs de test de docs/blocs.md §2.2, et une version NumPy vectorisée indépendante ;
  - table PLE : décodage IQ4_NL de la ligne 13981229, et lecture directe dans le fichier 2 ;
  - hc_mix / combiner, PLE, MoE et tête : comparés à des références NumPy float64 écrites d'après la spec, sur les
    vrais poids (décodés exactement) et des entrées réalistes (plongements de vrais jetons + bruit) ;
  - temps : MoE à T = 1 et T = 64, tête à T = 1 (affichés).

Lancer : .venv/bin/python -m unittest discover -s tests
"""
import math
import time
import unittest

try:
    import mlx.core as mx
except ImportError:                     # Linux, Windows : MLX n'existe que sur Mac
    raise unittest.SkipTest("MLX absent : tests du calcul sur la puce Apple") from None
import numpy as np

from lumen_moteur.blocs import moe as module_moe
from lumen_moteur.blocs.entree_sortie import plongements, tete
from lumen_moteur.blocs.hyper import combiner, hc_mix
from lumen_moteur.blocs.moe import moe, router
from lumen_moteur.blocs.ple import EtatPLE, TablePLE, lignes_ple, ple
from lumen_moteur.gguf import ouvrir
from lumen_moteur.poids import Experts, Poids
from lumen_moteur.quants import decoder, matrice
from test_gguf import MODELE

EPS = 1e-6
TOL = 1e-3                           # écart relatif toléré (poids et activations en float16 côté MLX)
EOS = 248044
# Séquence de docs/blocs.md §2.2 et lignes attendues pour les têtes 0, 7, 8 et 15
SEQ = [248045, 846, 198, 248044, 9707]
ATTENDU = [
    [13981229, 146384625, 173637879, 312970430],
    [4908448, 159207155, 170314019, 308659387],
    [4582007, 145212418, 163775156, 317942745],
    [16849591, 158125394, 172066454, 306781843],
    [16410909, 152932897, 169641436, 300984276],
]
# Une phrase de jetons ordinaires et spéciaux, avec un EOS (248044) et un <|im_end|> (248046) au milieu
IDS12 = [248045, 846, 198, 9707, 11, 248044, 3555, 248046, 198, 248045, 77091, 198]


# ---------- références NumPy float64, d'après docs/blocs.md

def exact(m, nom) -> np.ndarray:
    """Tenseur décodé exactement (valeurs float32 de ggml), forme numpy (…, ne1, ne0), en float64."""
    t = m.tenseurs[nom]
    return decoder(t.nom_type, m.octets(nom)).reshape(tuple(reversed(t.dims))).astype(np.float64)


def ecart(a, b) -> float:
    """Écart relatif ‖a − b‖ / ‖b‖."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def silu(x):
    return x * sig(x)


def ref_gnorm(X, gamma):
    """X (…, 4, 2560) : rms par flux (2560 valeurs), puis × γ_s."""
    return X / np.sqrt(np.mean(X * X, axis=-1, keepdims=True) + EPS) * gamma.reshape(X.shape[-2:])


def ref_hc_mix(R, norme, W_down, W_up, W_inj=None):
    T = R.shape[0]
    X = ref_gnorm(R, norme)
    x = X.reshape(T, -1)
    lo = silu(x @ W_down.T / 4)
    gt = sig(lo @ W_up.T).reshape(X.shape)
    xin = (gt * X).mean(axis=1)
    inj = None if W_inj is None else 2 * sig(x @ W_inj.T / 4)
    return xin, inj


def ref_hachage(ids, meta) -> np.ndarray:
    """Hachage n-gram vectorisé en uint64 (indépendant de lignes_ple) : (T, 16) indices, début de séquence."""
    m = np.array(meta["qwen4exp.ple.layer_multipliers"], np.uint64)
    vocab = np.array(meta["qwen4exp.ple.head_vocab_sizes"], np.uint64)
    decal = np.array(meta["qwen4exp.ple.head_offsets"], np.uint64)
    eos = meta["qwen4exp.ple.eos_token_id"]
    a = np.array(ids, np.int64)
    t1 = np.concatenate([[-1], a[:-1]])                   # −1 : avant le début
    t2 = np.concatenate([[-1, -1], a[:-2]])[: len(a)]
    coupe1 = (t1 < 0) | (t1 == eos)
    coupe2 = coupe1 | (t2 < 0) | (t2 == eos)
    c0 = a.astype(np.uint64)
    c1 = np.where(coupe1, eos, t1).astype(np.uint64)
    c2 = np.where(coupe2, eos, t2).astype(np.uint64)
    mix2 = (c0 * m[0]) ^ (c1 * m[1])
    mix3 = mix2 ^ (c2 * m[2])
    return np.concatenate([mix2[:, None] % vocab[:8] + decal[:8], mix3[:, None] % vocab[8:] + decal[8:]],
                          axis=1).astype(np.int64)


K_IQ4 = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], np.float64)


def ref_lignes_table(m, lignes) -> np.ndarray:
    """Lignes IQ4_NL lues directement dans le fichier 2 (octet 192 + 90·r) et décodées d'après la spec."""
    t = m.tenseurs["per_layer_token_embd.weight"]
    sortie = []
    with open(t.fichier, "rb") as f:
        for r in np.asarray(lignes).reshape(-1):
            f.seek(t.offset + 90 * int(r))
            b = np.frombuffer(f.read(90), np.uint8).reshape(5, 18)
            d = b[:, 0:2].copy().view("<f2").astype(np.float64)                 # (5, 1)
            qs = b[:, 2:18]
            sortie.append((d * np.concatenate([K_IQ4[qs & 15], K_IQ4[qs >> 4]], axis=1)).reshape(160))
    return np.array(sortie).reshape(*np.shape(lignes), 160)


def ref_ple(m, R, ids, l=1):
    """Ajout du PLE (G + C) pour une séquence entière (historique de conv à zéro), en float64."""
    T = len(ids)
    e = ref_lignes_table(m, ref_hachage(ids, m.meta)).reshape(T, 2560)
    W_K, W_V = exact(m, f"blk.{l}.ple_key.weight"), exact(m, f"blk.{l}.ple_value.weight")
    gK, gQ, gC = (exact(m, f"blk.{l}.ple_norm_{n}.weight") for n in ("key", "query", "conv"))
    t = m.tenseurs[f"blk.{l}.ple_conv1d.weight"]
    w = np.frombuffer(m.octets(t.nom), "<f2").astype(np.float64).reshape(10240, 4)   # w[ch, k] à ch·4 + k
    k = (e @ W_K.T).reshape(T, 4, 2560)
    v = e @ W_V.T
    s = (ref_gnorm(k, gK) * ref_gnorm(R, gQ)).sum(-1) / math.sqrt(2560)
    g = sig(np.sign(s) * np.sqrt(np.maximum(np.abs(s), 1e-6)))
    G = g[:, :, None] * v[:, None, :]
    N = ref_gnorm(G, gC).reshape(T, 10240)
    C = np.zeros_like(N)
    for t_ in range(T):
        for j in range(4):
            src = t_ - (3 - j) * 3                                           # taps t−9, t−6, t−3, t
            if src >= 0:
                C[t_] += w[:, j] * N[src]
    return G + silu(C).reshape(T, 4, 2560)


def ref_moe(m, x, l):
    """Bloc MoE en float64 : renvoie y (T, 2560) et les experts choisis (T, 10)."""
    W_r = exact(m, f"blk.{l}.ffn_gate_inp.weight")
    logits = x @ W_r.T
    p = np.exp(logits - logits.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    idx = np.argsort(-p, axis=-1, kind="stable")[:, :10]
    y = np.zeros_like(x)
    noms = {proj: f"blk.{l}.ffn_{proj}_exps.weight" for proj in ("gate", "up", "down")}
    for t_ in range(x.shape[0]):
        w = p[t_, idx[t_]] / p[t_, idx[t_]].sum()
        for wk, e in zip(w, idx[t_]):
            mats = {}
            for proj, nom in noms.items():
                tt = m.tenseurs[nom]
                taille = tt.nb_octets // tt.dims[2]
                brut = m.octets(nom)[e * taille : (e + 1) * taille]
                mats[proj] = decoder("Q2_0", brut).reshape(tt.dims[1], tt.dims[0]).astype(np.float64)
            y[t_] += wk * (mats["down"] @ (silu(mats["gate"] @ x[t_]) * (mats["up"] @ x[t_])))
    G, U, D = (exact(m, f"blk.{l}.ffn_{n}_shexp.weight") for n in ("gate", "up", "down"))
    w_sh = exact(m, f"blk.{l}.ffn_gate_inp_shexp.weight").reshape(-1)
    y += sig(x @ w_sh)[:, None] * ((silu(x @ G.T) * (x @ U.T)) @ D.T)
    return y, idx


def residu_realiste(m, ids, rng, echelle=1.0) -> np.ndarray:
    """R (T, 4, 2560) : plongement des vrais jetons sur les 4 flux, chaque flux légèrement différent."""
    e = np.array(plongements(m, ids), np.float64)
    T = len(ids)
    R = e[:, None, :] * (1 + 0.2 * rng.standard_normal((T, 4, 1))) + 0.5 * e.std() * rng.standard_normal((T, 4, 2560))
    return R * echelle


def chrono(f, n=5) -> float:
    """Temps moyen d'un appel en ms (après un appel d'échauffement), calcul MLX compris."""
    mx.eval(f())
    t0 = time.perf_counter()
    for _ in range(n):
        mx.eval(f())
    return (time.perf_counter() - t0) / n * 1000


# ---------- tests

@unittest.skipUnless(MODELE.exists(), "modèle absent de cette machine")
class TestHachagePLE(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = ouvrir(MODELE)
        cls.table = TablePLE(cls.m)

    @classmethod
    def tearDownClass(cls):
        cls.m.fermer()

    def test_vecteurs_de_la_spec(self):
        p1 = p2 = None
        for tok, attendu in zip(SEQ, ATTENDU):
            lignes = lignes_ple(tok, p1, p2, self.m.meta)
            self.assertEqual(len(lignes), 16)
            self.assertEqual([lignes[h] for h in (0, 7, 8, 15)], attendu, f"jeton {tok}")
            p1, p2 = tok, p1
        # Les métadonnées peuvent aussi être passées par l'objet Gguf lui-même
        self.assertEqual(lignes_ple(SEQ[0], None, None, self.m)[0], ATTENDU[0][0])

    def test_hachage_numpy_independant(self):
        rng = np.random.default_rng(3)
        ids = rng.integers(0, 248320, 300)
        ids[rng.integers(0, 300, 25)] = EOS                       # coupures
        ids[rng.integers(0, 300, 10)] = 248046                    # <|im_end|> : haché comme un jeton ordinaire
        ids = [int(i) for i in ids]
        ref = ref_hachage(ids, self.m.meta)
        p1 = p2 = None
        for t, tok in enumerate(ids):
            self.assertEqual(lignes_ple(tok, p1, p2, self.m.meta), ref[t].tolist(), f"position {t}")
            p1, p2 = tok, p1
        self.assertLess(int(ref.max()), 320001446)

    def test_ligne_13981229(self):
        ligne = self.table.lire([13981229])[0]
        self.assertEqual(ligne.dtype, np.float32)
        np.testing.assert_allclose(ligne[:4], [0.012601, -0.006392, 0.002374, -0.011871], atol=1e-6)
        self.assertAlmostEqual(float(np.linalg.norm(ligne)), 0.119999, delta=1e-6)

    def test_table_contre_lecture_directe(self):
        lignes = ref_hachage(IDS12, self.m.meta)                  # (12, 16)
        lu = self.table.lire(lignes)
        self.assertEqual(lu.shape, (12, 16, 160))
        np.testing.assert_array_equal(lu.astype(np.float64), ref_lignes_table(self.m, lignes))


@unittest.skipUnless(MODELE.exists(), "modèle absent de cette machine")
class TestBlocs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = ouvrir(MODELE)
        cls.poids = Poids(cls.m)
        cls.p1 = cls.poids.couche(1)
        cls.experts = Experts(cls.m)
        cls.table = TablePLE(cls.m)
        cls.rng = np.random.default_rng(7)

    @classmethod
    def tearDownClass(cls):
        cls.poids = cls.p1 = None
        cls.m.fermer()

    def test_plongements(self):
        ids = [248045, 846, 0, 248319, 846]
        e = plongements(self.m, ids)
        self.assertEqual((e.shape, e.dtype), ((5, 2560), mx.float32))
        for i, tok in enumerate(ids):
            np.testing.assert_array_equal(np.array(e[i]), np.array(matrice(self.m, "token_embd.weight",
                                                                          lignes=(tok, tok + 1))[0]))
        with self.assertRaises(ValueError):
            plongements(self.m, [248320])

    def test_hc_mix_et_combiner(self):
        R = residu_realiste(self.m, IDS12, self.rng)
        Rm = mx.array(R.astype(np.float32))
        for sous in ("attn", "ffn"):
            noms = [f"blk.1.hc_{sous}_{n}.weight" for n in ("norm", "down", "up", "inject")]
            xr, ir = ref_hc_mix(R, *(exact(self.m, n) for n in noms))
            p = self.p1
            xin, inj = hc_mix(Rm, p[f"hc_{sous}_norm"], p[f"hc_{sous}_down"], p[f"hc_{sous}_up"], p[f"hc_{sous}_inject"])
            self.assertEqual((xin.shape, inj.shape, xin.dtype), ((12, 2560), (12, 4), mx.float32))
            ex, ei = ecart(xin, xr), ecart(inj, ir)
            print(f"\n  hc_mix {sous} couche 1 : écart relatif xin {ex:.1e}, inj {ei:.1e}", end="")
            self.assertLess(ex, TOL)
            self.assertLess(ei, TOL)
            # Sans inject : même xin, inj absent
            xin2, inj2 = hc_mix(Rm, p[f"hc_{sous}_norm"], p[f"hc_{sous}_down"], p[f"hc_{sous}_up"])
            self.assertIsNone(inj2)
            np.testing.assert_array_equal(np.array(xin2), np.array(xin))
            # combine : R_c + inj_c · y
            y = self.rng.standard_normal((12, 2560))
            np.testing.assert_allclose(np.array(combiner(Rm, inj, mx.array(y.astype(np.float32)))),
                                       R + np.array(inj, np.float64)[:, :, None] * y[:, None, :], rtol=1e-5, atol=1e-6)

    def test_ple_reference(self):
        R = residu_realiste(self.m, IDS12, self.rng)
        ref = ref_ple(self.m, R, IDS12)
        etat = EtatPLE.nouveau()
        sortie = ple(mx.array(R.astype(np.float32)), IDS12, self.p1, self.table, etat, self.m.meta)
        self.assertEqual((sortie.shape, sortie.dtype), ((12, 4, 2560), mx.float32))
        delta = np.array(sortie, np.float64) - R.astype(np.float32)
        e = ecart(delta, ref)
        print(f"\n  PLE couche 1, T = 12 : écart relatif de G + C {e:.1e} (|G + C| max {np.abs(ref).max():.2f})", end="")
        self.assertLess(e, TOL)
        self.assertEqual(etat.derniers, [IDS12[-1], IDS12[-2]])
        self.assertEqual(etat.hist.shape, (9, 10240))

    def test_ple_par_morceaux(self):
        """T = 12 d'un coup donne la même chose que T = 5 puis T = 7 (historique et 2 derniers ids repris)."""
        R = mx.array(residu_realiste(self.m, IDS12, self.rng).astype(np.float32))
        etat1 = EtatPLE.nouveau()
        tout = ple(R, IDS12, self.p1, self.table, etat1, self.m.meta)
        etat2 = EtatPLE()
        a = ple(R[:5], IDS12[:5], self.p1, self.table, etat2, self.m.meta)
        sauvegarde = etat2.copie()
        b = ple(R[5:], IDS12[5:], self.p1, self.table, etat2, self.m.meta)
        morceaux = mx.concatenate([a, b], axis=0)
        e = ecart(np.array(morceaux) - np.array(R), np.array(tout) - np.array(R))
        print(f"\n  PLE 12 = 5 + 7 : écart relatif {e:.1e}", end="")
        self.assertLess(e, 1e-4)
        self.assertEqual(etat2.derniers, etat1.derniers)
        np.testing.assert_allclose(np.array(etat2.hist), np.array(etat1.hist), rtol=1e-4, atol=1e-5)
        # La copie n'a pas bougé ; la reprendre redonne le même second morceau
        self.assertEqual(sauvegarde.derniers, [IDS12[4], IDS12[3]])
        b2 = ple(R[5:], IDS12[5:], self.p1, self.table, sauvegarde, self.m.meta)
        np.testing.assert_array_equal(np.array(b2), np.array(b))
        # nouveau() sur une instance la remet à zéro
        self.assertIs(etat2.nouveau(), etat2)
        self.assertEqual(etat2.derniers, [None, None])
        self.assertEqual(float(mx.abs(etat2.hist).max()), 0.0)

    def test_temps_ple(self):
        R = mx.array(residu_realiste(self.m, [846], self.rng).astype(np.float32))
        ms = chrono(lambda: ple(R, [846], self.p1, self.table, EtatPLE(), self.m.meta), n=20)
        lignes = np.random.default_rng(time.time_ns()).integers(0, 320001446, 1024)   # hors du cache, a priori
        t0 = time.perf_counter()
        lu = self.table.lire(lignes)
        froid = (time.perf_counter() - t0) / lignes.size * 1e6
        np.testing.assert_array_equal(lu[:3].astype(np.float64), ref_lignes_table(self.m, lignes[:3]))
        print(f"\n  temps PLE T = 1 : {ms:.2f} ms (table en cache) ; lecture de lignes froides : {froid:.0f} µs par ligne",
              end="")

    def _entree_moe(self, l, ids):
        R = residu_realiste(self.m, ids, self.rng, echelle=20.0)
        noms = [f"blk.{l}.hc_ffn_{n}.weight" for n in ("norm", "down", "up")]
        x, _ = ref_hc_mix(R, *(exact(self.m, n) for n in noms))
        return x

    def test_moe_reference(self):
        l = 5                                        # gate_shexp en Q2_0, up_shexp en Q6_K, down_shexp en Q8_0
        p = self.poids.couche(l)
        ids = [9707, 846, 198, 3555, 11, 77091, 248045]
        x = self._entree_moe(l, ids)
        for T in (1, 7):
            ref, idx_ref = ref_moe(self.m, x[:T], l)
            xm = mx.array(x[:T].astype(np.float32))
            idx, w = router(xm, p)
            np.testing.assert_array_equal(idx, idx_ref)
            self.assertTrue(np.allclose(w.sum(-1), 1, atol=1e-6))
            y = moe(xm, p, self.experts, l)
            self.assertEqual((y.shape, y.dtype), ((T, 2560), mx.float32))
            e = ecart(y, ref)
            print(f"\n  MoE couche {l}, T = {T} : écart relatif {e:.1e}", end="")
            self.assertLess(e, TOL)
            if T > 1:                                # l'autre chemin (paires non triées) donne le même résultat
                seuil = module_moe.SEUIL_TRI
                module_moe.SEUIL_TRI = 10 ** 9
                try:
                    y2 = moe(xm, p, self.experts, l)
                finally:
                    module_moe.SEUIL_TRI = seuil
                e2 = ecart(y2, ref)
                print(f" (sans tri : {e2:.1e})", end="")
                self.assertLess(e2, TOL)

    def test_temps_moe(self):
        l = 5
        p = self.poids.couche(l)
        ids = [int(i) for i in self.rng.integers(0, 248000, 64)]
        x = mx.array(self._entree_moe(l, ids).astype(np.float32))
        for T in (1, 64):
            xt = x[:T]
            idx, w = router(xt, p)
            union = np.unique(idx).tolist()
            t0 = time.perf_counter()
            poids = self.experts.charger(l, union)
            mx.eval(poids)
            charge = (time.perf_counter() - t0) * 1000
            place = np.searchsorted(np.array(union), idx)
            calcul = chrono(lambda: module_moe._experts(xt, poids, place, w))
            total = chrono(lambda: moe(xt, p, self.experts, l), n=3)
            print(f"\n  temps MoE T = {T} ({len(union)} experts distincts) : {total:.1f} ms par appel "
                  f"(premier chargement {charge:.1f} ms ; experts routés seuls, déjà chargés : {calcul:.2f} ms)", end="")


@unittest.skipUnless(MODELE.exists(), "modèle absent de cette machine")
class TestTete(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = ouvrir(MODELE)
        cls.g = Poids(cls.m).globaux()
        cls.rng = np.random.default_rng(11)

    @classmethod
    def tearDownClass(cls):
        cls.g = None
        cls.m.fermer()

    def test_tete_reference(self):
        ids = [846, 9707]
        R = residu_realiste(self.m, ids, self.rng, echelle=30.0)
        xr, _ = ref_hc_mix(R, *(exact(self.m, f"output_hc_{n}.weight") for n in ("norm", "down", "up")))
        # Tête de sortie (Q5_K) décodée par tranches de lignes pour ne pas tout garder en float64
        t = self.m.tenseurs["output.weight"]
        par_ligne = t.nb_octets // t.dims[1]
        brut = self.m.octets("output.weight")
        ref = np.empty((len(ids), t.dims[1]))
        pas = 16384
        for debut in range(0, t.dims[1], pas):
            fin = min(debut + pas, t.dims[1])
            W = decoder("Q5_K", brut[debut * par_ligne : fin * par_ligne]).reshape(fin - debut, t.dims[0])
            ref[:, debut:fin] = xr @ W.astype(np.float64).T
        del brut
        logits = tete(mx.array(R.astype(np.float32)), self.g)
        self.assertEqual((logits.shape, logits.dtype), ((2, 248320), mx.float32))
        lg = np.array(logits, np.float64)
        e = ecart(lg, ref)
        print(f"\n  tête, T = 2 : écart relatif {e:.1e}, écart max {np.abs(lg - ref).max():.3f} "
              f"(logits de {ref.min():.1f} à {ref.max():.1f})", end="")
        self.assertLess(e, TOL)
        # Les 5 meilleurs jetons sont les mêmes
        for t_ in range(len(ids)):
            self.assertEqual(set(np.argsort(-lg[t_])[:5]), set(np.argsort(-ref[t_])[:5]))

    def test_temps_tete(self):
        R = mx.array(residu_realiste(self.m, [846], self.rng).astype(np.float32))
        ms = chrono(lambda: tete(R, self.g), n=10)
        print(f"\n  temps tête T = 1 : {ms:.2f} ms", end="")


if __name__ == "__main__":
    unittest.main()
