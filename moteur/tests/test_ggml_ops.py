# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Lot S3 (docs/multiplateforme.md § 11) : les opérations de ggml, appelées par NOS liaisons ctypes
(lumen_moteur/calcul/ggml/_lib.py), sur le PROCESSEUR seulement (backend CPU de ggml ; jamais Metal ici), contre nos
références :

  TestBibliotheque  version figée, liaisons à jour et toutes liées, variante processeur, structure ggml_tensor,
                    codes et tailles des 24 formats identiques à gguf.py, aucune puce graphique chargée.
  TestFormats       les 24 formats de quants.py (decoder) :
                      - déquantification identique AU BIT PRÈS, par to_float de ggml et par get_rows ;
                      - mul_mat à moins de 1e-3 d'erreur relative, avec des activations exactement représentables
                        dans le format où ggml les convertit (Q8_0, Q8_1, Q8_K, F16, BF16 : voir activations_exactes) ;
                      - l'écart réel avec des activations gaussiennes, que ggml quantifie (comme llama.cpp et
                        Ollama) : mesuré, imprimé à la fin, et borné.
                    Q8_1 n'a ni to_float ni produit dans ggml (format d'activations) : ses blocs se réécrivent sans
                    perte en Q8_0 (mêmes d et q, on jette s), ce que F-ggml fera au chargement.
  TestOperations    mul_mat_id, rms_norm, rope (normal, neox, multi, multi_entrelace, vision ; facteurs, échelle),
                    flash_attn_ext (causal, décodage, fenêtre, puits, softcap, GQA ; cache f16 et q8_0),
                    gated_delta_net (tuile, porte scalaire et par canal), ssm_conv, get_rows et set_rows (f32, f16,
                    q8_0) contre la référence NumPy de l'interface F (calcul/numpy_ref), aux conventions de
                    calcul/interface.py (formes NumPy : ne de ggml = forme retournée).

Sauté proprement si ggml n'est pas compilé pour cette machine (python outils/compiler_ggml.py), ou absent du dossier
LUMEN_GGML_LIB. LUMEN_GGML_FILS : fils de calcul (défaut 4).
Lancer : cd moteur && .venv/bin/python -m unittest discover -s tests -p test_ggml_ops.py -v
"""
from __future__ import annotations

import ctypes
import importlib.util
import math
import os
import sys
import unittest
import zlib
from pathlib import Path

import numpy as np

from lumen_moteur.calcul.ggml import _lib as L
from lumen_moteur.calcul.interface import BLOCS
from lumen_moteur.calcul.numpy_ref import CalculNumpy, PoidsNumpy
from lumen_moteur.gguf import TYPES
from lumen_moteur.quants import DECODEURS, decoder

MOTEUR = Path(__file__).resolve().parent.parent
FILS = int(os.environ.get("LUMEN_GGML_FILS", "4"))
GRAINE = 20261126
FORMATS = sorted(DECODEURS)                                     # les 24 formats de quants.py
CODES = {nom: code for code, (nom, _, _) in TYPES.items()}      # nom GGUF → code (le même que ggml_type)
REF = CalculNumpy()

DISPONIBLE = L.disponible()
RAISON = L.raison() or "ggml compilé"
G: L.Ggml | None = None
BE = None
JOURNAL: list[str] = []                                         # messages du journal de ggml
ECARTS: dict[str, float] = {}                                   # écarts mesurés, imprimés à la fin
_RAPPEL_JOURNAL = None

# Échelles f16 de chaque format (décalage dans le bloc), pour tirer des blocs aux valeurs finies
ECHELLES_F16 = {"Q4_0": (0,), "Q4_1": (0, 2), "Q5_0": (0,), "Q5_1": (0, 2), "Q8_0": (0,), "Q8_1": (0, 2),
                "Q2_0": (0,), "IQ4_NL": (0,), "IQ4_XS": (0,), "Q2_K": (80, 82), "Q3_K": (108,), "Q4_K": (0, 2),
                "Q5_K": (0, 2), "Q6_K": (208,), "IQ2_XXS": (0,), "IQ2_XS": (0,), "IQ2_S": (0,), "IQ3_XXS": (0,),
                "IQ3_S": (0,), "IQ1_S": (0,)}


def setUpModule():
    global G, BE, _RAPPEL_JOURNAL
    if not DISPONIBLE:
        return
    G = L.charger()

    def journal(niveau, texte, _donnees):
        JOURNAL.append((texte or b"").decode("utf-8", "replace"))

    _RAPPEL_JOURNAL = L.RAPPELS["ggml_log_callback"](journal)   # gardé : ggml l'appelle jusqu'à la fin
    G.ggml_log_set(_RAPPEL_JOURNAL, None)
    G.backend("cpu")
    dev = G.ggml_backend_dev_by_type(L.GGML_BACKEND_DEVICE_TYPE_CPU)
    BE = G.ggml_backend_dev_init(dev, None)
    G.ggml_backend_cpu_set_n_threads(BE, FILS)


def tearDownModule():
    if BE:
        G.ggml_backend_free(BE)
    if ECARTS:
        largeur = max(len(k) for k in ECARTS)
        lignes = [f"  {k:<{largeur}}  {v:.2e}" for k, v in ECARTS.items()]
        print("\n[test_ggml_ops] écarts relatifs mesurés (max |ggml − réf| / max |réf|) :\n" + "\n".join(lignes),
              file=sys.stderr)


# ---------------------------------------------------------------------------------------------------------------
# Outils

def ecart(obtenu, attendu) -> float:
    """max |obtenu − attendu| / max |attendu| (float64)."""
    a, b = np.asarray(obtenu, np.float64), np.asarray(attendu, np.float64)
    if a.shape != b.shape:
        raise AssertionError(f"formes {a.shape} et {b.shape}")
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-30))


def octets_aleatoires(r: np.random.Generator, nom_type: str, forme, amplitude: float = 0.02) -> bytes:
    """Octets d'un tenseur GGUF valide (valeurs décodées finies) de format `nom_type` et de forme `forme`."""
    n = int(np.prod(forme))
    if nom_type in ("F32", "F16", "BF16"):
        v = (r.standard_normal(n) * amplitude * 20).astype(np.float32)
        if nom_type == "F32":
            return v.astype("<f4").tobytes()
        if nom_type == "F16":
            return v.astype("<f2").tobytes()
        return (v.view(np.uint32) >> 16).astype("<u2").tobytes()
    poids_bloc, octets_bloc = BLOCS[nom_type]
    nb = n // poids_bloc
    b = r.integers(0, 256, (nb, octets_bloc), dtype=np.uint8)
    for decalage in ECHELLES_F16.get(nom_type, ()):
        d = (r.uniform(0.5, 1.5, nb) * amplitude * r.choice([-1.0, 1.0], nb)).astype("<f2")
        b[:, decalage:decalage + 2] = d.view(np.uint8).reshape(nb, 2)
    if nom_type == "MXFP4":                       # e (E8M0, un octet) : 2^(e − 128) entre 2⁻¹⁰ et 2⁻⁴
        b[:, 0] = r.integers(118, 125, nb)
    if nom_type == "IQ1_M":                       # d : les 4 quartets hauts des 4 mots de 16 bits de la fin
        bits = np.abs(r.uniform(0.5, 1.5, nb) * amplitude).astype("<f2").view("<u2").astype(np.uint32)
        sc = np.ascontiguousarray(b[:, 48:56]).view("<u2").astype(np.uint32)
        for j in range(4):
            sc[:, j] = (sc[:, j] & 0x0FFF) | (((bits >> (4 * j)) & 0xF) << 12)
        b[:, 48:56] = sc.astype("<u2").view(np.uint8).reshape(nb, 8)
    brut = b.tobytes()
    assert np.isfinite(decoder(nom_type, brut)).all(), nom_type
    return brut


def q8_1_vers_q8_0(brut: bytes) -> bytes:
    """Blocs Q8_1 (d f16 | s f16 | 32 × int8) → Q8_0 (d f16 | 32 × int8), sans perte : la valeur est d·q dans les deux
    formats ; s (= d·Σq) ne sert qu'aux produits de ggml."""
    b = np.frombuffer(brut, np.uint8).reshape(-1, 36)
    return np.concatenate([b[:, 0:2], b[:, 4:36]], axis=1).tobytes()


def encoder_q8_0(valeurs) -> bytes:
    """Encodeur Q8_0 (quantize_row_q8_0_ref de ggml) : par 32, d = max|x| / 127 gardé en f16, q = arrondi(x / d)."""
    b = np.asarray(valeurs, np.float32).reshape(-1, 32)
    d = (np.abs(b).max(axis=1) / np.float32(127)).astype(np.float32)
    inv = np.where(d != 0, np.float32(1) / np.where(d != 0, d, np.float32(1)), np.float32(0)).astype(np.float32)
    u = (b * inv[:, None]).astype(np.float32)
    q = (np.sign(u) * np.floor(np.abs(u) + np.float32(0.5))).astype(np.int8)
    return np.concatenate([d.astype("<f2").view(np.uint8).reshape(-1, 2), q.view(np.uint8)], axis=1).tobytes()


def activations_exactes(r: np.random.Generator, forme) -> np.ndarray:
    """Entiers de [−127, 127] × 2⁻⁶ avec un ±127 dans chaque bloc de 32 : ggml les convertit en Q8_0, Q8_1, Q8_K, F16
    ou BF16 (vec_dot_type du format) SANS PERTE (échelle 2⁻⁶ exacte, codes entiers). L'écart restant ne vient que
    de l'ordre des additions : il teste le chemin des poids seul."""
    q = r.integers(-126, 127, forme).astype(np.float32)
    q.reshape(-1, 32)[:, 0] = r.choice([-127.0, 127.0], q.size // 32)
    return (q * np.float32(2.0 ** -6)).astype(np.float32)


class Graphe:
    """Un contexte ggml sans allocation et son graphe, calculés sur le backend processeur (BE)."""

    def __init__(self, n_max: int = 1024):
        self.n_max = n_max
        p = L.ggml_init_params(mem_size=G.ggml_tensor_overhead() * n_max + G.ggml_graph_overhead_custom(n_max, False),
                               mem_buffer=None, no_alloc=True)
        self.ctx = G.ggml_init(p)
        assert self.ctx, "ggml_init"
        self.donnees: list[tuple[int, np.ndarray]] = []
        self.buf = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.buf:
            G.ggml_backend_buffer_free(self.buf)
        G.ggml_free(self.ctx)

    def tenseur(self, code: int, forme) -> int:
        ne = [int(d) for d in reversed(tuple(forme))]
        f = (G.ggml_new_tensor_1d, G.ggml_new_tensor_2d, G.ggml_new_tensor_3d, G.ggml_new_tensor_4d)[len(ne) - 1]
        t = f(self.ctx, code, *ne)
        assert t, f"tenseur {forme}"
        return t

    def entree(self, a) -> int:
        a = np.ascontiguousarray(a)
        code = {np.float32: L.GGML_TYPE_F32, np.float16: L.GGML_TYPE_F16, np.int32: L.GGML_TYPE_I32,
                np.int64: L.GGML_TYPE_I64}[a.dtype.type]
        t = self.tenseur(code, a.shape)
        self.donnees.append((t, a))
        return t

    def poids(self, brut: bytes, nom_type: str, forme) -> int:
        t = self.tenseur(CODES[nom_type], forme)
        self.donnees.append((t, np.frombuffer(brut, np.uint8)))
        return t

    def calculer(self, *sorties: int) -> None:
        gf = G.ggml_new_graph_custom(self.ctx, self.n_max, False)
        for s in sorties:
            G.ggml_build_forward_expand(gf, s)
        self.buf = G.ggml_backend_alloc_ctx_tensors(self.ctx, BE)
        assert self.buf, "allocation des tenseurs"
        for t, a in self.donnees:
            assert G.ggml_nbytes(t) == a.nbytes, (G.ggml_nbytes(t), a.nbytes)
            G.ggml_backend_tensor_set(t, a.ctypes.data, 0, a.nbytes)
        statut = G.ggml_backend_graph_compute(BE, gf)
        assert statut == L.GGML_STATUS_SUCCESS, L.ggml_status(statut).name

    def lire(self, t: int, forme=None) -> np.ndarray:
        """Contenu d'un tenseur contigu : float32, float16, int32, ou octets bruts pour un format quantifié."""
        assert G.ggml_is_contiguous(t), "tenseur non contigu : passer par ggml_cont"
        s = L.tenseur(t)
        n = G.ggml_nbytes(t)
        brut = np.empty(n, np.uint8)
        G.ggml_backend_tensor_get(t, brut.ctypes.data, 0, n)
        dtype = {L.GGML_TYPE_F32: np.float32, L.GGML_TYPE_F16: np.float16, L.GGML_TYPE_I32: np.int32}.get(s.type)
        if dtype is None:
            return brut
        if forme is None:
            forme = tuple(reversed(list(s.ne)[:G.ggml_n_dims(t)]))
        return brut.view(dtype).reshape(forme)


def permute(ctx, t, axes_numpy) -> int:
    """F.permute (sémantique de np.transpose, formes NumPy) → ggml_permute (axes « ne », permutation inverse)."""
    n = len(axes_numpy)
    # axe NumPy i ↔ axe ne (n − 1 − i). Le résultat a pour axe NumPy i l'axe NumPy axes[i] de t :
    # ggml_permute(a, p0, p1, p2, p3) envoie l'axe ne k de a à la position p_k.
    p = [0, 1, 2, 3]
    for i, src in enumerate(axes_numpy):
        p[n - 1 - src] = n - 1 - i
    return G.ggml_permute(ctx, t, *p)


@unittest.skipUnless(DISPONIBLE, RAISON)
class TestBibliotheque(unittest.TestCase):
    def test_version_figee(self):
        info = {}
        for ligne in (MOTEUR / "ggml" / "VERSION.txt").read_text(encoding="utf-8").splitlines():
            if "=" in ligne and not ligne.lstrip().startswith("#"):
                k, _, v = ligne.partition("=")
                info[k.strip()] = v.strip()
        self.assertEqual(G.ggml_version().decode(), info["etiquette"].lstrip("v"))
        self.assertEqual(L.COMMIT_GGML, info["commit"])
        self.assertEqual(L.ETIQUETTE_GGML, info["etiquette"])

    def test_liaisons_a_jour_et_liees(self):
        spec = importlib.util.spec_from_file_location("liaisons_ggml", MOTEUR / "outils" / "liaisons_ggml.py")
        gen = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(gen)
        self.assertEqual(gen.generer(), (MOTEUR / "lumen_moteur/calcul/ggml/_lib.py").read_text(encoding="utf-8"),
                         "_lib.py n'est plus celui que donnent les en-têtes : relancer outils/liaisons_ggml.py")
        self.assertEqual(G.absentes, [], "fonctions déclarées mais absentes des bibliothèques compilées")
        self.assertGreaterEqual(len(L.FONCTIONS), 150)

    def test_variante_processeur(self):
        scores = G.scores("cpu")
        self.assertTrue(scores and max(scores.values()) > 0, scores)
        meilleure = max(scores, key=scores.get)
        self.assertEqual(G.module("cpu").name, meilleure)
        if sys.platform == "darwin":
            self.assertTrue(meilleure.startswith("libggml-cpu-apple_"), meilleure)
        self.assertTrue(G.ggml_cpu_has_neon() or G.ggml_cpu_has_avx2() or G.ggml_cpu_has_avx())

    def test_structure_tenseur(self):
        with Graphe() as gr:
            t = gr.tenseur(L.GGML_TYPE_F16, (7, 5, 3, 2))
            G.ggml_set_name(t, b"essai.poids")
            gr.calculer(t)
            s = L.tenseur(t)
            self.assertEqual(s.type, L.GGML_TYPE_F16)
            self.assertEqual(list(s.ne), [2, 3, 5, 7])
            self.assertEqual(list(s.nb), [2, 4, 12, 60])
            self.assertEqual(s.name, b"essai.poids")                     # champ situé après 12 autres
            self.assertEqual(s.data, G.ggml_get_data(t))
            self.assertEqual(G.ggml_nelements(t), 210)
            self.assertEqual(s.op, L.GGML_OP_NONE)

    def test_formats_comme_gguf(self):
        for nom in FORMATS:
            code = CODES[nom]
            self.assertEqual(getattr(L, f"GGML_TYPE_{nom}"), code, nom)
            self.assertEqual(G.ggml_type_name(code).decode().upper(), nom)
            self.assertEqual((G.ggml_blck_size(code), G.ggml_type_size(code)), BLOCS[nom], nom)

    def test_aucune_puce_graphique(self):
        self.assertEqual(sorted(G.regs), ["cpu"])
        self.assertEqual(G.ggml_backend_dev_count(), 1)
        self.assertEqual(G.ggml_backend_dev_type(G.ggml_backend_dev_get(0)), L.GGML_BACKEND_DEVICE_TYPE_CPU)
        with self.assertRaises(L.GgmlIndisponible):
            G.backend("metal")                                           # sans puce=True : refusé


@unittest.skipUnless(DISPONIBLE, RAISON)
class TestFormats(unittest.TestCase):
    N, K = 24, 512                       # 24 sorties × 512 entrées : 2 blocs de 256, 8 de 64, 16 de 32 par ligne

    def _poids(self, nom):
        r = np.random.default_rng([GRAINE, CODES[nom]])
        brut = octets_aleatoires(r, nom, (self.N, self.K))
        W = decoder(nom, brut).reshape(self.N, self.K)
        # Q8_1 : ggml ne sait pas le lire ; F-ggml le réécrit en Q8_0 au chargement
        return (q8_1_vers_q8_0(brut), "Q8_0") if nom == "Q8_1" else (brut, nom), W, r

    def test_q8_1_sans_to_float(self):
        self.assertFalse(L.traits(G, L.GGML_TYPE_Q8_1).to_float)
        r = np.random.default_rng(GRAINE)
        brut = octets_aleatoires(r, "Q8_1", (4, 64))
        self.assertTrue(np.array_equal(decoder("Q8_1", brut).view(np.uint32),
                                       decoder("Q8_0", q8_1_vers_q8_0(brut)).view(np.uint32)))

    def test_dequantification_au_bit_pres(self):
        for nom in FORMATS:
            with self.subTest(nom):
                (brut, fmt), W, _ = self._poids(nom)
                f = L.vers_flottants(G, CODES[fmt])
                tampon = np.frombuffer(brut, np.uint8)
                if fmt == "F32":                       # ggml n'a pas de to_float pour F32 : les octets sont les valeurs
                    self.assertIsNone(f)
                    sortie = tampon.view("<f4").astype(np.float32)
                else:
                    self.assertIsNotNone(f, f"{fmt} : pas de to_float")
                    sortie = np.empty(self.N * self.K, np.float32)
                    f(tampon.ctypes.data, sortie.ctypes.data, sortie.size)
                diff = np.flatnonzero(sortie.view(np.uint32) != W.reshape(-1).view(np.uint32))
                self.assertEqual(diff.size, 0, f"{nom} : {diff.size} valeurs différentes (première : {diff[:1]})")

    def test_get_rows_au_bit_pres(self):
        ids = np.array([3, 0, 23, 7, 7, 12], np.int32)
        for nom in FORMATS:
            with self.subTest(nom), Graphe() as gr:
                (brut, fmt), W, _ = self._poids(nom)
                t = gr.poids(brut, fmt, (self.N, self.K))
                y = G.ggml_get_rows(gr.ctx, t, gr.entree(ids))
                gr.calculer(y)
                obtenu = gr.lire(y, (len(ids), self.K))
                self.assertTrue(np.array_equal(obtenu.view(np.uint32), W[ids].view(np.uint32)), nom)

    def _mul_mat(self, nom, X):
        (brut, fmt), W, _ = self._poids(nom)
        with Graphe() as gr:
            w = gr.poids(brut, fmt, (self.N, self.K))
            y = G.ggml_mul_mat(gr.ctx, w, gr.entree(X))
            self.assertTrue(G.ggml_backend_supports_op(BE, y), nom)
            gr.calculer(y)
            obtenu = gr.lire(y, (X.shape[0], self.N))
        return obtenu, X.astype(np.float64) @ W.astype(np.float64).T

    def test_mul_mat_activations_exactes(self):
        """Critère du lot S3 : moins de 1e-3 d'erreur relative, pour un jeton (chemin vecteur) et pour 7 (lots)."""
        for nom in FORMATS:
            for T in (1, 7):
                with self.subTest(nom, T=T):
                    r = np.random.default_rng([GRAINE, CODES[nom], T])
                    obtenu, attendu = self._mul_mat(nom, activations_exactes(r, (T, self.K)))
                    e = ecart(obtenu, attendu)
                    ECARTS[f"mul_mat {nom} T={T} (activations exactes)"] = e
                    self.assertLess(e, 1e-3, nom)

    def test_mul_mat_activations_gaussiennes(self):
        """Écart réel : ggml quantifie les activations dans le vec_dot_type du format (Q8_0, Q8_1 ou Q8_K : 8 bits ;
        F16 ; BF16 : 8 bits de mantisse). Borne : 3e-2 en 8 bits, 1e-3 en F16, exact en F32."""
        bornes = {"F32": 1e-5, "F16": 1e-3, "BF16": 3e-2}
        for nom in FORMATS:
            with self.subTest(nom):
                r = np.random.default_rng([GRAINE, CODES[nom], 99])
                obtenu, attendu = self._mul_mat(nom, r.standard_normal((7, self.K)).astype(np.float32))
                e = ecart(obtenu, attendu)
                ECARTS[f"mul_mat {nom} (activations gaussiennes)"] = e
                self.assertLess(e, bornes.get(nom, 3e-2), nom)


@unittest.skipUnless(DISPONIBLE, RAISON)
class TestOperations(unittest.TestCase):
    TOL = 1e-5                            # calculs en f32 contre une référence en f64

    def setUp(self):
        self.r = np.random.default_rng([GRAINE, zlib.crc32(self._testMethodName.encode())])

    def _poids_aleatoires(self, nom, forme):
        brut = octets_aleatoires(self.r, nom, forme)
        if nom == "Q8_1":
            return q8_1_vers_q8_0(brut), "Q8_0", brut
        return brut, nom, brut

    # ---------- MoE

    def test_mul_mat_id(self):
        E, N, Kd, T, k = 6, 16, 256, 5, 3
        for nom in FORMATS:
            for n in (1, k):
                with self.subTest(nom, n=n), Graphe() as gr:
                    brut, fmt, brut_ref = self._poids_aleatoires(nom, (E, N, Kd))
                    x = activations_exactes(self.r, (T, n, Kd))
                    ids = np.stack([self.r.choice(E, k, replace=False) for _ in range(T)]).astype(np.int32)
                    y = G.ggml_mul_mat_id(gr.ctx, gr.poids(brut, fmt, (E, N, Kd)), gr.entree(x), gr.entree(ids))
                    gr.calculer(y)
                    attendu = REF.lin_id(x, PoidsNumpy(np.frombuffer(brut_ref, np.uint8), nom, (E, N, Kd)), ids)
                    e = ecart(gr.lire(y, (T, k, N)), attendu)
                    ECARTS[f"mul_mat_id {nom} n={n}"] = e
                    self.assertLess(e, 1e-3)

    # ---------- normes

    def test_rms_norm(self):
        x = (self.r.standard_normal((5, 4, 96)) * 3).astype(np.float32)
        for gain in (None, "D", "HD"):
            with self.subTest(gain=gain), Graphe() as gr:
                w = None if gain is None else self.r.standard_normal((96,) if gain == "D" else (4, 96)).astype(
                    np.float32)
                y = G.ggml_rms_norm(gr.ctx, gr.entree(x), 1e-6)
                if w is not None:
                    y = G.ggml_mul(gr.ctx, y, gr.entree(w))
                gr.calculer(y)
                e = ecart(gr.lire(y, x.shape), REF.rms_norm(x, w, eps=1e-6))
                ECARTS[f"rms_norm gain={gain}"] = e
                self.assertLess(e, self.TOL)

    # ---------- RoPE

    def _rope(self, mode, *, D=64, dims=64, T=6, H=4, sections=None, echelle=1.0, facteurs=False, base=10000.0):
        x = self.r.standard_normal((T, H, D)).astype(np.float32)
        if mode in ("normal", "neox"):
            pos = self.r.integers(0, 300, T).astype(np.int32)
        else:
            pos = self.r.integers(0, 300, (4, T)).astype(np.int32)
        ff = self.r.uniform(1.0, 4.0, dims // 2).astype(np.float32) if facteurs else None
        codes = {"normal": L.GGML_ROPE_TYPE_NORMAL, "neox": L.GGML_ROPE_TYPE_NEOX, "multi": L.GGML_ROPE_TYPE_MROPE,
                 "multi_entrelace": L.GGML_ROPE_TYPE_IMROPE, "vision": L.GGML_ROPE_TYPE_VISION}
        with Graphe() as gr:
            tx, tp = gr.entree(x), gr.entree(pos.reshape(-1))
            tf = gr.entree(ff) if ff is not None else None
            if mode in ("normal", "neox"):
                y = G.ggml_rope_ext(gr.ctx, tx, tp, tf, dims, codes[mode], 0, base, echelle, 0.0, 1.0, 0.0, 0.0)
            else:
                sec = (ctypes.c_int * 4)(*sections)
                y = G.ggml_rope_multi(gr.ctx, tx, tp, tf, dims, sec, codes[mode], 0, base, echelle, 0.0, 1.0, 0.0,
                                      0.0)
            gr.calculer(y)
            obtenu = gr.lire(y, x.shape)
        attendu = REF.rope(x, pos, dims=dims, mode=mode, base=base, echelle=echelle, sections=sections,
                           facteurs=ff)
        return float(np.abs(obtenu - attendu).max())

    def test_rope(self):
        cas = {
            "normal": dict(mode="normal"),
            "normal partiel (dims 32 sur 64)": dict(mode="normal", dims=32),
            "neox": dict(mode="neox"),
            "neox partiel, échelle 0,25, facteurs": dict(mode="neox", dims=48, echelle=0.25, facteurs=True),
            "neox base 1e6": dict(mode="neox", base=1e6),
            "multi [11, 11, 10, 0]": dict(mode="multi", sections=(11, 11, 10, 0)),
            "multi partiel [8, 6, 6, 4] sur 80": dict(mode="multi", D=80, dims=48, sections=(8, 6, 6, 4)),
            "multi_entrelace [11, 11, 10, 0]": dict(mode="multi_entrelace", sections=(11, 11, 10, 0)),
            "vision [16, 16, 0, 0]": dict(mode="vision", D=64, dims=32, sections=(16, 16, 0, 0)),
        }
        for nom, k in cas.items():
            with self.subTest(nom):
                e = self._rope(**k)
                ECARTS[f"rope {nom} (écart absolu)"] = e
                self.assertLess(e, 2e-4)                   # angles jusqu'à 300 rad calculés en f32 par ggml

    # ---------- attention

    def _attention(self, *, Tq, Tk, Hq=4, Hkv=2, D=64, Dv=64, causale=True, fenetre=None, puits=False,
                   softcap=None, cache="f16", exactes=True, echelle=None):
        r = self.r
        echelle = 1.0 / math.sqrt(D) if echelle is None else echelle
        if exactes:          # q représentable sans perte en F16 et en Q8_0 (ggml convertit q au type des clés)
            q = activations_exactes(r, (Tq, Hq, D))
        else:
            q = r.standard_normal((Tq, Hq, D)).astype(np.float32)
        k = r.standard_normal((Tk, Hkv, D)).astype(np.float32)
        v = r.standard_normal((Tk, Hkv, Dv)).astype(np.float32)
        Pu = r.standard_normal(Hq).astype(np.float32) if puits else None
        pq, pk = np.arange(Tk - Tq, Tk), np.arange(Tk)
        visible = np.ones((Tq, Tk), bool)
        if causale:
            visible &= pk[None, :] <= pq[:, None]
        if fenetre is not None:
            visible &= (pq[:, None] - pk[None, :]) < fenetre
        masque = np.where(visible, 0.0, -np.inf).astype(np.float16)
        with Graphe() as gr:
            if cache == "f16":
                k, v = k.astype(np.float16), v.astype(np.float16)
                tk, tv = gr.entree(k), gr.entree(v)
                k_ref, v_ref = k.astype(np.float32), v.astype(np.float32)
            else:            # cache q8_0 : octets Q8_0 de nos valeurs, relus par decoder
                bk, bv = encoder_q8_0(k), encoder_q8_0(v)
                tk, tv = gr.poids(bk, "Q8_0", k.shape), gr.poids(bv, "Q8_0", v.shape)
                k_ref, v_ref = decoder("Q8_0", bk).reshape(k.shape), decoder("Q8_0", bv).reshape(v.shape)
            tq = permute(gr.ctx, gr.entree(q), (1, 0, 2))                   # (Hq, Tq, D) : ne [D, Tq, Hq]
            tk, tv = permute(gr.ctx, tk, (1, 0, 2)), permute(gr.ctx, tv, (1, 0, 2))
            o = G.ggml_flash_attn_ext(gr.ctx, tq, tk, tv, gr.entree(masque), echelle, 0.0, softcap or 0.0)
            if puits:
                G.ggml_flash_attn_ext_add_sinks(o, gr.entree(Pu))
            self.assertTrue(G.ggml_backend_supports_op(BE, o))
            gr.calculer(o)
            obtenu = gr.lire(o, (Tq, Hq, Dv))                               # ggml rend déjà (Tq, Hq, Dv)
        attendu = REF.attention(q, k_ref, v_ref, echelle=echelle, causale=causale, fenetre=fenetre, puits=Pu,
                                softcap=softcap)
        return ecart(obtenu, attendu)

    def test_flash_attn_ext(self):
        cas = {
            "causale, lecture du prompt (12 × 12)": dict(Tq=12, Tk=12),
            "décodage (1 × 37)": dict(Tq=1, Tk=37),
            "suite de prompt (5 × 40)": dict(Tq=5, Tk=40),
            "fenêtre de 6 (20 × 20)": dict(Tq=20, Tk=20, fenetre=6),
            "fenêtre de 4, décodage (1 × 30)": dict(Tq=1, Tk=30, fenetre=4),
            "puits (9 × 9)": dict(Tq=9, Tk=9, puits=True),
            "puits + fenêtre (16 × 16)": dict(Tq=16, Tk=16, puits=True, fenetre=5),
            "softcap 30, échelle 1 (8 × 8)": dict(Tq=8, Tk=8, softcap=30.0, echelle=1.0),
            "softcap 50 (1 × 24)": dict(Tq=1, Tk=24, softcap=50.0),
            "GQA 8/1 (6 × 6)": dict(Tq=6, Tk=6, Hq=8, Hkv=1),
            "sans masque causal (7 × 11)": dict(Tq=7, Tk=11, causale=False),
            "D 128, Dv 64 (4 × 4)": dict(Tq=4, Tk=4, D=128, Dv=64),
            "cache q8_0 (10 × 10)": dict(Tq=10, Tk=10, cache="q8_0"),
            "cache q8_0, décodage (1 × 33)": dict(Tq=1, Tk=33, cache="q8_0"),
        }
        for nom, k in cas.items():
            with self.subTest(nom):
                e = self._attention(**k)
                ECARTS[f"flash_attn_ext {nom}"] = e
                self.assertLess(e, 1e-4)

    def test_flash_attn_ext_requetes_gaussiennes(self):
        """Écart réel avec un cache f16 : ggml arrondit q en f16 (type des clés) avant les produits."""
        for Tq, Tk in ((1, 40), (12, 12)):
            with self.subTest(Tq=Tq, Tk=Tk):
                e = self._attention(Tq=Tq, Tk=Tk, exactes=False)
                ECARTS[f"flash_attn_ext q gaussien {Tq} × {Tk}"] = e
                self.assertLess(e, 5e-3)

    # ---------- récurrences

    def _gdn(self, *, T, Hk, Hv, S, echelle, kda=False):
        r = self.r
        q = REF.l2_norm(r.standard_normal((T, Hk, S)).astype(np.float32))
        k = REF.l2_norm(r.standard_normal((T, Hk, S)).astype(np.float32))
        v = r.standard_normal((T, Hv, S)).astype(np.float32)
        a = -np.exp(r.standard_normal(Hv)).astype(np.float32)          # ssm_a < 0
        alpha = r.standard_normal((T, Hv, S) if kda else (T, Hv)).astype(np.float32)
        g = (a[:, None] if kda else a) * np.log1p(np.exp(alpha))
        g = g.astype(np.float32)
        beta = (1 / (1 + np.exp(-r.standard_normal((T, Hv))))).astype(np.float32)
        etat = (r.standard_normal((Hv, S, S)) * 0.1).astype(np.float32)
        with Graphe() as gr:
            # ggml multiplie toujours la sortie par 1/√S : F-ggml lui donne q·echelle·√S
            tq = gr.entree((q * np.float32(echelle * math.sqrt(S))).astype(np.float32))
            tg = gr.entree(g if kda else g.reshape(T, Hv, 1))
            tb = gr.entree(beta.reshape(T, Hv, 1))
            ts = gr.entree(np.ascontiguousarray(etat.transpose(0, 2, 1)))  # ggml range S_j transposé : (Hv, Dv, Dk)
            y = G.ggml_gated_delta_net_ext(gr.ctx, tq, gr.entree(k), gr.entree(v), tg, tb, ts, None, None, None, None,
                                           False)
            self.assertTrue(G.ggml_backend_supports_op(BE, y))
            gr.calculer(y)
            brut = gr.lire(y, (T + S, Hv * S))
        o = brut[:T].reshape(T, Hv, S)
        etat_final = brut[T:].reshape(Hv, S, S).transpose(0, 2, 1)
        o_ref, etat_ref = REF.delta_a_porte(q, k, v, g, beta, etat, echelle=echelle, appariement="tuile")
        return ecart(o, o_ref), ecart(etat_final, etat_ref)

    def test_gated_delta_net(self):
        cas = {
            "porte scalaire, Hk 2 → Hv 4, T 7": dict(T=7, Hk=2, Hv=4, S=32, echelle=1 / math.sqrt(32)),
            "un jeton (génération)": dict(T=1, Hk=2, Hv=4, S=32, echelle=1 / math.sqrt(32)),
            "Hk = Hv = 3, échelle 0,3": dict(T=5, Hk=3, Hv=3, S=16, echelle=0.3),
            "porte par canal (KDA)": dict(T=6, Hk=2, Hv=2, S=16, echelle=1 / 4, kda=True),
            "S 128 (Qwen3.5), Hk 2 → Hv 6": dict(T=4, Hk=2, Hv=6, S=128, echelle=1 / math.sqrt(128)),
        }
        for nom, k in cas.items():
            with self.subTest(nom):
                eo, es = self._gdn(**k)
                ECARTS[f"gated_delta_net {nom} : sortie"] = eo
                ECARTS[f"gated_delta_net {nom} : état"] = es
                self.assertLess(eo, 1e-4)
                self.assertLess(es, 1e-4)

    def test_ssm_conv(self):
        """F.conv1d_causale : X = [état ; x] en ggml (concat, transposition), puis ssm_conv ; nouvel état = vue."""
        for T, C, Kc in ((7, 48, 4), (1, 64, 4), (12, 32, 3)):
            with self.subTest(T=T, C=C, K=Kc), Graphe() as gr:
                x = self.r.standard_normal((T, C)).astype(np.float32)
                etat = self.r.standard_normal((Kc - 1, C)).astype(np.float32)
                w = self.r.standard_normal((C, Kc)).astype(np.float32)
                X = G.ggml_concat(gr.ctx, gr.entree(etat), gr.entree(x), 1)         # ne [C, K − 1 + T]
                sx = G.ggml_cont(gr.ctx, G.ggml_transpose(gr.ctx, X))              # ne [K − 1 + T, C]
                sx = G.ggml_reshape_3d(gr.ctx, sx, Kc - 1 + T, C, 1)
                y = G.ggml_ssm_conv(gr.ctx, sx, gr.entree(w))                       # ne [C, T, 1]
                nb1 = L.tenseur(X).nb[1]
                neuf = G.ggml_cont(gr.ctx, G.ggml_view_2d(gr.ctx, X, C, Kc - 1, nb1, T * nb1))
                gr.calculer(y, neuf)
                y_ref, etat_ref = REF.conv1d_causale(x, etat, w)
                e = ecart(gr.lire(y, (T, C)), y_ref)
                ECARTS[f"ssm_conv T={T} C={C} K={Kc}"] = e
                self.assertLess(e, self.TOL)
                self.assertTrue(np.array_equal(gr.lire(neuf, (Kc - 1, C)), etat_ref))

    # ---------- indexation

    def test_get_rows_tenseurs(self):
        """Table Tenseur (…, lignes, largeur) en f32, f16 ou q8_0 (cache KV), mêmes ids pour tout le lot."""
        ids = np.array([4, 0, 9, 4, 2], np.int32)
        table = self.r.standard_normal((2, 10, 64)).astype(np.float32)
        for fmt in ("f32", "f16", "q8_0"):
            with self.subTest(fmt), Graphe() as gr:
                if fmt == "q8_0":
                    brut = encoder_q8_0(table)
                    t = gr.poids(brut, "Q8_0", table.shape)
                    valeurs = decoder("Q8_0", brut).reshape(table.shape)
                else:
                    valeurs = table.astype(np.float16) if fmt == "f16" else table
                    t = gr.entree(valeurs)
                tid = gr.entree(np.tile(ids, (2, 1)))                              # ne [n, 2] : un jeu par lot
                y = G.ggml_get_rows(gr.ctx, t, tid)
                gr.calculer(y)
                attendu = REF.get_rows(np.asarray(valeurs, np.float32), ids)
                self.assertTrue(np.array_equal(gr.lire(y, (2, len(ids), 64)), attendu), fmt)

    def test_set_rows(self):
        """Écriture du cache KV : f32 et f16 au bit près ; q8_0 aux mêmes valeurs que numpy_ref (quantification de
        ggml), comparées en valeur : numpy_ref rend −0,0 là où le code 0 se relit +0,0."""
        ids = np.array([5, 0, 11, 3], np.int32)
        valeurs = self.r.standard_normal((4, 64)).astype(np.float32)
        for fmt in ("f32", "f16", "q8_0"):
            with self.subTest(fmt), Graphe() as gr:
                ref = REF.cache_kv(16, 64, fmt)
                if fmt == "f32":
                    ref[:] = self.r.standard_normal((16, 64)).astype(np.float32)
                depart = np.asarray(ref).copy()
                if fmt == "q8_0":
                    dest = gr.poids(encoder_q8_0(depart), "Q8_0", (16, 64))
                else:
                    dest = gr.entree(depart)
                y = G.ggml_set_rows(gr.ctx, dest, gr.entree(valeurs), gr.entree(ids))
                gr.calculer(y)
                attendu = np.asarray(REF.set_rows(ref, ids, valeurs), np.float32)
                brut = gr.lire(dest)
                if fmt == "q8_0":
                    obtenu = decoder("Q8_0", brut).reshape(16, 64)
                    self.assertTrue(np.array_equal(obtenu, attendu), fmt)
                else:
                    obtenu = brut.astype(np.float32)
                    self.assertTrue(np.array_equal(obtenu.view(np.uint32), attendu.view(np.uint32)), fmt)


if __name__ == "__main__":
    unittest.main()
