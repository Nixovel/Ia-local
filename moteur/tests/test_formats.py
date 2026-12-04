# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Moteur générique : formats de poids, experts de tout format, détection des modèles.

  - décodeurs Q2_K, Q4_0, Q4_1, Q5_0, Q5_1 (et tous les autres) bit à bit identiques à ceux de Strata, sur les vrais
    tenseurs de CYBER-FROST et sur des blocs aléatoires (formats absents des fichiers) ;
  - i-quants (IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S) : grilles = celles de Strata, décodeurs bit à bit
    identiques sur des blocs aléatoires (échelles ordinaires, nulles, sous-normales, très grandes), experts i-quants
    combinés à Q2_0 / IQ4_NL dans le noyau MoE ; un fichier dont les experts sont en i-quants est « pris en charge » ;
  - passages sans perte vers l'affine de MLX (Q4_0, Q4_1, Q5_0, Q5_1) ;
  - chaque format lu par nos noyaux Metal (FORMATS_GPU) : déquantification bit à bit = NumPy, GEMV ≈ float64 ;
  - experts de CYBER-FROST (gate/up Q2_K, down Q4_0) : arène de taille variable, noyau MoE générique, repli NumPy et
    déquantification pour le prompt, contre une référence float64 ;
  - catalogue : diagnostic (pris en charge ou raison claire), liste des modèles d'un dossier, couches MTP ignorées.

Ignoré pour les parties qui demandent CYBER-FROST s'il n'est pas sur cette machine.
"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from lumen_moteur.catalogue import couches, diagnostic, lister, nom_modele
from lumen_moteur.gguf import TYPES, ouvrir
from lumen_moteur.quants import decoder, vers_affine

try:                                    # MLX n'existe que sur Mac ; sans lui, les tests sans MLX tournent quand même
    import mlx.core as mx
    from lumen_moteur import noyaux
except ImportError:
    mx = noyaux = None
SANS_MLX = "MLX absent : noyaux Metal et affine de MLX (Mac seulement)"

CYBER = Path("~/modeles-ia/cyber-frost-3.8/CYBER-FROST-3.8-Q2_K_S.gguf").expanduser()
FLASH = Path("~/modeles-geants/flash-next-q2_0/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-Q2_0-00001-of-00002.gguf").expanduser()
OUTILS_STRATA = Path("~/.local/share/strata/terminal/0.1.69/tools").expanduser()
PAR_NOM = {v[0]: (v[1], v[2]) for v in TYPES.values()}
ICI = Path(__file__).resolve().parent.parent


def ecart(a, b) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


IQUANTS = ("IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ1_S", "IQ1_M")


def _echelle_iq1_m(b: np.ndarray, d: np.ndarray) -> None:
    """IQ1_M n'a pas de champ d : ses 16 bits sont les 4 quartets hauts des 4 mots d'échelles (octets 48 à 55)."""
    u = d.astype(np.float16).view(np.uint16)
    sc = np.ascontiguousarray(b[:, 48:56]).view("<u2").copy()
    for k in range(4):
        sc[:, k] = (sc[:, k] & 0x0FFF) | (((u >> (4 * k)) & 0xF) << 12)
    b[:, 48:56] = sc.view(np.uint8).reshape(-1, 8)


def blocs_aleatoires(ty: str, n: int, rng, echelles: np.ndarray | None = None) -> np.ndarray:
    """n blocs aléatoires du format `ty`, avec des échelles fp16 finies et raisonnables (ou `echelles`, i-quants)."""
    _, ob = PAR_NOM[ty]
    b = rng.integers(0, 256, size=(n, ob), dtype=np.uint8)
    h = lambda k: np.frombuffer((rng.standard_normal(k) * 0.01).astype(np.float16).tobytes(), np.uint8)
    champs = {"Q4_0": (0, 2), "Q5_0": (0, 2), "Q8_0": (0, 2), "IQ4_NL": (0, 2), "Q2_0": (0, 2), "IQ4_XS": (0, 2),
              "Q4_1": (0, 4), "Q5_1": (0, 4), "Q4_K": (0, 4), "Q5_K": (0, 4), "Q2_K": (80, 84), "Q3_K": (108, 110),
              "Q6_K": (208, 210), **{t: (0, 2) for t in IQUANTS if t != "IQ1_M"}}
    if echelles is not None and ty in IQUANTS:
        if ty == "IQ1_M":
            _echelle_iq1_m(b, echelles)
        else:
            b[:, 0:2] = echelles.astype(np.float16).view(np.uint8).reshape(n, 2)
    elif ty == "IQ1_M":
        _echelle_iq1_m(b, rng.standard_normal(n) * 0.01)
    elif ty in champs:
        a, z = champs[ty]
        b[:, a:z] = h(n * (z - a) // 2).reshape(n, z - a)
    elif ty == "F16":
        b[:] = h(n * ob // 2).reshape(n, ob)
    elif ty == "F32":
        b[:] = np.frombuffer(rng.standard_normal(n * ob // 4).astype(np.float32).tobytes(), np.uint8).reshape(n, ob)
    elif ty == "BF16":
        v = (rng.standard_normal(n * ob // 2).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
        b[:] = np.frombuffer(v.tobytes(), np.uint8).reshape(n, ob)
    return b


class TestFormatsSynthetiques(unittest.TestCase):
    """Sans modèle : blocs aléatoires de chaque format."""

    def setUp(self):
        self.rng = np.random.default_rng(0)

    @unittest.skipUnless((OUTILS_STRATA / "strata_quants.py").exists(), "décodeur de Strata absent")
    def test_identique_a_strata(self):
        sys.path.insert(0, str(OUTILS_STRATA))
        import strata_quants as S

        for ty in ("Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_0", "IQ4_NL", "IQ4_XS"):
            brut = blocs_aleatoires(ty, 2048, self.rng)
            a = decoder(ty, brut.tobytes())
            b = np.asarray(S.dequantize(brut.reshape(-1).copy(), ty), np.float32).reshape(-1)
            self.assertTrue(np.array_equal(a.view(np.uint32), b.view(np.uint32)), ty)

    @unittest.skipUnless((OUTILS_STRATA / "strata_quants.py").exists(), "décodeur de Strata absent")
    def test_iquants_identiques_a_strata(self):
        """Grilles (relevées dans ggml-common.h) = tables de Strata ; décodeurs bit à bit, y compris pour des échelles
        nulles, négatives, sous-normales ou proches du maximum de fp16."""
        sys.path.insert(0, str(OUTILS_STRATA))
        import strata_quant_tables as T
        import strata_quants as S
        from lumen_moteur import grilles_iq

        for nom in grilles_iq.NIVEAUX:
            k = grilles_iq.NIVEAUX[nom][2]
            ref = np.frombuffer(getattr(T, nom.upper() + "_GRID"), dtype=np.int8 if nom == "iq1s" else np.uint8)
            self.assertTrue(np.array_equal(grilles_iq.grille(nom), ref.reshape(-1, k).astype(np.float32)), nom)
        self.assertTrue(np.array_equal(grilles_iq.signes7(np.arange(128)), np.frombuffer(T.KSIGNS_IQ2XS, np.uint8)))
        extremes = np.array([6e-8, -1e-6, 3e-5, 0.0, -0.0, 6.5e4, -1.5e4, 1e-3], np.float32)
        for ty in IQUANTS:
            for echelles in (None, self.rng.choice(extremes, 2048)):
                brut = blocs_aleatoires(ty, 2048, self.rng, echelles)
                a = decoder(ty, brut.tobytes())
                b = np.asarray(S.dequantize(brut.reshape(-1).copy(), ty), np.float32).reshape(-1)
                self.assertTrue(np.array_equal(a.view(np.uint32), b.view(np.uint32)), ty)

    @unittest.skipIf(mx is None, SANS_MLX)
    def test_affine_sans_perte(self):
        for ty in ("Q4_0", "Q4_1", "Q5_0", "Q5_1"):
            lignes, colonnes = 64, 256
            brut = blocs_aleatoires(ty, lignes * colonnes // 32, self.rng).tobytes()
            codes, ech, biais, bits, groupe = vers_affine(ty, brut, lignes, colonnes)
            W = np.array(mx.dequantize(codes, ech, biais, group_size=groupe, bits=bits).astype(mx.float32))
            self.assertTrue(np.array_equal(W, decoder(ty, brut).reshape(lignes, colonnes)), ty)

    @unittest.skipIf(mx is None, SANS_MLX)
    def test_noyaux_tous_les_formats(self):
        L, K = 48, 2560
        for ty in noyaux.FORMATS_GPU:
            pb, _ = PAR_NOM[ty]
            brut = blocs_aleatoires(ty, L * K // pb, self.rng).reshape(L, -1)
            W = decoder(ty, brut).reshape(L, K)
            wm = mx.array(brut)
            deq = np.array(noyaux.dequantifier(ty, wm, L, K, mx.float32))
            self.assertTrue(np.array_equal(deq, W), f"déquantification {ty}")
            x = self.rng.standard_normal((3, K)).astype(np.float32)
            for T in (1, 3):
                y = noyaux.gemv(ty, mx.array(x[:T]), wm, L, K)
                self.assertLess(ecart(y, x[:T].astype(np.float64) @ W.astype(np.float64).T), 1e-6, f"GEMV {ty} T={T}")

    @unittest.skipIf(mx is None, SANS_MLX)
    def test_moe_generique_formats_melanges(self):
        """Noyau MoE générique sur une arène synthétique : formats différents pour gate, up et down."""
        D, F = 2560, 640
        for formats in (("Q2_K", "Q2_K", "Q4_0"), ("Q4_K", "Q6_K", "Q5_1"), ("IQ4_XS", "Q3_K", "Q8_0"),
                        # experts de Flash-Next IQ3_XXS : gate/up en IQ2/IQ3, down en Q2_0 ou IQ4_NL
                        ("IQ3_S", "IQ3_XXS", "IQ4_NL"), ("IQ2_XXS", "IQ2_S", "Q2_0"), ("IQ2_XS", "IQ1_M", "Q2_0"),
                        ("IQ1_S", "IQ3_S", "IQ4_NL")):
            tailles = [F * D // PAR_NOM[f][0] * PAR_NOM[f][1] for f in formats]
            debuts = (0, tailles[0], tailles[0] + tailles[1])
            disp = noyaux.Disposition(formats, debuts, sum(tailles), D, F)
            n = 6
            places_np = np.zeros((n, disp.place), np.uint8)
            mats = []
            for e in range(n):
                m = []
                for j, (fmt, (lig, col)) in enumerate(zip(formats, ((F, D), (F, D), (D, F)))):
                    b = blocs_aleatoires(fmt, lig * col // PAR_NOM[fmt][0], self.rng).reshape(-1)
                    places_np[e, debuts[j] : debuts[j] + b.size] = b
                    m.append(decoder(fmt, b).reshape(lig, col).astype(np.float64))
                mats.append(m)
            arene = mx.array(places_np)
            x = (0.05 * self.rng.standard_normal((2, D))).astype(np.float32)
            places = np.array([[0, 2, 5], [1, 2, 4]], np.int32)
            w = np.array([[0.5, 0.3, 0.2], [0.6, 0.3, 0.1]], np.float32)
            ref = np.zeros((2, D))
            for t in range(2):
                for r in range(3):
                    G, U, Dn = mats[places[t, r]]
                    g = G @ x[t]
                    ref[t] += w[t, r] * (Dn @ (g / (1 + np.exp(-g)) * (U @ x[t])))
            y = noyaux.moe_experts(mx.array(x), arene, mx.array(places), mx.array(w), disp)
            self.assertLess(ecart(y, ref), 1e-5, str(formats))
            Wd = noyaux.experts_dequantifies(arene, mx.array(np.array([3], np.int32)), disp, mx.float32)
            for j, proj in enumerate(("gate", "up", "down")):
                self.assertTrue(np.array_equal(np.array(Wd[proj][0]), mats[3][j].astype(np.float32)), f"{formats} {proj}")


@unittest.skipUnless(CYBER.exists(), "CYBER-FROST absent de cette machine")
class TestCyberFrost(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = ouvrir(CYBER)

    @classmethod
    def tearDownClass(cls):
        cls.m.fermer()

    @unittest.skipUnless((OUTILS_STRATA / "strata_quants.py").exists(), "décodeur de Strata absent")
    def test_vrais_tenseurs_identiques_a_strata(self):
        sys.path.insert(0, str(OUTILS_STRATA))
        import strata_quants as S

        vus = {}
        for t in self.m.tenseurs.values():
            vus.setdefault(t.nom_type, []).append(t)
        self.assertTrue({"Q2_K", "Q4_0", "Q5_1", "Q4_K", "Q8_0", "F32"} <= set(vus))
        for ty, ts in vus.items():
            for t in ts[:: max(1, len(ts) // 3)][:3]:
                ob = PAR_NOM[ty][1]
                brut = bytes(self.m.octets(t.nom)[: min(t.nb_octets, 1 << 19) // ob * ob])
                a = decoder(ty, brut)
                b = np.asarray(S.dequantize(np.frombuffer(brut, np.uint8).copy(), ty), np.float32).reshape(-1)
                self.assertTrue(np.array_equal(a.view(np.uint32), b.view(np.uint32)), t.nom)

    def test_diagnostic_et_couches(self):
        self.assertIsNone(diagnostic(self.m))
        self.assertEqual(couches(self.m.meta), 48)              # 49 blocs dont 1 couche MTP (blk.48)
        self.assertEqual(nom_modele(CYBER), "lumen-cyber-frost-3.8-q2_k_s")

    @unittest.skipIf(mx is None, SANS_MLX)
    def test_experts_cyber_frost(self):
        from lumen_moteur.blocs import moe as M
        from lumen_moteur.cache_experts import ExpertsEnCache

        ex = ExpertsEnCache(self.m, budget_gio=0.06, nb_couches=couches(self.m.meta))
        try:
            self.assertEqual(ex.taille, 1_996_800)
            self.assertNotIn(48, ex.dispositions)               # couche MTP ignorée
            l = 7
            disp = ex.dispositions[l]
            self.assertEqual(disp.formats, ("Q2_K", "Q2_K", "Q4_0"))
            self.assertEqual(disp.debuts, (0, 537_600, 1_075_200))
            ids = [5, 77, 140, 256, 300, 399, 420, 444, 490, 509]
            pl = np.asarray(ex.places_de(l, ids), np.int32)

            def mat(proj, e):
                t = self.m.tenseurs[f"blk.{l}.ffn_{proj}_exps.weight"]
                n = t.nb_octets // t.dims[2]
                return decoder(t.nom_type, self.m.octets(t.nom)[e * n : (e + 1) * n]).reshape(t.dims[1], t.dims[0])

            rng = np.random.default_rng(3)
            x = rng.standard_normal((2, 2560)).astype(np.float32)
            choix = np.array([rng.permutation(10) for _ in range(2)])
            w = rng.random((2, 10)).astype(np.float32)
            w /= w.sum(1, keepdims=True)
            ref = np.zeros((2, 2560))
            for t in range(2):
                for r in range(10):
                    e = ids[choix[t, r]]
                    g = mat("gate", e).astype(np.float64) @ x[t]
                    h = g / (1 + np.exp(-g)) * (mat("up", e).astype(np.float64) @ x[t])
                    ref[t] += w[t, r] * (mat("down", e).astype(np.float64) @ h)
            places = pl[choix]
            y = noyaux.moe_experts(mx.array(x), ex.arene, mx.array(places), mx.array(w), disp)
            self.assertLess(ecart(y, ref), 1e-5)
            yn = M._routes_numpy(mx.array(x), ex, places, w, disp)
            self.assertLess(ecart(yn, ref), 1e-5)
            Wd = noyaux.experts_dequantifies(ex.arene, mx.array(pl[:1]), disp, mx.float32)
            for proj in ("gate", "up", "down"):
                self.assertTrue(np.array_equal(np.array(Wd[proj][0]), mat(proj, ids[0])), proj)
        finally:
            ex.fermer()


class TestCatalogue(unittest.TestCase):
    @unittest.skipUnless(FLASH.exists(), "Flash-Next absent de cette machine")
    def test_experts_iquants_pris_en_charge(self):
        """En-tête de Flash-Next (lu seul) avec les types de Flash-Next IQ3_XXS (SC117) : gate/up par couche en IQ2_XXS,
        IQ2_XS, IQ2_S, IQ3_XXS ou IQ3_S, down en Q2_0 ou IQ4_NL, token_embd en IQ3_S → pris en charge ; un format que
        quants.py ne décode pas (TQ1_0) reste refusé avec son nom."""
        numero = {nom: n for n, (nom, _, _) in TYPES.items()}
        g = ouvrir(FLASH, leger=True)
        try:
            gu = ["IQ2_XXS"] * 9 + ["IQ2_XS"] * 10 + ["IQ2_S"] * 10 + ["IQ3_XXS"] * 6 + ["IQ3_S"] * 13
            for l in range(48):
                for proj, ty in (("gate", gu[l]), ("up", gu[l]), ("down", "Q2_0" if l % 8 < 5 else "IQ4_NL")):
                    g.tenseurs[f"blk.{l}.ffn_{proj}_exps.weight"].type = numero[ty]
            g.tenseurs["token_embd.weight"].type = numero["IQ3_S"]
            self.assertIsNone(diagnostic(g))
            g.tenseurs["blk.3.ffn_up_exps.weight"].type = numero["TQ1_0"]
            self.assertIn("TQ1_0", diagnostic(g) or "")
        finally:
            g.fermer()

    def test_lister_dossier(self):
        """Un dossier avec un faux GGUF d'une autre architecture, un morceau 2 isolé et (s'il existe) CYBER-FROST."""
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            entete = bytearray(b"GGUF") + (3).to_bytes(4, "little") + (0).to_bytes(8, "little") + (1).to_bytes(8, "little")
            cle, val = b"general.architecture", b"inconnue"   # une architecture que le moteur n'écrira jamais
            entete += len(cle).to_bytes(8, "little") + cle + (8).to_bytes(4, "little") + len(val).to_bytes(8, "little") + val
            (d / "autre.gguf").write_bytes(bytes(entete))
            (d / "x-00002-of-00002.gguf").write_bytes(bytes(entete))
            (d / "y-00001-of-00002.gguf").write_bytes(bytes(entete))
            if CYBER.exists():
                (d / "sous").mkdir()
                (d / "sous" / "cf.gguf").symlink_to(CYBER)
            fiches = {f["nom"]: f for f in lister([d, d / "absent"])}
            self.assertNotIn("lumen-x", fiches)                   # morceau 2 : pas un modèle à lui seul
            self.assertFalse(fiches["lumen-autre"]["pris_en_charge"])
            self.assertIn("architecture « inconnue »", fiches["lumen-autre"]["raison"])
            self.assertIn("morceaux manquants", fiches["lumen-y"]["raison"])
            if CYBER.exists():
                self.assertTrue(fiches["lumen-cf"]["pris_en_charge"], fiches["lumen-cf"]["raison"])
                self.assertEqual(fiches["lumen-cf"]["taille"], CYBER.stat().st_size)
            # La commande que Lumen appelle : JSON sur la sortie standard, code 0
            r = subprocess.run([sys.executable, "-m", "lumen_moteur", "--lister", str(d)], cwd=ICI,
                               capture_output=True, text=True, timeout=60)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(sorted(f["nom"] for f in json.loads(r.stdout)["modeles"]), sorted(fiches))


if __name__ == "__main__":
    unittest.main()
