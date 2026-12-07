# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Vision de Qwen3.8-Flash-Next (qwen4exp, lot V1 bis de docs/multiplateforme.md) : le projecteur de vision/qwen35.py
branché sur les deux chemins du modèle de texte, sur la miniature qwen4exp de la fabrique (vraies dimensions, 2 couches :
un GDN, puis une QSA avec indexeur qui porte la PLE ; poids F16) et une miniature de projecteur projetée sur 2 560.

  TestDeclarations   MODULES (lu aussi par agent/moteurs.ts) et vision.ouvrir pour qwen4exp ; largeur du modèle de
                     texte lue dans dim ou dans l'en-tête ; brancher refuse une autre largeur ; vrai mmproj de
                     Flash-Next (s'il est là) : lisible, projection 2 560, sans deepstack, mêmes dimensions que celui du
                     27B sauf la projection ; le catalogue le rattache au modèle
  TestPositions      qwen4exp_f._plan_rope et _positions contre get_rope_index de transformers (réécrit dans
                     test_vision_qwen35) : positions des jetons, clé de chaque bloc à la position de son PREMIER jeton
                     (group_starts de transformers), même découpée en passes qui coupent blocs et images ; texte seul :
                     positions = places, indexeur « neox »
  TestRopeMlx        (MLX présent, calcul sur le processeur) blocs/qsa.py : paires → (t, h, w) ; _rope_3d contre
                     mx.fast.rope pour du texte et contre l'IMROPE de transformers (recomposition_frequencies, écrite
                     ici en NumPy) pour des jetons d'image ; modele.Etat.copie garde la table des positions
  TestCheminF        numpy (et ggml-cpu s'il est là) : les plongements des images remplacent ceux des jetons ; mêmes
                     logits d'un appel, en morceaux qui coupent images et blocs, et jeton par jeton ; les positions 3D
                     comptent ; jeton rejoué après une image ; indexeur (budget ramené à 4 blocs) avec des images ;
                     générateur et serveur de bout en bout (props, image_url, reprise d'instantané)
  TestCheminMlx      (LUMEN_PARITE=…,mlx : créneau puce) modele.Modele derrière l'enveloppe qwen4exp, avec des images :
                     mêmes logits que le chemin F (numpy) en un appel, en morceaux, couche par couche, avec l'indexeur,
                     et pour les jetons générés ensuite ; texte seul : Etat.rope reste None

Lancer : cd moteur && .venv/bin/python -m unittest tests.test_vision_qwen4exp -v
"""
from __future__ import annotations

import gc
import importlib.util
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import fabrique  # noqa: E402
from lumen_moteur import architectures as A  # noqa: E402
from lumen_moteur import calcul, outils_appel, vision  # noqa: E402
from lumen_moteur.architectures import qwen35 as arch_qwen35  # noqa: E402
from lumen_moteur.architectures import qwen4exp_f  # noqa: E402
from lumen_moteur.catalogue import ModeleNonPrisEnCharge  # noqa: E402
from lumen_moteur.gabarit import Gabarit  # noqa: E402
from lumen_moteur.generateur import GenerateurLumen  # noqa: E402
from lumen_moteur.gguf import ouvrir  # noqa: E402
from lumen_moteur.serveur import Serveur  # noqa: E402
from lumen_moteur.tokeniseur import Tokeniseur  # noqa: E402
from lumen_moteur.vision import qwen35 as V  # noqa: E402
from test_vision_qwen35 import _data_url, positions_transformers  # noqa: E402

AVEC_MLX = importlib.util.find_spec("mlx") is not None
CRENEAU = "mlx" in [n.strip() for n in os.environ.get("LUMEN_PARITE", "").split(",")]
AVEC_GGML = calcul.disponible("ggml-cpu")
REF = calcul.charger("numpy")
FLASH_NEXT = Path(os.environ.get("LUMEN_FLASH_NEXT", "~/modeles-geants/flash-next-iq3_xxs/"
                                 "Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_XXS-00001-of-00002.gguf")).expanduser()
MMPROJ_FLASH_NEXT = FLASH_NEXT.parent / "mmproj-Qwen3.8-Flash-Next-BF16.gguf"
MMPROJ_27B = Path("~/.lumen/modeles/huihui-qwen3.8-27b-abliterated-ud-q4_k_xl/mmproj.gguf").expanduser()

_MINI: dict = {}


def setUpModule():
    """Une seule miniature de chaque pour tout le module (celle de qwen4exp fait ~400 Mo en F16)."""
    _MINI["dossier"] = tempfile.TemporaryDirectory(prefix="lumen-vision-qwen4exp-", ignore_cleanup_errors=True)
    d = _MINI["dossier"].name
    _MINI["texte"] = ouvrir(fabrique.fabriquer("qwen4exp", "F16", d))
    _MINI["clip"] = ouvrir(fabrique.fabriquer("clip", "F16", d, projection=2560))
    _MINI["clip-256"] = ouvrir(fabrique.fabriquer("clip", "F16", d))


def tearDownModule():
    fabrique.ranger(_MINI.pop("dossier"), *[_MINI.pop(c) for c in ("texte", "clip", "clip-256")])


def _cosinus(a, b) -> float:
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def _image(h: int, w: int, graine: int) -> np.ndarray:
    return np.random.default_rng(graine).integers(0, 256, (h, w, 3)).astype(np.uint8)


class _Base(unittest.TestCase):
    """Le chemin F de qwen4exp (Qwen4ExpF) sur la miniature, et le projecteur miniature (projection 2 560)."""

    calcul_f = "numpy"

    def setUp(self):
        # Sur un Mac, Qwen4Exp() rendrait l'enveloppe de modele.py (MLX) : LUMEN_CALCUL impose le chemin F
        env = mock.patch.dict(os.environ, {"LUMEN_CALCUL": self.calcul_f})
        env.start()
        self.addCleanup(env.stop)
        self.addCleanup(gc.collect)
        self.g = _MINI["texte"]
        self.proj = V.Projecteur(_MINI["clip"], REF, min_jetons=1)
        self.vs, self.pad, self.ve = V.jetons_vision(self.g.meta)

    def arch(self, nom: str = "numpy", contexte: int = 256, **reglages):
        a = A.ouvrir(self.g, calcul.charger(nom), A.Plan(contexte=contexte, type_kv="f32"))
        self.addCleanup(a.fermer)
        for cle, v in reglages.items():
            setattr(a, cle, v)
        self.proj.brancher(a)
        return a

    def prompt(self, graine: int = 0, texte=(5, 4, 3)):
        """Deux images (grilles fusionnées 2 × 3 et 4 × 2) entre des bouts de texte ; (ids dépliés, images placées).
        Avec texte=(5, 4, 3) : 30 jetons, images en 6 … 11 et 18 … 25 ; les blocs 2, 5 et 6 de l'indexeur commencent
        sur un jeton d'image."""
        rng = np.random.default_rng(graine)
        bout = lambda n: rng.integers(10, 200, n).tolist()                     # noqa: E731
        a, b, c = texte
        ids = bout(a) + [self.vs, self.pad, self.ve] + bout(b) + [self.vs, self.pad, self.ve] + bout(c)
        images = [self.proj.encoder(_image(64, 96, 1 + graine)), self.proj.encoder(_image(128, 64, 2 + graine))]
        self.assertEqual([im.grille for im in images], [(2, 3), (4, 2)])
        return V.deplier(ids, images, self.pad)

    @staticmethod
    def lire(arch, ids, images, coupes=(), n=0, rejouer=None):
        """Logits de tous les jetons du prompt (lu en un appel, ou coupé aux places `coupes`), puis de n jetons
        gloutons générés ensuite (sans images, comme le générateur)."""
        etat = arch.etat_neuf()
        bornes, sorties = [0, *coupes, len(ids)], []
        for a, b in zip(bornes, bornes[1:]):
            sorties.append(np.asarray(arch.avancer(ids[a:b], etat, images, tous_les_logits=True)))
        logits = np.concatenate(sorties)
        suite = []
        z = logits[-1]
        if rejouer is not None:
            arch.rejouer = rejouer
        for _ in range(n):
            z = np.asarray(arch.avancer([int(np.argmax(z))], etat))[-1]
            suite.append(z)
        return logits, np.array(suite), etat


# ---------------------------------------------------------------------------------------------------------------

class TestDeclarations(_Base):
    def test_modules_et_ouvrir(self):
        self.assertEqual(vision.MODULES.get("qwen4exp"), "qwen35")
        self.assertEqual(vision.MODULES.get("qwen35"), "qwen35")
        p = vision.ouvrir("qwen4exp", _MINI["clip"].fichiers[0], REF, min_jetons=1)
        self.assertIsInstance(p, V.Projecteur)
        self.assertEqual(p.h.projection, 2560)
        with self.assertRaises(ModeleNonPrisEnCharge):
            vision.ouvrir("gemma4", _MINI["clip"].fichiers[0], REF)

    def test_moteurs_ts_lit_les_cles(self):
        """agent/moteurs.ts (architecturesImages) lit les clés de MODULES dans le texte de vision/__init__.py, par
        l'expression ^MODULES\\s*=\\s*\\{([^}]*)\\} puis ["']([\\w.-]+)["']\\s*: : refaite ici."""
        import re
        texte = (Path(vision.__file__)).read_text(encoding="utf-8")
        bloc = re.search(r"^MODULES\s*=\s*\{([^}]*)\}", texte, re.M).group(1)
        self.assertEqual({m.group(1) for m in re.finditer(r"[\"']([\w.-]+)[\"']\s*:", bloc)}, {"qwen35", "qwen4exp"})

    def test_largeur_et_brancher(self):
        a = self.arch()
        self.assertEqual(V.largeur_texte(a), 2560)
        self.assertTrue(a.vision)
        # enveloppe de modele.py (Mac) : pas de dim, la largeur vient de l'en-tête
        enveloppe = types.SimpleNamespace(meta={"general.architecture": "qwen4exp", "qwen4exp.embedding_length": 2560})
        self.proj.brancher(enveloppe)
        self.assertTrue(enveloppe.vision)
        self.assertIsNone(V.largeur_texte(types.SimpleNamespace()))
        with self.assertRaises(ValueError):
            self.proj.brancher(types.SimpleNamespace())
        etroit = V.Projecteur(_MINI["clip-256"], REF)
        autre = types.SimpleNamespace(meta=dict(enveloppe.meta))
        with self.assertRaises(ModeleNonPrisEnCharge):
            etroit.brancher(autre)
        self.assertFalse(getattr(autre, "vision", False))

    def test_refus_sans_projecteur(self):
        a = A.ouvrir(self.g, REF, A.Plan(contexte=64))
        self.addCleanup(a.fermer)
        ids, images = self.prompt()
        with self.assertRaises(ValueError) as e:
            a.avancer(ids, a.etat_neuf(), images)
        self.assertIn("qwen4exp", str(e.exception))
        self.proj.brancher(a)
        faux = [V.ImageEncodee(np.zeros((6, 256), np.float32), (2, 3), 3)]                  # largeur du 27B/9B, non
        with self.assertRaises(ValueError):
            a.avancer(ids, a.etat_neuf(), faux)

    @unittest.skipUnless(MMPROJ_FLASH_NEXT.exists(), "mmproj de Flash-Next absent de cette machine")
    def test_vrai_mmproj_flash_next(self):
        g = ouvrir(MMPROJ_FLASH_NEXT)
        self.addCleanup(g.fermer)
        self.assertIsNone(V.diagnostic(g))
        h = V.hyper(g.meta, int(g.tenseurs["v.position_embd.weight"].dims[1]))
        self.assertEqual((h.projection, h.plongement, h.couches, h.tetes, h.piece, h.fusion, h.cote_positions),
                         (2560, 1152, 27, 16, 16, 2, 48))
        self.assertFalse(any(g.meta.get("clip.vision.is_deepstack_layers") or []))
        if MMPROJ_27B.exists():
            g27 = ouvrir(MMPROJ_27B)
            self.addCleanup(g27.fermer)
            h27 = V.hyper(g27.meta, int(g27.tenseurs["v.position_embd.weight"].dims[1]))
            from dataclasses import replace
            self.assertEqual(replace(h27, projection=2560), h)        # même ViT, seule la projection change
            self.assertEqual(sorted(g.tenseurs), sorted(g27.tenseurs))

    @unittest.skipUnless(FLASH_NEXT.exists() and MMPROJ_FLASH_NEXT.exists(), "Flash-Next absent de cette machine")
    def test_catalogue_rattache_le_mmproj(self):
        from lumen_moteur.catalogue import decrire
        fiche = decrire(FLASH_NEXT)
        self.assertEqual(fiche["architecture"], "qwen4exp")
        self.assertEqual(fiche["vision"], str(MMPROJ_FLASH_NEXT.absolute()))


# ---------------------------------------------------------------------------------------------------------------

class TestPositions(_Base):
    def plan(self, a, ids, images, coupes):
        """Pour chaque passe : (p0, T, positions (3, T) des jetons, positions (3, n) du premier jeton des blocs
        touchés, mrope), d'après _plan_rope puis _positions, comme une lecture découpée aux `coupes`."""
        etat = a.etat_neuf()
        propres = arch_qwen35.verifier_images(images, 2560)
        bornes, sortie = [0, *coupes, len(ids)], []
        for p0, p1 in zip(bornes, bornes[1:]):
            T = p1 - p0
            ext, _ = a._plan_rope(etat, T, propres)
            pos, _ = a._positions(p0, T, ext, p0 - p0 % 4)
            rope = REF.vers_numpy(pos["rope"])
            debuts = REF.vers_numpy(pos["blocs"][2])
            sortie.append((p0, T, rope, debuts, pos["mrope"], REF.vers_numpy(pos["idx"])))
            etat.longueur += T
        return sortie

    def test_contre_transformers(self):
        a = self.arch()
        ids, images = self.prompt()
        attendu = positions_transformers(ids, images, self.pad)                 # (3, 30)
        for coupes in ((), (9,), (7, 13, 21, 26), tuple(range(1, len(ids)))):
            for p0, T, rope, debuts, mrope, idx in self.plan(a, ids, images, coupes):
                np.testing.assert_array_equal(rope[:3], attendu[:, p0 : p0 + T], str(coupes))
                np.testing.assert_array_equal(rope[3], 0)
                blocs = np.arange(p0 // 4, (p0 + T - 1) // 4 + 1)
                premiers = attendu[:, blocs * 4]                                 # group_starts de transformers
                texte = all((attendu[1:, p0 : p0 + T] == attendu[0, p0 : p0 + T]).all(axis=1)) and \
                    all((premiers[1:] == premiers[0]).all(axis=1))
                self.assertEqual(mrope, not texte, (coupes, p0))
                if mrope:
                    np.testing.assert_array_equal(debuts[:3], premiers, str((coupes, p0)))
                else:
                    np.testing.assert_array_equal(debuts, premiers[0], str((coupes, p0)))
                    np.testing.assert_array_equal(idx, attendu[0, p0 : p0 + T])

    def test_texte_apres_les_images(self):
        """La génération qui suit : positions décalées (le texte reprend à r0 + max(gh, gw)), RoPE « neox »."""
        a = self.arch()
        ids, images = self.prompt()
        attendu = positions_transformers(ids, images, self.pad)
        etat = a.etat_neuf()
        propres = arch_qwen35.verifier_images(images, 2560)
        a._plan_rope(etat, len(ids), propres)
        etat.longueur = len(ids)
        for k in range(6):
            p0 = etat.longueur
            ext, _ = a._plan_rope(etat, 1)
            pos, _ = a._positions(p0, 1, ext, p0 - p0 % 4)
            self.assertFalse(pos["mrope"])
            self.assertEqual(int(REF.vers_numpy(pos["idx"])[0]), attendu[0, -1] + 1 + k)
            etat.longueur += 1

    def test_texte_seul_inchange(self):
        a = self.arch()
        etat = a.etat_neuf()
        self.assertEqual(a._plan_rope(etat, 7), (None, []))
        self.assertNotIn(qwen4exp_f.DECALAGE, etat.extra)
        pos, _ = a._positions(5, 7)
        r = np.arange(5, 12)
        np.testing.assert_array_equal(REF.vers_numpy(pos["idx"]), r)
        np.testing.assert_array_equal(REF.vers_numpy(pos["lignes"]), r)
        np.testing.assert_array_equal(REF.vers_numpy(pos["blocs"][2]), [4, 8])
        self.assertFalse(pos["mrope"])


# ---------------------------------------------------------------------------------------------------------------

def _imrope_transformers(u: np.ndarray, pos3: np.ndarray, sections=(11, 11, 10), base=1e7, dims=64) -> np.ndarray:
    """Qwen4ExpTextRotaryEmbedding (recomposition_frequencies) puis apply_rotary_pos_emb (rotate_half), en float64 :
    u (…, T, D), pos3 (3, T)."""
    inv = 1.0 / (base ** (np.arange(0, dims, 2, dtype=np.float64) / dims))
    freqs = pos3[:, :, None].astype(np.float64) * inv[None, None, :]             # (3, T, 32)
    f = freqs[0].copy()
    for dim, debut in ((1, 1), (2, 2)):
        f[..., debut : sections[dim] * 3 : 3] = freqs[dim][..., debut : sections[dim] * 3 : 3]
    emb = np.concatenate([f, f], axis=-1)                                        # (T, 64)
    c, s = np.cos(emb), np.sin(emb)
    u = np.asarray(u, np.float64)
    r = u[..., :dims]
    tourne = np.concatenate([-r[..., dims // 2 :], r[..., : dims // 2]], axis=-1)
    return np.concatenate([r * c + tourne * s, u[..., dims:]], axis=-1)


@unittest.skipUnless(AVEC_MLX, "MLX absent : blocs/qsa.py ne s'importe pas")
class TestRopeMlx(unittest.TestCase):
    def setUp(self):
        import mlx.core as mx
        from lumen_moteur.blocs import qsa
        self.mx, self.qsa = mx, qsa
        self.u = np.random.default_rng(3).standard_normal((1, 5, 7, 256)).astype(np.float32)

    def test_paires(self):
        np.testing.assert_array_equal(self.qsa.flux_des_paires(), np.arange(32) % 3)
        np.testing.assert_array_equal(self.qsa.flux_des_paires((8, 6, 6, 0), 32)[[0, 1, 2, 18, 19, 20, 24]],
                                      [0, 1, 2, 0, 3, 3, 3])      # 19 ≥ 3·6, 20 ≥ 3·6, 24 ≥ 3·8 : e

    def test_texte_comme_fast_rope(self):
        mx = self.mx
        with mx.stream(mx.cpu):
            for p0 in (0, 17, 4096):
                pos = np.tile(np.arange(p0, p0 + 7), (3, 1))
                a = np.array(self.qsa._rope_3d(mx.array(self.u), pos))
                b = np.array(self.qsa._rope(mx.array(self.u), p0))
                np.testing.assert_allclose(a, b, atol=2e-4 * max(1, p0 / 1000))
                self.assertEqual(self.qsa.debut_texte(pos), p0)

    def test_images_comme_transformers(self):
        mx = self.mx
        pos = np.array([[9, 9, 9, 9, 9, 9, 15], [9, 9, 9, 10, 10, 10, 15], [9, 10, 11, 9, 10, 11, 15]])
        self.assertIsNone(self.qsa.debut_texte(pos))
        with mx.stream(mx.cpu):
            obtenu = np.array(self.qsa._rope_3d(mx.array(self.u), pos))
        np.testing.assert_allclose(obtenu, _imrope_transformers(self.u, pos), atol=1e-5)
        # l'indexeur : (4 têtes, T, 128)
        u = self.u[0, :4, :, :128]
        with mx.stream(mx.cpu):
            obtenu = np.array(self.qsa._rope_3d(mx.array(u), pos))
        np.testing.assert_allclose(obtenu, _imrope_transformers(u, pos), atol=1e-5)

    def test_etat_copie_garde_la_table(self):
        mx = self.mx
        from lumen_moteur.modele import Etat
        with mx.stream(mx.cpu):
            e = Etat([], types.SimpleNamespace(hist=mx.zeros((1,)), copie=lambda: types.SimpleNamespace(
                hist=mx.zeros((1,)))), longueur=3, ids=[1, 2, 3])
            e.rope, e.decalage = np.arange(30, dtype=np.int32).reshape(3, 10), -4
            c = e.copie()
        np.testing.assert_array_equal(c.rope, e.rope[:, :3])
        self.assertEqual(c.decalage, -4)
        c.rope[0, 0] = 99
        self.assertEqual(e.rope[0, 0], 0)


# ---------------------------------------------------------------------------------------------------------------

class TestCheminF(_Base):
    def test_un_appel_morceaux_jeton_par_jeton(self):
        a = self.arch()
        ids, images = self.prompt()
        entier, suite, etat = self.lire(a, ids, images, n=3)
        self.assertEqual(etat.extra[qwen4exp_f.DECALAGE], positions_transformers(ids, images, self.pad)[0, -1]
                         - (len(ids) - 1))
        for coupes in ((9,), (7, 13, 21, 26), tuple(range(1, len(ids)))):
            l, s, _ = self.lire(a, ids, images, coupes, n=3)
            np.testing.assert_allclose(l, entier, rtol=1e-4, atol=1e-4, err_msg=str(coupes))
            np.testing.assert_allclose(s, suite, rtol=1e-4, atol=1e-4, err_msg=str(coupes))

    def test_plongements_et_positions_comptent(self):
        a = self.arch()
        ids, images = self.prompt()
        reference, _, _ = self.lire(a, ids, images)
        _, autres = self.prompt(graine=5)                       # autres pixels, mêmes grilles, mêmes places
        self.assertEqual([im.debut for im in autres], [im.debut for im in images])
        l, _, _ = self.lire(a, ids, autres)
        np.testing.assert_allclose(l[:6], reference[:6], rtol=1e-5, atol=1e-5)  # avant la 1re image : rien ne change
        self.assertGreater(float(np.abs(l[6:] - reference[6:]).max()), 1e-3)

        vraies = arch_qwen35.positions_images

        def plates(imgs, p0, T, decalage=0):                                   # positions de texte pour les images
            rope, morceaux, _ = vraies(imgs, p0, T, decalage)
            r = np.arange(p0, p0 + T)
            rope[:3] = r
            return rope, morceaux, 0

        with mock.patch.object(arch_qwen35, "positions_images", plates):
            l, _, _ = self.lire(a, ids, images)
        np.testing.assert_allclose(l[:7], reference[:7], rtol=1e-5, atol=1e-5)  # 1er jeton d'image : (r0, r0, r0)
        self.assertGreater(float(np.abs(l[7:] - reference[7:]).max()), 1e-3)

    def test_indexeur_avec_images(self):
        """Budget de l'indexeur ramené à 4 blocs : dès le jeton 19, chaque requête ne garde que 4 blocs, dont les clés
        sont tournées à la position 3D de leur premier jeton."""
        ids, images = self.prompt()
        a = self.arch(budget_blocs=4)
        entier, suite, _ = self.lire(a, ids, images, n=3)
        dense, _, _ = self.lire(self.arch(), ids, images)
        self.assertGreater(float(np.abs(entier - dense).max()), 1e-4)            # l'indexeur a bien écarté des blocs
        for coupes in ((9,), (7, 13, 21, 26)):
            l, s, _ = self.lire(a, ids, images, coupes, n=3)
            np.testing.assert_allclose(l, entier, rtol=1e-4, atol=1e-4, err_msg=str(coupes))
            np.testing.assert_allclose(s, suite, rtol=1e-4, atol=1e-4, err_msg=str(coupes))

    @unittest.skipUnless(AVEC_GGML, "ggml-cpu indisponible")
    def test_ggml_cpu_comme_numpy(self):
        ids, images = self.prompt()
        for reglages in ({}, {"budget_blocs": 4}):
            ref, ref_suite, _ = self.lire(self.arch(**reglages), ids, images, n=3)
            cpu, cpu_suite, _ = self.lire(self.arch("ggml-cpu", **reglages), ids, images, (9, 21), n=3)
            for i in range(len(ids)):
                self.assertGreater(_cosinus(ref[i], cpu[i]), 0.9999, (reglages, i))
            for i in range(3):
                self.assertGreater(_cosinus(ref_suite[i], cpu_suite[i]), 0.9999, (reglages, i))
            self.assertEqual(int(np.argmax(ref[-1])), int(np.argmax(cpu[-1])))

    @unittest.skipUnless(AVEC_GGML, "ggml-cpu indisponible")
    def test_jeton_rejoue_apres_une_image(self):
        ids, images = self.prompt()
        a = self.arch("ggml-cpu")
        _, rejoue, _ = self.lire(a, ids, images, n=4, rejouer=True)
        _, ordinaire, _ = self.lire(self.arch("ggml-cpu"), ids, images, n=4, rejouer=False)
        np.testing.assert_array_equal(rejoue, ordinaire)

    def test_generateur_et_serveur(self):
        """Le générateur reprend un instantané pris après l'image ; le serveur annonce la vision et lit une image_url
        (gabarit : celui du vrai Flash-Next s'il est sur la machine, qui écrit <|image_pad|>)."""
        a = self.arch(contexte=512)
        g = self.g
        meta = dict(g.meta)
        if FLASH_NEXT.exists():
            vrai = ouvrir(FLASH_NEXT)
            meta["tokenizer.chat_template"] = vrai.meta["tokenizer.chat_template"]
            vrai.fermer()
        tok = Tokeniseur(meta)
        analyseur = outils_appel.analyseur(meta, tok)
        gen = GenerateurLumen(a, "mini", 512, debut_reponse=analyseur.debut_reponse, journal=lambda *x: None)
        serveur = Serveur(gen, tok, Gabarit(meta), meta, analyseur, projecteur=self.proj)
        self.assertIs(serveur.props()["modalities"]["vision"], True)
        self.assertEqual(serveur.modeles()["data"][0]["architecture"]["input_modalities"], ["text", "image"])
        question = {"role": "user", "content": [{"type": "text", "text": "Que vois-tu ?"},
                                                {"type": "image_url", "image_url": {"url": _data_url(_image(64, 96, 7))}}]}
        if "<|image_pad|>" not in serveur.prompt({"messages": [question]}):
            self.skipTest("gabarit sans images (le vrai Flash-Next n'est pas sur cette machine)")

        def repondre(messages):
            return list(serveur.completer({"messages": messages, "max_tokens": 2, "temperature": 0,
                                           "chat_template_kwargs": {"enable_thinking": False}}))[-1]

        fin1 = repondre([question])
        self.assertEqual(fin1["reutilises"], 0)
        self.assertGreater(fin1["jetons_prompt"], 6)
        suite = [{"role": "assistant", "content": "Un motif."}, {"role": "user", "content": "Et les couleurs ?"}]
        fin2 = repondre([question] + suite)
        self.assertGreater(fin2["reutilises"], 6)                              # instantané repris, image comprise


# ---------------------------------------------------------------------------------------------------------------

@unittest.skipUnless(AVEC_MLX and CRENEAU, "créneau puce seulement (LUMEN_PARITE=…,mlx)")
class TestCheminMlx(_Base):
    """modele.Modele (MLX, noyaux Metal) contre Qwen4ExpF sur numpy : deux écritures indépendantes de la M-RoPE et des
    clés de blocs (table des positions et _rope_3d d'un côté, F.rope multi_entrelace et bloc incomplet gardé de
    l'autre). Seuils : cosinus > 0,9999 par jeton (0,999 avec l'indexeur, qui peut départager autrement deux blocs
    à égalité) ; relevé le 07/12/2026 sur la miniature F16 : 1,0 au dix-millième près."""

    def mlx(self):
        from lumen_moteur.architectures.qwen4exp import Qwen4Exp
        from lumen_moteur.modele import Modele
        m = Modele(str(self.g.fichiers[0]), gguf=ouvrir(self.g.fichiers[0]), budget_experts_gio=0.5)
        m.charger(lambda *x: None, False)
        with mock.patch.dict(os.environ, {"LUMEN_CALCUL": "mlx"}):    # sinon Qwen4Exp() rend le chemin F
            arch = Qwen4Exp.envelopper(m, journal=lambda *x: None)
        self.assertIsInstance(arch, Qwen4Exp)
        self.addCleanup(arch.fermer)
        self.proj.brancher(arch)                                     # largeur lue dans l'en-tête (pas de dim)
        return arch

    def comparer(self, mlx, ref, seuil=0.9999):
        self.assertEqual(mlx.shape, ref.shape)
        for i in range(len(ref)):
            self.assertGreater(_cosinus(mlx[i], ref[i]), seuil, i)

    def test_comme_le_chemin_f(self):
        ids, images = self.prompt()
        m = self.mlx()
        ref, ref_suite, _ = self.lire(self.arch(), ids, images, n=3)
        for coupes in ((), (9,), (7, 13, 21, 26)):
            l, s, etat = self.lire(m, ids, images, coupes, n=3)
            self.comparer(l, ref)
            self.comparer(s, ref_suite)
        self.assertEqual(etat.rope.shape[0], 3)
        np.testing.assert_array_equal(etat.rope[:, : len(ids)], positions_transformers(ids, images, self.pad))

    def test_couche_par_couche(self):
        """Prompt de plus de SEUIL_COUCHE jetons (ramené à 64 ici) : lu couche par couche (_avancer_par_couche), attention dense
        puis avec l'indexeur (les clés de blocs y sont calculées paresseusement, d'après la table des positions).
        Budgets alignés : la miniature déclare indexer.top_k = 64 (16 blocs), que le chemin F lit dans l'en-tête,
        alors que blocs/qsa.py garde celui du vrai modèle (BLOCS_MAX = 512, top_k = 2 048 dans les deux)."""
        from lumen_moteur import modele as M
        from lumen_moteur.blocs import qsa
        m = self.mlx()
        if getattr(m.modele.experts, "zones", 0) < 2:
            self.skipTest("arène des experts sans zones tampon")
        # Graine 1 : avec la graine 0, le routeur de la couche 0 hésite au jeton 67 entre deux experts (probabilités
        # 0,2884 et 0,2883, poids aléatoires de la miniature) et le top-2 bascule entre MLX et NumPy (cosinus 0,94 sur
        # ce seul jeton, 1,0 partout ailleurs ; relevé le 07/12/2026). Graines 1 à 3 : cosinus 1,0 sur tous les jetons.
        ids, images = self.prompt(graine=1, texte=(30, 20, 20))
        self.assertGreater(len(ids), 64)
        for budget, seuil in ((qsa.BLOCS_MAX, 0.9999), (16, 0.999)):
            ref, ref_suite, _ = self.lire(self.arch(budget_blocs=budget), ids, images, n=2)
            with mock.patch.object(qsa, "BLOCS_MAX", budget), mock.patch.object(M, "SEUIL_COUCHE", 64):
                l, s, _ = self.lire(m, ids, images, n=2)
            self.comparer(l, ref, seuil)
            self.comparer(s, ref_suite, seuil)

    def test_indexeur(self):
        from lumen_moteur.blocs import qsa
        ids, images = self.prompt()
        m = self.mlx()
        ref, ref_suite, _ = self.lire(self.arch(budget_blocs=4), ids, images, n=3)
        with mock.patch.object(qsa, "BLOCS_MAX", 4):
            for coupes in ((), (9, 21)):
                l, s, _ = self.lire(m, ids, images, coupes, n=3)
                self.comparer(l, ref, 0.999)
                self.comparer(s, ref_suite, 0.999)

    def test_texte_seul(self):
        m = self.mlx()
        ids = [5, 17, 42, 8, 99, 3, 120, 61, 7, 33, 150, 2]
        etat = m.etat_neuf()
        l = np.asarray(m.avancer(ids, etat, tous_les_logits=True))
        self.assertIsNone(etat.rope)
        self.assertEqual(etat.decalage, 0)
        f = self.arch()
        self.comparer(l, np.asarray(f.avancer(ids, f.etat_neuf(), tous_les_logits=True)))


if __name__ == "__main__":
    unittest.main()
