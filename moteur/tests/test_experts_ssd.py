# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Cache d'experts lus sur le SSD pour les architectures F (lumen_moteur/experts_ssd.py, lot G1), sur une miniature
qwen35moe (tests/fabrique.py : experts IQ2_S, bas IQ3_S sur la couche 0, comme le vrai Qwen3.5-397B) et la référence
NumPy (puis ggml-cpu et mlx-cpu s'ils sont là). Aucun vrai modèle.

  TestRangement    classes (formats et tailles), régions alignées sur 16 Kio, places à la taille exacte d'une
                   matrice ; octets de chaque place = octets de l'expert dans le fichier (lectures exactes et
                   « découpées »), aussi après des remplacements
  TestPolitique    même expert → même place ; LRU (le moins récemment demandé part) ; places épinglées jamais
                   remplacées ; CapaciteDepassee ; anticipations hors du LRU, adoptées à la demande, perdues en
                   premier ; préchauffage ; redimensionner garde les plus récents ; erreur de lecture remontée
  TestCalcul       F.moe sur les places de l'arène = F.moe sur les experts du fichier (tout en RAM), au bit près,
                   avec un cache trop petit pour tout garder (remplacements entre les appels)

Lancer : cd moteur && .venv/bin/python -m unittest tests.test_experts_ssd -v
"""
from __future__ import annotations

import importlib.util
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import fabrique  # noqa: E402
from lumen_moteur import calcul  # noqa: E402
from lumen_moteur.experts_ssd import ALIGNEMENT, CapaciteDepassee, ExpertsSSD  # noqa: E402
from lumen_moteur.gguf import ouvrir  # noqa: E402

REF = calcul.charger("numpy")
TAILLES = dict(couches=4, experts=16, experts_actifs=3)


def _octets_fichier(g, l: int, proj: str, e: int) -> bytes:
    t = g.tenseurs[f"blk.{l}.{proj}.weight"]
    par = t.nb_octets // int(t.dims[2])
    with open(t.fichier, "rb") as f:
        f.seek(t.offset + e * par)
        return f.read(par)


class _Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._dossier = tempfile.TemporaryDirectory(prefix="lumen-experts-ssd-")
        cls.chemin = fabrique.fabriquer("qwen35moe", "Q8_0", cls._dossier.name, **TAILLES)
        cls.g = ouvrir(cls.chemin)
        cls.taille = sum(cls.g.tenseurs[f"blk.1.{p}.weight"].nb_octets // 16
                         for p in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"))

    @classmethod
    def tearDownClass(cls):
        cls.g.fermer()
        cls._dossier.cleanup()

    def cache(self, places: int = 8, F=REF, **kw) -> ExpertsSSD:
        """Un cache d'environ `places` places par classe (min_places = places)."""
        ex = ExpertsSSD(F, self.g, range(4), 0, fils=4, min_places=places, **kw)
        self.addCleanup(ex.fermer)
        return ex

    def verifier_place(self, ex: ExpertsSSD, l: int, e: int, place: int) -> None:
        c = ex.classe(l)
        vue = ex._vue
        for k, proj in enumerate(ex.projections):
            o = c.octets[k]
            a = c.regions[k] + place * o
            self.assertEqual(bytes(vue[a : a + o]), _octets_fichier(self.g, l, proj, e), f"couche {l} expert {e} {proj}")


class TestRangement(_Base):
    def test_classes_et_regions(self):
        ex = self.cache(8)
        self.assertEqual(len(ex.classes), 2)                       # bas IQ3_S sur la couche 0, IQ2_S ailleurs
        self.assertEqual(ex.classe(0).couches, [0])
        self.assertEqual(ex.classe(1).couches, [1, 2, 3])
        self.assertEqual(ex.classe(0).formats, ("IQ2_S", "IQ2_S", "IQ3_S"))
        for c in ex.classes:
            for r in c.regions:
                self.assertEqual(r % ALIGNEMENT, 0)
            for k, (fo, o) in enumerate(zip(c.formes, c.octets)):
                p = c.poids[k]
                self.assertEqual(REF.forme(p), (c.places,) + fo)
                self.assertEqual(REF.type_de(p), c.formats[k])
            # les régions ne se chevauchent pas
            fins = [r + c.places * o for r, o in zip(c.regions, c.octets)]
            self.assertTrue(all(f <= r for f, r in zip(fins, list(c.regions[1:]) + [1 << 62])))
        self.assertLessEqual(max(r + c.places * o for c in ex.classes for r, o in zip(c.regions, c.octets)),
                             ex.octets_arene)

    def test_budget_partage(self):
        ex = ExpertsSSD(REF, self.g, range(4), 200 * self.taille, fils=2, min_places=4)
        self.addCleanup(ex.fermer)
        a, b = ex.classe(0), ex.classe(1)
        # autant de places par couche (à l'arrondi près), dans le budget
        self.assertAlmostEqual(a.places / 1, b.places / 3, delta=2)
        self.assertLessEqual(ex.octets_arene, 200 * self.taille)

    def test_octets_exacts_et_decoupes(self):
        for mode in ("exact", "decoupe"):
            with self.subTest(mode=mode):
                ex = self.cache(6, mode_lecture=mode)
                for l in range(4):
                    ids = [(3 * l + j) % 16 for j in range(5)]
                    places = ex.places(l, ids)
                    for e, p in zip(ids, places):
                        self.verifier_place(ex, l, e, int(p))
                    ex.liberer()
                # après des remplacements : relire d'autres experts dans les mêmes places
                for l in range(4):
                    ids = [(7 + l + j) % 16 for j in range(6)]
                    places = ex.places(l, ids)
                    for e, p in zip(ids, places):
                        self.verifier_place(ex, l, e, int(p))
                    ex.liberer()

    def test_decoupe(self):
        ex = self.cache(4, mode_lecture="decoupe")
        A = ALIGNEMENT
        self.assertEqual(ex._morceaux(A + 10, 3 * A), [(A + 10, A - 10), (2 * A, 2 * A), (4 * A, 10)])
        self.assertEqual(ex._morceaux(2 * A, 2 * A), [(2 * A, 2 * A)])
        self.assertEqual(ex._morceaux(10, 100), [(10, 100)])


class TestPolitique(_Base):
    def test_meme_place(self):
        ex = self.cache(8)
        p1 = ex.places(1, [3, 5, 3])
        self.assertEqual(p1[0], p1[2])
        self.assertNotEqual(p1[0], p1[1])
        ex.liberer()
        p2 = ex.places(1, [5, 3])
        self.assertEqual((p2[0], p2[1]), (p1[1], p1[0]))
        self.assertEqual(ex.lus, 2)
        self.assertEqual(ex.trouves, 2)
        self.assertEqual(ex.places(2, np.array([[1, 2], [2, 1]])).shape, (2, 2))

    def test_lru(self):
        ex = self.cache(4)
        c = ex.classe(1)
        self.assertEqual(c.places, 4)
        for e in range(4):                                     # 4 places : 0, 1, 2, 3
            ex.places(1, [e])
            ex.liberer()
        ex.places(1, [0])                                      # 0 redevient le plus récent
        ex.liberer()
        ex.places(1, [9])                                      # remplace le moins récent : 1
        ex.liberer()
        self.assertFalse(ex.en_memoire(1, 1))
        self.assertTrue(all(ex.en_memoire(1, e) for e in (0, 2, 3, 9)))
        self.assertEqual(ex.ordre(1), [(1, 2), (1, 3), (1, 0), (1, 9)])
        # les couches d'une même classe partagent les places
        ex.places(2, [4])
        ex.liberer()
        self.assertFalse(ex.en_memoire(1, 2))

    def test_adoption(self):
        """Lecture d'un prompt : seuls les experts « chauds » (ceux de ses derniers jetons) deviennent récents ; les
        autres entrent du côté ancien et partent les premiers."""
        ex = self.cache(6)
        ex.places(1, [0, 1])
        ex.liberer()
        ex.places(2, [5, 6, 7, 8], chauds=[7])
        ex.liberer()
        self.assertEqual(ex.ordre(1), [(2, 8), (2, 6), (2, 5), (1, 0), (1, 1), (2, 7)])
        ex.places(3, [9, 10])                                  # évince les anciens du prompt, pas (1, 0) ni (1, 1)
        self.assertTrue(all(ex.en_memoire(1, e) for e in (0, 1)) and ex.en_memoire(2, 7))
        self.assertFalse(ex.en_memoire(2, 8) or ex.en_memoire(2, 6))

    def test_mixte(self):
        """Politique « mixte » : parmi les plus anciens, le moins demandé part (ici : le plus récent des quatre)."""
        ex = self.cache(4, politique="mixte")
        for e in (0, 1, 2, 3):
            ex.places(1, [e])
            ex.liberer()
        for _ in range(3):
            for e in (0, 1, 2):
                ex.places(1, [e])
                ex.liberer()
        ex.places(1, [9])
        self.assertFalse(ex.en_memoire(1, 3))
        self.assertTrue(all(ex.en_memoire(1, e) for e in (0, 1, 2, 9)))

    def test_epinglees(self):
        ex = self.cache(4)
        ex.places(1, [0, 1, 2])                                # épinglés jusqu'à liberer
        ex.places(1, [3])
        self.assertEqual(ex.capacite(1), 0)
        with self.assertRaises(CapaciteDepassee):
            ex.places(1, [4])
        ex.liberer()
        self.assertEqual(ex.capacite(1), 4)
        ex.places(1, [4])                                      # remplace 0, le moins récent
        self.assertFalse(ex.en_memoire(1, 0))
        # une demande qui reprend des experts déjà là n'a besoin d'aucune place
        ex.liberer()
        ex.places(1, [1, 2, 3])
        ex.places(1, [1, 2, 3, 4])

    def test_anticipation(self):
        ex = self.cache(6, max_anticipes=2)
        ex.places(1, [0, 1])
        self.assertEqual(ex.anticiper(1, [0, 5, 6, 7], 3), 2)  # 0 est là ; au plus 2 anticipés à la fois…
        ex.attendre_tout()
        self.assertEqual(ex.ordre(1), [(1, 0), (1, 1)])        # … hors du LRU
        self.assertTrue(ex.en_memoire(1, 5))
        d = ex.demander(1, [5])
        self.assertTrue(d.prets.all())
        self.assertEqual(ex.anticipes_utiles, 1)
        self.assertEqual(ex.ordre(1)[-1], (1, 5))
        self.verifier_place(ex, 1, 5, int(d.places[0]))
        # une anticipation inutilisée part avant tout le LRU
        ex.liberer()
        for e in (8, 9, 10):
            ex.places(1, [e])
            ex.liberer()
        self.assertFalse(ex.en_memoire(1, 6))
        self.assertTrue(all(ex.en_memoire(1, e) for e in (0, 1, 5, 8, 9, 10)))
        self.assertEqual(ex.anticipes_perdus, 1)
        # sans évincer : rien quand il n'y a ni place libre ni ancienne anticipation
        self.assertEqual(ex.anticiper(1, [11], 1, evincer=False), 0)

    def test_anticipations_annulees(self):
        """Une anticipation qu'aucun fil n'a commencé à lire est abandonnée quand la demande de sa couche passe (elle
        prendrait le SSD aux couches suivantes) ; sa place est rendue. Celles des couches suivantes restent."""
        ex = self.cache(8)
        retenues = []
        ex._reservoir.soumettre, soumettre = (lambda travaux, urgent: retenues.extend(travaux) if not urgent
                                              else soumettre(travaux, urgent)), ex._reservoir.soumettre
        self.assertEqual(ex.anticiper(1, [4, 5], 2), 2)
        self.assertEqual(ex.anticiper(2, [6], 1), 1)
        libres = len(ex.classe(1).libres)
        ex.places(1, [9])                                       # la couche 1 passe sans 4 ni 5
        self.assertEqual(ex.anticipes_annules, 2)
        self.assertFalse(ex.en_memoire(1, 4) or (1, 4) in ex._ou or (1, 5) in ex._ou)
        self.assertIn((2, 6), ex._ou)                           # couche 2 : gardée, toujours en vol
        self.assertEqual(len(ex.classe(1).libres), libres - 1 + 2)
        self.assertTrue(all(t.pris for t in retenues if t.entree.cle[0] == 1))
        ex._reservoir.soumettre = soumettre
        soumettre([t for t in retenues if not t.pris], False)
        ex.attendre_tout()
        self.assertTrue(ex.en_memoire(2, 6))
        self.verifier_place(ex, 2, 6, ex.classe(2).anticipes[(2, 6)].place)

    def test_prechauffer(self):
        ex = self.cache(4)
        usage = np.zeros((4, 16), np.int64)
        usage[1, [3, 7, 9, 11, 12]] = [5, 9, 1, 3, 2]
        usage[0, 4] = 1
        n = ex.prechauffer(usage)
        self.assertEqual(n, 5)                                 # 4 places dans la classe des couches 1 à 3, 1 en 0
        self.assertEqual(ex.ordre(1), [(1, 12), (1, 11), (1, 3), (1, 7)])
        self.verifier_place(ex, 1, 7, ex.classe(1).lru[(1, 7)].place)

    def test_redimensionner(self):
        ex = self.cache(4)
        for e in range(4):
            ex.places(1, [e])
            ex.liberer()
        ex.places(1, [0])
        ex.liberer()
        r = ex.redimensionner(0)
        self.assertEqual(r["experts_avant"], 4)
        ex.min_places = 2
        ex.redimensionner(0)                                   # 2 places : les 2 plus récents
        self.assertEqual(ex.ordre(1), [(1, 3), (1, 0)])
        for e in (3, 0):
            self.verifier_place(ex, 1, e, ex.classe(1).lru[(1, e)].place)

    def test_erreur_de_lecture(self):
        dossier = tempfile.mkdtemp(prefix="lumen-experts-tronque-")
        self.addCleanup(shutil.rmtree, dossier, True)
        tronque = Path(dossier) / "tronque.gguf"
        shutil.copy(self.chemin, tronque)
        g = ouvrir(tronque)
        self.addCleanup(g.fermer)
        t = max((g.tenseurs[f"blk.3.{p}.weight"] for p in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps")),
                key=lambda t: t.offset)                        # le dernier des trois dans le fichier
        ex = ExpertsSSD(REF, g, range(4), 0, fils=2, min_places=4)
        self.addCleanup(ex.fermer)
        os.truncate(tronque, t.offset + t.nb_octets // 2)      # la fin des experts de la couche 3 n'existe plus
        ex.places(3, [0])
        ex.liberer()
        with self.assertRaises(OSError):
            ex.places(3, [15])
        self.assertFalse(ex.en_memoire(3, 15))


class TestCalcul(_Base):
    """F.moe sur les places = F.moe sur les experts du fichier, au bit près."""

    def calcul(self, F):
        rng = np.random.default_rng(7)
        D = 256
        ex = self.cache(5, F=F)
        en_ram = {l: tuple(F.poids(self.g, f"blk.{l}.{p}.weight") for p in ex.projections) for l in range(4)}
        for essai in range(6):
            for l in range(4):
                T = 1 + essai % 3
                x = F.entree(rng.standard_normal((T, D)).astype(np.float32))
                ids = np.stack([rng.choice(16, 3, replace=False) for _ in range(T)]).astype(np.int32)
                w = F.entree(rng.random((T, 3)).astype(np.float32))
                if T * 3 > ex.capacite(l):
                    continue
                places = ex.places(l, ids)
                y_ssd = F.vers_numpy(F.moe(x, ex.poids(l), F.entree(places), w))
                y_ram = F.vers_numpy(F.moe(x, en_ram[l], F.entree(ids), w))
                ex.liberer()
                if F.nom == "mlx-cpu":
                    # mlx-cpu garde les experts du FICHIER en float16 (projections._dense_processeur) ; ceux de l'arène
                    # sont décodés en float32 à chaque calcul : même calcul, arrondis différents
                    np.testing.assert_allclose(y_ssd, y_ram, rtol=0, atol=1e-2 * np.abs(y_ram).max())
                else:
                    np.testing.assert_array_equal(y_ssd, y_ram, f"{F.nom} couche {l} essai {essai}")
        self.assertGreater(ex.lus, ex.classe(1).places)          # des remplacements ont eu lieu

    def test_numpy(self):
        self.calcul(REF)

    @unittest.skipUnless(importlib.util.find_spec("mlx") is not None, "MLX absent")
    def test_mlx_cpu(self):
        self.calcul(calcul.charger("mlx-cpu"))

    def test_ggml_cpu(self):
        try:
            F = calcul.charger("ggml-cpu")
        except calcul.CalculIndisponible as e:
            self.skipTest(str(e))
        self.calcul(F)


if __name__ == "__main__":
    unittest.main()
