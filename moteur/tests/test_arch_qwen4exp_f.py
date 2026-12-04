# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Lot P4 : qwen4exp écrit contre l'interface F (architectures/qwen4exp_f.py), sur la miniature de la fabrique (vraies
dimensions, 2 couches : un GDN et une QSA avec indexeur, PLE sur la couche 1, 4 experts dont 2 actifs), poids F16
(en Q8_0, ggml arrondit les activations sur 8 bits, et les poids aléatoires de la miniature amplifient cet écart
jusqu'à changer le mot : cosinus 0,94 à 0,99 ; en F16 et F32, 1e-4 près, mesuré le 04/12/2026) :
  - numpy (référence exacte) et ggml-cpu donnent les mêmes logits, et le même mot ;
  - lire un prompt d'un coup ou en deux appels donne les mêmes logits (états GDN, caches, historique de la PLE) ;
  - sur ggml, le jeton rejoué (F.rejouable) donne exactement les logits de la passe ordinaire ;
  - l'indexeur, forcé à 4 blocs (au lieu de 512), garde les mêmes logits entre numpy et ggml-cpu ;
  - avec LUMEN_PARITE contenant « ggml-cuda » : la carte (une partie des experts dans l'arène de la carte, le reste
    sur le processeur) donne les logits de ggml-cpu, et le même mot ; de même quand l'arène de la carte échange ses
    experts à chaque jeton (arène adaptative) ;
  - génération par l'arène des experts en RAM (rappel hôte dans le graphe, 3 places : remplacements et lectures
    d'avance) : exactement les logits du fichier projeté, rejouée ou non ; de même pour un prompt court lu par l'arène
    (90 places) ;
  - choix des échanges de l'arène adaptative (sans carte : une ExpertsCarte factice).
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fabrique  # noqa: E402

from lumen_moteur import architectures, calcul  # noqa: E402
from lumen_moteur.gguf import ouvrir  # noqa: E402

PROMPT = [5, 17, 42, 8, 99, 3, 120, 61, 7, 33, 150, 2]


def _cosinus(a, b) -> float:
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


@unittest.skipUnless(calcul.disponible("ggml-cpu"), "ggml-cpu indisponible")
class TestQwen4ExpF(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls._env = mock.patch.dict(os.environ, {"LUMEN_CALCUL": "ggml-cpu"})
        cls._env.start()
        # (sous Windows, le fichier reste projeté tant que des poids de F-ggml le lisent : nettoyage sans erreur)
        cls._tmp = tempfile.TemporaryDirectory(prefix="lumen-qwen4exp-f-", ignore_cleanup_errors=True)
        cls.chemin = fabrique.fabriquer("qwen4exp", "F16", Path(cls._tmp.name) / "miniature")
        cls.g = ouvrir(str(cls.chemin))

    @classmethod
    def tearDownClass(cls):
        cls._env.stop()
        fabrique.ranger(cls._tmp, cls.g)        # sous Windows, ses 378 Mo restaient sinon dans le dossier temporaire

    def ouvrir(self, nom: str, **reglages):
        arch = architectures.ouvrir(self.g, calcul.charger(nom), architectures.Plan(contexte=256))
        self.addCleanup(arch.fermer)            # préchargeur et table d'experts : leurs fichiers restent ouverts sinon
        for cle, v in reglages.items():
            setattr(arch, cle, v)
        return arch

    def suite(self, arch, prompt=PROMPT, n=3, decoupe=None):
        """Logits du prompt (lu d'un coup, ou en deux appels à `decoupe`) puis de n jetons gloutons."""
        etat = arch.etat_neuf()
        if decoupe:
            arch.avancer(prompt[:decoupe], etat)
            logits = [np.asarray(arch.avancer(prompt[decoupe:], etat))[-1]]
        else:
            logits = [np.asarray(arch.avancer(prompt, etat))[-1]]
        for _ in range(n):
            logits.append(np.asarray(arch.avancer([int(np.argmax(logits[-1]))], etat))[-1])
        return np.stack(logits)

    def test_type(self):
        from lumen_moteur.architectures.qwen4exp_f import Qwen4ExpF
        self.assertIsInstance(self.ouvrir("ggml-cpu"), Qwen4ExpF)

    def test_numpy_et_ggml_cpu(self):
        ref = self.suite(self.ouvrir("numpy"))
        cpu = self.suite(self.ouvrir("ggml-cpu"))
        for i in range(len(ref)):
            self.assertGreater(_cosinus(ref[i], cpu[i]), 0.9999, i)
            self.assertEqual(int(np.argmax(ref[i])), int(np.argmax(cpu[i])), i)
        np.testing.assert_allclose(cpu, ref, atol=2e-3)

    def test_decoupage(self):
        arch = self.ouvrir("numpy")
        np.testing.assert_allclose(self.suite(arch), self.suite(arch, decoupe=5), rtol=1e-4, atol=1e-4)

    def test_couche_par_couche(self):
        """Long prompt lu couche par couche (seuil ramené à 4 jetons, morceaux de 8) : mêmes logits que morceau par
        morceau."""
        from lumen_moteur.architectures import qwen4exp_f
        prompt = (PROMPT * 3)[:30]
        normal = self.suite(self.ouvrir("numpy", morceau=8), prompt)
        with mock.patch.object(qwen4exp_f, "SEUIL_COUCHE", 4):
            couches = self.suite(self.ouvrir("numpy", morceau=8), prompt)
            cpu = self.suite(self.ouvrir("ggml-cpu", morceau=8), prompt)
        np.testing.assert_allclose(couches, normal, rtol=1e-4, atol=1e-4)
        for i in range(len(cpu)):
            self.assertGreater(_cosinus(cpu[i], normal[i]), 0.9999, i)

    def test_jeton_rejoue(self):
        rejoue = self.suite(self.ouvrir("ggml-cpu"))
        ordinaire = self.suite(self.ouvrir("ggml-cpu", rejouer=False))
        np.testing.assert_array_equal(rejoue, ordinaire)

    def test_indexeur(self):
        """Budget de l'indexeur ramené à 4 blocs : dès 16 jetons, chaque requête ne voit que ses 4 meilleurs blocs."""
        prompt = (PROMPT * 3)[:30]
        ref = self.suite(self.ouvrir("numpy", budget_blocs=4), prompt)
        cpu = self.suite(self.ouvrir("ggml-cpu", budget_blocs=4), prompt)
        dense = self.suite(self.ouvrir("numpy"), prompt)
        for i in range(len(ref)):
            self.assertGreater(_cosinus(ref[i], cpu[i]), 0.9999, i)
        self.assertGreater(float(np.abs(ref - dense).max()), 1e-4)    # l'indexeur a bien écarté des positions

    def test_experts_ram(self):
        from lumen_moteur.architectures import qwen4exp_f
        with mock.patch.dict(os.environ, {"LUMEN_GGML_EXPERTS_RAM": "0"}):
            fichier = self.ouvrir("ggml-cpu")
        self.assertIsNone(fichier.ram, "sans carte ni arène en RAM : le chemin d'avant")
        attendu = self.suite(fichier, n=6)
        with mock.patch.dict(os.environ, {"LUMEN_GGML_EXPERTS_RAM": "0.0001", "LUMEN_GGML_ANTICIPES": "2"}), \
                mock.patch.object(qwen4exp_f, "MIN_PLACES_RAM", 3):
            arch = self.ouvrir("ggml-cpu")
        self.assertIsNotNone(arch.ram.cache)
        self.assertEqual(sum(c.places for c in arch.ram.cache.classes), 3)
        np.testing.assert_array_equal(self.suite(arch, n=6), attendu)
        s = arch.ram.stats()
        self.assertEqual(s["jetons"], 6)
        self.assertGreater(s["lus"], 0)
        self.assertGreater(s["anticipes_lus"], 0, "lectures d'avance de la couche suivante")
        self.assertFalse(arch.ram.accepte(len(PROMPT), arch.k), "3 places : le prompt passe par le fichier projeté")
        arch.rejouer = False
        np.testing.assert_array_equal(self.suite(arch, n=6), attendu)
        self.assertEqual(arch.ram.stats()["jetons"], 12)
        with mock.patch.dict(os.environ, {"LUMEN_GGML_EXPERTS_RAM": "0.0001", "LUMEN_GGML_ANTICIPES": "2"}), \
                mock.patch.object(qwen4exp_f, "MIN_PLACES_RAM", 90):
            grand = self.ouvrir("ggml-cpu")
        self.assertTrue(grand.ram.accepte(len(PROMPT), grand.k))
        etat = grand.etat_neuf()
        np.testing.assert_array_equal(np.asarray(grand.avancer(PROMPT, etat))[-1], attendu[0])
        self.assertGreater(grand.ram.stats()["lus"], 0, "le prompt a lu ses experts dans l'arène")
        np.testing.assert_array_equal(self.suite(grand, n=6), attendu)

    def test_echanges_proposes(self):
        from lumen_moteur.architectures.qwen4exp_f import ExpertsCarte
        ex = object.__new__(ExpertsCarte)
        ex.occupants = {0: np.array([0, 1, 2]), 1: np.array([5, 6])}
        ex.sur_carte = {l: np.isin(np.arange(8), o) for l, o in ex.occupants.items()}
        score = np.zeros((2, 8))
        score[0] = [0.5, 0.01, 0.2, 0.3, 0.02, 0.0, 0.0, 0.0]          # 3 remplace 1 (gain 0,29) ; 4 non (2 vaut plus)
        score[1] = [0.0, 0.0, 0.0, 0.0, 0.9, 0.1, 0.6, 0.05]           # 4 remplace 5 (gain 0,8) ; 7 non (6 vaut plus)
        p = ex.echanges_proposes(score, maximum=8, seuil=0.03)
        self.assertEqual([(l, place, c) for _, l, place, c in p], [(1, 0, 4), (0, 1, 3)])
        self.assertEqual(len(ex.echanges_proposes(score, maximum=1, seuil=0.03)), 1)
        self.assertEqual(ex.echanges_proposes(score, maximum=8, seuil=0.9), [])

    @unittest.skipUnless("ggml-cuda" in os.environ.get("LUMEN_PARITE", ""), "carte : LUMEN_PARITE=…,ggml-cuda")
    def test_carte_adaptative(self):
        """Arène de la carte révisée à CHAQUE jeton, sans seuil : des experts changent de place, les tables suivent, et
        les logits restent ceux de ggml-cpu."""
        from lumen_moteur.architectures import qwen4exp_f
        with mock.patch.dict(os.environ, {"LUMEN_GGML_EXPERTS_CARTE": "0.004"}):
            carte = self.ouvrir("ggml-cuda")
        self.assertTrue(carte.adaptative and carte.ram is not None)
        with mock.patch.object(qwen4exp_f, "PERIODE_ADAPTATION", 1), mock.patch.object(qwen4exp_f, "SEUIL_ECHANGE",
                                                                                      -1.0):
            gpu = self.suite(carte, n=6)
        self.assertGreater(carte.experts.echanges, 0)
        cpu = self.suite(self.ouvrir("ggml-cpu"), n=6)
        for i in range(len(cpu)):
            self.assertGreater(_cosinus(gpu[i], cpu[i]), 0.999, i)
            self.assertEqual(int(np.argmax(gpu[i])), int(np.argmax(cpu[i])), i)

    @unittest.skipUnless("ggml-cuda" in os.environ.get("LUMEN_PARITE", ""), "carte : LUMEN_PARITE=…,ggml-cuda")
    def test_carte(self):
        with mock.patch.dict(os.environ, {"LUMEN_GGML_EXPERTS_CARTE": "0.004"}):   # une partie des experts
            carte = self.ouvrir("ggml-cuda")
        self.assertTrue(carte.experts.poids_carte, "aucun expert sur la carte")
        self.assertLess(sum(len(v) for v in carte.experts.choisis.values()), 2 * carte.experts.nombre)
        gpu = self.suite(carte)
        cpu = self.suite(self.ouvrir("ggml-cpu"))
        for i in range(len(cpu)):
            self.assertGreater(_cosinus(gpu[i], cpu[i]), 0.999, i)
            self.assertEqual(int(np.argmax(gpu[i])), int(np.argmax(cpu[i])), i)

    @unittest.skipUnless("ggml-cuda" in os.environ.get("LUMEN_PARITE", ""), "carte : LUMEN_PARITE=…,ggml-cuda")
    def test_relais(self):
        """Long prompt (seuils ramenés à 4 jetons) : tous les experts de chaque couche passent par le relais de la
        carte ; mêmes logits que ggml-cpu."""
        from lumen_moteur.architectures import qwen4exp_f
        prompt = (PROMPT * 3)[:30]
        with mock.patch.dict(os.environ, {"LUMEN_GGML_EXPERTS_CARTE": "0.1"}):
            carte = self.ouvrir("ggml-cuda", morceau=8)
        self.assertIsNotNone(carte.experts.relais)
        with mock.patch.object(qwen4exp_f, "SEUIL_COUCHE", 4), mock.patch.object(qwen4exp_f, "SEUIL_RELAIS", 4):
            gpu = self.suite(carte, prompt)
        cpu = self.suite(self.ouvrir("ggml-cpu"), prompt)
        for i in range(len(cpu)):
            self.assertGreater(_cosinus(gpu[i], cpu[i]), 0.999, i)
            self.assertEqual(int(np.argmax(gpu[i])), int(np.argmax(cpu[i])), i)


if __name__ == "__main__":
    unittest.main()
