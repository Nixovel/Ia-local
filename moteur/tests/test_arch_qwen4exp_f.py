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
    sur le processeur) donne les logits de ggml-cpu, et le même mot.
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
