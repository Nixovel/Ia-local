# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""Vérifie le générateur avec un faux modèle (sans GPU) : lecture par morceaux, reprise des conversations, arrêt.
Le faux modèle est une Architecture (lumen_moteur/architectures/) : le générateur ne connaît que ce protocole."""
import os
import unittest

import numpy as np

from lumen_moteur.architectures import Architecture, Etat
from lumen_moteur.generateur import MORCEAU, GenerateurLumen, choisir
from lumen_moteur.serveur import Echantillonnage

V = 50                     # vocabulaire du faux modèle
DEBUT = 49                 # le « <|im_start|> » du faux modèle


class FauxEtat:
    def __init__(self):
        self.longueur, self.ids = 0, []

    def copie(self):
        raise AssertionError("le générateur doit copier les états par Architecture.copier_etat")


class FauxModele(Architecture):
    """Le mot suivant est toujours (dernier id + 1) % 40 ; chaque appel à avancer et chaque copie d'état sont notés."""
    chemin, contexte_max, vocabulaire = "/faux.gguf", 32768, V

    def __init__(self):
        self.appels, self.copies = [], 0

    def charger(self, gguf, F, plan=None):
        pass

    def etat_neuf(self):
        return FauxEtat()

    def copier_etat(self, etat):
        self.copies += 1
        e = FauxEtat()
        e.longueur, e.ids = etat.longueur, list(etat.ids)
        return e

    def avancer(self, ids, etat, images=None, *, tous_les_logits=False):
        self.appels.append((etat.longueur, list(ids)))
        etat.longueur += len(ids)
        etat.ids.extend(ids)
        logits = np.full((1, V), -10.0, dtype=np.float32)
        logits[0, (ids[-1] + 1) % 40] = 5.0
        return logits


def _tout(gen, ids, max_jetons=5, arret=frozenset({39})):
    return list(gen.generer(ids, max_jetons, Echantillonnage(temperature=0), set(arret)))


class TestGenerateur(unittest.TestCase):
    def setUp(self):
        self.m = FauxModele()
        self.g = GenerateurLumen(self.m, "faux", debut_reponse=DEBUT, journal=lambda *a: None)

    def test_mot_le_plus_probable_et_arret(self):
        self.assertEqual(_tout(self.g, [1, 2, DEBUT, 30], max_jetons=20), [31, 32, 33, 34, 35, 36, 37, 38, 39])
        self.assertEqual(_tout(self.g, [1, 2, DEBUT, 3], max_jetons=2), [4, 5])

    def test_lecture_par_morceaux_et_point_de_sauvegarde(self):
        prompt = list(range(1, 30)) * 40 + [DEBUT, 7, 8]            # 1 163 jetons, « <|im_start|> » à la position 1 160
        _tout(self.g, prompt, max_jetons=1)
        lectures = [(debut, len(ids)) for debut, ids in self.m.appels]
        self.assertTrue(all(n <= MORCEAU for _, n in lectures))
        self.assertIn(1160, [debut + n for debut, n in lectures])     # on s'arrête pile avant le dernier <|im_start|>
        self.assertEqual(sum(n for _, n in lectures[:-1]) + lectures[-1][1], len(prompt))

    def test_reprise_d_une_conversation(self):
        tour1 = list(range(1, 30)) * 10 + [DEBUT, 5, 6]
        _tout(self.g, tour1, max_jetons=3)
        self.m.appels.clear()
        tour2 = tour1[:-3] + [DEBUT, 11, 12, 39, DEBUT, 13]           # même début, puis la réponse et une nouvelle question
        _tout(self.g, tour2, max_jetons=1)
        self.assertEqual(self.g.reutilises, len(tour1) - 3)           # tout ce qui précédait le <|im_start|> est repris
        self.assertEqual(self.m.appels[0][0], len(tour1) - 3)         # la lecture repart de là, pas de zéro

    def test_copies_par_copier_etat(self):
        """Instantanés gardés et repris : toujours copiés par Architecture.copier_etat (FauxEtat.copie refuse), et
        l'état est bien un Etat du protocole."""
        self.assertIsInstance(self.m.etat_neuf(), Etat)
        tour1 = list(range(1, 30)) * 10 + [DEBUT, 5, 6]
        _tout(self.g, tour1, max_jetons=3)
        gardes = self.m.copies
        self.assertGreater(gardes, 0)                                 # instantané gardé au <|im_start|>
        _tout(self.g, tour1[:-3] + [DEBUT, 11, DEBUT, 13], max_jetons=1)
        self.assertGreater(self.m.copies, gardes)                     # repris : copié, l'instantané reste intact
        self.assertEqual(self.g.reutilises, len(tour1) - 3)

    def test_reprise_quand_l_ancienne_question_est_reecrite(self):
        """Comme Lumen : les repères (date, dossier) ne restent que dans le DERNIER message de l'utilisateur."""
        consignes = list(range(1, 30)) * 20                           # 580 jetons de consignes et d'outils
        tour1 = consignes + [DEBUT, 33, 34, 35, 36, DEBUT, 7]         # question 1 AVEC repères (33, 34)
        _tout(self.g, tour1, max_jetons=2)
        self.m.appels.clear()
        tour2 = consignes + [DEBUT, 35, 36, DEBUT, 8, 9, 39, DEBUT, 33, 34, 37, DEBUT, 7]   # question 1 SANS repères
        _tout(self.g, tour2, max_jetons=1)
        self.assertEqual(self.g.reutilises, len(consignes))           # les consignes ne sont pas relues
        self.assertEqual(sum(len(ids) for _, ids in self.m.appels), len(tour2) - len(consignes))   # seul le reste est lu

    def test_autre_conversation_repart_de_zero(self):
        _tout(self.g, [1, 2, 3, DEBUT, 4], max_jetons=1)
        self.m.appels.clear()
        _tout(self.g, [9, 9, 9, DEBUT, 4], max_jetons=1)
        self.assertEqual(self.g.reutilises, 0)
        self.assertEqual(self.m.appels[0][0], 0)

    def test_tirage_au_sort(self):
        rng = np.random.default_rng(0)
        logits = np.array([0.0, 2.0, 1.0, -5.0], dtype=np.float32)
        tirages = [choisir(logits, Echantillonnage(temperature=1.0, top_k=2, top_p=1.0), rng) for _ in range(400)]
        self.assertEqual(set(tirages), {1, 2})                       # top-k = 2 : seuls les deux meilleurs sortent
        self.assertGreater(tirages.count(1), tirages.count(2))


class EtatMlx:
    """Comme modele.Etat : longueur, ids, copie()."""

    def __init__(self, longueur=0, ids=()):
        self.longueur, self.ids = longueur, list(ids)

    def copie(self):
        return EtatMlx(self.longueur, self.ids)


class FauxModeleMlx:
    """Ce que l'enveloppe qwen4exp lit de modele.Modele, sans MLX : constructeur, charger, avancer, mémoire."""

    def __init__(self, chemin, compact=True, budget_experts_gio=None, memoire="rapide", gguf=None):
        self.recu = {"chemin": chemin, "budget_experts_gio": budget_experts_gio, "memoire": memoire, "gguf": gguf}
        self.chemin, self.gguf, self.meta, self.contexte_max = chemin, gguf, gguf.meta, 262144
        self.memoire, self.instantanes = memoire, 4 if memoire == "rapide" else 2
        self.budget_experts_gio = budget_experts_gio if budget_experts_gio is not None else 14.0
        self.experts, self.charges, self.appels = object(), [], []

    def charger(self, journal=print, prechauffer=True):
        self.charges.append((journal, prechauffer))

    def etat_neuf(self):
        return EtatMlx()

    def avancer(self, ids, etat, tous_les_logits=False):
        self.appels.append((list(ids), tous_les_logits))
        etat.longueur += len(ids)
        etat.ids.extend(ids)
        self.dernier = np.full((1, V), -10.0, dtype=np.float32)
        self.dernier[0, (ids[-1] + 1) % 40] = 5.0
        return self.dernier

    def changer_memoire(self, memoire):
        self.memoire, self.instantanes = memoire, 2 if memoire == "econome" else 4
        return {"memoire": memoire}


class TestEnveloppeQwen4Exp(unittest.TestCase):
    """architectures/qwen4exp.py traduit le protocole vers modele.Modele sans rien recalculer (faux Modele, sans
    MLX : le vrai est vérifié sur la puce par test_noyaux, test_formats et outils/verifier.py)."""

    def setUp(self):
        from types import SimpleNamespace
        from unittest import mock

        from lumen_moteur import architectures
        from lumen_moteur.architectures import qwen4exp

        self.A, self.qwen4exp = architectures, qwen4exp
        self.gguf = SimpleNamespace(fichiers=["/m/flash-00001-of-00002.gguf"],
                                    meta={"general.architecture": "qwen4exp"},
                                    tenseurs={"token_embd.weight": SimpleNamespace(dims=(2560, 248320))})
        self.patch = mock.patch.object(qwen4exp, "_classe_modele", return_value=FauxModeleMlx)
        self.patch.start()
        # l'enveloppe MLX (hors du calcul mlx, Qwen4Exp() rend la version F : lot P4)
        self.calcul = mock.patch.dict(os.environ, {"LUMEN_CALCUL": "mlx"})
        self.calcul.start()

    def tearDown(self):
        self.patch.stop()
        self.calcul.stop()

    def test_charger_et_attributs(self):
        arch = self.A.ouvrir(self.gguf, None, self.A.Plan(memoire="econome", budget_experts_gio=3.5))
        self.assertIsInstance(arch, self.qwen4exp.Qwen4Exp)
        self.assertTrue(arch.calcul_interne)
        m = arch.modele
        self.assertEqual(m.recu, {"chemin": "/m/flash-00001-of-00002.gguf", "budget_experts_gio": 3.5,
                                  "memoire": "econome", "gguf": self.gguf})
        self.assertEqual(m.charges, [(arch.journal, True)])              # Modele.charger : partie dense + préchauffage
        self.assertEqual((arch.chemin, arch.contexte_max, arch.vocabulaire), (m.chemin, 262144, 248320))
        self.assertEqual((arch.memoire, arch.instantanes, arch.budget_experts_gio), ("econome", 2, 3.5))
        self.assertIs(arch.experts, m.experts)                           # lu par le serveur (/props)
        self.assertEqual(arch.changer_memoire("rapide"), {"memoire": "rapide"})
        self.assertEqual(arch.instantanes, 4)
        arch.charger_partie_dense(print, prechauffer=False)
        self.assertEqual(m.charges[-1], (print, False))

    def test_avancer_transmis_tel_quel(self):
        arch = self.A.ouvrir(self.gguf, None)
        etat = arch.etat_neuf()
        self.assertIsInstance(etat, self.A.Etat)
        sortie = arch.avancer([1, 2, 3], etat, tous_les_logits=True)
        self.assertIs(sortie, arch.modele.dernier)                       # mêmes logits, aucune conversion
        self.assertEqual(arch.modele.appels, [([1, 2, 3], True)])
        copie = arch.copier_etat(etat)
        self.assertEqual((copie.longueur, copie.ids), (3, [1, 2, 3]))
        self.assertIsNot(copie, etat)
        with self.assertRaises(ValueError):
            arch.avancer([4], etat, images=[object()])

    def test_generateur(self):
        arch = self.A.ouvrir(self.gguf, None)
        gen = GenerateurLumen(arch, "flash", debut_reponse=DEBUT, journal=lambda *a: None)
        self.assertEqual(gen.contexte, 32768)
        self.assertEqual(_tout(gen, [1, 2, DEBUT, 30, DEBUT, 31], max_jetons=3), [32, 33, 34])
        # la première frontière (fin des consignes) est un socle, gardé à part ; la dernière, un instantané
        self.assertEqual([e.longueur for e in gen._socles], [2])
        self.assertEqual(gen.changer_memoire("econome")["instantanes"], 1)


if __name__ == "__main__":
    unittest.main()
