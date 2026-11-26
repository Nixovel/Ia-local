# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""Vérifie le générateur avec un faux modèle (sans GPU) : lecture par morceaux, reprise des conversations, arrêt."""
import unittest

import numpy as np

from lumen_moteur.generateur import MORCEAU, GenerateurLumen, choisir
from lumen_moteur.serveur import Echantillonnage

V = 50                     # vocabulaire du faux modèle
DEBUT = 49                 # le « <|im_start|> » du faux modèle


class FauxEtat:
    def __init__(self):
        self.longueur, self.ids = 0, []

    def copie(self):
        e = FauxEtat()
        e.longueur, e.ids = self.longueur, list(self.ids)
        return e


class FauxModele:
    """Le mot suivant est toujours (dernier id + 1) % 40 ; chaque appel à avancer est noté."""
    chemin, contexte_max = "/faux.gguf", 32768

    def __init__(self):
        self.appels = []

    def etat_neuf(self):
        return FauxEtat()

    def avancer(self, ids, etat):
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


if __name__ == "__main__":
    unittest.main()
