# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""Arène élastique de Flash-Next réglée sur l'usage réel (08/12/2026) : contexte.reservation et contexte.arene_cible
(sans puce ni modèle), la place que le générateur réserve (prompt + un bloc, un bloc de plus pendant une longue
réponse), Modele.preparer_contexte sur la séquence de requêtes que Lumen envoie vraiment (préchauffage max_tokens 1,
puis requête sans max_tokens : plus aucun redimensionnement), le plancher qui garde les zones tampon, et la signature
des sources des socles (contenu, plus la date).

Chiffres : ceux de Flash-Next IQ3_XXS en econome sur ce Mac (journal de Lumen du 08/12/2026 : plafond effectif
15,1 Gio, arène nominale 5,672 Gio, contexte 49 152 ; 32 256 + 2 688 o par jeton avec la tête MTP)."""
from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lumen_moteur import contexte as C  # noqa: E402
from lumen_moteur.architectures import Architecture  # noqa: E402
from lumen_moteur.generateur import GenerateurLumen, _signature_sources  # noqa: E402
from lumen_moteur.serveur import Echantillonnage  # noqa: E402

GIO = 1 << 30
PAR_JETON = 32256 + 2688                      # Flash-Next + tête MTP (contexte.mesurer)
FIXES = 36 * (6144 * 128 * 4 + 3 * (6144 + 2 * 16 * 128) * 4)
CONTEXTE = 49152
NOMINAL, PLANCHER = 5.672, 2.836
ECONOME = dict(plafond=int(15.1 * GIO), base=int(6.6 * GIO), pool=1 << 29, par_jeton=PAR_JETON, fixes=FIXES,
               budget_instantanes=FIXES + CONTEXTE * PAR_JETON, nominal=NOMINAL, plancher=PLANCHER)
SOCLE = FIXES + 3812 * PAR_JETON              # socle des consignes de Lumen (3 812 jetons) en mémoire


def instantane(n: int) -> int:
    return FIXES + n * PAR_JETON


class TestReservation(unittest.TestCase):
    def test_par_blocs(self):
        self.assertEqual(C.reservation(100, 1, CONTEXTE), C.BLOC)                    # préchauffage : 1 bloc
        self.assertEqual(C.reservation(7315, 1, CONTEXTE), 2 * C.BLOC)
        # requête sans max_tokens (le serveur passe tout le reste du contexte) : le prompt et UN bloc de réponse
        self.assertEqual(C.reservation(7367, CONTEXTE - 7367, CONTEXTE), 3 * C.BLOC)
        self.assertEqual(C.reservation(47000, CONTEXTE - 47000, CONTEXTE), CONTEXTE)  # jamais plus que le contexte
        self.assertEqual(C.reservation(8184, 30000, CONTEXTE), 3 * C.BLOC)            # réponse qui s'allonge


class TestAreneCible(unittest.TestCase):
    def cible(self, jetons, prompt, gardes, actuel, a_lire=100, agrandir=True):
        return C.arene_cible(**ECONOME, jetons=jetons, jetons_prompt=prompt, octets_gardes=gardes, a_lire=a_lire,
                             actuel=actuel, agrandir=agrandir)

    def test_sequence_de_lumen_sans_redimensionnement(self):
        """Le journal de Lumen du 08/12/2026, requête par requête (préchauffage max_tokens 1, puis requête sans
        max_tokens) : l'arène ne bouge plus. Avant : 5,672 → 3,25 → 5,672 → 3,25… (deux redimensionnements par
        message, la génération avec 43 % de cache en moins)."""
        gardes, actuel, tailles = 2 * SOCLE, NOMINAL, []
        sequence = [(7315, 1), (7367, None), (7414, 1), (7465, None), (7563, 1), (7612, None), (8162, None),
                    (8587, 1), (8646, None), (9208, 1), (9055, None)]
        sequence += [(p, None) for p in range(10143, 27001, 700)]               # puis la conversation s'allonge
        for prompt, max_tokens in sequence:
            reponse = 1 if max_tokens == 1 else CONTEXTE - prompt
            c = self.cible(C.reservation(prompt, reponse, CONTEXTE), prompt, gardes, actuel)
            if c is not None:
                self.assertLess(c, actuel, prompt)                             # jamais de va-et-vient
                actuel = c
                tailles.append((prompt, c))
            gardes = 2 * SOCLE + 2 * instantane(prompt)
            if prompt < 16000:
                self.assertEqual(actuel, NOMINAL, prompt)                      # conversation courte : arène entière
        self.assertLessEqual(len(tailles), 2, tailles)                         # 27 000 jetons : une ou deux réductions
        self.assertGreaterEqual(actuel, 4.25)
        # Ce que faisait l'ancien calcul (le contexte entier réservé pour la requête sans max_tokens) : 3,25 Gio, comme
        # dans le journal (« contexte de 49152 jetons : arène des experts 5.672 → 3.25 Gio »)
        self.assertEqual(self.cible(CONTEXTE, 7367, 2 * SOCLE, NOMINAL, a_lire=4000), 3.25)

    def test_reduit_sous_pression_avec_marge(self):
        gardes = 2 * SOCLE + 2 * instantane(36000)
        jetons = C.reservation(36500, CONTEXTE - 36500, CONTEXTE)
        c = self.cible(jetons, 36500, gardes, NOMINAL)
        self.assertIsNotNone(c)
        self.assertLess(c, NOMINAL - C.REDUCTION_MIN)
        self.assertGreaterEqual(c, PLANCHER)
        # marge : les tours suivants (+ 2 000 jetons) ne la réduisent pas encore
        gardes = 2 * SOCLE + 2 * instantane(36500)
        self.assertIsNone(self.cible(C.reservation(38500, CONTEXTE - 38500, CONTEXTE), 38500, gardes, c))

    def test_transitoires_d_un_long_segment_seulement(self):
        gardes = 2 * SOCLE + instantane(30000)
        jetons = C.reservation(34000, CONTEXTE - 34000, CONTEXTE)
        court = self.cible(jetons, 34000, gardes, NOMINAL, a_lire=120)               # une question : rien de plus
        long = self.cible(jetons, 34000, gardes, NOMINAL, a_lire=4000)               # une page web : LECTURE
        self.assertLess(long, court or NOMINAL)

    def test_jamais_sous_le_plancher(self):
        self.assertEqual(self.cible(CONTEXTE, 47000, 4 * instantane(47000), NOMINAL, a_lire=16000), PLANCHER)

    def test_regrandit_au_debut_d_une_requete_seulement(self):
        self.assertEqual(self.cible(C.BLOC * 2, 3900, 2 * SOCLE, 3.0), NOMINAL)
        self.assertIsNone(self.cible(C.BLOC * 2, 3900, 2 * SOCLE, 3.0, agrandir=False))
        # moins de AGRANDIR_MIN de plus, sans revenir à la taille nominale : on ne relit pas d'experts pour si peu
        gardes = 2 * SOCLE + 2 * instantane(28000)
        c = self.cible(C.reservation(28000, 1, CONTEXTE), 28000, gardes, 4.75)
        self.assertTrue(c is None or c == NOMINAL or c >= 4.75 + C.AGRANDIR_MIN)


    def test_pas_de_va_et_vient_entre_une_longue_et_une_courte_conversation(self):
        """Séance rejouée en rapide : la longue conversation A (16 000 jetons, 4 instantanés) fait rétrécir l'arène ;
        la courte B la faisait regrandir, puis A la refaisait rétrécir (6 redimensionnements de ≈ 2 s). Tant que
        l'instantané de A est en mémoire, B ne la fait plus regrandir au-delà de ce que la reprise de A permettrait."""
        rapide = dict(plafond=int(22.6 * GIO), base=int(7.0 * GIO), pool=GIO, par_jeton=PAR_JETON, fixes=FIXES,
                      budget_instantanes=FIXES + 114688 * PAR_JETON, nominal=13.172, plancher=6.586)
        gardes = SOCLE + 4 * instantane(16000)

        def cible(jetons, prompt, actuel, repris=0):
            return C.arene_cible(**rapide, jetons=jetons, jetons_prompt=prompt, octets_gardes=gardes, a_lire=100,
                                 actuel=actuel, jetons_repris_max=repris)

        a = cible(C.reservation(16300, 10 ** 6, 114688), 16300, 13.172)
        self.assertIsNotNone(a)                                                # A : sous pression, elle rétrécit
        self.assertIsNotNone(cible(2 * C.BLOC, 3800, a))                       # B, sans tenir compte de A : regrandit
        self.assertIsNone(cible(2 * C.BLOC, 3800, a, repris=16300))            # B, A gardée en mémoire : rien
        self.assertIsNone(cible(C.reservation(16380, 10 ** 6, 114688), 16380, a))   # A revient : rien à refaire
        # sans conversation longue gardée, B retrouve toute l'arène
        self.assertEqual(C.arene_cible(**rapide, jetons=2 * C.BLOC, jetons_prompt=3800, octets_gardes=SOCLE,
                                       a_lire=100, actuel=a), 13.172)


class Etat:
    def __init__(self, n=0, ids=()):
        self.longueur, self.ids = n, list(ids)

    def tableaux(self):
        return [np.zeros(max(1, self.longueur) * 10, np.uint8)]


class Elastique(Architecture):
    """Le mot suivant est (dernier + 1) % 40 ; note chaque appel de preparer_contexte."""
    chemin, contexte_max, vocabulaire, instantanes = "/faux.gguf", 262144, 64, 2

    def __init__(self):
        self.appels = []

    def charger(self, gguf, F, plan=None):
        pass

    def etat_neuf(self):
        return Etat()

    def copier_etat(self, e):
        return Etat(e.longueur, e.ids)

    def avancer(self, ids, etat, images=None, *, tous_les_logits=False):
        etat.longueur += len(ids)
        etat.ids.extend(ids)
        z = np.full((1, 64), -10.0, np.float32)
        z[0, (ids[-1] + 1) % 40] = 5.0
        return z

    def preparer_contexte(self, jetons, jetons_prompt, octets_gardes, budget_instantanes=None, a_lire=None,
                          agrandir=True, jetons_repris_max=0):
        self.appels.append({"jetons": jetons, "prompt": jetons_prompt, "a_lire": a_lire, "agrandir": agrandir})


class TestGenerateur(unittest.TestCase):
    def test_reserve_le_prompt_et_un_bloc_puis_grandit_par_blocs(self):
        m = Elastique()
        g = GenerateurLumen(m, "faux", contexte=CONTEXTE, journal=lambda *a: None)
        ids = list(range(1, 30)) * 4                                       # 116 jetons
        list(g.generer(ids, 1, Echantillonnage(temperature=0), set()))   # préchauffage (max_tokens 1)
        self.assertEqual(m.appels, [{"jetons": C.BLOC, "prompt": 116, "a_lire": 116, "agrandir": True}])
        m.appels.clear()
        # requête sans max_tokens (le serveur passe le reste du contexte) : la même place, à un bloc près
        n = 0
        for _ in g.generer(ids + [5], CONTEXTE - 117, Echantillonnage(temperature=0), set()):
            n += 1
            if n == 2 * C.BLOC:
                break
        # avant la lecture : le prompt (117 jetons) et un bloc ; puis un bloc de plus à chaque fois que la réponse
        # arrive au bout de la place réservée, sans jamais agrandir l'arène pendant la réponse
        self.assertEqual(m.appels[0], {"jetons": 2 * C.BLOC, "prompt": 117, "a_lire": 117, "agrandir": True})
        suite = m.appels[1:]
        self.assertGreaterEqual(len(suite), 1)
        self.assertTrue(all(a["agrandir"] is False and a["a_lire"] == 0 for a in suite))
        self.assertEqual([a["jetons"] for a in suite], [3 * C.BLOC, 4 * C.BLOC][: len(suite)])


class TestPrechauffage(unittest.TestCase):
    def test_prechauffage_qui_relit_toute_une_conversation(self):
        """Lumen préchauffe une conversation dont l'instantané a été évincé (econome : 2 instantanés) : historique,
        puis un message VIDE de l'utilisateur. La vraie requête (même historique, puis la question) doit reprendre juste
        avant ce message ; avant le 08/12/2026, elle repartait de la fin des consignes (235 s relues en econome)."""
        from test_contexte import CONSIGNES, DEBUT, Faux, tout
        m = Faux()
        g = GenerateurLumen(m, "faux", debut_reponse=DEBUT, journal=lambda *a: None)
        histoire = CONSIGNES + [DEBUT, 10, 11, 12, DEBUT, 13, 14, 15, 16, DEBUT, 17, 18]
        tout(g, histoire + [DEBUT, 1, 2, DEBUT, 7], n=1)                  # préchauffage : message vide, début de réponse
        self.assertEqual(g.reutilises, 0)
        m.lus.clear()
        vraie = histoire + [DEBUT, 1, 30, 31, 32, 2, DEBUT, 7]
        tout(g, vraie, n=1)
        self.assertEqual(g.reutilises, len(histoire))
        self.assertEqual(m.lus, vraie[len(histoire):])


AVEC_MLX = importlib.util.find_spec("mlx") is not None


class _Experts:
    def __init__(self, seuil=2.777):
        self.seuil, self.tailles = seuil, []

    def budget_min_zones_gio(self):
        return self.seuil

    def redimensionner(self, budget, profil=None):
        self.tailles.append(budget)
        return {}


@unittest.skipUnless(AVEC_MLX, "MLX absent")
class TestModelePreparer(unittest.TestCase):
    """Modele.preparer_contexte (sans charger de modèle : seuls ses réglages et un faux cache d'experts)."""

    def modele(self, nominal=NOMINAL):
        from lumen_moteur.modele import Modele
        m = Modele.__new__(Modele)
        m.memoire, m.budget_experts_gio, m.experts = "econome", nominal, _Experts()
        m.budget_nominal = lambda memoire=None: nominal
        m.chemin_profil = lambda: Path("/nulle/part.npy")
        m.regler_contexte(plafonds={"econome": ECONOME["plafond"], "rapide": int(22.6 * GIO)}, par_jeton=PAR_JETON,
                          fixes=FIXES, base_sans_arene=ECONOME["base"], reserve_pool=ECONOME["pool"])
        return m

    def test_plancher_garde_les_zones(self):
        self.assertAlmostEqual(self.modele().plancher_arene(), PLANCHER)       # 0,5 × 5,672 > 2,777
        self.assertAlmostEqual(self.modele(4.0).plancher_arene(), 2.777)      # 0,5 × 4 = 2 : les zones d'abord
        m = self.modele(2.5)                                                  # trop petite pour des zones : 0,5 × 2,5
        self.assertAlmostEqual(m.plancher_arene(), 1.25)

    def test_journal_de_lumen_plus_de_va_et_vient(self):
        m = self.modele()
        journal = []
        gardes = 2 * SOCLE
        for prompt, prechauffage in ((7315, True), (7367, False), (7414, True), (7465, False), (7563, True),
                                     (7612, False), (8587, True), (8646, False)):
            reponse = 1 if prechauffage else CONTEXTE - prompt
            m.preparer_contexte(C.reservation(prompt, reponse, CONTEXTE), prompt, gardes, ECONOME["budget_instantanes"],
                                journal=journal.append, a_lire=60)
            gardes = 2 * SOCLE + 2 * instantane(prompt)
        self.assertEqual(m.experts.tailles, [])
        self.assertEqual(journal, [])
        self.assertEqual(m.budget_experts_gio, NOMINAL)

    def test_reduit_puis_regrandit(self):
        m = self.modele()
        journal = []
        r = m.preparer_contexte(CONTEXTE, 47000, 2 * instantane(46000), ECONOME["budget_instantanes"],
                                journal=journal.append, a_lire=16000)
        self.assertIsNotNone(r)
        self.assertEqual(m.experts.tailles, [PLANCHER])
        self.assertIn("arène des experts 5.672 → 2.836 Gio", journal[0])
        # pendant une réponse : jamais d'agrandissement
        self.assertIsNone(m.preparer_contexte(C.BLOC, 100, 0, journal=journal.append, a_lire=0, agrandir=False))
        # nouvelle conversation courte : l'arène revient à sa taille nominale
        m.preparer_contexte(C.BLOC, 3900, 2 * SOCLE, journal=journal.append, a_lire=100)
        self.assertEqual(m.experts.tailles, [PLANCHER, NOMINAL])


class TestSignatureSources(unittest.TestCase):
    def test_contenu_et_pas_la_date(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "a.py"
            f.write_text("x = 1\n")
            (Path(d) / "sous").mkdir()
            (Path(d) / "sous" / "b.py").write_text("y = 2\n")
            avant = _signature_sources(Path(d))
            os.utime(f, (time.time() + 3600, time.time() + 3600))             # réécrit à l'identique (git checkout)
            self.assertEqual(_signature_sources(Path(d)), avant)
            f.write_text("x = 2\n")                                            # vraie modification
            self.assertNotEqual(_signature_sources(Path(d)), avant)
            f.write_text("x = 1\n")
            (Path(d) / "sous" / "b.py").rename(Path(d) / "sous" / "c.py")     # même contenu, autre fichier
            self.assertNotEqual(_signature_sources(Path(d)), avant)


if __name__ == "__main__":
    unittest.main()
