# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Vitesse d'écriture (branche opti-ecriture, docs/mlx-et-ssd.md § 15) : sans puce ni vrai modèle.

  TestCopie          index des n-grammes (prolongé = construit d'un coup), suite de l'occurrence au plus long accord,
                     motifs répétés ; réglage du brouillon par copie (classes d'accord, choix contre la tête MTP)
  TestGenerateurCopie  une chaîne de Markov qui recopie son prompt : les suites recopiées sont proposées et acceptées,
                     la sortie est la MÊME qu'en écrivant jeton par jeton (déterministe et avec échantillonnage) ;
                     LUMEN_COPIE=0 et une architecture sans brouillon_copie : jamais de copie
  TestArbitre        réglage « auto » de la mémoire (pression.py) : montée après MONTEE_S de relevés favorables, par
                     paliers, jamais sous pression ; descente urgente (niveau, échange ou compression qui grimpe),
                     partielle quand la mémoire récupérable baisse ; attente doublée après chaque descente forcée
  TestModeleBonus    Modele.regler_bonus : arène nominale + bonus, réduction d'un long contexte gardée, plafond de l'arène
                     élastique relevé d'autant, réglage manuel qui l'annule (sans charger de modèle)
  TestGenerateurAuto le fil « memoire-auto » du générateur (relevés simulés) : montée au calme, descente entre deux jetons
                     d'une réponse en cours, sortie du réglage ; le serveur annonce « auto » et l'accepte à chaud
"""
from __future__ import annotations

import importlib.util
import os
import sys
import threading
import time
import unittest
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lumen_moteur import architectures as A  # noqa: E402
from lumen_moteur import copie as CP  # noqa: E402
from lumen_moteur import pression as P  # noqa: E402
from lumen_moteur.generateur import GenerateurLumen  # noqa: E402
from lumen_moteur.serveur import Echantillonnage  # noqa: E402

GIO = 1 << 30
SILENCE = dict(journal=lambda *a: None)


class TestCopie(unittest.TestCase):
    def test_index_prolonge_comme_d_un_coup(self):
        r = np.random.default_rng(1)
        ids = r.integers(0, 12, 400).tolist()
        a = CP.Copie(ids)
        b = CP.Copie()
        for i in range(0, 400, 7):
            b.ajouter(ids[i : i + 7])
        self.assertEqual(a.ids, b.ids)
        self.assertEqual(a.index, b.index)

    def test_suite_au_plus_long_accord(self):
        c = CP.Copie([1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 3, 4, 50, 51, 52, 99, 2, 3, 4])
        suite, accord = c.chercher(5)
        # « 3 4 » suivi de 5 (accord 3 : « 2 3 4 ») plutôt que de 50 (accord 2), bien que plus ancien
        self.assertEqual((suite, accord), ([5, 6, 7, 8, 9], 3))
        c.ajouter([5, 6])
        self.assertEqual(c.chercher(3), ([7, 8, 9], 5))
        self.assertEqual(CP.Copie([1, 2]).chercher(), ([], 0))                 # trop court
        self.assertEqual(CP.Copie([1, 2, 3, 4]).chercher(), ([], 0))           # « 3 4 » jamais vu avant

    def test_motif_repete(self):
        c = CP.Copie([7, 7, 7, 7])
        self.assertEqual(c.chercher(3), ([7], 3))                              # la suite s'arrête au bout du contexte
        c = CP.Copie([1, 2, 1, 2, 1, 2])
        suite, accord = c.chercher(4)
        self.assertEqual(suite, [1, 2])
        self.assertGreaterEqual(accord, 4)

    def test_reglage(self):
        r = CP.ReglageCopie()
        verif = lambda T: 0.10 + 0.015 * (T - 1)                               # noqa: E731 (cache chaud : calcul seul)
        self.assertEqual(r.choisir(1, 7, verif, 10.0), 0)                      # accord trop court
        self.assertEqual(r.choisir(20, 7, verif, 10.0), 7)                     # longue copie : tout
        self.assertEqual(r.choisir(20, 3, verif, 10.0), 3)                     # pas plus que la suite connue
        self.assertEqual(r.choisir(20, 7, verif, 10.0, limite=2), 2)
        self.assertEqual(r.choisir(20, 7, verif, 100.0), 0)                    # l'autre choix rapporte plus
        self.assertEqual(r.choisir(2, 7, verif, 12.0), 0)                      # accord de 2 : trop incertain
        for _ in range(60):                                                    # copies d'accord 2 toujours acceptées
            r.noter(2, 4, 4)
        self.assertGreater(r.choisir(2, 7, verif, 12.0), 1)
        for _ in range(200):                                                   # copies longues toujours refusées
            r.noter(20, 7, 0)
        self.assertEqual(r.choisir(20, 7, verif, 11.0), 0)
        self.assertEqual(r.resume()["tours"], 260)


# ---------------------------------------------------------------------------------------------------------------------

@dataclass
class _EtatMarkov:
    longueur: int = 0
    ids: list = field(default_factory=list)

    def copie(self):
        return _EtatMarkov(self.longueur, list(self.ids))


class _Recopie(A.Architecture):
    """Chaîne de Markov qui recopie : le jeton suivant de t est (t + 1) mod V le plus souvent (logits P[t]) ; une tête
    MTP qui se trompe toujours (la copie doit faire le travail). Vérification : le repli générique d'Architecture."""

    brouillon_copie = True

    def __init__(self, V: int = 40, graine: int = 3):
        r = np.random.default_rng(graine)
        self.P = r.normal(0, 1, (V, V)).astype(np.float32)
        for t in range(V):
            self.P[t, (t + 1) % V] += 6.0
        self.vocabulaire = V
        self.contexte_max, self.chemin, self.capacite_max = 10_000, "", 10_000
        self.verifications: list[int] = []
        mere = self

        class Tete(A.TeteMTP):
            def proposer(self, etat, suivant, n=1):
                return [(suivant + 7) % mere.vocabulaire] * n
        self.mtp = Tete()

    def charger(self, gguf, F, plan=None):
        pass

    def etat_neuf(self):
        return _EtatMarkov()

    def avancer(self, ids, etat, images=None, *, tous_les_logits=False):
        etat.longueur += len(ids)
        etat.ids.extend(int(i) for i in ids)
        L = self.P[list(ids)].astype(np.float32)
        return L if tous_les_logits else L[-1:]

    def verifier(self, ids, etat):
        self.verifications.append(len(ids))
        return super().verifier(ids, etat)


class TestGenerateurCopie(unittest.TestCase):
    def generer(self, arch, ids, n, ech, mtp="auto", copie=True):
        avant = os.environ.get("LUMEN_COPIE")
        os.environ["LUMEN_COPIE"] = "1" if copie else "0"
        try:
            gen = GenerateurLumen(arch, "recopie", 4096, mtp=mtp, **SILENCE)
        finally:
            if avant is None:
                os.environ.pop("LUMEN_COPIE", None)
            else:
                os.environ["LUMEN_COPIE"] = avant
        return list(gen.generer(ids, n, ech, set())), gen

    def test_meme_sortie_et_copie_acceptee(self):
        arch = _Recopie()
        ids = list(range(40)) * 2 + [0, 1, 2]                                  # la suite se recopie
        for ech in (Echantillonnage(temperature=0), Echantillonnage(temperature=0.7, top_k=10, graine=4)):
            sans, _ = self.generer(arch, ids, 60, ech, mtp="non")
            avec, gen = self.generer(arch, ids, 60, ech)
            self.assertEqual(avec, sans)
            rc = gen.reglage_copie
            self.assertGreater(rc.tours, 3)
            self.assertGreater(rc.acceptes, 20)
            self.assertIn("copie", gen.etat_mtp())
            self.assertTrue(gen.etat_mtp()["copie"]["active"])

    def test_coupee(self):
        arch = _Recopie()
        ids = list(range(40)) * 2 + [0, 1, 2]
        ech = Echantillonnage(temperature=0)
        ref, _ = self.generer(arch, ids, 30, ech, mtp="non")
        sortie, gen = self.generer(arch, ids, 30, ech, copie=False)            # LUMEN_COPIE=0
        self.assertEqual((sortie, gen.reglage_copie.tours), (ref, 0))
        arch.brouillon_copie = False                                           # architecture sans vérification exacte
        sortie, gen = self.generer(arch, ids, 30, ech)
        self.assertEqual((sortie, gen.reglage_copie.tours), (ref, 0))
        arch.brouillon_copie = True
        sortie, gen = self.generer(arch, ids, 30, Echantillonnage(temperature=0, brouillon=0))   # brouillon coupé
        self.assertEqual((sortie, gen.reglage_copie.tours), (ref, 0))
        arch.verifications.clear()
        sortie, gen = self.generer(arch, ids, 30, Echantillonnage(temperature=0, brouillon=2))   # au plus 2
        self.assertEqual(sortie, ref)
        self.assertLessEqual(max(arch.verifications), 3)


# ---------------------------------------------------------------------------------------------------------------------

def _releve(t, recuperable_gio, niveau=1, echanges=0, compressees=0):
    return P.Releve(t=float(t), niveau=niveau, recuperable=int(recuperable_gio * GIO), echanges=echanges,
                    compressees=compressees)


class TestArbitre(unittest.TestCase):
    def arbitre(self):
        return P.Arbitre(7.5, P.Reglages(montee_s=60, attente_s=300, attente_max_s=1800))

    def test_montee_apres_une_minute_par_paliers(self):
        a = self.arbitre()
        for t in range(0, 60, 5):
            self.assertEqual(a.decider(_releve(t, 12.6)), (0.0, False))       # fenêtre pas encore pleine
        voulu, urgent = a.decider(_releve(60, 12.6))
        self.assertEqual((voulu, urgent), (6.0, False))                        # 12,6 − 6 de marge → 6 Gio (paliers de 1)
        a.appliquer(voulu)
        # l'arène a pris 6 Gio : il reste 6,6 Gio récupérables ; rien de plus tant qu'un palier ne tient pas
        for t in range(65, 200, 5):
            self.assertEqual(a.decider(_releve(t, 6.6)), (6.0, False))
        a2 = self.arbitre()
        for t in range(0, 65, 5):
            v, _ = a2.decider(_releve(t, 40))
        self.assertEqual(v, 7.5)                                               # jamais plus que l'arène de rapide

    def test_un_seul_releve_defavorable_empeche_la_montee(self):
        a = self.arbitre()
        for t in range(0, 65, 5):
            r = _releve(t, 4.0 if t == 30 else 12.6)
            v, _ = a.decider(r)
        self.assertEqual(v, 0.0)                                               # 4 Gio à t = 30 : rien sur la fenêtre
        a = self.arbitre()
        for t in range(0, 65, 5):
            v, _ = a.decider(_releve(t, 12.6, niveau=2 if t == 20 else 1))
        self.assertEqual(v, 0.0)

    def test_descente_urgente_sous_pression(self):
        for genre in ("niveau", "echange", "compression"):
            a = self.arbitre()
            a.appliquer(5.0)
            a.decider(_releve(0, 8.0))
            r = {"niveau": _releve(2, 8.0, niveau=2), "echange": _releve(2, 8.0, echanges=4000),
                 "compression": _releve(2, 8.0, compressees=40000)}[genre]
            self.assertEqual(a.decider(r), (0.0, True), genre)
            self.assertTrue(a.raison, genre)

    def test_descente_partielle_quand_la_memoire_baisse(self):
        a = self.arbitre()
        a.appliquer(6.0)
        a.decider(_releve(0, 6.5))
        voulu, urgent = a.decider(_releve(2, 2.0))                             # sous 3 Gio : revenir à 6 Gio libres
        self.assertTrue(urgent)
        self.assertEqual(voulu, 2.0)                                           # 6 − (6 − 2) = 2 Gio gardés

    def test_attente_doublee_apres_chaque_descente(self):
        a = self.arbitre()
        a.appliquer(4.0)
        a.decider(_releve(0, 10))
        a.decider(_releve(2, 10, niveau=4))
        a.appliquer(0.0)
        self.assertEqual(a.attente_s, 300)
        for t in range(4, 300, 5):                                             # mémoire libre, mais l'attente court
            self.assertEqual(a.decider(_releve(t, 20))[0], 0.0)
        self.assertGreater(a.decider(_releve(310, 20))[0], 0.0)
        a.appliquer(7.5)
        a.decider(_releve(312, 20, niveau=2))
        self.assertEqual(a.attente_s, 600)
        a.appliquer(0.0)
        a.decider(_releve(320, 20, niveau=2))                                  # sans bonus : rien à rendre
        self.assertEqual(a.attente_s, 600)

    def test_reglages_par_variables(self):
        r = P.lire_reglages({"LUMEN_AUTO_MARGE_HAUTE": "2.5", "LUMEN_AUTO_MONTEE_S": "0", "LUMEN_AUTO_ATTENTE_S": "x"})
        self.assertEqual((r.marge_haute, r.montee_s, r.attente_s), (2.5, 0.0, P.ATTENTE_S))

    @unittest.skipUnless(sys.platform == "darwin", "relevé macOS")
    def test_releve_du_mac(self):
        r = P.releve()
        self.assertIsNotNone(r)
        self.assertIn(r.niveau, (1, 2, 4))
        self.assertGreater(r.recuperable, 0)
        self.assertGreater(r.compressees, 0)


# ---------------------------------------------------------------------------------------------------------------------

AVEC_MLX = importlib.util.find_spec("mlx") is not None


class _Experts:
    def __init__(self):
        self.tailles = []

    def budget_min_zones_gio(self):
        return 2.777

    def redimensionner(self, budget, profil=None):
        self.tailles.append(budget)
        return {}


@unittest.skipUnless(AVEC_MLX, "MLX absent")
class TestModeleBonus(unittest.TestCase):
    def modele(self):
        from lumen_moteur import modele as M
        self._avant = M.budget_par_defaut
        M.budget_par_defaut = lambda g, n, base: base                         # 6,5 Gio en econome, 14 en rapide
        self.addCleanup(setattr, M, "budget_par_defaut", self._avant)
        m = M.Modele.__new__(M.Modele)
        m.gguf, m.nb_couches, m.reserve_gio, m.bonus_gio = None, 48, 0.828, 0.0
        m.memoire, m.instantanes, m.experts = "econome", 2, _Experts()
        m.budget_experts_gio = m.budget_nominal()
        m.chemin_profil = lambda: Path("/nulle/part.npy")
        return m

    def test_bonus_et_nominal(self):
        m = self.modele()
        self.assertAlmostEqual(m.budget_nominal(), 5.672)
        self.assertAlmostEqual(m.budget_nominal("rapide") - m.budget_nominal(), 7.5)
        journal = []
        r = m.regler_bonus(4.0, journal=journal.append)
        self.assertEqual((m.experts.tailles, m.budget_experts_gio), ([9.672], 9.672))
        self.assertAlmostEqual(m.budget_nominal(), 9.672)
        self.assertAlmostEqual(m.budget_nominal("rapide"), 13.172)            # l'autre mode : sans bonus
        self.assertAlmostEqual(m.plancher_arene(), 2.836)                      # plancher de l'arène d'econome
        self.assertIn("5.672 → 9.672", journal[0])
        self.assertEqual(r["bonus_gio"], 4.0)
        self.assertIsNone(m.regler_bonus(4.0))                                 # rien à faire

    def test_reduction_d_un_long_contexte_gardee(self):
        m = self.modele()
        m.budget_experts_gio = 5.0                                             # réduite de 0,672 par un long contexte
        m.regler_bonus(3.0, journal=lambda *a: None)
        self.assertAlmostEqual(m.budget_experts_gio, 8.0)
        m.regler_bonus(0.0, journal=lambda *a: None)
        self.assertAlmostEqual(m.budget_experts_gio, 5.0)

    def test_plafond_de_l_arene_elastique_releve(self):
        from lumen_moteur import contexte as C
        m = self.modele()
        par_jeton, fixes = 34944, 36 * 3_250_000
        m.regler_contexte(plafonds={"econome": int(15.1 * GIO), "rapide": int(22.6 * GIO)}, par_jeton=par_jeton,
                          fixes=fixes, base_sans_arene=int(6.6 * GIO), reserve_pool=1 << 29)
        m.regler_bonus(4.0, journal=lambda *a: None)
        # Une conversation courte : rien ne bouge (le plafond a grandi du bonus)
        self.assertIsNone(m.preparer_contexte(C.BLOC, 3900, 0, journal=lambda *a: None, a_lire=100))
        self.assertAlmostEqual(m.budget_experts_gio, 9.672)

    def test_reglage_manuel_annule_le_bonus(self):
        m = self.modele()
        import mlx.core as mx
        avant = mx.set_cache_limit(1 << 29)
        self.addCleanup(mx.set_cache_limit, avant)
        m.regler_bonus(2.0, journal=lambda *a: None)
        m.changer_memoire("econome")
        self.assertEqual((m.bonus_gio, m.budget_experts_gio), (0.0, 5.672))


@unittest.skipUnless(AVEC_MLX, "MLX absent")
class TestSeuilKV8(unittest.TestCase):
    def test_seuil(self):
        from lumen_moteur import modele as M
        types = ["qsa" if (l + 1) % 4 == 0 else "gdn" for l in range(48)]
        flash = [None if t == "qsa" else M.DENSE for t in types]               # GDN : compress_ratios 0 (sans K, V)
        self.assertIsNone(M.seuil_kv8(flash, {}, types))                        # coupé par défaut
        self.assertEqual(M.seuil_kv8(flash, {"LUMEN_KV8": "1"}, types), 4096)
        self.assertEqual(M.seuil_kv8(flash, {"LUMEN_KV8": "5000"}, types), 5120)   # palier du cache
        self.assertEqual(M.seuil_kv8(flash, {"LUMEN_KV8": "100"}, types), 4096)    # jamais sous 4 096
        self.assertIsNone(M.seuil_kv8(flash, {"LUMEN_KV8": "0"}, types))
        self.assertIsNone(M.seuil_kv8(flash, {"LUMEN_KV8": "x"}, types))
        self.assertIsNone(M.seuil_kv8([M.DENSE] * 48, {"LUMEN_KV8": "1"}, types))   # CYBER-FROST : attention dense
        self.assertEqual(M.ECONOMIE_KV8, 960)

    def test_aller_retour_sur_le_disque(self):
        """Un cache QSA en partie sur 8 bits : exporté (modele._exporter_qsa), écrit et relu par cache_disque (codes
        uint32), réimporté : mêmes K et V au bit près, et il continue de s'écrire au-delà du seuil."""
        import tempfile
        import mlx.core as mx
        from lumen_moteur import cache_disque as CD
        from lumen_moteur import modele as M
        from lumen_moteur.blocs import qsa as Q
        avant = Q.PAS
        Q.PAS = 8
        self.addCleanup(setattr, Q, "PAS", avant)
        c = Q.CacheQSA(16)
        rng = np.random.default_rng(3)
        alea = lambda T: mx.array(rng.standard_normal((1, 2, T, 256)).astype(np.float16))   # noqa: E731
        for p0, T in ((0, 10), (10, 1), (11, 19)):                               # sous, au bord, au-delà du seuil
            c._reserver(T)
            c._ecrire_kv(alea(T), alea(T), p0, p0 + T)
            c.k_brut[p0 : p0 + T] = mx.array(rng.standard_normal((T, 128)).astype(np.float32))
            c.longueur = p0 + T
        n = c.longueur
        self.assertEqual((c.K.shape[2], c.Kq.shape[2] >= n - 16, c.Kq.dtype), (16, True, mx.uint32))
        tableaux = {}
        M._exporter_qsa(c, "3.", tableaux)
        self.assertEqual(tableaux["3.Kq"].shape[2], n - 16)
        with tempfile.TemporaryDirectory() as d:
            disque = CD.CacheDisque(d, journal=lambda *a: None)
            e = disque.ecrire("conversation", "sig", "mod", list(range(n)), {k: np.array(v) for k, v in tableaux.items()},
                              {"longueur": n})
            lu, _ = disque.lire(e)
        r = M._importer_qsa({"longueur": n, "n_blocs": c.n_blocs, "seuil": 16}, "3.", lu)
        for a, b in zip(c.cles(n), r.cles(n)):
            self.assertTrue(np.array_equal(np.array(a), np.array(b)))
        r._reserver(3)
        r._ecrire_kv(alea(3), alea(3), n, n + 3)
        r.longueur = n + 3
        self.assertEqual(r.cles(n + 3)[0].shape, (1, 2, n + 3, 256))
        self.assertTrue(np.array_equal(np.array(r.cles(n)[0]), np.array(c.cles(n)[0])))


# ---------------------------------------------------------------------------------------------------------------------

class _ArchAuto(_Recopie):
    """Une architecture à arène réglable (regler_bonus) et lente à écrire (pause entre deux jetons)."""

    def __init__(self, pause=0.0):
        super().__init__()
        self.memoire, self.bonus_gio, self.bonus = "econome", 0.0, []
        self.pause = pause
        self.mtp = None

    def budget_nominal(self, memoire=None):
        return (13.172 if memoire == "rapide" else 5.672) + (self.bonus_gio if memoire in (None, "econome") else 0)

    def regler_bonus(self, bonus):
        self.bonus.append(bonus)
        self.bonus_gio = bonus

    def changer_memoire(self, memoire):
        self.memoire, self.bonus_gio = memoire, 0.0
        return {"memoire": memoire}

    def avancer(self, ids, etat, images=None, *, tous_les_logits=False):
        if self.pause:
            time.sleep(self.pause)
        return super().avancer(ids, etat, images, tous_les_logits=tous_les_logits)


class TestGenerateurAuto(unittest.TestCase):
    def setUp(self):
        self.valeur = {"recuperable": 20.0, "niveau": 1}
        avant = (P.releve, P.PERIODE_S, P.PERIODE_BONUS_S)
        P.releve = lambda: _releve(time.monotonic(), self.valeur["recuperable"], self.valeur["niveau"])
        P.PERIODE_S = P.PERIODE_BONUS_S = 0.02
        import lumen_moteur.generateur as G
        avant_delai = G.DELAI_AUTO
        G.DELAI_AUTO = 0.05
        os.environ["LUMEN_AUTO_MONTEE_S"] = "0.1"
        os.environ["LUMEN_AUTO_ATTENTE_S"] = "0.1"

        def remettre():
            P.releve, P.PERIODE_S, P.PERIODE_BONUS_S = avant
            G.DELAI_AUTO = avant_delai
            os.environ.pop("LUMEN_AUTO_MONTEE_S", None)
            os.environ.pop("LUMEN_AUTO_ATTENTE_S", None)
        self.addCleanup(remettre)

    def attendre(self, condition, delai=5.0):
        t0 = time.monotonic()
        while not condition():
            if time.monotonic() - t0 > delai:
                self.fail("condition jamais remplie")
            time.sleep(0.01)

    def test_monte_au_calme_puis_descend_pendant_une_reponse(self):
        arch = _ArchAuto(pause=0.01)
        gen = GenerateurLumen(arch, "auto", 4096, **SILENCE)
        self.addCleanup(gen.fermer, 1.0)
        self.assertTrue(gen.demarrer_auto())
        self.assertEqual(gen.memoire_reglee, "auto")
        self.attendre(lambda: arch.bonus_gio == 7.5)                           # 20 Gio libres : toute l'arène de rapide
        self.assertEqual(gen.etat_auto()["bonus_gio"], 7.5)
        # Une réponse en cours, puis la pression monte : l'arène rend son bonus entre deux jetons
        sortie, vu = [], []

        def ecrire():
            for t in gen.generer(list(range(10)), 200, Echantillonnage(temperature=0), set()):
                sortie.append(t)
                vu.append(arch.bonus_gio)
        fil = threading.Thread(target=ecrire)
        fil.start()
        self.attendre(lambda: len(sortie) > 5)
        self.valeur["niveau"] = 2
        fil.join(10)
        self.assertEqual(len(sortie), 200)
        self.assertIn(0.0, vu)                                                 # rendu PENDANT la réponse
        self.assertEqual(vu[0], 7.5)
        self.assertEqual(arch.bonus_gio, 0.0)
        self.assertIn("pression", gen.etat_auto()["raison"])

    def test_sortie_du_reglage_et_serveur(self):
        from lumen_moteur.serveur import Serveur
        arch = _ArchAuto()
        gen = GenerateurLumen(arch, "auto", 4096, **SILENCE)
        self.addCleanup(gen.fermer, 1.0)
        serveur = Serveur.__new__(Serveur)
        serveur.gen, serveur._verrou = gen, threading.Lock()
        self.assertEqual(serveur.memoire(), "econome")
        r = serveur.changer_memoire("auto")
        self.assertTrue(r["applique"])
        self.assertEqual(serveur.memoire(), "auto")
        self.attendre(lambda: arch.bonus_gio > 0)
        serveur.changer_memoire("econome")                                     # réglage manuel : le bonus est rendu
        self.assertEqual((serveur.memoire(), arch.bonus_gio, gen.etat_auto()), ("econome", 0.0, None))
        with self.assertRaises(ValueError):
            serveur.changer_memoire("turbo")

    def test_sans_arene_reglable(self):
        arch = _Recopie()
        arch.memoire = "econome"
        gen = GenerateurLumen(arch, "auto", 4096, **SILENCE)
        self.assertFalse(gen.demarrer_auto())
        self.assertEqual(gen.memoire_reglee, "auto")                           # le réglage choisi reste annoncé
        self.assertIn("econome", gen.etat_auto()["raison"])


if __name__ == "__main__":
    unittest.main()
