# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""Cache des états sur le disque (cache_disque.py) et ce que le générateur en fait (generateur.py, branche
opti-cache) : conversations reprises après un redémarrage, écriture au calme et à l'arrêt, socles intermédiaires
(« lumen_socle »), instantané repris gardé (correction du code en econome), fin de réponse reprise, socles périmés
préparés en fond au démarrage (une vraie requête passe devant). Faux modèle à états NumPy : aucun calcul MLX."""
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np

from lumen_moteur import cache_disque as CD
from lumen_moteur import generateur as G
from lumen_moteur.architectures import Architecture, LectureInterrompue
from lumen_moteur.generateur import GenerateurLumen, _signature_sources
from lumen_moteur.serveur import Echantillonnage

V, DEBUT, ARRET = 50, 49, 39


class E:
    """État : a (float32, dépend de tous les jetons lus, dans l'ordre) et b (float16, une ligne par jeton : un cache KV)."""

    def __init__(self, n=0, ids=(), a=None, b=None):
        self.longueur, self.ids = n, list(ids)
        self.a = np.zeros(8, np.float32) if a is None else a
        self.b = np.zeros((0, 4), np.float16) if b is None else b

    def tableaux(self):
        return [self.a, self.b]


class Arch(Architecture):
    """Le mot suivant dépend de tout l'état ; 4 « couches » par appel d'avancer, interruptibles entre elles."""
    chemin, contexte_max, vocabulaire, instantanes = "/faux.gguf", 1 << 20, V, 2

    def __init__(self, lenteur: float = 0.0):
        self.lus, self.interrompre, self.lenteur = [], None, lenteur

    def charger(self, gguf, F, plan=None):
        pass

    def etat_neuf(self):
        return E()

    def copier_etat(self, e):
        return E(e.longueur, e.ids, e.a.copy(), e.b.copy())

    def regler_interruption(self, f):
        self.interrompre = f
        return True

    def avancer(self, ids, etat, images=None, *, tous_les_logits=False):
        nouveau = E(etat.longueur, etat.ids, etat.a.copy(), etat.b.copy())
        for couche in range(4):
            if couche and self.interrompre is not None and self.interrompre():
                raise LectureInterrompue("cède")
            time.sleep(self.lenteur)
        for i in ids:
            nouveau.a = (nouveau.a * np.float32(0.75) + np.float32(i % 7) * np.arange(1, 9, dtype=np.float32)) \
                .astype(np.float32)
            nouveau.b = np.concatenate([nouveau.b, (nouveau.a[:4] / 16).astype(np.float16)[None]], axis=0)
        self.lus.extend(ids)
        etat.a, etat.b = nouveau.a, nouveau.b
        etat.longueur += len(ids)
        etat.ids.extend(ids)
        z = np.full((1, V), -10.0, np.float32)
        z[0, int(abs(float(etat.a.sum()) * 1000)) % 41] = 5.0       # 0 à 40 : 39 (l'arrêt) finit par venir
        return z

    def signature_etat(self):
        return "arch-1"

    def exporter_etat(self, e, numpy=True):
        return {"a": e.a, "b": e.b}, {"longueur": e.longueur}

    def importer_etat(self, t, meta):
        return E(meta["longueur"], (), np.array(t["a"]), np.array(t["b"]))


ECH = Echantillonnage(temperature=0)
CONSIGNES = list(range(1, 30)) * 10                      # 290 jetons de consignes et d'outils


def tout(g, ids, n=40, **kw):
    return list(g.generer(ids, n, ECH, {ARRET}, **kw))


def tour(question: int, longueur: int = 300) -> list[int]:
    """Un long échange après les consignes : message, réponse, message, puis le début de la réponse."""
    corps = [(question + 3 * i) % 30 + 1 for i in range(longueur)]
    return CONSIGNES + [DEBUT, question, *corps, DEBUT, *range(5, 25), DEBUT, 8]


class Dossier(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory(prefix="lumen-cache-")
        self.f = tempfile.NamedTemporaryFile(suffix=".gguf")
        self.ancien = G.DELAI_ECRITURE, G.DELAI_PREPARATION, G.ECART_DISQUE
        G.DELAI_ECRITURE, G.DELAI_PREPARATION, G.ECART_DISQUE = 0.05, 0.05, 64
        self.journal = []
        self.generateurs = []

    def tearDown(self):
        for g in self.generateurs:                       # plus aucune écriture en fond dans le dossier
            g.fermer(delai=2)
        G.DELAI_ECRITURE, G.DELAI_PREPARATION, G.ECART_DISQUE = self.ancien
        self.f.close()
        self.d.cleanup()

    def gen(self, arch=None, sel="", **cache):
        arch = arch or Arch()
        arch.chemin = self.f.name
        g = GenerateurLumen(arch, "faux", debut_reponse=DEBUT, journal=self.journal.append,
                            dossier_instantanes=self.d.name, cache={"sel": sel, **cache})
        self.generateurs.append(g)
        return g

    def fichiers(self, genre="*"):
        return sorted(Path(self.d.name).glob(f"{genre}-*.etat"))


# ---------------------------------------------------------------------------------------------------------------------
# Le format et la place

class TestFormat(unittest.TestCase):
    def test_aller_retour_exact_et_fichier_tronque(self):
        with tempfile.TemporaryDirectory() as d:
            c = CD.CacheDisque(d, journal=lambda *a: None)
            rng = np.random.default_rng(1)
            t = {"k": rng.standard_normal((1, 2, 37, 16)).astype(np.float16),
                 "s": rng.standard_normal((3, 5)).astype(np.float32), "vide": np.zeros((0, 4), np.float16)}
            e = c.ecrire("conversation", "sig", "mod", [3, 4, 5], t, {"longueur": 3})
            self.assertIsNotNone(e)
            self.assertEqual(e.longueur, 3)
            neuf = CD.CacheDisque(d, journal=lambda *a: None)           # un autre démarrage : l'index relu
            (x,) = neuf.entrees("sig")
            lu, meta = neuf.lire(x)
            self.assertEqual(meta, {"longueur": 3})
            for k in t:
                np.testing.assert_array_equal(lu[k], t[k])
                self.assertEqual(lu[k].dtype, t[k].dtype)
            self.assertEqual(neuf.meilleure([3, 4, 5, 6], "sig").fichier, x.fichier)
            self.assertIsNone(neuf.meilleure([3, 4, 5], "sig"))          # au moins un jeton à lire
            self.assertIsNone(neuf.meilleure([3, 4, 5, 6], "autre"))     # autre signature : jamais relu
            # Fichier tronqué (arrêt brutal) et temporaire d'une écriture interrompue : effacés au démarrage
            with open(x.fichier, "r+b") as f:
                f.truncate(x.octets - 100)
            (Path(d) / ".conversation-x.etat.tmp").write_bytes(b"debut")
            encore = CD.CacheDisque(d, journal=lambda *a: None)
            self.assertEqual(encore.entrees(), [])
            self.assertEqual(list(Path(d).iterdir()), [])

    def test_place_bornee_lru(self):
        with tempfile.TemporaryDirectory() as d:
            un = np.zeros(4096, np.float32)                               # ≈ 16 Kio, plus l'en-tête
            c = CD.CacheDisque(d, {"socle": (2, 1 << 30), "conversation": (8, 120_000)}, journal=lambda *a: None)
            for i in range(3):
                c.ecrire("socle", "s", "m", [i, 1], {"x": un}, {})
                time.sleep(0.02)
            self.assertEqual(sorted(e.ids[0] for e in c.entrees(genre="socle")), [1, 2])   # le plus ancien parti
            c.lire(c.entrees(genre="socle")[-1])                          # relu : redevient le plus récent
            time.sleep(0.02)
            c.ecrire("socle", "s", "m", [3, 1], {"x": un}, {})
            self.assertEqual(sorted(e.ids[0] for e in c.entrees(genre="socle")), [1, 3])
            for i in range(4):                                            # octets : ≈ 3 fichiers de 40 Kio au plus
                c.ecrire("conversation", "s", "m", [10 + i, 1], {"x": un, "y": un}, {})
                time.sleep(0.02)
            self.assertLessEqual(c.octets("conversation"), 120_000)
            self.assertEqual(c.entrees(genre="conversation")[0].ids[0], 13)
            # Un état plus gros que toute la place de son genre n'est pas écrit
            self.assertIsNone(c.ecrire("conversation", "s", "m", [99, 1], {"x": np.zeros(40_000, np.float32)}, {}))

    def test_remplacement_et_jalons(self):
        with tempfile.TemporaryDirectory() as d:
            c = CD.CacheDisque(d, journal=lambda *a: None, espacement=100, jalons=1)
            ids = list(range(1000))
            for n in (50, 120, 160, 300):
                c.ecrire("conversation", "s", "m", ids[:n], {"x": np.zeros(4, np.float32)}, {})
            # tranches de 100 : 50 (tranche 0) et 160 (tranche 1, plus long que 120) ; un seul jalon : le plus proche
            self.assertEqual(sorted(e.longueur for e in c.entrees()), [160, 300])
            c.ecrire("conversation", "s", "m", [7] + ids[:400], {"x": np.zeros(4, np.float32)}, {})   # une autre
            self.assertEqual(sorted(e.longueur for e in c.entrees()), [160, 300, 401])
            # Écrits tour après tour, 30 jetons d'écart : un jalon par tranche de 100
            c2 = CD.CacheDisque(Path(d) / "b", journal=lambda *a: None, espacement=100, jalons=3)
            for n in range(30, 601, 30):
                c2.ecrire("conversation", "s", "m", ids[:n], {"x": np.zeros(4, np.float32)}, {})
            self.assertEqual(sorted(e.longueur for e in c2.entrees()), [390, 480, 570, 600])

    def test_pause_puis_abandon(self):
        with tempfile.TemporaryDirectory() as d:
            c = CD.CacheDisque(d, journal=lambda *a: None)
            appels = []

            def attendre():
                appels.append(1)
                if len(appels) == 2:
                    raise CD.Abandon()

            with self.assertRaises(CD.Abandon):
                c.ecrire("conversation", "s", "m", [1, 2], {"a": np.ones(10, np.float32), "b": np.ones(5, np.float16)},
                         {}, attendre=attendre)
            self.assertEqual(list(Path(d).iterdir()), [])                 # ni fichier ni temporaire


# ---------------------------------------------------------------------------------------------------------------------
# Le générateur

class TestConversationsSurLeDisque(Dossier):
    def test_reprise_apres_redemarrage_memes_jetons(self):
        r1 = tour(10)
        suite = r1 + [9, 9, DEBUT, 11, 12, DEBUT, 13]
        # Référence : le même moteur, sans arrêt (reprise en mémoire)
        ref = GenerateurLumen(Arch(), "x", debut_reponse=DEBUT, journal=lambda *a: None)
        tout(ref, r1)
        attendu = tout(ref, suite)
        self.assertEqual(ref.reutilises, len(r1) - 2)    # juste avant la dernière frontière
        g = self.gen()
        tout(g, r1)
        g.fermer()                                       # arrêt : l'état en attente est écrit
        self.assertEqual(len(self.fichiers("conversation")), 1)
        self.assertEqual(len(self.fichiers("socle")), 1)
        neuf = self.gen()
        neuf.modele.lus.clear()
        self.assertEqual(tout(neuf, suite), attendu)     # mêmes jetons qu'une reprise en mémoire
        self.assertEqual(neuf.reutilises, len(r1) - 2)
        self.assertEqual(neuf.modele.lus[: len(suite) - len(r1) + 2], suite[len(r1) - 2 :])
        self.assertTrue(any("conversation relue sur le disque" in l for l in self.journal))

    def test_ecrit_au_calme_sans_arret(self):
        g = self.gen()
        tout(g, tour(10))
        for _ in range(100):
            if len(self.fichiers()) == 2:
                break
            time.sleep(0.05)
        self.assertEqual(len(self.fichiers()), 2)        # socle et conversation, sans attendre l'arrêt
        # Le tour suivant de la même conversation remplace son état (pas de jalon à moins de 2 048 jetons)
        tout(g, tour(10) + [9, 9, DEBUT, 11, 12, DEBUT, 13])
        g.fermer()
        self.assertEqual(len(self.fichiers("conversation")), 1)

    def test_pas_d_ecriture_pendant_une_generation(self):
        g = self.gen()
        with g._cond:
            g._en_generation = True
        self.assertFalse(g._calme())
        with g._cond:
            g._en_generation = False
            g._fin_generation = time.monotonic()
        self.assertFalse(g._calme())                     # pas encore DELAI_ECRITURE de calme
        time.sleep(G.DELAI_ECRITURE + 0.01)
        self.assertTrue(g._calme())

    def test_arret_abandonne_si_le_calcul_ne_se_libere_pas(self):
        g = self.gen()
        tout(g, tour(10))
        pris = threading.Event()
        lacher = threading.Event()

        def occuper():                                   # une génération qui ne finit pas
            with g._calcul:
                pris.set()
                lacher.wait(5)

        th = threading.Thread(target=occuper)
        with g._cond:
            g._en_generation = True                      # (le fil d'écriture attend le calme)
        th.start()
        pris.wait(2)
        t0 = time.monotonic()
        r = g.fermer(delai=0.3)
        self.assertLess(time.monotonic() - t0, 2.0)
        self.assertEqual(r["ecrits"], 0)
        lacher.set()
        th.join()
        self.assertEqual([p for p in Path(self.d.name).iterdir() if p.name.endswith(".tmp")], [])

    def test_autre_signature_ignoree(self):
        g = self.gen(sel="a")
        tout(g, tour(10))
        g.fermer()
        autre = self.gen(sel="b", preparer=0)
        tout(autre, tour(10) + [9, DEBUT, 1])
        self.assertEqual(autre.reutilises, 0)


class TestSoclesEtInstantanes(Dossier):
    def test_socle_intermediaire(self):
        g = GenerateurLumen(Arch(), "x", debut_reponse=DEBUT, journal=lambda *a: None)
        stable = 250                                      # la mémoire de l'utilisateur commence là
        r = CONSIGNES[:stable] + [1, 2, 3] + CONSIGNES[stable:] + [DEBUT, 7, DEBUT, 8]
        tout(g, r, socle=stable)
        self.assertIn(stable, [e.longueur for e in g._socles])
        # Un souvenir de plus : tout ce qui précède la mémoire est repris
        apres = CONSIGNES[:stable] + [1, 2, 3, 4] + CONSIGNES[stable:] + [DEBUT, 9, DEBUT, 8]
        g.modele.lus.clear()
        tout(g, apres, socle=stable)
        self.assertEqual(g.reutilises, stable)
        # Hors bornes : ignoré
        tout(g, r, socle=10)
        tout(g, r, socle=len(r) + 5)

    def test_correction_en_econome_garde_l_instantane_repris(self):
        g = GenerateurLumen(Arch(), "x", debut_reponse=DEBUT, journal=lambda *a: None)
        self.assertEqual(g.max_instantanes, 2)
        r1 = tour(10)                                     # … début de la réponse (le code fautif)
        tout(g, r1)
        note = list(range(1, 25))                         # note de correction, message suivant : > MESSAGE_VIDE
        correction = r1 + [21, 22, 23, DEBUT, *note, DEBUT, 8]            # réponse fautive, note, début de réponse
        tout(g, correction)
        apres = r1 + [21, 26, 23, DEBUT, *note[::-1], DEBUT, 8]           # réponse corrigée, message suivant
        tout(g, apres)
        self.assertEqual(g.reutilises, len(r1) - 2)       # le début de la réponse corrigée, pas les consignes

    def test_fin_de_reponse_reprise(self):
        g = GenerateurLumen(Arch(), "x", debut_reponse=DEBUT, journal=self.journal.append)
        r1 = tour(10)
        sortie = tout(g, r1, n=200)
        self.assertEqual(sortie[-1], ARRET)               # fin normale
        self.assertIsNotNone(g._fin)
        suite = r1 + sortie + [DEBUT, *range(1, 25), DEBUT, 8]   # le rendu redonne la réponse jeton pour jeton
        g.modele.lus.clear()
        tout(g, suite)
        self.assertEqual(g.reutilises, len(r1) + len(sortie) - 1)          # le jeton d'arrêt n'était pas lu
        self.assertTrue(any("fin de la réponse précédente" in l for l in self.journal))
        # Rendu différent : la fin est libérée, la reprise se fait au dernier instantané
        tout(g, suite[:len(r1) + 2] + [0, DEBUT, 8])
        self.assertEqual(g.reutilises, len(r1) - 2)
        # Réponse coupée (max_tokens) : pas de fin gardée
        tout(g, tour(11), n=1)
        self.assertIsNone(g._fin)


class TestPreparation(Dossier):
    def socle_perime(self):
        g = self.gen(sel="ancien")
        tout(g, tour(10))
        g.fermer()
        self.assertEqual(len(self.fichiers("socle")), 1)

    def test_socle_perime_prepare_en_fond(self):
        self.socle_perime()
        g = self.gen(sel="nouveau")
        self.assertEqual(g.preparer_socles(), 1)
        self.assertTrue(any("socle préparé en fond" in l for l in self.journal))
        g.fermer()
        (f,) = self.fichiers("socle")
        self.assertEqual(CD.lire_entete(f).signature, g._signature)      # le périmé est remplacé
        neuf = self.gen(sel="nouveau")
        neuf.modele.lus.clear()
        tout(neuf, tour(20))
        self.assertEqual(neuf.reutilises, len(CONSIGNES))
        self.assertEqual(neuf.modele.lus[: len(tour(20)) - len(CONSIGNES)], tour(20)[len(CONSIGNES):])

    def test_une_requete_passe_devant(self):
        self.socle_perime()
        g = self.gen(Arch(lenteur=0.05), sel="nouveau")
        fil = threading.Thread(target=g.preparer_socles)
        fil.start()
        for _ in range(200):
            if g._preparation is not None:
                break
            time.sleep(0.01)
        self.assertIsNotNone(g._preparation)
        t0 = time.monotonic()
        tout(g, [3] + CONSIGNES + [DEBUT, 7], n=1)        # autres consignes : la lecture de fond cède
        self.assertLess(time.monotonic() - t0, 1.0)
        fil.join(10)
        self.assertTrue(any("passe devant" in l for l in self.journal))
        self.assertTrue(any("socle préparé en fond" in l for l in self.journal))   # reprise une fois au calme

    def test_une_requete_attend_son_socle(self):
        self.socle_perime()
        g = self.gen(Arch(lenteur=0.05), sel="nouveau")
        fil = threading.Thread(target=g.preparer_socles)
        fil.start()
        for _ in range(200):
            if g._preparation is not None:
                break
            time.sleep(0.01)
        tout(g, tour(30), n=1)                             # mêmes consignes : elle attend le socle
        fil.join(10)
        self.assertEqual(g.reutilises, len(CONSIGNES))
        self.assertFalse(any("passe devant" in l for l in self.journal))


class TestSignature(unittest.TestCase):
    def test_modules_de_service_exclus(self):
        with tempfile.TemporaryDirectory() as d:
            for nom in ("modele.py", "serveur.py", "generateur.py"):
                (Path(d) / nom).write_text("x = 1\n")
            (Path(d) / "outils_appel").mkdir()
            (Path(d) / "outils_appel" / "qwen35.py").write_text("y = 1\n")
            avant = _signature_sources(Path(d))
            (Path(d) / "serveur.py").write_text("x = 2\n")
            (Path(d) / "outils_appel" / "qwen35.py").write_text("y = 2\n")
            self.assertEqual(_signature_sources(Path(d)), avant)          # le service ne change pas les états
            (Path(d) / "modele.py").write_text("x = 2\n")
            self.assertNotEqual(_signature_sources(Path(d)), avant)       # le calcul, si


class TestEnveloppe(unittest.TestCase):
    def test_qwen4exp_transmet_numpy(self):
        """L'écrivain demande les tableaux MLX tels quels (numpy=False) : sans l'option, l'enveloppe faisait copier
        tout l'état en NumPy d'un coup (0,3 à 0,6 Go), et la requête suivante perdait ≈ 1,3 s."""
        import inspect
        from lumen_moteur.architectures.qwen4exp import Qwen4Exp
        self.assertIn("numpy", inspect.signature(Qwen4Exp.exporter_etat).parameters)


class TestReglages(unittest.TestCase):
    def test_variables(self):
        from lumen_moteur.__main__ import reglages_cache
        r = reglages_cache({"LUMEN_CACHE_CONVERSATIONS": "3", "LUMEN_CACHE_GIO": "1,5", "LUMEN_CACHE_PREPARER": "0",
                            "LUMEN_CACHE_SOCLES": "x"})
        self.assertEqual(r, {"conversations": 3, "octets": int(1.5 * 2**30), "preparer": 0})
        self.assertEqual(reglages_cache({}), {})


if __name__ == "__main__":
    unittest.main()
