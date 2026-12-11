# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""Contexte automatique (contexte.py) et socles du générateur (consignes gardées à part, sur le disque, budget des
instantanés en octets) : sans puce graphique ni vrai modèle, sauf la dernière classe (créneau puce, LUMEN_PARITE=mlx :
état de la miniature qwen4exp écrit puis relu au bit près)."""
from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lumen_moteur import contexte as C  # noqa: E402
from lumen_moteur.architectures import Architecture  # noqa: E402
from lumen_moteur.generateur import GenerateurLumen, octets_etat  # noqa: E402
from lumen_moteur.serveur import Echantillonnage  # noqa: E402

GIO = 1 << 30
FLASH = {"general.architecture": "qwen4exp", "qwen4exp.block_count": 48, "qwen4exp.full_attention_interval": 4,
         "qwen4exp.attention.head_count_kv": 2, "qwen4exp.attention.key_length": 256,
         "qwen4exp.attention.value_length": 256, "qwen4exp.attention.indexer.key_length": 128,
         "qwen4exp.ssm.inner_size": 6144, "qwen4exp.ssm.state_size": 128, "qwen4exp.ssm.group_count": 16,
         "qwen4exp.ssm.conv_kernel": 4, "qwen4exp.context_length": 262144}
Q27B = {"general.architecture": "qwen35", "qwen35.block_count": 65, "qwen35.nextn_predict_layers": 1,
        "qwen35.full_attention_interval": 4, "qwen35.attention.head_count_kv": 4, "qwen35.attention.key_length": 256,
        "qwen35.attention.value_length": 256, "qwen35.ssm.inner_size": 6144, "qwen35.ssm.state_size": 128,
        "qwen35.ssm.group_count": 16, "qwen35.ssm.conv_kernel": 4, "qwen35.context_length": 262144}


class TestCalcul(unittest.TestCase):
    def test_octets_par_jeton(self):
        # Flash-Next : 12 couches QSA × (K, V f16 : 2 × 2 × 256 × 2 o + clé brute 512 o + clé de bloc 128 o)
        self.assertEqual(C.octets_par_jeton(FLASH), 12 * 2688)
        # 27B : (16 couches d'attention + 1 MTP) × 4 têtes × 512 × 2 o ; q8_0 : 34/64
        self.assertEqual(C.octets_par_jeton(Q27B), 17 * 4096)
        self.assertEqual(C.octets_par_jeton(Q27B, "q8_0"), int(17 * 4096 * 34 / 64))
        with self.assertRaises(ValueError):
            C.octets_par_jeton({"general.architecture": "gemma4"})

    def test_octets_fixes(self):
        par_couche = 6144 * 128 * 4 + 3 * (6144 + 2 * 16 * 128) * 4
        self.assertEqual(C.octets_fixes(FLASH), 36 * par_couche)
        self.assertEqual(C.octets_fixes(Q27B), 48 * par_couche)

    def test_arrondir(self):
        self.assertEqual(C.arrondir(10_000, 262144), C.CONTEXTE_MIN)          # jamais moins qu'avant
        self.assertEqual(C.arrondir(90_000, 262144), 81920)
        self.assertEqual(C.arrondir(10 ** 7, 262144), 262144)
        self.assertEqual(C.arrondir(90_000, 8192), 8192)                       # modèle entraîné sur moins

    def test_choisir(self):
        commun = dict(par_jeton=32256, fixes=112 << 20, contexte_max=262144, ram_totale=32 * GIO, reserve_pool=GIO // 2)
        # econome, arène nominale de 6,5 Gio dont la moitié peut céder : 49 152 (le plafond effectif est ce que prenait
        # l'ancien moteur à 32 768 jetons, au-dessus des 12,8 Gio du mode ; LECTURE réservée aux transitoires)
        r = C.choisir(memoire="econome", empreinte=int(12.26 * GIO), elastique=int(3.25 * GIO), **commun)
        self.assertEqual(r["contexte"], 49152)
        self.assertGreater(r["plafond"], C.plafond("econome", 32 * GIO))
        # sans arène élastique ni place : l'ancien défaut
        r = C.choisir(memoire="econome", empreinte=int(12.5 * GIO), **commun)
        self.assertEqual(r["contexte"], C.CONTEXTE_MIN)
        # peu de mémoire disponible au démarrage : elle borne
        r = C.choisir(memoire="rapide", empreinte=int(19.9 * GIO), elastique=7 * GIO, disponible=2 * GIO, **commun)
        self.assertIn("disponible", r["raison"])
        self.assertLess(r["contexte"], C.choisir(memoire="rapide", empreinte=int(19.9 * GIO), elastique=7 * GIO,
                                                 **commun)["contexte"])

    def test_plafond(self):
        self.assertEqual(C.plafond("rapide", 32 * GIO), int(0.68 * 32 * GIO))
        self.assertEqual(C.plafond("rapide", 64 * GIO, limite_cablee=40 * GIO), 40 * GIO - C.MARGE_CABLEE)
        with self.assertRaises(ValueError):
            C.plafond("turbo", 32 * GIO)

    def test_reglage_pour_chaque_mode(self):
        r = C.Reglage(par_jeton=32256, fixes=112 << 20, contexte_max=262144, ram_totale=32 * GIO, limite_cablee=None,
                      reserve_pool=GIO // 2, base=int(5.76 * GIO), disponible_debut=None, empreinte_debut=int(12.26 * GIO),
                      arenes={"rapide": 14 * GIO, "econome": int(6.5 * GIO)})
        self.assertGreater(r.pour("rapide")["contexte"], r.pour("econome")["contexte"])

        class Arch:
            capacite_max = 262144
        a = Arch()
        C.appliquer(a, r, 81920)
        self.assertEqual(a.capacite_max, 81920)
        self.assertEqual(a.octets_instantanes, (112 << 20) + 81920 * 32256)


# ---------------------------------------------------------------------------------------------------------------
# Générateur : socles et budget des instantanés (faux modèle, états NumPy)

V, DEBUT = 50, 49


class Etat:
    def __init__(self, n=0, ids=(), poids=None):
        self.longueur, self.ids = n, list(ids)
        self.tableau = poids if poids is not None else np.zeros(max(1, n) * 1000, np.uint8)   # 1 000 o par jeton

    def tableaux(self):
        return [self.tableau]

    def copie(self):
        raise AssertionError("copier_etat seulement")


class Faux(Architecture):
    """Le mot suivant est (dernier + 1) % 40 ; l'état pèse 1 000 o par jeton ; exporte et importe son état."""
    chemin, contexte_max, vocabulaire, instantanes = "/faux.gguf", 32768, V, 2

    def __init__(self):
        self.lus = []                                    # jetons lus par avancer (pour savoir ce qui a été relu)

    def charger(self, gguf, F, plan=None):
        pass

    def etat_neuf(self):
        return Etat()

    def copier_etat(self, e):
        return Etat(e.longueur, e.ids, e.tableau.copy())

    def avancer(self, ids, etat, images=None, *, tous_les_logits=False):
        self.lus.extend(ids)
        etat.longueur += len(ids)
        etat.ids.extend(ids)
        etat.tableau = np.full(etat.longueur * 1000, etat.longueur % 251, np.uint8)
        z = np.full((1, V), -10.0, np.float32)
        z[0, (ids[-1] + 1) % 40] = 5.0
        return z

    def signature_etat(self):
        return "faux-1"

    def exporter_etat(self, e):
        return {"tableau": e.tableau}, {"longueur": e.longueur}

    def importer_etat(self, t, meta):
        return Etat(meta["longueur"], (), np.array(t["tableau"]))


def tout(g, ids, n=2):
    return list(g.generer(ids, n, Echantillonnage(temperature=0), {39}))


CONSIGNES = list(range(1, 30)) * 10                     # 290 jetons de consignes et d'outils


def conversation(question: int) -> list[int]:
    return CONSIGNES + [DEBUT, question, question + 1, DEBUT, 7]


class TestSocles(unittest.TestCase):
    def setUp(self):
        self.m = Faux()
        self.g = GenerateurLumen(self.m, "faux", debut_reponse=DEBUT, journal=lambda *a: None)

    def test_les_consignes_restent_apres_plusieurs_tours(self):
        """Econome (2 instantanés) : chaque requête en ajoute deux ; les consignes ne sont plus évincées."""
        tour = conversation(10)
        tout(self.g, tour)
        for i in range(3):                               # trois tours de la même conversation
            tour = tour + [8, 9, DEBUT, 11 + i, DEBUT, 7]
            tout(self.g, tour)
        self.m.lus.clear()
        tout(self.g, conversation(20), n=1)              # une NOUVELLE conversation (1 jeton : rien de plus lu)
        self.assertEqual(self.g.reutilises, len(CONSIGNES))
        self.assertEqual(len(self.m.lus), len(conversation(20)) - len(CONSIGNES))

    def test_budget_en_octets(self):
        self.m.octets_instantanes = 1_500_000             # ≈ 1 500 jetons d'instantanés au plus
        self.g.max_instantanes = 4
        long = CONSIGNES + [DEBUT] + list(range(1, 30)) * 40 + [DEBUT, 7]     # ≈ 1 450 jetons
        tout(self.g, long)
        tout(self.g, long[:-2] + [5, 6, DEBUT, 7])
        self.assertEqual(len(self.g._instantanes), 1)    # les deux ne tiennent pas ensemble : le plus récent reste
        self.assertLessEqual(sum(octets_etat(e) for e, _ in self.g._instantanes), 1_500_000)
        self.assertEqual([e.longueur for e in self.g._socles], [len(CONSIGNES)])    # le socle, à part

    def test_premier_message_trop_long_n_est_pas_un_socle(self):
        from lumen_moteur import generateur
        long = list(range(1, 30)) * (generateur.SOCLE_MAX // 29 + 2) + [DEBUT, 7]
        tout(self.g, long)
        self.assertEqual(self.g._socles, [])
        self.assertEqual(len(self.g._instantanes), 1)

    def test_socle_sur_le_disque(self):
        with tempfile.TemporaryDirectory() as d:
            g = GenerateurLumen(self.m, "faux", debut_reponse=DEBUT, journal=lambda *a: None, dossier_instantanes=d)
            with tempfile.NamedTemporaryFile(suffix=".gguf") as f:
                self.m.chemin = g.chemin_modele = f.name
                tout(g, conversation(10))
                g.fermer()                               # l'écriture (au calme, en fond) finie à l'arrêt
                fichiers = list(Path(d).glob("socle-*.etat"))
                self.assertEqual(len(fichiers), 1)
                # un autre démarrage : nouveau générateur, rien en mémoire, le socle relu sur le disque
                neuf = GenerateurLumen(self.m, "faux", debut_reponse=DEBUT, journal=lambda *a: None,
                                       dossier_instantanes=d)
                self.m.lus.clear()
                self.assertEqual(tout(neuf, conversation(20)), tout(GenerateurLumen(Faux(), "x", debut_reponse=DEBUT,
                                                                                   journal=lambda *a: None),
                                                                    conversation(20)))
                self.assertEqual(neuf.reutilises, len(CONSIGNES))
                self.assertNotIn(1, self.m.lus)          # les consignes n'ont pas été relues
                # autres consignes : pas de socle à relire
                autre = GenerateurLumen(self.m, "faux", debut_reponse=DEBUT, journal=lambda *a: None,
                                        dossier_instantanes=d)
                tout(autre, [3] + conversation(20))
                self.assertEqual(autre.reutilises, 0)
                # fichier d'un autre modèle (signature différente) : ignoré
                self.m.signature_etat = lambda: "faux-2"
                encore = GenerateurLumen(self.m, "faux", debut_reponse=DEBUT, journal=lambda *a: None,
                                         dossier_instantanes=d, cache={"preparer": 0})
                tout(encore, conversation(30))
                self.assertEqual(encore.reutilises, 0)
                for x in (g, neuf, autre, encore):
                    x.fermer()

    def test_sans_dossier_rien_sur_le_disque(self):
        tout(self.g, conversation(10))
        self.assertIsNone(self.g._ecrivain)
        self.assertIsNone(self.g.etat_cache_disque())


AVEC_MLX = importlib.util.find_spec("mlx") is not None
CRENEAU = "mlx" in [n.strip() for n in os.environ.get("LUMEN_PARITE", "").split(",")]


@unittest.skipUnless(AVEC_MLX and CRENEAU, "créneau puce seulement (LUMEN_PARITE=…,mlx)")
class TestEtatQwen4ExpSurDisque(unittest.TestCase):
    """modele.Modele (MLX) sur la miniature qwen4exp : un état exporté puis importé donne EXACTEMENT les mêmes logits
    ensuite que l'état d'origine, au-delà du budget de l'indexeur compris (clés de blocs calculées après l'import)."""

    def test_au_bit_pres(self):
        import fabrique
        import mlx.core as mx
        from lumen_moteur.blocs import qsa
        from lumen_moteur.gguf import ouvrir
        from lumen_moteur.modele import Modele
        d = tempfile.TemporaryDirectory(prefix="lumen-socle-", ignore_cleanup_errors=True)
        g = ouvrir(fabrique.fabriquer("qwen4exp", "F16", d.name))
        m = Modele(str(g.fichiers[0]), gguf=ouvrir(g.fichiers[0]), budget_experts_gio=0.5)
        ancien = qsa.BLOCS_MAX
        try:
            m.charger(lambda *x: None, False)
            qsa.BLOCS_MAX = 4                              # l'indexeur sert dès 17 jetons
            ids = np.random.default_rng(0).integers(10, 200, 45).tolist()
            e = m.etat_neuf()
            m.avancer(ids[:30], e)
            tableaux, meta = m.exporter_etat(e)
            relu = m.importer_etat(tableaux, meta)
            relu.ids = list(e.ids)
            a = np.array(m.avancer(ids[30:], e, tous_les_logits=True))
            b = np.array(m.avancer(ids[30:], relu, tous_les_logits=True))
            np.testing.assert_array_equal(a, b)
            for t in (5, 6, 7):
                np.testing.assert_array_equal(np.array(m.avancer([t], e)), np.array(m.avancer([t], relu)))
            # Par le fichier du cache sur le disque (cache_disque.py) : tableaux MLX convertis un par un, comme le
            # fil d'écriture du générateur, relus, importés : mêmes logits que l'état d'origine
            from lumen_moteur.cache_disque import CacheDisque
            c = CacheDisque(Path(d.name) / "etats", journal=lambda *x: None)
            t, meta = m.exporter_etat(e, numpy=False)
            self.assertTrue(all(isinstance(v, mx.array) for v in t.values()))
            entree = c.ecrire("conversation", "s", "m", e.ids, t, meta, materialiser=lambda v: np.array(v))
            lus, meta2 = c.lire(CacheDisque(Path(d.name) / "etats").entrees()[0])
            disque = m.importer_etat(lus, meta2)
            disque.ids = list(e.ids)
            self.assertEqual(entree.longueur, len(e.ids))
            for t2 in (8, 9):
                np.testing.assert_array_equal(np.array(m.avancer([t2], e)), np.array(m.avancer([t2], disque)))
        finally:
            qsa.BLOCS_MAX = ancien
            m.experts.fermer()
            m.gguf.fermer()
            mx.clear_cache()
            fabrique.ranger(d, g)


if __name__ == "__main__":
    unittest.main()
