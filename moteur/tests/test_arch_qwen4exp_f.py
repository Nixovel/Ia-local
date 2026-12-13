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
  - choix des échanges de l'arène adaptative (sans carte : une ExpertsCarte factice) ;
  - experts directs (experts_directs.py : trois experts sur la carte, les autres en RAM épinglée qu'elle lit elle-même) :
    les logits de ggml-cpu, y compris quand l'arène échange ses experts à chaque jeton et quand le prompt passe par le
    relais ; de même quand une partie des experts reste sur le SSD (experts_etages.py), y compris après une erreur de
    lecture ; opérations fusionnées de la carte (F.noyau, F.somme_ponderee, F.poids_joints) = leurs versions génériques.
"""
from __future__ import annotations

import ctypes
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

# Les experts partagés avec le processeur (ExpertsCarte, ExpertsRam), même quand la carte pourrait lire la RAM épinglée
PARTAGES = {"LUMEN_GGML_EXPERTS_DIRECTS": "0"}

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
        with mock.patch.dict(os.environ, {"LUMEN_GGML_EXPERTS_CARTE": "0.004", **PARTAGES}):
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
        with mock.patch.dict(os.environ, {"LUMEN_GGML_EXPERTS_CARTE": "0.004", **PARTAGES}):   # une partie des experts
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
        with mock.patch.dict(os.environ, {"LUMEN_GGML_EXPERTS_CARTE": "0.1", **PARTAGES}):
            carte = self.ouvrir("ggml-cuda", morceau=8)
        self.assertIsNotNone(carte.experts.relais)
        with mock.patch.object(qwen4exp_f, "SEUIL_COUCHE", 4), mock.patch.object(qwen4exp_f, "SEUIL_RELAIS", 4):
            gpu = self.suite(carte, prompt)
        cpu = self.suite(self.ouvrir("ggml-cpu"), prompt)
        for i in range(len(cpu)):
            self.assertGreater(_cosinus(gpu[i], cpu[i]), 0.999, i)
            self.assertEqual(int(np.argmax(gpu[i])), int(np.argmax(cpu[i])), i)

    def directs(self, **reglages):
        """La carte avec trois experts sur huit dans sa mémoire (et le relais d'une couche, quatre experts)."""
        with mock.patch.dict(os.environ, {"LUMEN_GGML_EXPERTS_CARTE": "0.028"}):
            carte = self.ouvrir("ggml-cuda", **reglages)
        self.assertTrue(carte.directs)
        self.assertEqual(int(carte.experts.sur_carte().sum()), 3)
        return carte

    def comparer_au_processeur(self, gpu, prompt=PROMPT, n=6):
        cpu = self.suite(self.ouvrir("ggml-cpu"), prompt, n=n)
        for i in range(len(cpu)):
            self.assertGreater(_cosinus(gpu[i], cpu[i]), 0.999, i)
            self.assertEqual(int(np.argmax(gpu[i])), int(np.argmax(cpu[i])), i)

    @unittest.skipUnless("ggml-cuda" in os.environ.get("LUMEN_PARITE", ""), "carte : LUMEN_PARITE=…,ggml-cuda")
    def test_directs(self):
        carte = self.directs()
        self.comparer_au_processeur(self.suite(carte, n=6))
        ordinaire = self.directs(rejouer=False)
        self.comparer_au_processeur(self.suite(ordinaire, n=6))

    @unittest.skipUnless("ggml-cuda" in os.environ.get("LUMEN_PARITE", ""), "carte : LUMEN_PARITE=…,ggml-cuda")
    def test_directs_echanges(self):
        """Des experts changent de côté à CHAQUE jeton : chacun reste rangé une seule fois, et les logits ne bougent
        pas."""
        from lumen_moteur.architectures import qwen4exp_f
        carte = self.directs()
        attendu = self.suite(carte, n=6)
        with mock.patch.object(qwen4exp_f, "PERIODE_ADAPTATION", 1), mock.patch.object(qwen4exp_f, "SEUIL_DIRECTS",
                                                                                      -1.0):
            gpu = self.suite(carte, n=6)
        self.assertGreater(carte.experts.echanges, 0)
        for c in carte.experts.classes:
            self.assertEqual(len({*c.place.tolist(), c.libre}), c.total + 1, "deux experts à la même place")
            np.testing.assert_array_equal(c.place[c.occupants], np.arange(c.n_carte))
        np.testing.assert_allclose(gpu, attendu, atol=1e-3)
        self.comparer_au_processeur(gpu)

    @unittest.skipUnless("ggml-cuda" in os.environ.get("LUMEN_PARITE", ""), "carte : LUMEN_PARITE=…,ggml-cuda")
    def test_directs_relais(self):
        from lumen_moteur.architectures import qwen4exp_f
        prompt = (PROMPT * 3)[:30]
        carte = self.directs(morceau=8)
        with mock.patch.object(qwen4exp_f, "SEUIL_RELAIS_DIRECTS", 4), \
                mock.patch.object(carte.experts, "charger_relais", wraps=carte.experts.charger_relais) as relais:
            gpu = self.suite(carte, prompt, n=6)
        self.assertEqual(relais.call_count, 2, "une fois par couche")
        self.comparer_au_processeur(gpu, prompt)

    @unittest.skipUnless("ggml-cuda" in os.environ.get("LUMEN_PARITE", ""), "carte : LUMEN_PARITE=…,ggml-cuda")
    def test_directs_sans_ram(self):
        """Pas assez de RAM pour la RAM épinglée : les experts sont partagés avec le processeur, comme avant."""
        from lumen_moteur.architectures import qwen4exp_f
        with mock.patch.object(qwen4exp_f, "MARGE_DIRECTS", 1e6), \
                mock.patch.object(qwen4exp_f, "MARGE_ETAGES", 1e6), \
                mock.patch.dict(os.environ, {"LUMEN_GGML_EXPERTS_CARTE": "0.028"}):
            carte = self.ouvrir("ggml-cuda")
        self.assertFalse(carte.directs)
        self.comparer_au_processeur(self.suite(carte, n=6))

    @unittest.skipUnless("ggml-cuda" in os.environ.get("LUMEN_PARITE", ""), "carte : LUMEN_PARITE=…,ggml-cuda")
    def test_directs_ram_refusee(self):
        """Le système refuse la RAM épinglée une fois (un autre programme de la carte la tient) : nouvel essai ; s'il la
        refuse toujours, les experts sont partagés avec le processeur."""
        from lumen_moteur.architectures import qwen4exp_f
        from lumen_moteur.calcul.ggml.calcul import CalculGgml
        vrai = CalculGgml._arene_epinglee
        for refus, directs in ((1, True), (99, False)):
            reste = [refus]

            def epingler(F, octets):
                reste[0] -= 1
                if reste[0] >= 0:
                    raise MemoryError("RAM épinglée : refus simulé")
                return vrai(F, octets)

            with mock.patch.object(CalculGgml, "_arene_epinglee", epingler), \
                    mock.patch.object(qwen4exp_f, "PAUSE_DIRECTS", 0.0), \
                    mock.patch.dict(os.environ, {"LUMEN_GGML_EXPERTS_CARTE": "0.028"}):
                carte = self.ouvrir("ggml-cuda")
            self.assertIs(carte.directs, directs, f"{refus} refus")
            self.comparer_au_processeur(self.suite(carte, n=3), n=3)

    @unittest.skipUnless("ggml-cuda" in os.environ.get("LUMEN_PARITE", ""), "carte : LUMEN_PARITE=…,ggml-cuda")
    def test_directs_changer_memoire(self):
        """La RAM épinglée ne change pas à chaud : « applique » false, Lumen redémarre le moteur."""
        carte = self.directs()
        self.assertNotIn("applique", carte.changer_memoire("rapide"))
        self.assertIs(carte.changer_memoire("econome")["applique"], False)

    def etages(self, places=1, **reglages):
        """Trois étages : trois experts sur huit sur la carte, deux (2 k × places / 2) en RAM épinglée, trois sur le SSD."""
        from lumen_moteur.architectures import experts_etages, qwen4exp_f
        vrai = experts_etages.ExpertsEtages._repartir_ram

        def au_minimum(ex, budget):
            vrai(ex, 0)
            ex.suffisant = True

        with mock.patch.object(qwen4exp_f, "MARGE_DIRECTS", 1e6), mock.patch.object(qwen4exp_f, "MIN_ETAGES", 0.0), \
                mock.patch.object(experts_etages, "PLACES_MIN", places), \
                mock.patch.object(experts_etages.ExpertsEtages, "_repartir_ram", au_minimum), \
                mock.patch.dict(os.environ, {"LUMEN_GGML_EXPERTS_CARTE": "0.028"}):
            carte = self.ouvrir("ggml-cuda", **reglages)
        self.assertTrue(carte.directs and carte.etages)
        self.verifier_etages(carte.experts)
        self.assertEqual(sum(int((c.place == experts_etages.ABSENT).sum()) for c in carte.experts.classes), 5 - 2 * places)
        return carte

    def verifier_etages(self, ex):
        """Chaque expert est à une place au plus, et ses octets sont ceux du fichier."""
        from lumen_moteur.architectures.experts_etages import ABSENT
        for c in ex.classes:
            presents = np.flatnonzero(c.place != ABSENT)
            self.assertEqual(len(set(c.place[presents].tolist())), len(presents), "deux experts à la même place")
            np.testing.assert_array_equal(c.place[c.occupants], np.arange(c.n_carte))
            self.assertEqual(int(c.ram[c.libre]), -1)
            for i, x in enumerate(c.ram):
                if x >= 0:
                    self.assertEqual((int(c.place[x]), int(c.case[x])), (int(c.places[i]), i))
            for x in presents:
                l, e = c.couches[x // ex.nombre], int(x % ex.nombre)
                for mat, (_, _, d) in zip(ex.matrices[l], c.matrices):
                    if c.sur[x]:
                        lu = c.arene.stockage.lire(int(c.place[x]) * c.pas + d, mat.octets)
                    else:
                        lu = np.ctypeslib.as_array((ctypes.c_uint8 * mat.octets).from_address(c.adresse(c.place[x]) + d))
                    ref = np.empty(mat.octets, np.uint8)
                    ex._lecteur(mat).lire(mat.debut + e * mat.octets, mat.octets, ref)
                    np.testing.assert_array_equal(lu, ref)

    @unittest.skipUnless("ggml-cuda" in os.environ.get("LUMEN_PARITE", ""), "carte : LUMEN_PARITE=…,ggml-cuda")
    def test_etages(self):
        """Des experts viennent du SSD au milieu du jeton (une seule place de RAM par expert demandé, ou deux) : mêmes
        logits que le processeur."""
        for places in (1, 2):
            carte = self.etages(places)
            gpu = self.suite(carte, n=12)
            self.verifier_etages(carte.experts)
            self.assertGreater(carte.experts.lus, 0)
            self.comparer_au_processeur(gpu, n=12)
        ordinaire = self.etages(rejouer=False)
        self.comparer_au_processeur(self.suite(ordinaire, n=6))

    @unittest.skipUnless("ggml-cuda" in os.environ.get("LUMEN_PARITE", ""), "carte : LUMEN_PARITE=…,ggml-cuda")
    def test_bourrage_des_fiches(self):
        """Les noyaux par lots de la carte (9 lignes et plus) lisent au-delà de la dernière ligne d'une matrice de moins de
        512 colonnes : une RAM sale (0xFF : des facteurs non finis) n'y doit rien laisser."""
        from types import SimpleNamespace
        from lumen_moteur.architectures.experts_directs import _Classe
        N, T, D, H = 3, 12, 512, 64
        r = np.random.default_rng(0)
        blocs = lambda n: np.rec.fromarrays([np.full(n, 0.01, np.float16), r.integers(0, 256, (n, 16), np.uint8)],  # noqa: E731
                                            dtype=[("d", "<f2"), ("q", "u1", 16)]).tobytes()
        matrices = [SimpleNamespace(nom_type="Q4_0", forme=f, octets=f[0] * f[1] // 32 * 18) for f in ((H, D), (H, D), (D, H))]
        c = _Classe([0], matrices, N, lambda nom: 18)
        self.assertEqual([d for _, _, d in c.matrices][:2], [0, matrices[0].octets])     # rien à réserver : 512 colonnes
        self.assertGreaterEqual(c.pas - c.matrices[2][2] - matrices[2].octets, 14 * 18)
        x = r.normal(size=(T, D)).astype(np.float32)
        ids = np.stack([r.permutation(N)[:2] for _ in range(T)]).astype(np.int32)
        contenu, sorties = [[blocs(m.octets // 18) for m in matrices] for _ in range(N)], []
        for nom in ("ggml-cpu", "ggml-cuda"):
            F = calcul.charger(nom)
            ram = F.arene(N * c.pas, "hote_epingle" if nom == "ggml-cuda" else "cpu")
            v = ram.stockage.vue_hote()
            v[:] = 0xFF
            for e in range(N):
                c.bourrer(ram.stockage.adresse + e * c.pas)
                for octets, (_, _, d) in zip(contenu[e], c.matrices):
                    v[e * c.pas + d:e * c.pas + d + len(octets)] = np.frombuffer(octets, np.uint8)
            if nom == "ggml-cuda":
                carte = F.arene(N * c.pas, "carte")
                carte.stockage.ecrire(0, v)
                ram = carte
            w = np.full(ids.shape, 0.5, np.float32)
            sorties.append(F.vers_numpy(F.moe(F.entree(x), F.poids_fiches(ram, 0, c.pas, N, c.matrices), F.entree(ids),
                                              F.entree(w))))
        self.assertTrue(np.isfinite(sorties[1]).all())
        self.assertLess(np.abs(sorties[1] - sorties[0]).max(), 0.05 * np.abs(sorties[0]).max())

    @unittest.skipUnless("ggml-cuda" in os.environ.get("LUMEN_PARITE", ""), "carte : LUMEN_PARITE=…,ggml-cuda")
    def test_etages_court(self):
        """Prompt d'au plus SEUIL_JETONS_ETAGES jetons : lu par le graphe rejoué, un jeton à la fois."""
        carte = self.etages()
        self.comparer_au_processeur(self.suite(carte, PROMPT[:3], n=4), PROMPT[:3], n=4)

    @unittest.skipUnless("ggml-cuda" in os.environ.get("LUMEN_PARITE", ""), "carte : LUMEN_PARITE=…,ggml-cuda")
    def test_etages_conversations(self):
        """Une autre conversation, puis un retour à la première : toujours le graphe à arrêts (la lecture couche par couche,
        dix fois plus lente, ne sert qu'aux prompts)."""
        carte = self.etages()
        etats = [carte.etat_neuf() for _ in range(3)]
        logits = [[np.asarray(carte.avancer(PROMPT, e))[-1]] for e in etats]
        with mock.patch.object(type(carte), "_passe_par_couche", side_effect=AssertionError("couche par couche")):
            for i in (0, 1, 0, 2, 1):
                logits[i].append(np.asarray(carte.avancer([int(np.argmax(logits[i][-1]))], etats[i]))[-1])
        for suite in logits:
            self.comparer_au_processeur(suite, n=len(suite) - 1)

    @unittest.skipUnless("ggml-cuda" in os.environ.get("LUMEN_PARITE", ""), "carte : LUMEN_PARITE=…,ggml-cuda")
    def test_etages_instantanes(self):
        """Un instantané va en RAM, l'état en cours reste sur la carte ; repris, l'instantané y remonte."""
        carte = self.etages()
        F, etat = carte.F, carte.etat_neuf()
        debut = [np.asarray(carte.avancer(PROMPT, etat))[-1]]
        garde = carte.copier_etat(etat)
        for e in (etat, carte.copier_etat(garde), garde):
            logits = list(debut)
            for _ in range(3):
                logits.append(np.asarray(carte.avancer([int(np.argmax(logits[-1]))], e))[-1])
                self.assertTrue(F.ranges_sur_carte(carte._tenseurs(e)))
                if e is etat:
                    self.assertFalse(any(F.ranges_sur_carte([t]) for t in carte._tenseurs(garde)))
            self.comparer_au_processeur(logits, n=3)

    @unittest.skipUnless("ggml-cuda" in os.environ.get("LUMEN_PARITE", ""), "carte : LUMEN_PARITE=…,ggml-cuda")
    def test_etages_carte_pleine(self):
        """Plus de place sur la carte pour les états : couche par couche, plus lent mais juste ; puis la place revient."""
        carte = self.etages()
        reserve = carte.F.m.reserve_carte
        with mock.patch.object(type(reserve), "prendre", side_effect=MemoryError("carte pleine (simulé)")):
            etat = carte.etat_neuf()
            logits = [np.asarray(carte.avancer(PROMPT, etat))[-1]]
            for _ in range(2):
                logits.append(np.asarray(carte.avancer([int(np.argmax(logits[-1]))], etat))[-1])
            self.assertFalse(carte.F.ranges_sur_carte(carte._tenseurs(etat)))
        for _ in range(2):
            logits.append(np.asarray(carte.avancer([int(np.argmax(logits[-1]))], etat))[-1])
        self.assertTrue(carte.F.ranges_sur_carte(carte._tenseurs(etat)))
        self.comparer_au_processeur(logits, n=4)

    @unittest.skipUnless("ggml-cuda" in os.environ.get("LUMEN_PARITE", ""), "carte : LUMEN_PARITE=…,ggml-cuda")
    def test_etages_memoire_fixe_cedee(self):
        """Carte trop pleine pour deux conversations : celle d'avant, gardée en instantané, rend la mémoire fixe (copiée en
        RAM, ses seuls paliers utiles) ; les deux continuent juste."""
        carte = self.etages()
        F, suites = carte.F, []
        etats = [carte.etat_neuf(), carte.etat_neuf()]
        vrai = type(F).monter_sur_carte
        for i, e in enumerate(etats):
            suites.append([np.asarray(carte.avancer(PROMPT, e))[-1]])
            refus = [True] if i else []                     # seconde conversation : un premier refus, comme carte pleine

            def monter(F_, ts):
                return False if refus and refus.pop() else vrai(F_, ts)

            with mock.patch.object(type(F), "monter_sur_carte", monter):
                for _ in range(2):
                    suites[i].append(np.asarray(carte.avancer([int(np.argmax(suites[i][-1]))], e))[-1])
        K = next(c["K"] for c in etats[0].couches if c.get("K") is not None)
        self.assertFalse(F.ranges_sur_carte([K]))
        for e, s in zip(etats, suites):
            s.append(np.asarray(carte.avancer([int(np.argmax(s[-1]))], e))[-1])
            self.comparer_au_processeur(s, n=3)

    @unittest.skipUnless("ggml-cuda" in os.environ.get("LUMEN_PARITE", ""), "carte : LUMEN_PARITE=…,ggml-cuda")
    def test_etages_echanges(self):
        """La carte, la RAM et le SSD échangent leurs experts à chaque jeton."""
        from lumen_moteur.architectures import qwen4exp_f
        prompt = (PROMPT * 3)[:30]
        carte = self.etages(morceau=8)
        with mock.patch.object(qwen4exp_f, "PERIODE_ADAPTATION", 1), \
                mock.patch.object(qwen4exp_f, "SEUIL_DIRECTS", -1.0):
            gpu = self.suite(carte, prompt, n=10)
        self.assertGreater(carte.experts.echanges, 0)
        self.verifier_etages(carte.experts)
        self.comparer_au_processeur(gpu, prompt, n=10)

    @unittest.skipUnless("ggml-cuda" in os.environ.get("LUMEN_PARITE", ""), "carte : LUMEN_PARITE=…,ggml-cuda")
    def test_etages_erreur_ssd(self):
        """Une lecture du SSD échoue au milieu d'un jeton : l'erreur remonte, les tables restent justes, et la
        conversation suivante est bonne."""
        from lumen_moteur.es.lecteur import ErreurLecteur
        carte = self.etages()
        vrai, reste = carte.experts.groupe.lire, [2]

        def lire(demandes):
            reste[0] -= 1
            if reste[0] == 0:
                raise ErreurLecteur("disque débranché (simulé)")
            return vrai(demandes)

        with mock.patch.object(carte.experts.groupe, "lire", lire), self.assertRaisesRegex(RuntimeError, "disque débranché"):
            self.suite(carte, n=12)
        self.verifier_etages(carte.experts)
        self.comparer_au_processeur(self.suite(carte, n=6))

    @unittest.skipUnless("ggml-cuda" in os.environ.get("LUMEN_PARITE", ""), "carte : LUMEN_PARITE=…,ggml-cuda")
    def test_operations_fusionnees(self):
        """Sur la carte : F.noyau et F.somme_ponderee = leurs versions génériques ; F.poids_joints = les matrices
        appliquées une par une."""
        from lumen_moteur.architectures import qwen4exp_f as q
        self.ouvrir("ggml-cuda")                # répartition des poids sur la carte
        F, h = calcul.charger("ggml-cuda"), np.random.default_rng(7)
        x = lambda *forme: F.entree_carte(h.normal(size=forme).astype(np.float32))  # noqa: E731
        for T in (1, 5):
            logits, portes, flux, porte, y = x(T, 64), x(T, 4, 96), x(T, 4, 96), x(T, 4), x(T, 96)
            a, b = F.noyau("routeur_softmax", q.routeur_generique)(F, logits, 8), q.routeur_generique(F, logits, 8)
            np.testing.assert_array_equal(F.vers_numpy(a[0]), F.vers_numpy(b[0]))
            np.testing.assert_allclose(F.vers_numpy(a[1]), F.vers_numpy(b[1]), rtol=1e-5)
            for nom, repli, entrees in (("hc_lire", q.hc_lire_generique, (portes, flux)),
                                        ("hc_ecrire", q.hc_ecrire_generique, (flux, porte, y))):
                np.testing.assert_allclose(F.vers_numpy(F.noyau(nom, repli)(F, *entrees)),
                                           F.vers_numpy(repli(F, *entrees)), atol=1e-5, err_msg=f"{nom}, T = {T}")
            np.testing.assert_allclose(F.vers_numpy(F.somme_ponderee(flux, porte)),
                                       F.vers_numpy(calcul.interface.InterfaceCalcul.somme_ponderee(F, flux, porte)),
                                       atol=1e-5)

    @unittest.skipUnless("ggml-cuda" in os.environ.get("LUMEN_PARITE", ""), "carte : LUMEN_PARITE=…,ggml-cuda")
    def test_poids_joints(self):
        from lumen_moteur.calcul.ggml.calcul import CalculGgml
        joints = self.ouvrir("ggml-cuda")
        self.assertTrue(any(isinstance(cle, tuple) for c in joints.couches for cle in c.p), "aucun poids joint")
        with mock.patch.object(CalculGgml, "poids_joints", lambda *a: None):
            separes = self.ouvrir("ggml-cuda")
        self.assertFalse(any(isinstance(cle, tuple) for c in separes.couches for cle in c.p))
        # Jeton par jeton : par lots, les produits F16 de la carte (cuBLAS) arrondissent selon la taille des matrices
        etats = [(arch, arch.etat_neuf()) for arch in (joints, separes)]
        for jeton in PROMPT:
            a, b = (np.asarray(arch.avancer([jeton], etat)) for arch, etat in etats)
            np.testing.assert_array_equal(a, b)


if __name__ == "__main__":
    unittest.main()
