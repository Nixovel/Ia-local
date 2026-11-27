# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Lot C2 (docs/multiplateforme.md § 11) : F-ggml (calcul/ggml/, CalculGgml) sur le PROCESSEUR, au-delà de la parité
opération par opération de tests/test_parite.py.

  TestJouet      l'architecture jouet de test_parite (attention à cache KV + Gated DeltaNet + SwiGLU), écrite contre
                 F, sur ggml-cpu et sur numpy : mêmes logits en un appel, par morceaux et jeton par jeton.
                   - poids F32, cache f32 : le cadre seul (graphes, vues, états, matérialisation), à 1e-4 près ;
                   - poids quantifiés du jouet : écart des activations 8 bits de ggml (voir test_parite) ;
                   - instantané (copier_etat) repris : même suite.
  TestRejeu      une étape de génération (llama miniature d'outils/banc_calcul_ggml.py : fenêtre FIXE du cache KV,
                 positions en tenseur, masque calculé dans le graphe) rejouée par F.rejouable = la même étape sans
                 rejeu = numpy ; une seule trace par signature ; caches écrits sur place ; sorties indépendantes.
  TestPoids      poids d'un vrai fichier GGUF (tests/fabrique.py) en mmap direct : l'adresse donnée à ggml EST celle
                 de la projection du fichier (aucune copie) ; Q8_1 réécrit en Q8_0 ; adresse mal alignée copiée.
  TestFil        calcul dans un fil à part (calculer_async rend la main avant la fin), file dans l'ordre, nombre de
                 fils réglable, vers_numpy dans une fonction rejouable refusé en français.
  TestMicroBanc  placement.MicroBanc réalisé par MicroBancGgml : processeur mesuré, autre pilote refusé sans exception.
  TestCoeurs     fils par défaut (graphe.coeurs_performants), sur de faux fichiers et sans ggml : quota cgroup v2
                 (cpu.max) et v1 (cfs_quota_us / cfs_period_us) et affinité sous Linux (conteneur à 5 processeurs :
                 5 fils), classe d'efficacité des cœurs sous Windows (faux tampon de GetLogicalProcessorInformationEx),
                 Mac inchangé ; LUMEN_GGML_FILS d'abord.

Processeur seulement (aucune puce graphique). LUMEN_GGML_FILS : fils de calcul (au plus 2 pendant les mesures des
autres lots). Lancer : cd moteur && .venv/bin/python -m unittest tests.test_calcul_ggml -v
"""
from __future__ import annotations

import contextlib
import math
import os
import struct
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

MOTEUR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(MOTEUR / "tests"))
sys.path.insert(0, str(MOTEUR / "outils"))

from lumen_moteur import architectures as A  # noqa: E402
from lumen_moteur import calcul  # noqa: E402
from lumen_moteur import gguf  # noqa: E402
from lumen_moteur.calcul.ggml import _lib as L  # noqa: E402
from lumen_moteur.quants import decoder  # noqa: E402

DISPONIBLE = L.disponible()
RAISON = L.raison() or "ggml compilé"
GRAINE = 20261126


def _ecart(o, a) -> float:
    o, a = np.asarray(o, np.float64), np.asarray(a, np.float64)
    assert o.shape == a.shape, (o.shape, a.shape)
    return float(np.abs(o - a).max() / max(float(np.abs(a).max()), 1e-30))


def setUpModule():
    global F, R, TP
    if not DISPONIBLE:
        return
    F = calcul.charger("ggml-cpu")
    R = calcul.charger("numpy")
    import importlib
    try:                                       # le même module que celui que charge unittest (tests.test_parite)
        TP = importlib.import_module("tests.test_parite")
    except ImportError:
        TP = importlib.import_module("test_parite")


def jouet_f32(g):
    """Le faux GGUF du jouet avec tous ses poids décodés en F32 (mêmes valeurs)."""
    t = {}
    for nom, ten in g.tenseurs.items():
        forme = tuple(reversed(ten.dims))
        valeurs = decoder(ten.nom_type, bytes(g.octets(nom))).reshape(forme)
        t[nom] = ("F32", forme, valeurs.astype("<f4").tobytes())
    return TP.FauxGguf(g.meta, t)


@unittest.skipUnless(DISPONIBLE, RAISON)
class TestJouet(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        A.inscrire(TP.JOUET)(TP.Jouet)
        cls.g = TP.faux_gguf_jouet(np.random.default_rng(GRAINE))
        cls.g32 = jouet_f32(cls.g)
        cls.ids = np.random.default_rng(3).integers(0, 50, 20).tolist()

    @classmethod
    def tearDownClass(cls):
        A.desinscrire(TP.JOUET)

    def _trois_lectures(self, g, X, type_kv):
        arch = A.ouvrir(g, X, A.Plan(contexte=48, type_kv=type_kv))
        un = np.asarray(arch.avancer(self.ids, arch.etat_neuf(), tous_les_logits=True))
        etat = arch.etat_neuf()
        morceaux = np.concatenate([np.asarray(arch.avancer(self.ids[a:b], etat, tous_les_logits=True))
                                   for a, b in ((0, 7), (7, 8), (8, 20))])
        etat = arch.etat_neuf()
        for i in self.ids:
            dernier = np.asarray(arch.avancer([i], etat))
        return un, morceaux, dernier

    def test_poids_f32_meme_logits(self):
        """Poids F32 et cache f32 : aucun arrondi propre à ggml, il ne reste que l'ordre des sommes en f32."""
        attendu, _, _ = self._trois_lectures(self.g32, R, "f32")
        un, morceaux, dernier = self._trois_lectures(self.g32, F, "f32")
        self.assertLess(_ecart(un, attendu), 1e-4, "un appel")
        self.assertLess(_ecart(morceaux, attendu), 1e-4, "par morceaux")
        self.assertLess(_ecart(dernier, attendu[-1:]), 1e-4, "jeton par jeton")

    def test_poids_quantifies(self):
        """Poids du jouet (Q8_0, Q4_0, Q4_1, Q5_1, F16, BF16) : ggml convertit les activations en 8 bits (ou bf16)
        avant chaque produit ; cache f16 (ggml arrondit aussi q en f16 dans l'attention)."""
        attendu, _, _ = self._trois_lectures(self.g, R, "f16")
        un, morceaux, dernier = self._trois_lectures(self.g, F, "f16")
        tol = max(TP.TOLERANCES["f16"], TP.TOLERANCES_ACTIVATIONS["q8"])
        self.assertLess(_ecart(un, attendu), tol)
        self.assertLess(_ecart(morceaux, un), 1e-4, "ggml : morceaux = un appel")
        self.assertLess(_ecart(dernier, un[-1:]), 1e-4, "ggml : jeton par jeton = un appel")

    def test_l_ecart_vient_des_activations_8_bits(self):
        """Jouet aux matrices Q4_0 (activations converties en Q8_0 par ggml) : ggml = numpy_ref À QUI L'ON FAIT
        arrondir aussi les activations en Q8_0 avant chaque produit (CalculNumpy.lin surchargé), à 1e-5 près ; seul
        l'écart avec numpy_ref exact dépend de la tolérance des activations."""
        from lumen_moteur.calcul.numpy_ref.calcul import CalculNumpy, PoidsNumpy, _q8_0

        class ActivationsQ8(CalculNumpy):
            def lin(self, x, w, biais=None):
                if isinstance(w, PoidsNumpy) and w.nom_type == "Q4_0":
                    x = _q8_0(np.asarray(x, np.float32))
                return super().lin(x, w, biais)

        r = np.random.default_rng(GRAINE + 1)
        t = {}
        for nom, ten in self.g.tenseurs.items():
            forme = tuple(reversed(ten.dims))
            if len(forme) == 2 and nom != "token_embd.weight" and not nom.endswith("ssm_conv1d.weight"):
                t[nom] = ("Q4_0", forme, TP.octets_aleatoires(r, "Q4_0", forme, amplitude=0.004))
            else:
                t[nom] = (ten.nom_type, forme, bytes(self.g.octets(nom)))
        g = TP.FauxGguf(self.g.meta, t)
        exact, _, _ = self._trois_lectures(g, R, "f32")
        emule, _, _ = self._trois_lectures(g, ActivationsQ8(), "f32")
        un, morceaux, dernier = self._trois_lectures(g, F, "f32")
        self.assertLess(_ecart(un, emule), 1e-5, "ggml = numpy + activations Q8_0")
        self.assertLess(_ecart(dernier, emule[-1:]), 1e-5)
        self.assertLess(_ecart(un, exact), TP.TOLERANCES_ACTIVATIONS["q8"])

    def test_instantane(self):
        arch = A.ouvrir(self.g32, F, A.Plan(contexte=48, type_kv="q8_0"))
        etat = arch.etat_neuf()
        arch.avancer(self.ids[:10], etat)
        instantane = arch.copier_etat(etat)
        arch.avancer([1, 2, 3], arch.copier_etat(etat))                   # branche abandonnée
        suite = np.asarray(arch.avancer(self.ids[10:], etat))
        reprise = np.asarray(arch.avancer(self.ids[10:], instantane))
        self.assertTrue(np.array_equal(suite, reprise))


@unittest.skipUnless(DISPONIBLE, RAISON)
class TestRejeu(unittest.TestCase):
    JETONS = [5, 17, 3, 3, 250, 0, 42, 511, 7, 9, 100, 64]

    @classmethod
    def setUpClass(cls):
        import banc_calcul_ggml as B
        cls.B = B

    def _generer(self, X, couches=4, rejeu=False, capacite=32):
        m = self.B.Mini(X, couches, capacite=capacite)
        K, V = m.caches()
        etape = X.rejouable(m.etape) if rejeu else m.etape
        sortie = []
        for i, j in enumerate(self.JETONS):
            logits, K, V = etape(X.entree(np.array([j], np.int32)), X.entree(np.array([i], np.int32)), K, V)
            sortie.append(X.vers_numpy(logits))
        return np.concatenate(sortie), [X.vers_numpy(k) for k in K], etape

    def test_rejoue_egal_non_rejoue_et_numpy(self):
        rejoue, K_r, etape = self._generer(F, rejeu=True)
        direct, K_d, _ = self._generer(F, rejeu=False)
        ref, K_ref, _ = self._generer(R)
        self.assertEqual(etape.tracages, 1, "une seule trace pour une seule signature")
        self.assertEqual(etape.appels, len(self.JETONS))
        self.assertLess(_ecart(rejoue, direct), 1e-6, "rejoué = sans rejeu")
        for a, b in zip(K_r, K_d):
            self.assertTrue(np.array_equal(a, b), "cache KV écrit sur place à chaque appel")
        self.assertLess(_ecart(rejoue, ref), TP.TOLERANCES_ACTIVATIONS[F.type_activations("Q8_0")])
        self.assertLess(_ecart(K_r[0][: len(self.JETONS)], K_ref[0][: len(self.JETONS)]), 3e-2)

    def test_nouvelle_signature(self):
        m = self.B.Mini(F, 2, capacite=16)
        K, V = m.caches()
        etape = F.rejouable(m.etape)
        l1, K, V = etape(F.entree(np.array([1], np.int32)), F.entree(np.array([0], np.int32)), K, V)
        l2, K, V = etape(F.entree(np.array([2, 3], np.int32)), F.entree(np.array([1, 2], np.int32)), K, V)
        self.assertEqual(etape.tracages, 2)
        self.assertEqual(F.forme(l2), (2, m.vocab))
        # sans rejeu, mêmes jetons : mêmes logits
        K2, V2 = m.caches()
        a, K2, V2 = m.etape(F.entree(np.array([1], np.int32)), F.entree(np.array([0], np.int32)), K2, V2)
        b, K2, V2 = m.etape(F.entree(np.array([2, 3], np.int32)), F.entree(np.array([1, 2], np.int32)), K2, V2)
        self.assertLess(_ecart(F.vers_numpy(l1), F.vers_numpy(a)), 1e-6)
        self.assertLess(_ecart(F.vers_numpy(l2), F.vers_numpy(b)), 1e-6)

    def test_sorties_independantes(self):
        """Deux appels successifs rendent deux tenseurs distincts : le premier reste lisible après le second."""
        def etape(x, w):
            return F.mul(F.exp(x), w)

        g = F.rejouable(etape)
        w = F.entree(np.full(8, 2.0, np.float32))
        a = g(F.entree(np.zeros(8, np.float32)), w)
        b = g(F.entree(np.ones(8, np.float32)), w)
        self.assertTrue(np.allclose(F.vers_numpy(a), 2.0))
        self.assertTrue(np.allclose(F.vers_numpy(b), 2.0 * math.e))
        self.assertTrue(np.allclose(F.vers_numpy(a), 2.0))

    def test_vers_numpy_refuse_dans_le_tracage(self):
        def etape(x):
            F.vers_numpy(x)
            return x

        with self.assertRaises(RuntimeError) as e:
            F.rejouable(etape)(F.entree(np.ones(4, np.float32)))
        self.assertIn("rejouable", str(e.exception))


@unittest.skipUnless(DISPONIBLE, RAISON)
class TestPoids(unittest.TestCase):
    def test_mmap_direct_sans_copie(self):
        import fabrique
        with tempfile.TemporaryDirectory() as d:
            chemin = fabrique.fabriquer("llama", "Q4_K", d)
            g = gguf.ouvrir(chemin)
            noms = [n for n, t in g.tenseurs.items() if len(t.dims) == 2][:4]
            for nom in noms:
                with self.subTest(nom):
                    p = F.poids(g, nom)
                    brut = np.frombuffer(g.octets(nom), np.uint8)
                    self.assertEqual(p.noeud.stockage.adresse, brut.ctypes.data, "ggml lit la projection du fichier")
                    self.assertIsNone(p.noeud.stockage.bloc, "aucun bloc de RAM alloué")
                    W = decoder(p.nom_type, brut).reshape(p.forme)
                    x = np.random.default_rng(0).standard_normal((2, p.forme[1])).astype(np.float32)
                    y = F.vers_numpy(F.lin(F.entree(x), p))
                    tol = TP.TOLERANCES_ACTIVATIONS[F.type_activations(p.nom_type)] or 1e-5
                    self.assertLess(_ecart(y, x.astype(np.float64) @ W.T), tol)
                    del p
            F.synchroniser()

    def test_q8_1_et_alignement(self):
        r = np.random.default_rng(1)
        brut = TP.octets_aleatoires(r, "Q8_1", (4, 64))
        p = F.poids_octets(brut, "Q8_1", (4, 64))
        self.assertEqual(F.type_de(p), "Q8_1")
        self.assertTrue(np.array_equal(F.vers_numpy(F.dense(p)), decoder("Q8_1", brut).reshape(4, 64)))
        decale = np.frombuffer(b"\0" + TP.octets_aleatoires(r, "Q8_0", (4, 64)), np.uint8)[1:]   # adresse impaire
        q = F.poids_octets(decale, "Q8_0", (4, 64))
        self.assertTrue(np.array_equal(F.vers_numpy(F.dense(q)), decoder("Q8_0", decale.tobytes()).reshape(4, 64)))


@unittest.skipUnless(DISPONIBLE, RAISON)
class TestTransposeesAxeUn(unittest.TestCase):
    """Non-régression (trouvé par le lot A5) : une transposée dont un axe vaut 1 (ne [1, n], nb [4n, 4]) paraît
    contiguë à ggml_is_contiguous, et ggml_mul_mat s'arrêtait (processus tué) sur !ggml_is_transposed(a). Chaque cas
    tourne dans un sous-processus : une régression s'y voit comme un échec, sans tuer la suite de tests."""

    CODE = r'''
import numpy as np
from lumen_moteur import calcul
F, R = calcul.charger("ggml-cpu"), calcul.charger("numpy")
r = np.random.default_rng(5)
f = lambda *s: r.standard_normal(s).astype(np.float32)
cas = {
    "matmul (3, 1) · (1, 5)": lambda X, E: X.matmul(X.entree(E[0]), X.entree(E[1])),
    "matmul lots (2, 3, 1) · (2, 1, 5)": lambda X, E: X.matmul(X.entree(E[2]), X.entree(E[3])),
    "matmul b = vue transposée (1, 5)": lambda X, E: X.matmul(X.entree(E[0]), X.permute(X.entree(E[4]), (1, 0))),
    "lin, W tenseur transposé (5, 1)": lambda X, E: X.lin(X.entree(E[5]), X.permute(X.entree(E[1]), (1, 0))),
    "lin_id, W tenseur (3, 5, 1) vue": lambda X, E: X.lin_id(X.entree(E[6]), X.permute(X.entree(E[7]), (0, 2, 1)),
                                                           X.entree(np.array([[0, 2], [1, 1]], np.int32))),
}
E = [f(3, 1), f(1, 5), f(2, 3, 1), f(2, 1, 5), f(5, 1), f(2, 1), f(2, 2, 1), f(3, 1, 5)]
for nom, c in cas.items():
    o, a = F.vers_numpy(c(F, E)), R.vers_numpy(c(R, E))
    assert o.shape == a.shape, (nom, o.shape, a.shape)
    e = float(np.abs(o.astype(np.float64) - a).max() / max(float(np.abs(a).max()), 1e-30))
    assert e < 1e-5, (nom, e)
print("ok", len(cas))
'''

    def test_transposees_avant_mul_mat(self):
        import subprocess
        r = subprocess.run([sys.executable, "-c", self.CODE], cwd=MOTEUR, capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0, f"code {r.returncode} (−6 : ggml s'est arrêté)\n{r.stderr[-2000:]}")
        self.assertIn("ok 5", r.stdout)


@unittest.skipUnless(DISPONIBLE, RAISON)
class TestFil(unittest.TestCase):
    def test_calcul_dans_un_fil_a_part(self):
        x = np.random.default_rng(2).standard_normal((512, 512)).astype(np.float32)
        a = F.entree(x)
        y = a
        for _ in range(40):
            y = F.tanh(F.scale(F.matmul(y, a, transposer_b=True), 0.02))
        t0 = time.perf_counter()
        F.calculer_async(y)
        rendu = time.perf_counter() - t0
        travail = F.m.travailleur.dernier
        self.assertNotEqual(threading_nom(), "lumen-ggml-calcul")
        F.calculer(y)
        self.assertTrue(travail.fait.is_set())
        self.assertLess(rendu, travail.duree + 0.05, "calculer_async rend la main sans attendre le calcul")
        attendu = x
        for _ in range(40):
            attendu = np.tanh(0.02 * (attendu.astype(np.float64) @ x.T))
        self.assertLess(_ecart(F.vers_numpy(y), attendu), 1e-3)

    def test_nombre_de_fils(self):
        ancien = F.fils
        try:
            self.assertEqual(F.regler_fils(1), 1)
            self.assertEqual(F.fils, 1)
            v = F.vers_numpy(F.exp(F.entree(np.zeros(4, np.float32))))
            self.assertTrue(np.array_equal(v, np.ones(4, np.float32)))
        finally:
            F.regler_fils(ancien)

    def test_puce_graphique_refusee(self):
        from lumen_moteur.calcul.ggml.calcul import CalculGgml
        with self.assertRaises(calcul.CalculIndisponible):
            CalculGgml(puce="metal")
        self.assertEqual(sorted(F.G.regs), ["cpu"])


def _ecrire(chemin: Path, texte: str) -> Path:
    chemin.parent.mkdir(parents=True, exist_ok=True)
    chemin.write_text(texte)
    return chemin


def _topologie(racine: Path, coeurs: int, smt: int = 2) -> Path:
    """Faux /sys/devices/system/cpu : `coeurs` cœurs physiques de `smt` processeurs logiques (cpuN et cpuN+coeurs…)."""
    for c in range(coeurs):
        freres = ",".join(str(c + k * coeurs) for k in range(smt))
        for k in range(smt):
            _ecrire(racine / f"cpu{c + k * coeurs}" / "topology" / "thread_siblings_list", freres + "\n")
    return racine


def _coeur_windows(classe: int, relation: int = 0) -> bytes:
    """Un enregistrement SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX de 48 octets (Windows 64 bits) : Relationship, Size,
    PROCESSOR_RELATIONSHIP (Flags = LTP_PC_SMT, EfficiencyClass, Reserved[20], GroupCount = 1, GROUP_AFFINITY)."""
    return struct.pack("<IIBB20xH", relation, 48, 1, classe, 1) + struct.pack("<QH6x", 0b11, 0)


class TestCoeurs(unittest.TestCase):
    """Fils de calcul par défaut (graphe.coeurs_performants) : quota cgroup (v2 et v1) et affinité sous Linux, classe
    d'efficacité des cœurs sous Windows, sysctl sous Mac ; LUMEN_GGML_FILS d'abord. Faux fichiers, sans ggml."""

    def setUp(self):
        from lumen_moteur.calcul.ggml import graphe
        self.g = graphe
        self._tmp = tempfile.TemporaryDirectory(prefix="lumen-coeurs-")
        self.addCleanup(self._tmp.cleanup)
        self.t = Path(self._tmp.name)
        env = mock.patch.dict(os.environ, {k: v for k, v in os.environ.items() if k != "LUMEN_GGML_FILS"}, clear=True)
        env.start()
        self.addCleanup(env.stop)

    def cgroup(self, processus: str = "0::/\n") -> tuple[Path, Path]:
        return self.t / "cgroup", _ecrire(self.t / "proc-self-cgroup", processus)

    def linux(self, racine: Path, processus: Path, sysfs: Path, permis):
        """Un faux Linux : platform.system, CGROUP, CGROUP_PROCESSUS, SYSFS_CPU et os.sched_getaffinity remplacés."""
        pile = contextlib.ExitStack()
        pile.enter_context(mock.patch("platform.system", return_value="Linux"))
        pile.enter_context(mock.patch.multiple(self.g, CGROUP=racine, CGROUP_PROCESSUS=processus, SYSFS_CPU=sysfs))
        pile.enter_context(mock.patch.object(os, "sched_getaffinity", create=True, return_value=set(permis)))
        return pile

    def test_quota_v2(self):
        racine, proc = self.cgroup()
        self.assertIsNone(self.g.quota_cgroup(racine, proc))                         # pas de cgroup du tout
        _ecrire(racine / "cpu.max", "max 100000\n")
        self.assertIsNone(self.g.quota_cgroup(racine, proc))                         # sans quota
        _ecrire(racine / "cpu.max", "500000 100000\n")
        self.assertEqual(self.g.quota_cgroup(racine, proc), 5.0)                     # docker --cpus=5
        # cgroup du processus plus bas (cgroupns de l'hôte, service systemd) : le plus petit de lui et ses parents
        _ecrire(racine / "cpu.max", "max 100000\n")
        _, proc = self.cgroup("0::/system.slice/docker-abc.scope\n")
        _ecrire(racine / "system.slice" / "docker-abc.scope" / "cpu.max", "250000 100000\n")
        _ecrire(racine / "system.slice" / "cpu.max", "max 100000\n")
        self.assertEqual(self.g.quota_cgroup(racine, proc), 2.5)
        _ecrire(racine / "system.slice" / "cpu.max", "150000 100000\n")
        self.assertEqual(self.g.quota_cgroup(racine, proc), 1.5)
        _ecrire(racine / "system.slice" / "docker-abc.scope" / "cpu.max", "n'importe quoi\n")
        self.assertEqual(self.g.quota_cgroup(racine, proc), 1.5)                     # illisible : ignoré

    def test_quota_v1(self):
        racine, proc = self.cgroup("12:cpu,cpuacct:/docker/abc\n11:memory:/docker/abc\n")
        cpu = racine / "cpu,cpuacct"                     # le conteneur voit son propre cgroup monté là
        _ecrire(cpu / "cpu.cfs_quota_us", "-1\n")
        _ecrire(cpu / "cpu.cfs_period_us", "100000\n")
        self.assertIsNone(self.g.quota_cgroup(racine, proc))
        _ecrire(cpu / "cpu.cfs_quota_us", "300000\n")
        self.assertEqual(self.g.quota_cgroup(racine, proc), 3.0)
        _ecrire(cpu / "docker" / "abc" / "cpu.cfs_quota_us", "50000\n")             # hiérarchie de l'hôte
        _ecrire(cpu / "docker" / "abc" / "cpu.cfs_period_us", "100000\n")
        self.assertEqual(self.g.quota_cgroup(racine, proc), 0.5)

    def test_coeurs_linux_et_affinite(self):
        sysfs = _topologie(self.t / "cpu", coeurs=4)                  # cpu0-cpu3 et leurs frères cpu4-cpu7
        self.assertEqual(self.g._coeurs_linux(None, sysfs), 4)
        self.assertEqual(self.g._coeurs_linux({0, 4, 1}, sysfs), 2)  # deux cœurs, dont un avec ses deux frères
        self.assertEqual(self.g._coeurs_linux({0, 1, 2, 3}, sysfs), 4)
        self.assertIsNone(self.g._coeurs_linux(None, self.t / "absent"))

    def test_conteneur_5_processeurs_pour_10_fils(self):
        """Essai du 27/11 : hôte à 10 cœurs (20 processeurs logiques), conteneur limité à 5 processeurs ; 10 fils
        faisaient tomber la génération à 0,1 jeton/s. Il en faut 5 ; LUMEN_GGML_FILS garde la priorité."""
        racine, proc = self.cgroup()
        _ecrire(racine / "cpu.max", "500000 100000\n")
        sysfs = _topologie(self.t / "cpu", coeurs=10)
        with self.linux(racine, proc, sysfs, range(20)):
            self.assertEqual(self.g.coeurs_performants(), 5)
            self.assertEqual(self.g.fils_par_defaut(), 5)
            with mock.patch.dict(os.environ, {"LUMEN_GGML_FILS": "10"}):
                self.assertEqual(self.g.fils_par_defaut(), 10)
            _ecrire(racine / "cpu.max", "50000 100000\n")              # un demi-processeur : un fil
            self.assertEqual(self.g.coeurs_performants(), 1)
            _ecrire(racine / "cpu.max", "max 100000\n")                # sans quota : les cœurs physiques
            self.assertEqual(self.g.coeurs_performants(), 10)
        with self.linux(racine, proc, sysfs, {0, 1, 2, 10}):           # taskset / cpuset : 3 cœurs
            self.assertEqual(self.g.coeurs_performants(), 3)
        with self.linux(racine, proc, self.t / "sans-topologie", range(6)):
            self.assertEqual(self.g.coeurs_performants(), 3)          # sans topologie : moitié des 6 permis

    def test_windows(self):
        hybride = b"".join([_coeur_windows(1)] * 6 + [_coeur_windows(0)] * 8)        # 6 cœurs P, 8 cœurs E
        self.assertEqual(self.g.coeurs_windows(hybride), 6)
        self.assertEqual(self.g.coeurs_windows(b"".join([_coeur_windows(0)] * 8)), 8)  # pas hybride : tous
        self.assertEqual(self.g.coeurs_windows(_coeur_windows(0, relation=2) + _coeur_windows(0) * 1), 1)
        self.assertIsNone(self.g.coeurs_windows(b""))
        self.assertIsNone(self.g.coeurs_windows(struct.pack("<II", 0, 0) + b"\0" * 40))  # taille nulle : arrêt
        with mock.patch("platform.system", return_value="Windows"), \
                mock.patch.object(self.g, "_tampon_windows", return_value=hybride):
            with mock.patch.object(os, "process_cpu_count", create=True, return_value=20):
                self.assertEqual(self.g.coeurs_performants(), 6)
            with mock.patch.object(os, "process_cpu_count", create=True, return_value=4):
                self.assertEqual(self.g.coeurs_performants(), 4)                     # affinité du processus
            with mock.patch.object(self.g, "_tampon_windows", return_value=None), \
                    mock.patch.object(os, "process_cpu_count", create=True, return_value=20):
                self.assertEqual(self.g.coeurs_performants(), 10)                   # repli : moitié des logiques
            with mock.patch.object(self.g, "_tampon_windows", side_effect=OSError("kernel32")), \
                    mock.patch.object(os, "cpu_count", return_value=8):
                self.assertEqual(self.g.coeurs_performants(), 4)

    @unittest.skipUnless(sys.platform == "darwin", "Mac seulement")
    def test_mac_inchange(self):
        import subprocess
        r = subprocess.run(["sysctl", "-n", "hw.perflevel0.physicalcpu"], capture_output=True, text=True)
        if r.returncode != 0:
            r = subprocess.run(["sysctl", "-n", "hw.physicalcpu"], capture_output=True, text=True)
        self.assertEqual(self.g.coeurs_performants(), int(r.stdout))


def threading_nom() -> str:
    import threading
    return threading.current_thread().name


@unittest.skipUnless(DISPONIBLE, RAISON)
class TestMicroBanc(unittest.TestCase):
    def test_mesure_processeur_et_refus(self):
        from lumen_moteur.calcul.ggml import MicroBancGgml
        from lumen_moteur.placement import Puce
        banc = MicroBancGgml(octets=8 << 20, duree_s=0.1, F=F)
        m = banc.mesurer(Puce("processeur", "processeur", 1 << 34, 1 << 33, 35e9, "cpu"))
        self.assertIsNone(m.erreur)
        self.assertGreater(m.bande_passante, 1e8)
        v = banc.mesurer(Puce("carte", "carte", 1 << 33, 1 << 33, 300e9, "vulkan"))
        self.assertIsNotNone(v.erreur)
        self.assertIsNone(v.bande_passante)


if __name__ == "__main__":
    unittest.main()
