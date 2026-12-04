# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Lot S1 (docs/multiplateforme.md § 11) : la partie commune du moteur marche SANS MLX, comme sous Linux et Windows.

Chaque vérification tourne dans un sous-processus où un faux paquet « mlx », placé en tête de PYTHONPATH, lève une
erreur dès qu'on l'importe et note chaque tentative dans un journal : rien de la partie commune ne doit l'importer.
  - python -m lumen_moteur --lister DOSSIER (et ~/.lumen/modeles, HOME remplacé par un dossier temporaire) ;
  - import de gguf, catalogue, tokeniseur, gabarit, serveur, generateur, __main__, architectures (dont l'enveloppe
    qwen4exp), calcul, preparation, telechargement, es.lecteur, et une génération avec une architecture factice ;
  - tests/test_gguf.py, test_generateur.py, test_serveur.py et test_tokeniseur.py (critère du lot S1) ;
  - --modele d'un qwen4exp (miniature de la fabrique) : refusé proprement (code 2, « MLX »), sans trace Python.
Arrêt du serveur (__main__.preparer_arret) : SIGTERM sous Mac et Linux ; voie Windows (pas de SIGTERM : Ctrl-C et
Ctrl+Pause) simulée ici. cache_experts.py : plus de fcntl ni d'os.preadv, la lecture passe par es.Lecteur.

Aucun calcul sur la puce graphique, aucun vrai modèle chargé (en-têtes seulement).
Lancer : .venv/bin/python -m unittest discover -s tests -p test_sans_mlx.py
"""
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

import fabrique
from test_catalogue import entete_gguf, modele
from test_gguf import MODELE

MOTEUR = Path(__file__).resolve().parent.parent
FAUX_MLX = textwrap.dedent("""\
    import os
    with open(os.environ["LUMEN_TEST_MLX_JOURNAL"], "a", encoding="utf-8") as f:
        f.write("import mlx\\n")
    raise ImportError("MLX absent : faux paquet mlx de tests/test_sans_mlx.py")
    """)
COMMUNS = ("gguf", "catalogue", "tokeniseur", "gabarit", "serveur", "generateur", "__main__", "architectures",
           "calcul", "preparation", "telechargement", "es.lecteur")


class TestSansMlx(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(prefix="lumen-sans-mlx-")
        t = Path(cls._tmp.name)
        (t / "faux" / "mlx").mkdir(parents=True)
        (t / "faux" / "mlx" / "__init__.py").write_text(FAUX_MLX, encoding="utf-8")
        cls.journal = t / "tentatives.txt"
        cls.home = t / "maison"
        cls.dossier = t / "modeles"
        modele(cls.dossier / "petit" / "Petit-Q4_K_M.gguf")
        entete_gguf(cls.dossier / "petit" / "mmproj-Petit-F16.gguf", general_architecture="clip")
        modele(cls.home / ".lumen" / "modeles" / "repris" / "modele.gguf", "qwen2")
        cls.env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(t / "faux"), str(MOTEUR)]),
                   "HOME": str(cls.home), "USERPROFILE": str(cls.home), "LUMEN_TEST_MLX_JOURNAL": str(cls.journal),
                   "PYTHONIOENCODING": "utf-8"}
        cls.env.pop("LUMEN_CALCUL", None)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def setUp(self):
        self.journal.write_text("", encoding="utf-8")

    def lancer(self, *arguments: str, cwd: Path = MOTEUR, timeout: float = 120,
               vrai_home: bool = False, extra: dict | None = None) -> subprocess.CompletedProcess:
        env = {**self.env, **(extra or {})}
        if vrai_home:                                    # les tests lisent l'en-tête du vrai modèle, sous ~/
            env = {**env, **{k: os.environ[k] for k in ("HOME", "USERPROFILE") if k in os.environ}}
        return subprocess.run([sys.executable, *arguments], cwd=cwd, env=env, capture_output=True, text=True,
                              encoding="utf-8", timeout=timeout)

    def tentatives(self) -> int:
        return len(self.journal.read_text(encoding="utf-8").splitlines())

    def test_le_faux_mlx_est_bien_celui_qu_on_importe(self):
        r = self.lancer("-c", "import mlx.core")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("faux paquet mlx", r.stderr)
        self.assertEqual(self.tentatives(), 1)

    def test_lister(self):
        r = self.lancer("-m", "lumen_moteur", "--lister", str(self.dossier))
        self.assertEqual(r.returncode, 0, r.stderr)
        par_nom = {f["nom"]: f for f in json.loads(r.stdout)["modeles"]}
        self.assertEqual(sorted(par_nom), ["lumen-petit-q4_k_m", "lumen-repris"])
        self.assertTrue(par_nom["lumen-petit-q4_k_m"]["vision"].endswith("mmproj-Petit-F16.gguf"))
        self.assertEqual(self.tentatives(), 0)

    def test_modules_communs(self):
        code = textwrap.dedent(f"""\
            import importlib, sys
            for m in {COMMUNS!r}:
                importlib.import_module("lumen_moteur." + m)
            import numpy as np
            from lumen_moteur import architectures, calcul
            from lumen_moteur.generateur import GenerateurLumen
            from lumen_moteur.serveur import Echantillonnage

            # enveloppe importée, MLX non ; hors du calcul mlx, qwen4exp passe par l'interface F (lot P4)
            assert architectures.classe("qwen4exp").calcul_interne == calcul.choisir().startswith("mlx")
            assert "mlx" not in calcul.disponibles(), calcul.disponibles()

            class Etat:
                def __init__(self, longueur=0, ids=()):
                    self.longueur, self.ids = longueur, list(ids)
                def copie(self):
                    return Etat(self.longueur, self.ids)

            class Suivant(architectures.Architecture):
                chemin, contexte_max, vocabulaire = "/faux.gguf", 4096, 10
                def charger(self, gguf, F, plan=None):
                    pass
                def etat_neuf(self):
                    return Etat()
                def avancer(self, ids, etat, images=None, *, tous_les_logits=False):
                    etat.longueur += len(ids)
                    etat.ids.extend(ids)
                    z = np.zeros((1, 10), np.float32)
                    z[0, (ids[-1] + 1) % 10] = 1
                    return z

            gen = GenerateurLumen(Suivant(), "faux", debut_reponse=9, journal=lambda *a: None)
            print(list(gen.generer([1, 9, 2], 4, Echantillonnage(temperature=0), {{7}})))
            print(sorted(m for m in sys.modules if m == "mlx" or m.startswith("mlx.")))
            """)
        r = self.lancer("-c", code)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.split("\n")[:2], ["[3, 4, 5, 6]", "[]"])
        self.assertEqual(self.tentatives(), 0)

    def test_tests_de_la_partie_commune(self):
        r = self.lancer("-m", "unittest", "test_gguf", "test_generateur", "test_serveur", "test_tokeniseur",
                        cwd=MOTEUR / "tests", timeout=300, vrai_home=True)
        self.assertEqual(r.returncode, 0, r.stderr[-3000:])
        self.assertTrue(r.stderr.splitlines()[-1].startswith("OK"), r.stderr[-3000:])
        if MODELE.exists():                              # sinon, les tests qui le lisent sont ignorés (avec raison)
            self.assertNotIn("skipped", r.stderr.splitlines()[-1], r.stderr[-3000:])
        self.assertEqual(self.tentatives(), 0)

    def test_qwen4exp_refuse_proprement_sans_mlx(self):
        """--modele d'un qwen4exp avec LUMEN_CALCUL=mlx : l'en-tête, le tokeniseur et le gabarit se lisent ; le
        chargement demande MLX et s'arrête avec un message clair (code 2), avant d'ouvrir le port. (Sans LUMEN_CALCUL,
        hors d'un Mac à puce Apple, qwen4exp se charge par l'interface F depuis le lot P4.)"""
        chemin = fabrique.fabriquer("qwen4exp", "Q8_0", Path(self._tmp.name) / "miniature", couches=1, intervalle=4,
                                    couches_ple=(), plongement=256)
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        r = self.lancer("-m", "lumen_moteur", "--modele", str(chemin), "--port", str(port), timeout=120,
                        extra={"LUMEN_CALCUL": "mlx"})
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertIn("Le moteur de Lumen ne peut pas lire", r.stderr)
        self.assertIn("MLX", r.stderr)
        self.assertNotIn("Traceback", r.stderr)
        self.assertEqual(self.tentatives(), 1)                       # MLX demandé au chargement seulement


class TestCacheExperts(unittest.TestCase):
    def test_lecture_par_le_lecteur(self):
        """cache_experts.py lit les experts par es.Lecteur : plus de fcntl ni d'os.preadv (absents sous Windows), ni de
        descripteurs à lui. tests/test_lecteur.py (TestMacOS) vérifie que le Lecteur fait sur Mac les mêmes appels
        système qu'avant : fcntl(fd, F_NOCACHE, 1) à l'ouverture, un seul preadv(fd, [destination], décalage)."""
        import ast

        arbre = ast.parse((MOTEUR / "lumen_moteur" / "cache_experts.py").read_text(encoding="utf-8"))
        modules = {a.name for n in ast.walk(arbre) if isinstance(n, ast.Import) for a in n.names}
        modules |= {n.module for n in ast.walk(arbre) if isinstance(n, ast.ImportFrom)}
        self.assertNotIn("fcntl", modules)
        self.assertIn("es.lecteur", modules)
        appels_os = {n.attr for n in ast.walk(arbre)
                     if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "os"}
        self.assertFalse(appels_os & {"preadv", "pread", "open", "close"}, appels_os)


class TestArret(unittest.TestCase):
    """__main__.preparer_arret : le serveur s'arrête proprement sur l'ordre du système."""

    def lancer(self, code: str) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, "-c", textwrap.dedent(code)], cwd=MOTEUR, capture_output=True,
                              text=True, encoding="utf-8", timeout=30,
                              env={**os.environ, "PYTHONIOENCODING": "utf-8"})   # Windows : sinon cp1252

    @unittest.skipUnless(hasattr(signal, "pthread_sigmask"), "Mac et Linux seulement : SIGTERM et sigwait")
    def test_sigterm(self):
        r = self.lancer("""\
            import os, signal, threading
            from lumen_moteur.__main__ import preparer_arret
            attendre = preparer_arret()
            threading.Timer(0.2, lambda: os.kill(os.getpid(), signal.SIGTERM)).start()   # comme Lumen
            attendre()
            print("arrêt")
            """)
        self.assertEqual((r.returncode, r.stdout.strip()), (0, "arrêt"), r.stderr)

    def test_voie_windows(self):
        """Sans pthread_sigmask (Windows) : Ctrl-C lève le drapeau attendu ; SIGTERM n'est jamais utilisé."""
        from lumen_moteur.__main__ import preparer_arret

        with mock.patch.object(signal, "signal") as installer:
            preparer_arret(posix=False)
        signaux = {appel.args[0] for appel in installer.call_args_list}
        self.assertIn(signal.SIGINT, signaux)
        self.assertNotIn(signal.SIGTERM, signaux)
        if hasattr(signal, "SIGBREAK"):
            self.assertIn(signal.SIGBREAK, signaux)
        r = self.lancer("""\
            import signal, threading
            from lumen_moteur.__main__ import preparer_arret
            attendre = preparer_arret(posix=False)
            # Ctrl-C : raise_signal passe par le gestionnaire de SIGINT, sur tous les systèmes ; sous Windows,
            # os.kill(pid, SIGINT) ne l'envoie pas, il termine le processus (TerminateProcess, code 2).
            threading.Timer(0.2, lambda: signal.raise_signal(signal.SIGINT)).start()
            attendre()
            print("arrêt")
            """)
        self.assertEqual((r.returncode, r.stdout.strip()), (0, "arrêt"), r.stderr)


if __name__ == "__main__":
    unittest.main()
