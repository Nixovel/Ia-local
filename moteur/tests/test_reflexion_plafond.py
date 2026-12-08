# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Plafond de réflexion et « Répondre directement » (serveur.py, generateur.py ; src/lib/reflexion.ts côté Lumen).

  TestInjection   le générateur lit des jetons imposés entre deux jetons : la suite est EXACTEMENT celle qu'aurait
                  donnée un prompt qui les contenait (même état), sans MTP, avec la vraie tête MTP et avec une tête
                  « oracle » ; max_tokens tenu ; rien d'imposé = sortie inchangée. Miniature qwen35 à poids aléatoires
                  (tests/fabrique.py) sur la référence NumPy ; jamais un vrai modèle.
  TestServeur     reflexion_max : la réflexion se referme pile au plafond, avec la phrase demandée puis « </think> »,
                  et la réponse suit dans la même génération ; /lumen/conclure (« Répondre directement ») fait de même
                  tout de suite, et répond « non appliqué » quand rien ne réfléchit ; un générateur sans injection (faux
                  générateur des tests) ou une réflexion déjà refermée par le modèle ne changent rien ; /props l'annonce.

Lancer : cd moteur && .venv/bin/python -m unittest tests.test_reflexion_plafond -v
"""
from __future__ import annotations

import gc
import json
import socket
import sys
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import fabrique  # noqa: E402
from test_mtp import TeteOracle  # noqa: E402
from lumen_moteur import architectures as A  # noqa: E402
from lumen_moteur import calcul  # noqa: E402
from lumen_moteur.gabarit import Gabarit  # noqa: E402
from lumen_moteur.generateur import GenerateurLumen  # noqa: E402
from lumen_moteur.gguf import ouvrir  # noqa: E402
from lumen_moteur.outils_appel.qwen35 import Decoupeur  # noqa: E402
from lumen_moteur.serveur import Echantillonnage, Serveur, _plafond_reflexion, servir  # noqa: E402
from lumen_moteur.tokeniseur import Tokeniseur  # noqa: E402

REF = calcul.charger("numpy")
SILENCE = dict(journal=lambda *a: None)


class _Miniature(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._dossier = tempfile.TemporaryDirectory(prefix="lumen-plafond-")
        cls.chemin = fabrique.fabriquer("qwen35", "Q8_0", cls._dossier.name, couches=8, rangs=6, tetes=6)
        cls.g = ouvrir(cls.chemin)
        cls.tok = Tokeniseur(cls.g.meta)

    @classmethod
    def tearDownClass(cls):
        gc.collect()
        cls.g.fermer()
        cls._dossier.cleanup()

    def arch(self):
        return A.ouvrir(self.g, REF, A.Plan(contexte=256, type_kv="f32"))


class TestInjection(_Miniature):
    def _generer(self, arch, ids, n, injection=None, mtp="auto", tete=None):
        gen = GenerateurLumen(arch, "mini", 256, mtp=mtp, **SILENCE)
        if tete is not None:
            vraie, arch.mtp = arch.mtp, tete
        try:
            return list(gen.generer(ids, n, Echantillonnage(temperature=0), set(), injection=injection))
        finally:
            if tete is not None:
                arch.mtp = vraie

    @staticmethod
    def _apres(appels: int, forces: list[int]):
        """Injection qui impose `forces` au `appels`-ième appel (une fois)."""
        etat = {"n": 0}

        def f():
            etat["n"] += 1
            return list(forces) if etat["n"] == appels else []
        return f

    def test_meme_suite_que_le_prompt(self):
        arch = self.arch()
        ids = np.random.default_rng(4).integers(0, arch.vocabulaire, 9).tolist()
        forces = np.random.default_rng(8).integers(0, arch.vocabulaire, 6).tolist()
        for mtp in ("non", "auto"):
            with self.subTest(mtp=mtp):
                sortie = self._generer(arch, ids, 30, self._apres(4, forces), mtp=mtp)
                j = next(k for k in range(len(sortie)) if sortie[k:k + len(forces)] == forces)
                self.assertGreaterEqual(j, 1)
                sans = self._generer(arch, ids, 30, mtp="non")
                self.assertEqual(sortie[:j], sans[:j])                  # avant : la génération normale
                suite = self._generer(arch, ids + sortie[:j] + forces, 30 - j - len(forces), mtp="non")
                self.assertEqual(sortie[j + len(forces):], suite)       # après : comme si le prompt les contenait
                self.assertEqual(len(sortie), 30)

    def test_tete_oracle(self):
        """Brouillons acceptés de toutes longueurs autour de l'injection : la suite reste celle du prompt."""
        arch = self.arch()
        ids = np.random.default_rng(6).integers(0, arch.vocabulaire, 9).tolist()
        forces = np.random.default_rng(9).integers(0, arch.vocabulaire, 4).tolist()
        avant = self._generer(arch, ids, 3, mtp="non")
        apres = self._generer(arch, ids + avant + forces, 25, mtp="non")
        vrai = avant + forces + apres
        oracle = TeteOracle(vrai, len(ids), {7, 8}, arch.vocabulaire)

        def f():                                                     # dès que les 3 premiers jetons sont rendus
            if f.fait or len(f.vus) < 3:
                return []
            f.fait = True
            return list(forces)
        f.fait, f.vus = False, []
        gen = GenerateurLumen(arch, "mini", 256, **SILENCE)
        vraie, arch.mtp = arch.mtp, oracle
        try:
            sortie = []
            for t in gen.generer(ids, len(vrai), Echantillonnage(temperature=0), set(), injection=f):
                sortie.append(t)
                f.vus.append(t)
        finally:
            arch.mtp = vraie
        j = next(k for k in range(len(sortie)) if sortie[k:k + len(forces)] == forces)
        self.assertEqual(sortie[:j], vrai[:j])
        suite = self._generer(arch, ids + sortie[:j] + forces, len(vrai) - j - len(forces), mtp="non")
        self.assertEqual(sortie[j + len(forces):], suite)

    def test_max_tokens_et_rien_impose(self):
        arch = self.arch()
        ids = np.random.default_rng(4).integers(0, arch.vocabulaire, 9).tolist()
        sans = self._generer(arch, ids, 12, mtp="non")
        self.assertEqual(self._generer(arch, ids, 12, lambda: [], mtp="non"), sans)
        forces = list(range(5, 25))                                  # plus que la place qui reste
        sortie = self._generer(arch, ids, 8, self._apres(3, forces), mtp="non")
        self.assertEqual(len(sortie), 8)
        self.assertEqual(sortie[:3], sans[:3])
        self.assertEqual(sortie[3:], forces[:5])


class FauxPenseur:
    """Générateur scripté : réfléchit (« idée » répété) jusqu'à ce qu'on lui impose des jetons, puis répond et s'arrête.
    `injection` : comme GenerateurLumen (attribut de classe), sauf si `sans_injection`."""
    nom, chemin_modele, reutilises, contexte = "faux", "/faux.gguf", 0, 4096
    injection = True

    def __init__(self, tok: Tokeniseur, ferme_seul: int | None = None, attente: threading.Event | None = None):
        self.tok, self.ferme_seul, self.attente = tok, ferme_seul, attente
        self.imposes: list[int] = []

    def generer(self, ids, max_jetons, ech, arret, injection=None):
        idee = self.tok.encoder(" idée")
        fin = self.tok.ids["<|im_end|>"]
        n = 0
        while n < max_jetons:
            for t in idee:
                yield t
                n += 1
                if self.attente is not None and n == 4:
                    self.attente.wait(5)                               # le temps que le test appelle /lumen/conclure
            if self.ferme_seul is not None and n >= self.ferme_seul:
                yield self.tok.ids["</think>"]                        # le modèle referme lui-même…
                n += 1
                if injection is not None:                              # … avant que le générateur ne demande
                    self.imposes = list(injection())
                break
            forces = injection() if injection is not None else []
            if forces:
                self.imposes = list(forces)
                for t in forces:
                    yield t
                    n += 1
                break
        for t in self.tok.encoder("Réponse."):
            yield t
        yield fin


def _port_libre() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class TestServeur(_Miniature):
    def serveur(self, gen) -> Serveur:
        return Serveur(gen, self.tok, Gabarit(self.g.meta), self.g.meta)

    def _produire(self, serveur: Serveur, plafond=(None, ""), max_jetons=400) -> tuple[str, str]:
        reflexion, texte = "", ""
        decoupe = Decoupeur(self.tok, True, None)                    # prompt fini par « <think> » : réflexion ouverte
        for ev in serveur._produire([1, 2, 3], max_jetons, Echantillonnage(temperature=0), decoupe, plafond=plafond):
            reflexion += ev.get("reflexion", "")
            texte += ev.get("texte", "")
        return reflexion, texte

    def test_plafond(self):
        gen = FauxPenseur(self.tok)
        serveur = self.serveur(gen)
        self.assertEqual(serveur.props()["lumen_reflexion"], {"plafond": True, "conclure": True})
        reflexion, texte = self._produire(serveur, (20, "Assez réfléchi : je réponds."))
        self.assertTrue(reflexion.endswith("Assez réfléchi : je réponds."), reflexion[-80:])
        self.assertEqual(texte, "Réponse.")
        self.assertIn(self.tok.ids["</think>"], gen.imposes)
        idees = reflexion.count("idée")
        self.assertGreaterEqual(idees, 20 // len(self.tok.encoder(" idée")))
        self.assertLessEqual(idees, 20 // len(self.tok.encoder(" idée")) + 1)
        # Phrase par défaut sans reflexion_fin ; sans plafond, rien d'imposé (le faux générateur réfléchit jusqu'au bout)
        reflexion, _ = self._produire(self.serveur(FauxPenseur(self.tok)), (10, ""))
        self.assertTrue(reflexion.endswith(Serveur.FIN_PLAFOND))
        sans = FauxPenseur(self.tok)
        reflexion, texte = self._produire(self.serveur(sans), (None, ""), max_jetons=60)
        self.assertEqual((sans.imposes, texte), ([], ""))                # jamais refermée : tout est réflexion
        self.assertNotIn(Serveur.FIN_PLAFOND, reflexion)

    def test_reflexion_deja_refermee(self):
        """Plafond atteint au dernier jeton de réflexion, puis le modèle referme lui-même avant que le générateur ne
        demande les jetons à imposer : rien n'est écrit en trop dans la réponse."""
        par_idee = len(self.tok.encoder(" idée"))
        gen = FauxPenseur(self.tok, ferme_seul=par_idee)
        reflexion, texte = self._produire(self.serveur(gen), (par_idee, "jamais écrit"))
        self.assertNotIn("jamais écrit", reflexion + texte)
        self.assertEqual((gen.imposes, texte), ([], "Réponse."))

    def test_generateur_sans_injection(self):
        class Ancien(FauxPenseur):
            injection = False
        gen = Ancien(self.tok)
        serveur = self.serveur(gen)
        self.assertEqual(serveur.props()["lumen_reflexion"], {"plafond": False, "conclure": False})
        reflexion, texte = self._produire(serveur, (8, "jamais écrit"), max_jetons=60)
        self.assertNotIn("jamais écrit", reflexion)
        self.assertEqual(serveur.conclure()["applique"], False)

    def test_conclure_par_http(self):
        """« Répondre directement » : POST /lumen/conclure pendant la réflexion d'une requête en flux."""
        attente = threading.Event()
        gen = FauxPenseur(self.tok, attente=attente)
        serveur = self.serveur(gen)
        port = _port_libre()
        http = servir(serveur, port=port)
        try:
            def post(chemin, corps):
                req = urllib.request.Request(f"http://127.0.0.1:{port}{chemin}", data=json.dumps(corps).encode(),
                                             headers={"Content-Type": "application/json"})
                return urllib.request.urlopen(req, timeout=30)
            self.assertEqual(json.load(post("/lumen/conclure", {})), {"applique": False, "raison": "aucune génération"})
            lus: dict[str, str] = {"reflexion": "", "texte": ""}

            def lire():
                corps = {"messages": [{"role": "user", "content": "bonjour"}], "stream": True, "temperature": 0}
                # Le gabarit de la fabrique n'ouvre pas la réflexion : on l'ouvre comme Qwen3.8 (prompt fini par <think>)
                serveur.analyseur.decoupeur = lambda prompt, outils: Decoupeur(self.tok, True, outils)
                for ligne in post("/v1/chat/completions", corps):
                    ligne = ligne.decode().strip()
                    if not ligne.startswith("data: {"):
                        continue
                    for c in json.loads(ligne[6:]).get("choices", []):
                        lus["reflexion"] += c["delta"].get("reasoning_content") or ""
                        lus["texte"] += c["delta"].get("content") or ""
            fil = threading.Thread(target=lire)
            fil.start()
            for _ in range(200):                                       # la génération a commencé
                if serveur._en_cours is not None:
                    break
                threading.Event().wait(0.01)
            r = json.load(post("/lumen/conclure", {"texte": "Je réponds tout de suite."}))
            attente.set()
            fil.join(10)
            self.assertEqual(r, {"applique": True})
            self.assertTrue(lus["reflexion"].endswith("Je réponds tout de suite."), lus["reflexion"][-60:])
            self.assertEqual(lus["texte"], "Réponse.")
            self.assertLessEqual(lus["reflexion"].count("idée"), 3)
        finally:
            http.shutdown()

    def test_lecture_de_la_requete(self):
        self.assertEqual(_plafond_reflexion({}), (None, ""))
        self.assertEqual(_plafond_reflexion({"reflexion_max": 1024, "reflexion_fin": " Fin. "}), (1024, "Fin."))
        self.assertEqual(_plafond_reflexion({"reflexion_max": "beaucoup"}), (None, ""))
        self.assertEqual(_plafond_reflexion({"reflexion_max": True}), (None, ""))
        self.assertEqual(_plafond_reflexion({"reflexion_max": 0})[0], None)
        self.assertEqual(len(_plafond_reflexion({"reflexion_max": 9, "reflexion_fin": "x" * 900})[1]), 400)


if __name__ == "__main__":
    unittest.main()
