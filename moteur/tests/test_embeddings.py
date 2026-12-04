# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Vérifie le service des plongements (lumen_moteur/embeddings.py, lot E1) sur la miniature nomic-bert
(tests/fabrique.py) et le backend de référence numpy : formats OpenAI (/v1/embeddings) et Ollama (/api/embed,
/lumen/api/embed), puis par HTTP (serveur.ServeurEmbeddings) et de bout en bout sur le vrai modèle ; jamais la puce
graphique.

  TestOpenAI      texte, liste, jetons ; base64 ; dimensions ; usage ; troncature sur demande ; refus (entrée vide ou
                  mélangée, encoding_format, dimensions, texte trop long au format de llama-server)
  TestOllama      texte, liste, "" et [] ; truncate vrai par défaut ; durées ; refus au format {"error": "…"}
  TestRepondre    statuts et corps d'erreur selon la route (400, 404, 503) ; nombres écrits au plus court ; JSON
  TestCharger     encodeur du processus, backend du processeur (LUMEN_CALCUL_EMBEDDINGS, préférences), refus d'un
                  modèle de discussion
  TestHttp        ServeurEmbeddings sur la miniature : les trois routes, /v1/models, /props ("embeddings": true), refus
                  de la discussion (400) et du réglage de mémoire (501)
  TestBoutEnBout  `python -m lumen_moteur --modele ~/.lumen/modeles/nomic-embed-text/modele.gguf` lancé à part sur un
                  port libre : /v1/embeddings et /api/embed contre les 20 vecteurs d'Ollama (R0), cosinus > 0,999 ;
                  sauté si le modèle ou ses vecteurs de référence manquent

Lancer : cd moteur && nice -n 19 .venv/bin/python -m unittest tests.test_embeddings -v
"""
from __future__ import annotations

import base64
import json
import os
import socket
import subprocess
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

import numpy as np

ICI = Path(__file__).resolve().parent
sys.path.insert(0, str(ICI))
sys.path.insert(0, str(ICI.parent))

import fabrique  # noqa: E402
from lumen_moteur import architectures as A  # noqa: E402
from lumen_moteur import calcul, embeddings  # noqa: E402
from lumen_moteur.catalogue import ModeleNonPrisEnCharge  # noqa: E402
from lumen_moteur.gguf import ouvrir  # noqa: E402
from lumen_moteur.serveur import ServeurEmbeddings, servir as servir_http  # noqa: E402

REF = calcul.charger("numpy")
_DOSSIER = tempfile.TemporaryDirectory(prefix="lumen-e1-route-")
DOSSIER = Path(_DOSSIER.name)
MINIATURE = fabrique.fabriquer("nomic-bert", "F16", DOSSIER)
TEXTES = ["Bonjour ! Je suis Lumen.", "The quick brown fox jumps over the lazy dog.", "café"]
MOTEUR = ICI.parent
VRAI = Path("~/.lumen/modeles/nomic-embed-text/modele.gguf").expanduser()
MESURES = sorted((MOTEUR / "mesures").glob("ollama-nomic-embed-text_latest-*.json"))
LONG = ("Le moteur de Lumen lit les modèles GGUF sur Mac, Windows et Linux : il décode les poids, applique "
        "l'attention, puis choisit le mot suivant.")


def tearDownModule():
    fabrique.ranger(_DOSSIER)                # miniatures encore projetées : sous Windows, elles ne s'effacent pas


def encodeur(**plan):
    return A.ouvrir(ouvrir(MINIATURE), REF, A.Plan(**plan))


ENC = encodeur()
COURT = encodeur(contexte=8)                     # pour les textes trop longs


def openai(requete, enc=ENC):
    return embeddings.servir(requete, route="/v1/embeddings", encodeur=enc)


def ollama(requete, enc=ENC, route="/api/embed"):
    return embeddings.servir(requete, route=route, encodeur=enc)


class TestOpenAI(unittest.TestCase):
    def test_texte_et_liste(self):
        r = openai({"model": "nomic-embed-text", "input": TEXTES[0]})
        self.assertEqual((r["object"], r["model"], len(r["data"])), ("list", "nomic-embed-text", 1))
        d = r["data"][0]
        self.assertEqual((d["object"], d["index"], len(d["embedding"])), ("embedding", 0, 256))
        attendu = ENC.encoder([TEXTES[0]])[0]
        self.assertTrue(np.array_equal(np.float32(d["embedding"]), attendu))
        n = len(ENC.jetons([TEXTES[0]])[0])
        self.assertEqual(r["usage"], {"prompt_tokens": n, "total_tokens": n})

        r = openai({"input": TEXTES})
        self.assertEqual([d["index"] for d in r["data"]], [0, 1, 2])
        self.assertTrue(np.array_equal(np.float32([d["embedding"] for d in r["data"]]), ENC.encoder(TEXTES)))
        self.assertEqual(r["usage"]["prompt_tokens"], sum(len(s) for s in ENC.jetons(TEXTES)))
        self.assertEqual(r["model"], ENC.nom)                # sans « model » : general.name du fichier
        self.assertTrue(ENC.nom)

    def test_jetons_pris_tels_quels(self):
        ids = ENC.jetons(TEXTES[:2])
        un = openai({"input": ids[0]})
        deux = openai({"input": ids})
        self.assertTrue(np.array_equal(np.float32(un["data"][0]["embedding"]), ENC.encoder_ids([ids[0]])[0]))
        self.assertTrue(np.array_equal(np.float32([d["embedding"] for d in deux["data"]]), ENC.encoder(TEXTES[:2])))
        self.assertEqual(deux["usage"]["prompt_tokens"], len(ids[0]) + len(ids[1]))

    def test_base64(self):
        r = openai({"input": TEXTES, "encoding_format": "base64"})
        for d, v in zip(r["data"], ENC.encoder(TEXTES)):
            self.assertTrue(np.array_equal(np.frombuffer(base64.b64decode(d["embedding"]), dtype="<f4"), v))

    def test_dimensions(self):
        r = openai({"input": TEXTES, "dimensions": 64})
        v = np.float64([d["embedding"] for d in r["data"]])
        self.assertEqual(v.shape, (3, 64))
        self.assertTrue(np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-6))
        plein = ENC.encoder(TEXTES).astype(np.float64)[:, :64]
        self.assertTrue(np.allclose(v, plein / np.linalg.norm(plein, axis=1, keepdims=True), atol=1e-6))

    def test_troncature_sur_demande(self):
        with self.assertRaises(embeddings.ErreurRequete) as e:
            openai({"input": LONG}, COURT)
        self.assertEqual((e.exception.statut, e.exception.champs["type"], e.exception.champs["n_ctx"]),
                         (400, "exceed_context_size_error", 8))
        r = openai({"input": LONG, "truncate": True}, COURT)
        self.assertEqual(r["usage"]["prompt_tokens"], 8)
        r = openai({"input": list(range(200, 220)), "truncate": True}, COURT)              # jetons : les 8 premiers
        self.assertTrue(np.array_equal(np.float32(r["data"][0]["embedding"]),
                                       COURT.encoder_ids([list(range(200, 208))])[0]))

    def test_refus(self):
        for requete, attendu in (({}, "input"), ({"input": ""}, "vide"), ({"input": []}, "vide"),
                                 ({"input": ["a", ""]}, "vide"), ({"input": 3}, "liste"),
                                 ({"input": ["a", 3]}, "mélange"), ({"input": [[1, 2], []]}, "mélange"),
                                 ({"input": [True, 2]}, "mélange"),
                                 ({"input": "a", "encoding_format": "hex"}, "base64"),
                                 ({"input": "a", "dimensions": 0}, "dimensions"),
                                 ({"input": "a", "dimensions": 257}, "dimensions"),
                                 ({"input": "a", "dimensions": "64"}, "dimensions"),
                                 ({"input": "a", "truncate": "oui"}, "booléen"),
                                 ({"input": [ENC.vocabulaire]}, "hors de"),
                                 ({"input": ["a"] * (embeddings.MAX_ENTREES + 1)}, "au plus")):
            with self.subTest(requete=str(requete)[:60]), self.assertRaises(embeddings.ErreurRequete) as e:
                openai(requete)
            self.assertEqual(e.exception.statut, 400)
            self.assertIn(attendu, str(e.exception))


class TestOllama(unittest.TestCase):
    def test_texte_et_liste(self):
        for route in ("/api/embed", "/lumen/api/embed"):
            r = ollama({"model": "nomic-embed-text", "input": TEXTES, "keep_alive": "5m", "options": {}}, route=route)
            self.assertEqual(set(r), {"model", "embeddings", "total_duration", "load_duration", "prompt_eval_count"})
            self.assertEqual(r["model"], "nomic-embed-text")
            self.assertTrue(np.array_equal(np.float32(r["embeddings"]), ENC.encoder(TEXTES)))
            self.assertEqual(r["prompt_eval_count"], sum(len(s) for s in ENC.jetons(TEXTES)))
            self.assertTrue(all(isinstance(r[k], int) and r[k] >= 0 for k in ("total_duration", "load_duration")))
        r = ollama({"input": TEXTES[2]})
        self.assertEqual(len(r["embeddings"]), 1)
        self.assertTrue(np.allclose(np.linalg.norm(np.float64(r["embeddings"]), axis=1), 1.0, atol=1e-6))

    def test_entree_vide(self):
        """Ollama accepte "" et [] (Lumen et outils/reference_ollama.py s'en servent pour charger ou décharger)."""
        for x in ("", []):
            r = ollama({"input": x})
            self.assertEqual((r["embeddings"], r["prompt_eval_count"]), ([], 0))
        self.assertEqual(len(ollama({"input": ["", "a"]})["embeddings"]), 2)               # [CLS] [SEP] seuls

    def test_truncate_vrai_par_defaut(self):
        r = ollama({"input": [LONG, "a"]}, COURT)
        self.assertEqual(r["prompt_eval_count"], 8 + 3)
        self.assertTrue(np.array_equal(np.float32(r["embeddings"][0]), COURT.encoder([LONG])[0]))
        with self.assertRaises(embeddings.ErreurRequete) as e:
            ollama({"input": [LONG], "truncate": False}, COURT)
        self.assertIn("exceeds maximum context length", str(e.exception))

    def test_dimensions_et_refus(self):
        r = ollama({"input": TEXTES[:1], "dimensions": 128})
        self.assertEqual(len(r["embeddings"][0]), 128)
        for requete in ({"input": [[1, 2]]}, {"input": ["a", 2]}, {"input": {"a": 1}},
                        {"input": "a", "dimensions": -1}):
            with self.subTest(requete=requete), self.assertRaises(embeddings.ErreurRequete):
                ollama(requete)


class TestRepondre(unittest.TestCase):
    def test_statuts_et_corps_d_erreur(self):
        statut, corps = embeddings.repondre({"input": "a"}, "/v1/embeddings", ENC)
        self.assertEqual((statut, len(corps["data"])), (200, 1))
        statut, corps = embeddings.repondre({"input": ""}, "/v1/embeddings", ENC)
        self.assertEqual(statut, 400)
        self.assertEqual((corps["error"]["code"], corps["error"]["type"]), (400, "invalid_request_error"))
        statut, corps = embeddings.repondre({"input": [LONG]}, "/v1/embeddings", COURT)
        self.assertEqual((statut, corps["error"]["type"], corps["error"]["n_ctx"]),
                         (400, "exceed_context_size_error", 8))
        statut, corps = embeddings.repondre({"input": 3}, "/api/embed", ENC)
        self.assertEqual(statut, 400)
        self.assertIsInstance(corps["error"], str)                                         # format d'Ollama
        statut, corps = embeddings.repondre(["a"], "/api/embed", ENC)
        self.assertEqual(statut, 400)
        self.assertEqual(embeddings.repondre({"input": "a"}, "/v1/autre", ENC)[0], 404)
        with mock.patch.dict(embeddings._ACTIF, encodeur=None):
            statut, corps = embeddings.repondre({"input": "a"}, "/api/embed")
        self.assertEqual(statut, 503)
        self.assertIn("aucun modèle d'embeddings", corps["error"])

    def test_json_et_nombres_au_plus_court(self):
        _, corps = embeddings.repondre({"input": TEXTES}, "/api/embed", ENC)
        texte = json.dumps(corps)
        relu = json.loads(texte)
        self.assertTrue(np.array_equal(np.float32(relu["embeddings"]), ENC.encoder(TEXTES)))   # exact en float32
        x = relu["embeddings"][0][0]
        self.assertEqual(repr(x), str(np.float32(x)))                                      # écrit comme Ollama


class TestCharger(unittest.TestCase):
    def tearDown(self):
        embeddings.decharger()

    def test_encodeur_du_processus(self):
        with mock.patch.dict(os.environ, {embeddings.VARIABLE: "numpy"}):
            enc = embeddings.charger(MINIATURE)
        self.assertIs(embeddings.actif(), enc)
        self.assertIs(enc.F, REF)
        self.assertTrue(enc.embeddings)
        r = embeddings.servir({"input": "a"}, route="/api/embed")
        self.assertEqual(r["model"], enc.nom)
        embeddings.decharger()
        self.assertIsNone(embeddings.actif())

    def test_backend_du_processeur(self):
        self.assertTrue(all(calcul.BACKENDS[n].puce == "cpu" for n in embeddings.PREFERENCES))
        self.assertIs(embeddings.choisir_calcul("numpy"), REF)
        essais = []

        def charger(nom):
            essais.append(nom)
            if nom != "numpy":
                raise calcul.CalculIndisponible(f"{nom} absent")
            return REF

        with mock.patch.dict(os.environ, {embeddings.VARIABLE: ""}), mock.patch.object(calcul, "charger", charger):
            self.assertIs(embeddings.choisir_calcul(), REF)
        self.assertEqual(essais, list(embeddings.PREFERENCES))

    def test_refus_d_un_modele_de_discussion(self):
        llama = fabrique.fabriquer("llama", "Q8_0", DOSSIER, gabarit="maison")
        with self.assertRaises(ModeleNonPrisEnCharge) as e:
            embeddings.charger(llama, REF)
        self.assertIn("pas un modèle d'embeddings", str(e.exception))
        self.assertIsNone(embeddings.actif())


def _port_libre() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _requete(base: str, route: str, corps=None) -> tuple[int, dict]:
    donnees = None if corps is None else json.dumps(corps).encode()
    req = urllib.request.Request(base + route, data=donnees, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        with e:
            return e.code, json.loads(e.read())


class TestHttp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.port = _port_libre()
        cls.http = servir_http(ServeurEmbeddings(ENC, "mini-nomic", ouvrir(MINIATURE).meta), port=cls.port)
        cls.base = f"http://127.0.0.1:{cls.port}"

    @classmethod
    def tearDownClass(cls):
        cls.http.shutdown()

    def test_routes(self):
        attendu = ENC.encoder(TEXTES)
        statut, r = _requete(self.base, "/v1/embeddings", {"input": TEXTES})
        self.assertEqual(statut, 200)
        self.assertTrue(np.array_equal(np.float32([d["embedding"] for d in r["data"]]), attendu))
        for route in ("/api/embed", "/lumen/api/embed"):
            statut, r = _requete(self.base, route, {"model": "mini", "input": TEXTES})
            self.assertEqual((statut, r["model"]), (200, "mini"))
            self.assertTrue(np.array_equal(np.float32(r["embeddings"]), attendu))
        statut, r = _requete(self.base, "/api/embed", {"input": 3})
        self.assertEqual(statut, 400)
        self.assertIsInstance(r["error"], str)

    def test_modeles_props_et_refus(self):
        _, props = _requete(self.base, "/props")
        self.assertEqual((props["embeddings"], props["embedding_length"], props["model_alias"], props["lumen_calcul"]),
                         (True, 256, "mini-nomic", "numpy"))
        self.assertEqual(props["default_generation_settings"], {"n_ctx": 512})
        _, modeles = _requete(self.base, "/v1/models")
        m = modeles["data"][0]
        self.assertEqual((m["id"], m["embeddings"], m["architecture"]["output_modalities"]),
                         ("mini-nomic", True, ["embedding"]))
        self.assertEqual(_requete(self.base, "/health"), (200, {"status": "ok"}))
        statut, r = _requete(self.base, "/v1/chat/completions", {"messages": [{"role": "user", "content": "salut"}]})
        self.assertEqual(statut, 400)
        self.assertIn("modèle d'embeddings : pas de discussion", r["error"]["message"])
        self.assertEqual(_requete(self.base, "/lumen/memoire", {"memoire": "econome"})[0], 501)
        self.assertEqual(_requete(self.base, "/v1/autre", {})[0], 404)


@unittest.skipUnless(VRAI.exists() and MESURES, "nomic-embed-text (~/.lumen/modeles) ou ses vecteurs de R0 absents")
class TestBoutEnBout(unittest.TestCase):
    """Le vrai moteur, lancé comme Lumen le lance, sur le processeur (LUMEN_CALCUL_EMBEDDINGS retiré : préférences du
    processeur), puis arrêté par SIGTERM (Ctrl+Pause sous Windows, où le test se contente de terminate)."""

    def test_vrai_serveur_contre_ollama(self):
        ref = json.loads(MESURES[-1].read_text(encoding="utf-8"))
        phrases = [v["phrase"] for v in ref["vecteurs"]]
        attendus = np.array([v["vecteur"] for v in ref["vecteurs"]], dtype=np.float64)
        port = _port_libre()
        env = {k: v for k, v in os.environ.items() if k not in (embeddings.VARIABLE, "LUMEN_CALCUL")}
        p = subprocess.Popen([sys.executable, "-m", "lumen_moteur", "--modele", str(VRAI), "--port", str(port)],
                             cwd=MOTEUR, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             encoding="utf-8")
        try:
            journal = []
            for ligne in p.stdout:
                journal.append(ligne)
                if ligne.startswith("Prêt"):
                    break
            self.assertTrue(journal and journal[-1].startswith("Prêt"), "".join(journal))
            self.assertIn("modèle d'embeddings", journal[-1])
            base = f"http://127.0.0.1:{port}"
            _, props = _requete(base, "/props")
            self.assertTrue(props["embeddings"])
            self.assertIn(props["lumen_calcul"], embeddings.PREFERENCES)                       # processeur
            statut, r = _requete(base, "/v1/embeddings", {"model": "nomic-embed-text", "input": phrases})
            self.assertEqual((statut, r["usage"]["prompt_tokens"]), (200, sum(v["jetons"] for v in ref["vecteurs"])))
            openai = np.float64([d["embedding"] for d in r["data"]])
            statut, r = _requete(base, "/api/embed", {"model": "nomic-embed-text", "input": phrases})
            self.assertEqual((statut, r["prompt_eval_count"]), (200, sum(v["jetons"] for v in ref["vecteurs"])))
            for v in (openai, np.float64(r["embeddings"])):
                cos = (v * attendus).sum(axis=1) / np.linalg.norm(v, axis=1) / np.linalg.norm(attendus, axis=1)
                self.assertGreater(float(cos.min()), 0.999, np.round(cos, 5))
            statut, r = _requete(base, "/v1/chat/completions", {"messages": [{"role": "user", "content": "salut"}]})
            self.assertEqual(statut, 400)
        finally:
            p.terminate()
            p.wait(timeout=30)
            p.stdout.close()


if __name__ == "__main__":
    unittest.main()
