# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""Vérifie le serveur avec un faux générateur qui récite un texte : réflexion, texte et appels d'outils."""
import json
import socket
import unittest
import urllib.error
import urllib.request

from lumen_moteur.gabarit import Gabarit
from lumen_moteur.gguf import ouvrir
from lumen_moteur.serveur import Serveur, lire_appel_outil, servir
from lumen_moteur.tokeniseur import Tokeniseur
from test_gguf import MODELE

OUTILS = [{"type": "function", "function": {"name": "meteo", "description": "Météo", "parameters": {
    "type": "object", "properties": {"ville": {"type": "string"}, "jours": {"type": "integer"}}, "required": ["ville"]}}}]


class FauxGenerateur:
    nom, contexte, chemin_modele, reutilises = "faux", 4096, "/faux.gguf", 0

    def __init__(self, tok: Tokeniseur):
        self.tok, self.texte = tok, ""

    def generer(self, ids, max_jetons, ech, arret):
        for n, i in enumerate(self.tok.encoder(self.texte)):
            if n >= max_jetons:
                return
            yield i


def _port_libre() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@unittest.skipUnless(MODELE.exists(), "modèle absent de cette machine")
class TestServeur(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        m = ouvrir(MODELE)
        cls.tok = Tokeniseur(m.meta)
        cls.gen = FauxGenerateur(cls.tok)
        cls.port = _port_libre()
        cls.http = servir(Serveur(cls.gen, cls.tok, Gabarit(m.meta), m.meta), port=cls.port)
        m.fermer()

    @classmethod
    def tearDownClass(cls):
        cls.http.shutdown()

    def _post(self, corps: dict):
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/chat/completions",
                                     data=json.dumps(corps).encode(), headers={"Content-Type": "application/json"})
        return urllib.request.urlopen(req, timeout=30)

    def test_lire_appel_outil(self):
        a = lire_appel_outil("<function=meteo>\n<parameter=ville>\nLyon\n</parameter>\n<parameter=jours>\n3\n</parameter>\n</function>", OUTILS)
        self.assertEqual(a, {"name": "meteo", "arguments": {"ville": "Lyon", "jours": 3}})

    def test_flux_reflexion_puis_outil(self):
        self.gen.texte = ("Il faut la météo.\n</think>\n\nJe regarde.\n\n<tool_call>\n<function=meteo>\n<parameter=ville>\nLyon\n"
                          "</parameter>\n</function>\n</tool_call><|im_end|>")
        corps = {"messages": [{"role": "user", "content": "Météo à Lyon ?"}], "tools": OUTILS, "stream": True,
                 "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "medium"}}
        reflexion, texte, appels, fin, usage = "", "", [], None, None
        with self._post(corps) as r:
            for ligne in r:
                ligne = ligne.decode().strip()
                if not ligne.startswith("data:") or ligne == "data: [DONE]":
                    continue
                ev = json.loads(ligne[5:])
                usage = ev.get("usage") or usage
                for c in ev["choices"]:
                    d = c["delta"]
                    reflexion += d.get("reasoning_content") or ""
                    texte += d.get("content") or ""
                    appels += d.get("tool_calls") or []
                    fin = c["finish_reason"] or fin
        self.assertEqual(reflexion, "Il faut la météo.")
        self.assertEqual(texte, "Je regarde.")
        self.assertEqual(len(appels), 1)
        self.assertEqual(appels[0]["function"]["name"], "meteo")
        self.assertEqual(json.loads(appels[0]["function"]["arguments"]), {"ville": "Lyon"})
        self.assertEqual(fin, "tool_calls")
        self.assertGreater(usage["prompt_tokens"], 100)          # le prompt contient la liste des outils

    def test_reponse_unique_sans_reflexion(self):
        self.gen.texte = "Bonjour ! Ça va très bien. 😊<|im_end|>"
        with self._post({"messages": [{"role": "user", "content": "Salut"}], "chat_template_kwargs": {"enable_thinking": False}}) as r:
            rep = json.loads(r.read())
        msg = rep["choices"][0]["message"]
        self.assertEqual(msg["content"], "Bonjour ! Ça va très bien. 😊")
        self.assertNotIn("reasoning_content", msg)
        self.assertEqual(rep["choices"][0]["finish_reason"], "stop")
        self.assertEqual(rep["usage"]["prompt_tokens"], len(self.tok.encoder(
            "<|im_start|>user\nSalut<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")))

    def test_routes_lues_par_lumen(self):
        for route in ("/v1/models", "/props", "/health"):
            with urllib.request.urlopen(f"http://127.0.0.1:{self.port}{route}", timeout=10) as r:
                self.assertEqual(r.status, 200)
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/props", timeout=10) as r:
            props = json.loads(r.read())
        self.assertIn("reasoning_effort", props["chat_template"])
        self.assertIs(props["embeddings"], False)

    def test_embeddings_dans_un_processus_de_discussion(self):
        """Les routes d'embeddings existent partout ; un processus de discussion y répond 503 (lot E1)."""
        for route, champ in (("/v1/embeddings", "message"), ("/api/embed", None)):
            req = urllib.request.Request(f"http://127.0.0.1:{self.port}{route}", data=b'{"input": "a"}',
                                         headers={"Content-Type": "application/json"})
            with self.assertRaises(urllib.error.HTTPError) as e:
                urllib.request.urlopen(req, timeout=10)
            with e.exception:
                self.assertEqual(e.exception.code, 503)
                erreur = json.loads(e.exception.read())["error"]
            self.assertIn("aucun modèle d'embeddings", erreur[champ] if champ else erreur)


if __name__ == "__main__":
    unittest.main()
