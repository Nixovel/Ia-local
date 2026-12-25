# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""Moteur rapide (lumen_moteur/rapide.py, moteur/rapide/serve/lumen.py), sans carte ni vrai modèle : quand il prend un
modèle, sa ligne de commande, son arrêt, le retour au moteur habituel, la fiche sans poids, et ce que Lumen lui demande."""
import io
import os
import signal
import socket
import sys
import tempfile
import threading
import time
import types
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

RACINE = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(RACINE / "outils"), str(RACINE / "rapide")]
from lumen_moteur import catalogue, rapide                               # noqa: E402
from lumen_moteur.gguf import ouvrir                                      # noqa: E402
from lumen_moteur.serveur import Echantillonnage                           # noqa: E402
import fabrique                                                           # noqa: E402
import fiche_rapide                                                       # noqa: E402
from serve import lumen                                                   # noqa: E402
from serve.models.deepseek41 import DeepseekTemplate                      # noqa: E402

FAUX = r'''
import http.server, json, os, sys, threading
if len(sys.argv) > 2: sys.exit(int(sys.argv[2]))
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(json.dumps({"loaded": True}).encode())
    def log_message(self, *a): pass
def parent():
    while os.read(0, 64): pass
    os._exit(0)
threading.Thread(target=parent, daemon=True).start()
http.server.HTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
'''


def port_libre():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Base(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(t.cleanup)
        self.d = Path(t.name)
        for p in (mock.patch.dict(os.environ, {"LUMEN_ETAT_DIR": str(self.d / "etat")}),
                  mock.patch.object(rapide, "octets_carte", lambda: 0)):
            p.start()
            self.addCleanup(p.stop)
        for v in ("LUMEN_RAPIDE", "LUMEN_RAPIDE_PAQUET", "LUMEN_RAPIDE_OPTIONS"):
            os.environ.pop(v, None)

    def modele(self, paquet=True):
        m = fabrique.fabriquer("qwen3", "Q8_0", self.d, gabarit="maison")
        if paquet:
            (self.d / "Modele.basalt").write_bytes(b"BASALT")
        programme = self.d / "basalt.exe"
        programme.write_bytes(b"")
        p = mock.patch.object(rapide, "PROGRAMME", programme)
        p.start()
        self.addCleanup(p.stop)
        return m


class TestChoix(Base):
    def test_paquet_du_dossier_le_plus_recent_ou_impose(self):
        m = self.modele()
        neuf = self.d / "Neuf.basalt"
        neuf.write_bytes(b"BASALT")
        os.utime(self.d / "Modele.basalt", (1, 1))
        self.assertEqual(rapide.paquet(m), neuf)
        with mock.patch.dict(os.environ, {"LUMEN_RAPIDE_PAQUET": str(self.d / "Modele.basalt")}):
            self.assertEqual(rapide.paquet(m), self.d / "Modele.basalt")
        with mock.patch.dict(os.environ, {"LUMEN_RAPIDE_PAQUET": str(self.d / "absent.basalt")}):
            self.assertIsNone(rapide.paquet(m))

    def test_raisons_de_ne_pas_servir(self):
        m = self.modele()
        self.assertIsNone(rapide.raison_absence(m))
        with mock.patch.dict(os.environ, {"LUMEN_RAPIDE": "non"}):
            self.assertIn("LUMEN_RAPIDE", rapide.raison_absence(m))
        with mock.patch.object(rapide, "octets_carte", lambda: None):
            self.assertIn("NVIDIA", rapide.raison_absence(m))
        with mock.patch.object(rapide, "PROGRAMME", self.d / "absent.exe"):
            self.assertIn("programme absent", rapide.raison_absence(m))
        (self.d / "Modele.basalt").unlink()
        self.assertIn(".basalt", rapide.raison_absence(m))

    def test_ligne_de_commande(self):
        m = self.modele()
        c = rapide.commande(str(m), "lumen-x", "127.0.0.1", 8081, 65536, "econome", "qwen4exp")
        for a, b in (("--alias", "lumen-x"), ("--port", "8081"), ("--max-context", "65536"), ("--ram-reserve-mib", "6144"),
                     ("--vision", "dynamic"), ("--kv", "int8"), ("--model", str(self.d / "Modele.basalt"))):
            self.assertEqual(c[c.index(a) + 1], b)
        self.assertNotIn("--vision", rapide.commande(str(m), "x", "h", 1, 1, "rapide", images=False))
        with mock.patch.dict(os.environ, {"LUMEN_RAPIDE_OPTIONS": "--a 1"}):
            self.assertEqual(rapide.commande(str(m), "x", "h", 1, 1, "rapide")[-2:], ["--a", "1"])

    def test_tirage_du_moteur_habituel(self):
        c = rapide.commande("m.gguf", "x", "h", 1, 1, "rapide")
        defaut = Echantillonnage()
        for option, valeur in (("--temperature", defaut.temperature), ("--top-p", defaut.top_p)):
            self.assertEqual(float(c[c.index(option) + 1]), valeur)

    def test_deepseek_meme_debut_avec_et_sans_reflexion(self):
        rendre = DeepseekTemplate().render
        outil = [{"name": "lire", "description": "Lit", "parameters": {"type": "object", "properties": {}}}]
        question = {"role": "user", "content": "Bonjour"}
        for outils in (None, outil):
            for messages in ([question], [{"role": "system", "content": "Sois bref."}, question]):
                sans = rendre(messages, tools=outils, enable_thinking=False)
                avec = rendre(messages, tools=outils, enable_thinking=True)
                self.assertIn("Reasoning Effort: 75 ", sans)
                self.assertEqual(sans, avec.removesuffix("<think>") + "</think>")

    def test_reglages_d_une_architecture(self):
        cle = "LUMEN_EPINGLE_MARGE_MIO"
        with mock.patch.dict(os.environ):
            os.environ.pop(cle, None)
            self.assertEqual(rapide.environnement("deepseek41")[cle], "512")
            self.assertNotIn(cle, rapide.environnement("qwen4exp"))
            os.environ[cle] = "2048"                          # le choix de l'utilisateur gagne
            self.assertEqual(rapide.environnement("deepseek41")[cle], "2048")


class TestVie(Base):
    def servir(self, code=None, puis=None):
        m, port = self.modele(), port_libre()
        (self.d / "faux.py").write_text(FAUX, encoding="utf-8")
        ligne = [sys.executable, str(self.d / "faux.py"), str(port)] + ([str(code)] if code is not None else [])
        sortie, erreurs = io.StringIO(), io.StringIO()
        if puis:
            threading.Thread(target=puis, args=(sortie,), daemon=True).start()
        with mock.patch.object(rapide, "commande", lambda *a, **k: ligne), redirect_stdout(sortie), redirect_stderr(erreurs):
            return rapide.servir(str(m), "lumen-x", "127.0.0.1", port, None, "rapide"), sortie.getvalue(), erreurs.getvalue()

    def test_pas_demarre_le_moteur_habituel_prend_le_relais(self):
        code, _, erreurs = self.servir(code=3)
        self.assertIsNone(code)
        self.assertIn("prend le relais", erreurs)

    def test_pret_puis_arret_propre(self):
        def arreter(sortie):
            fin = time.time() + 20
            while "Prêt en" not in sortie.getvalue() and time.time() < fin:
                time.sleep(0.05)
            signal.raise_signal(signal.SIGINT)
        code, sortie, _ = self.servir(puis=arreter)
        self.assertEqual(code, 0)
        self.assertIn("contexte", sortie)                    # « Prêt en N s … contexte N jetons » : lu par le pont
        self.assertIn("Arrêté en", sortie)

    def test_gabarit_du_modele_ecrit_pour_le_serveur(self):
        fichier, arch, contexte = rapide._gabarit_et_contexte(str(self.modele()), "lumen/x:1")
        self.assertEqual(arch, "qwen3")
        self.assertGreater(contexte, 0)
        self.assertIn("{", fichier.read_text(encoding="utf-8"))
        self.assertTrue(fichier.is_relative_to(self.d))


class TestFicheSansPoids(Base):
    def test_meme_en_tete_sans_poids(self):
        m = self.modele()
        f = fiche_rapide.ecrire(m, self.d / "Fiche.gguf")
        avant, apres = ouvrir(m), ouvrir(f)
        self.addCleanup(avant.fermer)
        self.addCleanup(apres.fermer)
        self.assertTrue(apres.meta.pop(rapide.CLE_SANS_POIDS))
        self.assertEqual({k: v for k, v in avant.meta.items() if not k.startswith("split.")}, apres.meta)
        self.assertEqual(len(apres.tenseurs), 0)
        self.assertTrue(rapide.sans_poids(f))
        self.assertFalse(rapide.sans_poids(m))
        with self.assertRaises(FileExistsError):             # jamais par-dessus un fichier
            fiche_rapide.ecrire(m, f)

    def test_catalogue(self):
        f = fiche_rapide.ecrire(self.modele(), self.d / "Fiche.gguf")
        e = catalogue._entete(f)
        self.assertTrue(e["pris_en_charge"], e["raison"])
        self.assertEqual(e["taille"], f.stat().st_size + 6)  # le paquet compte dans la taille du modèle
        self.assertIn(str(self.d / "Modele.basalt"), e["fichiers"])
        (self.d / "Modele.basalt").unlink()
        e = catalogue._entete(f)
        self.assertFalse(e["pris_en_charge"])
        self.assertIn("moteur rapide", e["raison"])


def routeur(*fiches):
    return types.SimpleNamespace(live=types.SimpleNamespace(lock=threading.Lock(), live=dict(enumerate(fiches))))


def fiche(etat="thinking", pense=True):
    return types.SimpleNamespace(state=etat, thinking=pense, answer_now=threading.Event(), fin="", conclusion="", suite="",
                                 rappel="")


class TestDemandesDeLumen(unittest.TestCase):
    def test_champs_de_la_requete(self):
        r = {"reflexion_max": "120", "reflexion_fin": "Je <|im_end|>réponds.", "lumen_socle": 3, "repeat_penalty": 1.1}
        lumen.preparer(r)
        self.assertEqual(r, {"reasoning_budget_tokens": 120, "lumen_fin": "Je réponds.", "repetition_penalty": 1.1})
        for illisible in ("beaucoup", True, 0, -1, None):
            r = {"reflexion_max": illisible}
            lumen.preparer(r)
            self.assertEqual(r, {})

    def test_conclure_et_rappeler(self):
        self.assertFalse(lumen.conclure(routeur(), {})["applique"])
        self.assertFalse(lumen.conclure(routeur(fiche("answering")), {})["applique"])
        f = fiche()
        self.assertTrue(lumen.rappeler(routeur(f), {"texte": "Pense à BANANE."})["applique"])
        self.assertEqual(f.rappel, "Pense à BANANE.")
        self.assertTrue(lumen.conclure(routeur(fiche("finished"), f), {"suite": "En bref,"})["applique"])
        self.assertTrue(f.answer_now.is_set())
        self.assertEqual((f.conclusion, f.suite), (lumen.FIN_CONCLURE, "En bref,"))
        self.assertFalse(lumen.rappeler(routeur(f), {"texte": "trop tard"})["applique"])

    def test_phrase_de_fermeture(self):
        f = fiche()
        self.assertIsNone(lumen.fermeture(f, False, False, "</think>"))
        f.fin, f.conclusion = "Plafond.", "Demandé."
        self.assertEqual(lumen.fermeture(f, False, False, "</think>"), "\n\nPlafond.\n</think>")
        self.assertEqual(lumen.fermeture(f, True, False, "</think>"), "\n\nDemandé.\n</think>")
        self.assertIsNone(lumen.fermeture(f, True, True, "</think>"))

    def test_refus_dans_les_mots_que_lumen_reconnait(self):
        e = lumen.refus_contexte(types.SimpleNamespace(prompt=70000, context=65536), 1)["error"]
        self.assertEqual(e["type"], "exceed_context_size_error")
        self.assertIn("exceeds the available context size (65536 tokens)", e["message"])


if __name__ == "__main__":
    unittest.main()
