# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""Téléchargement depuis Hugging Face (telechargement.py) et préparation des modèles (preparation.py), sans réseau :
un faux Hugging Face local (http.server dans un fil : API de l'arbre, /resolve/ qui redirige vers un faux CDN gérant
Range et HEAD, et qui sait couper la connexion au milieu d'un fichier), une fausse arborescence ~/.ollama (manifests/
et manifests-v2/) et de minuscules faux GGUF, le tout dans des dossiers temporaires. Ni MLX ni puce graphique.

Lancer : .venv/bin/python -m unittest tests.test_telechargement -v
"""
from __future__ import annotations

import errno
import hashlib
import json
import os
import random
import re
import shutil
import socket
import ssl
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from collections import namedtuple
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock
from urllib.parse import quote, unquote, urlsplit

from lumen_moteur import preparation
from lumen_moteur import telechargement as tl
from lumen_moteur.catalogue import COMMUNS, GDN, GLOBAUX
from lumen_moteur.telechargement import ErreurTelechargement, Fichier

ICI = Path(__file__).resolve().parent.parent
SANS_PROXY = {"no_proxy": "127.0.0.1,localhost", "NO_PROXY": "127.0.0.1,localhost"}
# Comme Lumen lance ses commandes Python (agent/bibliotheque.ts, PYTHON_UTF8) : sinon, sous Windows, une sortie
# redirigée suit la page de code ANSI (cp1252), où « ✓ », « ✗ » ou « ≈ » n'existent pas.
UTF8 = {"PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}


# ---------- faux GGUF

def _chaine(s: str) -> bytes:
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def _valeur(v) -> bytes:
    if isinstance(v, bool):
        return struct.pack("<I?", 7, v)
    if isinstance(v, int):
        return struct.pack("<II", 4, v)
    if isinstance(v, str):
        return struct.pack("<I", 8) + _chaine(v)
    if all(isinstance(x, str) for x in v):
        return struct.pack("<IIQ", 9, 8, len(v)) + b"".join(_chaine(x) for x in v)
    return struct.pack("<IIQ", 9, 4, len(v)) + b"".join(struct.pack("<I", x) for x in v)


def faux_gguf(meta: dict, tenseurs=(), remplissage: int = 0, graine: int = 0) -> bytes:
    """Minuscule GGUF v3 : les paires `meta`, des tenseurs F32 d'un élément, puis `remplissage` octets sans rôle."""
    corps = b"GGUF" + struct.pack("<IQQ", 3, len(tenseurs), len(meta))
    for k, v in meta.items():
        corps += _chaine(k) + _valeur(v)
    for i, nom in enumerate(tenseurs):
        corps += _chaine(nom) + struct.pack("<IQIQ", 1, 1, 0, 32 * i)
    corps += b"\0" * (-len(corps) % 32)
    corps += b"".join(struct.pack("<f", 1.0) + b"\0" * 28 for _ in tenseurs)
    return corps + random.Random(graine).randbytes(remplissage)


GABARIT_QWEN = ("{%- if tools %}<|im_start|>system\n# Tools {{ tools }}<tool_call></tool_call>{%- endif %}"
                "{%- for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{%- endfor %}")


def llama(nom: str = "Faux", remplissage: int = 0, graine: int = 0, **meta) -> bytes:
    return faux_gguf({"general.architecture": "llama", "general.name": nom, "llama.context_length": 4096,
                      "tokenizer.chat_template": GABARIT_QWEN, **meta}, remplissage=remplissage, graine=graine)


def qwen4exp_moe() -> bytes:
    """En-tête qwen4exp complet pour une couche (GDN) : catalogue.diagnostic l'accepte ; 8 experts."""
    meta = {"general.architecture": "qwen4exp", "general.name": "Faux Flash", "qwen4exp.block_count": 1,
            "qwen4exp.full_attention_interval": 4, "qwen4exp.context_length": 4096, "qwen4exp.expert_count": 8,
            "qwen4exp.expert_used_count": 2, "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "qwen35"}
    return faux_gguf(meta, [f"blk.0.{c}.weight" for c in COMMUNS + GDN] + list(GLOBAUX))


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# ---------- faux Hugging Face

class _Serveur(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):          # connexions coupées exprès : pas de trace
        pass


class _Gestionnaire(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_HEAD(self):
        self._servir(corps=False)

    def do_GET(self):
        self._servir(corps=True)

    def _erreur(self, code: int, code_hf: str | None, message: str) -> None:
        corps = json.dumps({"error": message}).encode()
        self.send_response(code)
        if code_hf:
            self.send_header("X-Error-Code", code_hf)
        self.send_header("X-Error-Message", message)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(corps)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(corps)

    def _servir(self, corps: bool) -> None:
        f = self.server.faux
        chemin = unquote(urlsplit(self.path).path)
        f.requetes.append({"methode": self.command, "chemin": chemin, "range": self.headers.get("Range"),
                           "jeton": self.headers.get("Authorization"), "hote": self.headers.get("Host")})
        if m := re.fullmatch(r"/api/models/([^/]+/[^/]+)/tree/main", chemin):
            return self._liste(m.group(1))
        if m := re.fullmatch(r"/([^/]+/[^/]+)/resolve/main/(.+)", chemin):
            depot, p = m.groups()
            if depot in f.proteges:
                return self._erreur(401, "GatedRepo", f"Access to model {depot} is restricted.")
            if p not in f.depots.get(depot, {}):
                return self._erreur(404, "EntryNotFound", "Entry not found")
            self.send_response(302)
            self.send_header("Location", f"http://{f.hote_cdn}:{f.port}/cdn/{depot}/{quote(p)}")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if m := re.fullmatch(r"/cdn/([^/]+/[^/]+)/(.+)", chemin):
            return self._fichier(*m.groups(), corps=corps)
        self._erreur(404, None, "not found")

    def _liste(self, depot: str) -> None:
        f = self.server.faux
        if depot not in f.depots:
            return self._erreur(401, None, "Invalid username or password.")
        entrees, dossiers = [], set()
        for chemin, donnees in sorted(f.depots[depot].items()):
            parties = chemin.split("/")
            dossiers.update("/".join(parties[:i]) for i in range(1, len(parties)))
            e = {"type": "file", "oid": "0" * 40, "size": len(donnees), "path": chemin}
            if chemin.endswith(".gguf"):
                e["lfs"] = {"oid": "f" * 64 if (depot, chemin) in f.sha_faux else sha(donnees), "size": len(donnees),
                            "pointerSize": 134}
            entrees.append(e)
        entrees = [{"type": "directory", "oid": "0" * 40, "size": 0, "path": d} for d in sorted(dossiers)] + entrees
        corps = json.dumps(entrees).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(corps)))
        self.end_headers()
        self.wfile.write(corps)

    def _fichier(self, depot: str, chemin: str, corps: bool) -> None:
        f = self.server.faux
        donnees = f.depots.get(depot, {}).get(chemin)
        if donnees is None:
            return self._erreur(404, "EntryNotFound", "Entry not found")
        debut, plage = 0, self.headers.get("Range")
        if plage:
            debut = int(re.fullmatch(r"bytes=(\d+)-", plage).group(1))
            if debut >= len(donnees):
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{len(donnees)}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {debut}-{len(donnees) - 1}/{len(donnees)}")
        else:
            self.send_response(200)
        reste = donnees[debut:]
        self.send_header("Content-Length", str(len(reste)))
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()
        if not corps:
            return
        if f.coupures.get(chemin, 0) > 0:                          # coupure au milieu, comme sur une ligne fragile
            f.coupures[chemin] -= 1
            self.wfile.write(reste[: max(1, len(reste) // 2)])
            self.close_connection = True
            self.connection.shutdown(socket.SHUT_RDWR)
            return
        self.wfile.write(reste)


class FauxHF:
    """Faux Hugging Face sur 127.0.0.1 : depots[depot][chemin] = octets ; sha_faux, coupures, proteges à régler."""

    def __init__(self):
        self.serveur = _Serveur(("127.0.0.1", 0), _Gestionnaire)
        self.serveur.faux = self
        self.port = self.serveur.server_address[1]
        self.base = f"http://127.0.0.1:{self.port}"
        self.vider()
        threading.Thread(target=self.serveur.serve_forever, daemon=True).start()

    def vider(self) -> None:
        self.depots, self.sha_faux, self.coupures, self.proteges = {}, set(), {}, set()
        self.requetes, self.hote_cdn = [], "127.0.0.1"

    def cdn(self) -> list[dict]:
        return [r for r in self.requetes if r["chemin"].startswith("/cdn/")]

    def arreter(self) -> None:
        self.serveur.shutdown()
        self.serveur.server_close()


# ---------- base commune : dossiers temporaires, jamais de vraie calibration

class AvecDossier(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        for cible, valeur in ((preparation, ("DOSSIER_PROFILS", self.tmp / "profils")),
                              (preparation, ("JOURNAUX", self.tmp / "journaux")),
                              (preparation, ("BIBLIOTHEQUE", self.tmp / "bibliotheque")),
                              (tl, ("DOSSIER_MODELES", self.tmp / "bibliotheque"))):
            p = mock.patch.object(cible, valeur[0], valeur[1])
            p.start()
            self.addCleanup(p.stop)
        self.lanceur = mock.patch.object(preparation, "_lancer_calibration",
                                         side_effect=AssertionError("calibration lancée sans le vouloir"))
        self.lancer = self.lanceur.start()
        self.addCleanup(self.lanceur.stop)
        (self.tmp / "profils").mkdir()


# ---------- la source et le choix des fichiers

GEMMA = ["gemma-3-4b-it-BF16.gguf", "gemma-3-4b-it-Q2_K.gguf", "gemma-3-4b-it-Q2_K_L.gguf", "gemma-3-4b-it-Q4_K_M.gguf",
         "gemma-3-4b-it-Q8_0.gguf", "gemma-3-4b-it-UD-Q2_K_XL.gguf", "gemma-3-4b-it-UD-Q4_K_XL.gguf",
         "gemma-3-4b-it-IQ4_XS.gguf", "mmproj-BF16.gguf", "mmproj-F16.gguf", "mmproj-F32.gguf", "README.md"]


def liste(noms, taille: int = 100) -> list[Fichier]:
    return [Fichier(n, taille, "a" * 64 if n.endswith(".gguf") else None) for n in noms]


class TestSource(unittest.TestCase):
    def test_syntaxes(self):
        a = tl.analyser_source
        s = a("hf.co/unsloth/gemma-3-4b-it-GGUF:Q4_K_M")
        self.assertEqual((s.depot, s.revision, s.chemin, s.etiquette), ("unsloth/gemma-3-4b-it-GGUF", "main", None,
                                                                        "Q4_K_M"))
        self.assertIsNone(a("huggingface.co/unsloth/gemma-3-4b-it-GGUF").etiquette)
        self.assertIsNone(a("unsloth/gemma-3-4b-it-GGUF:latest").etiquette)
        self.assertEqual(a("unsloth/gemma-3-4b-it-GGUF:q8_0").etiquette, "q8_0")
        s = a("https://huggingface.co/unsloth/gemma-3-4b-it-GGUF/resolve/main/gemma-3-4b-it-Q8_0.gguf?download=true")
        self.assertEqual((s.depot, s.revision, s.chemin), ("unsloth/gemma-3-4b-it-GGUF", "main",
                                                           "gemma-3-4b-it-Q8_0.gguf"))
        s = a("https://huggingface.co/unsloth/Qwen3-235B-A22B-GGUF/blob/abc123/Q4_K_M/Qwen3-235B-A22B-Q4_K_M-00001-of"
              "-00003.gguf")
        self.assertEqual((s.revision, s.chemin), ("abc123", "Q4_K_M/Qwen3-235B-A22B-Q4_K_M-00001-of-00003.gguf"))
        self.assertEqual(a("unsloth/gemma-3-4b-it-GGUF", "gemma-3-4b-it-Q2_K.gguf").chemin, "gemma-3-4b-it-Q2_K.gguf")
        self.assertEqual(a("unsloth/gemma-3-4b-it-GGUF/sous/x.gguf").chemin, "sous/x.gguf")
        for faux in ("https://example.com/a/b/resolve/main/x.gguf", "pas-un-depot", "hf.co/seul", "../x/y"):
            with self.assertRaises(ErreurTelechargement, msg=faux):
                a(faux)


class TestChoix(unittest.TestCase):
    def nom(self, choix) -> list[str]:
        return [f.nom for f in choix.modele]

    def test_etiquette(self):
        fichiers = liste(GEMMA)
        c = tl.choisir
        self.assertEqual(self.nom(c(fichiers, etiquette="q4_k_m")), ["gemma-3-4b-it-Q4_K_M.gguf"])
        self.assertEqual(self.nom(c(fichiers, etiquette="Q2_K")), ["gemma-3-4b-it-Q2_K.gguf"])   # pas Q2_K_L ni UD-…
        self.assertEqual(self.nom(c(fichiers, etiquette="ud-q2_k_xl")), ["gemma-3-4b-it-UD-Q2_K_XL.gguf"])
        self.assertEqual(self.nom(c(fichiers)), ["gemma-3-4b-it-Q4_K_M.gguf"])                  # défaut : Q4_K_M
        self.assertEqual(self.nom(c(fichiers, chemin="Q8_0")), ["gemma-3-4b-it-Q8_0.gguf"])     # --fichier Q8_0
        with self.assertRaisesRegex(ErreurTelechargement, "Q9_9"):
            c(fichiers, etiquette="Q9_9", depot="unsloth/gemma-3-4b-it-GGUF")
        with self.assertRaisesRegex(ErreurTelechargement, "aucun fichier GGUF"):
            c(liste(["README.md", "model.safetensors"]), depot="x/y")
        sans_q4 = liste(["a-Q8_0.gguf", "a-BF16.gguf"])
        self.assertEqual(self.nom(c(sans_q4)), ["a-Q8_0.gguf"])

    def test_morceaux_regroupes(self):
        noms = [f"Q4_K_M/Gros-Q4_K_M-0000{i}-of-00003.gguf" for i in (3, 1, 2)] + ["Q8_0/Gros-Q8_0.gguf"]
        choix = tl.choisir(liste(noms), etiquette="Q4_K_M")
        self.assertEqual(self.nom(choix), [f"Gros-Q4_K_M-0000{i}-of-00003.gguf" for i in (1, 2, 3)])
        choix = tl.choisir(liste(noms), chemin="Gros-Q4_K_M-00002-of-00003.gguf")     # un morceau : tout le modèle
        self.assertEqual(len(choix.modele), 3)
        with self.assertRaisesRegex(ErreurTelechargement, "00002-of-00003"):
            tl.choisir(liste([n for n in noms if "00002-of" not in n]), etiquette="Q4_K_M", depot="x/gros")

    def test_choix_mmproj(self):
        v = tl.choisir_vision
        self.assertEqual(v(liste(GEMMA)).nom, "mmproj-F16.gguf")
        self.assertEqual(v(liste(["mmproj-F32.gguf", "mmproj-BF16.gguf"])).nom, "mmproj-BF16.gguf")
        self.assertEqual(v(liste(["mmproj-model-f32.gguf", "mmproj-model-q8_0.gguf"])).nom, "mmproj-model-q8_0.gguf")
        self.assertIsNone(v(liste(["a-Q4_K_M.gguf"])))
        # le projecteur du dossier du modèle passe avant celui d'un autre dossier
        noms = ["Q4/m-Q4_K_M.gguf", "Q4/mmproj-BF16.gguf", "mmproj-F16.gguf", "Q8/mmproj-F16.gguf"]
        choix = tl.choisir(liste(noms), etiquette="Q4_K_M")
        self.assertEqual(choix.vision.chemin, "Q4/mmproj-BF16.gguf")
        self.assertIsNone(tl.choisir(liste(noms), etiquette="Q4_K_M", vision=False).vision)


# ---------- téléchargements à travers le faux Hugging Face

class TestTelechargement(AvecDossier):
    @classmethod
    def setUpClass(cls):
        cls.env = mock.patch.dict(os.environ, SANS_PROXY)
        cls.env.start()
        cls.hf = FauxHF()

    @classmethod
    def tearDownClass(cls):
        cls.hf.arreter()
        cls.env.stop()

    def setUp(self):
        super().setUp()
        self.hf.vider()
        self.evenements: list[dict] = []

    def telecharger(self, source: str, **kw):
        reglages = {"base": self.hf.base, "jeton": "", "attente": 0.01, "intervalle": 0.0, "marge": 0, "delai": 5}
        reglages.update(kw)
        return tl.telecharger(source, signaler=lambda ev, **c: self.evenements.append({"evenement": ev, **c}),
                              **reglages)

    def types(self) -> list[str]:
        return [e["evenement"] for e in self.evenements]

    def test_reprise_apres_coupure(self):
        donnees = llama(remplissage=300_000, graine=1)
        self.hf.depots["test/petit-GGUF"] = {"petit-Q4_K_M.gguf": donnees}
        self.hf.coupures["petit-Q4_K_M.gguf"] = 2
        r = self.telecharger("hf.co/test/petit-GGUF:Q4_K_M", dossier=self.tmp / "m")
        self.assertEqual((self.tmp / "m" / "petit-Q4_K_M.gguf").read_bytes(), donnees)
        self.assertFalse((self.tmp / "m" / "petit-Q4_K_M.gguf.part").exists())
        n = len(donnees)
        self.assertEqual([q["range"] for q in self.hf.cdn()], [None, f"bytes={n // 2}-", f"bytes={n // 2 + (n - n // 2) // 2}-"])
        self.assertEqual(self.types().count("nouvel_essai"), 2)
        verif = next(e for e in self.evenements if e["evenement"] == "verification")
        self.assertTrue(verif["ok"])
        self.assertEqual(verif["sha256"], sha(donnees))
        # llama est acceptée partout (Mac : créneau puce ; PC : juste sur ggml-cpu), mais ce faux GGUF n'a pas de
        # tokeniseur : refusé pour cela, avec la raison
        self.assertEqual(r["etat"], "non_pris_en_charge")
        self.assertIn("tokeniseur « None » non pris en charge", r["raison"])

    def test_reprise_d_un_part_existant(self):
        donnees = llama(remplissage=200_000, graine=2)
        self.hf.depots["test/petit-GGUF"] = {"petit-Q4_K_M.gguf": donnees}
        (self.tmp / "m").mkdir()
        (self.tmp / "m" / "petit-Q4_K_M.gguf.part").write_bytes(donnees[:123_456])
        self.telecharger("test/petit-GGUF:Q4_K_M", dossier=self.tmp / "m")
        self.assertEqual((self.tmp / "m" / "petit-Q4_K_M.gguf").read_bytes(), donnees)
        self.assertEqual([q["range"] for q in self.hf.cdn()], ["bytes=123456-"])
        reprise = next(e for e in self.evenements if e["evenement"] == "reprise")
        self.assertEqual(reprise["octets_fichier"], 123_456)
        debut = next(e for e in self.evenements if e["evenement"] == "debut")
        self.assertEqual(debut["deja"], 123_456)

    def test_sha_faux_refuse(self):
        donnees = llama(remplissage=50_000)
        self.hf.depots["test/abime-GGUF"] = {"abime-Q4_K_M.gguf": donnees}
        self.hf.sha_faux.add(("test/abime-GGUF", "abime-Q4_K_M.gguf"))
        with self.assertRaises(ErreurTelechargement) as e:
            self.telecharger("hf.co/test/abime-GGUF", dossier=self.tmp / "m")
        self.assertIn("SHA-256", str(e.exception))
        self.assertIn("refusé", str(e.exception))
        self.assertEqual(list((self.tmp / "m").iterdir()), [])            # ni le fichier ni son .part
        self.assertFalse(next(e for e in self.evenements if e["evenement"] == "verification")["ok"])

    def test_manque_de_place(self):
        self.hf.depots["test/gros-GGUF"] = {"gros-Q4_K_M.gguf": llama(remplissage=10_000)}
        Usage = namedtuple("Usage", "total used free")
        with mock.patch.object(tl.shutil, "disk_usage", return_value=Usage(10**12, 10**12 - 5000, 5000)):
            with self.assertRaisesRegex(ErreurTelechargement, "Pas assez de place"):
                self.telecharger("hf.co/test/gros-GGUF", dossier=self.tmp / "m")
        self.assertEqual(self.hf.cdn(), [])                               # rien n'a commencé
        self.assertFalse((self.tmp / "m").exists())

    def test_protege_et_introuvable(self):
        self.hf.depots["meta/protege"] = {"protege-Q4_K_M.gguf": llama()}
        self.hf.proteges.add("meta/protege")
        with self.assertRaises(ErreurTelechargement) as e:
            self.telecharger("hf.co/meta/protege:Q4_K_M", dossier=self.tmp / "m")
        self.assertIn("protégé", str(e.exception))
        self.assertIn("HF_TOKEN", str(e.exception))
        with self.assertRaisesRegex(ErreurTelechargement, "introuvable"):
            self.telecharger("hf.co/personne/rien:Q4_K_M", dossier=self.tmp / "m2")

    def test_jeton_reserve_a_hugging_face(self):
        self.hf.depots["test/petit-GGUF"] = {"petit-Q4_K_M.gguf": llama(remplissage=1000)}
        self.hf.hote_cdn = "localhost"                                    # le CDN est un autre hôte
        self.telecharger("hf.co/test/petit-GGUF", dossier=self.tmp / "m", jeton="jeton-de-test")
        resolve = [q for q in self.hf.requetes if "/resolve/" in q["chemin"]]
        self.assertEqual(resolve[0]["jeton"], "Bearer jeton-de-test")
        self.assertEqual([q["jeton"] for q in self.hf.cdn()], [None])

    def test_morceaux_vision_et_fiche(self):
        morceaux = [llama(remplissage=20_000, graine=3),
                    faux_gguf({"split.no": 1}, remplissage=30_000, graine=4)]
        vision = faux_gguf({"general.architecture": "clip"}, remplissage=5000, graine=5)
        self.hf.depots["test/gros-GGUF"] = {
            "Q4_K_M/Gros-Q4_K_M-00001-of-00002.gguf": morceaux[0], "Q4_K_M/Gros-Q4_K_M-00002-of-00002.gguf": morceaux[1],
            "Q8_0/Gros-Q8_0.gguf": llama(), "mmproj-F16.gguf": vision, "mmproj-BF16.gguf": vision + b"x",
            "README.md": b"# Gros"}
        r = self.telecharger("hf.co/test/gros-GGUF:q4_k_m")
        dossier = self.tmp / "bibliotheque" / "gros-q4_k_m"               # ~/.lumen/modeles/<nom>/ par défaut
        self.assertEqual(r["dossier"], str(dossier))
        self.assertEqual(sorted(p.name for p in dossier.iterdir()),
                         ["Gros-Q4_K_M-00001-of-00002.gguf", "Gros-Q4_K_M-00002-of-00002.gguf", "lumen.json",
                          "mmproj-F16.gguf"])
        fiche = json.loads((dossier / "lumen.json").read_text())
        self.assertEqual(fiche["identifiant"], "hf.co/test/gros-GGUF:q4_k_m")
        self.assertEqual(fiche["fichiers"], ["Gros-Q4_K_M-00001-of-00002.gguf", "Gros-Q4_K_M-00002-of-00002.gguf"])
        self.assertEqual(fiche["vision"], "mmproj-F16.gguf")
        self.assertEqual(fiche["sha256"]["Gros-Q4_K_M-00002-of-00002.gguf"], sha(morceaux[1]))
        self.assertEqual(fiche["verification"]["etat"], "faite")
        self.assertEqual(fiche["source"]["depot"], "test/gros-GGUF")
        self.assertEqual(fiche["taille"], len(morceaux[0]) + len(morceaux[1]))
        # Même format que /api/pull d'Ollama (src/lib/pull.ts) : status partout, total et completed en progression
        self.assertTrue(all("status" in e for e in self.evenements))
        self.assertEqual(self.evenements[0]["status"], "pulling manifest")
        self.assertEqual(self.evenements[-1]["status"], "success")
        prog = [e for e in self.evenements if e["evenement"] == "progression"]
        self.assertTrue(all(e["status"].startswith("pulling ") and e["digest"].startswith("sha256:") for e in prog))
        total = sum(len(b) for b in morceaux) + len(vision)
        self.assertEqual((prog[-1]["completed"], prog[-1]["total"]), (total, total))
        self.assertTrue(all(a["completed"] <= b["completed"] for a, b in zip(prog, prog[1:])))
        self.assertIn("verifying sha256 digest", [e["status"] for e in self.evenements])

    def test_relance_sans_retelecharger(self):
        self.hf.depots["test/petit-GGUF"] = {"petit-Q4_K_M.gguf": llama(remplissage=1000)}
        self.telecharger("hf.co/test/petit-GGUF", dossier=self.tmp / "m")
        self.hf.requetes.clear()
        self.evenements.clear()
        r = self.telecharger("hf.co/test/petit-GGUF", dossier=self.tmp / "m")
        self.assertEqual(self.hf.cdn(), [])
        self.assertTrue(next(e for e in self.evenements if e["evenement"] == "verification")["ok"])
        self.assertEqual(r["fichiers"], ["petit-Q4_K_M.gguf"])

    def test_empreintes_du_catalogue(self):
        # --sha256 des installateurs : comparées à la liste de Hugging Face avant de rien télécharger
        donnees = llama(remplissage=3000, graine=7)
        self.hf.depots["test/petit-GGUF"] = {"petit-Q4_K_M.gguf": donnees}
        r = self.telecharger("hf.co/test/petit-GGUF:Q4_K_M", dossier=self.tmp / "m",
                             attendus={"petit-Q4_K_M.gguf": sha(donnees).upper()})
        self.assertEqual(r["fichiers"], ["petit-Q4_K_M.gguf"])
        self.hf.requetes.clear()
        with self.assertRaisesRegex(ErreurTelechargement, "catalogue de Lumen"):
            self.telecharger("hf.co/test/petit-GGUF:Q4_K_M", dossier=self.tmp / "m2",
                             attendus={"petit-Q4_K_M.gguf": "b" * 64})
        with self.assertRaisesRegex(ErreurTelechargement, "n'est pas parmi les fichiers choisis"):
            self.telecharger("hf.co/test/petit-GGUF:Q4_K_M", dossier=self.tmp / "m3",
                             attendus={"mmproj-F16.gguf": "c" * 64})
        self.assertEqual(self.hf.cdn(), [])                               # rien n'a été téléchargé
        self.assertFalse((self.tmp / "m2").exists())
        # Sans empreinte chez Hugging Face, celle du catalogue sert à la vérification
        choix = tl.Choix([Fichier("x.gguf", 3, None)])
        tl.comparer_attendus(choix, {"x.gguf": "D" * 64}, "test/x")
        self.assertEqual(choix.modele[0].sha256, "d" * 64)

    def test_afficheur_en_clair(self):
        import io
        donnees = llama(remplissage=4000, graine=8)
        self.hf.depots["test/petit-GGUF"] = {"petit-Q4_K_M.gguf": donnees}
        sortie = io.StringIO()
        tl.telecharger("hf.co/test/petit-GGUF:Q4_K_M", dossier=self.tmp / "m", signaler=tl.Afficheur(sortie),
                       base=self.hf.base, jeton="", attente=0.01, intervalle=0.0, marge=0, delai=5)
        texte = sortie.getvalue()
        self.assertNotIn("{", texte)                                      # pas de JSON
        self.assertIn("petit-Q4_K_M.gguf : empreinte SHA-256 vérifiée", texte)
        self.assertIn("le moteur ne le lit pas", texte)                   # faux GGUF sans tokeniseur
        self.assertEqual(texte.count("100,0 %"), 1)                       # hors terminal : un dixième, une ligne
        self.assertEqual(tl._duree_lisible(7325), "2 h 02")

    def test_ligne_de_commande_lisible(self):
        donnees = llama(remplissage=2000, graine=9)
        self.hf.depots["test/petit-GGUF"] = {"petit-Q4_K_M.gguf": donnees}
        env = {k: v for k, v in os.environ.items() if k != "HF_TOKEN"}
        env.update(SANS_PROXY, LUMEN_HF_URL=self.hf.base, **UTF8)
        source = f"{self.hf.base}/test/petit-GGUF/resolve/main/petit-Q4_K_M.gguf"
        base = [sys.executable, "-m", "lumen_moteur.telechargement", source, "--sans-vision", "--lisible"]
        r = subprocess.run(base + ["--dossier", str(self.tmp / "m"), "--sha256", f"petit-Q4_K_M.gguf={sha(donnees)}"],
                           cwd=ICI, env=env, capture_output=True, encoding="utf-8", timeout=60)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("empreinte SHA-256 vérifiée", r.stdout)
        self.assertNotIn('"evenement"', r.stdout)
        r = subprocess.run(base + ["--dossier", str(self.tmp / "m2"), "--sha256", f"petit-Q4_K_M.gguf={'e' * 64}"],
                           cwd=ICI, env=env, capture_output=True, encoding="utf-8", timeout=60)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("✗", r.stdout)
        self.assertIn("catalogue de Lumen", r.stdout)
        self.assertFalse((self.tmp / "m2").exists())
        r = subprocess.run(base + ["--sha256", "petit=pas-hexa"], cwd=ICI, env=env, capture_output=True,
                           encoding="utf-8", timeout=60)
        self.assertEqual(r.returncode, 2)
        self.assertIn("NOM=EMPREINTE", r.stderr)

    def test_ligne_de_commande(self):
        donnees = llama(remplissage=2000)
        self.hf.depots["test/petit-GGUF"] = {"petit-Q4_K_M.gguf": donnees}
        env = {k: v for k, v in os.environ.items() if k != "HF_TOKEN"}
        env.update(SANS_PROXY, LUMEN_HF_URL=self.hf.base, **UTF8)
        commande = [sys.executable, "-m", "lumen_moteur.telechargement", "hf.co/test/petit-GGUF:Q4_K_M",
                    "--dossier", str(self.tmp / "m")]
        r = subprocess.run(commande, cwd=ICI, env=env, capture_output=True, encoding="utf-8", timeout=60)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        lignes = [json.loads(l) for l in r.stdout.splitlines()]
        self.assertEqual(lignes[-1]["evenement"], "fini")
        self.assertEqual(lignes[-1]["status"], "success")
        self.assertEqual((self.tmp / "m" / "petit-Q4_K_M.gguf").read_bytes(), donnees)
        r = subprocess.run(commande[:3] + ["hf.co/personne/rien"], cwd=ICI, env=env, capture_output=True,
                           encoding="utf-8", timeout=60)
        self.assertEqual(r.returncode, 1)
        derniere = json.loads(r.stdout.splitlines()[-1])
        self.assertEqual(derniere["evenement"], "erreur")
        self.assertIn("introuvable", derniere["error"])                   # champ « error » comme Ollama


# ---------- préparation d'un modèle

CONFIG_PKI = """\
[req]
distinguished_name = dn
prompt = no
[dn]
CN = Racine de test Lumen
[racine]
basicConstraints = critical,CA:TRUE
keyUsage = critical,keyCertSign,cRLSign
subjectKeyIdentifier = hash
authorityKeyIdentifier = keyid:always
[serveur]
basicConstraints = critical,CA:FALSE
keyUsage = critical,digitalSignature
extendedKeyUsage = serverAuth
subjectAltName = IP:127.0.0.1
subjectKeyIdentifier = hash
authorityKeyIdentifier = keyid
"""


def _pki(dossier: Path) -> dict[str, Path]:
    """Deux racines de test (« racine », « autre ») et un certificat de serveur pour 127.0.0.1 signé par « racine »,
    fabriqués par la commande openssl, valables deux jours (rien n'est téléchargé)."""
    (dossier / "pki.cnf").write_text(CONFIG_PKI)
    cle = ["-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1", "-nodes"]

    def o(*arguments: str) -> None:
        subprocess.run(["openssl", *arguments], cwd=dossier, check=True, capture_output=True, timeout=60)

    for nom in ("racine", "autre"):
        o("req", "-x509", "-config", "pki.cnf", "-extensions", "racine", *cle, "-keyout", f"{nom}.key",
          "-out", f"{nom}.pem", "-days", "2", "-subj", f"/CN=Racine de test Lumen ({nom})")
    o("req", "-new", "-config", "pki.cnf", *cle, "-keyout", "serveur.key", "-out", "serveur.csr", "-subj", "/CN=127.0.0.1")
    o("x509", "-req", "-in", "serveur.csr", "-CA", "racine.pem", "-CAkey", "racine.key", "-CAcreateserial",
      "-out", "serveur.pem", "-days", "2", "-extfile", "pki.cnf", "-extensions", "serveur")
    return {nom: dossier / f"{nom}.pem" for nom in ("racine", "autre", "serveur")} | {"cle": dossier / "serveur.key"}


def _der(pem: Path) -> bytes:
    return ssl.PEM_cert_to_DER_cert(pem.read_text())


class FauxHFTls(FauxHF):
    """Le faux Hugging Face en HTTPS (certificat de serveur `certificat`, clé `cle`)."""

    def __init__(self, certificat: Path, cle: Path):
        self.serveur = _Serveur(("127.0.0.1", 0), _Gestionnaire)
        contexte = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        contexte.load_cert_chain(certificat, cle)
        self.serveur.socket = contexte.wrap_socket(self.serveur.socket, server_side=True)
        self.serveur.faux = self
        self.port = self.serveur.server_address[1]
        self.base = f"https://127.0.0.1:{self.port}"
        self.vider()
        threading.Thread(target=self.serveur.serve_forever, daemon=True).start()


@unittest.skipUnless(shutil.which("openssl"), "commande openssl absente : certificats de test impossibles à fabriquer")
class TestCertificats(unittest.TestCase):
    """contexte_tls : sous Windows, racines (« ROOT ») et intermédiaires (« CA ») du magasin de Windows chargés par la
    bibliothèque standard (ssl.enum_certificates, remplacé ici par un faux magasin) ; Mac et Linux inchangés. Un
    certificat refusé arrête le téléchargement tout de suite, avec un message clair (plus dix nouveaux essais)."""

    SERVEUR = ssl.Purpose.SERVER_AUTH.oid
    COURRIEL = "1.3.6.1.5.5.7.3.4"                   # usage « protection du courrier » seulement

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(prefix="lumen-tls-")
        cls.pki = _pki(Path(cls._tmp.name))
        cls.env = mock.patch.dict(os.environ, SANS_PROXY)
        cls.env.start()
        cls.hf = FauxHFTls(cls.pki["serveur"], cls.pki["cle"])
        cls.hf.depots["test/petit-GGUF"] = {"petit-Q4_K_M.gguf": llama()}

    @classmethod
    def tearDownClass(cls):
        cls.hf.arreter()
        cls.env.stop()
        cls._tmp.cleanup()

    def magasin(self, racines=(), intermediaires=()):
        """Faux ssl.enum_certificates : (certificat, codage, confiance) par magasin ; un magasin absent est fermé."""
        magasins = {"ROOT": list(racines), "CA": list(intermediaires)}
        self.lus: list[str] = []

        def enumerer(nom: str):
            self.lus.append(nom)
            if not magasins[nom]:
                raise PermissionError(f"magasin {nom} fermé")
            return magasins[nom]
        return enumerer

    @staticmethod
    def racines(contexte: ssl.SSLContext) -> list[bytes]:
        return contexte.get_ca_certs(binary_form=True)

    def test_mac_et_linux_inchanges(self):
        defaut = ssl.create_default_context().cert_store_stats()
        for systeme in ("darwin", "linux"):
            enumerer = mock.Mock(side_effect=AssertionError("magasin de Windows lu hors de Windows"))
            contexte = tl.contexte_tls(systeme, magasin=enumerer)
            enumerer.assert_not_called()
            self.assertEqual(contexte.cert_store_stats(), defaut)
            self.assertEqual(contexte.verify_mode, ssl.CERT_REQUIRED)
            self.assertTrue(contexte.check_hostname)

    def test_windows_faux_magasin(self):
        racine, autre = _der(self.pki["racine"]), _der(self.pki["autre"])
        enumerer = self.magasin(racines=[(b"abime", "x509_asn", True),                 # illisible : sauté
                                         (autre, "pkcs_7_asn", True),                   # pas du X.509 : sauté
                                         (autre, "x509_asn", {self.COURRIEL}),          # pas pour un serveur : sauté
                                         (racine, "x509_asn", {self.SERVEUR})])         # CA : magasin fermé
        avant = len(self.racines(ssl.create_default_context()))
        contexte = tl.contexte_tls("win32", magasin=enumerer)
        self.assertEqual(self.lus, ["ROOT", "CA"])
        self.assertIn(racine, self.racines(contexte))
        self.assertNotIn(autre, self.racines(contexte))
        self.assertEqual(len(self.racines(contexte)), avant + 1)
        self.assertEqual((contexte.verify_mode, contexte.check_hostname), (ssl.CERT_REQUIRED, True))
        # intermédiaires (« CA ») lus aussi ; confiance True = tous les usages
        contexte = tl.contexte_tls("Windows", magasin=self.magasin(racines=[(autre, "x509_asn", True)],
                                                                    intermediaires=[(racine, "x509_asn", True)]))
        self.assertEqual(self.lus, ["ROOT", "CA"])
        self.assertLessEqual({racine, autre}, set(self.racines(contexte)))

    def test_https_par_le_magasin_de_windows(self):
        """Le téléchargeur passe par ce contexte : avec la racine dans le (faux) magasin de Windows, le faux Hugging
        Face en HTTPS répond ; sans elle, refus immédiat, en français, sans nouvel essai."""
        evenements = []
        signaler = lambda ev, **c: evenements.append(ev)                               # noqa: E731
        avec = tl.contexte_tls("win32", magasin=self.magasin(racines=[(_der(self.pki["racine"]), "x509_asn", True)]))
        t = tl.Telechargeur(signaler, base=self.hf.base, jeton="", contexte=avec, delai=5)
        self.assertEqual([f.chemin for f in t.lister("test/petit-GGUF")], ["petit-Q4_K_M.gguf"])
        for contexte in (tl.contexte_tls("win32", magasin=self.magasin()), None):     # magasin vide ; défaut du Mac
            t = tl.Telechargeur(signaler, base=self.hf.base, jeton="", contexte=contexte, delai=5, attente=5)
            debut = time.monotonic()
            with self.assertRaises(ErreurTelechargement) as e:
                t.lister("test/petit-GGUF")
            self.assertLess(time.monotonic() - debut, 4)                               # aucune attente
            self.assertIn("Le certificat de 127.0.0.1 est refusé", str(e.exception))
            self.assertIn("rien n'a été téléchargé", str(e.exception))
        self.assertNotIn("nouvel_essai", evenements)

    def test_message_certificat_nomme_l_hote_et_conseille_windows(self):
        erreur = ssl.SSLCertVerificationError(1, "[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed")
        erreur.verify_message = "unable to get local issuer certificate"
        with mock.patch.object(sys, "platform", "win32"):
            texte = tl.message_certificat("https://cas-bridge.xethub.hf.co/x/y?z=1", erreur)
        self.assertIn("Le certificat de cas-bridge.xethub.hf.co est refusé (unable to get local issuer certificate)",
                      texte)
        self.assertIn("ouvrez une fois https://cas-bridge.xethub.hf.co dans Edge", texte)
        with mock.patch.object(sys, "platform", "linux"):
            self.assertNotIn("Edge", tl.message_certificat("https://huggingface.co/api", erreur))


class TestPreparer(AvecDossier):
    def ecrire(self, nom: str, donnees: bytes, dossier: str = "m") -> Path:
        p = self.tmp / dossier / nom
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(donnees)
        return p

    def test_non_pris_en_charge(self):
        p = self.ecrire("Petit-Q4_K_M.gguf", llama("Petit"))
        fiche = preparation.preparer(p)
        self.assertEqual(fiche["etat"], "non_pris_en_charge")
        self.assertIn("tokeniseur « None » non pris en charge", fiche["raison"])       # llama acceptée, pas lui
        self.assertEqual((fiche["nom"], fiche["titre"], fiche["contexte"]), ("lumen-petit-q4_k_m", "Petit", 4096))
        self.assertIsNone(fiche["experts"])
        self.assertEqual(fiche["profil"]["etat"], "inutile")
        ecrite = json.loads((p.parent / "lumen.json").read_text())
        self.assertEqual(ecrite["etat"], "non_pris_en_charge")
        self.assertNotIn("chemin", ecrite)

    def test_moe_calibration_planifiee_puis_reportee_puis_lancee(self):
        p = self.ecrire("Faux-Flash-Q2_0.gguf", qwen4exp_moe())
        fiche = preparation.preparer(p)
        self.assertEqual(fiche["etat"], "pret", fiche["raison"])
        self.assertEqual(fiche["experts"], {"nombre": 8, "actifs": 2})
        self.assertEqual(fiche["profil"], {"etat": "a_faire", "chemin": str(self.tmp / "profils" / "Faux-Flash-Q2_0.npy")})
        self.assertEqual(fiche["calibration"]["etat"], "planifiee")
        self.assertIn("--calibrer", fiche["calibration"]["commande"])
        self.lancer.assert_not_called()
        with mock.patch.object(preparation, "ports_occupes", return_value=[8081]):
            fiche = preparation.preparer(p, calibrer_maintenant=True)
        self.assertEqual(fiche["calibration"]["etat"], "reportee")
        self.assertIn("8081", fiche["calibration"]["raison"])
        self.lancer.assert_not_called()
        self.lancer.side_effect = None
        self.lancer.return_value = (4242, self.tmp / "journaux" / "calibration.log")
        with mock.patch.object(preparation, "ports_occupes", return_value=[]):
            fiche = preparation.preparer(p, calibrer_maintenant=True)
        self.lancer.assert_called_once_with(p)
        self.assertEqual((fiche["calibration"]["etat"], fiche["calibration"]["pid"]), ("lancee", 4242))
        # Le profil apparaît (la calibration a fini) : « fait », et la calibration « finie »
        (self.tmp / "profils" / "Faux-Flash-Q2_0.npy").write_bytes(b"npy")
        fiche = preparation.preparer(p)
        self.assertEqual(fiche["profil"]["etat"], "fait")
        self.assertEqual(fiche["calibration"]["etat"], "finie")

    def test_vision_morceaux_et_tout(self):
        p = self.ecrire("Modele-Q4_K_M.gguf", llama())
        self.ecrire("mmproj-BF16.gguf", faux_gguf({"general.architecture": "clip"}))
        self.ecrire("mmproj-F16.gguf", faux_gguf({"general.architecture": "clip"}))
        self.assertEqual(preparation.preparer(p)["vision"], "mmproj-F16.gguf")
        self.ecrire("Coupe-00001-of-00002.gguf", llama(), dossier="incomplet")
        fiche = preparation.preparer(self.tmp / "incomplet")
        self.assertEqual(fiche["etat"], "incomplet")
        self.assertIn("morceaux manquants", fiche["raison"])
        fiches = preparation.preparer_tout([self.tmp])
        self.assertEqual(sorted(f["fichier"] for f in fiches), ["Coupe-00001-of-00002.gguf", "Modele-Q4_K_M.gguf"])
        with self.assertRaises(preparation.ErreurPreparation):
            preparation.preparer(self.tmp / "m" / "mmproj-F16.gguf")

    def test_deux_modeles_dans_un_dossier(self):
        a = self.ecrire("A-Q4_K_M.gguf", llama("A"))
        b = self.ecrire("B-Q4_K_M.gguf", llama("B"))
        self.assertEqual(Path(preparation.preparer(a)["fiche"]).name, "A-Q4_K_M.lumen.json")
        self.assertEqual(Path(preparation.preparer(b)["fiche"]).name, "B-Q4_K_M.lumen.json")

    def test_verifier(self):
        donnees = llama(remplissage=1000)
        p = self.ecrire("V-Q4_K_M.gguf", donnees)
        preparation.preparer(p, sha256={"V-Q4_K_M.gguf": sha(donnees)})
        self.assertEqual(preparation.verifier(p)["verification"]["etat"], "faite")
        preparation.preparer(p, sha256={"V-Q4_K_M.gguf": "0" * 64})
        verif = preparation.verifier(p)["verification"]
        self.assertEqual(verif["etat"], "echec")
        self.assertIn("V-Q4_K_M.gguf", verif["ecarts"][0])

    def test_gabarits(self):
        chatml = "{{ if .System }}<|im_start|>system\n{{ .System }}<|im_end|>\n{{ end }}<|im_start|>assistant\n"
        different, ecarts = preparation.comparer_gabarits(chatml, GABARIT_QWEN)
        self.assertTrue(different)
        self.assertTrue(any("outils" in e for e in ecarts))
        avec_outils = chatml + "{{ if .Tools }}<tool_call></tool_call>{{ end }}"
        self.assertEqual(preparation.comparer_gabarits(avec_outils, GABARIT_QWEN), (False, []))
        self.assertEqual(preparation.comparer_gabarits(None, GABARIT_QWEN), (None, []))
        self.assertTrue(preparation.comparer_gabarits(chatml, None)[0])


# ---------- reprise des modèles d'Ollama

class TestOllama(AvecDossier):
    """Fausse arborescence ~/.ollama/models : manifests/ (JSON) et manifests-v2/ (liens symboliques vers un manifeste
    rangé dans blobs/, ou fichier simple qui donne son empreinte, comme peut-être sous Windows)."""

    def blob(self, donnees: bytes) -> str:
        h = sha(donnees)
        (self.racine / "blobs" / f"sha256-{h}").write_bytes(donnees)
        return h

    def manifeste(self, chemin: str, couches: dict, v2: str | None = None) -> None:
        """couches : {type: octets} ; v2 : None (JSON dans manifests/), « lien » ou « fichier » (manifests-v2/)."""
        layers = [{"mediaType": preparation.COUCHE + t, "digest": f"sha256:{self.blob(b)}", "size": len(b)}
                  for t, b in couches.items()]
        brut = json.dumps({"schemaVersion": 2, "layers": layers}).encode()
        p = self.racine / ("manifests-v2" if v2 else "manifests") / chemin
        p.parent.mkdir(parents=True, exist_ok=True)
        if v2 == "lien":
            cible = self.racine / "blobs" / f"sha256-{self.blob(brut)}"
            try:
                p.symlink_to(cible)
            except OSError:                  # Windows sans mode développeur ni administrateur : WinError 1314
                if os.name != "nt":
                    raise
                os.link(cible, p)            # lien physique : manifests-v2 donne alors le manifeste lui-même
        elif v2 == "fichier":
            p.write_text(f"sha256:{self.blob(brut)}")
        else:
            p.write_bytes(brut)

    def setUp(self):
        super().setUp()
        self.racine = self.tmp / "ollama" / "models"
        (self.racine / "blobs").mkdir(parents=True)
        self.qwen = llama("Qwen2.5 Coder", remplissage=3000, graine=7)
        chatml = "{{ if .System }}<|im_start|>system\n{{ .System }}<|im_end|>\n{{ end }}<|im_start|>assistant\n"
        self.manifeste("registry.ollama.ai/library/mon-ia/latest", {
            "model": self.qwen, "template": chatml.encode(), "system": "Tu es mon IA.".encode(),
            "params": json.dumps({"num_ctx": 8192, "temperature": 0.4, "stop": ["<|im_end|>"]}).encode()})
        self.manifeste("hf.co/WhiteRabbitNeo/Coder-7B-GGUF/latest", {
            "model": self.qwen, "template": chatml.encode(), "license": b"Apache-2.0"})
        self.gemma, self.projecteur = llama("Gemma", graine=8), faux_gguf({"general.architecture": "clip"})
        self.manifeste("hf.co/unsloth/gemma-3-4b-it-GGUF/Q4_K_M", {"model": self.gemma, "projector": self.projecteur},
                       v2="lien")
        self.inkling = faux_gguf({"general.architecture": "inkling2_loop", "inkling2_loop.expert_count": 128,
                                  "inkling2_loop.expert_used_count": 8}, remplissage=500, graine=9)
        self.manifeste("ollama.com/library/inkling-2-mini-uncensored/q4_k", {"model": self.inkling}, v2="lien")
        self.manifeste("registry.ollama.ai/library/inkling-2-mini-uncensored/q4_k", {"model": llama("ancien")})
        self.manifeste("ollama.com/library/nomic-embed-text/latest",
                       {"model": faux_gguf({"general.architecture": "nomic-bert"})}, v2="fichier")
        self.manifeste("registry.ollama.ai/library/pasgguf/latest", {"model": b"pas un gguf"})
        (self.racine / "manifests" / "registry.ollama.ai" / "library" / "vieux").mkdir(parents=True)
        (self.racine / "manifests" / "registry.ollama.ai" / "library" / "vieux" / "latest").write_text(json.dumps(
            {"layers": [{"mediaType": preparation.COUCHE + "model", "digest": "sha256:" + "0" * 64}]}))
        self.dest = self.tmp / "bibliotheque"

    def etat_ollama(self) -> dict:
        """Tout ce qu'on peut observer des fichiers d'Ollama (contenu, taille, date ; cible des liens)."""
        etat = {}
        for p in sorted(self.racine.rglob("*")):
            if p.is_symlink():
                etat[str(p)] = ("lien", os.readlink(p))
            elif p.is_file():
                st = p.stat()
                etat[str(p)] = (sha(p.read_bytes()), st.st_size, st.st_mtime_ns)
        return etat

    def rapports(self, **kw) -> dict:
        return {r["nom"]: r for r in preparation.importer_ollama(self.dest, self.racine, **kw)}

    def test_importer(self):
        avant = self.etat_ollama()
        r = self.rapports()
        self.assertEqual(self.etat_ollama(), avant)                       # Ollama intact
        self.assertEqual(sorted(r), ["hf.co/WhiteRabbitNeo/Coder-7B-GGUF:latest",
                                     "hf.co/unsloth/gemma-3-4b-it-GGUF:Q4_K_M", "inkling-2-mini-uncensored:q4_k",
                                     "mon-ia:latest", "nomic-embed-text:latest", "pasgguf:latest", "vieux:latest"])
        # Même fichier de poids pour WhiteRabbitNeo et mon-ia : un seul dossier, l'autre nom en alias
        principal = r["hf.co/WhiteRabbitNeo/Coder-7B-GGUF:latest"]
        self.assertEqual(principal["etat"], "importe")
        self.assertEqual(r["mon-ia:latest"]["etat"], "alias")
        self.assertEqual(r["mon-ia:latest"]["dossier"], principal["dossier"])
        dossier = Path(principal["dossier"])
        self.assertEqual(dossier, self.dest / "coder-7b")
        modele = dossier / "modele.gguf"
        blob = self.racine / "blobs" / f"sha256-{sha(self.qwen)}"
        self.assertTrue(os.path.samefile(modele, blob))                   # lien physique : aucun octet copié
        self.assertEqual(blob.stat().st_nlink, 2)
        fiche = json.loads((dossier / "lumen.json").read_text())
        self.assertEqual(fiche["identifiant"], "hf.co/WhiteRabbitNeo/Coder-7B-GGUF:latest")
        self.assertEqual(fiche["nom"], "lumen-hf.co-whiterabbitneo-coder-7b-gguf-latest")   # comme le listeur : identifiant d'Ollama
        self.assertEqual(fiche["sha256"], {"modele.gguf": sha(self.qwen)})
        self.assertEqual(fiche["verification"]["etat"], "a_faire")       # 79 Go : plus tard, en tâche de fond
        self.assertEqual((fiche["source"]["type"], fiche["source"]["blob"], fiche["source"]["taille"]),
                         ("ollama", f"sha256:{sha(self.qwen)}", len(self.qwen)))
        self.assertTrue(fiche["gabarit_different"])                       # ChatML simple, sans les outils du GGUF
        self.assertIn("<|im_start|>", fiche["gabarit_ollama"])
        alias = fiche["alias"][0]
        self.assertEqual(alias["identifiant"], "mon-ia:latest")
        self.assertEqual(alias["params"], {"num_ctx": 8192, "temperature": 0.4, "stop": ["<|im_end|>"]})
        self.assertEqual(alias["system"], "Tu es mon IA.")
        # manifests-v2 : lien symbolique vers le manifeste dans blobs/, projecteur → mmproj.gguf
        gemma = Path(r["hf.co/unsloth/gemma-3-4b-it-GGUF:Q4_K_M"]["dossier"])
        self.assertEqual(gemma, self.dest / "gemma-3-4b-it-q4_k_m")
        self.assertTrue(os.path.samefile(gemma / "mmproj.gguf", self.racine / "blobs" / f"sha256-{sha(self.projecteur)}"))
        self.assertEqual(json.loads((gemma / "lumen.json").read_text())["vision"], "mmproj.gguf")
        # Un nom présent dans manifests-v2 et manifests : celui de manifests-v2, une seule fois
        ink = json.loads((self.dest / "inkling-2-mini-uncensored-q4_k" / "lumen.json").read_text())
        self.assertEqual(ink["sha256"]["modele.gguf"], sha(self.inkling))
        self.assertEqual(ink["experts"], {"nombre": 128, "actifs": 8})
        self.assertEqual(ink["profil"]["chemin"], str(self.tmp / "profils" / "inkling-2-mini-uncensored-q4_k.npy"))
        self.assertEqual(ink["calibration"]["etat"], "impossible")       # architecture pas encore lue
        self.assertEqual(r["nomic-embed-text:latest"]["etat"], "importe")  # manifests-v2 en fichier simple
        self.assertIn("pas au format GGUF", r["pasgguf:latest"]["raison"])
        self.assertIn("absent", r["vieux:latest"]["raison"])
        self.lancer.assert_not_called()

    def test_relancer_ne_refait_rien(self):
        self.rapports()
        fiches = {p: p.stat().st_mtime_ns for p in self.dest.rglob("lumen.json")}
        r = self.rapports()
        self.assertEqual({x["etat"] for x in r.values()}, {"deja", "alias", "ignore"})
        self.assertEqual({p: p.stat().st_mtime_ns for p in self.dest.rglob("lumen.json")}, fiches)
        self.assertEqual(sorted(p.name for p in self.dest.iterdir()),
                         ["coder-7b", "gemma-3-4b-it-q4_k_m", "inkling-2-mini-uncensored-q4_k", "nomic-embed-text"])

    def test_copie_sur_un_autre_disque_gardee(self):
        """Bibliothèque déplacée sur un autre disque : les liens y deviennent des copies, que la reprise garde."""
        self.rapports()
        for p in self.dest.rglob("*.gguf"):
            octets = p.read_bytes()
            p.unlink()
            p.write_bytes(octets)                                          # copie : plus le même fichier qu'Ollama
        fiches = {p: p.stat().st_mtime_ns for p in self.dest.rglob("lumen.json")}
        with mock.patch.object(preparation.os, "link", side_effect=OSError(errno.EXDEV, "Cross-device link")):
            r = self.rapports()
        self.assertEqual({x["etat"] for x in r.values()}, {"deja", "alias", "ignore"})
        self.assertEqual({p: p.stat().st_mtime_ns for p in self.dest.rglob("lumen.json")}, fiches)
        fiche = json.loads((self.dest / "gemma-3-4b-it-q4_k_m" / "lumen.json").read_text())
        self.assertNotIn("reference", fiche)                               # lue sur place, pas dans le dossier d'Ollama

    def test_autre_volume_sans_copie(self):
        avant = self.etat_ollama()
        with mock.patch.object(preparation.os, "link", side_effect=OSError(errno.EXDEV, "Cross-device link")):
            r = self.rapports()
        self.assertEqual(self.etat_ollama(), avant)
        self.assertEqual(r["hf.co/unsloth/gemma-3-4b-it-GGUF:Q4_K_M"]["etat"], "reference")
        self.assertIn("volumes", r["hf.co/unsloth/gemma-3-4b-it-GGUF:Q4_K_M"]["raison"])
        self.assertEqual(list(self.dest.rglob("*.gguf")), [])              # rien de copié
        fiche = json.loads((self.dest / "gemma-3-4b-it-q4_k_m" / "lumen.json").read_text())
        self.assertEqual(fiche["reference"]["modele.gguf"],
                         str(self.racine / "blobs" / f"sha256-{sha(self.gemma)}"))
        self.assertEqual((fiche["vision"], fiche["nom"]), ("mmproj.gguf", "lumen-hf.co-unsloth-gemma-3-4b-it-gguf-q4_k_m"))
        self.assertEqual(preparation.verifier(self.dest / "gemma-3-4b-it-q4_k_m")["verification"]["etat"], "faite")

    def test_ollama_models(self):
        with mock.patch.dict(os.environ, {"OLLAMA_MODELS": str(self.racine)}):
            self.assertEqual(preparation.dossier_ollama(), self.racine)
            noms = {r["nom"] for r in preparation.importer_ollama(self.dest)}
        self.assertIn("mon-ia:latest", noms)
        self.assertEqual(preparation.importer_ollama(self.dest, self.tmp / "absent"), [])


if __name__ == "__main__":
    unittest.main()
