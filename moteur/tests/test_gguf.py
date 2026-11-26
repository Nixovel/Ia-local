# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""Vérifie le lecteur GGUF sur le vrai modèle (ignoré si le fichier n'est pas sur cette machine).

Lancer : .venv/bin/python -m unittest discover -s tests
"""
import os
import re
import unittest
from pathlib import Path

from lumen_moteur.gguf import ouvrir

MODELE = Path(os.environ.get(
    "LUMEN_MODELE",
    "~/modeles-geants/flash-next-q2_0/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-Q2_0-00001-of-00002.gguf",
)).expanduser()
CARTE = Path(__file__).resolve().parent.parent / "docs" / "carte-du-modele.txt"


@unittest.skipUnless(MODELE.exists(), "modèle absent de cette machine")
class TestGguf(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = ouvrir(MODELE)

    @classmethod
    def tearDownClass(cls):
        cls.m.fermer()

    def test_parametres(self):
        self.assertEqual(self.m["general.architecture"], "qwen4exp")
        self.assertEqual(self.m["qwen4exp.block_count"], 48)
        self.assertEqual(self.m["qwen4exp.expert_count"], 512)
        self.assertEqual(self.m["qwen4exp.expert_used_count"], 10)

    def test_meme_carte_que_strata(self):
        """Mêmes tenseurs, types et formes que la carte relevée avec l'outil de Strata."""
        attendu, fichier = {}, ""
        for ligne in CARTE.read_text().splitlines():
            if ligne.startswith("####"):
                fichier = ligne
            elif ligne.startswith("T ") and "mtp-q2_0" not in fichier:
                nom, type_, dims = re.match(r"T (\S+) (\S+) \[(.*)\]", ligne).groups()
                attendu[nom] = (type_, tuple(int(x) for x in dims.split(", ")))
        self.assertEqual(len(self.m.tenseurs), len(attendu))
        for nom, (type_, dims) in attendu.items():
            t = self.m.tenseurs[nom]
            self.assertEqual((t.nom_type, t.dims), (type_, dims), nom)

    def test_tailles_au_octet_pres(self):
        """Les tenseurs se suivent sans chevauchement et le dernier finit pile à la fin du fichier."""
        for f in self.m.fichiers:
            ts = sorted((t for t in self.m.tenseurs.values() if t.fichier == f), key=lambda t: t.offset)
            for a, b in zip(ts, ts[1:]):
                trou = b.offset - (a.offset + a.nb_octets)
                self.assertTrue(0 <= trou < 32, f"{a.nom} → {b.nom} : écart {trou}")
            self.assertEqual(ts[-1].offset + ts[-1].nb_octets, f.stat().st_size, f.name)


if __name__ == "__main__":
    unittest.main()
