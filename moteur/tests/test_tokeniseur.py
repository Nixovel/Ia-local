# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""Vérifie le tokeniseur sur le vrai modèle : aller-retour exact et mêmes nombres de jetons que Strata."""
import unittest

from lumen_moteur.gguf import ouvrir
from lumen_moteur.tokeniseur import Tokeniseur

try:
    from test_gguf import MODELE
except ImportError:                      # lancé depuis moteur/ : python -m unittest tests.test_tokeniseur
    from tests.test_gguf import MODELE

# Gabarit Qwen3.8 d'un message utilisateur, réponse sans réflexion
GABARIT = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


@unittest.skipUnless(MODELE.exists(), "modèle absent de cette machine")
class TestTokeniseur(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        m = ouvrir(MODELE)
        cls.tok = Tokeniseur(m.meta)
        m.fermer()

    def test_aller_retour(self):
        for texte in [
            "Salut ! Ça va ? 🌧️ Il fait 7 °C à Lyon… «guillemets» — tiret.",
            "def f(x):\n    return x**2  # carré\n\n\nprint(f(12))\t\tfin",
            "  espaces   multiples\r\n et 12345 chiffres, l'été, J'AI, they're",
            "中文测试 العربية Русский 日本語のテキスト",
            GABARIT.format("Bonjour"),
        ]:
            self.assertEqual(self.tok.decoder(self.tok.encoder(texte)), texte)

    def test_jetons_speciaux(self):
        ids = self.tok.encoder("<|im_start|>user\n")
        self.assertEqual(self.tok.jetons[ids[0]], "<|im_start|>")
        self.assertEqual(len(ids), 3)

    def test_memes_comptes_que_strata(self):
        """Nombres de jetons du prompt relevés dans les statistiques de Strata le 2026-11-26."""
        for question, strata in [
            ("Explique en 5 phrases simples comment fonctionne un moteur à combustion.", 26),
            ("Écris une courte histoire (environ 300 mots) sur un robot qui apprend à jardiner.", 35),
            ("Écris une fonction Python qui vérifie si une chaîne est un palindrome, en ignorant les espaces, "
             "la ponctuation et les accents. Ajoute 3 tests.", 47),
        ]:
            self.assertEqual(len(self.tok.encoder(GABARIT.format(question))), strata, question)

    def test_gabarit_du_modele(self):
        """Le gabarit Jinja du GGUF, sans réflexion, donne exactement le texte attendu."""
        from lumen_moteur.gabarit import Gabarit

        m = ouvrir(MODELE)
        g = Gabarit(m.meta)
        m.fermer()
        texte = g.rendre([{"role": "user", "content": "Bonjour"}], reflexion=False)
        self.assertEqual(texte, GABARIT.format("Bonjour"))
        avec_outil = g.rendre(
            [{"role": "user", "content": "Météo à Lyon ?"}],
            outils=[{"type": "function", "function": {"name": "meteo", "description": "Météo <ville>", "parameters": {"type": "object", "properties": {}}}}],
            reflexion=False,
        )
        self.assertIn('"description": "Météo <ville>"', avec_outil)   # tojson sans échappement HTML ni ASCII forcé


if __name__ == "__main__":
    unittest.main()
