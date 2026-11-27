# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
gemma3 : Gemma 3 (270M à 27B, QAT compris) et tout gabarit à tours « <start_of_turn>rôle … <end_of_turn> » (Gemma 2,
Gemma 3n). Pas de réflexion, et pas de jetons d'appel d'outil : le gabarit de Gemma 3 n'a pas de section d'outils
(Ollama refuse d'ailleurs les outils pour gemma3). Quand des outils sont proposés malgré tout (consigne du mode Agent
de Lumen), Gemma 3 répond en JSON nu, comme Llama 3 ; on le lit donc avec le découpeur de llama3 :

  {"name": "list_dir", "parameters": {"path": "~"}}      → appel, si la réponse COMMENCE par « { » et que le nom est
                                                          celui d'un outil proposé (« arguments » accepté aussi)
  le reste                                               → texte ; <start_of_turn>, <end_of_turn>… ne s'affichent pas

Frontière de message (instantanés de generateur.py) : <start_of_turn>. Arrêts : <end_of_turn> (fin du tour du
modèle) et <eos>, plus la fin de texte de l'en-tête.
"""
from __future__ import annotations

from .commun import Analyseur
from .llama3 import DecoupeurLlama3


class Gemma3(Analyseur):
    famille = "gemma3"
    DEBUT = "<start_of_turn>"
    # <start_of_turn> en plus, par prudence : après lui, le modèle écrirait un autre tour à la place de l'utilisateur
    ARRETS = ("<end_of_turn>", "<eos>", "<start_of_turn>")

    def decoupeur(self, prompt: str, outils: list[dict] | None) -> DecoupeurLlama3:
        return DecoupeurLlama3(self.tok, outils)
