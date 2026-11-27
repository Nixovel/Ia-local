# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
qwen2 : gabarits ChatML à appels JSON (Qwen2.5 et Qwen2.5-Coder, WhiteRabbitNeo, mon-ia ; Qwen3 et les distillations
à <think> y passent aussi).

  <tool_call>\\n{"name": "list_dir", "arguments": {"path": "~"}}\\n</tool_call>   → appel (« parameters » accepté,
                                                                                 arguments en chaîne JSON relus)
  <think> … </think>                                                            → réflexion, si le vocabulaire en a
  le reste                                                                      → texte
Mêmes règles de flux que qwen35 (dont il reprend le découpeur) : rien d'un appel n'est montré avant sa fin, et un bloc
illisible est rendu en texte.

Comme Ollama (R0) : Qwen2.5-Coder répond souvent par un bloc « ```json {…} ``` » SANS <tool_call> ; ce n'est pas un
appel, le texte est rendu tel quel.
"""
from __future__ import annotations

from .commun import Analyseur, appels_json
from .qwen35 import Decoupeur


class DecoupeurQwen2(Decoupeur):
    FERMETURE_ISOLEE_IGNOREE = True     # un « </tool_call> » de trop ne double pas le dernier appel

    def lire(self, texte: str) -> list[dict]:
        return appels_json(texte.strip())


class Qwen2(Analyseur):
    famille = "qwen2"
    DEBUT = "<|im_start|>"
    # <|im_start|> en plus : arrêt des Modelfile d'Ollama (WhiteRabbitNeo, mon-ia), le modèle ouvrirait un autre tour
    ARRETS = ("<|im_end|>", "<|endoftext|>", "<|im_start|>")

    def decoupeur(self, prompt: str, outils: list[dict] | None) -> DecoupeurQwen2:
        return DecoupeurQwen2(self.tok, prompt.rstrip("\n").endswith("<think>"), outils)
