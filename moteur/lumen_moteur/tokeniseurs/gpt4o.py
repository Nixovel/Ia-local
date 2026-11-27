# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
« gpt-4o » (tokenizer.ggml.pre = « gpt-4o ») : gpt-oss 20B et 120B (o200k_harmony, 201 088 jetons), Phi-4-mini (o200k,
200 064 jetons).

Comme llama.cpp (pre_type GPT4O) : l'expression GPT4O (déjà celle d'inkling2), toutes les fusions appliquées (pas
d'ignore_merges, contrairement à inkling2), pas de BOS sans clé. S'y ajoutent deux règles que llama.cpp applique à
tout vocabulaire qui a ces jetons (relevées dans le binaire : « setting token … attribute to USER_DEFINED » et
« special_eog_ids contains both '<|return|>' and '<|call|>' … removing '<|end|>' token from EOG list ») :
  - <|channel|>, <|message|>, <|start|>, <|constrain|> deviennent des jetons « utilisateur » : toujours isolés, même
    sans analyser les spéciaux, et toujours rendus en texte ;
  - si <|return|> et <|call|> (ou <|calls|> et <|flush|>) sont des fins de génération, <|end|> n'en est plus une et
    devient « utilisateur » : chez gpt-oss, <|end|> ferme la réflexion, la réponse vient après.
Phi-4-mini n'a ni <|return|> ni <|call|> : rien ne change pour lui. ignore_merges faux est relu dans les sources de
llama.cpp (ce n'est pas une chaîne du binaire) : à confirmer contre llama.cpp sur un vrai GGUF.
"""
from __future__ import annotations

from .bpe_octets import BpeOctets
from .commun import A_UTILISATEUR, jetons_a_isoler, speciaux_de
from .decoupages import DECOUPAGES

HARMONY_UTILISATEUR = ("<|channel|>", "<|message|>", "<|start|>", "<|constrain|>")


def regles_harmony(ids: dict[str, int], attr: list[int]) -> bool:
    """Les deux règles de llama.cpp ci-dessus, appliquées à `attr` ; vrai si un attribut a changé."""
    change = False
    for texte in HARMONY_UTILISATEUR:
        i = ids.get(texte)
        if i is not None:
            attr[i], change = A_UTILISATEUR, True
    a = set(ids)
    if "<|end|>" in a and ({"<|return|>", "<|call|>"} <= a or {"<|calls|>", "<|flush|>"} <= a):
        attr[ids["<|end|>"]], change = A_UTILISATEUR, True
    return change


class Gpt4o(BpeOctets):
    famille = "gpt-4o"
    MOTIFS = DECOUPAGES["gpt-4o"]

    def __init__(self, meta: dict):
        super().__init__(meta)
        if regles_harmony(self.ids, self.attr):
            self.speciaux = speciaux_de(self.jetons, self.attr)
            self._a_isoler = jetons_a_isoler(self.jetons, self.attr)
            self._octets_jeton.clear()
