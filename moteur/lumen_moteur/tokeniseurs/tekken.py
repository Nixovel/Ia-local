# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Mistral « tekken » (tokenizer.ggml.pre = « tekken ») : Mistral Small 3.1 et 3.2, Magistral Small, Devstral, Mistral
Nemo. BPE par octets de 131 072 jetons, dont les 1 000 premiers sont des jetons de contrôle ([INST], [TOOL_CALLS],
[ARGS], [THINK]…).

Comme llama.cpp (pre_type TEKKEN) : l'expression de tekken.json sous la forme de llama.cpp (decoupages.TEKKEN : un
chiffre par morceau, pas de contractions), ignore_merges vrai, add_bos vrai sans clé (<s>), l'en-tête ayant le dernier
mot. Les drapeaux ne sont pas des chaînes du binaire : relus dans les sources de llama.cpp, à confirmer contre
llama.cpp sur un vrai GGUF.
"""
from __future__ import annotations

from .bpe_octets import BpeOctets
from .decoupages import DECOUPAGES


class Tekken(BpeOctets):
    famille = "tekken"
    MOTIFS = DECOUPAGES["tekken"]
    IGNORE_FUSIONS = True
    BOS_PAR_DEFAUT = True
