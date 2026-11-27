# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Llama 3 (tokenizer.ggml.pre = « llama-bpe », aussi « llama3 », « llama-v3 ») : BaronLLM, et tout Llama 3.x.

Comme llama.cpp (pre_type LLAMA3) : chiffres par paquets de 3, ignore_merges vrai (un morceau qui est déjà un jeton
n'est pas refait par les fusions), add_bos vrai par défaut (<|begin_of_text|>), sauf si l'en-tête dit le contraire.
"""
from __future__ import annotations

from .bpe_octets import BpeOctets
from .decoupages import DECOUPAGES


class LlamaBpe(BpeOctets):
    famille = "llama-bpe"
    MOTIFS = DECOUPAGES["llama-bpe"]
    IGNORE_FUSIONS = True
    BOS_PAR_DEFAUT = True
