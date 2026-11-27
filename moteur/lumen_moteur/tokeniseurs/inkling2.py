# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Inkling-2-Mini (tokenizer.ggml.pre = « inkling2 »), vocabulaire de 200 058 jetons (proche d'o200k).

Comme llama.cpp : expression de GPT-4o (pre_type GPT4O, casse testée sur l'ASCII seulement), ignore_merges vrai,
special_bos_id mis à -1 (le GGUF n'a pas de bos_token_id : aucun BOS), add_bos / add_eos faux d'après l'en-tête.
"""
from __future__ import annotations

from .bpe_octets import BpeOctets
from .decoupages import DECOUPAGES


class Inkling2(BpeOctets):
    famille = "inkling2"
    MOTIFS = DECOUPAGES["inkling2"]
    IGNORE_FUSIONS = True
    SANS_BOS = True
