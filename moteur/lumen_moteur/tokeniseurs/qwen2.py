# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Qwen2 / Qwen2.5 (tokenizer.ggml.pre = « qwen2 », aussi « deepseek-r1-qwen ») : Qwen2.5-Coder 7B, WhiteRabbitNeo,
mon-ia, et les distillats DeepSeek-R1 sur Qwen.

Comme llama.cpp (pre_type QWEN2) : un chiffre par morceau, les lettres sans leurs marques (le thaï, le hindi… se
coupent donc avant chaque voyelle ou signe), toutes les fusions appliquées (pas d'ignore_merges ; ici sans effet,
chaque jeton du vocabulaire de Qwen2.5 sort de ses fusions), pas de BOS par défaut.
"""
from __future__ import annotations

from .bpe_octets import BpeOctets
from .decoupages import DECOUPAGES


class Qwen2(BpeOctets):
    famille = "qwen2"
    MOTIFS = DECOUPAGES["qwen2"]
