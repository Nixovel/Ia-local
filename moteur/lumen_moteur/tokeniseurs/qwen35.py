# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
qwen35 (tokenizer.ggml.pre = « qwen35 ») : Qwen3.8-Flash-Next, Qwen3.8 27B et 9B (mêmes jetons, mêmes fusions).

Inscrit au registre depuis le relevé R0 du 2026-11-26 : 207/207 contre Ollama sur le 27B et le 9B, contre 205/207
pour l'ancienne classe (tokeniseur.TokeniseurHistorique, gardée pour comparer).

Comme llama.cpp (pre_type QWEN35) : les lettres emportent leurs marques, un chiffre par morceau, toutes les fusions
appliquées (pas d'ignore_merges). C'est l'écart avec l'ancienne classe, qui prenait un morceau déjà présent dans le
vocabulaire pour un seul jeton : 444 jetons, presque tous chinois (俱乐部, 新加坡, 加拿大…), ne sortent pas des fusions,
et llama.cpp (donc Ollama) les écrit en 2 ou 3 jetons. Les comptes relevés sur Strata restent les mêmes.

outils/reference_jetons.py --comparer met encore les deux classes face aux relevés.
"""
from __future__ import annotations

from .bpe_octets import BpeOctets
from .decoupages import QWEN35


class Qwen35(BpeOctets):
    famille = "qwen35"
    MOTIFS = (QWEN35,)


class Qwen4(Qwen35):
    """tokenizer.ggml.pre = « qwen4 » (Qwen4-35B-A3B) : comme llama.cpp (llama-vocab.cpp, pre « qwen4 »), même
    pré-découpage que qwen35 (pre_type QWEN35), mais ignore_merges vrai : un morceau déjà dans le vocabulaire est un
    seul jeton."""
    famille = "qwen4"
    IGNORE_FUSIONS = True
