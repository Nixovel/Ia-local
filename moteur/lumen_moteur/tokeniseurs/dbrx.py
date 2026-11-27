# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
« dbrx » (tokenizer.ggml.pre = « dbrx ») : Phi-4 14B et DBRX, vocabulaires cl100k de tiktoken (100 352 jetons pour
Phi-4). Le nom vient de llama.cpp : son convertisseur reconnaît dans le tokeniseur de Phi-4 celui de DBRX (à confirmer
sur un vrai GGUF de Phi-4 ; une conversion d'Ollama peut aussi écrire « llama-bpe », déjà connu).

Comme llama.cpp (pre_type DBRX) : l'expression de Llama 3 (chiffres par paquets de 3), mais sans ses drapeaux : toutes
les fusions appliquées (pas d'ignore_merges), pas de BOS sans clé.
"""
from __future__ import annotations

from .bpe_octets import BpeOctets
from .decoupages import DECOUPAGES


class Dbrx(BpeOctets):
    famille = "dbrx"
    MOTIFS = DECOUPAGES["dbrx"]
