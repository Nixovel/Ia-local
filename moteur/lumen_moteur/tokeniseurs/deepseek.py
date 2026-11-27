# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
DeepSeek (tokenizer.ggml.pre = « deepseek-llm » ou « deepseek-v3 ») : V2-Lite, V2, V2.5, Coder-V2 (102 400 jetons) ;
V3, R1 et leurs dérivés (129 280 jetons).

Comme llama.cpp (pre_type DEEPSEEK_LLM et DEEPSEEK3_LLM) : plusieurs expressions à la suite (decoupages.DEEPSEEK_LLM,
DEEPSEEK_V3), toutes les fusions appliquées, pas de BOS sans clé (les GGUF de DeepSeek disent add_bos vrai ; le gabarit
écrit lui-même <｜begin▁of▁sentence｜>).

Une expression sans catégorie \\p{…} (« [\\r\\n] », les lettres latines et grecques, la ponctuation pleine chasse, les
idéogrammes) passe chez llama.cpp par std::wregex sur les points de code, chaque blanc non ASCII étant d'abord remplacé
par une tabulation verticale (0x0B) : \\s n'y reconnaît que les blancs ASCII et ces remplaçants, et une espace
idéographique (U+3000) n'entre plus dans les plages « 　-。 » ni « ࠀ-一 ». On refait exactement cela (texte de travail
substitué, drapeau ASCII) puis on coupe le vrai texte aux mêmes places. Les expressions à \\p{…} passent telles quelles
(llama.cpp les applique à un texte « replié », une catégorie par caractère, ce qui revient au même).
"""
from __future__ import annotations

import regex

from .bpe_octets import BpeOctets
from .commun import partitionner
from .decoupages import DECOUPAGES

# Blancs non ASCII de llama.cpp (unicode_set_whitespace), remplacés par 0x0B avant std::wregex
BLANCS_NON_ASCII = "\x85\xa0 " + "".join(chr(c) for c in range(0x2000, 0x200B)) + "    　"
_VERS_TABULATION = str.maketrans({c: "\x0b" for c in BLANCS_NON_ASCII})
_CATEGORIES = ("\\p{N}", "\\p{L}", "\\p{P}", "\\p{M}", "\\p{S}")   # celles que llama.cpp sait replier


def compiler(motif: str) -> tuple[regex.Pattern, bool]:
    """(expression compilée, à appliquer au texte substitué ?) comme llama.cpp la traite."""
    if any(c in motif for c in _CATEGORIES):
        return regex.compile(motif), False
    return regex.compile(motif, regex.ASCII), True


def decouper_comme_llama_cpp(texte: str, motifs: list[tuple[regex.Pattern, bool]]) -> list[str]:
    """Comme commun.decouper (les trous restent des morceaux), avec la substitution des blancs de std::wregex."""
    morceaux = [texte]
    for motif, substituer in motifs:
        nouveaux: list[str] = []
        for m in morceaux:
            cible = m.translate(_VERS_TABULATION) if substituer else m     # même longueur : mêmes positions
            pos = 0
            for x in motif.finditer(cible):
                if x.start() > pos:
                    nouveaux.append(m[pos:x.start()])
                if x.end() > x.start():
                    nouveaux.append(m[x.start():x.end()])
                pos = x.end()
            if pos < len(m):
                nouveaux.append(m[pos:])
        morceaux = nouveaux
    return morceaux


class _DeepseekBpe(BpeOctets):
    def __init__(self, meta: dict):
        super().__init__(meta)
        self._motifs_llama = [compiler(m) for m in self.MOTIFS]

    def encoder(self, texte: str, speciaux: bool = True) -> list[int]:
        sortie: list[int] = []
        for morceau in partitionner(texte, self._a_isoler, speciaux):
            if isinstance(morceau, int):
                sortie.append(morceau)
                continue
            for mot in decouper_comme_llama_cpp(morceau, self._motifs_llama):
                sortie.extend(self._bpe(mot.encode("utf-8").decode("latin-1").translate(self._latin1_vers_car)))
        return sortie


class DeepseekLlm(_DeepseekBpe):
    famille = "deepseek-llm"
    MOTIFS = DECOUPAGES["deepseek-llm"]


class DeepseekV3(_DeepseekBpe):
    famille = "deepseek-v3"
    MOTIFS = DECOUPAGES["deepseek-v3"]
