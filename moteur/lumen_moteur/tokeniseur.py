# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Tokeniseur BPE « par octets » (famille GPT-2), construit à partir des clés tokenizer.ggml.* d'un GGUF.

Étapes de l'encodage :
  1. les jetons spéciaux (<|im_start|>, <think>…) sont repérés tels quels dans le texte ;
  2. le reste est pré-découpé avec l'expression régulière du modèle (« qwen35 » pour Qwen3.8) ;
  3. chaque morceau est converti en octets, chaque octet en un caractère imprimable (table de GPT-2),
     puis les fusions BPE sont appliquées, la mieux classée d'abord, jusqu'à ce qu'aucune ne s'applique.
Le décodage fait le chemin inverse : jetons → caractères → octets → UTF-8.
"""
from __future__ import annotations

from functools import lru_cache

import regex

# Règles de pré-découpage connues, par valeur de tokenizer.ggml.pre
PRE_DECOUPAGE = {
    "qwen35": (
        r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"
        r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
        r"|\p{N}"
        r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
        r"|\s*[\r\n]+"
        r"|\s+(?!\S)"
        r"|\s+"
    ),
}

# Types de jetons dans tokenizer.ggml.token_type
NORMAL, INCONNU, CONTROLE, UTILISATEUR, INUTILISE, OCTET = 1, 2, 3, 4, 5, 6


def _table_octets() -> dict[int, str]:
    """Chaque octet reçoit un caractère imprimable : lui-même s'il l'est déjà, sinon un caractère à partir de U+0100."""
    imprimables = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    table, suivant = {}, 0
    for o in range(256):
        if o in imprimables:
            table[o] = chr(o)
        else:
            table[o] = chr(256 + suivant)
            suivant += 1
    return table


class Tokeniseur:
    def __init__(self, meta: dict):
        modele = meta.get("tokenizer.ggml.model")
        if modele != "gpt2":
            raise ValueError(f"tokeniseur « {modele} » non pris en charge (seul le BPE par octets « gpt2 » l'est)")
        pre = meta.get("tokenizer.ggml.pre", "")
        if pre not in PRE_DECOUPAGE:
            raise ValueError(f"règle de pré-découpage « {pre} » inconnue")
        self.jetons: list[str] = meta["tokenizer.ggml.tokens"]
        self.ids: dict[str, int] = {j: i for i, j in enumerate(self.jetons)}
        self.rangs: dict[tuple[str, str], int] = {}
        for rang, fusion in enumerate(meta["tokenizer.ggml.merges"]):
            a, b = fusion.split(" ", 1)
            self.rangs[(a, b)] = rang
        types = meta.get("tokenizer.ggml.token_type") or [NORMAL] * len(self.jetons)
        self.speciaux = {j: i for i, j in enumerate(self.jetons) if types[i] in (CONTROLE, UTILISATEUR)}
        # Les plus longs d'abord, pour que « <|im_start|> » passe avant un éventuel « <| »
        motifs = sorted(self.speciaux, key=len, reverse=True)
        self._re_speciaux = regex.compile("(" + "|".join(regex.escape(s) for s in motifs) + ")") if motifs else None
        self._re_pre = regex.compile(PRE_DECOUPAGE[pre])
        self._vers_car = _table_octets()
        self._vers_octet = {c: o for o, c in self._vers_car.items()}
        self.fin_de_texte = meta.get("tokenizer.ggml.eos_token_id")
        self._bpe = lru_cache(maxsize=65536)(self._bpe_sans_cache)

    # ---------- encodage

    def _bpe_sans_cache(self, morceau: str) -> tuple[int, ...]:
        if morceau in self.ids:                       # morceau déjà dans le vocabulaire : un seul jeton
            return (self.ids[morceau],)
        parts = list(morceau)
        while len(parts) > 1:
            meilleur, ou = None, -1
            for i in range(len(parts) - 1):
                r = self.rangs.get((parts[i], parts[i + 1]))
                if r is not None and (meilleur is None or r < meilleur):
                    meilleur, ou = r, i
            if meilleur is None:
                break
            parts[ou : ou + 2] = [parts[ou] + parts[ou + 1]]
        return tuple(self.ids[p] for p in parts)

    def _encoder_ordinaire(self, texte: str, sortie: list[int]) -> None:
        for morceau in self._re_pre.findall(texte):
            sortie.extend(self._bpe("".join(self._vers_car[o] for o in morceau.encode("utf-8"))))

    def encoder(self, texte: str, speciaux: bool = True) -> list[int]:
        """Texte → identifiants. Avec speciaux=False, « <|im_start|> » est traité comme du texte ordinaire."""
        sortie: list[int] = []
        if not speciaux or self._re_speciaux is None:
            self._encoder_ordinaire(texte, sortie)
            return sortie
        for i, bout in enumerate(self._re_speciaux.split(texte)):
            if not bout:
                continue
            if i % 2:                                  # les morceaux impairs sont les jetons spéciaux capturés
                sortie.append(self.speciaux[bout])
            else:
                self._encoder_ordinaire(bout, sortie)
        return sortie

    # ---------- décodage

    def octets(self, ids: list[int]) -> bytes:
        """Identifiants → octets bruts (un caractère peut être coupé entre deux jetons : décoder à la fin)."""
        brut = bytearray()
        for i in ids:
            jeton = self.jetons[i]
            if jeton in self.speciaux:
                brut += jeton.encode("utf-8")
            else:
                brut += bytes(self._vers_octet[c] for c in jeton)
        return bytes(brut)

    def decoder(self, ids: list[int]) -> str:
        return self.octets(ids).decode("utf-8", errors="replace")
