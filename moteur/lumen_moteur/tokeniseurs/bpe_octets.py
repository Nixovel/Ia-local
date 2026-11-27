# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
BPE par octets (tokenizer.ggml.model = « gpt2 ») avec la sémantique de llama.cpp, base de llama-bpe, qwen2, qwen35,
inkling2.

Différences avec l'ancienne classe de tokeniseur.py (TokeniseurHistorique) :
  - « un morceau déjà dans le vocabulaire = un seul jeton » seulement si la famille le veut (ignore_merges de
    llama.cpp : vrai pour llama-bpe et inkling2, faux pour qwen2 et qwen35) ;
  - jetons isolés d'après les attributs de llama.cpp (commun.attributs) : types contrôle, utilisateur et inconnu, plus
    les fins de génération et les FIM reconnus à leur texte (</s> de Qwen2.5 est écrit « normal » dans le GGUF, mais
    llama.cpp l'isole) ; avec speciaux=False, seuls les jetons utilisateur sans attribut contrôle ;
  - plusieurs expressions de pré-découpage possibles, trous gardés ; fusions par file de priorité ;
  - add_bos par défaut propre à la famille (llama.cpp le force à vrai pour llama-bpe), l'en-tête ayant le dernier mot.
"""
from __future__ import annotations

from functools import lru_cache

import regex

from ..tokeniseur import NORMAL, Tokeniseur, _table_octets
from .commun import (A_INUTILISE, A_ISOLER, A_OCTET, attributs, decouper, fusionner, jetons_a_isoler, lire_fusions,
                     partitionner, speciaux_de)


class BpeOctets(Tokeniseur):
    famille = "gpt2"
    MOTIFS: tuple[str, ...] = ()       # expressions de pré-découpage, appliquées à la suite
    IGNORE_FUSIONS = False             # ignore_merges de llama.cpp
    BOS_PAR_DEFAUT = False             # add_bos quand l'en-tête ne dit rien
    SANS_BOS = False                   # sans clé bos_token_id : aucun BOS (inkling2) au lieu du 11 de llama.cpp

    def __init__(self, meta: dict):
        modele = meta.get("tokenizer.ggml.model")
        if modele != "gpt2":
            raise ValueError(f"{type(self).__name__} : tokeniseur « {modele} » reçu, « gpt2 » attendu")
        self.jetons: list[str] = list(meta["tokenizer.ggml.tokens"])
        self.ids: dict[str, int] = {j: i for i, j in enumerate(self.jetons)}   # le dernier gagne, comme llama.cpp
        self.rangs = lire_fusions(meta["tokenizer.ggml.merges"])
        self.types: list[int] = list(meta.get("tokenizer.ggml.token_type") or [NORMAL] * len(self.jetons))
        self.attr = attributs(self.jetons, self.types, meta, self.ids)
        self.speciaux = speciaux_de(self.jetons, self.attr)
        self._a_isoler = jetons_a_isoler(self.jetons, self.attr)
        self._motifs = [regex.compile(m) for m in self.MOTIFS]
        self._vers_car = _table_octets()
        self._vers_octet = {c: o for o, c in self._vers_car.items()}
        self._latin1_vers_car = str.maketrans({o: c for o, c in self._vers_car.items()})
        self.fin_de_texte = meta.get("tokenizer.ggml.eos_token_id")
        # Sans clé, llama.cpp prend 11 pour « gpt2 » (-1 pour inkling2) ; la clé de l'en-tête l'emporte toujours
        self.bos = meta.get("tokenizer.ggml.bos_token_id", None if self.SANS_BOS else 11)
        self.ajoute_bos = bool(meta.get("tokenizer.ggml.add_bos_token", self.BOS_PAR_DEFAUT))
        self.ajoute_eos = bool(meta.get("tokenizer.ggml.add_eos_token", False))
        self._bpe = lru_cache(maxsize=65536)(self._bpe_mot)
        self._octets_jeton: dict[int, bytes] = {}

    # ---------- encodage

    def _bpe_mot(self, mot: str) -> tuple[int, ...]:
        """Un morceau déjà converti en caractères d'octets → identifiants."""
        if self.IGNORE_FUSIONS and mot in self.ids:
            return (self.ids[mot],)
        sortie = []
        for s in fusionner(list(mot), self.rangs):
            i = self.ids.get(s)
            if i is not None:
                sortie.append(i)
            else:                                      # symbole absent du vocabulaire : un jeton par caractère
                sortie.extend(self.ids[c] for c in s if c in self.ids)
        return tuple(sortie)

    def encoder(self, texte: str, speciaux: bool = True) -> list[int]:
        """Texte → identifiants. speciaux=False : seuls les jetons « utilisateur » sont reconnus tels quels."""
        sortie: list[int] = []
        for morceau in partitionner(texte, self._a_isoler, speciaux):
            if isinstance(morceau, int):
                sortie.append(morceau)
                continue
            for mot in decouper(morceau, self._motifs):
                sortie.extend(self._bpe(mot.encode("utf-8").decode("latin-1").translate(self._latin1_vers_car)))
        return sortie

    # ---------- décodage

    def _octets_de(self, i: int) -> bytes:
        b = self._octets_jeton.get(i)
        if b is None:
            jeton, genre = self.jetons[i], self.attr[i]
            if genre & A_ISOLER:
                b = jeton.encode("utf-8")
            elif genre & (A_INUTILISE | A_OCTET):      # llama.cpp ne les affiche pas
                b = b""
            else:
                b = b"".join(bytes([self._vers_octet[c]]) if c in self._vers_octet else c.encode("utf-8")
                             for c in jeton)
            self._octets_jeton[i] = b
        return b

    def octets(self, ids: list[int]) -> bytes:
        return b"".join(self._octets_de(i) for i in ids)
