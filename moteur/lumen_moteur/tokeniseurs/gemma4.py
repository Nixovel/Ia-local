# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Gemma 4 (tokenizer.ggml.model = « gemma4 ») : 262 144 jetons avec scores, 514 906 fusions, 256 jetons d'octets.

Ce n'est pas du BPE par octets : les jetons sont du texte UTF-8, l'espace y est écrit « ▁ » (métaespace), et un
caractère absent du vocabulaire passe en jetons <0xXX>. Les scores ne servent pas (ce sont les fusions qui décident).

Comme llama.cpp (type BPE, pre_type 50 « gemma4 », byte_encode faux) :
  1. jetons spéciaux isolés (contrôle, utilisateur, inconnu) ;
  2. dans le texte, chaque espace « » devient « ▁ » (llama_escape_whitespace) ; aucun « ▁ » ajouté en tête, sauf
     tokenizer.ggml.metaspace.prepend_scheme = « first » (absent des GGUF de l'utilisateur, add_space_prefix faux) ;
  3. découpage en suites de retours à la ligne et suites sans retour ([^\n]+|[\n]+) ;
  4. une suite de retours qui est un jeton reste un jeton ; sinon fusions BPE sur les caractères ;
  5. symbole final absent du vocabulaire → un jeton <0xXX> par octet UTF-8 ;
  6. add_bos toujours vrai (llama.cpp le force pour Gemma 4) : <bos> en tête dans encoder_prompt.
Les balises HTML du vocabulaire (<table>, </span>…) et les <unusedN> sont de type normal dans le GGUF : llama.cpp ne
les isole pas et les fusions ne les reconstruisent pas ; « <b> » sort donc en plusieurs jetons, ici comme chez lui.
"""
from __future__ import annotations

from functools import lru_cache

import regex

from ..tokeniseur import NORMAL, OCTET, Tokeniseur
from .commun import (A_INUTILISE, A_ISOLER, attributs, decouper, fusionner, jetons_a_isoler, lire_fusions,
                     partitionner, speciaux_de)

METAESPACE = "▁"


class Gemma4(Tokeniseur):
    famille = "gemma4"

    def __init__(self, meta: dict):
        modele = meta.get("tokenizer.ggml.model")
        if modele != "gemma4":
            raise ValueError(f"Gemma4 : tokeniseur « {modele} » reçu, « gemma4 » attendu")
        self.jetons: list[str] = list(meta["tokenizer.ggml.tokens"])
        self.ids: dict[str, int] = {j: i for i, j in enumerate(self.jetons)}
        self.rangs = lire_fusions(meta["tokenizer.ggml.merges"])
        self.types: list[int] = list(meta.get("tokenizer.ggml.token_type") or [NORMAL] * len(self.jetons))
        self.attr = attributs(self.jetons, self.types, meta, self.ids)
        self.speciaux = speciaux_de(self.jetons, self.attr)
        self._a_isoler = jetons_a_isoler(self.jetons, self.attr)
        self._motifs = [regex.compile(r"[^\n]+|[\n]+")]
        self._prefixe = meta.get("tokenizer.ggml.metaspace.prepend_scheme") == "first"
        # Jeton d'octet de chaque valeur (« <0x41> » → 65), et l'inverse pour le repli
        self._octet_vers_id: dict[int, int] = {}
        self._valeur_octet: dict[int, int] = {}
        for i, (j, t) in enumerate(zip(self.jetons, self.types)):
            if t == OCTET and len(j) == 6 and j.startswith("<0x") and j.endswith(">"):
                v = int(j[3:5], 16)
                self._octet_vers_id[v] = i
                self._valeur_octet[i] = v
        self.fin_de_texte = meta.get("tokenizer.ggml.eos_token_id")
        self.bos = meta.get("tokenizer.ggml.bos_token_id")
        self.ajoute_bos = True                         # forcé par llama.cpp pour Gemma 4
        self.ajoute_eos = bool(meta.get("tokenizer.ggml.add_eos_token", False))
        self._bpe = lru_cache(maxsize=65536)(self._bpe_mot)
        self._octets_jeton: dict[int, bytes] = {}

    # ---------- encodage

    def _bpe_mot(self, mot: str) -> tuple[int, ...]:
        if mot.strip("\n") == "" and mot in self.ids:   # suite de retours à la ligne déjà dans le vocabulaire
            return (self.ids[mot],)
        sortie = []
        for s in fusionner(list(mot), self.rangs):
            i = self.ids.get(s)
            if i is not None:
                sortie.append(i)
            else:                                      # repli octet par octet : <0xXX>
                sortie.extend(self._octet_vers_id[o] for o in s.encode("utf-8") if o in self._octet_vers_id)
        return tuple(sortie)

    def encoder(self, texte: str, speciaux: bool = True) -> list[int]:
        sortie: list[int] = []
        for n, morceau in enumerate(partitionner(texte, self._a_isoler, speciaux)):
            if isinstance(morceau, int):
                sortie.append(morceau)
                continue
            morceau = morceau.replace(" ", METAESPACE)
            if self._prefixe and n == 0 and not morceau.startswith(METAESPACE):
                morceau = METAESPACE + morceau
            for mot in decouper(morceau, self._motifs):
                sortie.extend(self._bpe(mot))
        return sortie

    # ---------- décodage

    def _octets_de(self, i: int) -> bytes:
        b = self._octets_jeton.get(i)
        if b is None:
            genre = self.attr[i]
            if i in self._valeur_octet:
                b = bytes([self._valeur_octet[i]])
            elif genre & A_ISOLER:
                b = self.jetons[i].encode("utf-8")
            elif genre & A_INUTILISE:
                b = b""
            else:
                b = self.jetons[i].replace(METAESPACE, " ").encode("utf-8")
            self._octets_jeton[i] = b
        return b

    def octets(self, ids: list[int]) -> bytes:
        return b"".join(self._octets_de(i) for i in ids)
