# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
WordPiece (tokenizer.ggml.model = « bert ») : nomic-embed-text v1.5, 30 522 jetons.

Le GGUF écrit les jetons de début de mot « ▁mot » et les suites sans « ## » (« ##ing » → « ing »).

Comme llama.cpp (llm_tokenizer_wpm_session), options tokenizer.ggml.normalizer.* absentes = minuscules et accents
retirés :
  1. chaque caractère est remplacé par le premier caractère de sa forme NFD (é → e ; c'est ce que fait llama.cpp,
     pas une vraie NFD), si les accents sont retirés ;
  2. espaces → fin de mot ; NUL, U+FFFD et caractères de contrôle (Cc, Cf, Co, Cs) supprimés ; marques supprimées ;
  3. minuscule simple (premier caractère de str.lower) ;
  4. ponctuation, symbole ASCII et idéogramme CJK : un mot à eux seuls ;
  5. chaque mot, précédé de « ▁ », est découpé du plus long au plus court jeton connu (en octets, au plus la
     longueur du plus long jeton) ; un mot qu'on ne peut pas couvrir entièrement devient [UNK].
encoder_prompt ajoute [CLS] devant et [SEP] derrière (toujours, comme llama.cpp avec add_special).
"""
from __future__ import annotations

import unicodedata

from ..tokeniseur import NORMAL, Tokeniseur
from .commun import A_INUTILISE, A_ISOLER, attributs, jetons_a_isoler, partitionner, speciaux_de

METAESPACE = "▁"
# Espaces au sens de llama.cpp (propriété Unicode White_Space) ; str.isspace() y ajoute \x1c-\x1f, pas llama.cpp
ESPACES = frozenset("\t\n\x0b\x0c\r \x85\xa0           "
                    "     　")
# Idéogrammes traités comme des mots d'un caractère (is_chinese_char de llama.cpp, plages relevées dans le binaire)
_CJK = ((0x4E00, 0x9FFF), (0x3400, 0x4DBF), (0x20000, 0x2A6DF), (0x2A700, 0x2B81F), (0x2B920, 0x2CEAF),
        (0xF900, 0xFAFF), (0x2F800, 0x2FA1F))


def est_cjk(c: str) -> bool:
    o = ord(c)
    return any(a <= o <= b for a, b in _CJK)


class Bert(Tokeniseur):
    famille = "bert"

    def __init__(self, meta: dict):
        modele = meta.get("tokenizer.ggml.model")
        if modele != "bert":
            raise ValueError(f"Bert : tokeniseur « {modele} » reçu, « bert » attendu")
        self.jetons: list[str] = list(meta["tokenizer.ggml.tokens"])
        self.ids: dict[str, int] = {j: i for i, j in enumerate(self.jetons)}
        self._ids_octets: dict[bytes, int] = {j.encode("utf-8"): i for i, j in enumerate(self.jetons)}
        self._long_max = max((len(k) for k in self._ids_octets), default=0)
        self.types: list[int] = list(meta.get("tokenizer.ggml.token_type") or [NORMAL] * len(self.jetons))
        self.attr = attributs(self.jetons, self.types, meta, self.ids)
        self.speciaux = speciaux_de(self.jetons, self.attr)
        self._a_isoler = jetons_a_isoler(self.jetons, self.attr)
        self.minuscules = bool(meta.get("tokenizer.ggml.normalizer.lowercase", True))
        self.sans_accents = bool(meta.get("tokenizer.ggml.normalizer.strip_accents", self.minuscules))
        self.inconnu = meta.get("tokenizer.ggml.unknown_token_id", self.ids.get("[UNK]"))
        self.bos = meta.get("tokenizer.ggml.cls_token_id", meta.get("tokenizer.ggml.bos_token_id"))
        self.sep = meta.get("tokenizer.ggml.seperator_token_id", meta.get("tokenizer.ggml.eos_token_id"))
        self.fin_de_texte = self.sep
        self.ajoute_bos = self.ajoute_eos = True       # [CLS] … [SEP] dès qu'on demande les bornes
        self._octets_jeton: dict[int, bytes] = {}

    # ---------- encodage

    def mots(self, texte: str) -> list[str]:
        """Normalisation et découpage en mots (preprocess de llama.cpp)."""
        mots = [""]
        for c in texte:
            if self.sans_accents:
                c = unicodedata.normalize("NFD", c)[0]
            if c in ESPACES:
                if mots[-1]:
                    mots.append("")
                continue
            cat = unicodedata.category(c)
            if c in ("\x00", "�") or cat in ("Cc", "Cf", "Co", "Cs"):
                continue
            if self.sans_accents and cat[0] == "M":
                continue
            s = c.lower()[0] if self.minuscules else c
            if cat[0] == "P" or (ord(c) <= 0x7E and cat[0] == "S") or est_cjk(c):
                if mots[-1]:
                    mots.append("")
                mots[-1] = s
                mots.append("")
            else:
                mots[-1] += s
        if not mots[-1]:
            mots.pop()
        return mots

    def _wordpiece(self, mot: str, sortie: list[int]) -> None:
        octets = (METAESPACE + mot).encode("utf-8")
        n, debut, i = len(octets), len(sortie), 0
        while i < n:
            for j in range(min(n, i + self._long_max + 1), i, -1):
                ident = self._ids_octets.get(octets[i:j])
                if ident is not None:
                    sortie.append(ident)
                    i = j
                    break
            else:                                      # aucun jeton ne convient : tout le mot devient [UNK]
                del sortie[debut:]
                break
        if len(sortie) == debut and self.inconnu is not None:
            sortie.append(self.inconnu)

    def encoder(self, texte: str, speciaux: bool = True) -> list[int]:
        sortie: list[int] = []
        for morceau in partitionner(texte, self._a_isoler, speciaux):
            if isinstance(morceau, int):
                sortie.append(morceau)
                continue
            for mot in self.mots(morceau):
                self._wordpiece(mot, sortie)
        return sortie

    def _bornes(self, ids: list[int]) -> list[int]:
        return ([self.bos] if self.bos is not None else []) + ids + ([self.sep] if self.sep is not None else [])

    # ---------- décodage

    def _octets_de(self, i: int) -> bytes:
        b = self._octets_jeton.get(i)
        if b is None:
            genre = self.attr[i]
            if genre & A_ISOLER:
                b = self.jetons[i].encode("utf-8")
            elif genre & A_INUTILISE:
                b = b""
            else:
                b = self.jetons[i].replace(METAESPACE, " ").encode("utf-8")
            self._octets_jeton[i] = b
        return b

    def octets(self, ids: list[int]) -> bytes:
        return b"".join(self._octets_de(i) for i in ids)
