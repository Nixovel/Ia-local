# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
SentencePiece (tokenizer.ggml.model = « llama », pre « default ») : Phi-3, Phi-3.5-mini, Mistral 7B v0.3, et tout GGUF
de ce type (Gemma 3 aussi : même algorithme, avec add_space_prefix faux dans son en-tête).

Comme llama.cpp (llm_tokenizer_spm, type SPM ; le pré-découpage ne sert pas, quelle que soit la valeur de pre) :
  1. jetons spéciaux isolés (contrôle, utilisateur, inconnu ; fins de génération et FIM reconnus à leur texte) ;
     pour un modèle dont general.name contient « phi-3 » ou « phi3 », les blancs qui SUIVENT un jeton spécial sont
     retirés (attribut RSTRIP de llama.cpp, comme le rstrip des added_tokens de Phi-3), sauf après <unk>, <s> et
     <|endoftext|> ; </s> les retire aussi. « Phi 3.5 Mini » (avec une espace) n'est pas reconnu : llama.cpp non plus ;
  2. chaque morceau de texte qui ouvre le texte ou suit un jeton spécial reçoit une espace en tête si add_space_prefix
     (vrai sans clé), puis chaque espace devient « ▁ » (llama_escape_whitespace) ;
  3. fusions par scores, à partir des caractères : la paire voisine qui forme un jeton du vocabulaire de meilleur score
     fusionne d'abord (la plus à gauche à score égal), jusqu'à ce qu'aucune ne le puisse ;
  4. un caractère resté hors du vocabulaire passe en jetons <0xXX>, un par octet UTF-8 (le jeton « <0xXX> » est cherché
     à son texte ; à défaut, l'octet seul s'il est ASCII) ;
  5. add_bos vrai sans clé (l'en-tête a le dernier mot), BOS 1 et EOS 2 sans clé.
Pas de tokenizer.ggml.merges : seuls les scores comptent. Décodage jeton par jeton : « ▁ » redevient une espace, un
jeton d'octet son octet ; l'espace ajoutée en tête n'est pas retirée (decoder(encoder(« a »)) = « ▁a » = « a » précédé
d'une espace, comme les pièces que llama.cpp rend une à une).
"""
from __future__ import annotations

import heapq
from functools import lru_cache

from ..tokeniseur import NORMAL, OCTET, Tokeniseur
from .commun import A_INUTILISE, A_ISOLER, attributs, jetons_a_isoler, partitionner, speciaux_de

METAESPACE = "▁"
BLANCS_C = " \t\n\v\f\r"                # isspace() du C : ce que tokenizer_st_partition retire autour d'un jeton


def sans_blancs_apres(meta: dict, ids: dict[str, int], a_isoler: list[tuple[str, int, int]]) -> set[int]:
    """Jetons après lesquels llama.cpp retire les blancs (RSTRIP) : réglage propre à Phi-3, choisi au nom du modèle."""
    nom = str(meta.get("general.name") or "").lower()
    if "phi-3" not in nom and "phi3" not in nom:
        return set()
    garde = {i for _, i, _ in a_isoler}
    if "</s>" in ids:
        garde.add(ids["</s>"])
    for texte in ("<unk>", "<s>", "<|endoftext|>"):
        garde.discard(ids.get(texte))
    return garde


class Spm(Tokeniseur):
    famille = "spm"

    def __init__(self, meta: dict):
        modele = meta.get("tokenizer.ggml.model")
        if modele != "llama":
            raise ValueError(f"Spm : tokeniseur « {modele} » reçu, « llama » (SentencePiece) attendu")
        self.jetons: list[str] = list(meta["tokenizer.ggml.tokens"])
        self.ids: dict[str, int] = {j: i for i, j in enumerate(self.jetons)}   # le dernier gagne, comme llama.cpp
        n = len(self.jetons)
        self.scores: list[float] = [float(s) for s in (meta.get("tokenizer.ggml.scores") or [0.0] * n)]
        self.types: list[int] = list(meta.get("tokenizer.ggml.token_type") or [NORMAL] * n)
        self.attr = attributs(self.jetons, self.types, meta, self.ids)
        self.speciaux = speciaux_de(self.jetons, self.attr)
        self._a_isoler = jetons_a_isoler(self.jetons, self.attr)
        self._rstrip = sans_blancs_apres(meta, self.ids, self._a_isoler)
        # Repli octet par octet (byte_to_token de llama.cpp : le texte « <0xXX> », sinon l'octet seul)
        self._octet_vers_id: dict[int, int] = {}
        for o in range(256):
            i = self.ids.get(f"<0x{o:02X}>")
            if i is None and o < 128:
                i = self.ids.get(chr(o))
            if i is not None:
                self._octet_vers_id[o] = i
        # Décodage : seuls les jetons de type octet rendent un octet (token_to_byte)
        self._valeur_octet: dict[int, int] = {}
        for i, (j, t) in enumerate(zip(self.jetons, self.types)):
            if t == OCTET and len(j) == 6 and j.startswith("<0x") and j.endswith(">"):
                self._valeur_octet[i] = int(j[3:5], 16)
        self.prefixe = bool(meta.get("tokenizer.ggml.add_space_prefix", True))
        self.fin_de_texte = meta.get("tokenizer.ggml.eos_token_id", 2)
        self.bos = meta.get("tokenizer.ggml.bos_token_id", 1)
        self.ajoute_bos = bool(meta.get("tokenizer.ggml.add_bos_token", True))
        self.ajoute_eos = bool(meta.get("tokenizer.ggml.add_eos_token", False))
        self._spm = lru_cache(maxsize=16384)(self._spm_morceau)
        self._octets_jeton: dict[int, bytes] = {}

    # ---------- encodage

    def _spm_morceau(self, texte: str) -> tuple[int, ...]:
        """Un morceau déjà échappé (« ▁ » pour l'espace) → identifiants, par fusions de meilleur score."""
        symboles = list(texte)
        n = len(symboles)
        if n == 0:
            return ()
        suivant = list(range(1, n)) + [-1]
        precedent = list(range(-1, n - 1))
        tas: list[tuple[float, int, int, int]] = []

        def essayer(g: int, d: int) -> None:
            if g < 0 or d < 0:
                return
            paire = symboles[g] + symboles[d]
            i = self.ids.get(paire)
            if i is not None:                          # file : meilleur score d'abord, puis le plus à gauche
                heapq.heappush(tas, (-self.scores[i], g, d, len(paire)))

        for k in range(1, n):
            essayer(k - 1, k)
        while tas:
            _, g, d, taille = heapq.heappop(tas)
            if not symboles[g] or not symboles[d] or len(symboles[g]) + len(symboles[d]) != taille:
                continue                               # paire périmée : l'un des deux a déjà fusionné
            symboles[g] += symboles[d]
            symboles[d] = ""
            suivant[g] = suivant[d]
            if suivant[d] >= 0:
                precedent[suivant[d]] = g
            essayer(precedent[g], g)
            essayer(g, suivant[g])
        sortie: list[int] = []
        k = 0
        while k >= 0:
            s = symboles[k]
            i = self.ids.get(s)
            if i is not None:
                sortie.append(i)
            else:                                      # caractère hors du vocabulaire : <0xXX> par octet
                sortie.extend(self._octet_vers_id[o] for o in s.encode("utf-8") if o in self._octet_vers_id)
            k = suivant[k]
        return tuple(sortie)

    def encoder(self, texte: str, speciaux: bool = True) -> list[int]:
        """Texte → identifiants. speciaux=False : seuls les jetons « utilisateur » sont reconnus tels quels."""
        sortie: list[int] = []
        apres_special, retirer = True, False           # « prefix with space if previous is special »
        for morceau in partitionner(texte, self._a_isoler, speciaux):
            if isinstance(morceau, int):
                sortie.append(morceau)
                apres_special, retirer = True, morceau in self._rstrip
                continue
            if retirer:
                morceau, retirer = morceau.lstrip(BLANCS_C), False
                if not morceau:
                    continue
            if self.prefixe and apres_special:
                morceau = " " + morceau
            apres_special = False
            sortie.extend(self._spm(morceau.replace(" ", METAESPACE)))
        return sortie

    # ---------- décodage

    def _octets_de(self, i: int) -> bytes:
        b = self._octets_jeton.get(i)
        if b is None:
            if i in self._valeur_octet:
                b = bytes([self._valeur_octet[i]])
            elif self.attr[i] & A_ISOLER:
                b = self.jetons[i].encode("utf-8")
            elif self.attr[i] & A_INUTILISE:
                b = b""
            else:
                b = self.jetons[i].replace(METAESPACE, " ").encode("utf-8")
            self._octets_jeton[i] = b
        return b

    def octets(self, ids: list[int]) -> bytes:
        return b"".join(self._octets_de(i) for i in ids)
