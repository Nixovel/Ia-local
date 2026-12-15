# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Tokeniseur BPE « par octets » (famille GPT-2), construit à partir des clés tokenizer.ggml.* d'un GGUF.

Étapes de l'encodage :
  1. les jetons spéciaux (<|im_start|>, <think>…) sont repérés tels quels dans le texte ;
  2. le reste est pré-découpé avec l'expression régulière du modèle (« qwen35 » pour Qwen3.8) ;
  3. chaque morceau est converti en octets, chaque octet en un caractère imprimable (table de GPT-2),
     puis les fusions BPE sont appliquées, la mieux classée d'abord, jusqu'à ce qu'aucune ne s'applique.
Le décodage fait le chemin inverse : jetons → caractères → octets → UTF-8.

Registre des familles : `Tokeniseur(meta)` regarde tokenizer.ggml.model et tokenizer.ggml.pre et renvoie la classe
inscrite dans REGISTRE (lumen_moteur/tokeniseurs/<famille>.py). qwen35 aussi passe par une famille
(tokeniseurs/qwen35.py, exacte llama.cpp : 207/207 contre Ollama au relevé R0 du 2026-11-26).

Le code de la classe ci-dessous est l'ancien tokeniseur de qwen35, gardé tel quel ; on l'obtient explicitement par
TokeniseurHistorique(meta). Il diffère de llama.cpp sur deux points : un morceau déjà présent dans le vocabulaire y
vaut un seul jeton (444 jetons chinois de Qwen3.8 ne sortent pas des fusions : 205/207 au relevé R0), et seuls les
jetons de type contrôle ou utilisateur y sont isolés (pas les fins de génération écrites « normales », comme </s>).
"""
from __future__ import annotations

import importlib
from functools import lru_cache

import regex

from .tokeniseurs.decoupages import DECOUPAGES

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
# Les autres BPE par octets (une seule expression chacun) ; le catalogue s'en sert pour dire « pris en charge »
PRE_DECOUPAGE.update({pre: motifs[0] for pre, motifs in DECOUPAGES.items() if len(motifs) == 1})

# Types de jetons dans tokenizer.ggml.token_type
NORMAL, INCONNU, CONTROLE, UTILISATEUR, INUTILISE, OCTET = 1, 2, 3, 4, 5, 6

# Registre : (tokenizer.ggml.model, tokenizer.ggml.pre) → « module:Classe ». pre=None : toute valeur de pre.
# Les modules ne sont importés qu'au premier usage. Une famille nouvelle s'ajoute par inscrire().
REGISTRE: dict[tuple[str, str | None], str] = {
    ("gpt2", "qwen35"): "lumen_moteur.tokeniseurs.qwen35:Qwen35",   # R0 : 207/207 contre Ollama (historique : 205/207)
    ("gpt2", "qwen4"): "lumen_moteur.tokeniseurs.qwen35:Qwen35",    # Qwen4-35B-A3B : même vocabulaire et même
                                                                    # pré-découpage (vérifié contre llama.cpp, /tokenize)
    ("gpt2", "qwen2"): "lumen_moteur.tokeniseurs.qwen2:Qwen2",
    ("gpt2", "deepseek-r1-qwen"): "lumen_moteur.tokeniseurs.qwen2:Qwen2",
    ("gpt2", "llama-bpe"): "lumen_moteur.tokeniseurs.llama_bpe:LlamaBpe",
    ("gpt2", "llama3"): "lumen_moteur.tokeniseurs.llama_bpe:LlamaBpe",
    ("gpt2", "llama-v3"): "lumen_moteur.tokeniseurs.llama_bpe:LlamaBpe",
    ("gpt2", "inkling2"): "lumen_moteur.tokeniseurs.inkling2:Inkling2",
    ("gpt2", "tekken"): "lumen_moteur.tokeniseurs.tekken:Tekken",                  # A7 : Mistral Small 3.x, Magistral
    ("gpt2", "gpt-4o"): "lumen_moteur.tokeniseurs.gpt4o:Gpt4o",                    # A7 : gpt-oss, Phi-4-mini
    ("gpt2", "dbrx"): "lumen_moteur.tokeniseurs.dbrx:Dbrx",                        # A7 : Phi-4 14B
    ("gpt2", "deepseek-llm"): "lumen_moteur.tokeniseurs.deepseek:DeepseekLlm",     # A7 : DeepSeek V2, V2.5
    ("gpt2", "deepseek-v3"): "lumen_moteur.tokeniseurs.deepseek:DeepseekV3",       # A7 : DeepSeek V3, R1
    ("gpt2", "joyai-llm"): "lumen_moteur.tokeniseurs.deepseek:DeepseekV3",         # DeepSeek V4 (mêmes règles)
    ("llama", "default"): "lumen_moteur.tokeniseurs.spm:Spm",                      # A7 : SentencePiece (Phi-3…)
    ("gemma4", None): "lumen_moteur.tokeniseurs.gemma4:Gemma4",
    ("bert", None): "lumen_moteur.tokeniseurs.bert:Bert",
}


def inscrire(modele: str, pre: str | None, chemin: str) -> None:
    """Ajoute une famille au registre (chemin « paquet.module:Classe »)."""
    REGISTRE[(modele, pre)] = chemin


def pris_en_charge(meta: dict) -> str | None:
    """None si le tokeniseur de ce GGUF est connu, sinon la raison (en français), sans rien construire."""
    modele = meta.get("tokenizer.ggml.model")
    pre = meta.get("tokenizer.ggml.pre", "")
    if (modele, pre) in REGISTRE or (modele, None) in REGISTRE:
        return None
    if not any(m == modele for m, _ in REGISTRE):
        connus = ", ".join(sorted({m for m, _ in REGISTRE}))
        return f"tokeniseur « {modele} » non pris en charge (familles connues : {connus})"
    connus = ", ".join(sorted(p for m, p in REGISTRE if m == modele and p))
    return f"règle de pré-découpage « {pre} » inconnue (connues pour « {modele} » : {connus})"


def classe_pour(meta: dict) -> type:
    """La classe de tokeniseur qui convient à ce GGUF (ValueError si aucune)."""
    raison = pris_en_charge(meta)
    if raison:
        raise ValueError(raison)
    modele = meta.get("tokenizer.ggml.model")
    chemin = REGISTRE.get((modele, meta.get("tokenizer.ggml.pre", ""))) or REGISTRE[(modele, None)]
    module, nom = chemin.split(":")
    return getattr(importlib.import_module(module), nom)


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
    """Point d'entrée commun : Tokeniseur(meta) construit la famille du registre. Le code de cette classe est l'ancien
    BPE par octets de qwen35, qu'on obtient explicitement par TokeniseurHistorique(meta).

    Toutes les familles offrent : jetons, ids, speciaux, fin_de_texte, bos, ajoute_bos, ajoute_eos,
    encoder(texte, speciaux=True), encoder_prompt(texte), octets(ids), decoder(ids)."""

    famille = "qwen35-historique"

    def __new__(cls, meta: dict | None = None, *args, **kwargs):
        if cls is Tokeniseur and meta is not None:
            cls = classe_pour(meta)                    # __init__ de la classe trouvée est appelé ensuite
        return super().__new__(cls)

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
        # BOS / EOS ajoutés par encoder_prompt (add_special de llama.cpp) ; faux pour qwen35 sauf en-tête contraire
        self.bos = meta.get("tokenizer.ggml.bos_token_id")
        self.ajoute_bos = bool(meta.get("tokenizer.ggml.add_bos_token", False))
        self.ajoute_eos = bool(meta.get("tokenizer.ggml.add_eos_token", False))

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

    def encoder_prompt(self, texte: str, speciaux: bool = True) -> list[int]:
        """Comme llama.cpp avec add_special : encoder(), plus BOS / EOS (ou [CLS] / [SEP]) si l'en-tête le demande.
        Rien n'empêche un double BOS si le texte en contient déjà un (llama.cpp ne fait qu'avertir)."""
        return self._bornes(self.encoder(texte, speciaux))

    def _bornes(self, ids: list[int]) -> list[int]:
        if self.ajoute_bos and self.bos is not None:
            ids = [self.bos] + ids
        if self.ajoute_eos and self.fin_de_texte is not None:
            ids = ids + [self.fin_de_texte]
        return ids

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


class TokeniseurHistorique(Tokeniseur):
    """L'ancien tokeniseur de qwen35 (Qwen3.8-Flash-Next), sans passer par le registre. Pour comparer ou rejouer
    d'anciennes mesures : il n'est plus celui du moteur (voir tokeniseurs/qwen35.py)."""
