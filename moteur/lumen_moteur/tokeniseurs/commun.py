# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Briques communes aux familles, écrites pour donner les mêmes jetons que llama.cpp :

  - attributs des jetons (llama_vocab::impl::load) : le type de l'en-tête, puis quelques jetons reconnus à leur texte
    deviennent « contrôle » même s'ils sont écrits normaux (fin de génération, FIM) ;
  - isolement des jetons spéciaux (tokenizer_st_partition) : du plus long au plus court, chaque jeton coupe tous les
    morceaux de texte restants ; les jetons « utilisateur » sont isolés même quand on n'analyse pas les spéciaux ;
  - pré-découpage (unicode_regex_split) : les trous entre deux correspondances restent des morceaux ;
  - fusions BPE (llm_tokenizer_bpe_session) : la paire de plus petit rang d'abord, la plus à gauche à rang égal.
"""
from __future__ import annotations

import heapq

from ..tokeniseur import CONTROLE, INCONNU, INUTILISE, NORMAL, OCTET, UTILISATEUR

# Attributs de llama.cpp (llama_token_attr), un bit chacun
A_INCONNU, A_INUTILISE, A_NORMAL, A_CONTROLE, A_UTILISATEUR, A_OCTET = 1, 2, 4, 8, 16, 32
_ATTR_DU_TYPE = {INCONNU: A_INCONNU, INUTILISE: A_INUTILISE, NORMAL: A_NORMAL, CONTROLE: A_CONTROLE,
                 UTILISATEUR: A_UTILISATEUR, OCTET: A_OCTET}
A_ISOLER = A_CONTROLE | A_UTILISATEUR | A_INCONNU    # cache_special_tokens de llama.cpp

# Jetons de fin de génération : llama.cpp les met dans special_eog_ids et leur ajoute l'attribut contrôle, quel que
# soit leur type (liste relevée dans le llama-server d'Ollama 0.40.18). « <|user|> » et « <|observation|> » n'y
# entrent que pour un pre_type (62) qui n'est aucun des modèles de l'utilisateur : omis.
FIN_DE_GENERATION = (
    "<|eot_id|>", "<|eot|>", "<|im_end|>", "<|end|>", "<|return|>", "<|call|>", "<|flush|>", "<|calls|>",
    "<end_of_turn>", "<|endoftext|>", "</s>", "<|eom_id|>", "<EOT>", "_<EOT>", "[EOT]", "[EOS]", "<|end_of_text|>",
    "<end_of_utterance>", "<eos>", "<turn|>", "<|tool_response>", "<｜end▁of▁sentence｜>", "[e~[",
    "<|ifm|im_end|>",
)
# « </s> » redevient normal (et sort des fins de génération) si l'un de ceux-ci est aussi dans le vocabulaire (Gemma 4)
_SANS_FIN_S = ("<|tool_response>", "<|plamo:eos|>", '<rfl:parameter name="')

# Jetons FIM : contrôle aussi, si l'en-tête ne donne pas déjà l'identifiant de ce rôle
FIM = {
    "tokenizer.ggml.fim_pre_token_id": ("<|fim_prefix|>", "<fim-prefix>", "<fim_prefix>", "<｜fim▁begin｜>",
                                        "<PRE>", "▁<PRE>", "<|code_prefix|>", "<|plamo:fim_prefix|>"),
    "tokenizer.ggml.fim_suf_token_id": ("<|fim_suffix|>", "<fim-suffix>", "<fim_suffix>", "<｜fim▁hole｜>",
                                        "<SUF>", "▁<SUF>", "<|code_suffix|>", "<|plamo:fim_suffix|>"),
    "tokenizer.ggml.fim_mid_token_id": ("<|fim_middle|>", "<fim-middle>", "<fim_middle>", "<｜fim▁end｜>",
                                        "<MID>", "▁<MID>", "<|code_middle|>", "<|plamo:fim_middle|>"),
    "tokenizer.ggml.fim_pad_token_id": ("<|fim_pad|>", "<fim-pad>", "<fim_pad>", "<PAD>", "[PAD]"),
    "tokenizer.ggml.fim_rep_token_id": ("<|fim_repo|>", "<|repo_name|>", "<fim-repo>", "<REPO>", "<reponame>"),
    "tokenizer.ggml.fim_sep_token_id": ("<|file_sep|>", "<|plamo:file_separator|>"),
}


def attributs(jetons: list[str], types: list[int], meta: dict, ids: dict[str, int]) -> list[int]:
    """Attributs de chaque jeton, comme llama.cpp les a après le chargement du vocabulaire.

    llama.cpp ne retient qu'un jeton FIM par rôle (le premier trouvé dans une table de hachage) : ici tous ceux de la
    liste, ce qui revient au même tant qu'un vocabulaire n'en a qu'un par rôle (c'est le cas des modèles de
    l'utilisateur)."""
    attr = [_ATTR_DU_TYPE.get(t, 0) for t in types]
    for cle, textes in FIM.items():                    # dans l'ordre de llama.cpp : FIM, fins de génération, </s>
        if meta.get(cle) is None:
            for texte in textes:
                i = ids.get(texte)
                if i is not None:
                    attr[i] |= A_CONTROLE
    for texte in FIN_DE_GENERATION:
        i = ids.get(texte)
        if i is not None:
            attr[i] |= A_CONTROLE
    if "</s>" in ids and any(t in ids for t in _SANS_FIN_S):
        attr[ids["</s>"]] = A_NORMAL
    return attr


def speciaux_de(jetons: list[str], attr: list[int]) -> dict[str, int]:
    """Le dictionnaire `speciaux` des familles : jetons contrôle ou utilisateur (après les règles de llama.cpp)."""
    return {j: i for i, j in enumerate(jetons) if attr[i] & (A_CONTROLE | A_UTILISATEUR)}


def jetons_a_isoler(jetons: list[str], attr: list[int]) -> list[tuple[str, int, int]]:
    """(texte, identifiant, attributs) des jetons à repérer tels quels dans le texte, les plus longs d'abord."""
    liste = [(j, i, attr[i]) for i, j in enumerate(jetons) if attr[i] & A_ISOLER and j]
    liste.sort(key=lambda e: (-len(e[0]), e[1]))
    return liste


def partitionner(texte: str, a_isoler: list[tuple[str, int, int]], speciaux: bool) -> list[str | int]:
    """Texte → morceaux de texte (str) et jetons spéciaux (int), dans l'ordre.

    speciaux=False : comme llama.cpp avec parse_special=false, les jetons contrôle et inconnus restent du texte ;
    seuls les jetons « utilisateur » sans attribut contrôle sont isolés."""
    morceaux: list[str | int] = [texte] if texte else []
    for motif, ident, genre in a_isoler:
        if not speciaux and genre & (A_CONTROLE | A_INCONNU):
            continue
        if not any(isinstance(m, str) and motif in m for m in morceaux):
            continue
        nouveaux: list[str | int] = []
        for m in morceaux:
            if isinstance(m, int) or motif not in m:
                nouveaux.append(m)
                continue
            for k, bout in enumerate(m.split(motif)):    # occurrences sans chevauchement, de gauche à droite
                if k:
                    nouveaux.append(ident)
                if bout:
                    nouveaux.append(bout)
        morceaux = nouveaux
    return morceaux


def decouper(texte: str, motifs: list) -> list[str]:
    """Applique les expressions compilées à la suite ; ce qu'aucune ne reconnaît reste un morceau à part."""
    morceaux = [texte]
    for motif in motifs:
        nouveaux: list[str] = []
        for m in morceaux:
            pos = 0
            for x in motif.finditer(m):
                if x.start() > pos:
                    nouveaux.append(m[pos:x.start()])
                if x.end() > x.start():
                    nouveaux.append(x.group())
                pos = x.end()
            if pos < len(m):
                nouveaux.append(m[pos:])
        morceaux = nouveaux
    return morceaux


def lire_fusions(fusions: list[str]) -> dict[tuple[str, str], int]:
    """tokenizer.ggml.merges → rang de chaque paire. Comme llama.cpp : coupure au premier espace après le premier
    caractère, et la première occurrence d'une paire garde son rang."""
    rangs: dict[tuple[str, str], int] = {}
    for rang, f in enumerate(fusions):
        p = f.find(" ", 1)
        if p < 0:
            continue
        rangs.setdefault((f[:p], f[p + 1:]), rang)
    return rangs


def fusionner(symboles: list[str], rangs: dict[tuple[str, str], int]) -> list[str]:
    """Fusions BPE avec une file de priorité : O(n log n), utile pour les longs morceaux (lignes de Gemma 4, CJK).
    Même résultat que « fusionner la paire de plus petit rang, la plus à gauche, jusqu'à ce qu'il n'y en ait plus »."""
    n = len(symboles)
    if n < 2:
        return list(symboles)
    texte = list(symboles)
    suivant = list(range(1, n)) + [-1]
    precedent = list(range(-1, n - 1))
    tas = []
    for i in range(n - 1):
        r = rangs.get((texte[i], texte[i + 1]))
        if r is not None:
            tas.append((r, i, i + 1, texte[i] + texte[i + 1]))
    heapq.heapify(tas)
    while tas:
        _, g, d, fusion = heapq.heappop(tas)
        if not texte[g] or not texte[d] or texte[g] + texte[d] != fusion:
            continue                                   # paire périmée : l'un des deux a déjà changé
        texte[g], texte[d] = fusion, ""
        s = suivant[d]
        suivant[g] = s
        if s >= 0:
            precedent[s] = g
            r = rangs.get((fusion, texte[s]))
            if r is not None:
                heapq.heappush(tas, (r, g, s, fusion + texte[s]))
        p = precedent[g]
        if p >= 0:
            r = rangs.get((texte[p], fusion))
            if r is not None:
                heapq.heappush(tas, (r, p, g, texte[p] + fusion))
    return [t for t in texte if t]
