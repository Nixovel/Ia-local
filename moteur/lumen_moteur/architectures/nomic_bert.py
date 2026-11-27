# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
nomic-bert (nomic-embed-text v1.5, 137 M de paramètres) : un ENCODEUR de plongements, écrit UNE fois contre
l'interface de calcul F (calcul/interface.py), sans MLX ni ggml : docs/multiplateforme.md, lot E1. Ni génération ni
cache KV : encoder(textes) → (n, 768), à la place d'etat_neuf et avancer (drapeau Architecture.embeddings).

Un texte devient [CLS] … [SEP] (tokeniseurs/bert.py, WordPiece) ; AUCUN préfixe n'est ajouté : comme Ollama, on
plonge le texte tel qu'il est donné. Les modèles nomic attendent « search_query: », « search_document: »,
« classification: » ou « clustering: » en tête : c'est à l'appelant de les écrire (les relevés de R0 le font).

Passe avant, pour T jetons x (T, E) (encodeur « post-norme » de BERT, positions par RoPE) :
  x = layer_norm(token_embd[ids] + token_types[0], token_embd_norm)       un seul segment : le type 0 (« phrase A »)
  pour chaque couche :
    q, k, v = découpage de lin(x, attn_qkv) en trois blocs de E colonnes, têtes (H, D)
    q, k = rope(q), rope(k)        paires (i, i + D/2) (« neox »), base {arch}.rope.freq_base (1 000), positions
                                   0 … n − 1 dans CHAQUE texte
    o = attention(q, k, v, échelle 1/√D, bidirectionnelle)                 un texte ne voit que ses propres jetons
    x = layer_norm(x + lin(o, attn_output), attn_output_norm)
    x = layer_norm(x + lin(swiglu(lin(x, ffn_gate), lin(x, ffn_up)), ffn_down), layer_output_norm)
  regroupement {arch}.pooling_type : 1 moyenne des n jetons (nomic), 2 [CLS], 3 dernier jeton
  normalisation L2 (norme 1), comme les vecteurs que rend /api/embed d'Ollama (relevé R0 : normes de 1 à 1e-6 près).

Lots de textes : chaque passe prend B textes, complétés par [PAD] jusqu'à la longueur L du plus long (masque de
remplissage) ; les projections, normes et la RoPE voient B·L jetons d'un coup, l'attention de chaque texte reçoit un
masque additif (L, L) qui met −inf sur les colonnes du remplissage, et le regroupement ne compte que les vrais jetons.
Les textes sont rangés du plus long au plus court, puis rendus dans l'ordre demandé ; une passe tient au plus
`jetons_par_passe` jetons, remplissage compris (2 048, le -ub de llama-server chez Ollama), et un texte n'entre dans
un lot que s'il y perd au plus max(16, L/4) jetons de remplissage (sinon un texte de 578 jetons ferait compléter
deux phrases courtes jusqu'à 578 : le lot serait deux fois plus lent que les textes un par un). Un lot donne les
mêmes vecteurs que chaque texte seul, aux arrondis près (tests/test_arch_nomic.py).

Trop long : au-delà de min(Plan.contexte, {arch}.context_length) jetons (2 048), le texte est tronqué (ses premiers
jetons, puis [SEP]) si tronquer=True, comme « truncate » d'Ollama par défaut ; sinon TexteTropLong (ValueError).

Tout ce qui manque ou n'est pas calculé ici (attention causale, regroupement « aucun » ou « rang », positions
apprises de BERT, experts de nomic-bert-moe, tenseur inconnu, YaRN) est refusé au chargement, en français, par
catalogue.ModeleNonPrisEnCharge.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Sequence

import numpy as np

from ..catalogue import ModeleNonPrisEnCharge
from ..gguf import TableauSaute
from ..quants import DECODEURS
from ..tokeniseur import Tokeniseur
from . import Architecture, ArchitectureInconnue, Plan, inscrire

ARCH = "nomic-bert"
JETONS_PAR_PASSE = 2048    # jetons d'une passe, remplissage compris (le -ub 2048 de llama-server chez Ollama)
REMPLISSAGE_ADMIS = 16     # remplissage toujours admis pour un texte d'un lot ; au-delà, au plus le quart de L
# {arch}.pooling_type (llama_pooling_type de llama.cpp) → regroupement ; 0 (aucun) et 4 (rang) sont refusés
REGROUPEMENTS = {1: "moyenne", 2: "cls", 3: "dernier"}

# Tenseurs de chaque couche : nom dans le GGUF → nom ici (biais facultatifs, « b » + nom)
MATRICES = {"attn_qkv": "qkv", "attn_output": "o", "ffn_gate": "porte", "ffn_up": "haut", "ffn_down": "bas"}
NORMES = {"attn_output_norm": "norme_attn", "layer_output_norm": "norme_sortie"}


class TexteTropLong(ValueError):
    """Un texte a plus de jetons que le contexte du modèle et l'appelant a refusé la troncature."""

    def __init__(self, indice: int, jetons: int, contexte: int):
        super().__init__(f"le texte n° {indice} ({jetons} jetons) dépasse le contexte du modèle ({contexte} jetons) : "
                         f"input exceeds maximum context length")
        self.indice, self.jetons, self.contexte = indice, jetons, contexte


@dataclass(frozen=True)
class Hyper:
    """Hyperparamètres d'un GGUF nomic-bert, lus dans l'en-tête et vérifiés contre les tenseurs."""

    couches: int
    plongement: int            # E : dimension des vecteurs rendus
    ff: int                    # largeur cachée du SwiGLU
    tetes: int                 # H
    dim_tete: int              # D = E / H
    vocabulaire: int
    contexte: int              # {arch}.context_length
    eps: float                 # LayerNorm
    rope_dims: int
    rope_base: float
    regroupement: str          # "moyenne", "cls" ou "dernier"
    biais: tuple[str, ...]     # projections qui ont un biais (« attn_qkv »…), les mêmes à chaque couche


def _refus(meta: dict, message: str) -> ModeleNonPrisEnCharge:
    nom = meta.get("general.name") or meta.get("general.architecture") or "?"
    return ModeleNonPrisEnCharge(f"{nom} : {message}")


def lire_hyper(gguf) -> Hyper:
    """
    Lit et vérifie les hyperparamètres de `gguf` (gguf.ouvrir ; la lecture légère suffit, les poids ne servent pas).
    Refuse par ModeleNonPrisEnCharge, avec la raison en français : clé ou tenseur obligatoire absent, forme
    incohérente, format que quants.py ne décode pas, tenseur inconnu, et ce qui n'est pas calculé ici.
    """
    m, t = gguf.meta, gguf.tenseurs
    arch = str(m.get("general.architecture", ""))
    if arch != ARCH:
        raise ArchitectureInconnue(f"architecture « {arch} » : architectures/nomic_bert.py lit {ARCH}")

    def cle(nom: str, defaut=None, *, obligatoire: bool = False):
        v = m.get(f"{arch}.{nom}", defaut)
        if v is None and obligatoire:
            raise _refus(m, f"clé {arch}.{nom} absente de l'en-tête (fichier GGUF incomplet)")
        return v

    def entier(nom: str, defaut=None, *, obligatoire: bool = False) -> int | None:
        v = cle(nom, defaut, obligatoire=obligatoire)
        if v is None:
            return None
        if isinstance(v, bool) or not isinstance(v, (int, float)) or int(v) != v or int(v) <= 0:
            raise _refus(m, f"{arch}.{nom} = {v!r} : entier positif attendu")
        return int(v)

    L = entier("block_count", obligatoire=True)
    E = entier("embedding_length", obligatoire=True)
    H = entier("attention.head_count", obligatoire=True)
    contexte = entier("context_length", obligatoire=True)
    eps = float(cle("attention.layer_norm_epsilon", obligatoire=True))
    if E % H:
        raise _refus(m, f"{E} dimensions pour {H} têtes : il faut un multiple")
    D = E // H
    Hkv = entier("attention.head_count_kv", H)
    if Hkv != H:
        raise _refus(m, f"{H} têtes de requêtes pour {Hkv} têtes kv : nomic-bert n'a pas de GQA")
    if cle("attention.causal", False):
        raise _refus(m, "attention causale : architectures/nomic_bert.py n'encode qu'en bidirectionnel")
    if cle("expert_count") or cle("moe_every_n_layers"):
        raise _refus(m, "experts (nomic-bert-moe) : pas encore pris en charge")
    regroupement = cle("pooling_type", 1)
    if regroupement not in REGROUPEMENTS:
        raise _refus(m, f"{arch}.pooling_type = {regroupement!r} : seuls 1 (moyenne), 2 ([CLS]) et 3 (dernier jeton) "
                        f"sont calculés")
    rope_dims = entier("rope.dimension_count", D)
    if rope_dims % 2 or rope_dims > D:
        raise _refus(m, f"{arch}.rope.dimension_count = {rope_dims} : pair et au plus {D} attendu")
    type_echelle = str(cle("rope.scaling.type", "none") or "none").lower()
    if type_echelle != "none":
        raise _refus(m, f"mise à l'échelle RoPE « {type_echelle} » pas encore prise en charge")
    base = float(cle("rope.freq_base", 10000.0))

    def forme(nom: str) -> tuple[int, ...] | None:
        x = t.get(nom)
        return None if x is None else tuple(reversed(x.dims))

    attendus: set[str] = set()

    def exiger(nom: str, attendue: tuple[int, ...] | None = None) -> tuple[int, ...]:
        f = forme(nom)
        if f is None:
            raise _refus(m, f"tenseur {nom} absent du fichier")
        if attendue is not None and f != attendue:
            raise _refus(m, f"tenseur {nom} de forme {f}, attendu {attendue} d'après l'en-tête")
        if t[nom].nom_type not in DECODEURS:
            raise _refus(m, f"tenseur {nom} au format {t[nom].nom_type}, pas encore décodé (quants.py)")
        attendus.add(nom)
        return f

    V, E_emb = exiger("token_embd.weight")
    if E_emb != E:
        raise _refus(m, f"token_embd.weight de largeur {E_emb}, {arch}.embedding_length = {E}")
    vocab_cle = entier("vocab_size")
    if vocab_cle is not None and vocab_cle != V:
        raise _refus(m, f"{arch}.vocab_size = {vocab_cle} mais token_embd.weight a {V} lignes")
    nb_types, E_types = exiger("token_types.weight")
    if E_types != E or nb_types < 1:
        raise _refus(m, f"token_types.weight de forme {(nb_types, E_types)}, attendu (≥ 1, {E})")
    exiger("token_embd_norm.weight", (E,))
    exiger("token_embd_norm.bias", (E,))

    Fh = exiger("blk.0.ffn_up.weight")[0]
    ff_cle = entier("feed_forward_length")
    if ff_cle is not None and ff_cle != Fh:
        raise _refus(m, f"{arch}.feed_forward_length = {ff_cle} mais blk.0.ffn_up.weight a {Fh} lignes")
    formes = {"attn_qkv": (3 * E, E), "attn_output": (E, E), "ffn_gate": (Fh, E), "ffn_up": (Fh, E),
              "ffn_down": (E, Fh)}
    biais = tuple(p for p in formes if f"blk.0.{p}.bias" in t)
    for l in range(L):
        b = f"blk.{l}."
        for p, f in formes.items():
            exiger(b + p + ".weight", f)
        for p in biais:
            exiger(b + p + ".bias", (formes[p][0],))
        for p in NORMES:
            exiger(b + p + ".weight", (E,))
            exiger(b + p + ".bias", (E,))
    inconnus = sorted(set(t) - attendus)
    if inconnus:
        raise _refus(m, f"tenseurs que nomic-bert n'a pas ({', '.join(inconnus[:4])}"
                        f"{'…' if len(inconnus) > 4 else ''}) : positions apprises, couche en plus, biais d'une seule "
                        f"couche ? fichier non pris en charge")
    return Hyper(couches=L, plongement=E, ff=Fh, tetes=H, dim_tete=D, vocabulaire=V, contexte=contexte, eps=eps,
                 rope_dims=rope_dims, rope_base=base, regroupement=REGROUPEMENTS[regroupement], biais=biais)


def normer(vecteurs: np.ndarray) -> np.ndarray:
    """Normalisation L2 ligne par ligne (norme 1), en float64 puis float32 ; un vecteur nul reste nul (comme
    common_embd_normalize de llama.cpp)."""
    v = np.asarray(vecteurs, dtype=np.float64)
    n = np.sqrt((v * v).sum(axis=-1, keepdims=True))
    return np.where(n > 0, v / np.where(n > 0, n, 1.0), 0.0).astype(np.float32)


@inscrire(ARCH)
class NomicBert(Architecture):
    """nomic-bert contre F (voir l'en-tête du module) : encoder(textes) → (n, dimension) float32."""

    embeddings = True
    instantanes = 0
    jetons_par_passe: int = JETONS_PAR_PASSE

    def __init__(self):
        self.h: Hyper | None = None
        self.plan = Plan()
        self.couches: list[dict] = []
        self.tok = None
        self.dimension = 0
        self.capacite = 0

    # ---------- chargement

    def charger(self, gguf, F, plan: Plan | None = None) -> None:
        if F is None:
            raise ModeleNonPrisEnCharge("architectures/nomic_bert.py calcule avec l'interface F : backend de calcul "
                                        "requis")
        plan = replace(plan) if plan is not None else Plan()
        h = lire_hyper(gguf)
        if isinstance(gguf.meta.get("tokenizer.ggml.tokens"), TableauSaute):
            raise ModeleNonPrisEnCharge("en-tête lu en mode léger (gguf.ouvrir(…, leger=True)) : le tokeniseur a "
                                        "besoin des jetons")
        try:
            self.tok = Tokeniseur(gguf.meta)
        except (KeyError, ValueError) as e:
            raise _refus(gguf.meta, f"tokeniseur illisible : {e}") from None
        self.F, self.plan, self.h = F, plan, h
        self.chemin = str(getattr(gguf, "fichiers", [""])[0])
        self.meta = gguf.meta
        self.nom = str(gguf.meta.get("general.name") or ARCH)          # « model » des réponses, faute de mieux
        self.contexte_max, self.vocabulaire, self.dimension = h.contexte, h.vocabulaire, h.plongement
        self.capacite = max(1, min(int(plan.contexte), h.contexte))
        self.remplissage = int(gguf.meta.get("tokenizer.ggml.padding_token_id", 0) or 0)
        if not 0 <= self.remplissage < h.vocabulaire:
            self.remplissage = 0
        self.emb = F.poids(gguf, "token_embd.weight")
        types = F.vers_numpy(F.poids(gguf, "token_types.weight", dense=True))
        self.type0 = F.entree(np.ascontiguousarray(types[:1], dtype=np.float32))        # (1, E) : le segment 0
        self.norme_emb = F.poids(gguf, "token_embd_norm.weight", dense=True)
        self.bnorme_emb = F.poids(gguf, "token_embd_norm.bias", dense=True)
        self.couches = []
        for l in range(h.couches):
            b = f"blk.{l}."
            c = {ici: F.poids(gguf, b + gg + ".weight") for gg, ici in MATRICES.items()}
            c.update({"b" + ici: (F.poids(gguf, b + gg + ".bias", dense=True) if gg in h.biais else None)
                      for gg, ici in MATRICES.items()})
            for gg, ici in NORMES.items():
                c[ici] = F.poids(gguf, b + gg + ".weight", dense=True)
                c["b" + ici] = F.poids(gguf, b + gg + ".bias", dense=True)
            self.couches.append(c)

    # ---------- pas de génération

    def etat_neuf(self):
        raise ModeleNonPrisEnCharge(f"{ARCH} est un modèle d'embeddings : il encode des textes (encoder), il ne génère "
                                    f"pas de réponse")

    def avancer(self, ids, etat, images=None, *, tous_les_logits: bool = False):
        self.etat_neuf()

    # ---------- encodage

    def jetons(self, textes: Sequence[str], *, tronquer: bool = True) -> list[list[int]]:
        """[CLS] … [SEP] de chaque texte ; au-delà de `capacite` jetons : tronqué (premiers jetons puis [SEP]) si
        tronquer, sinon TexteTropLong."""
        sortie = []
        for i, texte in enumerate(textes):
            if not isinstance(texte, str):
                raise TypeError(f"texte n° {i} : chaîne attendue, reçu {type(texte).__name__}")
            ids = self.tok.encoder_prompt(texte)
            if len(ids) > self.capacite:
                if not tronquer:
                    raise TexteTropLong(i, len(ids), self.capacite)
                fin = [self.tok.sep] if self.tok.sep is not None else []
                ids = ids[: self.capacite - len(fin)] + fin
            sortie.append(ids)
        return sortie

    def encoder(self, textes: Sequence[str] | str, *, tronquer: bool = True, normaliser: bool = True) -> np.ndarray:
        """Vecteurs des textes, (n, dimension) float32, dans l'ordre donné ; normaliser : norme 1 (comme Ollama),
        sinon le regroupement brut. Une chaîne seule est vue comme une liste d'un texte."""
        if isinstance(textes, str):
            textes = [textes]
        return self.encoder_ids(self.jetons(textes, tronquer=tronquer), normaliser=normaliser)

    def encoder_ids(self, sequences: Sequence[Sequence[int]], *, normaliser: bool = True) -> np.ndarray:
        """Vecteurs de séquences de jetons déjà faites (prises telles quelles, sans [CLS] ni [SEP] ajoutés)."""
        h = self.h
        seqs = [[int(i) for i in s] for s in sequences]
        for n, s in enumerate(seqs):
            if not s:
                raise ValueError(f"séquence n° {n} vide : au moins un jeton")
            if len(s) > self.capacite:
                raise TexteTropLong(n, len(s), self.capacite)
            if min(s) < 0 or max(s) >= h.vocabulaire:
                raise ValueError(f"séquence n° {n} : identifiant de jeton hors de [0, {h.vocabulaire})")
        sortie = np.zeros((len(seqs), h.plongement), dtype=np.float32)
        for lot in self.lots([len(s) for s in seqs]):
            sortie[lot] = self._passe([seqs[i] for i in lot])
        return normer(sortie) if normaliser else sortie

    def lots(self, longueurs: Sequence[int]) -> list[list[int]]:
        """Indices des séquences de chaque passe : rangées du plus long au plus court, un lot prend les suivantes tant
        qu'il tient dans `jetons_par_passe` (remplissage compris) et que chacune perd au plus
        max(REMPLISSAGE_ADMIS, L/4) jetons de remplissage (L : la plus longue du lot, la première)."""
        ordre = sorted(range(len(longueurs)), key=lambda i: -longueurs[i])
        lots: list[list[int]] = []
        for i in ordre:
            if lots:
                lot = lots[-1]
                L = longueurs[lot[0]]
                if (len(lot) + 1) * L <= self.jetons_par_passe and L - longueurs[i] <= max(REMPLISSAGE_ADMIS, L // 4):
                    lot.append(i)
                    continue
            lots.append([i])
        return lots

    def _rope(self, x, pos):
        h = self.h
        return self.F.rope(x, pos, dims=h.rope_dims, mode="neox", base=h.rope_base)

    def _passe(self, seqs: list[list[int]]) -> np.ndarray:
        """Une passe sur B séquences complétées à la longueur L de la plus longue → (B, E) regroupés, non normés."""
        F, h = self.F, self.h
        B, L = len(seqs), max(len(s) for s in seqs)
        N, E, H, D = B * L, h.plongement, h.tetes, h.dim_tete
        longueurs = [len(s) for s in seqs]
        ids = np.full((B, L), self.remplissage, dtype=np.int32)
        for b, s in enumerate(seqs):
            ids[b, : len(s)] = s
        pos = F.entree(np.tile(np.arange(L, dtype=np.int32), B))               # 0 … L − 1 dans chaque séquence
        # Masque de remplissage de chaque longueur : −inf sur les colonnes (clés) au-delà des vrais jetons
        masques = {}
        for n in set(longueurs):
            if n < L:
                ligne = np.where(np.arange(L) < n, 0.0, -np.inf).astype(np.float32)
                masques[n] = F.entree(np.ascontiguousarray(np.broadcast_to(ligne, (L, L))))
        # Poids du regroupement : moyenne des n vrais jetons, [CLS] (position 0) ou dernier vrai jeton
        poids = np.zeros((B, L, 1), dtype=np.float32)
        for b, n in enumerate(longueurs):
            if h.regroupement == "moyenne":
                poids[b, :n] = 1.0 / n
            else:
                poids[b, 0 if h.regroupement == "cls" else n - 1] = 1.0

        x = F.add(F.get_rows(self.emb, F.entree(ids.reshape(-1))), self.type0)           # (N, E)
        x = F.layer_norm(x, self.norme_emb, self.bnorme_emb, eps=h.eps)
        for c in self.couches:
            qkv = F.reshape(F.lin(x, c["qkv"], c["bqkv"]), (N, 3, E))
            qkv = F.contigu(F.permute(qkv, (1, 0, 2)))                                     # (3, N, E) : q, k, v
            q = F.reshape(self._rope(F.reshape(F.vue(qkv, 0, 0, 1), (N, H, D)), pos), (B, L, H, D))
            k = F.reshape(self._rope(F.reshape(F.vue(qkv, 0, 1, 2), (N, H, D)), pos), (B, L, H, D))
            v = F.reshape(F.vue(qkv, 0, 2, 3), (B, L, H, D))
            sorties = []
            for b, n in enumerate(longueurs):
                qb, kb, vb = (F.reshape(F.vue(z, 0, b, b + 1), (L, H, D)) for z in (q, k, v))
                sorties.append(F.attention(qb, kb, vb, echelle=D ** -0.5, causale=False, masque=masques.get(n)))
            o = sorties[0] if B == 1 else F.concat(sorties, axe=0)                         # (N, H, D)
            x = F.layer_norm(F.add(x, F.lin(F.reshape(o, (N, E)), c["o"], c["bo"])), c["norme_attn"],
                             c["bnorme_attn"], eps=h.eps)
            f = F.lin(F.swiglu(F.lin(x, c["porte"], c["bporte"]), F.lin(x, c["haut"], c["bhaut"])), c["bas"],
                      c["bbas"])
            x = F.layer_norm(F.add(x, f), c["norme_sortie"], c["bnorme_sortie"], eps=h.eps)
        z = F.sum(F.mul(F.reshape(x, (B, L, E)), F.entree(poids)), axe=1)                  # (B, E)
        F.calculer(z)
        return F.vers_numpy(z).astype(np.float32)

    def fermer(self) -> None:
        self.couches, self.emb, self.type0, self.norme_emb, self.bnorme_emb = [], None, None, None, None


__all__ = ["Hyper", "JETONS_PAR_PASSE", "NomicBert", "REGROUPEMENTS", "REMPLISSAGE_ADMIS", "TexteTropLong",
           "lire_hyper", "normer"]
