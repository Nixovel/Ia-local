# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
gemma4 (Gemma 4 12B dense, Gemma 4 26B-A4B à 128 experts), écrite contre l'interface de calcul F
(calcul/interface.py) : lot A3 de docs/multiplateforme.md. Texte seulement : la vision et l'audio sont le lot V2, la
tête MTP le lot M1.

En-tête (clés gemma4.*, relevées sur les deux modèles de l'utilisateur)
  block_count L, embedding_length E, feed_forward_length (FFN dense), attention.head_count H (16),
  attention.head_count_kv : un nombre PAR COUCHE (8 sur les couches à fenêtre ; 1 ou 2 sur les couches globales),
  attention.sliding_window_pattern : un booléen par couche (True : fenêtre glissante ; 5 sur 6), sliding_window W
  (1 024), key_length / value_length (512, couches globales), key_length_swa / value_length_swa (256),
  rope.dimension_count (512) et rope.freq_base (1e6) des couches globales, rope.dimension_count_swa (256) et
  rope.freq_base_swa (1e4) des couches à fenêtre, attention.layer_norm_rms_epsilon, final_logit_softcapping (30),
  expert_count N, expert_used_count k, expert_feed_forward_length (26B : 128, 8, 704).
  Refusées faute de modèle pour les vérifier : attention.shared_kv_layers > 0 et embedding_length_per_layer_input > 0
  (partage des clés et plongements par couche des Gemma 4 E2B et E4B).

Passe avant (x : flux résiduel (T, E) ; toutes les normes sont des RMSNorm de gain stocké tel quel, sans « +1 » :
les gains du GGUF valent ~1 à ~600, pas ~0)
  x = plongement(ids) · √E ; la sortie est liée aux plongements (pas de output.weight)
  couche l :
    attention   h = rms(x, attn_norm)
                q = rope(rms_tête(h·Wq, attn_q_norm)) ; k = rope(rms_tête(h·Wk, attn_k_norm))
                v = rms_tête(h·Wv), SANS gain ; couches globales : pas de attn_v, v = rms_tête(h·Wk) (k avant sa
                norme et sa rotation)
                échelle des scores 1 (les normes de q et k en tiennent lieu) ; GQA ; fenêtre W sur les couches à
                fenêtre (clé visible si pos_q − pos_k < W)
                x = x + rms(o·Wo, post_attention_norm)
    FFN         r = x
                y = ffn_down(geglu(ffn_gate·h, ffn_up·h)), h = rms(r, ffn_norm), GELU « tanh »
                MoE (26B) : les experts s'ajoutent au FFN dense, toujours actif (il tient lieu d'expert partagé) :
                  routeur : p = softmax(ffn_gate_inp · (rms(r) ⊙ ffn_gate_inp.scale / √E)), k plus grands,
                            poids = p_e / Σ p (choisis) × ffn_down_exps.scale[e]
                  experts : entrée rms(r, pre_ffw_norm_2) ; porte et haut fusionnés (ffn_gate_up_exps : la porte
                            d'abord, puis le haut) ; GeGLU ; ffn_down_exps
                  y = rms(y, post_ffw_norm_1) + rms(experts, post_ffw_norm_2)
                x = r + rms(y, post_ffw_norm)
    x = x · layer_output_scale (un nombre par couche)
  logits = 30 · tanh((rms(x, output_norm) · Embᵀ) / 30)
  RoPE « neox » ; couches globales : RoPE proportionnelle de Gemma 4 (seules les 64 premières paires tournent),
  écrite dans le GGUF par rope_freqs.weight (1 pour les 64 premières fréquences, 1e30 ensuite), passé à F.rope comme
  facteurs ; couches à fenêtre : RoPE ordinaire, sans facteurs.

Cache KV (F.cache_kv, type Plan.type_kv)
  couches globales  capacité C = min(Plan.contexte, context_length), positions écrites à leur numéro ;
  couches à fenêtre capacité bornée Cf = W + M − 1 (M = morceau, 512 jetons lus à la fois) : cache circulaire, la
                    position p va à la place p mod Cf ; une requête ne voit que W clés et un morceau en écrit au plus
                    M, donc rien d'utile n'est écrasé. Les positions des places (pos_k de F.attention) se déduisent
                    de la longueur lue : rien d'autre à garder dans l'état.
  12B en f16 à 32 768 jetons : ~0,5 Go pour les 8 couches globales, ~0,5 Go pour les 40 couches à fenêtre.

Instantanés : l'état est un EtatCouches (caches K et V par couche, copiés par F.copier) ; generateur.py le copie
par Architecture.copier_etat. instantanes vaut 4 (« rapide ») ou 2 (« econome »).

Tenseurs ignorés proprement : vision (v.*, mm.*), audio (a.*), tête MTP (mtp.*, *.nextn.*, couches au-delà de
block_count − nextn_predict_layers) ; ils sont comptés dans Gemma4.ignores, jamais chargés. Un autre tenseur
inattendu fait refuser le fichier (il changerait le calcul). tokenizer.ggml.suppress_tokens (12B : fins d'audio et
d'image) est relevé dans jetons_supprimes, pour l'échantillonnage ; les logits ne sont pas modifiés ici.

Extension de backend : F.noyau("moe_porte_haut", repli), signature (x (T, E), porte_haut (N, 2·Fe, E), bas
(N, E, Fe), ids (T, k) i32, poids (T, k) f32) → (T, E) : les experts à porte et haut fusionnés ; repli générique
par deux F.lin_id (moe_porte_haut ci-dessous).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Sequence

import numpy as np

from ..catalogue import ModeleNonPrisEnCharge
from . import Architecture, EtatCouches, Plan, inscrire

ARCH = "gemma4"
MORCEAU = 512                 # jetons lus par passe : borne la mémoire de la lecture du prompt et les caches à fenêtre
# Sur F-mlx puce (créneau du 27/11/2026, 12B Q4_K_M) : passes de 1 024 jetons (chaque passe y déquantifie les matrices
# en float16 : lecture de 2 296 jetons à 329 jetons/s au lieu de 318), et, en génération, F.calculer_async toutes les
# RELAIS_PUCE couches, pour que la puce calcule pendant que Python écrit la suite du graphe (≈ 4 ms par jeton) :
# 71,1 ms par jeton au lieu de 74,7 (A/B entrelacé).
MORCEAU_PUCE = 1024
# À experts (26B-A4B) : chaque passe convertit les experts choisis (presque tous sur un long prompt) au format affine
# float16 de MLX ; des passes plus longues les convertissent moins souvent. Créneau puce du 27/11/2026, 2 300 jetons :
# 849 jetons/s par 1 024, 988 en une passe (le 12B dense, lui : 464 par 1 024, 422 en une passe).
MORCEAU_PUCE_EXPERTS = 2048
RELAIS_PUCE = 6
MOTIF_PAR_DEFAUT = 6          # une couche globale toutes les 6 (5 à fenêtre), si l'en-tête ne donne pas le motif
FAMILLES_IGNOREES = (("v.", "vision"), ("mm.", "vision"), ("a.", "audio"), ("mtp.", "mtp"))
_OBLIGATOIRE = object()


# ---------------------------------------------------------------------------------------------------------------
# En-tête

@dataclass(frozen=True)
class Config:
    """Ce que gemma4 lit de l'en-tête (voir l'en-tête du module)."""
    couches: int
    plongement: int
    tetes: int
    tetes_kv: tuple[int, ...]              # par couche
    a_fenetre: tuple[bool, ...]            # par couche : True = fenêtre glissante
    fenetre: int
    dim_tete: int                          # couches globales (key_length)
    dim_v: int                             # couches globales (value_length)
    dim_tete_fen: int                      # couches à fenêtre (key_length_swa)
    dim_v_fen: int
    rope_dims: int
    rope_base: float
    rope_dims_fen: int
    rope_base_fen: float
    eps: float
    ff: int
    softcap_final: float | None
    softcap_attention: float | None
    experts: int = 0
    experts_actifs: int = 0
    ff_expert: int = 0
    contexte_max: int = 0
    couches_mtp: int = 0

    def dims(self, l: int) -> tuple[int, int]:
        """(dimension des têtes q/k, dimension des têtes v) de la couche l."""
        return (self.dim_tete_fen, self.dim_v_fen) if self.a_fenetre[l] else (self.dim_tete, self.dim_v)


def _refus(message: str) -> ModeleNonPrisEnCharge:
    return ModeleNonPrisEnCharge(f"gemma4 : {message}")


def _cle(meta: dict, nom: str, defaut: Any = _OBLIGATOIRE) -> Any:
    v = meta.get(f"{ARCH}.{nom}", defaut)
    if v is _OBLIGATOIRE:
        raise _refus(f"clé {ARCH}.{nom} absente de l'en-tête (fichier incomplet ou d'une autre variante)")
    return v


def _par_couche(v: Any, n: int, nom: str) -> tuple[int, ...]:
    if isinstance(v, (list, tuple)):
        if len(v) < n:
            raise _refus(f"{ARCH}.{nom} : {len(v)} valeurs pour {n} couches")
        return tuple(int(x) for x in v[:n])
    return (int(v),) * n


def lire_config(meta: dict) -> Config:
    """La Config d'un en-tête gemma4 (dictionnaire gguf.meta) ; ModeleNonPrisEnCharge, en français, si une clé manque
    ou si le modèle est d'une variante que ce module ne calcule pas."""
    if meta.get("general.architecture") != ARCH:
        raise _refus(f"general.architecture vaut {meta.get('general.architecture')!r}, pas {ARCH!r}")
    if int(_cle(meta, "attention.shared_kv_layers", 0) or 0) > 0:
        raise _refus("couches à clés partagées (attention.shared_kv_layers > 0, Gemma 4 E2B/E4B) : pas encore écrit")
    if int(_cle(meta, "embedding_length_per_layer_input", 0) or 0) > 0:
        raise _refus("plongements par couche (embedding_length_per_layer_input > 0, Gemma 4 E2B/E4B) : pas encore écrit")
    mtp = int(_cle(meta, "nextn_predict_layers", 0) or 0)
    L = int(_cle(meta, "block_count")) - mtp
    if L <= 0:
        raise _refus(f"block_count {L + mtp} pour {mtp} couches MTP")
    E, H = int(_cle(meta, "embedding_length")), int(_cle(meta, "attention.head_count"))
    motif = _cle(meta, "attention.sliding_window_pattern", None)
    if motif is None or isinstance(motif, (int, float)) and not isinstance(motif, bool):
        n = MOTIF_PAR_DEFAUT if motif is None else int(motif)
        a_fenetre = tuple(n > 1 and (l + 1) % n != 0 for l in range(L))
    else:
        if len(motif) < L:
            raise _refus(f"{ARCH}.attention.sliding_window_pattern : {len(motif)} valeurs pour {L} couches")
        a_fenetre = tuple(bool(b) for b in motif[:L])
    Dg = int(_cle(meta, "attention.key_length"))
    Ds = int(_cle(meta, "attention.key_length_swa", Dg))
    softcap = float(_cle(meta, "final_logit_softcapping", 0.0) or 0.0)
    softcap_att = float(_cle(meta, "attn_logit_softcapping", 0.0) or 0.0)
    N = int(_cle(meta, "expert_count", 0) or 0)
    cfg = Config(
        couches=L, plongement=E, tetes=H,
        tetes_kv=_par_couche(_cle(meta, "attention.head_count_kv"), L, "attention.head_count_kv"),
        a_fenetre=a_fenetre, fenetre=int(_cle(meta, "attention.sliding_window")),
        dim_tete=Dg, dim_v=int(_cle(meta, "attention.value_length", Dg)),
        dim_tete_fen=Ds, dim_v_fen=int(_cle(meta, "attention.value_length_swa", Ds)),
        rope_dims=int(_cle(meta, "rope.dimension_count", Dg)), rope_base=float(_cle(meta, "rope.freq_base")),
        rope_dims_fen=int(_cle(meta, "rope.dimension_count_swa", Ds)),
        rope_base_fen=float(_cle(meta, "rope.freq_base_swa", 10000.0)),
        eps=float(_cle(meta, "attention.layer_norm_rms_epsilon", 1e-6)),
        ff=int(_cle(meta, "feed_forward_length")),
        softcap_final=softcap or None, softcap_attention=softcap_att or None,
        experts=N, experts_actifs=int(_cle(meta, "expert_used_count")) if N else 0,
        ff_expert=int(_cle(meta, "expert_feed_forward_length")) if N else 0,
        contexte_max=int(_cle(meta, "context_length")), couches_mtp=mtp)
    if any(H % h for h in cfg.tetes_kv) or min(cfg.tetes_kv) <= 0:
        raise _refus(f"{H} têtes de requête pour {sorted(set(cfg.tetes_kv))} têtes de clés : pas un multiple")
    if N and not 0 < cfg.experts_actifs <= N:
        raise _refus(f"{cfg.experts_actifs} experts actifs pour {N}")
    if cfg.fenetre <= 0 and any(a_fenetre):
        raise _refus(f"fenêtre glissante de {cfg.fenetre} jetons")
    for d, r in ((cfg.dim_tete, cfg.rope_dims), (cfg.dim_tete_fen, cfg.rope_dims_fen)):
        if r <= 0 or r % 2 or r > d:
            raise _refus(f"rope.dimension_count {r} pour des têtes de {d}")
    return cfg


def _famille_ignoree(nom: str, cfg: Config) -> str | None:
    """Vision, audio ou MTP : tenseur qu'on ne charge pas (lots V2 et M1)."""
    for prefixe, famille in FAMILLES_IGNOREES:
        if nom.startswith(prefixe):
            return famille
    if ".nextn." in nom:
        return "mtp"
    if nom.startswith("blk."):
        try:
            if int(nom.split(".")[1]) >= cfg.couches:
                return "mtp"
        except ValueError:
            pass
    return None


def formes_attendues(cfg: Config, tenseurs: dict) -> tuple[dict[str, tuple[int, ...] | None], dict[str, int]]:
    """
    Vérifie les tenseurs d'un en-tête (dictionnaire nom → objet à `.dims` dans l'ordre du GGUF, ne0 d'abord) contre la
    Config, SANS lire les poids. Rend (attendus, ignorés) : attendus = nom → forme NumPy de chaque tenseur à charger
    (None : facultatif et absent) ; ignorés = famille (vision, audio, mtp) → nombre de tenseurs laissés de côté.
    Refuse (ModeleNonPrisEnCharge) un tenseur manquant, de mauvaise forme ou inconnu.
    """
    E, H, N, Fe = cfg.plongement, cfg.tetes, cfg.experts, cfg.ff_expert
    emb = tenseurs.get("token_embd.weight")
    if emb is None or len(emb.dims) != 2 or int(emb.dims[0]) != E:
        raise _refus("token_embd.weight absent ou de mauvaise forme")
    V = int(emb.dims[1])
    oblig: dict[str, tuple[int, ...]] = {"token_embd.weight": (V, E), "output_norm.weight": (E,)}
    facult: dict[str, tuple[int, ...]] = {"output.weight": (V, E), "rope_freqs.weight": (cfg.rope_dims // 2,)}
    for l in range(cfg.couches):
        b, Hkv = f"blk.{l}.", cfg.tetes_kv[l]
        D, Dv = cfg.dims(l)
        oblig |= {b + "attn_norm.weight": (E,), b + "attn_q.weight": (H * D, E), b + "attn_q_norm.weight": (D,),
                  b + "attn_k.weight": (Hkv * D, E), b + "attn_k_norm.weight": (D,),
                  b + "attn_output.weight": (E, H * Dv), b + "post_attention_norm.weight": (E,),
                  b + "ffn_norm.weight": (E,), b + "ffn_gate.weight": (cfg.ff, E), b + "ffn_up.weight": (cfg.ff, E),
                  b + "ffn_down.weight": (E, cfg.ff), b + "post_ffw_norm.weight": (E,)}
        facult |= {b + "layer_output_scale.weight": (1,)}
        if b + "attn_v.weight" in tenseurs or Dv != D:
            oblig[b + "attn_v.weight"] = (Hkv * Dv, E)
        if N:
            oblig |= {b + "ffn_gate_inp.weight": (N, E), b + "ffn_down_exps.weight": (N, E, Fe),
                      b + "post_ffw_norm_1.weight": (E,), b + "post_ffw_norm_2.weight": (E,),
                      b + "pre_ffw_norm_2.weight": (E,)}
            facult |= {b + "ffn_gate_inp.scale": (E,), b + "ffn_down_exps.scale": (N,)}
            if b + "ffn_gate_up_exps.weight" in tenseurs:
                oblig[b + "ffn_gate_up_exps.weight"] = (N, 2 * Fe, E)
            else:
                oblig |= {b + "ffn_gate_exps.weight": (N, Fe, E), b + "ffn_up_exps.weight": (N, Fe, E)}
    problemes, ignores = [], {}
    attendus: dict[str, tuple[int, ...] | None] = {}
    for nom, forme in list(oblig.items()) + list(facult.items()):
        t = tenseurs.get(nom)
        if t is None:
            if nom in oblig:
                problemes.append(f"{nom} manquant")
            attendus[nom] = None
            continue
        lue = tuple(int(d) for d in reversed(t.dims))
        if lue != forme:
            problemes.append(f"{nom} de forme {lue}, {forme} attendue")
        attendus[nom] = forme
    for nom in tenseurs:
        if nom in attendus:
            continue
        famille = _famille_ignoree(nom, cfg)
        if famille is None:
            problemes.append(f"tenseur inattendu {nom}")
        else:
            ignores[famille] = ignores.get(famille, 0) + 1
    if problemes:
        reste = f" (et {len(problemes) - 6} autres)" if len(problemes) > 6 else ""
        raise _refus("tenseurs incompatibles : " + " ; ".join(problemes[:6]) + reste)
    return attendus, ignores


# ---------------------------------------------------------------------------------------------------------------
# Experts à porte et haut fusionnés (repli générique de F.noyau("moe_porte_haut"))

def moe_porte_haut(F, x, porte_haut, bas, ids, poids, approx: str = "tanh"):
    """
    Experts routés de Gemma 4 : y[t] = Σ_r poids[t, r] · bas_e(geglu(P_e · x_t, H_e · x_t)), e = ids[t, r], où
    porte_haut[e] empile P_e (Fe premières lignes) puis H_e. Un seul F.lin_id pour la porte et le haut (les octets
    du GGUF ne sont ni découpés ni recopiés), un pour le bas.
      x (T, E) f32 ; porte_haut Poids (N, 2·Fe, E) ; bas Poids (N, E, Fe) ; ids (T, k) i32 ; poids (T, k) f32
      → (T, E) f32
    """
    T, E = F.forme(x)
    k = F.forme(ids)[1]
    Fe = F.forme(porte_haut)[1] // 2
    ph = F.lin_id(F.reshape(x, (T, 1, E)), porte_haut, ids)                  # (T, k, 2·Fe)
    h = F.geglu(F.vue(ph, 2, 0, Fe), F.vue(ph, 2, Fe, 2 * Fe), approx)
    y = F.lin_id(h, bas, ids)                                                # (T, k, E)
    return F.sum(F.mul(y, F.reshape(poids, (T, k, 1))), axe=1)


def positions_circulaires(capacite: int, n: int) -> np.ndarray:
    """Position que tient chaque place d'un cache circulaire de `capacite` places après l'écriture des positions
    0 … n − 1 à la place p mod capacite (n > capacite : toutes les places sont prises)."""
    s = np.arange(capacite, dtype=np.int64)
    return (s + capacite * ((n - 1 - s) // capacite)).astype(np.int32)


# ---------------------------------------------------------------------------------------------------------------
# Architecture

@dataclass
class _Experts:
    routeur: Any                      # ffn_gate_inp (N, E)
    gain_routeur: Any                 # ffn_gate_inp.scale / √E, (E,) f32
    echelles: Any                     # ffn_down_exps.scale (N,) f32, ou None
    porte_haut: Any                   # ffn_gate_up_exps (N, 2·Fe, E), ou None si porte et haut séparés
    porte: Any
    haut: Any
    bas: Any                          # ffn_down_exps (N, E, Fe)
    pre_2: Any
    post_1: Any
    post_2: Any


@dataclass
class _Couche:
    a_fenetre: bool
    tetes_kv: int
    dim: int
    dim_v: int
    rope: dict
    attn_norm: Any
    attn_q: Any
    attn_q_norm: Any
    attn_k: Any
    attn_k_norm: Any
    attn_v: Any                       # None : couche globale, v = k brut normé
    attn_output: Any
    post_attention_norm: Any
    ffn_norm: Any
    ffn_gate: Any
    ffn_up: Any
    ffn_down: Any
    post_ffw_norm: Any
    echelle: float = 1.0              # layer_output_scale
    experts: _Experts | None = None


@inscrire(ARCH)
class Gemma4(Architecture):
    """Gemma 4 dense et à experts (voir l'en-tête du module)."""

    morceau: int = MORCEAU
    relais: int = 0               # génération : F.calculer_async toutes les `relais` couches (0 : jamais)

    def __init__(self):
        self.config: Config | None = None
        self.couches: list[_Couche] = []
        self.ignores: dict[str, int] = {}
        self.jetons_supprimes: tuple[int, ...] = ()
        self.memoire = "rapide"
        self.instantanes = 4
        self.capacite = 0

    # ---------- chargement

    def charger(self, gguf, F, plan: Plan | None = None) -> None:
        if F is None:
            raise ValueError("gemma4 : il faut un backend de calcul F (lumen_moteur.calcul.charger)")
        plan = plan if plan is not None else Plan()
        cfg = lire_config(gguf.meta)
        attendus, self.ignores = formes_attendues(cfg, gguf.tenseurs)
        self.F, self.plan, self.config = F, plan, cfg
        fichiers = getattr(gguf, "fichiers", None)
        self.chemin = str(fichiers[0]) if fichiers else ""
        self.contexte_max = cfg.contexte_max
        self.capacite = max(1, min(int(plan.contexte), cfg.contexte_max))
        self.memoire = plan.memoire
        self.instantanes = 2 if plan.memoire == "econome" else 4
        self.jetons_supprimes = tuple(int(i) for i in gguf.meta.get("tokenizer.ggml.suppress_tokens", ()) or ())
        self.mtp, self.vision = None, False
        if getattr(F, "nom", "") == "mlx":
            if self.morceau == MORCEAU:
                self.morceau = MORCEAU_PUCE_EXPERTS if cfg.experts else MORCEAU_PUCE
            self.relais = RELAIS_PUCE

        def p(nom: str, dense: bool = False):
            if attendus.get(nom) is None:
                return None
            try:
                return F.poids(gguf, nom, dense=dense)
            except (ValueError, TypeError) as e:
                raise _refus(f"tenseur {nom} illisible par le backend {getattr(F, 'nom', '?')} : {e}") from e

        E = cfg.plongement
        self.plongements = p("token_embd.weight")
        self.vocabulaire = int(gguf.tenseurs["token_embd.weight"].dims[1])
        sortie = p("output.weight")
        self.sortie = self.plongements if sortie is None else sortie          # sortie liée aux plongements
        self.norme_finale = p("output_norm.weight", True)
        self.echelle_plongements = math.sqrt(E)
        facteurs = p("rope_freqs.weight", True)
        self.couches = []
        for l in range(cfg.couches):
            b = f"blk.{l}."
            D, Dv = cfg.dims(l)
            fen = cfg.a_fenetre[l]
            rope = (dict(dims=cfg.rope_dims_fen, mode="neox", base=cfg.rope_base_fen) if fen else
                    dict(dims=cfg.rope_dims, mode="neox", base=cfg.rope_base, facteurs=facteurs))
            echelle = p(b + "layer_output_scale.weight", True)
            c = _Couche(
                a_fenetre=fen, tetes_kv=cfg.tetes_kv[l], dim=D, dim_v=Dv, rope=rope,
                attn_norm=p(b + "attn_norm.weight", True), attn_q=p(b + "attn_q.weight"),
                attn_q_norm=p(b + "attn_q_norm.weight", True), attn_k=p(b + "attn_k.weight"),
                attn_k_norm=p(b + "attn_k_norm.weight", True), attn_v=p(b + "attn_v.weight"),
                attn_output=p(b + "attn_output.weight"),
                post_attention_norm=p(b + "post_attention_norm.weight", True),
                ffn_norm=p(b + "ffn_norm.weight", True), ffn_gate=p(b + "ffn_gate.weight"),
                ffn_up=p(b + "ffn_up.weight"), ffn_down=p(b + "ffn_down.weight"),
                post_ffw_norm=p(b + "post_ffw_norm.weight", True),
                echelle=1.0 if echelle is None else float(np.asarray(F.vers_numpy(echelle)).reshape(-1)[0]))
            if cfg.experts:
                gain = p(b + "ffn_gate_inp.scale", True)          # calculé ici une fois pour toutes (pas un nœud
                gain = np.ones(E, np.float32) if gain is None else np.asarray(F.vers_numpy(gain), np.float32)
                gain = F.entree((gain.astype(np.float64) * E ** -0.5).astype(np.float32))   # paresseux à refaire)
                c.experts = _Experts(
                    routeur=p(b + "ffn_gate_inp.weight"), gain_routeur=gain,
                    echelles=p(b + "ffn_down_exps.scale", True), porte_haut=p(b + "ffn_gate_up_exps.weight"),
                    porte=p(b + "ffn_gate_exps.weight"), haut=p(b + "ffn_up_exps.weight"),
                    bas=p(b + "ffn_down_exps.weight"), pre_2=p(b + "pre_ffw_norm_2.weight", True),
                    post_1=p(b + "post_ffw_norm_1.weight", True), post_2=p(b + "post_ffw_norm_2.weight", True))
            self.couches.append(c)
        self._moe_porte_haut = F.noyau("moe_porte_haut", partial(moe_porte_haut, F))
        # Extensions de backend (F.noyau) : q, k (et v) lues ensemble, porte, haut et GELU en un noyau (F-mlx, en
        # génération) ; repli : les F.lin un par un.
        self._lin_groupe = F.noyau("lin_groupe", lambda x, poids, biais: [F.lin(x, w, b) for w, b in zip(poids, biais)])
        self._porte_haut = F.noyau("porte_haut",
                                   lambda x, porte, haut, act: F.geglu(F.lin(x, porte), F.lin(x, haut), "tanh"))

    # ---------- état

    def capacite_fenetre(self) -> int:
        """Places des caches des couches à fenêtre : W + morceau − 1, au plus la capacité des couches globales."""
        return min(self.capacite, self.config.fenetre + max(1, int(self.morceau)) - 1)

    def etat_neuf(self) -> EtatCouches:
        F, type_kv = self.F, self.plan.type_kv
        couches = []
        for c in self.couches:
            cap = self.capacite_fenetre() if c.a_fenetre else self.capacite
            couches.append({"K": F.cache_kv(cap, c.tetes_kv * c.dim, type_kv),
                            "V": F.cache_kv(cap, c.tetes_kv * c.dim_v, type_kv)})
        return EtatCouches(F, couches)

    def tronquable(self, n: int, c: int) -> bool:
        """Caches globaux : linéaires, toujours. Caches à fenêtre circulaires de Cf places (Cf < C) : après n > Cf
        jetons, les places réécrites par les positions c … n − 1 doivent rester invisibles d'une requête placée après
        c, et celles des W − 1 positions avant c intactes : il faut n − c ≤ Cf − W."""
        if not 0 < c <= n:
            return False
        cf = self.capacite_fenetre()
        return n <= cf or cf >= self.capacite or n - c <= cf - self.config.fenetre

    def tronquer(self, etat, c: int):
        if not self.tronquable(etat.longueur, c):
            raise ValueError(f"tronquer : {c} jetons sur {etat.longueur}")
        copie = etat.copie()
        copie.longueur, copie.ids = c, list(etat.ids[:c])
        return copie

    def _pas(self, etat) -> int:
        """Jetons par passe : self.morceau, au plus Cf − W + 1 quand un cache à fenêtre est circulaire (Cf < C), pour
        qu'une passe n'écrase aucune clé encore visible."""
        pas, W, F = max(1, int(self.morceau)), self.config.fenetre, self.F
        for c, kv in zip(self.couches, etat.couches):
            cap = F.forme(kv["K"])[0]
            if c.a_fenetre and cap < self.capacite:
                pas = min(pas, cap - W + 1)
        if pas < 1:
            raise ValueError(f"gemma4 : cache à fenêtre trop petit pour une fenêtre de {W} jetons")
        return pas

    def changer_memoire(self, memoire: str) -> dict:
        if memoire not in ("rapide", "econome"):
            raise ValueError(f"réglage de mémoire « {memoire} » inconnu (rapide, econome)")
        self.memoire, self.instantanes = memoire, (2 if memoire == "econome" else 4)
        return {"memoire": memoire, "pris_en_compte": True}

    # ---------- passe avant

    def avancer(self, ids: Sequence[int], etat, images=None, *, tous_les_logits: bool = False):
        if images is not None:
            raise ValueError("gemma4 : les images ne sont pas encore lues par le moteur multiplateforme (vision : "
                             "lot V2) ; texte seulement")
        ids = [int(i) for i in ids]
        if not ids:
            raise ValueError("gemma4 : avancer demande au moins un jeton")
        if min(ids) < 0 or max(ids) >= self.vocabulaire:
            raise ValueError(f"gemma4 : identifiant de jeton hors du vocabulaire de {self.vocabulaire}")
        if etat.longueur + len(ids) > self.capacite:
            raise ValueError(f"gemma4 : {etat.longueur + len(ids)} jetons pour un contexte de {self.capacite}")
        pas = self._pas(etat)
        sorties = []
        for a in range(0, len(ids), pas):
            dernier = a + pas >= len(ids)
            sortie = "tous" if tous_les_logits else ("dernier" if dernier else None)
            logits = self._passe(ids[a : a + pas], etat, sortie)
            if logits is not None:
                sorties.append(logits)
        return sorties[0] if len(sorties) == 1 else np.concatenate(sorties, axis=0)

    def _passe(self, ids: list[int], etat, sortie: str | None):
        """Une passe de T ≤ pas jetons ; rend les logits ("tous" : (T, V), "dernier" : (1, V)) ou None (morceau
        intermédiaire du prompt : seuls les caches sont calculés)."""
        F, cfg = self.F, self.config
        T, p0 = len(ids), etat.longueur
        pos_np = np.arange(p0, p0 + T, dtype=np.int32)
        pos = F.entree(pos_np)
        x = F.scale(F.get_rows(self.plongements, F.entree(np.asarray(ids, np.int32))), self.echelle_plongements)
        circulaires: dict[Any, Any] = {}                 # capacité → (places écrites, positions des places) ;
                                                         # ("fenetre", début, n) → positions des clés lues
        for l, (c, kv) in enumerate(zip(self.couches, etat.couches)):
            if T == 1 and self.relais and l and l % self.relais == 0:
                F.calculer_async(x)                      # la puce calcule ces couches pendant que Python écrit la suite
            x = self._couche(c, kv, x, pos, pos_np, circulaires)
        etat.longueur += T
        etat.ids.extend(ids)
        if sortie is None:
            F.calculer(*(t for kv in etat.couches for t in (kv["K"], kv["V"])))
            return None
        if sortie == "dernier" and T > 1:
            x = F.vue(x, 0, T - 1, T)
        logits = F.lin(F.rms_norm(x, self.norme_finale, eps=cfg.eps), self.sortie)
        if cfg.softcap_final:
            logits = F.scale(F.tanh(F.scale(logits, 1.0 / cfg.softcap_final)), cfg.softcap_final)
        return F.vers_numpy(logits)

    def _couche(self, c: _Couche, kv: dict, x, pos, pos_np: np.ndarray, circulaires: dict):
        F, cfg = self.F, self.config
        eps, H, Hkv, D, Dv = cfg.eps, cfg.tetes, c.tetes_kv, c.dim, c.dim_v
        T = int(pos_np.size)
        n = int(pos_np[-1]) + 1                          # positions écrites après cette passe

        # ---- attention
        h = F.rms_norm(x, c.attn_norm, eps=eps)
        projections = (c.attn_q, c.attn_k) + (() if c.attn_v is None else (c.attn_v,))
        sorties = self._lin_groupe(h, projections, (None,) * len(projections))
        q = F.rope(F.rms_norm(F.reshape(sorties[0], (T, H, D)), c.attn_q_norm, eps=eps), pos, **c.rope)
        k_brut = F.reshape(sorties[1], (T, Hkv, D))
        k = F.rope(F.rms_norm(k_brut, c.attn_k_norm, eps=eps), pos, **c.rope)
        v = F.rms_norm(k_brut if c.attn_v is None else F.reshape(sorties[2], (T, Hkv, Dv)), None, eps=eps)
        cap = F.forme(kv["K"])[0]
        if n <= cap:                                     # cache encore linéaire (toujours, pour les couches globales)
            places, pos_k = pos, None
        else:                                            # cache circulaire d'une couche à fenêtre
            if cap not in circulaires:
                circulaires[cap] = (F.entree(pos_np % cap), F.entree(positions_circulaires(cap, n)))
            places, pos_k = circulaires[cap]
        kv["K"] = F.set_rows(kv["K"], places, F.reshape(k, (T, Hkv * D)))
        kv["V"] = F.set_rows(kv["V"], places, F.reshape(v, (T, Hkv * Dv)))
        debut = max(0, int(pos_np[0]) - cfg.fenetre + 1) if c.a_fenetre and pos_k is None else 0
        if pos_k is None and debut > 0:
            # Cache à fenêtre encore linéaire, au-delà de la fenêtre : seules les positions debut … n − 1 sont visibles
            # des requêtes de cette passe ; l'attention ne lit qu'elles (en génération : W clés au lieu de n ; Gemma 4
            # 26B à 2 300 jetons : 25 couches × 10 Mo de cache en moins par jeton).
            cle = ("fenetre", debut, n)
            if cle not in circulaires:
                circulaires[cle] = F.entree(np.arange(debut, n, dtype=np.int32))
            pos_k = circulaires[cle]
            K = F.reshape(F.vue(kv["K"], 0, debut, n), (n - debut, Hkv, D))
            V = F.reshape(F.vue(kv["V"], 0, debut, n), (n - debut, Hkv, Dv))
        elif pos_k is None:
            K = F.reshape(F.vue(kv["K"], 0, 0, n), (n, Hkv, D))
            V = F.reshape(F.vue(kv["V"], 0, 0, n), (n, Hkv, Dv))
        else:
            K, V = F.reshape(kv["K"], (cap, Hkv, D)), F.reshape(kv["V"], (cap, Hkv, Dv))
        o = F.attention(q, K, V, echelle=1.0, causale=True, fenetre=cfg.fenetre if c.a_fenetre else None,
                        softcap=cfg.softcap_attention, pos_q=pos, pos_k=pos_k)
        y = F.lin(F.reshape(o, (T, H * Dv)), c.attn_output)
        x = F.add(x, F.rms_norm(y, c.post_attention_norm, eps=eps))

        # ---- FFN dense (+ experts)
        r = x
        h = F.rms_norm(r, c.ffn_norm, eps=eps)
        y = F.lin(self._porte_haut(h, c.ffn_gate, c.ffn_up, "gelu"), c.ffn_down)
        if c.experts is not None:
            y = F.add(F.rms_norm(y, c.experts.post_1, eps=eps), self._experts(c.experts, r, T))
        x = F.add(r, F.rms_norm(y, c.post_ffw_norm, eps=eps))
        return x if c.echelle == 1.0 else F.scale(x, c.echelle)

    def _experts(self, m: _Experts, r, T: int):
        """Bloc d'experts : routeur (softmax, k plus grands, renormalisation, échelle par expert), experts GeGLU."""
        F, cfg = self.F, self.config
        p = F.softmax(F.lin(F.rms_norm(r, m.gain_routeur, eps=cfg.eps), m.routeur))          # (T, N)
        ids = F.top_k(p, cfg.experts_actifs)                                                    # (T, k)
        w = F.gather(p, ids)
        w_echelle = w if m.echelles is None else F.gather(F.mul(p, m.echelles), ids)
        w = F.div(w_echelle, F.reshape(F.sum(w, axe=-1), (T, 1)))
        xe = F.rms_norm(r, m.pre_2, eps=cfg.eps)
        if m.porte_haut is not None:
            y = self._moe_porte_haut(xe, m.porte_haut, m.bas, ids, w)
        else:
            y = F.moe(xe, (m.porte, m.haut, m.bas), ids, w, activation="gelu")
        return F.rms_norm(y, m.post_2, eps=cfg.eps)

    def fermer(self) -> None:
        self.couches, self.plongements, self.sortie = [], None, None


__all__ = ["Config", "Gemma4", "formes_attendues", "lire_config", "moe_porte_haut", "positions_circulaires"]
