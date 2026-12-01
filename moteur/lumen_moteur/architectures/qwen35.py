# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
qwen35 (Qwen3.8 27B et 9B, et la famille Qwen3.5) en TEXTE seulement : lot A2 de docs/multiplateforme.md (§ 8, § 11).
Écrite contre l'interface de calcul F seulement (calcul/interface.py) : rien de MLX, de ggml ni de NumPy pour calculer.

  Qwen35              l'Architecture, inscrite pour general.architecture = « qwen35 »
  diagnostic(gguf)    None si le fichier est lisible, sinon la raison en français (sans lire les poids)
  dimensions(meta)    les dimensions lues dans l'en-tête (Dimensions), ModeleNonPrisEnCharge si une clé manque
  gdn_generique(…)    le cœur d'une couche GDN écrit avec F ; un backend peut le fusionner (F.noyau("gdn_qwen35"))

Modèle hybride, pour chaque couche principale l (L = block_count − nextn_predict_layers couches) :
  x ← x + mélangeur(rms_norm(x, attn_norm))
  x ← x + ffn_down · (silu(ffn_gate · h) ⊙ ffn_up · h),   h = rms_norm(x, post_attention_norm)
puis logits = output · rms_norm(x, output_norm) (sans output.weight : plongements liés, token_embd). Le mélangeur est un
Gated DeltaNet (GDN) quand (l + 1) mod full_attention_interval ≠ 0 (blk.0, 1, 2 ; 4, 5, 6…), une attention complète à
porte sinon (blk.3, 7, 11…) ; le type se lit aussi aux tenseurs présents, et les deux doivent concorder.

Normes (lues dans l'en-tête : attention.layer_norm_rms_epsilon, 1e-6 sur les deux modèles) : toutes sont des RMSNorm
ORDINAIRES, gain multiplié tel quel (plus_un=False). Les normes de Qwen3.5 sont « centrées sur zéro » dans transformers
(x · (1 + w)), mais le convertisseur GGUF a déjà ajouté le 1 : gains relevés dans les fichiers le 27/11/2026,
attn_norm ≈ 1,0, post_attention_norm ≈ 0,8, output_norm ≈ 2,0, attn_q_norm et attn_k_norm ≈ 1,2 à 1,3 (un gain sans
le 1 serait centré sur 0). ssm_norm (norme à porte du GDN, ≈ 0,87) n'en a jamais eu. post_attention_norm est la norme
AVANT le FFN (nom hérité de transformers), pas une norme de la sortie de l'attention comme chez Gemma.

Couche GDN (27B : Hk = ssm.group_count = 16 têtes q/k de Dk = ssm.state_size = 128 ; Hv = ssm.time_step_rank = 48
têtes v de Dv = ssm.inner_size / Hv = 128 ; 9B : Hv = 32, inner 4 096) :
  1. qkv = attn_qkv·h (C = 2·Hk·Dk + Hv·Dv canaux : 10 240 ; 8 192 pour le 9B), z = attn_gate·h (Hv·Dv),
     b = ssm_beta·h (Hv), a = ssm_alpha·h (Hv) ;
  2. convolution causale en profondeur de ssm.conv_kernel = 4 prises (ssm_conv1d, sans biais) sur qkv, puis SiLU ;
     l'état garde les 3 dernières entrées BRUTES ;
  3. découpe q (Hk × Dk) | k (Hk × Dk) | v (Hv × Dv) ; norme L2 de q et k par tête (ε = 1e-6 dans la racine) ;
  4. g = ssm_a · softplus(a + ssm_dt.bias) (ssm_a = −exp(A_log) < 0 dans le fichier, donc γ = eᵍ ∈ ]0, 1]) ;
     β = σ(b) ;
  5. règle delta (F.delta_a_porte, échelle 1/√Dk sur q) ; la tête v j lit la tête k j mod Hk (APPARIEMENT « tuile » :
     le convertisseur range les têtes v dans l'ordre tuilé, celui de ggml_gated_delta_net) ;
  6. RMSNorm de chaque tête de Dv × ssm_norm × silu(z) (PORTE_GDN « silu », la RMSNorm à porte de Qwen3-Next et
     Qwen3.5 ; qwen4exp, lui, a une porte sigmoïde), puis ssm_out.
Couche d'attention complète à porte (27B : 24 têtes q, 4 têtes kv, dimension 256 ; 9B : 16 têtes q) :
  1. attn_q donne, par tête, [q (D) | porte (D)] ; attn_k et attn_v, Hkv têtes ;
  2. RMSNorm de q et k par tête (attn_q_norm, attn_k_norm) ; v n'est ni normé ni tourné ;
  3. RoPE multi-sections (MODE_ROPE, positions (t, h, w, e)) sur les rope.dimension_count = 64 premières dimensions
     de chaque tête, paires (i, i + 32), base rope.freq_base = 1e7, sections rope.dimension_sections = [11, 11, 10, 0] :
     pour du texte t = h = w = position et e = 0, et les sections ne couvrent aucune paire « e » : c'est un RoPE neox
     partiel ordinaire, quel que soit l'entrelacement (la vision, lot V1, donnera des h et w différents) ;
  4. cache KV (F.cache_kv, type Plan.type_kv, écrit par set_rows) ; attention causale GQA, échelle 1/√D ;
  5. o ⊙ σ(porte), puis attn_output.
  Les étapes 1 (après les projections) à 4 (k et v prêts pour le cache) forment l'opération « entree_porte_qwen35 »
  (entree_porte_generique) qu'un backend peut fusionner (F.noyau ; F-mlx : un noyau pour 1 à 5 jetons, lot O3a).

Couches MTP (nextn, les nextn_predict_layers dernières de block_count : eh_proj, enorm, hnorm, shared_head_norm et une
couche d'attention complète) : lot M1, architectures/qwen35_mtp.py (calcul, cache KV propre, brouillon). Chargées si
Plan.mtp et si la couche est lisible (sinon le modèle est servi sans MTP, la raison dans mtp_raison) :
  couches_mtp      pour chaque couche MTP, {nom court : nom du tenseur dans le GGUF} ;
  crochet_mtp      None, ou une fonction (x, ids, etat) appelée à la fin de chaque passe avec les états cachés x
                   (T, E) AVANT output_norm : TeteMTPQwen35.lire (qui applique output_norm, comme llama.cpp) ;
  mtp              la TeteMTPQwen35, ou None ;
  verifier(ids, etat) / retenir(etat, n)   vérification d'un brouillon en UNE passe, puis retour à l'état d'un
                   préfixe : les caches KV gardent leurs lignes (relues seulement jusqu'à la longueur), les états GDN
                   (récurrents) sont recalculés à partir de l'état d'avant la passe et des projections de la passe
                   (qkv, z, a, b gardés par _gdn) : rien n'est relu dans les matrices, et le résultat est celui de la
                   lecture jeton par jeton (le cœur GDN avance jeton après jeton, la même arithmétique).

État d'une séquence : un EtatCouches. Couche GDN : {"conv" (K − 1, C), "S" (Hv, Dk, Dv)}, taille fixe ; couche
d'attention : {"K", "V"} de capacité croissante par paliers de PAS positions (None tant que rien n'est écrit), pour
qu'un instantané de conversation ne coûte que ce qui est écrit (au palier près) et non tout le contexte : 27B, 16
couches d'attention × 2 × 1 024 × f16 = 64 Kio par position, soit 2 Gio pour 32 768 positions. copier_etat copie TOUT
(états GDN et caches KV) par F.copier : un état récurrent ne se rembobine pas, generateur.py repart d'une copie.

Les jetons sont lus par passes de MORCEAU au plus (MORCEAU_PUCE sur F-mlx puce ; couche par couche) : lire un prompt
en un appel, par morceaux ou
jeton par jeton donne les mêmes logits (tests/test_arch_qwen35.py).

Images (lot V1 ; encodeur : vision/qwen35.py, qui met arch.vision à True par Projecteur.brancher) : avancer(ids, etat,
images) reçoit les ImageEncodee de TOUT le prompt (plongements (n, E), grille (gh, gw), place `debut` donnée par
vision.qwen35.deplier). Les jetons debut … debut + n − 1 prennent les plongements de l'image au lieu de token_embd,
même si l'image est coupée entre deux appels ; les images déjà lues (avant etat.longueur) sont sautées. Positions RoPE
(t, h, w, e) : image commencée au jeton s, r0 = s + décalage → jeton j (ligne j // gw, colonne j % gw) en (r0,
r0 + ligne, r0 + colonne, 0) ; texte au jeton p en (p + décalage) × 3, e = 0. Après une image, le décalage (position
RoPE − place dans la séquence, etat.extra[DECALAGE], 0 sans image) perd gh·gw − max(gh, gw) : le texte reprend à
r0 + max(gh, gw), comme get_rope_index de transformers et llama.cpp. L'attention reste causale dans l'ordre de la
séquence (lignes du cache), seule la rotation suit ces positions.
"""
from __future__ import annotations

import functools
from dataclasses import dataclass, replace
from typing import Callable, Sequence

import numpy as np

from ..catalogue import ModeleNonPrisEnCharge
from ..quants import DECODEURS
from . import Architecture, EtatCouches, Plan, inscrire

ARCH = "qwen35"
MODE_ROPE = "multi_entrelace"     # IMROPE de Qwen3-VL ; identique à « multi » pour du texte (voir l'en-tête)
APPARIEMENT = "tuile"             # tête v j ↔ tête k j mod Hk (ordre des têtes v dans le GGUF)
PORTE_GDN = "silu"                # activation de z dans la norme de sortie du GDN
EPS_L2 = 1e-6                     # normes L2 de q et k du GDN (transformers : l2norm(…, eps=1e-6))
PAS = 1024                        # palier de croissance des caches KV, en positions
MORCEAU = 512                     # jetons par passe interne (borne la mémoire des activations et des scores)
MORCEAU_PUCE = 1024               # sur F-mlx puce : chaque passe y déquantifie les matrices en float16 ; créneau
                                  # puce du 27/11/2026, 9B Q6_K, prompt de 2 296 jetons : 500 jetons/s par 512,
                                  # 529 par 1 024, 539 par 2 048 (Ollama R0 : 533) ; 27B : 132 par 1 024, 118 par 2 048
RELAIS_PUCE = 4                   # génération sur F-mlx : F.calculer_async toutes les 4 couches, la puce calcule
                                  # pendant que Python écrit la suite du graphe (27B, A/B entrelacé : 175 ms par
                                  # jeton au lieu de 183)
RELAIS_T_MAX = 5                  # lot M1 : le relais sert aussi aux passes de vérification d'un brouillon MTP (≤ 5
                                  # jetons : 2,5 ms de graphe sur le 9B pendant lesquelles la puce attendait)
RELAIS_PREMIER = 1                # lot O3a : premier envoi après cette couche (0 : au premier palier de RELAIS_PUCE),
                                  # pour que la puce commence le jeton pendant que Python écrit les couches suivantes
ENTREE_FUSIONNEE = True           # lot O3a : entrée des couches d'attention par F.noyau("entree_porte_qwen35")
POOL_PUCE = 1 << 30               # lot O3a : octets de tampons libres que MLX garde au plus (F-mlx puce)
CHAUFFE_PUCE = True               # lot O3a : au chargement sur F-mlx puce, une passe à blanc par taille de passe de
                                  # génération (1 jeton ; 2 à 5 si la tête MTP est chargée) et un brouillon : les noyaux
                                  # Metal (compilés au premier appel de chaque forme) le sont avant la première requête.
                                  # Créneau puce du 28/11/2026, 27B : sans elle, les 16 premiers jetons coûtaient 1,8 s de
                                  # plus (250 ms par jeton au lieu de 137).
DECALAGE = "decalage_rope"        # clé de etat.extra : position RoPE − place dans la séquence (images, lot V1)

# Tenseurs d'une couche principale : Dimensions.formes. Chargés en tenseurs f32 décodés (gains, biais, noyaux de
# convolution) ; les autres restent dans leur format (Poids)
_DENSES = {"attn_norm.weight", "post_attention_norm.weight", "ssm_a", "ssm_conv1d.weight", "ssm_dt.bias",
           "ssm_norm.weight", "attn_q_norm.weight", "attn_k_norm.weight"}
_GLOBAUX = {"token_embd.weight", "output_norm.weight", "output.weight"}


@dataclass(frozen=True)
class Dimensions:
    """Dimensions lues dans l'en-tête (clés qwen35.*). Noms : ceux de l'en-tête du module."""

    couches: int                  # couches principales (block_count − nextn_predict_layers)
    mtp: int                      # nextn_predict_layers
    plongement: int               # E
    ff: int                       # largeur du FFN
    tetes: int                    # H (attention)
    tetes_kv: int                 # Hkv
    dim_tete: int                 # D (attention.key_length)
    dim_valeur: int               # Dv de l'attention (attention.value_length)
    dims_rope: int                # rope.dimension_count
    sections: tuple[int, int, int, int]
    base_rope: float
    eps: float
    intervalle: int               # full_attention_interval
    noyau: int                    # ssm.conv_kernel
    tetes_k: int                  # Hk du GDN (ssm.group_count)
    dim_k: int                    # Dk (ssm.state_size)
    tetes_v: int                  # Hv (ssm.time_step_rank)
    dim_v: int                    # Dv du GDN (ssm.inner_size / Hv)
    interieur: int                # ssm.inner_size = Hv · Dv
    contexte: int                 # context_length

    @property
    def canaux(self) -> int:
        """Canaux de la convolution du GDN : q | k | v."""
        return 2 * self.tetes_k * self.dim_k + self.interieur

    def est_gdn(self, l: int) -> bool:
        """La couche principale l est-elle un GDN, d'après full_attention_interval ?"""
        return (l + 1) % self.intervalle != 0

    def formes(self, gdn: bool) -> dict[str, tuple[int, ...]]:
        """Formes attendues (ordre NumPy : (sorties, entrées) pour une projection) des tenseurs d'une couche."""
        E, Fi = self.plongement, self.ff
        f = {"attn_norm.weight": (E,), "post_attention_norm.weight": (E,), "ffn_gate.weight": (Fi, E),
             "ffn_up.weight": (Fi, E), "ffn_down.weight": (E, Fi)}
        if gdn:
            Hv, I = self.tetes_v, self.interieur
            f.update({"attn_qkv.weight": (self.canaux, E), "attn_gate.weight": (I, E), "ssm_a": (Hv,),
                      "ssm_alpha.weight": (Hv, E), "ssm_beta.weight": (Hv, E),
                      "ssm_conv1d.weight": (self.canaux, self.noyau), "ssm_dt.bias": (Hv,),
                      "ssm_norm.weight": (self.dim_v,), "ssm_out.weight": (E, I)})
        else:
            H, Hkv, D, Dv = self.tetes, self.tetes_kv, self.dim_tete, self.dim_valeur
            f.update({"attn_q.weight": (2 * H * D, E), "attn_k.weight": (Hkv * D, E), "attn_v.weight": (Hkv * Dv, E),
                      "attn_q_norm.weight": (D,), "attn_k_norm.weight": (D,), "attn_output.weight": (E, H * Dv)})
        return f


def _entier(meta: dict, cle: str, minimum: int = 1) -> int:
    v = meta.get(f"{ARCH}.{cle}")
    if v is None:
        raise ModeleNonPrisEnCharge(f"qwen35 : clé {ARCH}.{cle} absente de l'en-tête")
    if isinstance(v, (list, tuple)) or int(v) != v or int(v) < minimum:
        raise ModeleNonPrisEnCharge(f"qwen35 : {ARCH}.{cle} = {v!r}, entier ≥ {minimum} attendu")
    return int(v)


def dimensions(meta: dict) -> Dimensions:
    """Les dimensions de l'en-tête, vérifiées entre elles ; ModeleNonPrisEnCharge (en français) sinon."""
    if meta.get("general.architecture") != ARCH:
        raise ModeleNonPrisEnCharge(f"general.architecture = {meta.get('general.architecture')!r}, « {ARCH} » attendu")
    total = _entier(meta, "block_count")
    mtp = _entier(meta, "nextn_predict_layers", 0) if f"{ARCH}.nextn_predict_layers" in meta else 0
    if mtp >= total:
        raise ModeleNonPrisEnCharge(f"qwen35 : {mtp} couches MTP pour block_count = {total}")
    tetes, tetes_kv = _entier(meta, "attention.head_count"), _entier(meta, "attention.head_count_kv")
    dim_tete = _entier(meta, "attention.key_length")
    dim_valeur = _entier(meta, "attention.value_length") if f"{ARCH}.attention.value_length" in meta else dim_tete
    tetes_k, tetes_v = _entier(meta, "ssm.group_count"), _entier(meta, "ssm.time_step_rank")
    interieur = _entier(meta, "ssm.inner_size")
    dims_rope = _entier(meta, "rope.dimension_count") if f"{ARCH}.rope.dimension_count" in meta else dim_tete
    sections = meta.get(f"{ARCH}.rope.dimension_sections")
    if sections is None or not 1 <= len(sections) <= 4 or min(sections) < 0 or sum(sections) == 0:
        raise ModeleNonPrisEnCharge(f"qwen35 : rope.dimension_sections = {sections!r} (jusqu'à 4 entiers ≥ 0) attendu")
    sections = tuple(int(s) for s in sections) + (0,) * (4 - len(sections))
    eps = meta.get(f"{ARCH}.attention.layer_norm_rms_epsilon")
    base = meta.get(f"{ARCH}.rope.freq_base", 10000.0)
    problemes = []
    if eps is None or not 0 < float(eps) < 1e-2:
        problemes.append(f"attention.layer_norm_rms_epsilon = {eps!r}")
    if tetes % tetes_kv:
        problemes.append(f"{tetes} têtes q pour {tetes_kv} têtes kv")
    if tetes_v % tetes_k:
        problemes.append(f"GDN : {tetes_v} têtes v pour {tetes_k} têtes k (multiple attendu)")
    if interieur % tetes_v:
        problemes.append(f"GDN : ssm.inner_size = {interieur} non divisible par {tetes_v} têtes v")
    if dim_valeur != dim_tete:
        problemes.append(f"attention : value_length {dim_valeur} ≠ key_length {dim_tete} (porte de sortie)")
    if dims_rope % 2 or dims_rope > dim_tete:
        problemes.append(f"rope.dimension_count = {dims_rope} (pair, au plus {dim_tete})")
    if problemes:
        raise ModeleNonPrisEnCharge("qwen35 : en-tête incohérent : " + " ; ".join(problemes))
    return Dimensions(
        couches=total - mtp, mtp=mtp, plongement=_entier(meta, "embedding_length"),
        ff=_entier(meta, "feed_forward_length"), tetes=tetes, tetes_kv=tetes_kv, dim_tete=dim_tete,
        dim_valeur=dim_valeur, dims_rope=dims_rope, sections=sections, base_rope=float(base), eps=float(eps),
        intervalle=_entier(meta, "full_attention_interval"), noyau=_entier(meta, "ssm.conv_kernel"),
        tetes_k=tetes_k, dim_k=_entier(meta, "ssm.state_size"), tetes_v=tetes_v, dim_v=interieur // tetes_v,
        interieur=interieur, contexte=_entier(meta, "context_length"))


def _forme(t) -> tuple[int, ...]:
    return tuple(int(d) for d in reversed(t.dims))


def diagnostic(gguf) -> str | None:
    """None si ce GGUF qwen35 est lisible par Qwen35 (en-tête, tenseurs, formes, formats), sinon la raison en
    français. Ne lit que l'en-tête : sûr sur un modèle de 17 Go (gguf.ouvrir(chemin, leger=True) suffit)."""
    try:
        d = dimensions(gguf.meta)
    except ModeleNonPrisEnCharge as e:
        return str(e)
    T = gguf.tenseurs
    problemes: list[str] = []

    def verifier(nom: str, forme: tuple[int, ...]) -> None:
        t = T.get(nom)
        if t is None:
            problemes.append(f"tenseur {nom} absent")
        elif _forme(t) != forme:
            problemes.append(f"{nom} de forme {_forme(t)}, {forme} attendue")
        elif t.nom_type not in DECODEURS:
            problemes.append(f"{nom} au format {t.nom_type}, non pris en charge")

    plong = T.get("token_embd.weight")
    if plong is None or len(plong.dims) != 2 or plong.dims[0] != d.plongement:
        return "qwen35 : token_embd.weight absent ou de largeur différente de embedding_length"
    V = int(plong.dims[1])
    verifier("token_embd.weight", (V, d.plongement))
    verifier("output_norm.weight", (d.plongement,))
    if "output.weight" in T:
        verifier("output.weight", (V, d.plongement))
    for l in range(d.couches):
        b = f"blk.{l}."
        gdn = f"{b}attn_qkv.weight" in T
        if not gdn and f"{b}attn_q.weight" not in T:
            problemes.append(f"couche {l} : ni attn_qkv (GDN) ni attn_q (attention)")
            continue
        if gdn != d.est_gdn(l):
            problemes.append(f"couche {l} : {'GDN' if gdn else 'attention'}, alors que full_attention_interval = "
                             f"{d.intervalle} en fait une couche {'GDN' if d.est_gdn(l) else 'd’attention'}")
        attendues = d.formes(gdn)
        for cle, forme in attendues.items():
            t = T.get(b + cle)
            if cle == "ssm_norm.weight" and t is not None and _forme(t) == (d.tetes_v, d.dim_v):
                forme = (d.tetes_v, d.dim_v)                   # un gain par tête est accepté aussi
            verifier(b + cle, forme)
        autres = sorted(n[len(b):] for n in T if n.startswith(b) and n[len(b):] not in attendues)
        if autres:
            problemes.append(f"couche {l} : tenseurs inattendus {', '.join(autres)} (biais ou variante non prise en "
                             f"charge)")
    hors_couches = sorted(n for n in T if not n.startswith("blk.") and n not in _GLOBAUX)
    if hors_couches:
        problemes.append(f"tenseurs inattendus {', '.join(hors_couches)}")
    if problemes:
        return "qwen35 : " + " ; ".join(problemes[:6]) + (f" (et {len(problemes) - 6} autres)" if len(problemes) > 6
                                                           else "")
    return None


@dataclass
class _Couche:
    gdn: bool
    p: dict                                       # nom court (sans « blk.l. » ni « .weight ») → Poids ou tenseur f32


def gdn_generique(F, qkv, z, a, b, conv, S, p: dict, *, dim: Dimensions, appariement: str = APPARIEMENT,
                  porte: str = PORTE_GDN):
    """
    Cœur d'une couche GDN, entre les projections d'entrée et ssm_out (étapes 2 à 6 de l'en-tête), écrit avec F.
    C'est le contrat de l'opération « gdn_qwen35 » qu'un backend peut fusionner (F.noyau) :
      qkv (T, C), z (T, Hv·Dv), a (T, Hv), b (T, Hv) : sorties de attn_qkv, attn_gate, ssm_alpha, ssm_beta (f32)
      conv (K − 1, C), S (Hv, Dk, Dv) : l'état de la couche (f32)
      p : les tenseurs denses de la couche, clés "ssm_conv1d" (C, K), "ssm_a" (Hv,), "ssm_dt.bias" (Hv,),
          "ssm_norm" (Dv,) ou (Hv, Dv)
      → (y (T, Hv·Dv) avant ssm_out, nouvel état conv, nouvel état S)
    """
    d = dim
    T = F.forme(qkv)[0]
    Hk, Dk, Hv, Dv = d.tetes_k, d.dim_k, d.tetes_v, d.dim_v
    u, conv = F.conv1d_causale(qkv, conv, p["ssm_conv1d"])
    u = F.silu(u)
    nk = Hk * Dk

    def tetes(debut: int, fin: int, n: int, largeur: int):
        return F.reshape(F.contigu(F.vue(u, 1, debut, fin)), (T, n, largeur))

    q = F.l2_norm(tetes(0, nk, Hk, Dk), eps=EPS_L2)
    k = F.l2_norm(tetes(nk, 2 * nk, Hk, Dk), eps=EPS_L2)
    v = tetes(2 * nk, d.canaux, Hv, Dv)
    g = F.mul(F.softplus(F.add(a, p["ssm_dt.bias"])), p["ssm_a"])      # log γ ≤ 0
    beta = F.sigmoid(b)
    o, S = F.delta_a_porte(q, k, v, g, beta, S, echelle=Dk ** -0.5, appariement=appariement)
    z = F.reshape(z, (T, Hv, Dv))
    o = F.mul(F.rms_norm(o, p["ssm_norm"], eps=d.eps), F.silu(z) if porte == "silu" else F.sigmoid(z))
    return F.reshape(o, (T, Hv * Dv)), conv, S


def entree_porte_generique(F, qg, k, v, wq, wk, rope, cache, *, H, Hkv, D, Dv, eps, dims, base, sections):
    """Entrée d'une couche d'attention à porte (étapes 1 à 3 de l'en-tête), contrat de l'opération
    « entree_porte_qwen35 » qu'un backend peut fusionner (F.noyau) : qg (T, H·2D) [q | porte] par tête, k (T, Hkv·D),
    v (T, Hkv·Dv), gains wq et wk (D,), rope (4, T) positions (t, h, w, e) sur l'hôte (np.int32), cache : le cache K
    (son type) → (q normé et tourné (T, H, D), σ(porte) (T, H·D), k normé et tourné (T, Hkv·D), v)."""
    T = F.forme(qg)[0]
    qg = F.reshape(qg, (T, H, 2 * D))                              # par tête : [q | porte]
    q = F.rms_norm(F.contigu(F.vue(qg, 2, 0, D)), wq, eps=eps)
    porte = F.sigmoid(F.reshape(F.contigu(F.vue(qg, 2, D, 2 * D)), (T, H * D)))
    k = F.rms_norm(F.reshape(k, (T, Hkv, D)), wk, eps=eps)
    pos = F.entree(np.asarray(rope, dtype=np.int32))
    r = dict(dims=dims, mode=MODE_ROPE, base=base, sections=sections)
    q, k = F.rope(q, pos, **r), F.rope(k, pos, **r)
    return q, porte, F.reshape(k, (T, Hkv * D)), v


def _court(nom: str) -> str:
    return nom.removesuffix(".weight")


def positions_images(images: Sequence[tuple], p0: int, T: int, decalage: int = 0):
    """
    Lot V1 : positions RoPE (4, T) int32, (t, h, w, e), des jetons p0 … p0 + T − 1 (voir l'en-tête du module).
      images   : (debut, plongements (n, E), gh, gw), triés par debut ; ceux qui finissent avant p0 sont déjà lus
      decalage : position RoPE − place dans la séquence avant ce morceau
      → (positions, [(a, b, plongements[…]) des segments d'image, a et b relatifs à p0], décalage après le morceau)
    """
    rope = np.zeros((4, T), np.int64)
    morceaux, cur, fin = [], p0, p0 + T
    for debut, p, gh, gw in images:
        n = len(p)
        if debut + n <= p0:
            continue
        if debut >= fin:
            break
        a, b = max(debut, p0), min(debut + n, fin)
        rope[:3, cur - p0 : a - p0] = np.arange(cur, a) + decalage
        j, r0 = np.arange(a - debut, b - debut), debut + decalage
        rope[0, a - p0 : b - p0] = r0
        rope[1, a - p0 : b - p0] = r0 + j // gw
        rope[2, a - p0 : b - p0] = r0 + j % gw
        morceaux.append((a - p0, b - p0, p[a - debut : b - debut]))
        if b == debut + n:                                # image finie : le texte reprend à r0 + max(gh, gw)
            decalage += max(gh, gw) - n
        cur = b
    rope[:3, cur - p0 :] = np.arange(cur, fin) + decalage
    return rope.astype(np.int32), morceaux, decalage


@inscrire(ARCH)
class Qwen35(Architecture):
    """qwen35 en texte, contre F (voir l'en-tête du module)."""

    # Réglages de classe, modifiables par instance (tests, outils de vérification)
    pas: int = PAS
    morceau: int = MORCEAU
    relais: int = 0                  # génération : F.calculer_async toutes les `relais` couches (0 : jamais)
    appariement: str = APPARIEMENT
    porte_gdn: str = PORTE_GDN

    def __init__(self) -> None:
        self.dim: Dimensions | None = None
        self.couches: list[_Couche] = []
        self.couches_mtp: list[dict[str, str]] = []
        self.crochet_mtp: Callable | None = None   # (x (T, E) avant output_norm, ids, etat) : lot M1
        self.mtp_raison = ""                       # lot M1 : pourquoi la tête MTP n'est pas chargée
        self._verification: list | None = None     # lot M1 : entrées des cœurs GDN pendant verifier (_gdn)
        self._retour: tuple | None = None          # lot M1 : (etat, p0, T, cœurs GDN) du dernier verifier

    # ---------- chargement

    def charger(self, gguf, F, plan: Plan | None = None) -> None:
        if F is None:
            raise ValueError("qwen35 se calcule par l'interface F : donner un backend (calcul.charger())")
        raison = diagnostic(gguf)
        if raison:
            raise ModeleNonPrisEnCharge(raison)
        if self.porte_gdn not in ("silu", "sigmoid"):
            raise ValueError(f"porte_gdn = {self.porte_gdn!r} (silu ou sigmoid)")
        self.F, self.plan = F, replace(plan) if plan is not None else Plan()     # copie : changer_memoire l'écrit
        d = self.dim = dimensions(gguf.meta)
        fichiers = getattr(gguf, "fichiers", None)
        self.chemin = str(fichiers[0]) if fichiers else ""
        self.contexte_max = d.contexte
        self.capacite_max = max(1, min(int(self.plan.contexte), d.contexte))
        self.instantanes = 2 if self.plan.memoire == "econome" else 4
        if getattr(F, "nom", "") == "mlx":
            if self.morceau == MORCEAU:
                self.morceau = MORCEAU_PUCE
            conseil = getattr(F, "morceau_prompt", None)      # F-mlx : passes plus longues si l'essentiel des
            if callable(conseil) and self.morceau == MORCEAU_PUCE:   # matrices se déquantifie en float16 (Q6_K…)
                formats: dict = {}
                for nom_t, t in gguf.tenseurs.items():
                    if nom_t.startswith("blk.") and len(t.dims) == 2:
                        formats[t.nom_type] = formats.get(t.nom_type, 0) + int(t.nb_octets)
                self.morceau = conseil(formats, MORCEAU_PUCE)
            self.relais = RELAIS_PUCE
        # Extensions de backend (F.noyau) : projections de la même entrée lues ensemble, porte, haut et SiLU en un
        # noyau (F-mlx, en génération) ; repli : les F.lin un par un.
        self._lin_groupe = F.noyau("lin_groupe", lambda x, poids, biais: [F.lin(x, w, b) for w, b in zip(poids, biais)])
        self._porte_haut = F.noyau("porte_haut", lambda x, porte, haut, act: F.swiglu(F.lin(x, porte), F.lin(x, haut)))
        # Lot O3a : entrée d'une couche d'attention (découpe q | porte, normes, RoPE, σ(porte), k et v au type du cache)
        repli = functools.partial(entree_porte_generique, F)
        self._entree_porte = F.noyau("entree_porte_qwen35", repli) if ENTREE_FUSIONNEE else repli
        self.emb = F.poids(gguf, "token_embd.weight")
        self.vocabulaire = F.forme(self.emb)[0]
        self.sortie = F.poids(gguf, "output.weight") if "output.weight" in gguf.tenseurs else self.emb
        self.norme_sortie = F.poids(gguf, "output_norm.weight", dense=True)
        self.couches = []
        for l in range(d.couches):
            b, gdn = f"blk.{l}.", d.est_gdn(l)
            p = {_court(cle): F.poids(gguf, b + cle, dense=cle in _DENSES) for cle in d.formes(gdn)}
            self.couches.append(_Couche(gdn, p))
        self.a_attention = any(not c.gdn for c in self.couches)
        # Couches MTP (lot M1, qwen35_mtp.py) : la première est la tête ; chargée si Plan.mtp et lisible
        self.couches_mtp = []
        for l in range(d.couches, d.couches + d.mtp):
            b = f"blk.{l}."
            self.couches_mtp.append({_court(n[len(b):]): n for n in gguf.tenseurs if n.startswith(b)})
        self.mtp, self.crochet_mtp, self.mtp_raison = None, None, ""
        if d.mtp:
            from .qwen35_mtp import TeteMTPQwen35, diagnostic_mtp
            raison = diagnostic_mtp(gguf, d, d.couches) if self.plan.mtp else "coupée (Plan.mtp faux : --mtp non)"
            if raison:
                self.mtp_raison = raison
            else:
                self.mtp = TeteMTPQwen35(self, gguf, d.couches)
                self.crochet_mtp = self.mtp.lire
        else:
            self.mtp_raison = "pas de couche MTP (nextn_predict_layers = 0)"
        self._octets_poids = sum(int(t.nb_octets) for t in gguf.tenseurs.values())
        self._regler_memoire()
        if CHAUFFE_PUCE and getattr(F, "nom", "") == "mlx":
            self.chauffer()

    def _regler_memoire(self) -> None:
        """Lot O3a (extension « reserve_memoire » ; ailleurs, rien) : réserve de tampons libres de MLX bornée à
        POOL_PUCE dans les deux modes ; poids câblés en mémoire en mode Rapide seulement (en Économe, macOS reste libre
        de gérer la mémoire pour les autres applications). Sans réserve bornée, la lecture d'un long prompt laissait 5
        à 7 Go de tampons libres, et le 27B faisait échanger le disque sur une machine de 32 Go (créneau puce du
        28/11/2026 : 4 à 5 Go échangés par passe de mesure, 3 à 5 jetons/s au lieu de 7)."""
        cable = getattr(self, "_octets_poids", 0) if self.plan.memoire == "rapide" else 0
        self.F.noyau("reserve_memoire", lambda pool, cable: None)(POOL_PUCE, cable)

    def chauffer(self) -> None:
        """Passes à blanc sur un état jetable (lot O3a, voir CHAUFFE_PUCE) : un jeton à 1 et à plus de 1 024 clés
        (les deux réglages de l'attention), puis, avec la tête MTP, les vérifications de 2 à 5 jetons et un brouillon.
        Rien n'est gardé ; les instantanés et la sortie n'en dépendent pas."""
        F, d = self.F, self.dim
        etat = self.etat_neuf()
        self.avancer([0], etat)
        if self.a_attention:                            # au-delà de 1 024 clés, au type du cache du plan
            n, L = 1100, d.tetes_kv * d.dim_tete
            c = F.set_rows(F.cache_kv(n, L, self.plan.type_kv), F.entree(np.arange(n, dtype=np.int32)),
                           F.entree(np.zeros((n, L), np.float32)))
            kv = F.reshape(F.vue(c, 0, 0, n), (n, d.tetes_kv, d.dim_tete))
            q = F.entree(np.zeros((1, d.tetes, d.dim_tete), np.float32))
            F.calculer(F.attention(q, kv, kv, echelle=d.dim_tete ** -0.5, causale=True))
        if self.mtp is not None:
            from .. import speculation
            for T in range(2, speculation.N_MAX + 2):
                copie = self.copier_etat(etat)
                self.verifier([0] * T, copie)
                self.retenir(copie, 1)
                if self.a_attention and T > 1:
                    qT = F.entree(np.zeros((T, d.tetes, d.dim_tete), np.float32))
                    F.calculer(F.attention(qT, kv, kv, echelle=d.dim_tete ** -0.5, causale=True))
            self.mtp.proposer(etat, 0, 2)
        F.calculer(*self._tenseurs(etat))
        self._retour = None

    def fermer(self) -> None:
        self.couches, self.emb, self.sortie, self.norme_sortie = [], None, None, None
        self.mtp, self.crochet_mtp, self._retour = None, None, None      # lot M1 : la tête référence l'architecture

    def changer_memoire(self, memoire: str) -> dict:
        """« econome » : 2 instantanés de conversation au lieu de 4 (chacun : états GDN + caches KV écrits)."""
        if memoire not in ("rapide", "econome"):
            raise ValueError(f"mémoire « {memoire} » inconnue (rapide, econome)")
        self.plan.memoire = memoire
        self.instantanes = 2 if memoire == "econome" else 4
        self._regler_memoire()
        return {"memoire": memoire, "pris_en_compte": True}

    # ---------- vérification d'un brouillon MTP (lot M1 ; voir l'en-tête du module et architectures.TeteMTP)

    def verifier(self, ids: Sequence[int], etat: EtatCouches):
        if len(ids) > self.morceau or len(ids) < 1:
            return super().verifier(ids, etat)
        self._verification, p0 = [], etat.longueur
        try:
            logits = self.avancer(ids, etat, tous_les_logits=True)
        finally:
            coeurs, self._verification = self._verification, None
        self._retour = (etat, p0, len(ids), coeurs)
        return logits

    def retenir(self, etat: EtatCouches, n: int) -> None:
        if getattr(self, "_avant_verification", None) is not None:      # repli générique de verifier
            return super().retenir(etat, n)
        vu, p0, T, coeurs = self._retour or (None, 0, 0, [])
        self._retour = None
        if vu is not etat or not 1 <= n <= T:
            raise ValueError("retenir : pas de verifier en cours sur cet état, ou n hors de [1, len(ids)]")
        if n < T:
            F = self.F
            coeur = F.noyau("gdn_qwen35", gdn_generique)
            debut = lambda t: F.contigu(F.vue(t, 0, 0, n))           # noqa: E731
            for c, conv, S, qkv, z, a, b, p in coeurs:               # états GDN d'avant la passe, n premiers jetons
                _, c["conv"], c["S"] = coeur(F, debut(qkv), debut(z), debut(a), debut(b), conv, S, p, dim=self.dim,
                                             appariement=self.appariement, porte=self.porte_gdn)
            etat.longueur = p0 + n                                   # caches KV : les lignes suivantes seront réécrites
            del etat.ids[p0 + n:]
        tete = getattr(self.crochet_mtp, "__self__", None)          # la tête qui écrit son cache à chaque passe
        if hasattr(tete, "retenir"):
            tete.retenir(etat, n)

    # ---------- états

    def etat_neuf(self) -> EtatCouches:
        F, d = self.F, self.dim
        couches = []
        for c in self.couches:
            if c.gdn:
                couches.append({"conv": F.zeros((d.noyau - 1, d.canaux)), "S": F.zeros((d.tetes_v, d.dim_k, d.dim_v))})
            else:
                couches.append({"K": None, "V": None})            # créés à la première écriture (_reserver)
        return EtatCouches(F, couches)

    @staticmethod
    def _tenseurs(etat: EtatCouches) -> list:
        return [v for c in etat.couches for v in c.values() if v is not None]

    def _reserver(self, c: dict, utile: int, besoin: int) -> None:
        """Caches K et V d'une couche d'attention assez grands pour `besoin` positions : agrandis par paliers de
        self.pas, en recopiant les `utile` positions déjà écrites (set_rows : exact en f32, f16 et q8_0)."""
        F, d = self.F, self.dim
        capacite = 0 if c["K"] is None else F.forme(c["K"])[0]
        if besoin <= capacite:
            return
        nouvelle = min(-(-besoin // self.pas) * self.pas, self.capacite_max)
        lignes = F.entree(np.arange(utile, dtype=np.int32)) if utile else None
        for cle, largeur in (("K", d.tetes_kv * d.dim_tete), ("V", d.tetes_kv * d.dim_valeur)):
            neuf = F.cache_kv(nouvelle, largeur, self.plan.type_kv)
            if utile:                      # valeurs relues en f32 puis réécrites : q8_0 se requantifie à l'identique
                neuf = F.set_rows(neuf, lignes, F.convertir(F.vue(c[cle], 0, 0, utile), "f32"))
            c[cle] = neuf

    # ---------- calcul

    def avancer(self, ids: Sequence[int], etat: EtatCouches, images=None, *, tous_les_logits: bool = False):
        images = self._verifier_images(images) if images else None
        ids = [int(i) for i in ids]
        if not ids:
            raise ValueError("avancer : au moins un jeton")
        if min(ids) < 0 or max(ids) >= self.vocabulaire:
            raise ValueError(f"avancer : jeton hors du vocabulaire (0 … {self.vocabulaire - 1})")
        if self.a_attention and etat.longueur + len(ids) > self.capacite_max:
            raise ValueError(f"qwen35 : {etat.longueur + len(ids)} jetons, au-delà du contexte prévu "
                             f"({self.capacite_max} : Plan.contexte et {ARCH}.context_length)")
        sorties = []
        for a in range(0, len(ids), self.morceau):
            dernier = a + self.morceau >= len(ids)
            logits = self._passe(ids[a : a + self.morceau], etat, tous_les_logits, dernier, images)
            if logits is not None:
                sorties.append(logits)
        return sorties[0] if len(sorties) == 1 else np.concatenate(sorties)

    def _passe(self, ids: list[int], etat: EtatCouches, tous: bool, dernier: bool, images=None):
        """Une passe de T ≤ morceau jetons à travers toutes les couches ; les logits si tous ou dernier."""
        F, d = self.F, self.dim
        T, p0 = len(ids), etat.longueur
        x = F.get_rows(self.emb, F.entree(np.asarray(ids, dtype=np.int32)))
        rope = None
        if images:
            x, rope = self._inserer_images(x, images, etat, p0, T)
        positions = None
        if self.a_attention:
            r = np.arange(p0, p0 + T, dtype=np.int32)
            if rope is None:                               # texte : t = h = w = place + décalage (0 sans image), e = 0
                t = r + np.int32(etat.extra.get(DECALAGE, 0))
                rope = np.stack([t, t, t, np.zeros_like(r)])
            rope = rope.astype(np.int32)
            positions = (F.entree(r), F.entree(rope), rope)       # lignes du cache, (t, h, w, e) sur la puce et l'hôte
        for l, (couche, c) in enumerate(zip(self.couches, etat.couches)):
            if T <= RELAIS_T_MAX and self.relais and l and (l % self.relais == 0 or l == RELAIS_PREMIER):
                F.calculer_async(x)                      # la puce calcule ces couches pendant que Python écrit la suite
            p = couche.p
            h = F.rms_norm(x, p["attn_norm"], eps=d.eps)
            # Un jeton : la somme résiduelle passe comme biais de la dernière projection (même calcul, faite dans le
            # produit : un lancement de moins par somme sur F-mlx).
            residu = F.reshape(x, (d.plongement,)) if T == 1 else None
            y = self._gdn(h, p, c, residu) if couche.gdn else self._attention(h, p, c, p0, positions, residu)
            x = y if residu is not None else F.add(x, y)
            h = F.rms_norm(x, p["post_attention_norm"], eps=d.eps)
            f = self._porte_haut(h, p["ffn_gate"], p["ffn_up"], "silu")
            x = F.lin(f, p["ffn_down"], F.reshape(x, (d.plongement,))) if T == 1 else F.add(x, F.lin(f, p["ffn_down"]))
        etat.longueur += T
        etat.ids.extend(ids)
        if self.crochet_mtp is not None:
            self.crochet_mtp(x, ids, etat)
        if not (tous or dernier):
            F.calculer(*self._tenseurs(etat))          # backends paresseux : le graphe s'arrête à chaque passe
            return None
        if not tous:
            x = F.vue(x, 0, T - 1, T)
        logits = F.lin(F.rms_norm(x, self.norme_sortie, eps=d.eps), self.sortie)
        F.calculer(logits, *self._tenseurs(etat))
        return F.vers_numpy(logits)

    def _verifier_images(self, images) -> list[tuple]:
        """Lot V1 : les ImageEncodee (vision/qwen35.py) vérifiées, en (debut, plongements, gh, gw) triés par place."""
        if not self.vision:
            raise ValueError("qwen35 : aucun projecteur de vision branché (vision.qwen35.Projecteur.brancher, lot V1)")
        E, propres = self.dim.plongement, []
        for im in images:
            p, g, debut = (getattr(im, c, None) for c in ("plongements", "grille", "debut"))
            if p is None or g is None or debut is None:
                raise ValueError(f"qwen35 : image de type {type(im).__name__} ; une ImageEncodee placée est attendue "
                                 f"(vision.qwen35 : Projecteur.encoder puis deplier, lot V1)")
            p = np.asarray(p, dtype=np.float32)
            gh, gw = (int(v) for v in g)
            if p.ndim != 2 or p.shape[1] != E or gh < 1 or gw < 1 or gh * gw != p.shape[0] or int(debut) < 0:
                raise ValueError(f"qwen35 : image de plongements {p.shape}, grille {tuple(g)}, début {debut} : "
                                 f"(gh·gw, {E}) et un début ≥ 0 attendus")
            propres.append((int(debut), p, gh, gw))
        propres.sort(key=lambda c: c[0])
        for (d0, p0, _, _), (d1, _, _, _) in zip(propres, propres[1:]):
            if d0 + len(p0) > d1:
                raise ValueError("qwen35 : deux images se chevauchent dans la séquence")
        return propres

    def _inserer_images(self, x, images: list[tuple], etat: EtatCouches, p0: int, T: int):
        """Lot V1 : les plongements des images qui tombent dans [p0, p0 + T) remplacent ceux de token_embd ; rend
        (x, positions RoPE (4, T)) et met à jour le décalage de etat.extra (voir l'en-tête du module)."""
        F = self.F
        rope, morceaux, etat.extra[DECALAGE] = positions_images(images, p0, T, int(etat.extra.get(DECALAGE, 0)))
        if morceaux:
            pieces, cur = [], 0
            for a, b, p in morceaux:                      # a, b relatifs au morceau ; p : (b − a, E)
                if a > cur:
                    pieces.append(F.vue(x, 0, cur, a))
                pieces.append(F.entree(np.ascontiguousarray(p)))
                cur = b
            if cur < T:
                pieces.append(F.vue(x, 0, cur, T))
            x = pieces[0] if len(pieces) == 1 else F.concat(pieces, 0)
        return x, rope

    def _gdn(self, h, p: dict, c: dict, residu=None):
        """Couche Gated DeltaNet (étapes 1 à 6 de l'en-tête) ; met à jour c["conv"] et c["S"]. Les projections passent
        par F.lin ; tout ce qui est entre elles (convolution, normes, portes, règle delta, norme à porte) est
        l'opération « gdn_qwen35 » : F.noyau la remplace si le backend en a une version fusionnée (F-mlx : les noyaux
        Metal de blocs/gdn.py ont les dimensions du 27B), sinon gdn_generique, écrite avec F."""
        F = self.F
        coeur = F.noyau("gdn_qwen35", gdn_generique)
        qkv, z, a, b = self._lin_groupe(h, (p["attn_qkv"], p["attn_gate"], p["ssm_alpha"], p["ssm_beta"]),
                                        (None, None, None, None))
        if self._verification is not None:          # lot M1 : de quoi revenir à un préfixe de la passe (retenir)
            self._verification.append((c, c["conv"], c["S"], qkv, z, a, b, p))
        y, c["conv"], c["S"] = coeur(F, qkv, z, a, b, c["conv"], c["S"], p, dim=self.dim, appariement=self.appariement,
                                     porte=self.porte_gdn)
        return F.lin(y, p["ssm_out"], residu)

    def _attention(self, h, p: dict, c: dict, p0: int, positions, residu=None):
        """Couche d'attention complète à porte (étapes 1 à 5 de l'en-tête) ; écrit les T clés et valeurs au cache."""
        F, d = self.F, self.dim
        T = F.forme(h)[0]
        H, Hkv, D, Dv = d.tetes, d.tetes_kv, d.dim_tete, d.dim_valeur
        n = p0 + T
        lignes, _, rope_hote = positions
        qg, k, v = self._lin_groupe(h, (p["attn_q"], p["attn_k"], p["attn_v"]), (None, None, None))   # v : (T, Hkv·Dv)
        self._reserver(c, p0, n)
        q, porte, k, v = self._entree_porte(qg, k, v, p["attn_q_norm"], p["attn_k_norm"], rope_hote, c["K"], H=H,
                                            Hkv=Hkv, D=D, Dv=Dv, eps=d.eps, dims=d.dims_rope, base=d.base_rope,
                                            sections=d.sections)
        c["K"] = F.set_rows(c["K"], lignes, k)
        c["V"] = F.set_rows(c["V"], lignes, v)
        K = F.reshape(F.vue(c["K"], 0, 0, n), (n, Hkv, D))
        V = F.reshape(F.vue(c["V"], 0, 0, n), (n, Hkv, Dv))
        o = F.attention(q, K, V, echelle=D ** -0.5, causale=True)      # (T, H, Dv), requêtes aux positions p0 … n − 1
        o = F.mul(F.reshape(o, (T, H * Dv)), porte)
        return F.lin(o, p["attn_output"], residu)


__all__ = ["APPARIEMENT", "DECALAGE", "Dimensions", "MODE_ROPE", "MORCEAU", "PAS", "PORTE_GDN", "Qwen35", "diagnostic",
           "dimensions", "entree_porte_generique", "gdn_generique", "positions_images"]
