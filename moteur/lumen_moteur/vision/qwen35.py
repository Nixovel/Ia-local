# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Encodeur d'images de qwen35 (Qwen3.8 27B et 9B, famille Qwen3.5) : lot V1 de docs/multiplateforme.md (§ 8, § 11).
Le projecteur est le fichier mmproj.gguf à côté du modèle (general.architecture = « clip »,
clip.projector_type = « qwen3vl_merger ») : un ViT de 27 blocs, puis la fusion des pièces 2 × 2 vers le plongement du
modèle de texte. Prétraitement en NumPy (vision/commun.py), calcul contre l'interface F seulement.

Sert aussi à qwen4exp (Qwen3.8-Flash-Next, lot V1 bis) : son mmproj (mmproj-Qwen3.8-Flash-Next-BF16.gguf, celui du
dépôt du modèle, SC117) a exactement le même en-tête et les mêmes tenseurs que celui du 27B (relevé le 07/12/2026 :
qwen3vl_merger, 27 blocs de 1 152, 16 têtes, FFN de 4 304, pièces de 16, fusion 2 × 2, image_size 768, moyenne et
écart 0,5, aucune couche deepstack), sauf projection_dim = 2 560 (le plongement de Flash-Next) au lieu de 5 120 ;
transformers (Qwen4ExpVisionModel) le confirme : même ViT que Qwen3.5. Sur un Mac, Flash-Next calcule sans F
(architectures/qwen4exp.py) : __main__ charge alors F (F-mlx) pour ce seul projecteur. brancher lit la largeur du
modèle de texte dans arch.dim (qwen35, qwen4exp_f) ou, à défaut, dans son en-tête ({arch}.embedding_length).

  Projecteur(gguf, F)        charge le projecteur ; refuse un fichier illisible (ModeleNonPrisEnCharge, en français)
    .pretraiter(source)      image (data URL, base64, octets, Path, ou tableau (H, W, 3) uint8) → ImagePrete
    .encoder(source)         → ImageEncodee : plongements (n, E du modèle de texte), grille fusionnée (gh, gw)
    .brancher(arch)          vérifie que le modèle de texte va avec ce projecteur, puis arch.vision = True
    .placer(ids, images, meta)  deplier avec le <|image_pad|> du vocabulaire du modèle de texte (serveur.py)
  ouvrir(chemin, F)          Projecteur du fichier `chemin`
  diagnostic(gguf)           None si le projecteur est lisible, sinon la raison (sans lire les poids)
  jetons_vision(meta)        ids de <|vision_start|>, <|image_pad|>, <|vision_end|> dans le vocabulaire du modèle
  deplier(ids, images, pad)  chaque <|image_pad|> du prompt → n_i jetons ; fixe la place (debut) de chaque image

Prétraitement (comme le processeur Qwen2-VL de transformers, et le llama.cpp d'Ollama : 135 jetons pour le
480 × 300 de R0) :
  1. RGB, la transparence sur fond blanc ;
  2. taille alignée sur 32 = pièce 16 × fusion 2, proportions gardées (commun.taille_alignee : arrondi au multiple
     le plus proche, puis entre min_jetons et max_jetons jetons fusionnés de 32 × 32 pixels) ; bicubique ;
  3. (x / 255 − moyenne) / écart, clip.vision.image_mean et image_std (0,5 et 0,5) ;
  4. pièces de 16 × 16 × 3, rangées par blocs de fusion : (ligne de blocs, colonne de blocs, ligne et colonne dans le
     bloc 2 × 2) ; chaque pièce aplatie en (canal, y, x) = 768 valeurs.
Encodeur (Qwen3_5VisionModel de transformers, lu pour comprendre) :
  1. pièces : une convolution 3D (2 images × 16 × 16) sur une image répétée deux fois, soit la somme des deux noyaux
     (v.patch_embd.weight + v.patch_embd.weight.1) en produit F.lin (N, 768) → (N, E_v), + v.patch_embd.bias ;
  2. + positions apprises v.position_embd (grille carrée de image_size / 16 = 48 côtés), rééchantillonnées en
     bilinéaire à coins alignés vers la grille de l'image : 4 F.get_rows pondérés ;
  3. blocs v.blk.l : x += attn_out · attention(rope(q), rope(k), v), sur ln1 (LayerNorm) ; attention complète NON
     causale, 16 têtes de 72 ; q | k | v dans cet ordre dans attn_qkv ; RoPE « vision » 2D : dims = 36 paires (i,
     i + 36), les 18 premières tournent avec la ligne de la pièce, les 18 suivantes avec sa colonne, θ = 10 000^(−2e/36),
     e repartant de 0 à chaque moitié ; puis x += ffn_down · gelu_tanh(ffn_up · ln2(x)) ;
  4. v.post_ln (LayerNorm), 4 pièces d'un bloc 2 × 2 mises bout à bout (4 × E_v), mm.0, gelu (erf, nn.GELU), mm.2 →
     (n = N / 4, E du modèle de texte). Pas de couches « deepstack » (is_deepstack_layers tout faux).
Positions 3D du modèle de texte (RoPE multi-sections) : architectures/qwen35.py, positions_images et l'en-tête.

Taille et mémoire. Une image a au plus max_jetons jetons fusionnés : 1 024 par défaut, sur la puce comme sur le
processeur (variable LUMEN_VISION_MAX_JETONS, option --vision-max-jetons du moteur) ; une plus grande est réduite
avant l'encodeur, proportions gardées (commun.taille_alignee, comme llama.cpp) : 1 536 × 1 536 → 1 024 × 1 024 pixels,
4 096 pièces. L'attention du ViT ne voit jamais la matrice entière pièces × pièces × têtes : elle est calculée par
blocs de requêtes (octets_attention, 64 Mo de scores float32 par bloc), chaque bloc calculé avant le suivant ; la
mémoire reste proportionnelle au nombre de pièces, quel que soit le backend (F-mlx sur la puce calcule l'attention
float32 en clair, scores compris : 16 têtes × 9 216² × 4 octets = 5,4 Go par tableau pour 1 536 × 1 536 sans borne).
Coût : ≈ 0,4 milliard de multiplications-additions par pièce (27 blocs de 1 152), plus l'attention ; le prompt de R0
(480 × 300) fait 540 pièces et 135 jetons.
"""
from __future__ import annotations

import hashlib
import math
import os
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Sequence

import numpy as np

from ..catalogue import ModeleNonPrisEnCharge
from . import commun

TYPE_PROJECTEUR = "qwen3vl_merger"
BASE_ROPE = 10000.0                 # rope_theta de la vision (Qwen3_5VisionConfig)
MIN_JETONS = 8                      # jetons fusionnés par image, au moins…
MAX_JETONS = 1024                   # … et au plus par défaut (2 048 × 2 048 → 1 024 × 1 024 pixels), sur la puce comme
VARIABLE_MAX_JETONS = "LUMEN_VISION_MAX_JETONS"     # sur le processeur ; cette variable le change
OCTETS_ATTENTION = 64 * 2**20       # scores float32 (têtes × bloc de requêtes × pièces) d'un bloc d'attention du ViT ;
                                    # F-mlx sur la puce en garde ~11 tableaux de cette taille à la fois (mesuré)
JETONS = ("<|vision_start|>", "<|image_pad|>", "<|vision_end|>")
_V = "clip.vision."


@dataclass(frozen=True)
class Hyper:
    """Dimensions du projecteur, lues dans l'en-tête (clés clip.vision.*)."""

    plongement: int               # E_v (embedding_length : 1 152)
    ff: int                       # feed_forward_length (4 304)
    couches: int                  # block_count (27)
    tetes: int                    # attention.head_count (16)
    piece: int                    # patch_size (16)
    fusion: int                   # spatial_merge_size (2)
    projection: int               # projection_dim = E du modèle de texte (4 096 pour le 9B, 5 120 pour le 27B)
    cote_positions: int           # côté de la grille des positions apprises (48 = √2 304)
    moyenne: tuple[float, ...]
    ecart: tuple[float, ...]
    eps: float
    activation: str               # FFN du ViT : "gelu" (tanh) ou "silu"

    @property
    def dim_tete(self) -> int:
        return self.plongement // self.tetes

    @property
    def alignement(self) -> int:
        """Côté en pixels d'un jeton fusionné (32)."""
        return self.piece * self.fusion


def hyper(meta: dict, positions: int | None = None) -> Hyper:
    """Les dimensions de l'en-tête, vérifiées ; ModeleNonPrisEnCharge (en français) sinon. positions : nombre de lignes
    de v.position_embd (sinon déduit de image_size / patch_size)."""
    if meta.get("general.architecture") != "clip":
        raise ModeleNonPrisEnCharge(f"projecteur : general.architecture = {meta.get('general.architecture')!r}, "
                                    f"« clip » attendu")
    genre = meta.get("clip.projector_type")
    if genre != TYPE_PROJECTEUR:
        raise ModeleNonPrisEnCharge(f"projecteur « {genre} » : seul « {TYPE_PROJECTEUR} » (Qwen3.5, Qwen3.8) est "
                                    f"écrit pour qwen35")
    if meta.get("clip.has_vision_encoder") is False:
        raise ModeleNonPrisEnCharge("projecteur sans encodeur de vision (clip.has_vision_encoder = faux)")

    def entier(cle: str) -> int:
        v = meta.get(_V + cle)
        if v is None or isinstance(v, (list, tuple)) or int(v) != v or int(v) < 1:
            raise ModeleNonPrisEnCharge(f"projecteur : {_V}{cle} = {v!r}, entier ≥ 1 attendu")
        return int(v)

    E, H, P = entier("embedding_length"), entier("attention.head_count"), entier("patch_size")
    m = int(meta.get(_V + "spatial_merge_size", 2))
    couches = entier("block_count")
    cote = math.isqrt(positions) if positions else entier("image_size") // P
    problemes = []
    if E % H or (E // H) % 4:
        problemes.append(f"{E} / {H} têtes : dimension de tête multiple de 4 attendue (RoPE 2D)")
    if positions and cote * cote != positions:
        problemes.append(f"{positions} positions apprises : un carré attendu")
    profondes = meta.get(_V + "is_deepstack_layers") or []
    if any(bool(b) for b in profondes):
        problemes.append("couches « deepstack » (Qwen3-VL) non prises en charge")
    if m < 1:
        problemes.append(f"spatial_merge_size = {m}")
    moyenne = tuple(float(v) for v in (meta.get(_V + "image_mean") or (0.5, 0.5, 0.5)))
    ecart = tuple(float(v) for v in (meta.get(_V + "image_std") or (0.5, 0.5, 0.5)))
    if len(moyenne) != 3 or len(ecart) != 3 or min(ecart) <= 0:
        problemes.append(f"image_mean {moyenne}, image_std {ecart} : 3 valeurs (écarts > 0) attendues")
    if problemes:
        raise ModeleNonPrisEnCharge("projecteur qwen35 : " + " ; ".join(problemes))
    return Hyper(plongement=E, ff=entier("feed_forward_length"), couches=couches, tetes=H, piece=P, fusion=m,
                 projection=entier("projection_dim"), cote_positions=cote, moyenne=moyenne, ecart=ecart,
                 eps=float(meta.get(_V + "attention.layer_norm_epsilon", 1e-6)),
                 activation="silu" if meta.get("clip.use_silu") else "gelu")


def _formes(h: Hyper) -> dict[str, tuple[int, ...]]:
    """Formes attendues (ordre NumPy) des tenseurs du projecteur."""
    E, Fv, P, m, Pd = h.plongement, h.ff, h.piece, h.fusion, h.projection
    f = {"v.patch_embd.weight": (E, 3, P, P), "v.patch_embd.bias": (E,), "v.position_embd.weight":
         (h.cote_positions ** 2, E), "v.post_ln.weight": (E,), "v.post_ln.bias": (E,),
         "mm.0.weight": (m * m * E, m * m * E), "mm.0.bias": (m * m * E,), "mm.2.weight": (Pd, m * m * E),
         "mm.2.bias": (Pd,)}
    for l in range(h.couches):
        b = f"v.blk.{l}."
        f.update({b + "ln1.weight": (E,), b + "ln1.bias": (E,), b + "ln2.weight": (E,), b + "ln2.bias": (E,),
                  b + "attn_qkv.weight": (3 * E, E), b + "attn_qkv.bias": (3 * E,), b + "attn_out.weight": (E, E),
                  b + "attn_out.bias": (E,), b + "ffn_up.weight": (Fv, E), b + "ffn_up.bias": (Fv,),
                  b + "ffn_down.weight": (E, Fv), b + "ffn_down.bias": (E,)})
    return f


def diagnostic(gguf) -> str | None:
    """None si ce projecteur est lisible par Projecteur, sinon la raison en français (en-tête et formes seulement)."""
    from ..quants import DECODEURS

    T = gguf.tenseurs
    pos = T.get("v.position_embd.weight")
    try:
        h = hyper(gguf.meta, int(pos.dims[1]) if pos is not None and len(pos.dims) == 2 else None)
    except ModeleNonPrisEnCharge as e:
        return str(e)
    problemes = []
    attendues = _formes(h)
    for nom, forme in attendues.items():
        t = T.get(nom)
        if t is None:
            problemes.append(f"tenseur {nom} absent")
        elif tuple(int(d) for d in reversed(t.dims)) != forme:
            problemes.append(f"{nom} de forme {tuple(int(d) for d in reversed(t.dims))}, {forme} attendue")
        elif t.nom_type not in DECODEURS:
            problemes.append(f"{nom} au format {t.nom_type}, non pris en charge")
    second = T.get("v.patch_embd.weight.1")
    if second is not None and tuple(int(d) for d in reversed(second.dims)) != attendues["v.patch_embd.weight"]:
        problemes.append("v.patch_embd.weight.1 de forme différente de v.patch_embd.weight")
    autres = sorted(n for n in T if n not in attendues and n != "v.patch_embd.weight.1")
    if autres:
        problemes.append(f"tenseurs inattendus {', '.join(autres[:4])}" + (" …" if len(autres) > 4 else ""))
    if problemes:
        return "projecteur qwen35 : " + " ; ".join(problemes[:6]) + (
            f" (et {len(problemes) - 6} autres)" if len(problemes) > 6 else "")
    return None


# ---------------------------------------------------------------------------------------------------------------
# Images

@dataclass
class ImagePrete:
    """Une image prétraitée, prête pour l'encodeur."""

    pieces: np.ndarray            # (N, 3·P·P) float32, dans l'ordre de fusion
    grille: tuple[int, int]       # (gh, gw) en pièces
    lignes: np.ndarray            # (N,) ligne de chaque pièce dans la grille
    colonnes: np.ndarray          # (N,) colonne de chaque pièce
    taille: tuple[int, int]       # (h, w) en pixels après redimensionnement
    origine: tuple[int, int]      # (h, w) de l'image reçue
    empreinte: str                # SHA-256 des pixels reçus (16 chiffres) : clé d'instantané pour le générateur


@dataclass
class ImageEncodee:
    """Les plongements d'une image, à placer à la place de ses jetons <|image_pad|> (architectures/qwen35.py)."""

    plongements: np.ndarray       # (n, E du modèle de texte) float32
    grille: tuple[int, int]       # (gh, gw) en jetons fusionnés : n = gh·gw, rangés ligne par ligne
    debut: int | None = None      # place du premier jeton de l'image dans la séquence (deplier)
    taille: tuple[int, int] = (0, 0)
    origine: tuple[int, int] = (0, 0)
    empreinte: str = ""
    duree_s: float = 0.0          # temps d'encodage
    details: dict = field(default_factory=dict)

    @property
    def jetons(self) -> int:
        return int(self.plongements.shape[0])


def ordre_de_fusion(gh: int, gw: int, m: int) -> tuple[np.ndarray, np.ndarray]:
    """(lignes, colonnes) des gh·gw pièces dans l'ordre de fusion : blocs m × m ligne par ligne, et dans chaque bloc
    ses m × m pièces ligne par ligne."""
    bl, bc, il, ic = np.meshgrid(np.arange(gh // m), np.arange(gw // m), np.arange(m), np.arange(m), indexing="ij")
    return (bl * m + il).reshape(-1).astype(np.int32), (bc * m + ic).reshape(-1).astype(np.int32)


def interpolation_positions(lignes: np.ndarray, colonnes: np.ndarray, gh: int, gw: int, cote: int):
    """Rééchantillonnage bilinéaire à coins alignés de la grille cote × cote des positions apprises vers gh × gw :
    pour chaque pièce, 4 indices (N, 4) dans la table aplatie et leurs poids (N, 4)."""
    def axe(n: int):
        c = np.linspace(0.0, cote - 1.0, n)
        bas = c.astype(np.int64)                      # c ≥ 0 : troncature = plancher
        haut = np.minimum(bas + 1, cote - 1)
        return bas, haut, c - bas

    hb, hh, dh = axe(gh)
    wb, wh, dw = axe(gw)
    hb, hh, dh = hb[lignes], hh[lignes], dh[lignes]
    wb, wh, dw = wb[colonnes], wh[colonnes], dw[colonnes]
    indices = np.stack([hb * cote + wb, hb * cote + wh, hh * cote + wb, hh * cote + wh], axis=1)
    poids = np.stack([(1 - dh) * (1 - dw), (1 - dh) * dw, dh * (1 - dw), dh * dw], axis=1)
    return indices.astype(np.int32), poids.astype(np.float32)


def jetons_vision(meta: dict) -> tuple[int, int, int]:
    """(vision_start, image_pad, vision_end) dans tokenizer.ggml.tokens du modèle de texte ; ValueError s'il en
    manque (modèle sans vision)."""
    jetons = list(meta.get("tokenizer.ggml.tokens") or [])
    index = {j: i for i, j in enumerate(jetons) if j in JETONS}
    manquants = [j for j in JETONS if j not in index]
    if manquants:
        raise ValueError(f"vocabulaire sans {', '.join(manquants)} : ce modèle ne lit pas d'images")
    return tuple(index[j] for j in JETONS)


def deplier(ids: Sequence[int], images: Sequence[ImageEncodee], pad: int) -> tuple[list[int], list[ImageEncodee]]:
    """
    Place les images dans le prompt : le gabarit écrit UN <|image_pad|> par image (entre <|vision_start|> et
    <|vision_end|>) ; chacun devient n_i jetons <|image_pad|>, et chaque image reçoit sa place `debut` dans la
    séquence. Un prompt déjà déplié (des suites de n_i jetons) est accepté tel quel. Rend (ids, images placées).
    """
    ids, images = [int(i) for i in ids], list(images)
    places = [i for i, t in enumerate(ids) if t == pad]
    if len(places) == len(images):
        sortie: list[int] = []
        placees, prec = [], 0
        for p, im in zip(places, images):
            sortie.extend(ids[prec:p])
            placees.append(replace(im, debut=len(sortie)))
            sortie.extend([pad] * im.jetons)
            prec = p + 1
        sortie.extend(ids[prec:])
        return sortie, placees
    suites, i = [], 0
    while i < len(ids):
        if ids[i] == pad:
            j = i
            while j < len(ids) and ids[j] == pad:
                j += 1
            suites.append((i, j - i))
            i = j
        else:
            i += 1
    if len(suites) == len(images) and all(n == im.jetons for (_, n), im in zip(suites, images)):
        return ids, [replace(im, debut=d) for (d, _), im in zip(suites, images)]
    raise ValueError(f"{len(places)} jetons <|image_pad|> dans le prompt pour {len(images)} image(s) de "
                     f"{', '.join(str(im.jetons) for im in images) or '0'} jetons")


def largeur_texte(arch) -> int | None:
    """Largeur des plongements du modèle de texte chargé `arch` : arch.dim.plongement (qwen35, qwen4exp sur F), sinon
    {general.architecture}.embedding_length de son en-tête arch.meta (qwen4exp sur un Mac, enveloppe de modele.py) ;
    None si rien ne la donne."""
    largeur = getattr(getattr(arch, "dim", None), "plongement", None)
    if largeur is not None:
        return int(largeur)
    try:
        meta = getattr(arch, "meta", None) or {}
    except AttributeError:                                # enveloppe pas encore chargée
        return None
    nom = meta.get("general.architecture")
    v = meta.get(f"{nom}.embedding_length") if nom else None
    return int(v) if v is not None else None


# ---------------------------------------------------------------------------------------------------------------
# Projecteur

class Projecteur:
    """Le projecteur de vision de qwen35, chargé par F (voir l'en-tête du module)."""

    def __init__(self, gguf, F, *, min_jetons: int = MIN_JETONS, max_jetons: int | None = None,
                 octets_attention: int | None = OCTETS_ATTENTION):
        """max_jetons : None → la variable LUMEN_VISION_MAX_JETONS, sinon MAX_JETONS (1 024).
        octets_attention : scores float32 d'un bloc de requêtes de l'attention du ViT ; None : un seul bloc (toute la
        matrice : mesures et comparaisons seulement)."""
        if F is None:
            raise ValueError("le projecteur se calcule par l'interface F : donner un backend (calcul.charger())")
        raison = diagnostic(gguf)
        if raison:
            raise ModeleNonPrisEnCharge(raison)
        if max_jetons is None:
            texte = os.environ.get(VARIABLE_MAX_JETONS, "").strip()
            try:
                max_jetons = int(texte) if texte else MAX_JETONS
            except ValueError:
                raise ValueError(f"{VARIABLE_MAX_JETONS} = « {texte} » : un nombre entier de jetons attendu") from None
        if not 1 <= min_jetons <= max_jetons:
            raise ValueError(f"min_jetons = {min_jetons}, max_jetons = {max_jetons}")
        if octets_attention is not None and octets_attention < 1:
            raise ValueError(f"octets_attention = {octets_attention}")
        self.F, self.octets_attention = F, octets_attention
        pos = gguf.tenseurs["v.position_embd.weight"]
        self.h = h = hyper(gguf.meta, int(pos.dims[1]))
        self.min_jetons, self.max_jetons = int(min_jetons), int(max_jetons)
        fichiers = getattr(gguf, "fichiers", None)
        self.chemin = str(fichiers[0]) if fichiers else ""
        E, P = h.plongement, h.piece
        noyau = F.reshape(F.poids(gguf, "v.patch_embd.weight", dense=True), (E, 3 * P * P))
        if "v.patch_embd.weight.1" in gguf.tenseurs:          # 2e image de la convolution 3D : même image, on somme
            noyau = F.add(noyau, F.reshape(F.poids(gguf, "v.patch_embd.weight.1", dense=True), (E, 3 * P * P)))
        self.noyau = noyau
        self.biais_pieces = F.poids(gguf, "v.patch_embd.bias", dense=True)
        self.positions = F.poids(gguf, "v.position_embd.weight")
        self.blocs = []
        for l in range(h.couches):
            b = f"v.blk.{l}."
            self.blocs.append({c: F.poids(gguf, b + c, dense=c.endswith("bias") or c.startswith("ln"))
                               for c in ("ln1.weight", "ln1.bias", "attn_qkv.weight", "attn_qkv.bias",
                                         "attn_out.weight", "attn_out.bias", "ln2.weight", "ln2.bias",
                                         "ffn_up.weight", "ffn_up.bias", "ffn_down.weight", "ffn_down.bias")})
        self.post_ln = (F.poids(gguf, "v.post_ln.weight", dense=True), F.poids(gguf, "v.post_ln.bias", dense=True))
        self.mm = [(F.poids(gguf, f"mm.{i}.weight"), F.poids(gguf, f"mm.{i}.bias", dense=True)) for i in (0, 2)]
        F.calculer(self.noyau, self.biais_pieces)

    # ---------- prétraitement (NumPy)

    def taille(self, hauteur: int, largeur: int) -> tuple[int, int]:
        """Taille (h, w) en pixels de l'image donnée à l'encodeur."""
        a = self.h.alignement
        return commun.taille_alignee(hauteur, largeur, a, self.min_jetons * a * a, self.max_jetons * a * a)

    def pretraiter(self, source) -> ImagePrete:
        if isinstance(source, ImagePrete):
            return source
        if isinstance(source, np.ndarray):
            img = np.asarray(source)
            if img.dtype != np.uint8 or img.ndim != 3 or img.shape[2] not in (3, 4):
                raise commun.ErreurImage(f"tableau d'image {img.shape} {img.dtype} : (H, W, 3) uint8 attendu")
            img = commun.sur_fond_blanc(img) if img.shape[2] == 4 else img
        else:
            img = commun.decoder_image(source)
        h = self.h
        origine = (int(img.shape[0]), int(img.shape[1]))
        empreinte = hashlib.sha256(np.ascontiguousarray(img).tobytes() + repr(origine).encode()).hexdigest()[:16]
        H, W = self.taille(*origine)
        img = commun.redimensionner(img, H, W, "bicubique")
        x = commun.normaliser(img, h.moyenne, h.ecart)                       # (H, W, 3) float32
        P, m = h.piece, h.fusion
        gh, gw = H // P, W // P
        # (C, gh/m, m, P, gw/m, m, P) → (gh/m, gw/m, m, m, C, P, P) : blocs, pièces du bloc, puis (canal, y, x)
        cube = x.transpose(2, 0, 1).reshape(3, gh // m, m, P, gw // m, m, P)
        pieces = cube.transpose(1, 4, 2, 5, 0, 3, 6).reshape(gh * gw, 3 * P * P)
        lignes, colonnes = ordre_de_fusion(gh, gw, m)
        return ImagePrete(np.ascontiguousarray(pieces, np.float32), (gh, gw), lignes, colonnes, (H, W), origine,
                          empreinte)

    # ---------- encodeur (F)

    def bloc_requetes(self, N: int) -> int:
        """Requêtes par bloc d'attention pour N pièces : têtes × bloc × N scores float32 ≤ octets_attention."""
        if self.octets_attention is None:
            return N
        return max(16, min(N, self.octets_attention // (self.h.tetes * N * 4)))

    def _attention(self, q, k, v, N: int):
        """Attention non causale du ViT, par blocs de requêtes (voir l'en-tête) : chaque bloc est calculé avant le
        suivant (F.calculer), pour que les backends paresseux ne gardent jamais plus d'une matrice de scores."""
        F, D = self.F, self.h.dim_tete
        bloc = self.bloc_requetes(N)
        if bloc >= N:
            return F.attention(q, k, v, echelle=D ** -0.5, causale=False)
        F.calculer(q, k, v)                                  # une fois, pas à chaque bloc
        morceaux = []
        for a in range(0, N, bloc):
            o = F.attention(F.vue(q, 0, a, min(a + bloc, N)), k, v, echelle=D ** -0.5, causale=False)
            F.calculer(o)
            morceaux.append(o)
        return F.concat(morceaux, 0)

    def encoder(self, source) -> ImageEncodee:
        t0 = time.perf_counter()
        prete = self.pretraiter(source)
        t1 = time.perf_counter()
        F, h = self.F, self.h
        E, H, D, m = h.plongement, h.tetes, h.dim_tete, h.fusion
        N = prete.pieces.shape[0]
        gh, gw = prete.grille
        x = F.lin(F.entree(prete.pieces), self.noyau, self.biais_pieces)                       # (N, E)
        indices, poids = interpolation_positions(prete.lignes, prete.colonnes, gh, gw, h.cote_positions)
        for c in range(4):
            x = F.add(x, F.mul(F.get_rows(self.positions, F.entree(np.ascontiguousarray(indices[:, c]))),
                               F.entree(np.ascontiguousarray(poids[:, c : c + 1]))))
        zero = np.zeros(N, np.int32)
        pos = F.entree(np.stack([prete.lignes, prete.colonnes, zero, zero]).astype(np.int32))   # (ligne, colonne)
        rope = dict(dims=D // 2, mode="vision", base=BASE_ROPE, sections=(D // 4, D // 4, 0, 0))
        for p in self.blocs:
            a = F.layer_norm(x, p["ln1.weight"], p["ln1.bias"], eps=h.eps)
            qkv = F.lin(a, p["attn_qkv.weight"], p["attn_qkv.bias"])                           # (N, 3E) : q | k | v

            def tete(i: int):
                return F.reshape(F.contigu(F.vue(qkv, 1, i * E, (i + 1) * E)), (N, H, D))

            q, k = F.rope(tete(0), pos, **rope), F.rope(tete(1), pos, **rope)
            o = self._attention(q, k, tete(2), N)                                              # (N, H, D)
            x = F.add(x, F.lin(F.reshape(o, (N, E)), p["attn_out.weight"], p["attn_out.bias"]))
            a = F.lin(F.layer_norm(x, p["ln2.weight"], p["ln2.bias"], eps=h.eps), p["ffn_up.weight"], p["ffn_up.bias"])
            a = F.silu(a) if h.activation == "silu" else F.gelu(a, "tanh")
            x = F.add(x, F.lin(a, p["ffn_down.weight"], p["ffn_down.bias"]))
            F.calculer(x)                                    # backends paresseux : un graphe par bloc
        x = F.reshape(F.layer_norm(x, *self.post_ln, eps=h.eps), (N // (m * m), m * m * E))
        (w0, b0), (w2, b2) = self.mm
        y = F.lin(F.gelu(F.lin(x, w0, b0), "erf"), w2, b2)                                     # (n, E du texte)
        plongements = np.ascontiguousarray(F.vers_numpy(y), np.float32)
        t2 = time.perf_counter()
        return ImageEncodee(plongements, (gh // m, gw // m), None, prete.taille, prete.origine, prete.empreinte,
                            round(t2 - t0, 3), {"pieces": N, "pretraitement_s": round(t1 - t0, 3),
                                                "encodeur_s": round(t2 - t1, 3), "backend": getattr(F, "nom", "?")})

    # ---------- branchement sur le modèle de texte

    def brancher(self, arch) -> None:
        """Vérifie que `arch` (Qwen35, ou qwen4exp, chargée) va avec ce projecteur (largeur des plongements), puis
        arch.vision = True : avancer accepte alors des ImageEncodee."""
        largeur = largeur_texte(arch)
        if largeur is None:
            raise ValueError("brancher : une architecture qwen35 ou qwen4exp chargée est attendue")
        if largeur != self.h.projection:
            raise ModeleNonPrisEnCharge(f"projecteur de largeur {self.h.projection} pour un modèle de texte de "
                                        f"largeur {largeur} : ce n'est pas le projecteur de ce modèle")
        arch.vision = True

    def placer(self, ids: Sequence[int], images: Sequence[ImageEncodee], meta: dict):
        """deplier avec le <|image_pad|> du vocabulaire `meta` du modèle de texte : (ids, images placées)."""
        return deplier(ids, images, jetons_vision(meta)[1])

    def fermer(self) -> None:
        self.blocs, self.mm, self.noyau, self.positions = [], [], None, None


def ouvrir(chemin, F, **reglages) -> Projecteur:
    """Le projecteur du fichier mmproj `chemin` (gguf.ouvrir, projection du fichier sans copie)."""
    from ..gguf import ouvrir as ouvrir_gguf

    return Projecteur(ouvrir_gguf(Path(chemin)), F, **reglages)


__all__ = ["BASE_ROPE", "Hyper", "ImageEncodee", "ImagePrete", "JETONS", "MAX_JETONS", "MIN_JETONS", "OCTETS_ATTENTION",
           "Projecteur", "VARIABLE_MAX_JETONS",
           "TYPE_PROJECTEUR", "deplier", "diagnostic", "hyper", "interpolation_positions", "jetons_vision",
           "largeur_texte", "ordre_de_fusion", "ouvrir"]
