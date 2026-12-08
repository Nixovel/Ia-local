# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Accès aux poids du modèle pour les blocs de calcul.

  Lineaire           y = lin(x), avec x de forme (…, entrée) ; cache le format de stockage :
                     Q2_0 → format affine 2 bits de MLX (sans perte) ; avec compact=True, les formats de
                     noyaux.TYPES_NATIFS (IQ4_XS, Q3_K, Q5_K, Q6_K, Q2_K, IQ4_NL, i-quants IQ1/IQ2/IQ3) restent dans leur
                     format GGUF (noyaux Metal de noyaux.py), Q8_0/Q4_K et les blocs de 32 passent en affine exact ;
                     les autres formats → float16 (BF16 des routeurs → float32 : le choix des experts y est sensible).
  Poids(modele)      .couche(l) → {"attn_qkv": Lineaire, "ssm_a": mx.array float32, …}
                     .globaux() → {"output": Lineaire, "output_hc_norm": …}
                     Les clés sont les noms GGUF sans « blk.{l}. » ni « .weight » (« ssm_dt.bias » garde son suffixe).
                     Les vecteurs (normes, biais, ssm_a, convolutions) sont en float32, les matrices en Lineaire.
  Experts(modele)    .charger(l, ids) → les experts demandés d'une couche, au format affine de MLX, pour mx.gather_qmm.

Les experts ne passent jamais par Poids : ils sont lus à la demande (34 Go, plus que la mémoire du Mac).

Vérification d'un brouillon MTP (lignes_exactes.mode_exact, 2 à NT_EXACT lignes) : Lineaire calcule chaque ligne par le
noyau d'UNE ligne de MLX (lignes_exactes.gemv, qmv), pour des nombres identiques à ceux d'un jeton seul ; les formats
lus tels quels (noyaux.gemv) le sont déjà ligne par ligne.
"""
from __future__ import annotations

import mlx.core as mx
import numpy as np

from . import lignes_exactes, noyaux
from .gguf import Gguf
from .quants import decoder, q2_0_affine, vers_affine

GROUPE_Q2, BITS_Q2 = 64, 2


class Lineaire:
    """Projection y = x @ Wᵀ (W : sorties × entrées)."""

    # Lecture d'un long prompt couche par couche : la matrice déquantifiée d'un format natif (IQ4_XS, Q3_K) sert à
    # tous les morceaux de la couche ; on la garde (garder_deq = True) jusqu'à oublier() en fin de couche.
    garder_deq = False
    _deq = None

    def __init__(self, W: mx.array | None = None, affine: tuple[mx.array, mx.array, mx.array] | None = None,
                 forme: tuple[int, int] | None = None, bits: int = BITS_Q2, groupe: int = GROUPE_Q2,
                 brut: mx.array | None = None, nom_type: str | None = None):
        self.W, self.affine, self.bits, self.groupe = W, affine, bits, groupe
        self.brut, self.nom_type = brut, nom_type          # octets GGUF (lignes, octets par ligne) : noyaux maison
        self.sorties, self.entrees = W.shape if W is not None else forme

    @classmethod
    def depuis(cls, modele: Gguf, nom: str, dtype=mx.float16, compact: bool = False, natif: bool = False) -> "Lineaire":
        """
        Q2_0 → affine 2 bits de MLX (toujours). Avec compact=True, Q8_0, Q3_K, Q4_K et Q5_K passent aussi au format
        affine de MLX, sans perte (quants.vers_affine) : 2 à 3 fois moins de mémoire lue par jeton qu'en float16.
        Les formats de noyaux.TYPES_NATIFS (IQ4_XS, Q6_K, i-quants…) restent en blocs GGUF ; les autres (BF16…) sont
        décodés en `dtype`.
        """
        t = modele.tenseurs[nom]
        if len(t.dims) != 2:
            raise ValueError(f"{nom} n'est pas une matrice : {t.dims}")
        entrees, sorties = t.dims
        if t.nom_type == "Q2_0":
            return cls(affine=q2_0_affine(modele.octets(nom), sorties, entrees), forme=(sorties, entrees))
        petite_q6 = t.nom_type == "Q6_K" and entrees * sorties < noyaux.Q6_K_NATIF_MIN     # plus rapide en float16
        if compact and not petite_q6 and (t.nom_type in noyaux.TYPES_NATIFS or (natif and t.nom_type == "BF16")):
            brut = mx.array(np.frombuffer(modele.octets(nom), dtype=np.uint8).reshape(sorties, -1))
            return cls(brut=brut, nom_type=t.nom_type, forme=(sorties, entrees))
        if compact:
            aff = vers_affine(t.nom_type, modele.octets(nom), sorties, entrees)
            if aff is not None:
                codes, ech, biais, bits, groupe = aff
                return cls(affine=(codes, ech, biais), forme=(sorties, entrees), bits=bits, groupe=groupe)
        W = decoder(t.nom_type, modele.octets(nom)).reshape(sorties, entrees)
        return cls(W=mx.array(W).astype(dtype))

    def __call__(self, x: mx.array) -> mx.array:
        if self.brut is not None:
            forme = x.shape
            x2 = x.reshape(-1, self.entrees)
            if x2.shape[0] <= noyaux.NT_MAX:              # génération : GEMV directement sur les blocs GGUF
                y = noyaux.gemv(self.nom_type, x2, self.brut, self.sorties, self.entrees)
            else:                                         # prompt : matrice déquantifiée le temps du calcul
                # IQ4_XS : float16 comme avant (même arrondi) ; autres : float32 (calcul exact de l'ancien affine)
                dt = mx.float16 if self.nom_type == "IQ4_XS" else mx.float32
                W = self._deq
                if W is None:
                    W = noyaux.dequantifier(self.nom_type, self.brut, self.sorties, self.entrees, dt)
                    if Lineaire.garder_deq:
                        self._deq = W
                y = x2.astype(dt) @ W.T
            return y.reshape(*forme[:-1], self.sorties).astype(x.dtype)
        if lignes_exactes.actif(x.size // self.entrees):
            # Vérification MTP (modele.Modele.verifier) : chaque ligne calculée par le noyau d'une ligne de MLX
            forme = x.shape
            x2 = x.reshape(-1, self.entrees)
            if self.affine is not None:
                codes, echelles, biais = self.affine
                y = lignes_exactes.qmv(x2, codes, echelles, biais, self.groupe, self.bits)
            else:
                y = lignes_exactes.gemv(x2, self.W)
            return y.reshape(*forme[:-1], self.sorties).astype(x.dtype)
        if self.affine is not None:
            codes, echelles, biais = self.affine
            return mx.quantized_matmul(x.astype(echelles.dtype), codes, echelles, biais, transpose=True,
                                       group_size=self.groupe, bits=self.bits).astype(x.dtype)
        return (x.astype(self.W.dtype) @ self.W.T).astype(x.dtype)

    def oublier(self) -> None:
        """Libère la matrice déquantifiée gardée pendant la lecture d'une couche."""
        self._deq = None

    def colonnes(self, a: int, b: int) -> "Lineaire":
        """La projection réduite aux entrées a … b − 1 (y = x[a:b] · W[:, a:b]ᵀ) : matrice float, ou affine si a et b
        tombent sur des groupes (eh_proj de la couche MTP de llama.cpp : [fc_embedding | fc_hidden])."""
        if self.W is not None:
            return Lineaire(W=mx.contiguous(self.W[:, a:b]))
        if self.affine is not None and a % self.groupe == 0 and b % self.groupe == 0:
            codes, ech, biais = self.affine
            par_mot = 32 // self.bits                                  # valeurs par entier de 32 bits des codes
            if a % par_mot == 0 and b % par_mot == 0:
                return Lineaire(affine=(mx.contiguous(codes[:, a // par_mot : b // par_mot]),
                                        mx.contiguous(ech[:, a // self.groupe : b // self.groupe]),
                                        mx.contiguous(biais[:, a // self.groupe : b // self.groupe])),
                                forme=(self.sorties, b - a), bits=self.bits, groupe=self.groupe)
        return Lineaire(W=mx.contiguous(self.dense()[:, a:b]).astype(mx.float16))

    def lignes(self, indices) -> "Lineaire":
        """La projection réduite aux sorties `indices` (une tranche ou une liste de numéros de ligne), dans le même
        format : les lignes d'une matrice (float, affine ou blocs GGUF) sont indépendantes, rien n'est recalculé.
        Sert à séparer les tenseurs fusionnés de certains GGUF (Poids._defusionner)."""
        idx = mx.array(np.arange(self.sorties)[indices].astype(np.int32))
        n = int(idx.size)
        prendre = lambda a: mx.contiguous(mx.take(a, idx, axis=0))          # noqa: E731
        if self.brut is not None:
            return Lineaire(brut=prendre(self.brut), nom_type=self.nom_type, forme=(n, self.entrees))
        if self.affine is not None:
            return Lineaire(affine=tuple(prendre(a) for a in self.affine), forme=(n, self.entrees), bits=self.bits,
                            groupe=self.groupe)
        return Lineaire(W=prendre(self.W))

    def dense(self) -> mx.array:
        """La matrice entière en float32 (pour les tests)."""
        if self.brut is not None:
            return noyaux.dequantifier(self.nom_type, self.brut, self.sorties, self.entrees, mx.float32)
        if self.affine is None:
            return self.W.astype(mx.float32)
        codes, echelles, biais = self.affine
        return mx.dequantize(codes, echelles, biais, group_size=self.groupe, bits=self.bits).astype(mx.float32)


def _cle(nom: str, prefixe: str) -> str:
    cle = nom[len(prefixe):]
    return cle[: -len(".weight")] if cle.endswith(".weight") else cle


EXPERTS = ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps")
EN_FLOAT32 = ("ffn_gate_inp", "indexer.q_proj", "indexer.k_proj")
BF16_NATIF = ("ffn_gate_inp",)     # routeurs : BF16 lu tel quel (noyau maison, calcul en float32), deux fois moins lu


class Poids:
    def __init__(self, modele: Gguf, dtype=mx.float16, compact: bool = False):
        self.modele, self.dtype, self.compact = modele, dtype, compact
        self._couches: dict[int, dict] = {}

    def _charger(self, prefixe: str, filtre=lambda nom: True) -> dict:
        sortie: dict = {}
        for nom, t in self.modele.tenseurs.items():
            if not nom.startswith(prefixe) or not filtre(nom):
                continue
            cle = _cle(nom, prefixe)
            if cle in EXPERTS:
                continue
            if len(t.dims) == 2 and t.dims[1] > 1 and not cle.endswith("conv1d"):
                # Routeur et indexeur : calculés en float32 (frontière du top-k) ; BF16 → float32 est exact.
                dtype = mx.float32 if cle in EN_FLOAT32 else self.dtype
                sortie[cle] = Lineaire.depuis(self.modele, nom, dtype, self.compact, natif=cle in BF16_NATIF)
            else:
                valeurs = decoder(t.nom_type, self.modele.octets(nom)).reshape(tuple(reversed(t.dims)))
                sortie[cle] = mx.array(valeurs)                  # float32
        return sortie

    def couche(self, l: int) -> dict:
        if l not in self._couches:
            self._couches[l] = _defusionner(self._charger(f"blk.{l}."), self.modele.meta)
        return self._couches[l]

    def globaux(self) -> dict:
        """Tenseurs hors couches, sauf la table n-gram et token_embd (lus ligne par ligne ailleurs)."""
        if -1 not in self._couches:
            self._couches[-1] = self._charger(
                "", lambda nom: not nom.startswith("blk.") and nom not in ("token_embd.weight", "per_layer_token_embd.weight"))
        return self._couches[-1]


# Tenseurs fusionnés de certains GGUF de qwen4exp (convertisseur récent de llama.cpp : Qwen4-35B-A3B d'Unsloth) :
# séparés au chargement en les clés que lisent nos blocs. Ordres lus dans llama.cpp (src/models/qwen4exp.cpp, pour
# comprendre seulement) et vérifiés contre lui (outils/reference_llamacpp.py) :
#   hc_{attn,ffn}_down_inject  [down (rang) | inject (4)]
#   attn_qkv_gate              [q | k | v (canaux de la convolution) | porte z]
#   ssm_beta_alpha             ORDRE_BETA_ALPHA (voir plus bas)
ORDRE_BETA_ALPHA = "beta|alpha"     # « beta|alpha » : [β (têtes v) | α (têtes v)] ; « groupes » : par tête k, [β | α]


def _defusionner(p: dict, meta) -> dict:
    """p (Poids.couche) avec les tenseurs fusionnés remplacés par leurs morceaux (voir plus haut)."""
    hc = int(meta.get(f"{meta.get('general.architecture', '')}.hyper_connection.count", 4) or 4)
    for genre in ("attn", "ffn"):
        f = p.pop(f"hc_{genre}_down_inject", None)
        if f is not None:
            p[f"hc_{genre}_down"], p[f"hc_{genre}_inject"] = f.lignes(slice(0, f.sorties - hc)), \
                f.lignes(slice(f.sorties - hc, f.sorties))
    f = p.pop("attn_qkv_gate", None)
    if f is not None:
        canaux = int(p["ssm_conv1d"].shape[0])                     # q | k | v
        p["attn_qkv"], p["attn_gate"] = f.lignes(slice(0, canaux)), f.lignes(slice(canaux, f.sorties))
    f = p.pop("ssm_beta_alpha", None)
    if f is not None:
        tv = f.sorties // 2
        if ORDRE_BETA_ALPHA == "groupes":
            tk = (int(p["ssm_conv1d"].shape[0]) - tv * 128) // 256
            par = tv // tk
            beta = [g * 2 * par + i for g in range(tk) for i in range(par)]
            p["ssm_beta"], p["ssm_alpha"] = f.lignes(beta), f.lignes([b + par for b in beta])
        elif ORDRE_BETA_ALPHA == "alpha|beta":
            p["ssm_alpha"], p["ssm_beta"] = f.lignes(slice(0, tv)), f.lignes(slice(tv, 2 * tv))
        else:
            p["ssm_beta"], p["ssm_alpha"] = f.lignes(slice(0, tv)), f.lignes(slice(tv, 2 * tv))
    return p


class Experts:
    """Experts Q2_0 d'une couche : 512 × (gate 640×2560, up 640×2560, down 2560×640), 460 800 octets chacun."""

    def __init__(self, modele: Gguf):
        self.modele = modele
        t = modele.tenseurs["blk.0.ffn_gate_exps.weight"]
        self.entree, self.largeur, self.nombre = t.dims          # 2560, 640, 512

    def octets(self, l: int, proj: str, e: int) -> memoryview:
        nom = f"blk.{l}.ffn_{proj}_exps.weight"
        t = self.modele.tenseurs[nom]
        taille = t.nb_octets // t.dims[2]
        return self.modele.octets(nom)[e * taille : (e + 1) * taille]

    def charger(self, l: int, ids: list[int]) -> dict[str, tuple[mx.array, mx.array, mx.array]]:
        """
        {"gate"|"up"|"down": (codes, échelles, biais)}, empilés dans l'ordre de `ids` :
          gate, up : codes (k, 640, 160) uint32, échelles et biais (k, 640, 40) float16
          down     : codes (k, 2560, 40) uint32, échelles et biais (k, 2560, 10) float16
        À utiliser avec mx.gather_qmm(x, codes, échelles, biais, rhs_indices=…, transpose=True, group_size=64, bits=2).
        """
        sortie = {}
        for proj, (lignes, colonnes) in (("gate", (self.largeur, self.entree)), ("up", (self.largeur, self.entree)),
                                         ("down", (self.entree, self.largeur))):
            brut = np.concatenate([np.frombuffer(self.octets(l, proj, e), dtype=np.uint8) for e in ids])
            codes, ech, biais = q2_0_affine(brut, len(ids) * lignes, colonnes)
            sortie[proj] = (codes.reshape(len(ids), lignes, -1), ech.reshape(len(ids), lignes, -1),
                            biais.reshape(len(ids), lignes, -1))
        return sortie
