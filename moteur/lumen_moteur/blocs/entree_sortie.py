# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Entrée et sortie du modèle : spécification dans docs/blocs.md §2.1, §3.4 et §5.2.

  plongements(modele, ids) -> (T, 2560) float32
      Lignes de token_embd (Q3_K, 1100 octets par jeton) décodées à la demande : seules les lignes demandées sont
      lues dans le fichier projeté en mémoire, jamais le tenseur entier (635 Mo). Pas de facteur √D, pas de BOS.
  tete(R, g) -> logits (T, 248320) float32
      Mixeur final output_hc_* (hc_mix sans inject : passage de 4 flux à 1, qui tient lieu de norme finale), puis
      la tête « output » (Q5_K, non liée à token_embd, sans biais ni plafonnement). g = Poids(modele).globaux().
"""
from __future__ import annotations

import mlx.core as mx
import numpy as np

from ..gguf import Gguf
from ..quants import decoder
from .hyper import hc_mix_rapide

PLONGEMENTS = "token_embd.weight"


def plongements(modele: Gguf, ids: list[int]) -> mx.array:
    """ids : T identifiants de jetons → (T, 2560) float32, bit à bit identiques au décodage complet de token_embd."""
    t = modele.tenseurs[PLONGEMENTS]
    largeur, vocab = t.dims                                # 2560, 248320
    par_ligne = t.nb_octets // vocab                       # 1100 octets = 10 blocs Q3_K
    ids_np = np.asarray(ids, dtype=np.int64).reshape(-1)
    if ids_np.size and (ids_np.min() < 0 or ids_np.max() >= vocab):
        raise ValueError(f"identifiant de jeton hors du vocabulaire (0 à {vocab - 1})")
    # Vue sans copie sur le fichier projeté ; l'indexation ne copie (et ne lit sur le disque) que les T lignes.
    table = np.frombuffer(modele.octets(PLONGEMENTS), dtype=np.uint8).reshape(vocab, par_ligne)
    lignes = table[ids_np]
    del table                                              # ne pas garder de vue sur la projection
    return mx.array(decoder(t.nom_type, lignes).reshape(ids_np.size, largeur))


def tete(R: mx.array, g: dict) -> mx.array:
    """R : (T, 4, 2560) résidu final (après la couche 47) → logits (T, 248320) float32."""
    x, _ = hc_mix_rapide(R, g["output_hc_norm"], g["output_hc_down"], g["output_hc_up"])
    return g["output"](x).astype(mx.float32)
