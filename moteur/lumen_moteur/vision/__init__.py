# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Encodeurs d'images du moteur (lots V1 à V3 de docs/multiplateforme.md, § 4.1 et § 11) : prétraitement en NumPy, puis
encodeur écrit contre l'interface de calcul F (calcul/interface.py), un module par famille.

  commun.py     décodage d'une image (data URL, base64, PNG à nous ; JPEG et WebP par Pillow ou sips) et
                redimensionnement, sans backend de calcul
  qwen35.py     projecteur « qwen3vl_merger » de Qwen3.8 27B et 9B (lot V1), et de Qwen3.8-Flash-Next (qwen4exp,
                lot V1 bis : le même ViT, projeté sur 2 560 ; sur un Mac, calculé par F-mlx à côté du modèle de texte
                qui, lui, calcule sans F)

  ouvrir(architecture, chemin, F, **reglages)   le projecteur du fichier mmproj `chemin` pour un modèle de texte
                d'architecture `architecture` (general.architecture) ; ModeleNonPrisEnCharge si cette famille n'a pas
                encore d'encodeur (gemma4 : lot V2, inkling2_loop : lot V3) ou si le fichier ne convient pas.
                Contrat commun d'un projecteur (serveur.py) : pretraiter(source) (NumPy seulement, erreurs d'image en
                commun.ErreurImage), encoder(source ou ImagePrete) (calcul par F), brancher(arch), placer(ids,
                images, meta) → (ids, images placées), chemin, fermer().

Rien n'est importé d'avance : ouvrir un modèle de texte n'importe pas ce paquet.
"""
from __future__ import annotations

import importlib

# general.architecture du modèle de texte → module de son encodeur (agent/moteurs.ts, architecturesImages, lit ces clés :
# une sur une ligne, entre guillemets, suivie de « : »)
MODULES = {"qwen35": "qwen35", "qwen4exp": "qwen35"}


def ouvrir(architecture: str, chemin, F, **reglages):
    from ..catalogue import ModeleNonPrisEnCharge

    module = MODULES.get(str(architecture))
    if module is None:
        raise ModeleNonPrisEnCharge(f"images : pas encore d'encodeur pour l'architecture « {architecture} » (lots V2 "
                                    f"et V3 de docs/multiplateforme.md)")
    return importlib.import_module(f"{__name__}.{module}").ouvrir(chemin, F, **reglages)


__all__ = ["MODULES", "ouvrir"]
