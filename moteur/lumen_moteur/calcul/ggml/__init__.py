# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
F-ggml : réalisation de l'interface F (calcul/interface.py) sur ggml (docs/multiplateforme.md § 4 ; lots S3 et C2).

  _lib.py     liaisons ctypes vers la copie figée de moteur/ggml (lot S3, générées par outils/liaisons_ggml.py)
  graphe.py   moteur de graphes : nœuds paresseux, Stockage (mmap direct des poids, réserve de blocs),
              ordonnanceur multi-puces (ggml_backend_sched), fil de calcul, graphes rejoués (Rejouable)
  calcul.py   CalculGgml : les opérations de F, vérifiées avant ggml (ses assertions arrêteraient le processus)
  banc.py     MicroBancGgml : le micro-banc du premier lancement (placement.MicroBanc)

Rien n'est importé de ggml avant la première instance : calcul.disponible("ggml-cpu") ne charge pas la bibliothèque,
et CalculGgml lève CalculIndisponible (message en français) si ggml n'est pas compilé pour cette machine, ou pour une
carte graphique (lots P2 et P3).
"""
from __future__ import annotations


def __getattr__(nom):
    if nom in ("CalculGgml", "PoidsGgml", "AreneGgml"):
        from . import calcul
        return getattr(calcul, nom)
    if nom == "MicroBancGgml":
        from .banc import MicroBancGgml
        return MicroBancGgml
    raise AttributeError(nom)


__all__ = ["AreneGgml", "CalculGgml", "MicroBancGgml", "PoidsGgml"]
