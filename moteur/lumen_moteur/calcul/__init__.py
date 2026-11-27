# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Choix du backend de calcul, c'est-à-dire de la réalisation de l'interface F (calcul/interface.py), par la variable
d'environnement LUMEN_CALCUL (docs/multiplateforme.md § 4.1 et § 4.3) :

  numpy         référence NumPy exacte et lente (calcul/numpy_ref/), oracle des tests ; partout
  mlx           F-mlx sur la puce graphique d'un Mac à puce Apple (lot C1)
  mlx-cpu       F-mlx sur le processeur (mx.cpu) : banc d'essai sans la puce, mêmes roues que mlx-cpu sous Linux et
                Windows (lot C1)
  ggml-cpu      F-ggml sur le processeur : AVX2, AVX-512 ou NEON (lots S3 et C2)
  ggml-vulkan, ggml-cuda, ggml-metal   F-ggml sur une carte graphique (lots P2, P3)
  sans valeur   mlx sur un Mac à puce Apple, ggml-cpu ailleurs (tableau du § 4.3)

  choisir() -> str            le backend demandé (LUMEN_CALCUL, sinon le choix automatique), sans rien importer
  charger(nom=None) -> F      l'instance du backend (une par processus et par nom), importée à la première demande
  disponible(nom) -> bool     module et dépendances présents, vérifié SANS les importer (importlib.util.find_spec)
  disponibles(puce=False)     les backends disponibles ; puce=False écarte ceux qui calculent sur la puce graphique
                              (règle des « créneaux » : les tests n'y vont que sur demande)
  connus() -> list[str]

Import paresseux : ce module n'importe jamais MLX ni ggml de lui-même ; seul charger("mlx"…) le fait, et seulement
quand on le demande. La partie commune du moteur (gguf, catalogue, tokeniseur, gabarit, serveur, générateur) reste
ainsi importable sur une machine sans MLX.
"""
from __future__ import annotations

import importlib
import importlib.util
import os
import platform
import threading
from dataclasses import dataclass, field

from .interface import InterfaceCalcul

VARIABLE = "LUMEN_CALCUL"


class CalculIndisponible(RuntimeError):
    """Le backend demandé n'existe pas, ou pas sur cette machine ; le message dit pourquoi, en français."""


@dataclass(frozen=True)
class Backend:
    module: str                                   # sous-module de lumen_moteur.calcul qui le réalise
    classe: str                                   # classe dérivée d'InterfaceCalcul dans ce module
    puce: str                                     # "cpu" ou "gpu"
    dependances: tuple[str, ...] = ()             # modules Python requis (cherchés sans être importés)
    options: dict = field(default_factory=dict)   # arguments nommés passés à la classe
    lot: str = ""                                 # lot de la feuille de route qui l'écrit


BACKENDS: dict[str, Backend] = {
    "numpy": Backend("numpy_ref", "CalculNumpy", "cpu", lot="S5"),
    "mlx": Backend("mlx", "CalculMlx", "gpu", ("mlx",), {"appareil": "gpu"}, "C1"),
    "mlx-cpu": Backend("mlx", "CalculMlx", "cpu", ("mlx",), {"appareil": "cpu"}, "C1"),
    "ggml-cpu": Backend("ggml", "CalculGgml", "cpu", (), {"puce": "cpu"}, "C2"),
    "ggml-vulkan": Backend("ggml", "CalculGgml", "gpu", (), {"puce": "vulkan"}, "P2"),
    "ggml-cuda": Backend("ggml", "CalculGgml", "gpu", (), {"puce": "cuda"}, "P3"),
    "ggml-metal": Backend("ggml", "CalculGgml", "gpu", (), {"puce": "metal"}, "C2"),
}

_INSTANCES: dict[str, InterfaceCalcul] = {}
_VERROU = threading.Lock()


def connus() -> list[str]:
    return list(BACKENDS)


def choisir(environ=None) -> str:
    """LUMEN_CALCUL s'il est donné (vérifié), sinon mlx sur un Mac à puce Apple et ggml-cpu ailleurs."""
    env = os.environ if environ is None else environ
    nom = env.get(VARIABLE, "").strip().lower()
    if nom:
        if nom not in BACKENDS:
            raise CalculIndisponible(f"{VARIABLE}={nom} : backend de calcul inconnu (connus : {', '.join(BACKENDS)})")
        return nom
    return "mlx" if platform.system() == "Darwin" and platform.machine() == "arm64" else "ggml-cpu"


def disponible(nom: str) -> bool:
    """Le module du backend et ses dépendances sont-ils présents ? Rien n'est importé (ni MLX, ni ggml)."""
    b = BACKENDS.get(nom)
    if b is None:
        return False
    if importlib.util.find_spec(f"{__name__}.{b.module}") is None:
        return False
    return all(importlib.util.find_spec(d) is not None for d in b.dependances)


def disponibles(puce: bool = False) -> list[str]:
    """Backends disponibles sur cette machine ; puce=False : seulement ceux qui calculent sur le processeur."""
    return [n for n, b in BACKENDS.items() if (puce or b.puce == "cpu") and disponible(n)]


def charger(nom: str | None = None) -> InterfaceCalcul:
    """L'instance du backend `nom` (choisir() si None), créée à la première demande puis gardée."""
    nom = choisir() if nom is None else nom
    if nom not in BACKENDS:
        raise CalculIndisponible(f"backend de calcul « {nom} » inconnu (connus : {', '.join(BACKENDS)})")
    with _VERROU:
        F = _INSTANCES.get(nom)
        if F is not None:
            return F
        b = BACKENDS[nom]
        chemin = f"{__name__}.{b.module}"
        if importlib.util.find_spec(chemin) is None:
            raise CalculIndisponible(f"backend de calcul « {nom} » pas encore écrit (lot {b.lot})")
        manquantes = [d for d in b.dependances if importlib.util.find_spec(d) is None]
        if manquantes:
            raise CalculIndisponible(f"backend de calcul « {nom} » indisponible : module {', '.join(manquantes)} "
                                     f"absent de cette machine")
        try:
            classe = getattr(importlib.import_module(chemin), b.classe)
        except (ImportError, AttributeError) as e:      # module en cours d'écriture, ou dépendance qui refuse de s'importer
            raise CalculIndisponible(f"backend de calcul « {nom} » incomplet ou illisible ici ({e})") from e
        F = classe(**b.options)
        F.nom, F.puce = nom, b.puce
        _INSTANCES[nom] = F
        return F


__all__ = ["BACKENDS", "Backend", "CalculIndisponible", "InterfaceCalcul", "VARIABLE", "charger", "choisir", "connus",
           "disponible", "disponibles"]
