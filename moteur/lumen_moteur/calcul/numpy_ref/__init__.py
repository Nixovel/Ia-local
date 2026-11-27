# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Backend de référence de l'interface F, en NumPy pur (LUMEN_CALCUL=numpy) : lent mais exact, oracle des autres
backends dans tests/test_parite.py. Détails dans calcul.py.
"""
from .calcul import AreneNumpy, CalculNumpy, PoidsNumpy

__all__ = ["AreneNumpy", "CalculNumpy", "PoidsNumpy"]
