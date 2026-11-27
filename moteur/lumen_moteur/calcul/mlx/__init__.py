# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
F-mlx : l'interface F (calcul/interface.py) réalisée avec MLX (docs/multiplateforme.md § 4.2, lot C1).

  LUMEN_CALCUL=mlx       sur la puce graphique d'un Mac à puce Apple : affine exact de MLX, nos noyaux Metal
                         (noyaux.py, blocs/gdn.py rendus génériques dans noyaux_gpu.py), sdpa et rope de MLX
  LUMEN_CALCUL=mlx-cpu   sur le processeur, sans aucun noyau Metal : banc d'essai sans la puce, même code que les
                         roues mlx-cpu de Linux et Windows

  calcul.py         CalculMlx (toutes les opérations de F), TenseurQ8 (cache KV q8_0)
  projections.py    PoidsMlx, AreneMlx : poids GGUF, lin, lin_id, moe, get_rows, dense
  noyaux_gpu.py     noyaux Metal propres à F-mlx (puce seulement)

qwen4exp (architectures/qwen4exp.py) ne passe pas par F : il garde son calcul interne (modele.py), inchangé.
"""
from .calcul import CalculMlx, TenseurQ8
from .projections import AreneMlx, PoidsMlx

__all__ = ["AreneMlx", "CalculMlx", "PoidsMlx", "TenseurQ8"]
