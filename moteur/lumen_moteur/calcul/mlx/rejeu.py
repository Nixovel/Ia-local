# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
F-mlx : fonctions rejouées (F.rejouable, contrat de calcul/interface.py), par mx.compile, sur la puce.

Un jeton de génération est une suite de ~400 lancements (11 à 19 par couche). Écrite par Python à chaque jeton, elle
coûtait 1,5 à 1,8 ms de graphe (créneau puce du 27/11/2026, Qwen2.5-Coder 7B et Qwen3 0,6B), pendant lesquelles la
puce attendait. Ici, l'étape `_etape` des architectures (caches de capacité fixe, positions en tenseurs, rien de lu sur
l'hôte) est tracée UNE fois par signature, puis rejouée par MLX sans réexécuter le Python : le graphe d'un jeton vient
en quelques dizaines de microsecondes.

  Signature     flux MLX du fil appelant (une trace garde son flux, et chaque fil a le sien : le serveur sert
                chaque requête dans un fil neuf), structure des arguments (listes, tuples, dictionnaires), valeurs des
                arguments qui ne sont pas des tenseurs, et forme et type de chaque tenseur. Une signature neuve
                (capacité des caches agrandie, nouveau fil) se trace une fois ; on en garde MAX_SIGNATURES.
  Tenseurs      les mx.array passent tels quels ; un TenseurQ8 (cache q8_0) passe par ses deux tableaux (codes,
                échelles), son début et sa forme entrant dans la signature.
  Écritures     set_rows dans un cache argument : MLX l'écrit sur place (le tableau d'origine n'a plus d'autre
                propriétaire une fois l'état mis à jour par l'architecture), le rejeu ne copie donc pas les caches
                (mesuré : même temps pour 59 Mo et 1,9 Go de caches).
  Pendant la trace  F.en_rejeu est vrai : les opérations qui lisaient une valeur sur l'hôte prennent leur chemin tout
                puce (get_rows d'un Poids : lignes déquantifiées sur la puce ; RoPE : angles calculés sur la puce ;
                attention : nombre de clés tiré de pos_q). Une opération qui ne sait pas le faire lève NonRejouable :
                la fonction est alors appelée telle quelle, à chaque fois (rien n'est faux, seulement plus lent).
"""
from __future__ import annotations

import sys
from collections import OrderedDict

import mlx.core as mx

MAX_SIGNATURES = 4
EN_TRACE = [0]                 # > 0 pendant une trace (projections._preparer n'y calcule rien : mx.eval y est interdit)


class NonRejouable(RuntimeError):
    """Une opération de F ne sait pas se tracer (lecture sur l'hôte d'une valeur qui change) : pas de rejeu."""


def _aplatir(x, tableaux: list, classe_q8) -> object:
    """Structure de x (signature, hachable) ; ses tableaux MLX sont ajoutés à `tableaux` dans l'ordre."""
    if isinstance(x, mx.array):
        tableaux.append(x)
        return ("T", x.dtype, tuple(x.shape))
    if classe_q8 is not None and isinstance(x, classe_q8):
        tableaux.append(x.q)
        tableaux.append(x.d)
        return ("Q8", x.debut, x.forme, tuple(x.q.shape), tuple(x.d.shape))
    if isinstance(x, (list, tuple)):
        return (type(x).__name__, tuple(_aplatir(v, tableaux, classe_q8) for v in x))
    if isinstance(x, dict):
        return ("dict", tuple((k, _aplatir(v, tableaux, classe_q8)) for k, v in x.items()))
    if x is None or isinstance(x, (bool, int, float, str, bytes)):
        return ("V", type(x).__name__, x)
    return ("O", id(x))                                     # Poids, objet : par identité (il ne change pas)


def _reconstruire(structure, tableaux: list, pos: list, objets: dict, classe_q8):
    sorte = structure[0]
    if sorte == "T":
        t = tableaux[pos[0]]
        pos[0] += 1
        return t
    if sorte == "Q8":
        q, d = tableaux[pos[0]], tableaux[pos[0] + 1]
        pos[0] += 2
        return classe_q8(q, d, structure[1], structure[2])
    if sorte in ("list", "tuple"):
        vals = [_reconstruire(s, tableaux, pos, objets, classe_q8) for s in structure[1]]
        return vals if sorte == "list" else tuple(vals)
    if sorte == "dict":
        return {k: _reconstruire(s, tableaux, pos, objets, classe_q8) for k, s in structure[1]}
    if sorte == "V":
        return structure[2]
    return objets[structure[1]]


def _objets(x, objets: dict, classe_q8) -> None:
    """Les objets passés par identité (Poids…) : id → objet, pour reconstruire les arguments pendant la trace."""
    if isinstance(x, mx.array) or (classe_q8 is not None and isinstance(x, classe_q8)):
        return
    if isinstance(x, (list, tuple)):
        for v in x:
            _objets(v, objets, classe_q8)
    elif isinstance(x, dict):
        for v in x.values():
            _objets(v, objets, classe_q8)
    elif not (x is None or isinstance(x, (bool, int, float, str, bytes))):
        objets[id(x)] = x


class Rejeu:
    """Appelable rendu par CalculMlx.rejouable (voir l'en-tête du module)."""

    def __init__(self, F, fonction, classe_q8=None):
        self.F, self.fonction, self.classe_q8 = F, fonction, classe_q8
        self._signatures: OrderedDict = OrderedDict()         # signature → [fonction compilée, structure de sortie]
        self.actif = True
        self.traces = 0                                        # nombre de traces faites (tests, mesures)
        self.raison = ""                                       # pourquoi le rejeu a été abandonné

    def __call__(self, *args):
        if not self.actif:
            return self.fonction(*args)
        tableaux: list = []
        structure = _aplatir(args, tableaux, self.classe_q8)
        # Le flux MLX fait partie de la signature : chaque fil a le sien (le serveur sert chaque requête dans un fil
        # neuf), et une trace garde le flux du fil qui l'a faite (« There is no Stream(gpu, n) in current thread »).
        signature = (str(mx.default_stream(self.F.appareil)), structure)
        entree = self._signatures.get(signature)
        if entree is None:
            objets: dict = {}
            _objets(args, objets, self.classe_q8)
            entree = [None, None]

            def tracee(*ts):
                args2 = _reconstruire(structure, list(ts), [0], objets, self.classe_q8)
                self.F.en_rejeu += 1
                EN_TRACE[0] += 1
                self.traces += 1
                try:
                    sortie = self.fonction(*args2)
                finally:
                    self.F.en_rejeu -= 1
                    EN_TRACE[0] -= 1
                plats: list = []
                entree[1] = _aplatir(sortie, plats, self.classe_q8)
                return plats

            entree[0] = mx.compile(tracee)
            self._signatures[signature] = entree
            while len(self._signatures) > MAX_SIGNATURES:
                self._signatures.popitem(last=False)
        else:
            self._signatures.move_to_end(signature)
        neuve = entree[1] is None
        try:
            with mx.stream(self.F.appareil):
                sorties = entree[0](*tableaux)
        except Exception as e:                                 # noqa: BLE001
            if not neuve and not isinstance(e, NonRejouable):
                raise                                          # erreur d'un rejeu déjà tracé : une vraie erreur
            # La trace a échoué (opération qui lit l'hôte, ou que MLX ne sait pas tracer) : appels ordinaires, pour
            # toujours ; le résultat reste juste, seulement moins rapide.
            self.actif, self.raison = False, f"{type(e).__name__} : {e}"
            self._signatures.clear()
            print(f"rejeu abandonné ({self.raison}) : passe ordinaire pour chaque jeton", file=sys.stderr, flush=True)
            return self.fonction(*args)
        return _reconstruire(entree[1], list(sorties), [0], {}, self.classe_q8)

    def liberer(self) -> None:
        self._signatures.clear()


__all__ = ["MAX_SIGNATURES", "NonRejouable", "Rejeu"]
