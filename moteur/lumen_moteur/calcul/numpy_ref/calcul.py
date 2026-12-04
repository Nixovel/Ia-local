# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
F-numpy : réalisation de RÉFÉRENCE de l'interface F (calcul/interface.py), en NumPy pur.

Lente mais exacte : chaque opération calcule en float64 et rend du float32 ; les poids GGUF sont décodés par
quants.decoder (bit à bit identique à ggml). Elle sert d'oracle aux autres backends (tests/test_parite.py) et ne touche
ni MLX ni la puce graphique. Elle n'est pas faite pour un vrai modèle : les poids décodés sont gardés en float32.

Stricte exprès : elle refuse ce que ggml refuserait (reshape d'une vue non contiguë, diffusion qui agrandirait a,
fenêtre glissante sans masque causal, rope vision avec D ≠ 2·dims…), pour qu'une architecture qui passe sur numpy_ref
passe aussi sur F-ggml.

Tenseurs : np.ndarray float32, float16 ou int32. Deux types n'existent pas dans NumPy et sont des sous-classes de
float32, que les opérations de forme gardent et que les opérations de calcul lisent comme du float32 :
  _CacheQ8  cache KV « q8_0 » : chaque bloc de 32 valeurs est représentable en Q8_0 (set_rows quantifie à
            l'écriture, la lecture rend les valeurs décodées) ;
  _Bf16     « bf16 » : valeurs arrondies au bf16 (convertir, entree).
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from ...quants import DECODEURS, decoder
from ..interface import (ACTIVATIONS_MOE, APPARIEMENTS_GDN, EMPLACEMENTS, MODES_ROPE, Arene, InterfaceCalcul, Poids,
                         octets_attendus)

f64, f32 = np.float64, np.float32
_NP = {"f32": np.float32, "f16": np.float16, "i32": np.int32}
_ERF = np.vectorize(math.erf, otypes=[np.float64])
_RACINE_2_PI = math.sqrt(2.0 / math.pi)


class _CacheQ8(np.ndarray):
    """Cache KV au format Q8_0 : valeurs float32 déjà quantifiées-décodées (voir set_rows)."""


class _Bf16(np.ndarray):
    """Tenseur bf16 : valeurs float32 arrondies au bf16."""


def _comme(resultat: np.ndarray, modele) -> np.ndarray:
    """Le résultat d'une opération de forme garde le type (sous-classe) de son entrée."""
    return resultat.view(type(modele)) if isinstance(modele, (_CacheQ8, _Bf16)) else resultat


class PoidsNumpy(Poids):
    """Octets bruts d'un tenseur GGUF (vue np.uint8, sans copie) ; valeurs décodées à la demande par quants.decoder.
    garder=True : les valeurs décodées sont gardées (poids du fichier) ; False : relues à chaque fois (arène, dont les
    octets changent)."""

    def __init__(self, brut: np.ndarray, nom_type: str, forme: Sequence[int], nom: str = "", garder: bool = True):
        super().__init__(nom_type, forme, nom)
        self.brut, self.garder = brut, garder
        self._valeurs: np.ndarray | None = None

    def valeurs(self) -> np.ndarray:
        """Toutes les valeurs, float32 de forme self.forme."""
        if self._valeurs is not None:
            return self._valeurs
        v = decoder(self.nom_type, self.brut).reshape(self.forme)
        if self.garder:
            self._valeurs = v
        return v

    def lignes(self, ids: np.ndarray) -> np.ndarray:
        """Lignes ids du tenseur vu comme (Π forme[:-1], forme[-1]), décodées seules → (n, largeur) float32."""
        n_lignes = int(np.prod(self.forme[:-1]))
        table = self.brut.reshape(n_lignes, -1)
        return decoder(self.nom_type, np.ascontiguousarray(table[ids])).reshape(len(ids), self.forme[-1])

    def tranche(self, e: int) -> np.ndarray:
        """Indice e du premier axe (un expert), décodé seul → float32 de forme self.forme[1:]."""
        if self._valeurs is not None:
            return self._valeurs[e]
        par = self.brut.size // self.forme[0]
        return decoder(self.nom_type, self.brut[e * par : (e + 1) * par]).reshape(self.forme[1:])


class AreneNumpy(Arene):
    def __init__(self, octets: int, ou: str):
        super().__init__(octets, ou)
        self.tab = np.zeros(int(octets), dtype=np.uint8)


# ---------------------------------------------------------------------------------------------------------------
# Outils

def _v(x) -> np.ndarray:
    """Valeurs en float64 (sans la sous-classe _CacheQ8)."""
    if isinstance(x, Poids):
        raise TypeError(f"{x!r} est un Poids : passer par F.dense ou une opération qui lit les poids (lin, get_rows…)")
    return np.asarray(x, dtype=f64)


def _sortie(a) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=f32)


def _entiers(x, nom: str) -> np.ndarray:
    a = np.asarray(x)
    if a.dtype.kind not in "iu":
        raise TypeError(f"{nom} : indices entiers (i32) attendus, reçu {a.dtype}")
    return a.astype(np.int64)


def _axe(axe: int, ndim: int) -> int:
    if not -ndim <= axe < ndim:
        raise ValueError(f"axe {axe} hors des {ndim} axes")
    return axe % ndim


def _vers_bf16(a: np.ndarray) -> np.ndarray:
    """float32 → valeurs bf16 (arrondi au plus proche, égalité au pair), gardées en float32."""
    u = np.ascontiguousarray(a, dtype=f32).view(np.uint32)
    arrondi = (u + np.uint32(0x7FFF) + ((u >> 16) & np.uint32(1))) & np.uint32(0xFFFF0000)
    return np.where(np.isnan(a), a, arrondi.view(f32)).astype(f32)


def _q8_0(valeurs: np.ndarray) -> np.ndarray:
    """Quantification Q8_0 de ggml (quantize_row_q8_0_ref) par blocs de 32 du dernier axe, puis décodage : float32."""
    x = np.asarray(valeurs, dtype=f32)
    if x.shape[-1] % 32:
        raise ValueError(f"q8_0 : largeur {x.shape[-1]} non multiple de 32")
    b = x.reshape(-1, 32)
    d = (np.abs(b).max(axis=1) / f32(127)).astype(f32)
    inv = np.where(d != 0, f32(1) / np.where(d != 0, d, f32(1)), f32(0)).astype(f32)
    u = (b * inv[:, None]).astype(f32)
    q = np.sign(u) * np.floor(np.abs(u) + f32(0.5))                       # roundf : moitié loin de zéro
    dh = d.astype(np.float16).astype(f32)
    return (q.astype(f32) * dh[:, None]).astype(f32).reshape(x.shape)


def _activation(nom: str, z: np.ndarray) -> np.ndarray:
    if nom == "silu":
        return z * _sigmoide(z)
    if nom == "gelu":
        return 0.5 * z * (1.0 + np.tanh(_RACINE_2_PI * (z + 0.044715 * z ** 3)))
    if nom == "gelu_erf":
        return 0.5 * z * (1.0 + _ERF(z / math.sqrt(2.0)))
    raise ValueError(f"activation {nom!r} inconnue ({', '.join(ACTIVATIONS_MOE)})")


def _sigmoide(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * z))                                 # stable pour |z| grand


# ---------------------------------------------------------------------------------------------------------------

class CalculNumpy(InterfaceCalcul):
    """Interface F en NumPy : la référence. Toutes les opérations sont décrites dans calcul/interface.py."""

    nom = "numpy"
    puce = "cpu"
    exact = True

    # ---------- données

    def entree(self, a, type=None):
        a = np.asarray(a)
        if type is None:
            type = "f16" if a.dtype == np.float16 else "i32" if a.dtype.kind in "iub" else "f32"
        if type == "i32" and a.dtype.kind in "iub" and a.size:
            if a.min() < -(1 << 31) or a.max() >= 1 << 31:
                raise ValueError("entree : entiers hors de l'intervalle de l'int32")
        return self._convertir(a, type)

    def _convertir(self, a: np.ndarray, type: str) -> np.ndarray:
        if type == "bf16":
            with np.errstate(over="ignore"):
                return _vers_bf16(np.asarray(a, dtype=f32)).view(_Bf16)
        if type not in _NP:
            raise ValueError(f"type {type!r} inconnu (f32, f16, bf16, i32)")
        a = np.asarray(a)
        if type == "i32" and a.dtype.kind == "f":
            a = np.trunc(a)
        with np.errstate(over="ignore"):                      # f16 : au-delà de 65504, ±inf (IEEE)
            return np.array(a, dtype=_NP[type], order="C", copy=True)

    def zeros(self, forme, type="f32"):
        if type == "bf16":
            return np.zeros(tuple(forme), dtype=f32).view(_Bf16)
        if type not in _NP:
            raise ValueError(f"zeros : type {type!r} non pris en charge (cache q8_0 : cache_kv)")
        return np.zeros(tuple(forme), dtype=_NP[type])

    def vers_numpy(self, x):
        if isinstance(x, Poids):
            raise TypeError("vers_numpy : un Poids se lit par F.dense")
        return np.array(x, copy=True)

    def forme(self, x):
        return x.forme if isinstance(x, Poids) else tuple(np.shape(x))

    def type_de(self, x):
        if isinstance(x, Poids):
            return x.nom_type
        if isinstance(x, _CacheQ8):
            return "q8_0"
        if isinstance(x, _Bf16):
            return "bf16"
        for nom, dt in _NP.items():
            if x.dtype == dt:
                return nom
        raise TypeError(f"type NumPy {x.dtype} hors de l'interface F")

    def convertir(self, x, type):
        return self._convertir(np.asarray(x), type)

    def copier(self, x):
        return np.array(x, copy=True, subok=True)

    # ---------- poids

    def poids_octets(self, octets, nom_type, forme, *, nom="", ou=None):
        if ou is not None and ou not in EMPLACEMENTS:
            raise ValueError(f"emplacement {ou!r} inconnu ({', '.join(EMPLACEMENTS)})")
        if nom_type not in DECODEURS:
            raise ValueError(f"format {nom_type} : pas de décodeur dans quants.py")
        brut = octets.reshape(-1).view(np.uint8) if isinstance(octets, np.ndarray) else np.frombuffer(octets, np.uint8)
        attendu = octets_attendus(nom_type, forme)
        if brut.size != attendu:
            raise ValueError(f"{nom or nom_type} : {brut.size} octets pour la forme {tuple(forme)}, {attendu} attendus")
        return PoidsNumpy(brut, nom_type, forme, nom)

    def dense(self, p):
        if isinstance(p, PoidsNumpy):
            return np.array(p.valeurs(), dtype=f32, copy=True)
        return _sortie(_v(p))

    # ---------- produits

    @staticmethod
    def _matrice(w) -> np.ndarray:
        W = w.valeurs() if isinstance(w, PoidsNumpy) else _v(w)
        return np.asarray(W, dtype=f64)

    def lin(self, x, w, biais=None):
        X, W = _v(x), self._matrice(w)
        if W.ndim != 2 or X.shape[-1] != W.shape[1]:
            raise ValueError(f"lin : x {X.shape} et W {W.shape} (sorties, entrées) incompatibles")
        Y = X @ W.T
        if biais is not None:
            B = _v(biais)
            if B.shape != (W.shape[0],):
                raise ValueError(f"lin : biais {B.shape}, attendu ({W.shape[0]},)")
            # Produit arrondi en float32 AVANT le biais, comme ggml (mul_mat puis add) et les GEMV de F-mlx : lin(x, w,
            # b) = add(lin(x, w), b) au bit près. qwen35 passe la somme résiduelle en biais pour un jeton seul et
            # l'ajoute à part sinon : la vérification d'un brouillon MTP (lot M1) doit retrouver le même état.
            Y = Y.astype(f32).astype(f64) + B
        return _sortie(Y)

    def lin_id(self, x, w, ids):
        X, I = _v(x), _entiers(ids, "lin_id")
        forme_w = self.forme(w)
        if X.ndim != 3 or I.ndim != 2 or len(forme_w) != 3 or X.shape[0] != I.shape[0]:
            raise ValueError(f"lin_id : x {X.shape}, w {forme_w}, ids {I.shape} incompatibles")
        T, n, entrees = X.shape
        k = I.shape[1]
        E, sorties, entrees_w = forme_w
        if n not in (1, k) or entrees != entrees_w:
            raise ValueError(f"lin_id : x {X.shape} pour w {forme_w} et {k} choix par ligne")
        if I.size and (I.min() < 0 or I.max() >= E):
            raise ValueError(f"lin_id : identifiant hors de [0, {E})")
        Y = np.zeros((T, k, sorties))
        for e in np.unique(I):
            W = (w.tranche(int(e)) if isinstance(w, PoidsNumpy) else _v(w)[e]).astype(f64)
            t, r = np.nonzero(I == e)
            Y[t, r] = X[t, r if n == k else 0] @ W.T
        return _sortie(Y)

    def matmul(self, a, b, transposer_b=False):
        A, B = _v(a), _v(b)
        if transposer_b:
            B = np.swapaxes(B, -1, -2)
        if A.ndim < 2 or B.ndim < 2 or A.shape[-1] != B.shape[-2]:
            raise ValueError(f"matmul : {A.shape} et {B.shape} incompatibles")
        return _sortie(A @ B)

    # ---------- élément par élément

    @staticmethod
    def _deux(a, b):
        A = _v(a)
        if isinstance(b, (int, float)) and not isinstance(b, bool):
            return A, float(b)
        B = _v(b)
        try:
            forme = np.broadcast_shapes(A.shape, B.shape)
        except ValueError:
            raise ValueError(f"formes {A.shape} et {B.shape} incompatibles") from None
        if forme != A.shape:
            raise ValueError(f"b {B.shape} ne se diffuse pas vers a {A.shape} sans l'agrandir (règle de ggml)")
        return A, B

    def add(self, a, b):
        A, B = self._deux(a, b)
        return _sortie(A + B)

    def sub(self, a, b):
        A, B = self._deux(a, b)
        return _sortie(A - B)

    def mul(self, a, b):
        A, B = self._deux(a, b)
        return _sortie(A * B)

    def div(self, a, b):
        A, B = self._deux(a, b)
        with np.errstate(divide="ignore", invalid="ignore"):
            return _sortie(A / B)

    def scale(self, x, s):
        return _sortie(_v(x) * float(s))

    def sqrt(self, x):
        with np.errstate(invalid="ignore"):
            return _sortie(np.sqrt(_v(x)))

    def exp(self, x):
        with np.errstate(over="ignore"):
            return _sortie(np.exp(_v(x)))

    def tanh(self, x):
        return _sortie(np.tanh(_v(x)))

    def sigmoid(self, x):
        return _sortie(_sigmoide(_v(x)))

    def softplus(self, x):
        return _sortie(np.logaddexp(0.0, _v(x)))

    def silu(self, x):
        return _sortie(_activation("silu", _v(x)))

    def gelu(self, x, approx="tanh"):
        if approx not in ("tanh", "erf"):
            raise ValueError(f"gelu : approx {approx!r} inconnue (tanh, erf)")
        return _sortie(_activation("gelu" if approx == "tanh" else "gelu_erf", _v(x)))

    def relu(self, x):
        return _sortie(np.maximum(_v(x), 0.0))

    def swiglu(self, porte, haut):
        P, H = _v(porte), _v(haut)
        if P.shape != H.shape:
            raise ValueError(f"swiglu : formes {P.shape} et {H.shape} différentes")
        return _sortie(_activation("silu", P) * H)

    def geglu(self, porte, haut, approx="tanh"):
        P, H = _v(porte), _v(haut)
        if P.shape != H.shape:
            raise ValueError(f"geglu : formes {P.shape} et {H.shape} différentes")
        return _sortie(_activation("gelu" if approx == "tanh" else "gelu_erf", P) * H)

    # ---------- réductions

    def sum(self, x, axe=-1):
        X = _v(x)
        return _sortie(X.sum(axis=_axe(axe, X.ndim)))

    def mean(self, x, axe=-1):
        X = _v(x)
        return _sortie(X.mean(axis=_axe(axe, X.ndim)))

    def max(self, x, axe=-1):
        X = _v(x)
        return _sortie(X.max(axis=_axe(axe, X.ndim)))

    def softmax(self, x, axe=-1):
        X = _v(x)
        axe = _axe(axe, X.ndim)
        m = X.max(axis=axe, keepdims=True)
        with np.errstate(invalid="ignore"):
            e = np.exp(X - m)
            return _sortie(e / e.sum(axis=axe, keepdims=True))

    # ---------- normes

    def _gain(self, Y, poids, plus_un=False):
        if poids is None:
            return Y
        A, W = self._deux(Y, poids)
        return A * (1.0 + W if plus_un else W)

    def rms_norm(self, x, poids=None, *, eps=1e-6, plus_un=False):
        X = _v(x)
        Y = X / np.sqrt((X * X).mean(axis=-1, keepdims=True) + eps)
        return _sortie(self._gain(Y, poids, plus_un))

    def layer_norm(self, x, poids=None, biais=None, *, eps=1e-5):
        X = _v(x)
        c = X - X.mean(axis=-1, keepdims=True)
        Y = self._gain(c / np.sqrt((c * c).mean(axis=-1, keepdims=True) + eps), poids)
        if biais is not None:
            Y, B = self._deux(Y, biais)
            Y = Y + B
        return _sortie(Y)

    def l2_norm(self, x, *, eps=1e-6, eps_dans_racine=True):
        X = _v(x)
        s = (X * X).sum(axis=-1, keepdims=True)
        return _sortie(X / (np.sqrt(s + eps) if eps_dans_racine else np.maximum(np.sqrt(s), eps)))

    # ---------- forme

    def reshape(self, x, forme):
        if not x.flags.c_contiguous:
            raise ValueError("reshape : tenseur non contigu (passer par contigu d'abord, comme pour ggml_reshape)")
        return x.reshape(tuple(forme))

    def permute(self, x, axes):
        axes = tuple(int(a) for a in axes)
        if sorted(a % x.ndim for a in axes) != list(range(x.ndim)) or len(axes) != x.ndim:
            raise ValueError(f"permute : {axes} n'est pas une permutation des {x.ndim} axes")
        return np.transpose(x, axes)

    def vue(self, x, axe, debut, fin):
        axe = _axe(axe, x.ndim)
        if not 0 <= debut <= fin <= x.shape[axe]:
            raise ValueError(f"vue : [{debut}, {fin}) hors de l'axe {axe} de taille {x.shape[axe]}")
        return x[(slice(None),) * axe + (slice(debut, fin),)]

    def concat(self, tenseurs, axe=0):
        tenseurs = list(tenseurs)
        types = {self.type_de(t) for t in tenseurs}
        if len(types) != 1 or "q8_0" in types:
            raise ValueError(f"concat : types {sorted(types)} (un seul type, hors q8_0)")
        return _comme(np.ascontiguousarray(np.concatenate([np.asarray(t) for t in tenseurs], axis=axe)), tenseurs[0])

    def repeat(self, x, n, axe, *, entrelace=False):
        axe = _axe(axe, x.ndim)
        if entrelace:
            return _comme(np.ascontiguousarray(np.repeat(np.asarray(x), n, axis=axe)), x)
        fois = [1] * x.ndim
        fois[axe] = n
        return _comme(np.ascontiguousarray(np.tile(np.asarray(x), fois)), x)

    def contigu(self, x):
        return np.array(x, order="C", copy=True, subok=True)

    # ---------- indexation

    def get_rows(self, table, ids):
        I = _entiers(ids, "get_rows").reshape(-1)
        if isinstance(table, Poids):
            if len(table.forme) != 2:
                raise ValueError(f"get_rows : table {table.forme}, 2 dimensions attendues")
            if I.size and (I.min() < 0 or I.max() >= table.forme[0]):
                raise ValueError(f"get_rows : identifiant hors de [0, {table.forme[0]})")
            return _sortie(table.lignes(I))
        T = _v(table)
        if T.ndim < 2 or (I.size and (I.min() < 0 or I.max() >= T.shape[-2])):
            raise ValueError(f"get_rows : table {T.shape} ou identifiants hors limites")
        return _sortie(np.take(T, I, axis=-2))

    def set_rows(self, dest, ids, valeurs):
        I = _entiers(ids, "set_rows").reshape(-1)
        V = _v(valeurs)
        attendu = dest.shape[:-2] + (I.size, dest.shape[-1])
        if V.shape != attendu:
            raise ValueError(f"set_rows : valeurs {V.shape}, attendu {attendu}")
        if I.size and (I.min() < 0 or I.max() >= dest.shape[-2] or np.unique(I).size != I.size):
            raise ValueError("set_rows : identifiants hors limites ou répétés")
        if isinstance(dest, _CacheQ8):
            V = _q8_0(V)
        dest[..., I, :] = V.astype(f32).astype(dest.dtype)
        return dest

    def top_k(self, x, k):
        X = _v(x)
        if not 0 < k <= X.shape[-1]:
            raise ValueError(f"top_k : k = {k} pour {X.shape[-1]} valeurs")
        return np.ascontiguousarray(np.argsort(-X, axis=-1, kind="stable")[..., :k].astype(np.int32))

    def argmax(self, x):
        return np.ascontiguousarray(np.argmax(_v(x), axis=-1).astype(np.int32))

    def gather(self, x, ids):
        X, I = _v(x), _entiers(ids, "gather")
        if I.size and (I.min() < 0 or I.max() >= X.shape[-1]):
            raise ValueError(f"gather : identifiant hors de [0, {X.shape[-1]})")
        return _sortie(np.take_along_axis(X, I, axis=-1))

    # ---------- positions

    def rope(self, x, pos, *, dims, mode="normal", base=10000.0, echelle=1.0, sections=None, facteurs=None):
        if mode not in MODES_ROPE:
            raise ValueError(f"rope : mode {mode!r} inconnu ({', '.join(MODES_ROPE)})")
        X = _v(x)
        if X.ndim != 3:
            raise ValueError(f"rope : x {X.shape}, attendu (T, têtes, D)")
        T, _, D = X.shape
        if dims <= 0 or dims % 2:
            raise ValueError(f"rope : dims = {dims} (pair et positif)")
        P = _entiers(pos, "rope").astype(f64)
        if mode in ("normal", "neox"):
            if P.shape != (T,):
                raise ValueError(f"rope {mode} : pos {P.shape}, attendu ({T},)")
            if dims > D:
                raise ValueError(f"rope : dims = {dims} > D = {D}")
            n = dims // 2
            composante, exposant, P = np.zeros(n, np.int64), np.arange(n), P[None, :]
        else:
            if P.shape != (4, T):
                raise ValueError(f"rope {mode} : pos {P.shape}, attendu (4, {T})")
            if sections is None or len(sections) != 4 or min(sections) < 0 or sum(sections) == 0:
                raise ValueError(f"rope {mode} : sections {sections} (4 entiers ≥ 0, de somme > 0)")
            s0, s1, s2, _ = (int(s) for s in sections)
            if mode == "vision":
                if 2 * dims != D:
                    raise ValueError(f"rope vision : D = {D}, il faut D = 2·dims = {2 * dims} (comme ggml)")
                n = dims
            else:
                if dims > D:
                    raise ValueError(f"rope : dims = {dims} > D = {D}")
                n = dims // 2
            secteur = np.arange(n) % sum(int(s) for s in sections)
            if mode == "multi_entrelace":
                composante = np.select([(secteur % 3 == 1) & (secteur < 3 * s1), (secteur % 3 == 2) & (secteur < 3 * s2),
                                        (secteur % 3 == 0) & (secteur < 3 * s0)], [1, 2, 0], 3)
            else:
                composante = np.select([secteur < s0, secteur < s0 + s1, secteur < s0 + s1 + s2], [0, 1, 2], 3)
            if mode == "vision":
                exposant = secteur - np.array([0, s0, s0 + s1, s0 + s1 + s2])[composante]
            else:
                exposant = np.arange(n)
        theta = float(base) ** (-2.0 * exposant / dims)
        if facteurs is not None:
            ff = _v(facteurs).reshape(-1)
            if ff.size < n:
                raise ValueError(f"rope : {ff.size} facteurs pour {n} paires")
            theta = theta / ff[:n]
        angle = P[composante, :].T * (float(echelle) * theta)[None, :]           # (T, n)
        cos, sin = np.cos(angle)[:, None, :], np.sin(angle)[:, None, :]
        i = np.arange(n)
        if mode == "normal":
            a, b = 2 * i, 2 * i + 1
        elif mode == "vision":
            a, b = i, i + dims
        else:
            a, b = i, i + dims // 2
        Y = X.copy()
        u, v = X[:, :, a], X[:, :, b]
        Y[:, :, a] = u * cos - v * sin
        Y[:, :, b] = u * sin + v * cos
        return _sortie(Y)

    # ---------- attention

    def attention(self, q, k, v, *, echelle, causale=True, fenetre=None, puits=None, softcap=None, masque=None,
                  pos_q=None, pos_k=None):
        Q, K, V = _v(q), _v(k), _v(v)
        if Q.ndim != 3 or K.ndim != 3 or V.ndim != 3 or K.shape[:2] != V.shape[:2] or Q.shape[2] != K.shape[2]:
            raise ValueError(f"attention : q {Q.shape}, k {K.shape}, v {V.shape} incompatibles")
        Tq, Hq, _ = Q.shape
        Tk, Hkv, _ = K.shape
        if Hq % Hkv:
            raise ValueError(f"attention : {Hq} têtes q pour {Hkv} têtes kv")
        if fenetre is not None and not causale:
            raise ValueError("attention : la fenêtre glissante demande le masque causal")
        tete_kv = np.arange(Hq) // (Hq // Hkv)
        if pos_q is None and Tq > Tk:
            raise ValueError("attention : plus de requêtes que de clés, donner pos_q")
        pq = np.arange(Tk - Tq, Tk) if pos_q is None else _entiers(pos_q, "pos_q").reshape(-1)
        pk = np.arange(Tk) if pos_k is None else _entiers(pos_k, "pos_k").reshape(-1)
        if pq.shape != (Tq,) or pk.shape != (Tk,):
            raise ValueError(f"attention : pos_q {pq.shape} ou pos_k {pk.shape} de mauvaise longueur")
        S = np.einsum("qhd,khd->hqk", Q, K[:, tete_kv, :]) * float(echelle)       # (Hq, Tq, Tk)
        if softcap:
            S = float(softcap) * np.tanh(S / float(softcap))
        visible = np.ones((Tq, Tk), dtype=bool)
        if causale:
            visible &= pk[None, :] <= pq[:, None]
        if fenetre is not None:
            visible &= (pq[:, None] - pk[None, :]) < int(fenetre)
        if masque is not None:
            M = _v(masque)
            if M.shape not in ((Tq, Tk), (Hq, Tq, Tk)):
                raise ValueError(f"attention : masque {M.shape}, attendu ({Tq}, {Tk}) ou ({Hq}, {Tq}, {Tk})")
            S = S + M
        S = np.where(visible[None], S, -np.inf)
        m = S.max(axis=-1, keepdims=True)                                          # (Hq, Tq, 1)
        if puits is not None:
            Pu = _v(puits).reshape(-1)
            if Pu.shape != (Hq,):
                raise ValueError(f"attention : puits {Pu.shape}, attendu ({Hq},)")
            m = np.maximum(m, Pu[:, None, None])
        m = np.where(np.isfinite(m), m, 0.0)
        E = np.exp(S - m)
        den = E.sum(axis=-1, keepdims=True)
        if puits is not None:
            den = den + np.exp(Pu[:, None, None] - m)
        O = np.einsum("hqk,khd->hqd", E, V[:, tete_kv, :])
        O = np.where(den > 0, O / np.where(den > 0, den, 1.0), 0.0)
        return _sortie(O.transpose(1, 0, 2))                                       # (Tq, Hq, Dv)

    # ---------- récurrences

    def conv1d_causale(self, x, etat, w):
        X, E, W = _v(x), _v(etat), _v(w)
        if X.ndim != 2 or W.ndim != 2 or W.shape[0] != X.shape[1] or E.shape != (W.shape[1] - 1, X.shape[1]):
            raise ValueError(f"conv1d_causale : x {X.shape}, etat {E.shape}, w {W.shape} incompatibles")
        T, K = X.shape[0], W.shape[1]
        Xc = np.concatenate([E, X], axis=0)                                        # (K − 1 + T, C)
        Y = np.zeros_like(X)
        for j in range(K):
            Y += W[:, j] * Xc[j : j + T]
        return _sortie(Y), _sortie(Xc[T:])

    def delta_a_porte(self, q, k, v, g, beta, etat, *, echelle=1.0, appariement="tuile", etat_natif=False):
        if appariement not in APPARIEMENTS_GDN:
            raise ValueError(f"delta_a_porte : appariement {appariement!r} inconnu ({', '.join(APPARIEMENTS_GDN)})")
        Q, K, V, G, B, S = (_v(a) for a in (q, k, v, g, beta, etat))
        T, Hk, Dk = Q.shape
        Hv, Dv = V.shape[1], V.shape[2]
        if (K.shape != Q.shape or V.shape[0] != T or Hv % Hk or B.shape != (T, Hv) or S.shape != (Hv, Dk, Dv)
                or G.shape not in ((T, Hv), (T, Hv, Dk))):
            raise ValueError(f"delta_a_porte : q {Q.shape}, k {K.shape}, v {V.shape}, g {G.shape}, beta {B.shape}, "
                             f"etat {S.shape} incompatibles")
        kappa = np.arange(Hv) % Hk if appariement == "tuile" else np.arange(Hv) // (Hv // Hk)
        S = S.copy()
        O = np.zeros((T, Hv, Dv))
        for t in range(T):
            gam = np.exp(G[t])
            S *= gam[:, None, None] if gam.ndim == 1 else gam[:, :, None]
            kt, qt = K[t, kappa], Q[t, kappa] * float(echelle)                    # (Hv, Dk)
            err = V[t] - np.einsum("jkv,jk->jv", S, kt)
            S += B[t][:, None, None] * kt[:, :, None] * err[:, None, :]
            O[t] = np.einsum("jkv,jk->jv", S, qt)
            # État arrondi en float32 entre deux jetons, comme ggml et F-mlx : T jetons d'un appel = T appels d'un
            # jeton, au bit près (vérification d'un brouillon MTP, lot M1)
            S = S.astype(f32).astype(f64)
        return _sortie(O), _sortie(S)

    # ---------- MoE

    def moe(self, x, experts, ids, poids, *, activation="silu"):
        if activation not in ACTIVATIONS_MOE:
            raise ValueError(f"activation {activation!r} inconnue ({', '.join(ACTIVATIONS_MOE)})")
        X, I, Wr = _v(x), _entiers(ids, "moe"), _v(poids)
        gate, up, down = experts
        fg, fu, fd = self.forme(gate), self.forme(up), self.forme(down)
        T, D = X.shape
        if (len(fg) != 3 or fu != fg or fd != (fg[0], fg[2], fg[1]) or fg[2] != D or I.shape[0] != T
                or Wr.shape != I.shape):
            raise ValueError(f"moe : x {X.shape}, gate {fg}, up {fu}, down {fd}, ids {I.shape}, poids {Wr.shape}")
        if I.size and (I.min() < 0 or I.max() >= fg[0]):
            raise ValueError(f"moe : identifiant hors de [0, {fg[0]})")

        def matrice(p, e):
            return (p.tranche(e) if isinstance(p, PoidsNumpy) else _v(p)[e]).astype(f64)

        Y = np.zeros((T, D))
        for e in np.unique(I):
            G, U, Dn = (matrice(p, int(e)) for p in (gate, up, down))
            t, r = np.nonzero(I == e)
            h = _activation(activation, X[t] @ G.T) * (X[t] @ U.T)
            np.add.at(Y, t, Wr[t, r][:, None] * (h @ Dn.T))
        return _sortie(Y)

    # ---------- synchronisation, mémoire

    def calculer(self, *tenseurs):
        return None                                   # tout est déjà calculé

    def arene(self, octets, ou="cpu"):
        if ou not in EMPLACEMENTS:
            raise ValueError(f"emplacement {ou!r} inconnu ({', '.join(EMPLACEMENTS)})")
        return AreneNumpy(octets, ou)

    def ecrire(self, arene, decalage, donnees):
        brut = np.frombuffer(donnees, np.uint8) if not isinstance(donnees, np.ndarray) else donnees.reshape(-1).view(np.uint8)
        if decalage < 0 or decalage + brut.size > arene.octets:
            raise ValueError(f"ecrire : [{decalage}, {decalage + brut.size}) hors de l'arène de {arene.octets} octets")
        arene.tab[decalage : decalage + brut.size] = brut

    def poids_arene(self, arene, decalage, nom_type, forme, *, nom=""):
        taille = octets_attendus(nom_type, forme)
        if decalage < 0 or decalage + taille > arene.octets:
            raise ValueError(f"poids_arene : [{decalage}, {decalage + taille}) hors de l'arène de {arene.octets} octets")
        if nom_type not in DECODEURS:
            raise ValueError(f"format {nom_type} : pas de décodeur dans quants.py")
        return PoidsNumpy(arene.tab[decalage : decalage + taille], nom_type, forme, nom, garder=False)

    def cache_kv(self, capacite, largeur, type="f16"):
        if type == "q8_0":
            if largeur % 32:
                raise ValueError(f"cache_kv q8_0 : largeur {largeur} non multiple de 32")
            return np.zeros((capacite, largeur), dtype=f32).view(_CacheQ8)
        if type not in ("f16", "f32"):
            raise ValueError(f"cache_kv : type {type!r} (f16, f32 ou q8_0)")
        return np.zeros((capacite, largeur), dtype=_NP[type])
