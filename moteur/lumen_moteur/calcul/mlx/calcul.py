# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
F-mlx : réalisation de l'interface F (calcul/interface.py) avec MLX, sur la puce graphique d'un Mac à puce Apple
(LUMEN_CALCUL=mlx) ou sur le processeur (mlx-cpu : banc d'essai sans la puce, même code que les roues mlx-cpu de Linux
et Windows ; aucun noyau Metal n'y est ni importé ni appelé).

Tenseurs : mx.array float32, float16, bfloat16 ou int32, et TenseurQ8 pour un cache KV « q8_0 ». Chaque opération est
enregistrée sur l'appareil de l'instance (contexte mx.stream, 0,1 µs) : une instance mlx et une instance mlx-cpu
peuvent vivre dans le même processus (tests/test_parite.py), et le choix de l'appareil par défaut de MLX n'est jamais
modifié (qwen4exp, dans le même processus, calcule toujours sur la puce). Le calcul est paresseux : rien n'est calculé
avant vers_numpy ou calculer.

Chemins rapides (sur la puce) et replis
  lin, lin_id, moe    projections.py : affine exact de MLX, nos noyaux sur les blocs GGUF, float16 par couche.
  attention           mx.fast.scaled_dot_product_attention : masque causal (alignement en bas à droite, celui de F),
                      fenêtre glissante (window_size), puits (sinks), masque additif ; positions données (cache
                      circulaire) : masque booléen construit à partir des positions. Calcul dans le type du cache
                      (float16, q8_0 décodé en float16) sur la puce, en float32 sur le processeur. Plafonnement doux
                      (softcap), et cache float32 sur la puce hors du noyau « vecteur » (plus de 4 requêtes, masque ou
                      fenêtre) : calcul explicite en float32, produits exacts (projections.produit32).
  rope                positions consécutives, modes normal et neox (et multi_entrelace de texte : t = h = w, qui est
                      une neox), sur la puce : mx.fast.rope (angles en float32, comme ggml) ; sinon : table cos/sin
                      par position calculée en float64 sur le processeur, puis lue par mx.take (exacte à l'arrondi
                      float32 près, quelle que soit la position, tous les modes). Les positions sont lues sur le
                      processeur (entrées déjà calculées : pas d'attente de la puce).
  noyau               "gdn_qwen35" (cœur d'une couche GDN, architectures/qwen35.py : noyaux de blocs/gdn.py rendus
                      génériques, têtes de 128), "moe_porte_haut" (experts de Gemma 4, porte et haut fusionnés, en
                      génération), "lin_groupe" (q, k, v lues en un lancement), "porte_haut" (porte, haut et
                      activation d'un FFN en un noyau), "rope_qkv" (RoPE de q et k, k et v au type du cache, en un
                      noyau), "moe_situ" (experts d'Inkling 2), ces trois-là en génération ; repli générique sinon.
  delta_a_porte       noyau de blocs/gdn.py rendu générique (noyaux_gpu.delta) si Dk est multiple de 32, Dv de 8 et la
                      porte scalaire par tête ; sinon la récurrence pas à pas en opérations MLX (float32).
  rms_norm, layer_norm  mx.fast.rms_norm / layer_norm si le gain est un vecteur (D,) ; sinon opérations explicites.
  silu, gelu, swiglu, geglu  fusionnées par mx.compile (sans forme) sur la puce ; opérations simples sur le processeur.
  cache KV            f16 et f32 : mx.array écrit par lignes (a[ids] = v, sur place quand MLX le peut) ; q8_0 :
                      TenseurQ8 (codes int8 + échelles float16 par blocs de 32, quantification de ggml).
  arènes              mx.array uint8 évalué + vue NumPy modifiable sur la même mémoire (comme cache_experts.py).
  rejouable           sur la puce, rejeu.Rejeu : mx.compile de l'étape d'un jeton (une trace par signature et par fil),
                      pendant laquelle get_rows d'un Poids, la RoPE et l'attention d'un jeton n'ont rien à lire sur
                      l'hôte (lignes déquantifiées sur la puce, angles calculés dans le noyau, clés lues jusqu'à pos_q).

Écarts avec la référence NumPy (mesurés, tests/test_parite.py et tests/test_calcul_mlx.py)
  mlx-cpu   sommes en float32 au lieu de float64 : au pire 2 % de la tolérance de chaque cas (exp : 7e-7).
  mlx       sur la puce du M5, MLX calcule les matmul et quantized_matmul float32 en TF32 (MLX_ENABLE_TF32, actif par
            défaut ; le couper rend la lecture des prompts 2,5 fois plus lente : on le laisse). Donc :
            - génération (≤ NT_MAX jetons) : GEMV de MLX ou nos noyaux, float32 exact (~1e-6) ;
            - lecture d'un prompt : produits par les poids GGUF à ~1e-3 (TF32, comme le float16 de ggml-metal) ;
              logits des miniatures llama, qwen2, qwen35 : 2e-3 à 5e-3 contre la référence, mêmes argmax ;
            - produits par des tenseurs (matmul, lin sans Poids) et attention float32 explicite : exacts, par
              projections.produit32 (trois produits TF32) ;
            - cache float16 : sdpa en float16 (q arrondi en float16), ~1e-3 ;
            - quantification q8_0 sur la puce : division non IEEE, un code peut différer d'une unité.
"""
from __future__ import annotations

import functools
import math
from typing import Sequence

import mlx.core as mx
import numpy as np

from .. import CalculIndisponible
from ..interface import APPARIEMENTS_GDN, EMPLACEMENTS, MODES_ROPE, InterfaceCalcul, Poids, octets_attendus
from . import projections as P
from .projections import AreneMlx, PoidsMlx
from .rejeu import NonRejouable, Rejeu

f32, f16 = mx.float32, mx.float16
_DTYPES = {"f32": mx.float32, "f16": mx.float16, "bf16": mx.bfloat16, "i32": mx.int32}
_NOMS = {mx.float32: "f32", mx.float16: "f16", mx.bfloat16: "bf16", mx.int32: "i32"}
ATTENTION_Q8 = True                    # lot O3a : cache KV q8_0 lu tel quel par attention1 (voir _cache_attention1)
ENTREE_Q8 = True                       # lot O3a : qwen35, k et v quantifiés en q8_0 dans entree_porte (cache q8_0)
TABLE_MIN = 4096                       # positions d'une table cos/sin de RoPE, au moins (agrandie par puissances de 2)


class TenseurQ8:
    """
    Cache KV « q8_0 » (ou vue de ce cache) : q (int8) et d (float16, un par bloc de 32 valeurs) rangés à plat, ligne
    par ligne ; `forme` est la forme logique, `debut` la position (en valeurs) de son premier élément dans q. Les
    opérations de forme (reshape, vue sur un axe précédé d'axes de taille 1, copier, contigu) gardent le type ; les
    opérations de calcul lisent les valeurs décodées q·d (float32), comme ggml.
    """

    __slots__ = ("q", "d", "debut", "forme")

    def __init__(self, q: mx.array, d: mx.array, debut: int, forme: tuple[int, ...]):
        self.q, self.d, self.debut, self.forme = q, d, int(debut), tuple(int(n) for n in forme)

    @property
    def taille(self) -> int:
        return math.prod(self.forme)

    def valeurs(self, dtype=f32) -> mx.array:
        n = self.taille
        b0, b1 = self.debut // 32, -(-(self.debut + n) // 32)
        v = self.q[b0 * 32 : b1 * 32].reshape(-1, 32).astype(f32) * self.d[b0:b1].astype(f32)[:, None]
        v = v.reshape(-1)
        if self.debut != b0 * 32 or n != (b1 - b0) * 32:
            v = v[self.debut - b0 * 32 : self.debut - b0 * 32 + n]
        return v.reshape(self.forme).astype(dtype)

    def tableaux(self) -> list[mx.array]:
        return [self.q, self.d]


def _quantifier_q8_0(v: mx.array) -> tuple[mx.array, mx.array]:
    """quantize_row_q8_0_ref de ggml, par blocs de 32 : d = max|x| / 127 (gardé en float16), q = arrondi(x / d)
    (moitié loin de zéro) → (q int8 à plat, d float16)."""
    b = v.astype(f32).reshape(-1, 32)
    d = mx.max(mx.abs(b), axis=1) / 127.0
    inv = mx.where(d != 0, 1.0 / mx.where(d != 0, d, 1.0), 0.0)
    u = b * inv[:, None]
    q = mx.sign(u) * mx.floor(mx.abs(u) + 0.5)
    return q.astype(mx.int8).reshape(-1), d.astype(f16)


def _sur_appareil(fn):
    """Enregistre les opérations de fn sur l'appareil de l'instance (contexte mx.stream)."""
    @functools.wraps(fn)
    def f(self, *args, **kwargs):
        with mx.stream(self.appareil):
            return fn(self, *args, **kwargs)
    return f


def _axe(axe: int, ndim: int) -> int:
    if not -ndim <= axe < ndim:
        raise ValueError(f"axe {axe} hors des {ndim} axes")
    return axe % ndim


def _silu(z):
    return z * mx.sigmoid(z)


def _gelu_tanh(z):
    return 0.5 * z * (1.0 + mx.tanh(0.7978845608028654 * (z + 0.044715 * (z * z * z))))


def _gelu_erf(z):
    return 0.5 * z * (1.0 + mx.erf(z * 0.7071067811865476))


class CalculMlx(InterfaceCalcul):
    """Interface F avec MLX. appareil : "gpu" (puce graphique, noyaux Metal) ou "cpu" (mlx-cpu, sans noyaux)."""

    nom = "mlx"
    puce = "gpu"
    exact = False

    def __init__(self, appareil: str = "gpu"):
        if appareil not in ("gpu", "cpu"):
            raise ValueError(f"appareil {appareil!r} inconnu (gpu, cpu)")
        if appareil == "gpu":
            if not mx.metal.is_available():
                raise CalculIndisponible("F-mlx sur la puce : Metal indisponible ici (Mac à puce Apple requis) ; "
                                         "LUMEN_CALCUL=mlx-cpu calcule sur le processeur")
            from . import noyaux_gpu                     # noyaux Metal : seulement sur la puce
            self._noyaux = noyaux_gpu
        else:
            self._noyaux = None
        self.sur_puce = appareil == "gpu"
        self.appareil = mx.gpu if self.sur_puce else mx.cpu
        self.en_rejeu = 0                                # > 0 : trace d'une fonction rejouée (rejeu.py)
        # Les architectures à étape rejouée lancent d'avance le jeton le plus probable (architectures/anticipation.py)
        self.anticipation = self.sur_puce
        # Rejeu du jeton de génération par défaut ? Non : la passe ordinaire avec relais (calculer_async toutes les
        # quelques couches) est aussi rapide ou plus (créneau puce du 28/11/2026, A/B entrelacé, 2 300 jetons de
        # contexte : Qwen2.5-Coder 7B 26,1 contre 26,0 jetons/s, BaronLLM 18,8 contre 18,8, Phi-4-mini 41,1 contre 39,6,
        # Ministral 3 46,5 contre 44,6, Qwen3 0,6B 119 contre 89). Gemma 3, où il gagne (270M : 274 contre 250), le
        # garde ; l'architecture peut aussi le demander (rejouer = True).
        self.rejeu_generation = False
        self.nom = "mlx" if self.sur_puce else "mlx-cpu"
        self.puce = "gpu" if self.sur_puce else "cpu"
        self._tables_rope: dict = {}
        fusion = (lambda fn: mx.compile(fn, shapeless=True)) if self.sur_puce else (lambda fn: fn)
        self._f_silu, self._f_gelu_tanh, self._f_gelu_erf = fusion(_silu), fusion(_gelu_tanh), fusion(_gelu_erf)
        self._f_swiglu = fusion(lambda p, h: _silu(p) * h)
        self._f_geglu_tanh = fusion(lambda p, h: _gelu_tanh(p) * h)
        self._f_geglu_erf = fusion(lambda p, h: _gelu_erf(p) * h)

    # ---------- outils

    @staticmethod
    def _f32(x) -> mx.array:
        if isinstance(x, TenseurQ8):
            return x.valeurs(f32)
        if isinstance(x, Poids):
            raise TypeError(f"{x!r} est un Poids : passer par F.dense ou une opération qui lit les poids (lin, get_rows…)")
        if not isinstance(x, mx.array):
            x = mx.array(np.asarray(x, np.float32))
        return x if x.dtype == f32 else x.astype(f32)

    @staticmethod
    def _b(b):
        if isinstance(b, (int, float)) and not isinstance(b, bool):
            return float(b)
        return CalculMlx._f32(b)

    @staticmethod
    def _entiers(ids) -> mx.array:
        if not isinstance(ids, mx.array):
            ids = mx.array(np.asarray(ids))
        if ids.dtype not in (mx.int32, mx.uint32, mx.int64, mx.uint64, mx.int16, mx.uint16, mx.int8, mx.uint8):
            raise TypeError(f"indices entiers (i32) attendus, reçu {ids.dtype}")
        return ids if ids.dtype == mx.int32 else ids.astype(mx.int32)

    # ---------- données

    def entree(self, a, type=None):
        a = np.asarray(a)
        if type is None:
            type = "f16" if a.dtype == np.float16 else "i32" if a.dtype.kind in "iub" else "f32"
        if type == "i32" and a.dtype.kind in "iub" and a.size:
            if a.min() < -(1 << 31) or a.max() >= 1 << 31:
                raise ValueError("entree : entiers hors de l'intervalle de l'int32")
        return self._depuis_numpy(a, type)

    @staticmethod
    def _depuis_numpy(a: np.ndarray, type: str) -> mx.array:
        if type == "bf16":
            return mx.array(np.asarray(a, np.float32)).astype(mx.bfloat16)
        if type == "f16":
            with np.errstate(over="ignore"):
                return mx.array(np.asarray(a, np.float16))
        if type == "f32":
            return mx.array(np.asarray(a, np.float32))
        if type == "i32":
            if a.dtype.kind == "f":
                a = np.trunc(a)
            return mx.array(a.astype(np.int32))
        raise ValueError(f"type {type!r} inconnu (f32, f16, bf16, i32)")

    def zeros(self, forme, type="f32"):
        if type not in _DTYPES:
            raise ValueError(f"zeros : type {type!r} non pris en charge (cache q8_0 : cache_kv)")
        return mx.zeros(tuple(int(n) for n in forme), dtype=_DTYPES[type])

    def vers_numpy(self, x):
        if self.en_rejeu:
            raise NonRejouable("vers_numpy dans une fonction rejouée")
        if isinstance(x, Poids):
            raise TypeError("vers_numpy : un Poids se lit par F.dense")
        if isinstance(x, TenseurQ8):
            return np.array(x.valeurs(f32))
        if x.dtype == mx.bfloat16:
            return np.array(x.astype(f32))
        if x.dtype not in _NOMS:
            x = x.astype(mx.int32 if mx.issubdtype(x.dtype, mx.integer) or x.dtype == mx.bool_ else f32)
        return np.array(x)

    def forme(self, x):
        if isinstance(x, (Poids, TenseurQ8)):
            return x.forme
        return tuple(x.shape)

    def type_de(self, x):
        if isinstance(x, Poids):
            return x.nom_type
        if isinstance(x, TenseurQ8):
            return "q8_0"
        nom = _NOMS.get(x.dtype)
        if nom is None:
            raise TypeError(f"type MLX {x.dtype} hors de l'interface F")
        return nom

    def convertir(self, x, type):
        if type not in _DTYPES:
            raise ValueError(f"type {type!r} inconnu (f32, f16, bf16, i32)")
        if isinstance(x, TenseurQ8):
            x = x.valeurs(f32)
        return x.astype(_DTYPES[type])

    def copier(self, x):
        if self.en_rejeu:
            raise NonRejouable("copier dans une fonction rejouée")
        # Copie CALCULÉE tout de suite : une copie paresseuse garde le flux MLX du fil qui l'a créée, et le serveur
        # (ThreadingHTTPServer) sert chaque requête dans un fil neuf. Un instantané de conversation copié pendant
        # une requête puis repris par la suivante plantait sinon (« There is no Stream(gpu, n) in current thread »,
        # créneau puce du 27/11/2026, test « suite » de outils/banc.py).
        if isinstance(x, TenseurQ8):
            q, d = mx.array(x.q), mx.array(x.d)
            mx.eval(q, d)
            return TenseurQ8(q, d, x.debut, x.forme)
        y = mx.array(x)
        mx.eval(y)
        return y

    # ---------- poids

    def poids(self, gguf, nom, *, dense=False, ou=None):
        # Sur la puce, un tenseur quantifié du fichier est LU directement dans un mx.array (P.lire_fichier), sans
        # passer par la projection du fichier : ses octets n'existent qu'une fois en mémoire (avant : les pages du
        # fichier projeté, plus la copie MLX faite au premier produit, soit ~2 fois la taille du modèle ; créneau puce
        # du 27/11/2026 : 8,8 Go de RSS pour un fichier de 4,7 Go, et la machine échangeait sur les 17 Go).
        t = gguf.tenseurs.get(nom)
        if (dense or not self.sur_puce or t is None or getattr(t, "fichier", None) is None
                or t.nb_octets < P.LECTURE_DIRECTE_MIN):
            return super().poids(gguf, nom, dense=dense, ou=ou)
        if ou is not None and ou not in EMPLACEMENTS:
            raise ValueError(f"emplacement {ou!r} inconnu ({', '.join(EMPLACEMENTS)})")
        return P.depuis_fichier(t.fichier, t.offset, t.nb_octets, t.nom_type, tuple(reversed(t.dims)), nom)

    def poids_octets(self, octets, nom_type, forme, *, nom="", ou=None):
        if ou is not None and ou not in EMPLACEMENTS:
            raise ValueError(f"emplacement {ou!r} inconnu ({', '.join(EMPLACEMENTS)})")
        return P.depuis_octets(octets, nom_type, forme, nom)

    def dense(self, p):
        if isinstance(p, PoidsMlx):
            return mx.array(p.valeurs())
        return self._f32(p)

    # ---------- produits

    def lin(self, x, w, biais=None):
        if biais is not None and tuple(biais.shape) != (self.forme(w)[0],):
            raise ValueError(f"lin : biais {tuple(biais.shape)}, attendu ({self.forme(w)[0]},)")
        return P.lin(self._f32(x), w, biais, self.sur_puce)

    def lin_id(self, x, w, ids):
        return P.lin_id(self._f32(x), w, self._entiers(ids), self.sur_puce)

    def matmul(self, a, b, transposer_b=False):
        A, B = self._f32(a), self._f32(b)
        if transposer_b:
            B = mx.swapaxes(B, -1, -2)
        if A.ndim < 2 or B.ndim < 2 or A.shape[-1] != B.shape[-2]:
            raise ValueError(f"matmul : {tuple(A.shape)} et {tuple(B.shape)} incompatibles")
        return P.produit32(A, B, self.sur_puce)

    # ---------- élément par élément

    def add(self, a, b):
        return self._f32(a) + self._b(b)

    def sub(self, a, b):
        return self._f32(a) - self._b(b)

    def mul(self, a, b):
        return self._f32(a) * self._b(b)

    def div(self, a, b):
        return self._f32(a) / self._b(b)

    def scale(self, x, s):
        return self._f32(x) * float(s)

    def sqrt(self, x):
        return mx.sqrt(self._f32(x))

    def exp(self, x):
        return mx.exp(self._f32(x))

    def tanh(self, x):
        return mx.tanh(self._f32(x))

    def sigmoid(self, x):
        return mx.sigmoid(self._f32(x))

    def softplus(self, x):
        return mx.logaddexp(self._f32(x), 0.0)

    def silu(self, x):
        return self._f_silu(self._f32(x))

    def gelu(self, x, approx="tanh"):
        if approx not in ("tanh", "erf"):
            raise ValueError(f"gelu : approx {approx!r} inconnue (tanh, erf)")
        return (self._f_gelu_tanh if approx == "tanh" else self._f_gelu_erf)(self._f32(x))

    def relu(self, x):
        return mx.maximum(self._f32(x), 0.0)

    def swiglu(self, porte, haut):
        P_, H = self._f32(porte), self._f32(haut)
        if P_.shape != H.shape:
            raise ValueError(f"swiglu : formes {tuple(P_.shape)} et {tuple(H.shape)} différentes")
        return self._f_swiglu(P_, H)

    def geglu(self, porte, haut, approx="tanh"):
        if approx not in ("tanh", "erf"):
            raise ValueError(f"geglu : approx {approx!r} inconnue (tanh, erf)")
        P_, H = self._f32(porte), self._f32(haut)
        if P_.shape != H.shape:
            raise ValueError(f"geglu : formes {tuple(P_.shape)} et {tuple(H.shape)} différentes")
        return (self._f_geglu_tanh if approx == "tanh" else self._f_geglu_erf)(P_, H)

    # ---------- réductions

    def sum(self, x, axe=-1):
        X = self._f32(x)
        return mx.sum(X, axis=_axe(axe, X.ndim))

    def mean(self, x, axe=-1):
        X = self._f32(x)
        return mx.mean(X, axis=_axe(axe, X.ndim))

    def max(self, x, axe=-1):
        X = self._f32(x)
        return mx.max(X, axis=_axe(axe, X.ndim))

    def softmax(self, x, axe=-1):
        X = self._f32(x)
        return mx.softmax(X, axis=_axe(axe, X.ndim), precise=True)

    # ---------- normes

    def rms_norm(self, x, poids=None, *, eps=1e-6, plus_un=False):
        X = self._f32(x)
        W = None if poids is None else self._f32(poids)
        if W is not None and plus_un:
            W = 1.0 + W
        if W is None or (W.ndim == 1 and W.shape[0] == X.shape[-1]):
            return mx.fast.rms_norm(X, W, float(eps))
        return X * mx.rsqrt(mx.mean(X * X, axis=-1, keepdims=True) + float(eps)) * W

    def layer_norm(self, x, poids=None, biais=None, *, eps=1e-5):
        X = self._f32(x)
        W = None if poids is None else self._f32(poids)
        B = None if biais is None else self._f32(biais)
        D = X.shape[-1]
        if all(t is None or (t.ndim == 1 and t.shape[0] == D) for t in (W, B)):
            return mx.fast.layer_norm(X, W, B, float(eps))
        c = X - mx.mean(X, axis=-1, keepdims=True)
        Y = c * mx.rsqrt(mx.mean(c * c, axis=-1, keepdims=True) + float(eps))
        if W is not None:
            Y = Y * W
        return Y if B is None else Y + B

    def l2_norm(self, x, *, eps=1e-6, eps_dans_racine=True):
        X = self._f32(x)
        s = mx.sum(X * X, axis=-1, keepdims=True)
        return X / (mx.sqrt(s + float(eps)) if eps_dans_racine else mx.maximum(mx.sqrt(s), float(eps)))

    # ---------- forme

    def reshape(self, x, forme):
        forme = tuple(int(n) for n in forme)
        if isinstance(x, TenseurQ8):
            if forme.count(-1) > 1:
                raise ValueError(f"reshape : un seul −1 permis dans {forme}")
            if -1 in forme:
                connu = math.prod(n for n in forme if n != -1)
                forme = tuple(x.taille // connu if n == -1 else n for n in forme)
            if math.prod(forme) != x.taille:
                raise ValueError(f"reshape : {x.forme} → {forme}, nombres d'éléments différents")
            return TenseurQ8(x.q, x.d, x.debut, forme)
        return x.reshape(forme)

    def permute(self, x, axes):
        axes = tuple(int(a) for a in axes)
        nd = len(self.forme(x))
        if len(axes) != nd or sorted(a % nd for a in axes) != list(range(nd)):
            raise ValueError(f"permute : {axes} n'est pas une permutation des {nd} axes")
        if isinstance(x, TenseurQ8):
            raise ValueError("permute : non pris en charge par F-mlx pour un cache q8_0 (convertir en f32 d'abord)")
        return mx.transpose(x, axes)

    def vue(self, x, axe, debut, fin):
        forme = self.forme(x)
        axe = _axe(axe, len(forme))
        if not 0 <= debut <= fin <= forme[axe]:
            raise ValueError(f"vue : [{debut}, {fin}) hors de l'axe {axe} de taille {forme[axe]}")
        if isinstance(x, TenseurQ8):
            if any(n != 1 for n in forme[:axe]):
                raise ValueError("vue : sur un cache q8_0, seulement le long d'un axe précédé d'axes de taille 1 "
                                 "(les premières positions du cache)")
            pas = math.prod(forme[axe + 1:])
            return TenseurQ8(x.q, x.d, x.debut + debut * pas, forme[:axe] + (fin - debut,) + forme[axe + 1:])
        return x[(slice(None),) * axe + (slice(int(debut), int(fin)),)]

    def concat(self, tenseurs, axe=0):
        tenseurs = list(tenseurs)
        types = {self.type_de(t) for t in tenseurs}
        if len(types) != 1 or "q8_0" in types:
            raise ValueError(f"concat : types {sorted(types)} (un seul type, hors q8_0)")
        return mx.concatenate(tenseurs, axis=axe)

    def repeat(self, x, n, axe, *, entrelace=False):
        if isinstance(x, TenseurQ8):
            raise ValueError("repeat : non pris en charge par F-mlx pour un cache q8_0 (convertir en f32 d'abord)")
        axe = _axe(axe, x.ndim)
        if entrelace:
            return mx.repeat(x, int(n), axis=axe)
        fois = [1] * x.ndim
        fois[axe] = int(n)
        return mx.tile(x, fois)

    def contigu(self, x):
        if isinstance(x, TenseurQ8):
            n = x.taille
            b0, b1 = x.debut // 32, -(-(x.debut + n) // 32)
            return TenseurQ8(mx.array(x.q[b0 * 32 : b1 * 32]), mx.array(x.d[b0:b1]), x.debut - b0 * 32, x.forme)
        return mx.contiguous(x)

    # ---------- indexation

    def get_rows(self, table, ids):
        if isinstance(table, Poids):
            if len(table.forme) != 2:
                raise ValueError(f"get_rows : table {table.forme}, 2 dimensions attendues")
            if self.en_rejeu:                                # identifiants sur la puce : lignes décodées sur la puce
                if not isinstance(table, PoidsMlx):
                    raise NonRejouable("get_rows : table sans octets sur la puce")
                return P.lignes_puce(table, self._entiers(ids))
            I = np.asarray(self.vers_numpy(self._entiers(ids))).reshape(-1).astype(np.int64)
            if I.size and (I.min() < 0 or I.max() >= table.forme[0]):
                raise ValueError(f"get_rows : identifiant hors de [0, {table.forme[0]})")
            return mx.array(table.lignes_de(I))                 # seules ces lignes, décodées par quants.decoder
        T = self._f32(table)
        if T.ndim < 2:
            raise ValueError(f"get_rows : table {tuple(T.shape)}, au moins 2 dimensions attendues")
        return mx.take(T, self._entiers(ids).reshape(-1), axis=-2)

    def set_rows(self, dest, ids, valeurs):
        I = self._entiers(ids).reshape(-1)
        forme = self.forme(dest)
        attendu = forme[:-2] + (I.shape[0], forme[-1])
        if tuple(self.forme(valeurs)) != attendu:
            raise ValueError(f"set_rows : valeurs {tuple(self.forme(valeurs))}, attendu {attendu}")
        if isinstance(dest, TenseurQ8):
            L, lignes = forme[-1], forme[-2]
            if L % 32 or dest.debut % 32 or dest.taille * 1 > dest.q.shape[0] - dest.debut:
                raise ValueError("set_rows : cache q8_0 de largeur non multiple de 32, ou vue mal alignée")
            if isinstance(valeurs, TenseurQ8) and valeurs.debut == 0:
                q, d = valeurs.q, valeurs.d              # lignes déjà quantifiées (lot O3a : entree_porte_qwen35)
            else:
                q, d = _quantifier_q8_0(self._f32(valeurs) if isinstance(valeurs, TenseurQ8) else valeurs)
            tete = math.prod(forme[:-2])
            if tete == 1:                                # cache 2D (le cas des architectures) : pas de calcul d'indices
                rangs = I if dest.debut == 0 else I + dest.debut // L
            else:
                rangs = (mx.arange(tete, dtype=mx.int32)[:, None] * lignes + I[None, :]).reshape(-1) + dest.debut // L
            q2, d2 = dest.q.reshape(-1, L), dest.d.reshape(-1, L // 32)
            q2[rangs] = q.reshape(-1, L)
            d2[rangs] = d.reshape(-1, L // 32)
            dest.q, dest.d = q2.reshape(-1), d2.reshape(-1)
            return dest
        dest[..., I, :] = valeurs.astype(dest.dtype)
        return dest

    def top_k(self, x, k):
        X = self._f32(x)
        if not 0 < k <= X.shape[-1]:
            raise ValueError(f"top_k : k = {k} pour {X.shape[-1]} valeurs")
        # tri stable de −x : valeurs décroissantes, égalité → plus petit indice (vérifié par test_parite)
        return mx.argsort(-X, axis=-1)[..., :k].astype(mx.int32)

    def argmax(self, x):
        return mx.argmax(self._f32(x), axis=-1).astype(mx.int32)

    def gather(self, x, ids):
        return mx.take_along_axis(self._f32(x), self._entiers(ids), axis=-1)

    # ---------- positions

    def _table_rope(self, mode, dims, base, echelle, sections, facteurs, D):
        """(paires n, composante c(i) par paire (n,) np.int64, θ_i·echelle (n,) float64, clé) pour ce réglage."""
        if dims <= 0 or dims % 2:
            raise ValueError(f"rope : dims = {dims} (pair et positif)")
        ff = None if facteurs is None else self._constante_hote(facteurs).astype(np.float64).reshape(-1)
        if mode in ("normal", "neox"):
            if dims > D:
                raise ValueError(f"rope : dims = {dims} > D = {D}")
            n = dims // 2
            composante, exposant = np.zeros(n, np.int64), np.arange(n)
        else:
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
        if ff is not None:
            if ff.size < n:
                raise ValueError(f"rope : {ff.size} facteurs pour {n} paires")
            theta = theta / ff[:n]
        return n, composante.astype(np.int64), theta * float(echelle)

    def _constante_hote(self, t) -> np.ndarray:
        """Valeurs d'un tenseur constant (poids dense déjà calculé : facteurs de la RoPE…), lues sans passer par
        vers_numpy : permis pendant la trace d'une fonction rejouée, qui ne lit jamais un tenseur qui change."""
        if isinstance(t, mx.array):
            return np.array(t.astype(f32) if t.dtype != f32 else t)
        return np.asarray(self.vers_numpy(self._f32(t)), np.float32)

    def _theta_hilo(self, mode, dims, base, echelle, facteurs, D) -> tuple[mx.array, mx.array]:
        """θ_i·echelle (float64) en deux float32 θh + θl, pour les angles calculés sur la puce (jeton rejoué)."""
        cle = ("hilo", mode, int(dims), float(base), float(echelle), id(facteurs), int(D))
        hl = self._tables_rope.get(cle)
        if hl is None:
            _, _, theta = self._table_rope(mode, int(dims), base, echelle, None, facteurs, D)
            hi = theta.astype(np.float32)
            lo = (theta - hi.astype(np.float64)).astype(np.float32)
            hl = (mx.array(hi), mx.array(lo))
            mx.eval(*hl)
            self._tables_rope[cle] = hl
        return hl

    def _cos_sin(self, cle, theta: np.ndarray, pmax: int) -> tuple[mx.array, mx.array]:
        """Tables (positions, n) de cos et sin de p·θ_i, calculées en float64 puis arrondies en float32."""
        tab = self._tables_rope.get(cle)
        if tab is None or tab[0].shape[0] <= pmax:
            taille = max(TABLE_MIN, 1 << int(pmax).bit_length())
            angle = np.arange(taille, dtype=np.float64)[:, None] * theta[None, :]
            tab = (mx.array(np.cos(angle).astype(np.float32)), mx.array(np.sin(angle).astype(np.float32)))
            self._tables_rope[cle] = tab
        return tab

    def rope(self, x, pos, *, dims, mode="normal", base=10000.0, echelle=1.0, sections=None, facteurs=None):
        if mode not in MODES_ROPE:
            raise ValueError(f"rope : mode {mode!r} inconnu ({', '.join(MODES_ROPE)})")
        X = self._f32(x)
        if X.ndim != 3:
            raise ValueError(f"rope : x {tuple(X.shape)}, attendu (T, têtes, D)")
        T, H, D = X.shape
        n, composante, theta = self._table_rope(mode, int(dims), base, echelle, sections, facteurs, D)
        pos = self._entiers(pos)
        if self.en_rejeu:
            # Jeton rejoué : la position est un tenseur de la puce. Un jeton, modes normal et neox : mx.fast.rope à
            # décalage en tableau (le même noyau que pour des positions consécutives connues de l'hôte).
            if mode not in ("normal", "neox") or T != 1 or not self.sur_puce or tuple(pos.shape) != (1,):
                raise NonRejouable(f"rope {mode} sur {T} jetons dans une fonction rejouée")
            kw = ({"base": float(base), "freqs": None} if facteurs is None else
                  {"base": None, "freqs": mx.array((1.0 / theta).astype(np.float32))})
            y = mx.fast.rope(mx.transpose(X, (1, 0, 2)), int(dims), traditional=mode == "normal",
                             scale=float(echelle) if facteurs is None else 1.0, offset=pos[0], **kw)
            return mx.transpose(y, (1, 0, 2))
        P_ = np.asarray(self.vers_numpy(pos)).astype(np.int64)        # positions : entrées déjà calculées
        if mode in ("multi", "multi_entrelace") and P_.shape == (4, T):
            utiles = sorted(set(composante.tolist()))
            if all(np.array_equal(P_[c], P_[utiles[0]]) for c in utiles):
                # Texte (t = h = w, composante e inutilisée) : c'est la RoPE neox des positions t (e_i = i).
                mode, P_ = "neox", P_[utiles[0]]
                pos = mx.array(P_.astype(np.int32))
                composante = np.zeros(n, np.int64)
        if mode in ("normal", "neox"):
            if P_.shape != (T,):
                raise ValueError(f"rope {mode} : pos {P_.shape}, attendu ({T},)")
            if self.sur_puce and T and (T == 1 or bool(np.all(np.diff(P_) == 1))) and P_[0] >= 0:
                # Positions consécutives : noyau fusionné de MLX (angles en float32, comme ggml_rope).
                kw = ({"base": float(base), "freqs": None} if facteurs is None else
                      {"base": None, "freqs": mx.array((1.0 / theta).astype(np.float32))})   # θ_i·echelle déjà
                y = mx.fast.rope(mx.transpose(X, (1, 0, 2)), int(dims), traditional=mode == "normal",
                                 scale=float(echelle) if facteurs is None else 1.0, offset=int(P_[0]), **kw)
                return mx.transpose(y, (1, 0, 2))
        elif P_.shape != (4, T):
            raise ValueError(f"rope {mode} : pos {P_.shape}, attendu (4, {T})")
        if P_.size and P_.min() < 0:
            raise ValueError("rope : positions négatives")
        cle = (mode, int(dims), float(base), float(echelle), tuple(sections or ()), theta.tobytes())
        cos_t, sin_t = self._cos_sin(cle, theta, int(P_.max()) if P_.size else 0)
        if mode in ("normal", "neox"):
            cos, sin = mx.take(cos_t, pos, axis=0), mx.take(sin_t, pos, axis=0)                 # (T, n)
        else:
            idx = mx.take(pos, mx.array(composante.astype(np.int32)), axis=0).T * n + mx.arange(n, dtype=mx.int32)
            cos, sin = mx.take(cos_t.reshape(-1), idx), mx.take(sin_t.reshape(-1), idx)
        cos, sin = cos[:, None, :], sin[:, None, :]
        largeur = 2 * n
        if mode == "normal":
            u, v = X[..., 0:largeur:2], X[..., 1:largeur:2]
            rot = mx.stack([u * cos - v * sin, u * sin + v * cos], axis=-1).reshape(T, H, largeur)
        else:
            u, v = X[..., :n], X[..., n:largeur]
            rot = mx.concatenate([u * cos - v * sin, u * sin + v * cos], axis=-1)
        return rot if largeur == D else mx.concatenate([rot, X[..., largeur:]], axis=-1)

    # ---------- attention

    def attention(self, q, k, v, *, echelle, causale=True, fenetre=None, puits=None, softcap=None, masque=None,
                  pos_q=None, pos_k=None):
        fq, fk, fv = self.forme(q), self.forme(k), self.forme(v)
        if len(fq) != 3 or len(fk) != 3 or len(fv) != 3 or fk[:2] != fv[:2] or fq[2] != fk[2]:
            raise ValueError(f"attention : q {fq}, k {fk}, v {fv} incompatibles")
        Tq, Hq, D = fq
        Tk, Hkv, _ = fk
        Dv = fv[2]
        if Hq % Hkv:
            raise ValueError(f"attention : {Hq} têtes q pour {Hkv} têtes kv")
        if fenetre is not None and not causale:
            raise ValueError("attention : la fenêtre glissante demande le masque causal")
        if pos_q is None and Tq > Tk:
            raise ValueError("attention : plus de requêtes que de clés, donner pos_q")
        # Jeton rejoué (cache de capacité fixe, pos_q donnée) : attention1 quelle que soit la GQA, car il ne lit que
        # les pos_q + 1 premières places (sdpa lirait tout le cache, masque compris).
        rejeu = self.en_rejeu and pos_q is not None
        gqa_min, d_max = (1, 512) if rejeu else (4, 256)
        cache1 = self._cache_attention1(k, v)          # f16, ou q8_0 lu tel quel (lot O3a) ; None : autre chemin
        if (self._noyaux is not None and Tq == 1 and causale and masque is None and puits is None and not softcap
                and cache1 is not None
                and Hq // Hkv >= gqa_min and D <= d_max and self._noyaux.attention1_possible(Hq, Hkv, D, Dv)):
            # Génération, cache float16, GQA d'au moins 4 têtes par tête kv : noyaux_gpu.attention1 lit K et V une
            # fois par groupe GQA (sdpa de MLX : une fois par tête de requête). Qwen2.5 7B à 2 300 clés : 1,6 ms
            # par jeton au lieu de 2,5 (28 couches).
            pq = None if pos_q is None else self._entiers(pos_q)
            pk = None if pos_k is None else self._entiers(pos_k)
            return self._noyaux.attention1(self._f32(q).reshape(1, Hq, D), cache1[0], cache1[1], float(echelle), fenetre,
                                           pq, pk)
        if (self._noyaux is not None and 1 < Tq <= Tk and causale and masque is None and puits is None and not softcap
                and fenetre is None and pos_q is None and pos_k is None and not self.en_rejeu
                and cache1 is not None
                and Hq // Hkv >= 4 and D <= 256 and self._noyaux.attention1_possible(Hq, Hkv, D, Dv)):
            from . import noyaux_multi                      # lot M1 : petite passe, chaque requête = attention1
            if Tq <= noyaux_multi.NT_MULTI:
                return noyaux_multi.attention_lignes(self._f32(q), cache1[0], cache1[1], float(echelle))
        # type de calcul : celui du cache sur la puce (float16 ; q8_0 décodé en float16), float32 sur le processeur
        types_kv = {self.type_de(k), self.type_de(v)}
        dt = f16 if self.sur_puce and types_kv <= {"f16", "q8_0"} and softcap is None else f32
        K = k.valeurs(dt) if isinstance(k, TenseurQ8) else k.astype(dt)
        V = v.valeurs(dt) if isinstance(v, TenseurQ8) else v.astype(dt)
        Q = q.valeurs(dt) if isinstance(q, TenseurQ8) else q.astype(dt)

        # visibilité : masque booléen (Tq, Tk), sauf positions par défaut (masque « causal » et fenêtre de sdpa)
        visible = None
        # float32 sur la puce : hors du noyau « vecteur » de sdpa (au plus 4 requêtes, sans masque ni fenêtre), MLX
        # calcule en TF32 (~2e-3) ; calcul explicite avec des produits float32 exacts (produit32). Cache float16 :
        # sdpa en float16, comme ggml-metal.
        simple = Tq <= 4 and pos_q is None and pos_k is None and masque is None and fenetre is None
        explicite = bool(softcap) or (self.sur_puce and dt == f32 and not simple)
        if pos_q is not None or pos_k is not None or masque is not None or explicite:
            pq = mx.arange(Tk - Tq, Tk, dtype=mx.int32) if pos_q is None else self._entiers(pos_q).reshape(-1)
            pk = mx.arange(Tk, dtype=mx.int32) if pos_k is None else self._entiers(pos_k).reshape(-1)
            if pq.shape[0] != Tq or pk.shape[0] != Tk:
                raise ValueError(f"attention : pos_q {tuple(pq.shape)} ou pos_k {tuple(pk.shape)} de mauvaise longueur")
            if causale:
                visible = pk[None, :] <= pq[:, None]
            if fenetre is not None:
                dans = (pq[:, None] - pk[None, :]) < int(fenetre)
                visible = dans if visible is None else visible & dans
        M = None
        if masque is not None:
            M = self._f32(masque)
            if tuple(M.shape) not in ((Tq, Tk), (Hq, Tq, Tk)):
                raise ValueError(f"attention : masque {tuple(M.shape)}, attendu ({Tq}, {Tk}) ou ({Hq}, {Tq}, {Tk})")
        Pu = None
        if puits is not None:
            Pu = self._f32(puits).reshape(-1)
            if Pu.shape[0] != Hq:
                raise ValueError(f"attention : puits {tuple(Pu.shape)}, attendu ({Hq},)")
        if explicite:
            return self._attention_explicite(Q.astype(f32), K.astype(f32), V.astype(f32), float(echelle),
                                             float(softcap) if softcap else None, M, visible, Pu, self.sur_puce)

        opts = {}
        vide = None
        if visible is None and M is None:
            if causale:
                opts["mask"] = "causal"                       # alignement en bas à droite : pos_q par défaut de F
                if fenetre is not None:
                    opts["window_size"] = int(fenetre)
        elif M is None:
            opts["mask"] = visible[None, None]
            vide = ~mx.any(visible, axis=-1)                                      # (Tq,)
        else:
            A = M if visible is None else mx.where(visible, M, -mx.inf)
            vide = ~mx.any(A > -mx.inf, axis=-1)                                  # (Tq,) ou (Hq, Tq)
            opts["mask"] = (A if A.ndim == 3 else A[None]).astype(dt)[None]
        if Pu is not None:
            opts["sinks"] = Pu.astype(dt)
        o = mx.fast.scaled_dot_product_attention(mx.transpose(Q, (1, 0, 2))[None], mx.transpose(K, (1, 0, 2))[None],
                                                 mx.transpose(V, (1, 0, 2))[None], scale=float(echelle), **opts)
        o = mx.transpose(o[0], (1, 0, 2)).astype(f32)                             # (Tq, Hq, Dv)
        if vide is not None:
            o = mx.where((vide[:, None] if vide.ndim == 1 else mx.transpose(vide))[..., None], 0.0, o)
        return o

    def _cache_attention1(self, k, v):
        """(k, v) pour noyaux_gpu.attention1 et attention_lignes : un cache float16 tel quel ; un cache q8_0
        (TenseurQ8 de forme (n, Hkv, D), premier élément aligné sur un bloc) en noyaux_gpu.CacheQ8 si ATTENTION_Q8
        (lot O3a : blocs lus dans le noyau, sans décodage du cache) ; None sinon (chemin général)."""
        if isinstance(k, mx.array) and isinstance(v, mx.array):
            return (k, v) if k.dtype == f16 and v.dtype == f16 else None
        if (ATTENTION_Q8 and self._noyaux is not None and isinstance(k, TenseurQ8) and isinstance(v, TenseurQ8)
                and len(k.forme) == 3 and len(v.forme) == 3 and k.debut % 32 == 0 and v.debut % 32 == 0
                and k.forme[2] % 32 == 0 and v.forme[2] % 32 == 0):
            Q8 = self._noyaux.CacheQ8
            return Q8(k.q, k.d, k.debut, k.forme), Q8(v.q, v.d, v.debut, v.forme)
        return None

    @staticmethod
    def _attention_explicite(Q, K, V, echelle, softcap, M, visible, Pu, puce):
        """Attention en float32 écrite pas à pas (plafonnement doux ; float32 sur la puce), même calcul que
        numpy_ref ; produits float32 exacts (produit32)."""
        Tq, Hq, D = Q.shape
        Tk, Hkv, Dv = V.shape
        G = Hq // Hkv
        Qg = mx.transpose(Q, (1, 0, 2)).reshape(Hkv, G, Tq, D)
        Kg = mx.transpose(K, (1, 2, 0))[:, None]                                  # (Hkv, 1, D, Tk)
        S = P.produit32(Qg, Kg, puce).reshape(Hq, Tq, Tk) * echelle
        if softcap:
            S = softcap * mx.tanh(S / softcap)
        if M is not None:
            S = S + M
        if visible is not None:
            S = mx.where(visible[None], S, -mx.inf)
        m = mx.max(S, axis=-1, keepdims=True)
        if Pu is not None:
            m = mx.maximum(m, Pu[:, None, None])
        m = mx.where(mx.isneginf(m), 0.0, m)
        E = mx.exp(S - m)
        den = mx.sum(E, axis=-1, keepdims=True)
        if Pu is not None:
            den = den + mx.exp(Pu[:, None, None] - m)
        O = P.produit32(E.reshape(Hkv, G, Tq, Tk), mx.transpose(V, (1, 0, 2))[:, None], puce).reshape(Hq, Tq, Dv)
        O = mx.where(den > 0, O / mx.where(den > 0, den, 1.0), 0.0)
        return mx.transpose(O, (1, 0, 2))

    # ---------- récurrences

    def conv1d_causale(self, x, etat, w):
        X, E, W = self._f32(x), self._f32(etat), self._f32(w)
        if X.ndim != 2 or W.ndim != 2 or W.shape[0] != X.shape[1] or tuple(E.shape) != (W.shape[1] - 1, X.shape[1]):
            raise ValueError(f"conv1d_causale : x {tuple(X.shape)}, etat {tuple(E.shape)}, w {tuple(W.shape)} "
                             f"incompatibles")
        T, K = X.shape[0], W.shape[1]
        Xc = mx.concatenate([E, X], axis=0)                                       # (K − 1 + T, C)
        y = W[:, 0] * Xc[0:T]
        for j in range(1, K):
            y = y + W[:, j] * Xc[j : j + T]
        return y, Xc[T:]

    def delta_a_porte(self, q, k, v, g, beta, etat, *, echelle=1.0, appariement="tuile", etat_natif=False):
        if appariement not in APPARIEMENTS_GDN:
            raise ValueError(f"delta_a_porte : appariement {appariement!r} inconnu ({', '.join(APPARIEMENTS_GDN)})")
        Q, K, V, G, B, S = (self._f32(a) for a in (q, k, v, g, beta, etat))
        T, Hk, Dk = Q.shape
        Hv, Dv = V.shape[1], V.shape[2]
        if (tuple(K.shape) != tuple(Q.shape) or V.shape[0] != T or Hv % Hk or tuple(B.shape) != (T, Hv)
                or tuple(S.shape) != (Hv, Dk, Dv) or tuple(G.shape) not in ((T, Hv), (T, Hv, Dk))):
            raise ValueError(f"delta_a_porte : q {tuple(Q.shape)}, k {tuple(K.shape)}, v {tuple(V.shape)}, "
                             f"g {tuple(G.shape)}, beta {tuple(B.shape)}, etat {tuple(S.shape)} incompatibles")
        Qs = Q * float(echelle)
        if self._noyaux is not None and G.ndim == 2 and self._noyaux.delta_possible(Hk, Hv, Dk, Dv) and T:
            kq = mx.sum(K * Qs, axis=-1)                                          # (T, Hk)
            return self._noyaux.delta(Qs, K, V, mx.exp(G), B, kq, S, appariement)
        # Repli : la récurrence jeton par jeton (lecture APRÈS la mise à jour), en float32
        rep = Hv // Hk
        if appariement == "tuile":
            Kv, Qv = mx.tile(K, (1, rep, 1)), mx.tile(Qs, (1, rep, 1))            # tête v j ↔ tête k j mod Hk
        else:
            Kv, Qv = mx.repeat(K, rep, axis=1), mx.repeat(Qs, rep, axis=1)        # j ↔ j // rep
        gam = mx.exp(G)
        sorties = []
        for t in range(T):
            gt = gam[t]
            S = S * (gt[:, None, None] if gt.ndim == 1 else gt[:, :, None])
            kt = Kv[t][:, :, None]                                                # (Hv, Dk, 1)
            err = V[t] - mx.sum(S * kt, axis=1)                                   # (Hv, Dv)
            S = S + (B[t][:, None, None] * kt) * err[:, None, :]
            sorties.append(mx.sum(S * Qv[t][:, :, None], axis=1))
        o = mx.stack(sorties) if sorties else mx.zeros((0, Hv, Dv), dtype=f32)
        return o, S

    # ---------- MoE

    def moe(self, x, experts, ids, poids, *, activation="silu"):
        return P.moe(self._f32(x), experts, self._entiers(ids), self._f32(poids), activation, self.sur_puce)

    # ---------- synchronisation, mémoire

    @staticmethod
    def _tableaux(tenseurs) -> list[mx.array]:
        sortie = []
        for t in tenseurs:
            if isinstance(t, TenseurQ8):
                sortie += t.tableaux()
            elif isinstance(t, mx.array):
                sortie.append(t)
        return sortie

    def calculer(self, *tenseurs):
        if self.en_rejeu:
            raise NonRejouable("calculer dans une fonction rejouée")
        mx.eval(*self._tableaux(tenseurs))

    def calculer_async(self, *tenseurs):
        if self.en_rejeu:
            raise NonRejouable("calculer_async dans une fonction rejouée")
        mx.async_eval(*self._tableaux(tenseurs))

    # ---------- rejeu

    def rejouable(self, fonction):
        """Sur la puce : rejeu.Rejeu (mx.compile, une trace par signature) ; sur le processeur : `fonction` elle-même
        (mlx-cpu est un banc d'essai, sans les chemins tout puce de la trace)."""
        return Rejeu(self, fonction, TenseurQ8) if self.sur_puce else fonction

    def arene(self, octets, ou="cpu"):
        if ou not in EMPLACEMENTS:
            raise ValueError(f"emplacement {ou!r} inconnu ({', '.join(EMPLACEMENTS)})")
        return AreneMlx(octets, ou)

    def ecrire(self, arene, decalage, donnees):
        brut = (donnees.reshape(-1).view(np.uint8) if isinstance(donnees, np.ndarray)
                else np.frombuffer(donnees, np.uint8))
        if decalage < 0 or decalage + brut.size > arene.octets:
            raise ValueError(f"ecrire : [{decalage}, {decalage + brut.size}) hors de l'arène de {arene.octets} octets")
        arene.vue[decalage : decalage + brut.size] = brut

    def poids_arene(self, arene, decalage, nom_type, forme, *, nom=""):
        return P.depuis_arene(arene, int(decalage), nom_type, tuple(int(n) for n in forme), nom)

    # ---------- conseils aux architectures

    MORCEAU_DEQUANTIFIE = 3072

    def morceau_prompt(self, octets_par_format: dict, defaut: int) -> int:
        """Jetons par passe de lecture de prompt conseillés pour ces matrices ({format GGUF : octets}). Sur la puce,
        chaque passe convertit toutes les matrices : en affine float16 (Q4_K, Q4_0, Q8_0… : 5 bits par poids écrits)
        ou en float16 (Q6_K, IQ… : 16 bits). Quand les secondes dominent, des passes plus longues paient moins souvent
        la conversion. Créneau puce du 27/11/2026, 2 300 jetons : BaronLLM 8B (Q6_K) 587 jetons/s par 1 024, 639 en une
        passe ; Qwen3.8 9B (Q6_K) 613 et 648 ; Qwen2.5-Coder 7B (Q4_K surtout) au contraire 838 et 798."""
        if not self.sur_puce:
            return defaut
        total = sum(int(v) for v in octets_par_format.values())
        denses = sum(int(v) for f, v in octets_par_format.items() if f not in self._noyaux.AFFINES16)
        return max(defaut, self.MORCEAU_DEQUANTIFIE) if total and denses > total / 2 else defaut

    # ---------- extensions (noyaux fusionnés, sur la puce seulement ; sinon le repli)

    def noyau(self, nom, repli):
        if self.sur_puce and nom in ("moe_places", "lin_exact", "regler_memoire", "vider_memoire"):   # lot G1
            from . import noyaux_experts
            return noyaux_experts.extension(self, nom, repli)
        if self.sur_puce and nom == "gdn_qwen35":
            return functools.partial(self._gdn_qwen35, repli)
        if self.sur_puce and nom == "moe_porte_haut":
            return functools.partial(self._moe_porte_haut, repli)
        if self.sur_puce and nom == "moe_situ":
            return functools.partial(self._moe_situ, repli)
        if self.sur_puce and nom == "rope_qkv":
            return functools.partial(self._rope_qkv, repli)
        if self.sur_puce and nom == "lin_groupe":
            return functools.partial(self._lin_groupe, repli)
        if self.sur_puce and nom == "porte_haut":
            return functools.partial(self._porte_haut, repli)
        if self.sur_puce and nom == "argmax_tete":
            return functools.partial(self._argmax_tete, repli)
        if self.sur_puce and nom == "norme_lin_groupe":
            return functools.partial(self._norme_lin_groupe, repli)
        if self.sur_puce and nom == "norme_porte_haut":
            return functools.partial(self._norme_porte_haut, repli)
        if self.sur_puce and nom == "entree_porte_qwen35":                     # lot O3a
            return functools.partial(self._entree_porte_qwen35, repli)
        if self.sur_puce and nom == "reserve_memoire":                         # lot O3a
            return functools.partial(self._reserve_memoire, repli)
        if self.sur_puce:
            # Noyaux fusionnés du lot O3b (noyaux_fusion.py) : seulement des noms qu'aucune branche ci-dessus ne sert ;
            # extension rend None pour tout autre nom (le repli reste alors pris).
            from . import noyaux_fusion
            f = noyaux_fusion.extension(self, nom, repli)
            if f is not None:
                return f
        return repli

    def _reserve_memoire(self, repli, pool: int, cable: int) -> None:
        """Contrat « reserve_memoire » (lot O3a ; repli : rien) : la réserve de tampons libres de MLX bornée à `pool`
        octets ; `cable` octets de mémoire câblée (plus 1 Gio, au plus max_recommended_working_set_size), ou aucune
        si cable = 0 (macOS gère alors la mémoire du modèle comme celle des autres applications : mode Économe)."""
        mx.set_cache_limit(int(pool))
        if cable:
            maxi = int(mx.device_info()["max_recommended_working_set_size"])
            mx.set_wired_limit(min(maxi, int(cable) + (1 << 30)))
        else:
            mx.set_wired_limit(0)

    def _entree_porte_qwen35(self, repli, qg, k, v, wq, wk, rope, cache, *, H, Hkv, D, Dv, eps, dims, base, sections):
        """Contrat « entree_porte_qwen35 » (lot O3a ; repli : architectures/qwen35.entree_porte_generique) : entrée
        d'une couche d'attention à porte → (q normé et tourné (T, H, D), σ(porte) (T, H·D), k (T, Hkv·D), v). Texte
        (t = h = w, e = 0), 1 à NT_MULTI jetons, cache float16 ou float32 : un noyau (noyaux_multi.entree_porte)."""
        from . import noyaux_multi as NM
        T = self.forme(qg)[0]
        r = np.asarray(rope)
        _, composante, _ = self._table_rope("multi_entrelace", int(dims), base, 1.0, sections, None, D)
        utiles = sorted(set(composante.tolist()))
        texte = r.shape == (4, T) and all(np.array_equal(r[c], r[utiles[0]]) for c in utiles)
        r = r[utiles[0]] if texte else r
        q8 = isinstance(cache, TenseurQ8)                # q8_0 : k et v rendus en float32, set_rows les quantifie
        if (not texte or not 1 <= T <= NM.NT_MULTI or not (q8 or (isinstance(cache, mx.array) and cache.dtype in (f16, f32)))
                or not NM.entree_porte_possible(H, Hkv, D, Dv, int(dims))):
            return repli(qg, k, v, wq, wk, rope, cache, H=H, Hkv=Hkv, D=D, Dv=Dv, eps=eps, dims=dims, base=base,
                         sections=sections)
        # texte : la RoPE multi-sections est la RoPE neox des positions t (composante e jamais lue, voir rope)
        th, tl = self._theta_hilo("neox", int(dims), base, 1.0, None, D)
        with mx.stream(self.appareil):
            sortie = NM.entree_porte(self._f32(qg), self._f32(k), self._f32(v), self._f32(wq), self._f32(wk),
                                     mx.array(r.astype(np.int32)), th, tl, H=H, Hkv=Hkv, D=D, Dv=Dv, dims=int(dims),
                                     eps=float(eps), dtype_cache=f32 if q8 else cache.dtype, q8=q8 and ENTREE_Q8)
            if len(sortie) == 4:
                return sortie
            # q8_0 : k et v quantifiés dans le noyau (blocs de ggml), écrits tels quels par set_rows
            qo, po, kq, vq, kd, vd = sortie
            return (qo, po, TenseurQ8(kq.reshape(-1), kd, 0, (T, Hkv * D)), TenseurQ8(vq.reshape(-1), vd, 0, (T, Hkv * Dv)))

    def _norme_lin_groupe(self, repli, x, wn, eps, poids, biais):
        """Contrat « norme_lin_groupe » (lot O2) : [lin(rms_norm(x, wn, eps), poids[i], biais[i])]. En génération, la
        norme est calculée dans le GEMV (projections.norme_lin_groupe : un lancement de moins par couche)."""
        with mx.stream(self.appareil):
            return P.norme_lin_groupe(self._f32(x), None if wn is None else self._f32(wn), float(eps), list(poids),
                                      list(biais), repli)

    def _norme_porte_haut(self, repli, x, wn, eps, porte, haut, activation):
        """Contrat « norme_porte_haut » (lot O2) : act(lin(n, porte)) ⊙ lin(n, haut), n = rms_norm(x, wn, eps) ; en
        génération, un seul noyau, norme comprise (projections.norme_porte_haut)."""
        with mx.stream(self.appareil):
            return P.norme_porte_haut(self._f32(x), None if wn is None else self._f32(wn), float(eps), porte, haut,
                                      activation, repli)

    def _argmax_tete(self, repli, h, w):
        """Contrat « argmax_tete » (brouillon MTP, lot M1) : (1,) i32, le mot le plus probable de lin(h, w) pour un
        jeton. Tête en blocs GGUF lisible par gemv1 : copie grossière 2 bits + K candidats recalculés exactement
        (noyaux_multi.argmax_tete) ; sinon le repli."""
        if (isinstance(w, PoidsMlx) and len(w.forme) == 2 and self.forme(h) == (1, w.forme[1])
                and P._preparer(w, True)[0] == "natif" and P.v2_possible(w)):
            from . import noyaux_multi
            with mx.stream(self.appareil):
                if getattr(w, "grossiere", None) is None:
                    w.grossiere = noyaux_multi.tete_grossiere(w.nom_type, w.prep[1], w.forme[0], w.forme[1])
                return noyaux_multi.argmax_tete(self._f32(h), w.nom_type, w.prep[1], w.grossiere, w.forme[0],
                                                w.forme[1])
        return repli(h, w)

    def _moe_situ(self, repli, x, porte_haut, bas, ids, poids, beta, beta_lineaire):
        """Contrat de architectures/inkling2_ops.moe_situ (porte et haut fusionnés, activation situ) : un jeton, les
        noyaux moe1 (deux lancements) ; lecture de prompt, projections.moe_prompt ; sinon le repli."""
        from ... import noyaux
        T, E = self.forme(x)
        situ = (float(beta), float(beta_lineaire))
        if isinstance(porte_haut, PoidsMlx) and isinstance(bas, PoidsMlx) and len(porte_haut.forme) == 3:
            N, F2, E_ = porte_haut.forme
            if E_ == E and not F2 % 2 and bas.forme == (N, E, F2 // 2):
                ph, b = P._preparer(porte_haut, True), P._preparer(bas, True)
                formats = (porte_haut.nom_type, porte_haut.nom_type, bas.nom_type)
                if (T == 1 and ph[0] == "natif" and b[0] == "natif"
                        and self._noyaux.moe1_possible(formats, E, F2 // 2)):
                    with mx.stream(self.appareil):
                        return self._noyaux.moe1(self._f32(x), ph[1], ph[1], b[1], formats, self._entiers(ids),
                                                 self._f32(poids), E, F2 // 2, "situ", fusionnes=True, situ=situ)
                if T > noyaux.NT_MAX and P.moe_prompt_possible(porte_haut, None, bas, E, True):
                    with mx.stream(self.appareil):
                        return P.moe_prompt(self._f32(x), porte_haut, None, bas, self._entiers(ids), self._f32(poids),
                                            "situ", fusionnes=True, situ=situ)
        return repli(self, x, porte_haut, bas, ids, poids, beta, beta_lineaire)

    def _cos_sin_jeton(self, pos, mode, dims, base, echelle, facteurs, D):
        """cos et sin (dims / 2,) des angles p·θ_i pour la position du jeton (float64 arrondis en float32) ; seules les
        tables de la position en cours sont gardées."""
        p = int(np.asarray(self.vers_numpy(self._entiers(pos))).reshape(-1)[0])
        cle = ("cs1", mode, int(dims), float(base), float(echelle), id(facteurs), p)
        cs = self._tables_rope.get(cle)
        if cs is None:
            _, _, theta = self._table_rope(mode, int(dims), base, echelle, None, facteurs, D)
            angle = float(p) * theta
            cs = (mx.array(np.cos(angle).astype(np.float32)), mx.array(np.sin(angle).astype(np.float32)))
            for c in [c for c in self._tables_rope if c[0] == "cs1" and c[-1] != p]:
                del self._tables_rope[c]
            self._tables_rope[cle] = cs
        return cs

    def _rope_qkv(self, repli, q, k, v, pos, cache, *, H, Hkv, D, Dv, dims, mode="normal", base=10000.0, echelle=1.0,
                  facteurs=None):
        """Contrat « rope_qkv » (architectures/llama.py) : (rope(q) (T, H, D), rope(k) (T, Hkv·D), v (T, Hkv·Dv)),
        k et v prêts pour set_rows dans `cache` (son type). Un jeton, cache float16 ou float32, mode normal ou neox :
        noyaux_gpu.rope_qkv1, un lancement (cos et sin de la position en float64 sur le processeur) ; sinon le repli."""
        T = self.forme(q)[0]
        if (T != 1 or mode not in ("normal", "neox") or not isinstance(cache, mx.array) or cache.dtype not in (f16, f32)
                or dims > D or dims % 2):
            return repli(q, k, v, pos, cache, H=H, Hkv=Hkv, D=D, Dv=Dv, dims=dims, mode=mode, base=base, echelle=echelle,
                         facteurs=facteurs)
        if self.en_rejeu:                                # position sur la puce : angles calculés dans le noyau
            th, tl = self._theta_hilo(mode, dims, base, echelle, facteurs, D)
            with mx.stream(self.appareil):
                return self._noyaux.rope_qkv1(self._f32(q), self._f32(k), self._f32(v), th, tl, H, Hkv, D, Dv,
                                              int(dims), mode == "neox", cache.dtype, pos=self._entiers(pos))
        cs = self._cos_sin_jeton(pos, mode, dims, base, echelle, facteurs, D)
        with mx.stream(self.appareil):
            return self._noyaux.rope_qkv1(self._f32(q), self._f32(k), self._f32(v), cs[0], cs[1], H, Hkv, D, Dv,
                                          int(dims), mode == "neox", cache.dtype)

    def _lin_groupe(self, repli, x, poids, biais):
        """Contrat « lin_groupe » : [lin(x, poids[i], biais[i])] pour des projections de la même entrée (q, k, v).
        En génération, celles de même format sont lues en un seul lancement (projections.lin_groupe)."""
        with mx.stream(self.appareil):
            return P.lin_groupe(self._f32(x), list(poids), list(biais), repli)

    def _porte_haut(self, repli, x, porte, haut, activation):
        """Contrat « porte_haut » : act(lin(x, porte)) ⊙ lin(x, haut), act : silu, gelu (tanh) ou gelu_erf. En
        génération, un seul noyau sur les blocs GGUF des deux matrices (projections.porte_haut)."""
        with mx.stream(self.appareil):
            return P.porte_haut(self._f32(x), porte, haut, activation, repli)

    def _gdn_qwen35(self, repli, F, qkv, z, a, b, conv, S, p, *, dim, appariement="tuile", porte="silu"):
        """Contrat de architectures/qwen35.gdn_generique ; noyaux de blocs/gdn.py rendus génériques (noyaux_gpu)."""
        Hk, Dk, Hv, Dv = dim.tetes_k, dim.dim_k, dim.tetes_v, dim.dim_v
        w, norme = p["ssm_conv1d"], p["ssm_norm"]
        if (F is not self or porte not in ("silu", "sigmoid") or appariement not in APPARIEMENTS_GDN
                or not self.forme(qkv)[0] or tuple(norme.shape) not in ((Dv,), (Hv, Dv))
                or not self._noyaux.gdn_coeur_possible(Hk, Hv, Dk, Dv, w.shape[1], self.forme(qkv)[1])):
            return repli(F, qkv, z, a, b, conv, S, p, dim=dim, appariement=appariement, porte=porte)
        with mx.stream(self.appareil):
            c = self._f32
            return self._noyaux.gdn_coeur(c(qkv), c(z), c(a), c(b), c(conv), c(S), c(w), c(p["ssm_a"]),
                                          c(p["ssm_dt.bias"]), c(norme), Hk=Hk, Hv=Hv, eps_l2=1e-6,
                                          eps_norme=float(dim.eps), appariement=appariement, porte=porte)

    def _moe_porte_haut(self, repli, x, porte_haut, bas, ids, poids, approx="tanh"):
        """Contrat de architectures/gemma4.moe_porte_haut : porte et haut fusionnés (N, 2·Fe, E), bas (N, E, Fe) ;
        en génération, les deux noyaux MoE de noyaux_gpu directement sur les blocs GGUF."""
        from ... import noyaux
        T, E = self.forme(x)
        if (isinstance(porte_haut, PoidsMlx) and isinstance(bas, PoidsMlx) and approx in ("tanh", "erf")
                and 0 < T <= noyaux.NT_MAX and len(porte_haut.forme) == 3):
            N, F2, E_ = porte_haut.forme
            if E_ == E and not F2 % 2 and bas.forme == (N, E, F2 // 2):
                ph, b = P._preparer(porte_haut, True), P._preparer(bas, True)
                if ph[0] == "natif" and b[0] == "natif":
                    with mx.stream(self.appareil):
                        return self._noyaux.moe_natif(
                            self._f32(x), ph[1], ph[1], b[1], (porte_haut.nom_type, porte_haut.nom_type, bas.nom_type),
                            self._entiers(ids), self._f32(poids), E, F2 // 2, "gelu" if approx == "tanh" else "gelu_erf",
                            fusionnes=True)
        if (isinstance(porte_haut, PoidsMlx) and isinstance(bas, PoidsMlx) and approx in ("tanh", "erf")
                and T > noyaux.NT_MAX and len(porte_haut.forme) == 3
                and P.moe_prompt_possible(porte_haut, None, bas, E, True)):
            with mx.stream(self.appareil):                  # lecture de prompt : projections.moe_prompt
                return P.moe_prompt(self._f32(x), porte_haut, None, bas, self._entiers(ids), self._f32(poids),
                                    "gelu" if approx == "tanh" else "gelu_erf", fusionnes=True)
        return repli(x, porte_haut, bas, ids, poids, approx)

    def cache_kv(self, capacite, largeur, type="f16"):
        if type == "q8_0":
            if largeur % 32:
                raise ValueError(f"cache_kv q8_0 : largeur {largeur} non multiple de 32")
            n = int(capacite) * int(largeur)
            return TenseurQ8(mx.zeros((n,), dtype=mx.int8), mx.zeros((n // 32,), dtype=f16), 0,
                             (int(capacite), int(largeur)))
        if type not in ("f16", "f32"):
            raise ValueError(f"cache_kv : type {type!r} (f16, f32 ou q8_0)")
        return mx.zeros((int(capacite), int(largeur)), dtype=_DTYPES[type])


# Chaque opération de F s'enregistre sur l'appareil de l'instance.
for _nom in [n for n in dir(InterfaceCalcul) if not n.startswith("_") and callable(getattr(InterfaceCalcul, n))]:
    if _nom != "noyau":
        setattr(CalculMlx, _nom, _sur_appareil(getattr(CalculMlx, _nom)))
del _nom
