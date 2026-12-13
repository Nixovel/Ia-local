# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Banc de parité de l'interface de calcul F (lumen_moteur/calcul/) : docs/multiplateforme.md § 4.2, lot S5.

  TestParite        chaque opération de F sur des entrées aléatoires (graine fixe), calculée par TOUS les backends
                    disponibles et comparée à la référence numpy_ref, avec une tolérance par type ; les réalisations
                    génériques de l'interface (swiglu, geglu, moe par lin_id) contre celles de chaque backend ; et
                    aucune opération de F sans cas de test.
  TestReference     justesse de numpy_ref contre des formules écrites autrement : attention contre un softmax écrit à
                    la main, rope contre sa définition (nombres complexes, constructions de Qwen2-VL et Qwen3-VL),
                    Gated DeltaNet contre une boucle pas à pas, convolution contre np.convolve, lin et get_rows pour
                    les 24 formats GGUF contre quants.decoder, cache q8_0 contre le décodeur Q8_0, MoE contre une
                    boucle, et la rigueur voulue (refus de ce que ggml refuserait).
  TestChoix         LUMEN_CALCUL, backends disponibles, interface complète, aucun import de MLX.
  TestArchitecture  registre et protocole Architecture, avec une architecture jouet (attention à cache KV + Gated
                    DeltaNet) écrite contre F, chargée depuis un faux GGUF.

Backends comparés : ceux qui calculent sur le processeur (calcul.disponibles()) ; LUMEN_PARITE=numpy,ggml-cpu,mlx…
pour imposer la liste (une puce graphique seulement ainsi : il faut un créneau puce). ggml-cpu (lot C2) y entre dès
que ggml est compilé pour la machine ; la justesse de la référence elle-même est vérifiée par TestReference. Seuls
les produits par des poids ont une tolérance qui dépend du backend (TOLERANCES_ACTIVATIONS, F.type_activations).

Lancer : cd moteur && .venv/bin/python -m unittest tests.test_parite -v
"""
from __future__ import annotations

import math
import os
import subprocess
import sys
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from lumen_moteur import calcul
from lumen_moteur import architectures as A
from lumen_moteur.calcul.interface import BLOCS, InterfaceCalcul, Poids
from lumen_moteur.gguf import TYPES, Tenseur
from lumen_moteur.quants import DECODEURS, decoder

GRAINE = 20261126
MOTEUR = Path(__file__).resolve().parent.parent

# Écart relatif toléré entre un backend et la référence : max |obtenu − référence| / max |référence|.
TOLERANCES = {
    "exact": 0.0,     # au bit près : conversions IEEE, indices, décodage des poids, copies, écritures
    "f32": 3e-5,      # calcul en float32 contre la référence en float64 : quelques ulp et l'ordre des sommes
    "f16": 3e-3,      # une entrée ou un cache en float16 (2^-11 relatif), propagé
    "bf16": 2e-2,
    "q8_0": 2e-2,     # cache KV Q8_0 : un code qui bascule d'une unité vaut 1/127 du maximum du bloc
    "poids": 1e-3,    # produit avec des poids quantifiés (critère du lot S3 pour mul_mat)
}
TOL_REFERENCE = 1e-6  # numpy_ref (float64 puis float32) contre les formules de TestReference (float64)

# Produits par des poids (lin, lin_id, moe) : un backend peut convertir les ACTIVATIONS avant le produit, dans le type
# que donne F.type_activations(format). ggml (comme llama.cpp et Ollama) le fait au processeur : Q8_0 ou Q8_1 pour
# les formats à blocs de 32 (Q4_0…Q8_0, IQ4_NL, Q2_0), Q8_K pour les K-quants et les i-quants, F16 pour F16, BF16
# pour BF16. En 8 bits, chaque bloc de 32 activations est arrondi au 1/254 de son maximum : sur un produit, l'écart
# relatif max/max mesuré est de l'ordre de 1e-2 (borne du lot S3 : 3e-2, tests/test_ggml_ops.py). Seule la tolérance
# de ces cas monte, et seulement pour un backend qui le déclare ; numpy_ref déclare "f32" (aucun changement).
TOLERANCES_ACTIVATIONS = {"f32": 0.0, "f16": 1e-3, "bf16": 2e-2, "q8": 3e-2}


# ---------------------------------------------------------------------------------------------------------------
# Outils

def _f(r: np.random.Generator, *forme, echelle: float = 1.0) -> np.ndarray:
    return (r.standard_normal(forme) * echelle).astype(np.float32)


def _ecart(obtenu, attendu) -> float:
    o, a = np.asarray(obtenu, np.float64), np.asarray(attendu, np.float64)
    if o.shape != a.shape:
        return math.inf
    if not a.size:
        return 0.0
    if not (np.isfinite(o).all() and np.isfinite(a).all()):
        return 0.0 if np.array_equal(o, a, equal_nan=True) else math.inf
    return float(np.abs(o - a).max() / max(float(np.abs(a).max()), 1e-30))


# Champs f16 (échelles d, minimums) de chaque format : décalage dans le bloc. Les autres octets (codes, signes,
# échelles de 4 ou 6 bits) sont tirés au hasard ; une échelle f16 tirée au hasard pourrait être NaN ou infinie.
ECHELLES_F16 = {"Q4_0": (0,), "Q4_1": (0, 2), "Q5_0": (0,), "Q5_1": (0, 2), "Q8_0": (0,), "Q8_1": (0, 2),
                "Q2_0": (0,), "IQ4_NL": (0,), "IQ4_XS": (0,), "Q2_K": (80, 82), "Q3_K": (108,), "Q4_K": (0, 2),
                "Q5_K": (0, 2), "Q6_K": (208,), "IQ2_XXS": (0,), "IQ2_XS": (0,), "IQ2_S": (0,), "IQ3_XXS": (0,),
                "IQ3_S": (0,), "IQ1_S": (0,)}
FORMATS = sorted(DECODEURS)                       # les 24 formats que quants.py sait décoder


def octets_aleatoires(r: np.random.Generator, nom_type: str, forme, amplitude: float = 0.02) -> bytes:
    """Octets d'un tenseur GGUF valide (toutes les valeurs décodées finies) de format `nom_type` et de forme `forme`."""
    n = int(np.prod(forme))
    if nom_type in ("F32", "F16", "BF16"):
        v = (r.standard_normal(n) * amplitude * 20).astype(np.float32)
        if nom_type == "F32":
            return v.astype("<f4").tobytes()
        if nom_type == "F16":
            return v.astype("<f2").tobytes()
        return (v.view(np.uint32) >> 16).astype("<u2").tobytes()
    poids_bloc, octets_bloc = BLOCS[nom_type]
    nb = n // poids_bloc
    b = r.integers(0, 256, (nb, octets_bloc), dtype=np.uint8)
    for decalage in ECHELLES_F16.get(nom_type, ()):
        d = (r.uniform(0.5, 1.5, nb) * amplitude * r.choice([-1.0, 1.0], nb)).astype("<f2")
        b[:, decalage : decalage + 2] = d.view(np.uint8).reshape(nb, 2)
    if nom_type == "MXFP4":                       # e (E8M0, un octet) : 2^(e − 128) entre 2⁻¹⁰ et 2⁻⁴
        b[:, 0] = r.integers(118, 125, nb)
    if nom_type == "IQ1_M":                       # d : les 4 quartets hauts des 4 mots de 16 bits de la fin
        bits = np.abs(r.uniform(0.5, 1.5, nb) * amplitude).astype("<f2").view("<u2").astype(np.uint32)
        sc = np.ascontiguousarray(b[:, 48:56]).view("<u2").astype(np.uint32)
        for j in range(4):
            sc[:, j] = (sc[:, j] & 0x0FFF) | (((bits >> (4 * j)) & 0xF) << 12)
        b[:, 48:56] = sc.astype("<u2").view(np.uint8).reshape(nb, 8)
    brut = b.tobytes()
    if not np.isfinite(decoder(nom_type, brut)).all():
        raise AssertionError(f"{nom_type} : valeurs non finies dans le tirage")
    return brut


def quantifier_q8_0(valeurs: np.ndarray) -> bytes:
    """Encodeur Q8_0 écrit ici, d'après ggml : par bloc de 32, d = max|x| / 127 (gardé en f16), q = arrondi(x / d)."""
    b = np.asarray(valeurs, np.float32).reshape(-1, 32)
    sortie = bytearray()
    for bloc in b:
        d = np.float32(np.abs(bloc).max() / np.float32(127))
        inv = np.float32(1) / d if d else np.float32(0)
        q = [int(math.copysign(math.floor(abs(float(np.float32(x * inv))) + 0.5), float(x))) for x in bloc]
        sortie += np.float16(d).tobytes() + np.array(q, np.int8).tobytes()
    return bytes(sortie)


class FauxGguf:
    """Imite gguf.Gguf (meta, tenseurs, octets) en mémoire, sans fichier. tenseurs : {nom: (format, forme NumPy,
    octets)} ; les dims GGUF sont la forme retournée, comme dans un vrai fichier."""

    def __init__(self, meta: dict, tenseurs: dict):
        codes = {v[0]: k for k, v in TYPES.items()}
        self.meta, self.tenseurs, self._octets = dict(meta), {}, {}
        for nom, (nom_type, forme, brut) in tenseurs.items():
            self.tenseurs[nom] = Tenseur(nom, tuple(reversed(forme)), codes[nom_type], 0, Path("faux.gguf"), len(brut))
            self._octets[nom] = bytes(brut)

    def octets(self, nom: str) -> memoryview:
        return memoryview(self._octets[nom])


def _backends() -> list[InterfaceCalcul]:
    demande = os.environ.get("LUMEN_PARITE", "")
    noms = [n.strip() for n in demande.split(",") if n.strip()] or calcul.disponibles()
    sortie = []
    for nom in noms:
        try:
            sortie.append(calcul.charger(nom))
        except calcul.CalculIndisponible as e:
            print(f"\n[test_parite] backend {nom} ignoré : {e}", file=sys.stderr)
    return sortie


REF = calcul.charger("numpy")


# ---------------------------------------------------------------------------------------------------------------
# Cas de parité : une opération (ou plusieurs, séparées par « + »), ses entrées tirées au hasard, son calcul avec F

@dataclass
class Cas:
    nom: str
    detail: str
    entrees: Callable[[np.random.Generator], dict]
    calcul: Callable[[InterfaceCalcul, dict], object]
    tolerance: str = "f32"
    formats: tuple = ()          # formats des poids du cas : la tolérance suit aussi F.type_activations(format)


def _e(F, a):
    return F.entree(a)


def _attention(F, E, **opts):
    return F.attention(_e(F, E["q"]), _e(F, E["k"]), _e(F, E["v"]), **opts)


def _att_entrees(Tq, Tk, Hq=4, Hkv=2, D=16, Dv=8, type=np.float32):
    def f(r):
        return {"q": _f(r, Tq, Hq, D).astype(type), "k": _f(r, Tk, Hkv, D).astype(type),
                "v": _f(r, Tk, Hkv, Dv).astype(type), "puits": _f(r, Hq), "masque": _f(r, Hq, Tq, Tk)}
    return f


def _att_q8(F, E):
    n, Hkv, D = E["k"].shape
    pos = F.entree(np.arange(n, dtype=np.int32))
    K = F.set_rows(F.cache_kv(n + 4, Hkv * D, "q8_0"), pos, F.entree(E["k"].reshape(n, -1)))
    V = F.set_rows(F.cache_kv(n + 4, Hkv * E["v"].shape[2], "q8_0"), pos, F.entree(E["v"].reshape(n, -1)))
    K = F.reshape(F.vue(K, 0, 0, n), (n, Hkv, D))
    V = F.reshape(F.vue(V, 0, 0, n), (n, Hkv, E["v"].shape[2]))
    return F.attention(_e(F, E["q"]), K, V, echelle=D ** -0.5)


def _gdn_entrees(T=7, Hk=2, Hv=4, Dk=8, Dv=6, par_canal=False):
    def f(r):
        q = _f(r, T, Hk, Dk)
        k = _f(r, T, Hk, Dk)
        k /= np.linalg.norm(k, axis=-1, keepdims=True)
        g = -np.abs(_f(r, T, Hv, Dk) if par_canal else _f(r, T, Hv)) * 0.3
        return {"q": q, "k": k, "v": _f(r, T, Hv, Dv), "g": g.astype(np.float32),
                "beta": r.uniform(0.1, 0.9, (T, Hv)).astype(np.float32), "S": _f(r, Hv, Dk, Dv, echelle=0.1)}
    return f


def _gdn(F, E, **opts):
    return F.delta_a_porte(*(_e(F, E[c]) for c in ("q", "k", "v", "g", "beta", "S")), **opts)


def _experts_entrees(fg="Q8_0", fd="Q5_0", E_=6, Fi=64, D=64, T=5, k=2):
    def f(r):
        return {"x": _f(r, T, D), "gate": octets_aleatoires(r, fg, (E_, Fi, D)),
                "up": octets_aleatoires(r, fg, (E_, Fi, D)), "down": octets_aleatoires(r, fd, (E_, D, Fi)),
                "ids": np.stack([r.permutation(E_)[:k] for _ in range(T)]).astype(np.int32),
                "poids": r.uniform(0.1, 1.0, (T, k)).astype(np.float32), "formes": (fg, fd, E_, Fi, D)}
    return f


def _experts(F, E):
    fg, fd, E_, Fi, D = E["formes"]
    return (F.poids_octets(E["gate"], fg, (E_, Fi, D)), F.poids_octets(E["up"], fg, (E_, Fi, D)),
            F.poids_octets(E["down"], fd, (E_, D, Fi)))


def _moe(F, E, **opts):
    return F.moe(_e(F, E["x"]), _experts(F, E), _e(F, E["ids"]), _e(F, E["poids"]), **opts)


def _moe_arene(F, E):
    """Experts copiés dans trois arènes, dans le désordre : les ids du MoE sont des places, pas des numéros."""
    fg, fd, E_, Fi, D = E["formes"]
    places = np.random.default_rng(1).permutation(E_)            # expert e rangé à la place places[e]
    experts = []
    for cle, fmt, forme in (("gate", fg, (Fi, D)), ("up", fg, (Fi, D)), ("down", fd, (D, Fi))):
        brut = np.frombuffer(E[cle], np.uint8).reshape(E_, -1)
        arene = F.arene(brut.size, "cpu")
        for e in range(E_):
            F.ecrire(arene, int(places[e]) * brut.shape[1], brut[e])
        experts.append(F.poids_arene(arene, 0, fmt, (E_,) + forme))
    ids = places[E["ids"]].astype(np.int32)
    return F.moe(_e(F, E["x"]), experts, F.entree(ids), _e(F, E["poids"]))


def _faux_gguf(r):
    return FauxGguf({"general.architecture": "faux"}, {
        "blk.0.attn_q.weight": ("Q4_K", (8, 256), octets_aleatoires(r, "Q4_K", (8, 256))),
        "blk.0.attn_norm.weight": ("F32", (256,), octets_aleatoires(r, "F32", (256,))),
    })


def _cas() -> list[Cas]:
    c = []
    # données
    c.append(Cas("entree", "f32", lambda r: {"a": _f(r, 3, 5)}, lambda F, E: _e(F, E["a"]), "exact"))
    c.append(Cas("entree", "f16", lambda r: {"a": _f(r, 3, 5).astype(np.float16)}, lambda F, E: _e(F, E["a"]), "exact"))
    c.append(Cas("entree", "i32", lambda r: {"a": r.integers(-9, 9, (4, 3))}, lambda F, E: _e(F, E["a"]), "exact"))
    c.append(Cas("zeros", "f16", lambda r: {}, lambda F, E: F.zeros((2, 3), "f16"), "exact"))
    for t in ("f16", "bf16", "i32", "f32"):
        c.append(Cas("convertir", t, lambda r: {"a": _f(r, 4, 6, echelle=3)},
                     lambda F, E, t=t: F.convertir(_e(F, E["a"]), t), "exact"))
    c.append(Cas("copier", "", lambda r: {"a": _f(r, 4, 6)}, lambda F, E: F.copier(_e(F, E["a"])), "exact"))
    # poids
    c.append(Cas("poids", "faux GGUF, Poids", lambda r: {"g": _faux_gguf(r)},
                 lambda F, E: F.dense(F.poids(E["g"], "blk.0.attn_q.weight")), "exact"))
    c.append(Cas("poids", "faux GGUF, dense", lambda r: {"g": _faux_gguf(r)},
                 lambda F, E: F.poids(E["g"], "blk.0.attn_norm.weight", dense=True), "exact"))
    for fmt in FORMATS:
        c.append(Cas("poids_octets+dense", fmt, lambda r, fmt=fmt: {"o": octets_aleatoires(r, fmt, (3, 256))},
                     lambda F, E, fmt=fmt: F.dense(F.poids_octets(E["o"], fmt, (3, 256))), "exact"))
    c.append(Cas("dense", "tenseur", lambda r: {"a": _f(r, 3, 4)}, lambda F, E: F.dense(_e(F, E["a"])), "exact"))
    # produits
    for fmt in FORMATS:
        c.append(Cas("lin", fmt, lambda r, fmt=fmt: {"x": _f(r, 3, 256), "w": octets_aleatoires(r, fmt, (6, 256))},
                     lambda F, E, fmt=fmt: F.lin(_e(F, E["x"]), F.poids_octets(E["w"], fmt, (6, 256))), "poids",
                     (fmt,)))
    c.append(Cas("lin", "biais, poids en tenseur, x à 3 axes",
                 lambda r: {"x": _f(r, 2, 3, 16), "w": _f(r, 5, 16), "b": _f(r, 5)},
                 lambda F, E: F.lin(_e(F, E["x"]), _e(F, E["w"]), _e(F, E["b"]))))
    c.append(Cas("lin_id", "n = 1, Q4_0", lambda r: {"x": _f(r, 4, 1, 64), "w": octets_aleatoires(r, "Q4_0", (5, 7, 64)),
                                                     "ids": r.integers(0, 5, (4, 3)).astype(np.int32)},
                 lambda F, E: F.lin_id(_e(F, E["x"]), F.poids_octets(E["w"], "Q4_0", (5, 7, 64)), _e(F, E["ids"])),
                 "poids", ("Q4_0",)))
    c.append(Cas("lin_id", "n = k, tenseur", lambda r: {"x": _f(r, 4, 3, 8), "w": _f(r, 5, 7, 8),
                                                        "ids": r.integers(0, 5, (4, 3)).astype(np.int32)},
                 lambda F, E: F.lin_id(_e(F, E["x"]), _e(F, E["w"]), _e(F, E["ids"]))))
    c.append(Cas("matmul", "lots", lambda r: {"a": _f(r, 3, 4, 5), "b": _f(r, 3, 5, 2)},
                 lambda F, E: F.matmul(_e(F, E["a"]), _e(F, E["b"]))))
    c.append(Cas("matmul", "transposer_b, lot diffusé", lambda r: {"a": _f(r, 3, 4, 5), "b": _f(r, 1, 6, 5)},
                 lambda F, E: F.matmul(_e(F, E["a"]), _e(F, E["b"]), transposer_b=True)))
    # élément par élément
    deux = lambda r: {"a": _f(r, 3, 4, 5), "b": _f(r, 4, 5), "c": _f(r, 3, 1, 1)}
    c.append(Cas("add", "diffusion (4, 5)", deux, lambda F, E: F.add(_e(F, E["a"]), _e(F, E["b"]))))
    c.append(Cas("add", "nombre", deux, lambda F, E: F.add(_e(F, E["a"]), 0.25)))
    c.append(Cas("sub", "diffusion (3, 1, 1)", deux, lambda F, E: F.sub(_e(F, E["a"]), _e(F, E["c"]))))
    c.append(Cas("mul", "diffusion (4, 5)", deux, lambda F, E: F.mul(_e(F, E["a"]), _e(F, E["b"]))))
    c.append(Cas("div", "diviseur loin de 0", lambda r: {"a": _f(r, 3, 4), "b": r.uniform(0.5, 2, (4,)).astype(np.float32)},
                 lambda F, E: F.div(_e(F, E["a"]), _e(F, E["b"]))))
    c.append(Cas("scale", "", deux, lambda F, E: F.scale(_e(F, E["a"]), -1.5)))
    large = lambda r: {"a": _f(r, 4, 9, echelle=6)}
    for op in ("exp", "tanh", "sigmoid", "softplus", "silu", "relu"):
        c.append(Cas(op, "", large, lambda F, E, op=op: getattr(F, op)(_e(F, E["a"]))))
    c.append(Cas("sqrt", "", large, lambda F, E: F.sqrt(F.entree(np.abs(E["a"])))))
    for approx in ("tanh", "erf"):
        c.append(Cas("gelu", approx, large, lambda F, E, approx=approx: F.gelu(_e(F, E["a"]), approx)))
        c.append(Cas("geglu", approx, deux, lambda F, E, approx=approx: F.geglu(_e(F, E["a"]), _e(F, E["a"]), approx)))
    c.append(Cas("swiglu", "", lambda r: {"a": _f(r, 3, 8), "b": _f(r, 3, 8)},
                 lambda F, E: F.swiglu(_e(F, E["a"]), _e(F, E["b"]))))
    # réductions
    for op, axe in (("sum", 0), ("sum", -1), ("mean", 1), ("max", -1), ("softmax", -1), ("softmax", 0)):
        c.append(Cas(op, f"axe {axe}", lambda r: {"a": _f(r, 3, 4, 5, echelle=4)},
                     lambda F, E, op=op, axe=axe: getattr(F, op)(_e(F, E["a"]), axe)))
    # normes
    n = lambda r: {"x": _f(r, 3, 4, 16, echelle=3), "w": _f(r, 16), "w2": _f(r, 4, 16), "b": _f(r, 16)}
    c.append(Cas("rms_norm", "sans gain", n, lambda F, E: F.rms_norm(_e(F, E["x"]))))
    c.append(Cas("rms_norm", "gain", n, lambda F, E: F.rms_norm(_e(F, E["x"]), _e(F, E["w"]), eps=1e-5)))
    c.append(Cas("rms_norm", "1 + gain", n, lambda F, E: F.rms_norm(_e(F, E["x"]), _e(F, E["w"]), plus_un=True)))
    c.append(Cas("rms_norm", "gain par flux (4, 16)", n, lambda F, E: F.rms_norm(_e(F, E["x"]), _e(F, E["w2"]))))
    c.append(Cas("layer_norm", "gain et biais", n,
                 lambda F, E: F.layer_norm(_e(F, E["x"]), _e(F, E["w"]), _e(F, E["b"]))))
    for dans in (True, False):
        c.append(Cas("l2_norm", f"eps_dans_racine={dans}", n,
                     lambda F, E, dans=dans: F.l2_norm(_e(F, E["x"]), eps_dans_racine=dans)))
    # forme
    f3 = lambda r: {"a": _f(r, 3, 4, 6), "b": _f(r, 3, 2, 6)}
    c.append(Cas("reshape", "", f3, lambda F, E: F.reshape(_e(F, E["a"]), (4, -1)), "exact"))
    c.append(Cas("permute+contigu", "", f3, lambda F, E: F.contigu(F.permute(_e(F, E["a"]), (2, 0, 1))), "exact"))
    c.append(Cas("vue", "axe 1", f3, lambda F, E: F.vue(_e(F, E["a"]), 1, 1, 3), "exact"))
    c.append(Cas("concat", "axe 1", f3, lambda F, E: F.concat([_e(F, E["a"]), _e(F, E["b"])], 1), "exact"))
    for entrelace in (False, True):
        c.append(Cas("repeat", f"entrelace={entrelace}", f3,
                     lambda F, E, e=entrelace: F.repeat(_e(F, E["b"]), 3, 1, entrelace=e), "exact"))
    # indexation
    c.append(Cas("get_rows", "Poids Q6_K", lambda r: {"w": octets_aleatoires(r, "Q6_K", (9, 256)),
                                                    "ids": np.array([4, 0, 8, 4], np.int32)},
                 lambda F, E: F.get_rows(F.poids_octets(E["w"], "Q6_K", (9, 256)), _e(F, E["ids"])), "exact"))
    c.append(Cas("get_rows", "tenseur (2, 5, 3)", lambda r: {"a": _f(r, 2, 5, 3), "ids": np.array([1, 3], np.int32)},
                 lambda F, E: F.get_rows(_e(F, E["a"]), _e(F, E["ids"])), "exact"))
    lignes = lambda r: {"v": _f(r, 3, 64), "ids": r.permutation(8)[:3].astype(np.int32)}
    for t, tol in (("f32", "exact"), ("f16", "f16"), ("q8_0", "q8_0")):
        c.append(Cas("set_rows+cache_kv", t, lignes,
                     lambda F, E, t=t: F.set_rows(F.cache_kv(8, 64, t), _e(F, E["ids"]), _e(F, E["v"])), tol))
    egalites = lambda r: {"a": np.round(_f(r, 4, 12, echelle=1.5)).astype(np.float32)}     # beaucoup d'égalités
    c.append(Cas("top_k", "égalités", egalites, lambda F, E: F.top_k(_e(F, E["a"]), 5), "exact"))
    c.append(Cas("argmax", "égalités", egalites, lambda F, E: F.argmax(_e(F, E["a"])), "exact"))
    c.append(Cas("gather", "", lambda r: {"a": _f(r, 4, 9), "ids": r.integers(0, 9, (4, 3)).astype(np.int32)},
                 lambda F, E: F.gather(_e(F, E["a"]), _e(F, E["ids"]))))
    # positions
    rp = lambda r: {"x": _f(r, 6, 3, 16), "p": r.integers(0, 3000, 6).astype(np.int32),
                    "p4": r.integers(0, 50, (4, 6)).astype(np.int32), "ff": r.uniform(1, 4, 8).astype(np.float32)}
    c.append(Cas("rope", "normal, dims 12 < D", rp,
                 lambda F, E: F.rope(_e(F, E["x"]), _e(F, E["p"]), dims=12, mode="normal")))
    c.append(Cas("rope", "neox, base 1e6", rp,
                 lambda F, E: F.rope(_e(F, E["x"]), _e(F, E["p"]), dims=16, mode="neox", base=1e6)))
    c.append(Cas("rope", "neox, échelle et facteurs", rp,
                 lambda F, E: F.rope(_e(F, E["x"]), _e(F, E["p"]), dims=16, mode="neox", echelle=0.25,
                                     facteurs=_e(F, E["ff"]))))
    c.append(Cas("rope", "neox, x en f16", rp,
                 lambda F, E: F.rope(F.entree(E["x"].astype(np.float16)), _e(F, E["p"]), dims=16, mode="neox"), "f16"))
    c.append(Cas("rope", "multi (2, 3, 3, 0)", rp,
                 lambda F, E: F.rope(_e(F, E["x"]), _e(F, E["p4"]), dims=16, mode="multi", sections=(2, 3, 3, 0))))
    c.append(Cas("rope", "multi_entrelace (3, 2, 2, 1)", rp,
                 lambda F, E: F.rope(_e(F, E["x"]), _e(F, E["p4"]), dims=16, mode="multi_entrelace",
                                     sections=(3, 2, 2, 1))))
    c.append(Cas("rope", "vision (2, 2, 2, 2)", rp,
                 lambda F, E: F.rope(_e(F, E["x"]), _e(F, E["p4"]), dims=8, mode="vision", sections=(2, 2, 2, 2))))
    # attention
    c.append(Cas("attention", "causale, GQA 4/2", _att_entrees(6, 6),
                 lambda F, E: _attention(F, E, echelle=0.25)))
    c.append(Cas("attention", "2 requêtes au bout d'un cache de 9, fenêtre 3", _att_entrees(2, 9),
                 lambda F, E: _attention(F, E, echelle=0.25, fenetre=3)))
    c.append(Cas("attention", "puits et softcap, non causale", _att_entrees(5, 7),
                 lambda F, E: _attention(F, E, echelle=0.5, causale=False, softcap=2.0, puits=_e(F, E["puits"]))))
    c.append(Cas("attention", "masque additif (Hq, Tq, Tk)", _att_entrees(4, 6),
                 lambda F, E: _attention(F, E, echelle=0.25, masque=_e(F, E["masque"]))))
    c.append(Cas("attention", "cache circulaire (pos_k), fenêtre",
                 _att_entrees(3, 5),
                 lambda F, E: _attention(F, E, echelle=0.25, fenetre=4, pos_q=F.entree(np.array([7, 8, 9], np.int32)),
                                         pos_k=F.entree(np.array([5, 9, 6, 7, 8], np.int32)))))
    c.append(Cas("attention", "q, k, v en f16", _att_entrees(5, 5, type=np.float16),
                 lambda F, E: _attention(F, E, echelle=0.25), "f16"))
    c.append(Cas("attention+cache_kv", "K et V en q8_0", _att_entrees(3, 10, D=32, Dv=32), _att_q8, "q8_0"))
    # récurrences
    c.append(Cas("conv1d_causale", "K = 4", lambda r: {"x": _f(r, 6, 10), "etat": _f(r, 3, 10), "w": _f(r, 10, 4)},
                 lambda F, E: F.conv1d_causale(_e(F, E["x"]), _e(F, E["etat"]), _e(F, E["w"]))))
    c.append(Cas("delta_a_porte", "tuile", _gdn_entrees(), lambda F, E: _gdn(F, E, echelle=8 ** -0.5)))
    c.append(Cas("delta_a_porte", "entrelace", _gdn_entrees(), lambda F, E: _gdn(F, E, appariement="entrelace")))
    c.append(Cas("delta_a_porte", "porte par canal", _gdn_entrees(par_canal=True), lambda F, E: _gdn(F, E)))
    # MoE
    for T in (1, 5):
        c.append(Cas("somme_ponderee", f"T={T}", lambda r, T=T: {"y": _f(r, T, 4, 96), "w": _f(r, T, 4)},
                     lambda F, E: F.somme_ponderee(_e(F, E["y"]), _e(F, E["w"]))))
    c.append(Cas("moe", "silu, Q8_0 / Q5_0", _experts_entrees(), lambda F, E: _moe(F, E), "poids", ("Q8_0", "Q5_0")))
    c.append(Cas("moe", "gelu, IQ4_NL / Q4_1", _experts_entrees("IQ4_NL", "Q4_1"),
                 lambda F, E: _moe(F, E, activation="gelu"), "poids", ("IQ4_NL", "Q4_1")))
    c.append(Cas("moe", "gelu_erf, experts en tenseurs",
                 lambda r: {"x": _f(r, 4, 8), "g": _f(r, 3, 6, 8), "u": _f(r, 3, 6, 8), "d": _f(r, 3, 8, 6),
                            "ids": np.array([[0, 2], [1, 0], [2, 1], [0, 1]], np.int32), "p": _f(r, 4, 2)},
                 lambda F, E: F.moe(_e(F, E["x"]), [_e(F, E[c]) for c in "gud"], _e(F, E["ids"]), _e(F, E["p"]),
                                    activation="gelu_erf")))
    c.append(Cas("moe+arene+ecrire+poids_arene", "experts rangés dans des arènes", _experts_entrees(), _moe_arene,
                 "poids", ("Q8_0", "Q5_0")))
    # synchronisation, extensions
    c.append(Cas("calculer+calculer_async", "", lambda r: {"a": _f(r, 3, 4)},
                 lambda F, E: _calcule(F, F.exp(_e(F, E["a"])))))
    c.append(Cas("noyau", "repli", lambda r: {"a": _f(r, 3, 4)},
                 lambda F, E: F.noyau("inexistant_lumen", lambda a: F.silu(a))(_e(F, E["a"]))))
    c.append(Cas("rejouable", "cache écrit par set_rows, deux appels", lambda r: {"v": _f(r, 4, 32), "w": _f(r, 32)},
                 _rejoue))
    c.append(Cas("rappel_hote", "entrée calculée et entrée i32, sorties i32 et f32",
                 lambda r: {"a": _f(r, 3, 4), "ids": np.array([[2, 0], [1, 3], [0, 2]], np.int32)}, _rappel))
    return c


def _rappel_rang(sortie, a, ids):
    sortie[...] = np.argmax(a, axis=1)[:, None] + ids


def _rappel_choix(sortie, a, ids):
    sortie[...] = np.take_along_axis(a, ids, axis=1)


def _rappel(F, E):
    """F.rappel_hote lit une entrée calculée par le graphe (exp) et une entrée i32. Les rappels sont des fonctions du
    module : F-ggml n'en garde qu'une référence faible jusqu'au calcul."""
    a, ids = F.exp(_e(F, E["a"])), _e(F, E["ids"])
    return F.rappel_hote(_rappel_rang, [a, ids], (3, 2), "i32"), F.rappel_hote(_rappel_choix, [a, ids], (3, 2), "f32")


def _rejoue(F, E):
    """Une étape rejouée deux fois : écrit 2 lignes du cache (argument), lit une fenêtre fixe de 4 lignes."""
    def etape(cache, ids, v, w):
        cache = F.set_rows(cache, ids, v)
        return cache, F.sum(F.mul(F.vue(cache, 0, 0, 4), w), 0)

    g = F.rejouable(etape)
    c, w = F.cache_kv(8, 32, "f32"), _e(F, E["w"])
    c, s1 = g(c, F.entree(np.array([0, 1], np.int32)), _e(F, E["v"][:2]), w)
    c, s2 = g(c, F.entree(np.array([2, 3], np.int32)), _e(F, E["v"][2:]), w)
    return s1, s2, c


def _calcule(F, t):
    F.calculer_async(t)
    F.calculer(t)
    return t


CAS = _cas()
SANS_CAS = {"forme", "type_de", "vers_numpy", "type_activations"}    # servent à chaque comparaison


def _tolerance(cas: Cas, F: InterfaceCalcul) -> float:
    """Tolérance du cas pour ce backend : celle de son type, ou plus si le backend convertit les activations des
    produits par ces poids (TOLERANCES_ACTIVATIONS)."""
    tol = TOLERANCES[cas.tolerance]
    for fmt in cas.formats:
        tol = max(tol, TOLERANCES_ACTIVATIONS[F.type_activations(fmt)])
    return tol


def _resultats(F, sortie) -> list[tuple[np.ndarray, str, tuple]]:
    tenseurs = sortie if isinstance(sortie, tuple) else (sortie,)
    return [(F.vers_numpy(t), F.type_de(t), F.forme(t)) for t in tenseurs]


class TestParite(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.backends = _backends()

    def test_au_moins_la_reference(self):
        self.assertIn("numpy", [F.nom for F in self.backends])

    def test_operations_sur_tous_les_backends(self):
        for cas in CAS:
            E = cas.entrees(np.random.default_rng(GRAINE))
            attendu = _resultats(REF, cas.calcul(REF, E))
            for F in self.backends:
                with self.subTest(op=cas.nom, detail=cas.detail, backend=F.nom):
                    obtenu = _resultats(F, cas.calcul(F, E))
                    self.assertEqual(len(obtenu), len(attendu))
                    for (o, to, fo), (a, ta, fa) in zip(obtenu, attendu):
                        self.assertEqual(fo, fa, "forme")
                        self.assertEqual(to, ta, "type")
                        ecart = _ecart(o, a)
                        self.assertLessEqual(ecart, _tolerance(cas, F), f"écart relatif {ecart:.3g}")

    def test_realisations_generiques(self):
        """swiglu, geglu et moe de l'interface (écrits avec les autres opérations) = ceux du backend."""
        r = np.random.default_rng(GRAINE)
        a, b = _f(r, 3, 8), _f(r, 3, 8)
        E = _experts_entrees()(r)
        for F in self.backends:
            with self.subTest(backend=F.nom):
                for gen, propre in ((InterfaceCalcul.swiglu(F, _e(F, a), _e(F, b)), F.swiglu(_e(F, a), _e(F, b))),
                                    (InterfaceCalcul.geglu(F, _e(F, a), _e(F, b), "erf"),
                                     F.geglu(_e(F, a), _e(F, b), "erf"))):
                    self.assertLessEqual(_ecart(F.vers_numpy(gen), F.vers_numpy(propre)), TOLERANCES["f32"])
                for act in ("silu", "gelu", "gelu_erf"):
                    args = (_e(F, E["x"]), _experts(F, E), _e(F, E["ids"]), _e(F, E["poids"]))
                    gen = InterfaceCalcul.moe(F, *args, activation=act)
                    self.assertLessEqual(_ecart(F.vers_numpy(gen), F.vers_numpy(F.moe(*args, activation=act))),
                                         TOLERANCES["f32"], act)

    def test_toutes_les_operations_ont_un_cas(self):
        operations = {n for n in dir(InterfaceCalcul) if not n.startswith("_") and callable(getattr(InterfaceCalcul, n))}
        couvertes = {op for cas in CAS for op in cas.nom.split("+")} | SANS_CAS
        self.assertEqual(operations - couvertes, set(), "opérations de F sans cas de parité")
        self.assertEqual(couvertes - operations, set(), "cas pour des opérations qui n'existent pas")


# ---------------------------------------------------------------------------------------------------------------
# Justesse de la référence contre des formules indépendantes

def attention_a_la_main(Q, K, V, echelle, causale=True, fenetre=None, puits=None, softcap=None, masque=None,
                        pq=None, pk=None) -> np.ndarray:
    """Boucles Python sur têtes, requêtes et clés ; softmax écrit à la main (math.exp), en float64."""
    Tq, Hq, _ = Q.shape
    Tk, Hkv, Dv = V.shape
    groupe = Hq // Hkv
    pq = list(range(Tk - Tq, Tk)) if pq is None else list(pq)
    pk = list(range(Tk)) if pk is None else list(pk)
    O = np.zeros((Tq, Hq, Dv))
    for h in range(Hq):
        for i in range(Tq):
            scores, valeurs = [], []
            for j in range(Tk):
                if causale and pk[j] > pq[i]:
                    continue
                if fenetre is not None and pq[i] - pk[j] >= fenetre:
                    continue
                s = echelle * sum(float(Q[i, h, d]) * float(K[j, h // groupe, d]) for d in range(Q.shape[2]))
                if softcap:
                    s = softcap * math.tanh(s / softcap)
                if masque is not None:
                    s += float(masque[h, i, j] if masque.ndim == 3 else masque[i, j])
                if s == -math.inf:
                    continue
                scores.append(s)
                valeurs.append(V[j, h // groupe].astype(np.float64))
            if puits is not None:
                scores.append(float(puits[h]))
                valeurs.append(np.zeros(Dv))
            if not scores:
                continue                                      # ne voit rien : 0
            m = max(scores)
            w = [math.exp(s - m) for s in scores]
            O[i, h] = sum(wi * vi for wi, vi in zip(w, valeurs)) / sum(w)
    return O


def _tourner_moitie(x):
    m = x.shape[-1] // 2
    return np.concatenate([-x[..., m:], x[..., :m]], axis=-1)


def rope_qwen2vl_texte(X, P3, sections, dims, base):
    """RoPE multi-sections de Qwen2-VL (transformers, apply_multimodal_rotary_pos_emb) : cos et sin de chaque
    composante, puis découpage [s0, s1, s2, s0, s1, s2] et choix de la composante i mod 3 pour chaque morceau."""
    inv = base ** (-np.arange(0, dims, 2) / dims)
    emb = np.concatenate([P3[:, :, None] * inv] * 2, axis=-1)                   # (3, T, dims)
    morceaux, debut = [], 0
    for i, s in enumerate(list(sections) * 2):
        morceaux.append(emb[i % 3, :, debut : debut + s])
        debut += s
    angle = np.concatenate(morceaux, axis=-1)[:, None, :]                       # (T, 1, dims)
    xr = X[..., :dims]
    return np.concatenate([xr * np.cos(angle) + _tourner_moitie(xr) * np.sin(angle), X[..., dims:]], axis=-1)


def rope_qwen3vl_entrelace(X, P3, sections, dims, base):
    """RoPE multi-sections entrelacée de Qwen3-VL (transformers, apply_interleaved_mrope) : fréquences de t, puis
    celles de h aux paires 1, 4, 7… (< 3·s_h) et celles de w aux paires 2, 5, 8… (< 3·s_w)."""
    inv = base ** (-np.arange(0, dims, 2) / dims)
    f = P3[:, :, None] * inv                                                     # (3, T, dims/2)
    g = f[0].copy()
    g[:, 1 : 3 * sections[1] : 3] = f[1][:, 1 : 3 * sections[1] : 3]
    g[:, 2 : 3 * sections[2] : 3] = f[2][:, 2 : 3 * sections[2] : 3]
    angle = np.concatenate([g, g], axis=-1)[:, None, :]
    xr = X[..., :dims]
    return np.concatenate([xr * np.cos(angle) + _tourner_moitie(xr) * np.sin(angle), X[..., dims:]], axis=-1)


def rope_vision_qwen2vl(X, ph, pw, base):
    """RoPE 2D de l'encodeur de vision de Qwen2-VL (VisionRotaryEmbedding) : dim = D/2, fréquences des lignes puis
    des colonnes, emb = [freqs, freqs], rotation par moitiés sur toute la tête."""
    D = X.shape[-1]
    dim = D // 2
    inv = 1.0 / base ** (np.arange(0, dim, 2) / dim)
    freqs = np.concatenate([ph[:, None] * inv, pw[:, None] * inv], axis=1)
    angle = np.concatenate([freqs, freqs], axis=1)[:, None, :]
    return X * np.cos(angle) + _tourner_moitie(X) * np.sin(angle)


def gdn_pas_a_pas(Q, K, V, G, B, S0, echelle=1.0, appariement="tuile"):
    """Règle delta à porte, jeton par jeton et tête par tête, avec des produits extérieurs (docs/attention.md § 4.4)."""
    T, Hk, _ = Q.shape
    Hv = V.shape[1]
    S = S0.astype(np.float64).copy()
    O = np.zeros((T, Hv, V.shape[2]))
    for t in range(T):
        for j in range(Hv):
            kap = j % Hk if appariement == "tuile" else j // (Hv // Hk)
            gam = np.exp(np.float64(G[t, j]) if G.ndim == 2 else G[t, j].astype(np.float64))
            Sj = S[j] * gam if np.ndim(gam) == 0 else np.diag(gam) @ S[j]
            k = K[t, kap].astype(np.float64)
            Sj = Sj + float(B[t, j]) * np.outer(k, V[t, j] - Sj.T @ k)
            O[t, j] = Sj.T @ (echelle * Q[t, kap].astype(np.float64))
            S[j] = Sj
    return O, S


class TestReference(unittest.TestCase):
    F = REF

    def proche(self, obtenu, attendu, tol=TOL_REFERENCE, message=""):
        ecart = _ecart(obtenu, attendu)
        self.assertLessEqual(ecart, tol, f"{message} : écart relatif {ecart:.3g}")

    # ---------- attention

    def test_attention_contre_softmax_a_la_main(self):
        F, r = self.F, np.random.default_rng(GRAINE)
        Q, K, V = _f(r, 4, 4, 8), _f(r, 7, 2, 8), _f(r, 7, 2, 5)
        puits, masque = _f(r, 4), _f(r, 4, 4, 7)
        masque[1, 2, :5] = -np.inf
        configs = [
            ("causale", dict(echelle=0.3)),
            ("fenêtre 2", dict(echelle=0.3, fenetre=2)),
            ("non causale, puits, softcap", dict(echelle=0.7, causale=False, puits=puits, softcap=1.5)),
            ("masque additif avec −inf", dict(echelle=0.3, masque=masque)),
            ("positions données, cache circulaire", dict(echelle=0.3, fenetre=5, pq=np.array([10, 11, 12, 13]),
                                                         pk=np.array([7, 8, 9, 10, 11, 5, 6]))),
            ("une requête ne voit rien", dict(echelle=0.3, pq=np.array([-1, 3, 4, 6]))),
            ("puits seul pour une requête aveugle", dict(echelle=0.3, puits=puits, pq=np.array([-1, 3, 4, 6]))),
        ]
        for nom, c in configs:
            with self.subTest(nom):
                attendu = attention_a_la_main(Q, K, V, **c)
                opts = dict(c)
                pq, pk = opts.pop("pq", None), opts.pop("pk", None)
                for cle in ("puits", "masque"):
                    if cle in opts:
                        opts[cle] = F.entree(opts[cle])
                obtenu = F.attention(F.entree(Q), F.entree(K), F.entree(V),
                                     pos_q=None if pq is None else F.entree(pq.astype(np.int32)),
                                     pos_k=None if pk is None else F.entree(pk.astype(np.int32)), **opts)
                self.proche(obtenu, attendu, message=nom)
        aveugle = F.attention(F.entree(Q), F.entree(K), F.entree(V), echelle=0.3,
                              pos_q=F.entree(np.array([-1, 3, 4, 6], np.int32)))
        self.assertTrue(np.array_equal(F.vers_numpy(aveugle)[0], np.zeros((4, 5), np.float32)))

    # ---------- rope

    def test_rope_normal_et_neox_contre_les_complexes(self):
        F, r = self.F, np.random.default_rng(GRAINE)
        X, P = _f(r, 5, 3, 12), r.integers(0, 5000, 5)
        ff = r.uniform(1, 3, 4).astype(np.float32).astype(np.float64)      # les facteurs passent à F en float32
        for mode in ("normal", "neox"):
            for echelle, facteurs in ((1.0, None), (0.5, ff)):
                with self.subTest(mode=mode, echelle=echelle):
                    dims, n = 8, 4
                    theta = 10000.0 ** (-2 * np.arange(n) / dims) * echelle / (1.0 if facteurs is None else facteurs)
                    rot = np.exp(1j * P[:, None, None] * theta)                            # (T, 1, n)
                    if mode == "normal":
                        z = X[..., 0:dims:2] + 1j * X[..., 1:dims:2]
                    else:
                        z = X[..., :n] + 1j * X[..., n:dims]
                    z = z * rot
                    attendu = X.astype(np.float64).copy()
                    if mode == "normal":
                        attendu[..., 0:dims:2], attendu[..., 1:dims:2] = z.real, z.imag
                    else:
                        attendu[..., :n], attendu[..., n:dims] = z.real, z.imag
                    obtenu = F.rope(F.entree(X), F.entree(P.astype(np.int32)), dims=dims, mode=mode, echelle=echelle,
                                    facteurs=None if facteurs is None else F.entree(facteurs.astype(np.float32)))
                    self.proche(obtenu, attendu, message=mode)
                    self.assertTrue(np.array_equal(F.vers_numpy(obtenu)[..., dims:], X[..., dims:]))

    def test_rope_ne_depend_que_de_l_ecart_des_positions(self):
        F, r = self.F, np.random.default_rng(GRAINE)
        q, k = _f(r, 1, 2, 16), _f(r, 1, 2, 16)

        def produit(m, n):
            a = F.vers_numpy(F.rope(F.entree(q), F.entree(np.array([m], np.int32)), dims=16, mode="neox"))
            b = F.vers_numpy(F.rope(F.entree(k), F.entree(np.array([n], np.int32)), dims=16, mode="neox"))
            return (a.astype(np.float64) * b).sum(-1)

        self.proche(produit(17, 5), produit(117, 105), tol=1e-5)

    def test_rope_multi_contre_qwen2vl(self):
        F, r = self.F, np.random.default_rng(GRAINE)
        X, P3 = _f(r, 6, 2, 20), r.integers(0, 80, (3, 6))
        sections, dims = (3, 2, 3), 16
        P4 = np.concatenate([P3, P3[:1]]).astype(np.int32)
        obtenu = F.rope(F.entree(X), F.entree(P4), dims=dims, mode="multi", base=1e6, sections=sections + (0,))
        self.proche(obtenu, rope_qwen2vl_texte(X.astype(np.float64), P3, sections, dims, 1e6), message="multi")
        # positions (t, t, t, t) : exactement la RoPE neox du texte
        Pt = np.repeat(P3[:1], 4, axis=0).astype(np.int32)
        self.proche(F.rope(F.entree(X), F.entree(Pt), dims=dims, mode="multi", sections=(3, 2, 3, 0)),
                    F.rope(F.entree(X), F.entree(P3[0].astype(np.int32)), dims=dims, mode="neox"), message="neox")

    def test_rope_multi_entrelacee_contre_qwen3vl(self):
        F, r = self.F, np.random.default_rng(GRAINE)
        X, P3 = _f(r, 6, 2, 32), r.integers(0, 80, (3, 6))
        sections = (6, 5, 5)                                       # 16 paires, comme [24, 20, 20] pour 64 paires
        P4 = np.concatenate([P3, P3[:1]]).astype(np.int32)        # e = t : transformers n'a que t, h, w
        obtenu = F.rope(F.entree(X), F.entree(P4), dims=32, mode="multi_entrelace", base=5e6, sections=sections + (0,))
        self.proche(obtenu, rope_qwen3vl_entrelace(X.astype(np.float64), P3, sections, 32, 5e6))

    def test_rope_vision_contre_qwen2vl(self):
        F, r = self.F, np.random.default_rng(GRAINE)
        X, ph, pw = _f(r, 6, 3, 16), r.integers(0, 30, 6), r.integers(0, 30, 6)
        attendu = rope_vision_qwen2vl(X.astype(np.float64), ph, pw, 10000.0)
        P4 = np.stack([ph, pw, ph, pw]).astype(np.int32)
        for sections in ((4, 4, 0, 0), (4, 4, 4, 4)):              # (4, 4, 4, 4) : forme de clip.cpp, même résultat
            with self.subTest(sections=sections):
                self.proche(F.rope(F.entree(X), F.entree(P4), dims=8, mode="vision", sections=sections), attendu)

    # ---------- récurrences

    def test_delta_a_porte_contre_boucle_pas_a_pas(self):
        F = self.F
        for appariement in ("tuile", "entrelace"):
            for par_canal in (False, True):
                with self.subTest(appariement=appariement, par_canal=par_canal):
                    E = _gdn_entrees(T=9, par_canal=par_canal)(np.random.default_rng(GRAINE))
                    o, S = _gdn(F, E, echelle=0.7, appariement=appariement)
                    o_ref, S_ref = gdn_pas_a_pas(E["q"], E["k"], E["v"], E["g"], E["beta"], E["S"], 0.7, appariement)
                    self.proche(o, o_ref, message="sortie")
                    self.proche(S, S_ref, message="état")

    def test_delta_a_porte_lecture_en_un_passage(self):
        """Forme du noyau Metal (blocs/gdn.py) : o = γ·Sᵀq + β·(k·q)·err, err = v − γ·Sᵀk, sur l'ancien état."""
        F = self.F
        E = _gdn_entrees(T=1)(np.random.default_rng(GRAINE))
        o, _ = _gdn(F, E)
        kap = np.arange(4) % 2
        S, k, q = E["S"].astype(np.float64), E["k"][0, kap].astype(np.float64), E["q"][0, kap].astype(np.float64)
        gam, beta = np.exp(E["g"][0].astype(np.float64)), E["beta"][0].astype(np.float64)
        err = E["v"][0] - gam[:, None] * np.einsum("jkv,jk->jv", S, k)
        attendu = gam[:, None] * np.einsum("jkv,jk->jv", S, q) + (beta * (k * q).sum(-1))[:, None] * err
        self.proche(F.vers_numpy(o)[0], attendu)

    def test_recurrences_par_morceaux(self):
        """Découper la séquence en passant l'état donne le même résultat (lecture du prompt par morceaux)."""
        F = self.F
        E = _gdn_entrees(T=10)(np.random.default_rng(GRAINE))
        o, S = _gdn(F, E)
        coupe = {c: (E[c][:4], E[c][4:]) for c in ("q", "k", "v", "g", "beta")}
        o1, S1 = F.delta_a_porte(*(F.entree(coupe[c][0]) for c in ("q", "k", "v", "g", "beta")), F.entree(E["S"]))
        o2, S2 = F.delta_a_porte(*(F.entree(coupe[c][1]) for c in ("q", "k", "v", "g", "beta")), S1)
        self.proche(np.concatenate([F.vers_numpy(o1), F.vers_numpy(o2)]), o, tol=1e-6)
        self.proche(S2, S, tol=1e-6)
        r = np.random.default_rng(GRAINE)
        x, etat, w = _f(r, 9, 6), np.zeros((3, 6), np.float32), _f(r, 6, 4)
        y, e = F.conv1d_causale(F.entree(x), F.entree(etat), F.entree(w))
        y1, e1 = F.conv1d_causale(F.entree(x[:2]), F.entree(etat), F.entree(w))
        y2, e2 = F.conv1d_causale(F.entree(x[2:]), e1, F.entree(w))
        self.proche(np.concatenate([F.vers_numpy(y1), F.vers_numpy(y2)]), y)
        self.assertTrue(np.array_equal(F.vers_numpy(e2), F.vers_numpy(e)))

    def test_conv1d_causale_contre_convolve(self):
        F, r = self.F, np.random.default_rng(GRAINE)
        x, etat, w = _f(r, 7, 5), _f(r, 3, 5), _f(r, 5, 4)
        y, nouvel = F.conv1d_causale(F.entree(x), F.entree(etat), F.entree(w))
        X = np.concatenate([etat, x]).astype(np.float64)
        attendu = np.stack([np.convolve(X[:, c], w[c, ::-1].astype(np.float64), mode="valid") for c in range(5)], 1)
        self.proche(y, attendu)
        self.assertTrue(np.array_equal(F.vers_numpy(nouvel), x[-3:]))

    # ---------- poids, produits, MoE

    def test_lin_et_get_rows_pour_tous_les_formats(self):
        F, r = self.F, np.random.default_rng(GRAINE)
        for fmt in FORMATS:
            with self.subTest(fmt):
                brut = octets_aleatoires(r, fmt, (6, 256))
                W = decoder(fmt, brut).reshape(6, 256)
                p = F.poids_octets(brut, fmt, (6, 256))
                self.assertEqual((F.forme(p), F.type_de(p)), ((6, 256), fmt))
                x, b = _f(r, 3, 256), _f(r, 6)
                self.proche(F.lin(F.entree(x), p, F.entree(b)), x.astype(np.float64) @ W.T + b)
                lignes = F.vers_numpy(F.get_rows(p, F.entree(np.array([5, 1, 5], np.int32))))
                self.assertTrue(np.array_equal(lignes.view(np.uint32), W[[5, 1, 5]].view(np.uint32)))
                self.assertTrue(np.array_equal(F.vers_numpy(F.dense(p)).view(np.uint32), W.view(np.uint32)))

    def test_poids_depuis_un_gguf(self):
        """Les dims du GGUF (ne0 d'abord) donnent la forme retournée ; les octets ne sont pas copiés."""
        F, r = self.F, np.random.default_rng(GRAINE)
        g = _faux_gguf(r)
        p = F.poids(g, "blk.0.attn_q.weight")
        self.assertEqual(p.forme, (8, 256))
        attendu = decoder("Q4_K", g.octets("blk.0.attn_q.weight")).reshape(8, 256)
        self.assertTrue(np.array_equal(F.vers_numpy(F.dense(p)), attendu))
        n = F.poids(g, "blk.0.attn_norm.weight", dense=True)
        self.assertEqual((F.forme(n), F.type_de(n)), ((256,), "f32"))
        with self.assertRaises(ValueError):
            F.poids_octets(g.octets("blk.0.attn_q.weight"), "Q4_K", (8, 128))       # taille fausse

    def test_moe_contre_boucle(self):
        F = self.F
        E = _experts_entrees()(np.random.default_rng(GRAINE))
        fg, fd, E_, Fi, D = E["formes"]
        G = decoder(fg, E["gate"]).reshape(E_, Fi, D).astype(np.float64)
        U = decoder(fg, E["up"]).reshape(E_, Fi, D).astype(np.float64)
        Dn = decoder(fd, E["down"]).reshape(E_, D, Fi).astype(np.float64)
        acts = {"silu": lambda z: z / (1 + np.exp(-z)),
                "gelu": lambda z: 0.5 * z * (1 + np.tanh(math.sqrt(2 / math.pi) * (z + 0.044715 * z ** 3))),
                "gelu_erf": lambda z: np.array([0.5 * v * (1 + math.erf(v / math.sqrt(2))) for v in z])}
        for act, fn in acts.items():
            with self.subTest(act):
                attendu = np.zeros((E["x"].shape[0], D))
                for t, x in enumerate(E["x"].astype(np.float64)):
                    for e, w in zip(E["ids"][t], E["poids"][t]):
                        attendu[t] += w * (Dn[e] @ (fn(G[e] @ x) * (U[e] @ x)))
                self.proche(_moe(F, E, activation=act), attendu)
                self.proche(_moe_arene(F, E) if act == "silu" else _moe(F, E, activation=act), attendu,
                            message="arène")

    # ---------- normes, éléments, indexation, cache

    def test_normes(self):
        F, r = self.F, np.random.default_rng(GRAINE)
        x, w, b = _f(r, 3, 16, echelle=4).astype(np.float64), _f(r, 16), _f(r, 16)
        rms = x / np.sqrt((x ** 2).mean(-1, keepdims=True) + 1e-6)
        self.proche(F.rms_norm(F.entree(x), F.entree(w)), rms * w)
        self.proche(F.rms_norm(F.entree(x), F.entree(w), plus_un=True), rms * (1 + w.astype(np.float64)))
        mu, var = x.mean(-1, keepdims=True), x.var(-1, keepdims=True)
        self.proche(F.layer_norm(F.entree(x), F.entree(w), F.entree(b)), (x - mu) / np.sqrt(var + 1e-5) * w + b)
        n2 = np.linalg.norm(x, axis=-1, keepdims=True)
        self.proche(F.l2_norm(F.entree(x), eps=1e-6), x / np.sqrt(n2 ** 2 + 1e-6))
        petit = np.full((1, 4), 1e-5, np.float32)
        self.proche(F.l2_norm(F.entree(petit), eps=1e-3, eps_dans_racine=False), petit / 1e-3)

    def test_fonctions_contre_math(self):
        F = self.F
        x = np.linspace(-30, 30, 61).astype(np.float32)
        un = lambda f: np.array([f(float(v)) for v in x])
        self.proche(F.gelu(F.entree(x), "erf"), un(lambda v: 0.5 * v * (1 + math.erf(v / math.sqrt(2)))))
        self.proche(F.softplus(F.entree(x)), un(lambda v: max(v, 0) + math.log1p(math.exp(-abs(v)))))
        self.proche(F.sigmoid(F.entree(x)), un(lambda v: 1 / (1 + math.exp(-v))))
        s = F.vers_numpy(F.softmax(F.entree(np.array([[1.0, 2.0, -np.inf, 3.0]], np.float32))))
        e = [math.exp(v - 3) for v in (1, 2, 3)]
        self.proche(s, [[e[0] / sum(e), e[1] / sum(e), 0.0, e[2] / sum(e)]])

    def test_top_k_et_argmax_egalites(self):
        F = self.F
        x = F.entree(np.array([[1, 3, 3, 2, 3], [0, 0, 0, 0, 0]], np.float32))
        self.assertEqual(F.vers_numpy(F.top_k(x, 3)).tolist(), [[1, 2, 4], [0, 1, 2]])
        self.assertEqual(F.vers_numpy(F.argmax(x)).tolist(), [1, 0])
        self.assertEqual(F.type_de(F.top_k(x, 3)), "i32")

    def test_convertir(self):
        F = self.F
        x = np.array([1 + 2 ** -8, 1 + 3 * 2 ** -8, -2.5, 65520.0, 1e-8], np.float32)
        t = F.convertir(F.entree(x), "bf16")
        bf = F.vers_numpy(t)
        self.assertEqual(bf[:3].tolist(), [1.0, 1 + 2 ** -6, -2.5])                    # égalité au pair
        # le type suit les opérations de forme ; une opération de calcul rend du f32
        self.assertEqual([F.type_de(a) for a in (t, F.reshape(t, (5, 1)), F.vue(t, 0, 1, 3), F.copier(t),
                                                 F.concat([t, t]), F.repeat(t, 2, 0), F.exp(t))],
                         ["bf16"] * 6 + ["f32"])
        self.assertEqual(F.type_de(F.entree(x, "bf16")), "bf16")
        self.assertEqual(F.vers_numpy(F.convertir(F.entree(x), "f16")).tolist()[3], math.inf)
        self.assertEqual(F.vers_numpy(F.convertir(F.entree(np.array([-1.7, 2.9], np.float32)), "i32")).tolist(), [-1, 2])

    def test_cache_q8_0_contre_le_decodeur(self):
        F, r = self.F, np.random.default_rng(GRAINE)
        v = _f(r, 3, 64, echelle=2)
        v[1, :32] = 0                                                                     # bloc nul : d = 0
        cache = F.set_rows(F.cache_kv(5, 64, "q8_0"), F.entree(np.array([4, 0, 2], np.int32)), F.entree(v))
        self.assertEqual(F.type_de(cache), "q8_0")
        lu = F.vers_numpy(cache)
        attendu = decoder("Q8_0", quantifier_q8_0(v)).reshape(3, 64)
        self.assertTrue(np.array_equal(lu[[4, 0, 2]], attendu))
        self.assertTrue(np.array_equal(lu[[1, 3]], np.zeros((2, 64), np.float32)))
        self.assertLess(_ecart(lu[[4, 0, 2]], v), 1 / 127)
        f16 = F.set_rows(F.cache_kv(5, 64, "f16"), F.entree(np.array([3], np.int32)), F.entree(v[:1]))
        self.assertTrue(np.array_equal(F.vers_numpy(f16)[3], v[0].astype(np.float16)))

    def test_copier_est_independant(self):
        F = self.F
        cache = F.cache_kv(4, 32, "q8_0")
        copie = F.copier(cache)
        F.set_rows(cache, F.entree(np.array([1], np.int32)), F.entree(np.ones((1, 32), np.float32)))
        self.assertEqual(float(np.abs(F.vers_numpy(copie)).max()), 0.0)
        self.assertEqual(F.type_de(copie), "q8_0")

    def test_rigueur_comme_ggml(self):
        """numpy_ref refuse ce que ggml refuserait : une architecture qui passe ici passe aussi sur F-ggml."""
        F, r = self.F, np.random.default_rng(GRAINE)
        a = F.entree(_f(r, 3, 4))
        with self.assertRaises(ValueError):
            F.reshape(F.permute(a, (1, 0)), (12,))                              # vue non contiguë
        F.reshape(F.contigu(F.permute(a, (1, 0))), (12,))
        with self.assertRaises(ValueError):
            F.add(F.entree(_f(r, 4)), a)                                         # b agrandirait a
        with self.assertRaises(ValueError):
            F.rope(F.entree(_f(r, 2, 1, 12)), F.entree(np.zeros((4, 2), np.int32)), dims=8, mode="vision",
                   sections=(2, 2, 0, 0))                                        # D ≠ 2·dims
        q = F.entree(_f(r, 2, 2, 4))
        with self.assertRaises(ValueError):
            F.attention(q, q, q, echelle=1.0, causale=False, fenetre=2)          # fenêtre sans causalité
        with self.assertRaises(ValueError):
            F.set_rows(F.cache_kv(4, 32), F.entree(np.array([1, 1], np.int32)), F.entree(_f(r, 2, 32)))
        with self.assertRaises(TypeError):
            F.add(F.poids_octets(octets_aleatoires(r, "Q8_0", (1, 32)), "Q8_0", (1, 32)), 1.0)


# ---------------------------------------------------------------------------------------------------------------
# Choix du backend

class TestChoix(unittest.TestCase):
    def test_lumen_calcul(self):
        self.assertEqual(calcul.choisir({"LUMEN_CALCUL": " NumPy "}), "numpy")
        with self.assertRaises(calcul.CalculIndisponible):
            calcul.choisir({"LUMEN_CALCUL": "cuda-maison"})
        import platform
        mac_arm = platform.system() == "Darwin" and platform.machine() == "arm64"
        self.assertEqual(calcul.choisir({}), "mlx" if mac_arm else "ggml-cpu")

    def test_charger_et_disponibles(self):
        self.assertIs(calcul.charger("numpy"), calcul.charger("numpy"))
        self.assertIsInstance(calcul.charger("numpy"), InterfaceCalcul)
        self.assertIn("numpy", calcul.disponibles())
        self.assertTrue(all(calcul.BACKENDS[n].puce == "cpu" for n in calcul.disponibles()))
        with self.assertRaises(calcul.CalculIndisponible):
            calcul.charger("inconnu")
        for nom in calcul.connus():
            if not calcul.disponible(nom):                       # jamais charger un backend présent : MLX, la puce
                with self.subTest(nom), self.assertRaises(calcul.CalculIndisponible):
                    calcul.charger(nom)

    def test_interface_complete_exigee(self):
        class Incomplet(InterfaceCalcul):
            def entree(self, a, type=None):
                return a

        with self.assertRaises(TypeError):
            Incomplet()

    def test_aucun_import_de_mlx(self):
        """La partie commune et la référence s'importent et calculent sans MLX (processus à part : d'autres tests
        du moteur importent MLX dans le même processus)."""
        code = ("import sys, numpy as np\n"
                "from lumen_moteur import calcul, architectures\n"
                "F = calcul.charger('numpy'); calcul.disponibles(puce=True); calcul.choisir()\n"
                "F.lin(F.entree(np.ones((1, 32), np.float32)), F.entree(np.ones((2, 32), np.float32)))\n"
                "try:\n    architectures.classe('llama')\nexcept architectures.ArchitectureInconnue:\n    pass\n"
                "print(sorted(m for m in sys.modules if m == 'mlx' or m.startswith('mlx.')))\n")
        sortie = subprocess.run([sys.executable, "-c", code], cwd=MOTEUR, capture_output=True, text=True, timeout=120)
        self.assertEqual(sortie.returncode, 0, sortie.stderr)
        self.assertEqual(sortie.stdout.strip(), "[]")


# ---------------------------------------------------------------------------------------------------------------
# Protocole Architecture, avec une architecture jouet écrite contre F

JOUET = "jouet-lumen"


class Jouet(A.Architecture):
    """
    Architecture jouet, écrite uniquement contre F : plongements Q8_0 ; couches paires : attention GQA (RoPE neox,
    cache KV écrit par set_rows, lu par vue) ; couches impaires : Gated DeltaNet (convolution causale, normes L2,
    règle delta) ; FFN SwiGLU partout ; norme finale et tête. Sert à vérifier que F suffit pour écrire une
    architecture à états, et le contrat d'Architecture qu'attend le générateur.
    """

    def charger(self, gguf, F, plan=None):
        self.F, self.plan = F, plan or A.Plan()
        m, a = gguf.meta, gguf.meta["general.architecture"]
        self.chemin = "faux.gguf"
        self.contexte_max, self.vocabulaire = int(m[f"{a}.context_length"]), int(m[f"{a}.vocab_size"])
        self.n = int(m[f"{a}.block_count"])
        self.H, self.Hkv, self.Dt = 4, 2, 16
        self.Hk, self.Hv, self.Dk, self.Dv = 2, 4, 16, 16
        self.emb = F.poids(gguf, "token_embd.weight")
        self.sortie, self.norme = F.poids(gguf, "output.weight"), F.poids(gguf, "output_norm.weight", dense=True)
        self.couches = []
        for l in range(self.n):
            p = {}
            for nom, t in gguf.tenseurs.items():
                if nom.startswith(f"blk.{l}."):
                    cle = nom[len(f"blk.{l}."):].removesuffix(".weight")
                    p[cle] = F.poids(gguf, nom, dense=len(t.dims) == 1 or cle == "ssm_conv1d")
            self.couches.append(p)

    def etat_neuf(self):
        F, cap = self.F, min(self.plan.contexte, self.contexte_max)
        couches = []
        for l in range(self.n):
            if l % 2 == 0:
                couches.append({"K": F.cache_kv(cap, self.Hkv * self.Dt, self.plan.type_kv),
                                "V": F.cache_kv(cap, self.Hkv * self.Dt, self.plan.type_kv)})
            else:
                C = 2 * self.Hk * self.Dk + self.Hv * self.Dv
                couches.append({"conv": F.zeros((3, C)), "S": F.zeros((self.Hv, self.Dk, self.Dv))})
        return A.EtatCouches(F, couches)

    def avancer(self, ids, etat, images=None, *, tous_les_logits=False):
        if images:
            raise ValueError("le jouet ne lit pas d'images")
        F, T, p0 = self.F, len(ids), etat.longueur
        x = F.get_rows(self.emb, F.entree(np.asarray(ids, np.int32)))
        pos = F.entree(np.arange(p0, p0 + T, dtype=np.int32))
        for l, (p, c) in enumerate(zip(self.couches, etat.couches)):
            h = F.rms_norm(x, p["attn_norm"])
            if l % 2 == 0:
                H, Hkv, Dt, n = self.H, self.Hkv, self.Dt, p0 + T
                q = F.rope(F.reshape(F.lin(h, p["attn_q"]), (T, H, Dt)), pos, dims=Dt, mode="neox")
                k = F.rope(F.reshape(F.lin(h, p["attn_k"]), (T, Hkv, Dt)), pos, dims=Dt, mode="neox")
                c["K"] = F.set_rows(c["K"], pos, F.reshape(k, (T, Hkv * Dt)))
                c["V"] = F.set_rows(c["V"], pos, F.lin(h, p["attn_v"]))
                K = F.reshape(F.vue(c["K"], 0, 0, n), (n, Hkv, Dt))
                V = F.reshape(F.vue(c["V"], 0, 0, n), (n, Hkv, Dt))
                o = F.attention(q, K, V, echelle=Dt ** -0.5)
                y = F.lin(F.reshape(o, (T, H * Dt)), p["attn_output"])
            else:
                Hk, Hv, Dk, Dv = self.Hk, self.Hv, self.Dk, self.Dv
                u, c["conv"] = F.conv1d_causale(F.lin(h, p["ssm_in"]), c["conv"], p["ssm_conv1d"])
                u = F.silu(u)
                tete = lambda a, b, H_, D_: F.reshape(F.contigu(F.vue(u, 1, a, b)), (T, H_, D_))
                q = F.l2_norm(tete(0, Hk * Dk, Hk, Dk))
                k = F.l2_norm(tete(Hk * Dk, 2 * Hk * Dk, Hk, Dk))
                v = tete(2 * Hk * Dk, 2 * Hk * Dk + Hv * Dv, Hv, Dv)
                g = F.mul(F.softplus(F.add(F.lin(h, p["ssm_alpha"]), p["ssm_dt"])), p["ssm_a"])
                beta = F.sigmoid(F.lin(h, p["ssm_beta"]))
                o, c["S"] = F.delta_a_porte(q, k, v, g, beta, c["S"], echelle=Dk ** -0.5)
                y = F.lin(F.reshape(o, (T, Hv * Dv)), p["ssm_out"])
            x = F.add(x, y)
            h = F.rms_norm(x, p["ffn_norm"])
            x = F.add(x, F.lin(F.swiglu(F.lin(h, p["ffn_gate"]), F.lin(h, p["ffn_up"])), p["ffn_down"]))
        x = F.rms_norm(x, self.norme)
        if not tous_les_logits:
            x = F.vue(x, 0, T - 1, T)
        logits = F.lin(x, self.sortie)
        etat.longueur += T
        etat.ids.extend(int(i) for i in ids)
        return F.vers_numpy(logits)


def faux_gguf_jouet(r: np.random.Generator) -> FauxGguf:
    D, Fi, V, C = 64, 96, 50, 2 * 2 * 16 + 4 * 16
    t = {"token_embd.weight": ("Q8_0", (V, D)), "output.weight": ("Q4_0", (V, D)), "output_norm.weight": ("F32", (D,))}
    for l in range(4):
        t[f"blk.{l}.attn_norm.weight"] = ("F32", (D,))
        t[f"blk.{l}.ffn_norm.weight"] = ("F32", (D,))
        t[f"blk.{l}.ffn_gate.weight"] = ("Q5_1", (Fi, D))
        t[f"blk.{l}.ffn_up.weight"] = ("F16", (Fi, D))
        t[f"blk.{l}.ffn_down.weight"] = ("Q8_0", (D, Fi))
        if l % 2 == 0:
            t |= {f"blk.{l}.attn_q.weight": ("Q8_0", (64, D)), f"blk.{l}.attn_k.weight": ("Q4_1", (32, D)),
                  f"blk.{l}.attn_v.weight": ("BF16", (32, D)), f"blk.{l}.attn_output.weight": ("Q8_0", (D, 64))}
        else:
            t |= {f"blk.{l}.ssm_in.weight": ("Q8_0", (C, D)), f"blk.{l}.ssm_conv1d.weight": ("F32", (C, 4)),
                  f"blk.{l}.ssm_alpha.weight": ("F16", (4, D)), f"blk.{l}.ssm_beta.weight": ("F16", (4, D)),
                  f"blk.{l}.ssm_dt": ("F32", (4,)), f"blk.{l}.ssm_a": ("F32", (4,)),
                  f"blk.{l}.ssm_out.weight": ("Q8_0", (D, 64))}
    tenseurs = {}
    for nom, (fmt, forme) in t.items():
        if nom.endswith("ssm_a"):
            brut = (-np.exp(r.uniform(-1, 1, forme))).astype("<f4").tobytes()      # −exp(A_log) < 0
        elif nom.endswith("norm.weight"):
            brut = r.uniform(0.8, 1.2, forme).astype("<f4").tobytes()
        else:
            brut = octets_aleatoires(r, fmt, forme, amplitude=0.004)
        tenseurs[nom] = (fmt, forme, brut)
    meta = {"general.architecture": JOUET, f"{JOUET}.context_length": 64, f"{JOUET}.vocab_size": V,
            f"{JOUET}.block_count": 4}
    return FauxGguf(meta, tenseurs)


class TestArchitecture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        A.inscrire(JOUET)(Jouet)
        cls.g = faux_gguf_jouet(np.random.default_rng(GRAINE))

    @classmethod
    def tearDownClass(cls):
        A.desinscrire(JOUET)

    def setUp(self):
        self.arch = A.ouvrir(self.g, REF, A.Plan(contexte=48))
        self.ids = np.random.default_rng(3).integers(0, 50, 20).tolist()

    def test_registre(self):
        self.assertIs(A.classe(JOUET), Jouet)
        self.assertIn(JOUET, A.connues())
        self.assertIn("qwen35", A.connues())
        with self.assertRaises(A.ArchitectureInconnue) as e:
            A.classe("gpt-inconnu")
        self.assertIn("non prise en charge", str(e.exception))
        # architecture prévue (MODULES) dont le module n'existe pas : le mécanisme, sans figer la liste des
        # architectures déjà écrites (elle change avec les lots A1 à A6)
        A.MODULES["faux-pas-ecrit"] = "module_lumen_qui_n_existe_pas"
        try:
            with self.assertRaises(A.ArchitectureInconnue) as e:
                A.classe("faux-pas-ecrit")
            self.assertIn("pas encore écrite", str(e.exception))
        finally:
            del A.MODULES["faux-pas-ecrit"]
        with self.assertRaises(ValueError):
            A.inscrire(JOUET)(type("Autre", (Jouet,), {}))                # nom déjà pris par une autre classe
        with self.assertRaises(A.ArchitectureInconnue):
            A.ouvrir(FauxGguf({}, {}), REF)

    def test_protocole(self):
        arch = self.arch
        self.assertIsInstance(arch, Jouet)
        self.assertEqual((arch.vocabulaire, arch.contexte_max, arch.mtp, arch.instantanes), (50, 64, None, 4))
        etat = arch.etat_neuf()
        self.assertIsInstance(etat, A.Etat)
        logits = arch.avancer(self.ids[:5], etat)
        self.assertEqual(np.asarray(logits).shape, (1, 50))
        self.assertTrue(np.isfinite(logits).all())
        self.assertEqual((etat.longueur, etat.ids), (5, self.ids[:5]))
        self.assertEqual(arch.avancer(self.ids[5:8], etat, tous_les_logits=True).shape, (3, 50))
        self.assertEqual(arch.changer_memoire("econome")["memoire"], "econome")

    def test_lecture_par_morceaux(self):
        """Lire le prompt en un appel ou en plusieurs (et jeton par jeton) donne les mêmes logits : le générateur
        lit les longs prompts par morceaux."""
        arch = self.arch
        d_un = arch.avancer(self.ids, arch.etat_neuf(), tous_les_logits=True)
        etat = arch.etat_neuf()
        morceaux = [arch.avancer(self.ids[a:b], etat, tous_les_logits=True) for a, b in ((0, 7), (7, 8), (8, 20))]
        self.assertLess(_ecart(np.concatenate(morceaux), d_un), 1e-5)
        etat = arch.etat_neuf()
        for i in self.ids:
            dernier = arch.avancer([i], etat)
        self.assertLess(_ecart(dernier, d_un[-1:]), 1e-5)

    def test_copie_d_etat_independante(self):
        """Un instantané repris donne la même suite que l'original ; avancer sur l'un ne touche pas l'autre."""
        arch = self.arch
        etat = arch.etat_neuf()
        arch.avancer(self.ids[:10], etat)
        instantane = arch.copier_etat(etat)
        autre = arch.copier_etat(etat)
        arch.avancer([1, 2, 3], autre)                                     # branche abandonnée
        suite = arch.avancer(self.ids[10:], etat)
        reprise = arch.avancer(self.ids[10:], instantane)
        self.assertTrue(np.array_equal(suite, reprise))
        self.assertEqual((instantane.longueur, autre.longueur, etat.longueur), (20, 13, 20))
        self.assertEqual(instantane.ids, self.ids)

    def test_cache_q8_0(self):
        """Même architecture avec un cache KV q8_0 : logits proches de ceux du cache f16."""
        arch8 = A.ouvrir(self.g, REF, A.Plan(contexte=48, type_kv="q8_0"))
        a = self.arch.avancer(self.ids, self.arch.etat_neuf())
        b = arch8.avancer(self.ids, arch8.etat_neuf())
        self.assertLess(_ecart(b, a), 5e-2)

    def test_memes_logits_sur_chaque_backend(self):
        """Lot C1 : sur chaque backend comparé, l'architecture jouet donne les logits de la référence (prompt d'un
        appel, puis jeton par jeton), avec un cache f16 ou q8_0 ; tolérance élargie si le backend convertit les
        activations des produits (type_activations)."""
        formats = ("Q8_0", "Q4_0", "Q4_1", "Q5_1", "F16", "BF16")
        for F in _backends():
            if F is REF:
                continue
            for type_kv in ("f16", "q8_0"):
                with self.subTest(backend=F.nom, type_kv=type_kv):
                    # deux sources d'écart qui s'ajoutent : le cache (codes q8_0 qui basculent quand les clés
                    # diffèrent un peu) et les activations converties avant les produits (mesuré sur ggml-cpu :
                    # 1,8e-2 avec un cache f16, 3,7e-2 avec un cache q8_0)
                    tol = TOLERANCES[type_kv] + max(TOLERANCES_ACTIVATIONS[F.type_activations(f)] for f in formats)
                    ref = A.ouvrir(self.g, REF, A.Plan(contexte=48, type_kv=type_kv))
                    attendu = ref.avancer(self.ids, ref.etat_neuf(), tous_les_logits=True)
                    arch = A.ouvrir(self.g, F, A.Plan(contexte=48, type_kv=type_kv))
                    obtenu = np.asarray(arch.avancer(self.ids, arch.etat_neuf(), tous_les_logits=True))
                    self.assertLess(_ecart(obtenu, attendu), tol, "prompt d'un appel")
                    etat = arch.etat_neuf()
                    for i in self.ids:
                        dernier = arch.avancer([i], etat)
                    self.assertLess(_ecart(np.asarray(dernier), attendu[-1:]), tol, "jeton par jeton")


if __name__ == "__main__":
    unittest.main()
