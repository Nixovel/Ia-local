# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Lot A7 (docs/multiplateforme.md § 8) : phi3, mistral3, gpt-oss et deepseek2 écrits contre F
(lumen_moteur/architectures/phi3.py, mistral3.py, gptoss.py, deepseek2.py, socle transformeur_kv.py), sur les
miniatures de tests/fabrique_a7.py, et le décodeur MXFP4 de quants.py. Processeur seulement : numpy, ggml-cpu,
mlx-cpu ; aucun vrai modèle (aucun n'est sur la machine).

  TestMXFP4          décodeur MXFP4 au bit près contre to_float de ggml (échelles sous-normales et infinies
                     comprises) et sur un bloc écrit à la main ; gpt-oss à experts MXFP4 contre la main, sur numpy,
                     ggml-cpu et mlx-cpu.
  TestALaMain        logits de chaque famille contre une implémentation NumPy écrite ICI (float64), sans F ni le code
                     des architectures : RoPE par cos et sin explicites, YaRN par l'interpolation de ggml écrite
                     directement (pas par des facteurs), attention par softmax explicite (GQA, fenêtre, puits),
                     experts boucle par boucle, attention latente de DeepSeek sous sa forme non absorbée.
                     Variantes : LongRoPE courte et longue, qkv séparés, gain de YaRN avec et sans
                     yarn_log_multiplier, température de Ministral 3 au-delà de L, q_lora, kv_b (forme explicite),
                     routeur sigmoïde avec biais de choix, normalisation et échelle des poids (V3).
  TestDecoupage      sur numpy, ggml-cpu et mlx-cpu : mêmes logits en un appel, par morceaux (appels et passes
                     internes) et jeton par jeton (rejeu de F-ggml compris) ; concordance avec numpy (poids F32 : au
                     millionième ; Q8_0 : cosinus, ggml quantifie les activations en 8 bits).
  TestEtat           copie indépendante, tronquer, cache qui grandit sans recharger, contexte dépassé, caches f16 et
                     q8_0, instantanés du générateur, mémoire « econome ».
  TestRefus          refus propres en français : clé, tenseur, format, tenseur inattendu, variantes non prises en
                     charge, images, backend absent ; registre des architectures.
  TestContreLlamaCpp (facultatif, LUMEN_A7_LLAMACPP=1) les miniatures lues par le llama-server d'Ollama, lancé
                     directement sur le fichier, sur le processeur : mêmes log-probabilités du jeton suivant.

Lancer : cd moteur && nice -n 19 .venv/bin/python -m unittest tests.test_arch_a7 -v
"""
from __future__ import annotations

import dataclasses
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ICI = Path(__file__).resolve().parent
sys.path.insert(0, str(ICI))
sys.path.insert(0, str(ICI.parent))

import fabrique_a7 as FA  # noqa: E402
from lumen_moteur import architectures as A  # noqa: E402
from lumen_moteur import calcul, quants  # noqa: E402
from lumen_moteur.architectures import transformeur_kv as TK  # noqa: E402
from lumen_moteur.catalogue import ModeleNonPrisEnCharge  # noqa: E402
from lumen_moteur.generateur import GenerateurLumen  # noqa: E402
from lumen_moteur.gguf import ouvrir  # noqa: E402
from lumen_moteur.serveur import Echantillonnage  # noqa: E402

REF = calcul.charger("numpy")
FAMILLES = ("phi3", "mistral3", "gpt-oss", "deepseek2")

_DOSSIER = tempfile.TemporaryDirectory(prefix="lumen-a7-")
DOSSIER = Path(_DOSSIER.name)


def tearDownModule():
    FA.FB.ranger(_DOSSIER)                # miniatures encore projetées : sous Windows, elles ne s'effacent pas


def miniature(arch: str, formats="Q8_0", formats_experts=None, **tailles) -> Path:
    return FA.fabriquer(arch, DOSSIER, formats, formats_experts, **tailles)


def autres_backends() -> list:
    sortie = []
    for nom in ("ggml-cpu", "mlx-cpu"):
        if nom in calcul.disponibles():
            try:
                sortie.append(calcul.charger(nom))
            except Exception as e:                      # backend absent de cette machine
                print(f"\n[test_arch_a7] backend {nom} ignoré : {type(e).__name__} : {e}", file=sys.stderr)
    return sortie


def _ecart(obtenu, attendu) -> float:
    o, a = np.asarray(obtenu, np.float64), np.asarray(attendu, np.float64)
    if o.shape != a.shape:
        return math.inf
    return float(np.abs(o - a).max() / max(float(np.abs(a).max()), 1e-30))


def _cos_min(a, b) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(((a * b).sum(-1) / np.linalg.norm(a, axis=-1) / np.linalg.norm(b, axis=-1)).min())


def _part_proche(a, b, cos: float = 0.999) -> float:
    """Part des jetons dont les logits ont un cosinus > cos avec la référence. Une miniature à poids aléatoires a des
    routeurs presque à égalité (écart de 4e-4 entre le 2e et le 3e expert, relevé) : un arrondi (cache f16, activations
    quantifiées par ggml) y change parfois un expert, donc un jeton entier ; on juge alors la part des jetons."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float((((a * b).sum(-1) / np.linalg.norm(a, axis=-1) / np.linalg.norm(b, axis=-1)) > cos).mean())


def ids_aleatoires(arch, n: int, graine: int = 7) -> list[int]:
    return np.random.default_rng(graine).integers(0, arch.vocabulaire, n).tolist()


# ---------------------------------------------------------------------------------------------------------------
# Les quatre familles « à la main », en NumPy pur (float64), sans F ni le code des architectures

def _w(g, nom: str) -> np.ndarray:
    t = g.tenseurs[nom]
    brut = g.octets(nom)
    v = quants._mxfp4(brut) if t.nom_type == "MXFP4" else quants.decoder(t.nom_type, brut)
    return v.astype(np.float64).reshape(tuple(reversed(t.dims)))


def _rms(x, w, eps):
    return x / np.sqrt((x * x).mean(axis=-1, keepdims=True) + eps) * w


def _silu(x):
    return x / (1 + np.exp(-x))


def _softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def angles(T: int, dims: int, base: float, facteurs=None, yarn=None) -> np.ndarray:
    """Angles (T, dims/2) de la RoPE. yarn = (facteur, origine) : interpolation de ggml (rope_yarn) écrite telle
    quelle, θ = θ_interp·(1 − r) + θ_extrap·r, bornes de la rampe floor/ceil (beta_fast 32, beta_slow 1)."""
    i = np.arange(dims // 2, dtype=np.float64)
    theta = base ** (-2 * i / dims)
    if facteurs is not None:
        theta = theta / np.asarray(facteurs, np.float64)
    extrap = np.outer(np.arange(T, dtype=np.float64), theta)
    if yarn is None:
        return extrap
    f, origine = yarn
    borne = lambda n: dims * math.log(origine / (n * 2 * math.pi)) / (2 * math.log(base))   # noqa: E731
    bas, haut = max(0.0, math.floor(borne(32.0))), min(dims - 1.0, math.ceil(borne(1.0)))
    r = 1 - np.clip((i - bas) / max(0.001, haut - bas), 0, 1)
    return (extrap / f) * (1 - r) + extrap * r


def rope(x, ang, mode: str, gain: float = 1.0):
    """x (T, têtes, D) ; les 2·ang.shape[1] premières dimensions tournent (normal : paires adjacentes ; neox : i et
    i + dims/2), puis sont multipliées par gain ; les autres passent telles quelles."""
    dims = 2 * ang.shape[1]
    n = dims // 2
    cos, sin = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
    y = np.array(x, dtype=np.float64)
    if mode == "normal":
        a, b = x[..., 0:dims:2], x[..., 1:dims:2]
        y[..., 0:dims:2], y[..., 1:dims:2] = a * cos - b * sin, a * sin + b * cos
    else:
        a, b = x[..., :n], x[..., n:dims]
        y[..., :n], y[..., n:dims] = a * cos - b * sin, a * sin + b * cos
    y[..., :dims] *= gain
    return y


def attention(q, k, v, echelle, fenetre=None, puits=None):
    """Softmax explicite, causale ; GQA : tête q h → tête kv h // (H/Hkv) ; fenêtre : visible si i − j < W ; puits :
    un logit de plus par tête, au dénominateur seulement."""
    T, H, _ = q.shape
    k, v = np.repeat(k, H // k.shape[1], axis=1), np.repeat(v, H // v.shape[1], axis=1)
    s = np.einsum("qhd,khd->hqk", q, k) * echelle
    i, j = np.arange(T)[:, None], np.arange(T)[None, :]
    cache = j > i
    if fenetre:
        cache = cache | (i - j >= fenetre)
    s[:, cache] = -np.inf
    m = s.max(axis=-1, keepdims=True)
    if puits is not None:
        m = np.maximum(m, puits[:, None, None])
    p = np.exp(s - m)
    den = p.sum(axis=-1, keepdims=True)
    if puits is not None:
        den = den + np.exp(puits[:, None, None] - m)
    return np.einsum("hqk,khd->qhd", p / den, v)


def phi3_a_la_main(g, ids, contexte_plan: int):
    m, a = g.meta, "phi3"
    E, H, L = m[f"{a}.embedding_length"], m[f"{a}.attention.head_count"], m[f"{a}.block_count"]
    Hkv, D = m[f"{a}.attention.head_count_kv"], m[f"{a}.embedding_length"] // m[f"{a}.attention.head_count"]
    dims, eps, base = m[f"{a}.rope.dimension_count"], m[f"{a}.attention.layer_norm_rms_epsilon"], m[f"{a}.rope.freq_base"]
    gain = m.get(f"{a}.rope.scaling.attn_factor", 1.0)
    facteurs = None
    if "rope_factors_long.weight" in g.tenseurs:
        long = min(contexte_plan, m[f"{a}.context_length"]) > m[f"{a}.rope.scaling.original_context_length"]
        facteurs = _w(g, "rope_factors_long.weight" if long else "rope_factors_short.weight")
    T = len(ids)
    ang = angles(T, dims, base, facteurs)
    emb = _w(g, "token_embd.weight")
    x = emb[np.asarray(ids)]
    for l in range(L):
        b = f"blk.{l}."
        h = _rms(x, _w(g, b + "attn_norm.weight"), eps)
        if b + "attn_qkv.weight" in g.tenseurs:
            y = h @ _w(g, b + "attn_qkv.weight").T
            q, k, v = y[:, : H * D], y[:, H * D : (H + Hkv) * D], y[:, (H + Hkv) * D :]
        else:
            q, k, v = (h @ _w(g, b + n + ".weight").T for n in ("attn_q", "attn_k", "attn_v"))
        q, k = rope(q.reshape(T, H, D), ang, "neox", gain), rope(k.reshape(T, Hkv, D), ang, "neox", gain)
        o = attention(q, k, v.reshape(T, Hkv, D), D ** -0.5)
        x = x + o.reshape(T, -1) @ _w(g, b + "attn_output.weight").T
        h = _rms(x, _w(g, b + "ffn_norm.weight"), eps)
        gu = h @ _w(g, b + "ffn_up.weight").T
        Fh = gu.shape[1] // 2
        x = x + (_silu(gu[:, :Fh]) * gu[:, Fh:]) @ _w(g, b + "ffn_down.weight").T
    sortie = _w(g, "output.weight") if "output.weight" in g.tenseurs else emb
    return _rms(x, _w(g, "output_norm.weight"), eps) @ sortie.T


def mistral3_a_la_main(g, ids):
    m, a = g.meta, "mistral3"
    E, H, L = m[f"{a}.embedding_length"], m[f"{a}.attention.head_count"], m[f"{a}.block_count"]
    Hkv, D, eps, base = (m[f"{a}.attention.head_count_kv"], m[f"{a}.attention.key_length"],
                         m[f"{a}.attention.layer_norm_rms_epsilon"], m[f"{a}.rope.freq_base"])
    T = len(ids)
    gain, yarn = 1.0, None
    if m.get(f"{a}.rope.scaling.type") == "yarn":
        f, orig = m[f"{a}.rope.scaling.factor"], m[f"{a}.rope.scaling.original_context_length"]
        yarn = (f, orig)
        lm = m.get(f"{a}.rope.scaling.yarn_log_multiplier", 0.0)
        # gain net de ggml (llama-context.cpp, clé lue telle quelle pour mistral3) : (1 + 0,1·ln f) / (1 + 0,1·lm·ln f)
        # avec yarn_log_multiplier, sinon 1 + 0,1·ln f
        gain = (1 + 0.1 * math.log(f)) / (1 + 0.1 * lm * math.log(f)) if lm else 1 + 0.1 * math.log(f)
    ang = angles(T, D, base, yarn=yarn)
    beta = m.get(f"{a}.attention.temperature_scale", 0.0)
    temp = 1 + beta * np.log(1 + np.floor(np.arange(T) / m[f"{a}.rope.scaling.original_context_length"])) if beta \
        else np.ones(T)
    emb = _w(g, "token_embd.weight")
    x = emb[np.asarray(ids)]
    for l in range(L):
        b = f"blk.{l}."
        h = _rms(x, _w(g, b + "attn_norm.weight"), eps)
        q, k, v = (h @ _w(g, b + n + ".weight").T for n in ("attn_q", "attn_k", "attn_v"))
        q = rope(q.reshape(T, H, D), ang, "normal", gain) * temp[:, None, None]
        k = rope(k.reshape(T, Hkv, D), ang, "normal", gain)
        o = attention(q, k, v.reshape(T, Hkv, D), D ** -0.5)
        x = x + o.reshape(T, -1) @ _w(g, b + "attn_output.weight").T
        h = _rms(x, _w(g, b + "ffn_norm.weight"), eps)
        x = x + (_silu(h @ _w(g, b + "ffn_gate.weight").T) * (h @ _w(g, b + "ffn_up.weight").T)) \
            @ _w(g, b + "ffn_down.weight").T
    sortie = _w(g, "output.weight") if "output.weight" in g.tenseurs else emb
    return _rms(x, _w(g, "output_norm.weight"), eps) @ sortie.T


def gptoss_a_la_main(g, ids):
    m = g.meta
    a = m["general.architecture"]
    E, H, L = m[f"{a}.embedding_length"], m[f"{a}.attention.head_count"], m[f"{a}.block_count"]
    Hkv, D, eps, base = (m[f"{a}.attention.head_count_kv"], m[f"{a}.attention.key_length"],
                         m[f"{a}.attention.layer_norm_rms_epsilon"], m[f"{a}.rope.freq_base"])
    W, k = m[f"{a}.attention.sliding_window"], m[f"{a}.expert_used_count"]
    f, orig = m[f"{a}.rope.scaling.factor"], m[f"{a}.rope.scaling.original_context_length"]
    gain = 1 + 0.1 * math.log(f)
    T = len(ids)
    ang = angles(T, D, base, yarn=(f, orig))
    x = _w(g, "token_embd.weight")[np.asarray(ids)]
    for l in range(L):
        b = f"blk.{l}."
        h = _rms(x, _w(g, b + "attn_norm.weight"), eps)
        q, kk, v = (h @ _w(g, b + n + ".weight").T + _w(g, b + n + ".bias") for n in ("attn_q", "attn_k", "attn_v"))
        q, kk = rope(q.reshape(T, H, D), ang, "neox", gain), rope(kk.reshape(T, Hkv, D), ang, "neox", gain)
        o = attention(q, kk, v.reshape(T, Hkv, D), D ** -0.5, fenetre=W if l % 2 == 0 else None,
                      puits=_w(g, b + "attn_sinks.weight"))
        x = x + o.reshape(T, -1) @ _w(g, b + "attn_output.weight").T + _w(g, b + "attn_output.bias")
        h = _rms(x, _w(g, b + "post_attention_norm.weight"), eps)
        logits = h @ _w(g, b + "ffn_gate_inp.weight").T + _w(g, b + "ffn_gate_inp.bias")
        Wg, Wu, Wd = (_w(g, b + n + ".weight") for n in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"))
        bg, bu, bd = (_w(g, b + n + ".bias") for n in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"))
        y = np.zeros_like(x)
        for t in range(T):
            choix = np.argsort(-logits[t], kind="stable")[:k]
            p = _softmax(logits[t, choix])
            for r, e in enumerate(choix):
                porte = np.minimum(Wg[e] @ h[t] + bg[e], 7.0)
                haut = np.clip(Wu[e] @ h[t] + bu[e], -7.0, 7.0)
                act = porte / (1 + np.exp(-1.702 * porte)) * (haut + 1)
                y[t] += p[r] * (Wd[e] @ act + bd[e])
        x = x + y
    return _rms(x, _w(g, "output_norm.weight"), eps) @ _w(g, "output.weight").T


def deepseek2_a_la_main(g, ids):
    m, a = g.meta, "deepseek2"
    E, H, L = m[f"{a}.embedding_length"], m[f"{a}.attention.head_count"], m[f"{a}.block_count"]
    Cl, R, eps = m[f"{a}.attention.kv_lora_rank"], m[f"{a}.rope.dimension_count"], m[f"{a}.attention.layer_norm_rms_epsilon"]
    Dqk = m.get(f"{a}.attention.key_length_mla", m[f"{a}.attention.key_length"])
    nope = Dqk - R
    ql, denses, k = m.get(f"{a}.attention.q_lora_rank", 0), m[f"{a}.leading_dense_block_count"], m[f"{a}.expert_used_count"]
    mscale, yarn = 1.0, None
    if m.get(f"{a}.rope.scaling.type") == "yarn":
        f = m[f"{a}.rope.scaling.factor"]
        yarn = (f, m[f"{a}.rope.scaling.original_context_length"])
        mscale = 1 + m[f"{a}.rope.scaling.yarn_log_multiplier"] * math.log(f)   # transformers : yarn_get_mscale
    echelle = mscale * mscale / math.sqrt(Dqk)
    T = len(ids)
    ang = angles(T, R, m[f"{a}.rope.freq_base"], yarn=yarn)
    x = _w(g, "token_embd.weight")[np.asarray(ids)]
    for l in range(L):
        b = f"blk.{l}."
        h = _rms(x, _w(g, b + "attn_norm.weight"), eps)
        if ql:
            q = _rms(h @ _w(g, b + "attn_q_a.weight").T, _w(g, b + "attn_q_a_norm.weight"), eps) @ _w(g, b + "attn_q_b.weight").T
        else:
            q = h @ _w(g, b + "attn_q.weight").T
        q = q.reshape(T, H, nope + R)
        ckv = h @ _w(g, b + "attn_kv_a_mqa.weight").T
        c = _rms(ckv[:, :Cl], _w(g, b + "attn_kv_a_norm.weight"), eps)
        k_pe = rope(ckv[:, None, Cl:], ang, "normal")
        if b + "attn_k_b.weight" in g.tenseurs:                       # forme absorbée, recalculée en clair
            k_nope = np.einsum("tc,hcn->thn", c, _w(g, b + "attn_k_b.weight"))
            v = np.einsum("tc,hvc->thv", c, _w(g, b + "attn_v_b.weight"))
        else:
            kvb = (c @ _w(g, b + "attn_kv_b.weight").T).reshape(T, H, -1)
            k_nope, v = kvb[..., :nope], kvb[..., nope:]
        Q = np.concatenate([q[..., :nope], rope(q[..., nope:], ang, "normal")], axis=-1)
        K = np.concatenate([k_nope, np.repeat(k_pe, H, axis=1)], axis=-1)
        o = attention(Q, K, v, echelle)
        x = x + o.reshape(T, -1) @ _w(g, b + "attn_output.weight").T
        h = _rms(x, _w(g, b + "ffn_norm.weight"), eps)
        if l < denses:
            x = x + (_silu(h @ _w(g, b + "ffn_gate.weight").T) * (h @ _w(g, b + "ffn_up.weight").T)) \
                @ _w(g, b + "ffn_down.weight").T
            continue
        logits = h @ _w(g, b + "ffn_gate_inp.weight").T
        p = _softmax(logits) if m.get(f"{a}.expert_gating_func", 1) == 1 else 1 / (1 + np.exp(-logits))
        choix_p = p + _w(g, b + "exp_probs_b.bias") if b + "exp_probs_b.bias" in g.tenseurs else p
        Wg, Wu, Wd = (_w(g, b + n + ".weight") for n in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"))
        y = np.zeros_like(x)
        for t in range(T):
            choix = np.argsort(-choix_p[t], kind="stable")[:k]
            w = p[t, choix]
            if m.get(f"{a}.expert_weights_norm"):
                w = w / w.sum()
            w = w * m.get(f"{a}.expert_weights_scale", 1.0)
            for r, e in enumerate(choix):
                y[t] += w[r] * (Wd[e] @ (_silu(Wg[e] @ h[t]) * (Wu[e] @ h[t])))
        if b + "ffn_gate_shexp.weight" in g.tenseurs:
            y = y + (_silu(h @ _w(g, b + "ffn_gate_shexp.weight").T) * (h @ _w(g, b + "ffn_up_shexp.weight").T)) \
                @ _w(g, b + "ffn_down_shexp.weight").T
        x = x + y
    return _rms(x, _w(g, "output_norm.weight"), eps) @ _w(g, "output.weight").T


def a_la_main(arch: str, g, ids, contexte_plan: int = 256):
    if arch == "phi3":
        return phi3_a_la_main(g, ids, contexte_plan)
    if arch == "mistral3":
        return mistral3_a_la_main(g, ids)
    if arch in ("gpt-oss", "gptoss"):
        return gptoss_a_la_main(g, ids)
    return deepseek2_a_la_main(g, ids)


# ---------------------------------------------------------------------------------------------------------------

class TestMXFP4(unittest.TestCase):
    def test_bloc_ecrit_a_la_main(self):
        # e = 127 → échelle ½ : w = K_FP4[q] / 2, soit les valeurs E2M1 elles-mêmes ; quartets bas d'abord
        qs = np.array([(q2 << 4) | q1 for q1, q2 in zip(range(16), range(15, -1, -1))], np.uint8)
        bloc = np.concatenate([[127], qs]).astype(np.uint8)
        v = quants._mxfp4(bloc.tobytes())
        e2m1 = [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6]
        self.assertEqual(v[:16].tolist(), e2m1)
        self.assertEqual(v[16:].tolist(), e2m1[::-1])
        bloc[0] = 130                                                      # 2^(130 − 128) = 4 fois K_FP4
        self.assertEqual(quants._mxfp4(bloc.tobytes())[:8].tolist(), [0, 4, 8, 12, 16, 24, 32, 48])
        self.assertIs(quants.DECODEURS["MXFP4"], quants._mxfp4)              # inscrit (lot A7, phase 2)

    def test_au_bit_pres_contre_ggml(self):
        from lumen_moteur.calcul.ggml import _lib as L
        if not L.disponible():
            self.skipTest(L.raison() or "ggml non compilé")
        G = L.charger()
        G.backend("cpu")
        r = np.random.default_rng(20261127)
        b = r.integers(0, 256, (4096, 17), dtype=np.uint8)
        b[:6, 0] = [0, 1, 2, 127, 254, 255]                               # sous-normales, ½, et infini (255 × 12)
        attendu = np.empty(4096 * 32, np.float32)
        L.vers_flottants(G, 39)(b.ctypes.data, attendu.ctypes.data, attendu.size)
        with np.errstate(over="ignore"):
            obtenu = quants._mxfp4(b.tobytes())
        self.assertTrue(np.array_equal(obtenu.view(np.uint32), attendu.view(np.uint32)))

    def test_gptoss_mxfp4(self):
        chemin = miniature("gpt-oss", formats_experts="MXFP4")
        g = ouvrir(chemin)
        self.assertEqual(g.tenseurs["blk.0.ffn_gate_exps.weight"].nom_type, "MXFP4")
        ids = list(range(3, 23))
        attendu = gptoss_a_la_main(g, ids)
        for F in [REF] + autres_backends():
            with self.subTest(backend=F.nom):
                arch = A.ouvrir(g, F, A.Plan(type_kv="f32", contexte=128))
                obtenu = arch.avancer(ids, arch.etat_neuf(), tous_les_logits=True)
                if F.exact:
                    self.assertLess(_ecart(obtenu, attendu), 2e-5)
                else:
                    self.assertGreaterEqual(_part_proche(obtenu, attendu, 0.99), 0.8)


class TestALaMain(unittest.TestCase):
    def _comparer(self, arch: str, chemin, n: int = 24, tol: float = 2e-5, **plan):
        g = ouvrir(chemin)
        plan = {"type_kv": "f32", "contexte": 256} | plan
        a = A.ouvrir(g, REF, A.Plan(**plan))
        ids = ids_aleatoires(a, n)
        obtenu = a.avancer(ids, a.etat_neuf(), tous_les_logits=True)
        self.assertEqual(obtenu.shape, (n, a.vocabulaire))
        self.assertEqual(obtenu.dtype, np.float32)
        self.assertLess(_ecart(obtenu, a_la_main(arch, g, ids, plan["contexte"])), tol)
        return a

    def test_phi3(self):
        chemin = miniature("phi3")
        a = self._comparer("phi3", chemin, contexte=256)                  # 256 ≤ origine 512 : facteurs courts
        self.assertEqual((a.cfg.facteurs_rope, a.cfg.rope_dims, a.cfg.dim_k, a.cfg.lies), (
            "rope_factors_short.weight", 48, 64, True))
        self.assertIsNotNone(a.gain_rope)                                  # RoPE partielle : gain par vecteur
        a = self._comparer("phi3", chemin, contexte=1024)                 # 1 024 > 512 : facteurs longs
        self.assertEqual(a.cfg.facteurs_rope, "rope_factors_long.weight")

    def test_phi3_variantes(self):
        """Phi-3-mini : q, k, v séparés, tête entièrement tournée (gain dans l'échelle), sans LongRoPE, sortie à part."""
        a = self._comparer("phi3", miniature("phi3", qkv=0, rope_dims=64, longrope=0, lies=0, fenetre=0))
        self.assertIsNone(a.gain_rope)
        self.assertAlmostEqual(a.echelle_attention, 1.19 ** 2 / 8, places=6)

    def test_mistral3(self):
        """YaRN et température au-delà de L = 16 positions (40 jetons : s = 1, 1 + 0,1·ln 2, 1 + 0,1·ln 3)."""
        a = self._comparer("mistral3", miniature("mistral3"), n=40)
        self.assertEqual((a.cfg.temperature[1], a.cfg.rope.type, a.cfg.rope_mode), (16, "yarn", "normal"))
        self.assertAlmostEqual(a.cfg.temperature[0], 0.1, places=6)
        self.assertAlmostEqual(a.cfg.rope.gain, (1 + 0.1 * math.log(4)) / (1 + 0.01 * math.log(4)), places=6)
        a = self._comparer("mistral3", miniature("mistral3", log_mul=0.0, temperature=0.0, lies=0), n=20)
        self.assertAlmostEqual(a.cfg.rope.gain, 1 + 0.1 * math.log(4), places=6)
        self.assertIsNone(a.cfg.temperature)

    def test_gptoss(self):
        a = self._comparer("gpt-oss", miniature("gpt-oss"))
        self.assertEqual(a.cfg.a_fenetre, (True, False))
        self.assertAlmostEqual(a.cfg.rope.gain, 1 + 0.1 * math.log(4), places=6)
        self._comparer("gptoss", miniature("gptoss"))                     # nom de la conversion d'Ollama

    def test_deepseek2(self):
        a = self._comparer("deepseek2", miniature("deepseek2"))           # V2-Lite : MLA absorbée, softmax
        self.assertTrue(a.cfg.absorbe)
        self.assertEqual(a.largeurs[0], {"K": 64 + 32})                    # un seul cache : [c | k_pe]
        self.assertAlmostEqual(a.cfg.echelle, (1 + 0.0707 * math.log(4)) ** 2 / 8, places=6)

    def test_deepseek2_variantes(self):
        """Forme explicite (attn_kv_b), q_lora, routeur sigmoïde avec biais de choix, normalisation et échelle des
        poids (architecture de V3) ; puis sans YaRN."""
        a = self._comparer("deepseek2", miniature("deepseek2", absorbe=0, q_lora=64, routeur=2, biais_choix=1,
                                                  normer=1, echelle_poids=2.5))
        self.assertFalse(a.cfg.absorbe)
        self.assertEqual(a.largeurs[0], {"K": 4 * 64, "V": 4 * 32})
        a = self._comparer("deepseek2", miniature("deepseek2", yarn=0))
        self.assertAlmostEqual(a.cfg.echelle, 1 / 8, places=9)


class TestDecoupage(unittest.TestCase):
    """Poids F32 : aucun backend ne quantifie les activations, le découpage seul se voit (au dix-millième)."""

    @classmethod
    def setUpClass(cls):
        cls.backends = [REF] + autres_backends()
        cls.chemins = {f: miniature(f, "F32") for f in FAMILLES}

    def test_un_appel_par_morceaux_jeton_par_jeton(self):
        for F in self.backends:
            for fam, chemin in self.chemins.items():
                with self.subTest(backend=F.nom, famille=fam):
                    a = A.ouvrir(ouvrir(chemin), F, A.Plan(type_kv="f32", contexte=256))
                    ids = ids_aleatoires(a, 30)
                    un = a.avancer(ids, a.etat_neuf(), tous_les_logits=True)
                    self.assertTrue(np.isfinite(un).all())
                    etat = a.etat_neuf()
                    bouts = [a.avancer(ids[x:y], etat, tous_les_logits=True) for x, y in ((0, 11), (11, 12), (12, 30))]
                    self.assertLess(_ecart(np.concatenate(bouts), un), 1e-4)
                    etat = a.etat_neuf()
                    a.avancer(ids[:3], etat)
                    for i in ids[3:]:
                        dernier = a.avancer([i], etat)                     # F-ggml : jeton rejoué
                    self.assertEqual(dernier.shape, (1, a.vocabulaire))
                    self.assertLess(_ecart(dernier, un[-1:]), 1e-4)
                    self.assertEqual((etat.longueur, etat.ids), (30, ids))
                    if getattr(a._etape_rejouee, "appels", None) is not None:
                        self.assertTrue(a.rejouer)
                        self.assertEqual(a._etape_rejouee.appels, 27)
                    a.morceau = 4                                         # passes internes de 4 jetons
                    self.assertLess(_ecart(a.avancer(ids, a.etat_neuf(), tous_les_logits=True), un), 1e-4)

    def test_concordance_avec_numpy(self):
        """Poids F32 : tous les backends au millionième (rien n'est quantifié) ; Q8_0 : ggml quantifie les activations
        en 8 bits (comme llama.cpp), ce qu'une miniature à poids aléatoires amplifie : part des jetons proches."""
        autres = self.backends[1:]
        if not autres:
            self.skipTest("aucun autre backend processeur disponible")
        for fam in FAMILLES:
            for formats, juge in (("F32", "ecart"), ("Q8_0", "cos")):
                g = ouvrir(miniature(fam, formats))
                ref = A.ouvrir(g, REF, A.Plan(type_kv="f32", contexte=128))
                ids = ids_aleatoires(ref, 25)
                attendu = ref.avancer(ids, ref.etat_neuf(), tous_les_logits=True)
                for F in autres:
                    with self.subTest(backend=F.nom, famille=fam, formats=formats):
                        a = A.ouvrir(g, F, A.Plan(type_kv="f32", contexte=128))
                        obtenu = a.avancer(ids, a.etat_neuf(), tous_les_logits=True)
                        if juge == "ecart":
                            self.assertLess(_ecart(obtenu, attendu), 1e-4)
                        else:
                            self.assertGreaterEqual(_part_proche(obtenu, attendu, 0.99), 0.8)


class TestEtat(unittest.TestCase):
    def test_copie_et_tronquer(self):
        for fam in FAMILLES:
            with self.subTest(famille=fam):
                a = A.ouvrir(ouvrir(miniature(fam)), REF, A.Plan(type_kv="f32", contexte=256))
                ids = ids_aleatoires(a, 20)
                etat = a.etat_neuf()
                direct = a.avancer(ids, etat, tous_les_logits=True)
                court = a.tronquer(etat, 12)
                self.assertTrue(a.tronquable(20, 12) and not a.tronquable(20, 21))
                self.assertEqual((court.longueur, court.ids, etat.longueur), (12, ids[:12], 20))
                self.assertLess(_ecart(a.avancer(ids[12:], court, tous_les_logits=True), direct[12:]), 1e-6)
                copie = a.copier_etat(etat)
                a.avancer([1, 2, 3], copie)                               # branche abandonnée
                self.assertEqual((etat.longueur, copie.longueur), (20, 23))
                self.assertTrue(np.array_equal(a.avancer([5], etat), a.avancer([5], a.tronquer(copie, 20))))

    def test_le_cache_grandit_sans_recharger(self):
        for F in [REF] + autres_backends():
            for fam in FAMILLES:
                with self.subTest(backend=F.nom, famille=fam), mock.patch.object(TK, "PAS_CACHE", 8):
                    a = A.ouvrir(ouvrir(miniature(fam, "F32")), F, A.Plan(type_kv="f32", contexte=40))
                    ids = ids_aleatoires(a, 40)
                    un = a.avancer(ids, a.etat_neuf(), tous_les_logits=True)
                    etat = a.etat_neuf()
                    self.assertEqual(a.capacite(etat), 0)
                    a.avancer(ids[:5], etat)
                    capacites, logits = [a.capacite(etat)], []
                    for i in ids[5:]:
                        logits.append(a.avancer([i], etat))
                        capacites.append(a.capacite(etat))
                    self.assertEqual(sorted(set(capacites)), [8, 16, 24, 40])
                    self.assertLess(_ecart(logits[-1], un[-1:]), 1e-4)
                    with self.assertRaises(ValueError) as e:
                        a.avancer([1], etat)
                    self.assertIn("contexte dépassé", str(e.exception))
                    self.assertEqual(etat.longueur, 40)

    def test_caches_f16_et_q8_0(self):
        for fam in FAMILLES:
            chemin = miniature(fam)
            a32 = A.ouvrir(ouvrir(chemin), REF, A.Plan(type_kv="f32", contexte=128))
            ids = ids_aleatoires(a32, 20)
            ref = a32.avancer(ids, a32.etat_neuf(), tous_les_logits=True)
            for type_kv, cos in (("f16", 0.9999), ("q8_0", 0.99)):
                with self.subTest(famille=fam, type_kv=type_kv):
                    a = A.ouvrir(ouvrir(chemin), REF, A.Plan(type_kv=type_kv, contexte=128))
                    etat = a.etat_neuf()
                    obtenu = a.avancer(ids, etat, tous_les_logits=True)
                    self.assertEqual(REF.type_de(etat.couches[0]["K"]), type_kv)
                    self.assertGreaterEqual(_part_proche(obtenu, ref, cos), 0.8)

    def test_instantanes_du_generateur(self):
        """GenerateurLumen garde l'état avant chaque frontière de message et reprend une conversation à partir de
        là : même réponse qu'un générateur neuf qui relit tout (phi3 et deepseek2, attention latente comprise)."""
        for fam, frontiere in (("phi3", "<|user|>"), ("deepseek2", "<｜User｜>")):
            with self.subTest(famille=fam):
                chemin = miniature(fam)
                g = ouvrir(chemin)
                debut = list(g.meta["tokenizer.ggml.tokens"]).index(frontiere)
                r = np.random.default_rng(11)

                def bout(n):
                    return [int(i) for i in r.integers(0, 250, n)]

                tour1 = [debut] + bout(12) + [debut] + bout(9) + [debut] + bout(3)
                silence = dict(journal=lambda *x: None)
                ech = Echantillonnage(temperature=0)
                gen = GenerateurLumen(A.ouvrir(g, REF, A.Plan(contexte=256)), "mini", contexte=256,
                                      debut_reponse=debut, **silence)
                rep1 = list(gen.generer(tour1, 6, ech, set()))
                tour2 = tour1 + rep1 + [debut] + bout(7) + [debut] + bout(2)
                rep2 = list(gen.generer(tour2, 6, ech, set()))
                self.assertGreater(gen.reutilises, 0)
                neuf = GenerateurLumen(A.ouvrir(ouvrir(chemin), REF, A.Plan(contexte=256)), "mini", contexte=256,
                                       debut_reponse=debut, **silence)
                self.assertEqual(list(neuf.generer(tour2, 6, ech, set())), rep2)

    def test_memoire_econome(self):
        a = A.ouvrir(ouvrir(miniature("gpt-oss")), REF)
        self.assertEqual(a.instantanes, 4)
        self.assertEqual(a.changer_memoire("econome")["instantanes_max"], 2)
        with self.assertRaises(ValueError):
            a.changer_memoire("turbo")


class TestRefus(unittest.TestCase):
    def _refus(self, chemin, changer, attendu: str):
        g = ouvrir(chemin)
        changer(g)
        with self.assertRaises(ModeleNonPrisEnCharge) as e:
            A.ouvrir(g, REF)
        self.assertIn(attendu, str(e.exception))

    def test_refus_propres(self):
        def sans_cle(cle):
            return lambda g: g.meta.pop(cle)

        def cle(c, v):
            return lambda g: g.meta.__setitem__(c, v)

        def sans(nom):
            return lambda g: g.tenseurs.pop(nom)

        def intrus(nom, modele):
            return lambda g: g.tenseurs.__setitem__(nom, dataclasses.replace(g.tenseurs[modele], nom=nom))

        def tenseur(nom, **champs):
            return lambda g: g.tenseurs.__setitem__(nom, dataclasses.replace(g.tenseurs[nom], **champs))

        phi, mis, oss, ds = (miniature(f) for f in FAMILLES)
        self._refus(phi, sans_cle("phi3.block_count"), "phi3.block_count absente")
        self._refus(phi, sans("blk.1.ffn_up.weight"), "blk.1.ffn_up.weight absent")
        self._refus(phi, cle("phi3.expert_count", 16), "experts")
        self._refus(phi, intrus("blk.0.truc.weight", "blk.0.ffn_norm.weight"), "tenseurs inattendus")
        self._refus(phi, cle("phi3.rope.scaling.type", "yarn"), "rope.scaling.factor")
        self._refus(phi, tenseur("blk.0.attn_qkv.weight", type=34), "TQ1_0")      # format non décodé
        self._refus(mis, cle("mistral3.rope.scaling.type", "dynamique"), "dynamique")
        self._refus(mis, lambda g: (g.meta.pop("mistral3.rope.scaling.original_context_length"),
                                    g.meta.__setitem__("mistral3.rope.scaling.type", "none")), "original_context_length")
        self._refus(oss, sans("blk.1.attn_sinks.weight"), "attn_sinks")
        self._refus(oss, cle("gpt-oss.expert_used_count", 9), "9 experts actifs")
        self._refus(ds, lambda g: [g.tenseurs.pop(f"blk.0.attn_{n}_b.weight") for n in "kv"], "latente illisible")
        self._refus(ds, cle("deepseek2.expert_gating_func", 3), "expert_gating_func")
        self._refus(ds, intrus("blk.3.attn_norm.weight", "blk.0.attn_norm.weight"), "MTP")
        with self.assertRaises(ModeleNonPrisEnCharge):
            A.classe("phi3")().charger(ouvrir(mis), REF)                  # mauvais general.architecture
        with self.assertRaises(ModeleNonPrisEnCharge):
            A.classe("deepseek2")().charger(ouvrir(ds), None)              # pas de backend
        with mock.patch.object(TK, "NUMPY_MAX_OCTETS", 1000), self.assertRaises(ModeleNonPrisEnCharge) as e:
            A.ouvrir(ouvrir(phi), REF)
        self.assertIn("réservée aux miniatures", str(e.exception))

    def test_images_et_jetons(self):
        for fam in FAMILLES:
            a = A.ouvrir(ouvrir(miniature(fam)), REF, A.Plan(contexte=64))
            with self.assertRaises(ValueError):
                a.avancer([1], a.etat_neuf(), images=[np.zeros((2, 2))])
            with self.assertRaises(ValueError):
                a.avancer([a.vocabulaire], a.etat_neuf())
            with self.assertRaises(ValueError):
                a.avancer([], a.etat_neuf())

    def test_registre(self):
        from lumen_moteur.architectures import deepseek2, gptoss, mistral3, phi3
        attendus = {"phi3": phi3.Phi3, "mistral3": mistral3.Mistral3, "gpt-oss": gptoss.GptOss,
                    "gptoss": gptoss.GptOss, "deepseek2": deepseek2.DeepSeek2}
        for nom, cls in attendus.items():
            self.assertIs(A.classe(nom), cls)
            self.assertIn(nom, A.connues())

    def test_facteurs_yarn_contre_ggml(self):
        """facteurs_yarn redonne exactement l'angle de rope_yarn de ggml : θ_extrap / f_i = interpolation mélangée."""
        dims, base, f, orig = 64, 150000.0, 32.0, 4096
        fac = TK.facteurs_yarn(dims, base, f, orig).astype(np.float64)
        attendu = angles(50, dims, base, yarn=(f, orig))
        obtenu = angles(50, dims, base, facteurs=fac)
        self.assertLess(float(np.abs(obtenu - attendu).max() / np.abs(attendu).max()), 1e-6)


# ---------------------------------------------------------------------------------------------------------------
# Contre llama.cpp (facultatif : LUMEN_A7_LLAMACPP=1)

def _llama_server() -> Path | None:
    import glob
    import os
    chemin = os.environ.get("LUMEN_LLAMA_SERVER")
    if chemin:
        return Path(chemin)
    trouves = sorted(glob.glob("/opt/homebrew/Cellar/ollama/*/libexec/lib/ollama/llama-server"))
    return Path(trouves[-1]) if trouves else None


@unittest.skipUnless(__import__("os").environ.get("LUMEN_A7_LLAMACPP") == "1" and _llama_server() is not None,
                     "contre llama.cpp : LUMEN_A7_LLAMACPP=1 et le llama-server d'Ollama (ou LUMEN_LLAMA_SERVER)")
class TestContreLlamaCpp(unittest.TestCase):
    """Les miniatures (poids F32, cache f32) lues par le llama-server livré avec Ollama, lancé DIRECTEMENT sur le
    fichier, sur le processeur (--device none, sous nice -n 19) : log-probabilités du jeton suivant (n_probs) contre
    les nôtres (numpy), après 5, 20 et 40 jetons. Relevé le 27/11/2026 (Ollama 0.40.18) : même premier jeton partout et
    moins de 1,2e-3 d'écart, MXFP4 compris (2,7e-2 : llama.cpp quantifie alors les activations en 8 bits).
    Le pré-découpage des miniatures est mis à « qwen2 » et general.name rendu neutre (llama.cpp change le vocabulaire
    d'un modèle nommé « phi3 ») : seuls des identifiants de jetons sont envoyés. Les jetons qui laissent un caractère
    UTF-8 coupé n'ont pas de probabilités chez llama-server : interdits par logit_bias, et les log-probabilités sont
    comparées relativement à la meilleure (indépendant d'une renormalisation)."""

    CAS = {"phi3": ("phi3", {}), "phi3-separes": ("phi3", dict(qkv=0, rope_dims=64, longrope=0, lies=0)),
           "mistral3": ("mistral3", {}), "mistral3-yarn-seul": ("mistral3", dict(temperature=0, log_mul=0)),
           "gpt-oss": ("gpt-oss", {}), "gpt-oss-mxfp4": ("gpt-oss", {}),
           "deepseek2-v3": ("deepseek2", dict(q_lora=64, routeur=2, biais_choix=1, normer=1, echelle_poids=2.5)),
           "deepseek2-kvb": ("deepseek2", dict(q_lora=64, absorbe=0))}

    def _relever(self, chemin: Path, ids_par_prompt, bannis):
        import json
        import socket
        import subprocess
        import time
        import urllib.request
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        commande = ["nice", "-n", "19", str(_llama_server()), "-m", str(chemin), "--host", "127.0.0.1", "--port",
                    str(port), "-c", "256", "-np", "1", "-t", "4", "--cache-type-k", "f32", "--cache-type-v", "f32",
                    "--device", "none", "-ngl", "0", "--no-webui"]
        serveur = subprocess.Popen(commande, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            for _ in range(150):
                try:
                    urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1).read()
                    break
                except Exception:
                    if serveur.poll() is not None:
                        self.fail("llama-server arrêté : " + " | ".join(
                            l for l in serveur.stdout.read().splitlines() if " E " in l)[:600])
                    time.sleep(0.2)
            sorties = []
            for ids in ids_par_prompt:
                corps = json.dumps({"prompt": ids, "n_predict": 1, "temperature": 0, "n_probs": 8,
                                    "cache_prompt": False, "post_sampling_probs": False,
                                    "logit_bias": [[i, False] for i in bannis]}).encode()
                req = urllib.request.Request(f"http://127.0.0.1:{port}/completion", corps,
                                             {"Content-Type": "application/json"})
                sorties.append(json.loads(urllib.request.urlopen(req, timeout=120).read())
                               ["completion_probabilities"][0]["top_logprobs"])
            return sorties
        finally:
            serveur.terminate()
            serveur.wait(10)

    def test_log_probabilites(self):
        from lumen_moteur.tokeniseur import Tokeniseur
        general = FA.FB._general

        def neutre(c, arch, *a, **k):
            general(c, arch, *a, **k)
            c.texte("general.name", "Miniature A7")

        dossier = Path(tempfile.mkdtemp(dir=DOSSIER))
        with mock.patch.object(FA.FB, "_general", neutre), \
                mock.patch.dict(FA.TOKENISEURS, {k: ("qwen2",) + v[1:] for k, v in FA.TOKENISEURS.items()}):
            for nom, (arch, tailles) in self.CAS.items():
                with self.subTest(cas=nom):
                    chemin = FA.fabriquer(arch, dossier, "F32", "MXFP4" if nom.endswith("mxfp4") else None, **tailles)
                    g = ouvrir(chemin)
                    a = A.ouvrir(g, REF, A.Plan(type_kv="f32", contexte=256))
                    tok = Tokeniseur(g.meta)
                    bannis = []
                    for i in range(a.vocabulaire):
                        try:
                            bytes(tok.octets([i])).decode("utf-8")
                        except UnicodeDecodeError:
                            bannis.append(i)
                    prompts = [[int(i) for i in np.random.default_rng(n).integers(0, 250, n)] for n in (5, 20, 40)]
                    for ids, top in zip(prompts, self._relever(chemin, prompts, bannis)):
                        z = np.asarray(a.avancer(ids, a.etat_neuf()), np.float64)[0]
                        lp = z - z.max() - np.log(np.exp(z - z.max()).sum())
                        garde = [t for t in top if t["id"] not in bannis]
                        permis = lp.copy()
                        permis[bannis] = -np.inf
                        self.assertEqual(int(np.argmax(permis)), garde[0]["id"])
                        ecart = max(abs((lp[t["id"]] - lp[garde[0]["id"]]) - (t["logprob"] - garde[0]["logprob"]))
                                    for t in garde)
                        self.assertLess(ecart, 5e-2 if nom.endswith("mxfp4") else 5e-3)


if __name__ == "__main__":
    unittest.main()
