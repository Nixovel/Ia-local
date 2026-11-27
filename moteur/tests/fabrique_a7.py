# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Miniatures du lot A7 (phi3, gpt-oss, mistral3, deepseek2) : GGUF à poids aléatoires, avec les vrais noms de tenseurs
et les vraies clés de chaque architecture (relevés dans llama.cpp et transformers, pour comprendre ; aucun vrai
modèle n'est sur la machine), à dimensions réduites. Elles RÉUTILISENT l'écrivain et les tirages de tests/fabrique.py
(ecrire, poids_aleatoires, vocab_gpt2…) sans modifier ce fichier.

  fabriquer(architecture, dossier, formats="Q8_0", formats_experts=None, graine=None, **tailles) -> Path
  planifier(architecture, formats="Q8_0", formats_experts=None, graine=None, **tailles) -> (meta, tenseurs)

  formats          un format ggml ou une liste, pris tour à tour par les matrices (un format dont les blocs ne divisent
                   pas une ligne se replie sur Q8_0, puis F16) ;
  formats_experts  celui des experts empilés (*_exps) ; « MXFP4 » (gpt-oss) est tiré ici (échelle E8M0 entre 2⁻¹⁰ et
                   2⁻⁴), car fabrique.py ne le connaît pas (quants.DECODEURS_A_INSCRIRE) ;
  tailles          voir DEFAUTS (dimensions, et ce qui change le calcul : RoPE partielle, LongRoPE, YaRN, température,
                   fenêtre, routeur, forme de l'attention latente…).
Les normes, biais, puits et facteurs gardent le format du vrai modèle (F32). Tokeniseur : BPE par octets (gpt2) avec
les jetons spéciaux de la famille et son pré-découpage (gpt-4o, tekken, deepseek-llm), pour les tests du générateur.
"""
from __future__ import annotations

import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import fabrique as FB  # noqa: E402

C, U = FB.CONTROLE, FB.UTILISATEUR
SPECIAUX = {
    "phi3": [("<|endoftext|>", C), ("<|system|>", U), ("<|user|>", U), ("<|assistant|>", U), ("<|end|>", U)],
    "gpt-oss": [(j, C) for j in ("<|startoftext|>", "<|endoftext|>", "<|start|>", "<|end|>", "<|message|>",
                                 "<|channel|>", "<|constrain|>", "<|return|>", "<|call|>")],
    "mistral3": [(j, C) for j in ("<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[TOOL_CALLS]", "[SYSTEM_PROMPT]",
                                  "[/SYSTEM_PROMPT]")],
    "deepseek2": [(j, C) for j in ("<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜User｜>", "<｜Assistant｜>")],
}
TOKENISEURS = {"phi3": ("gpt-4o", "<|endoftext|>", "<|end|>"), "gpt-oss": ("gpt-4o", "<|startoftext|>", "<|return|>"),
               "mistral3": ("tekken", "<s>", "</s>"),
               "deepseek2": ("deepseek-llm", "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>")}

_COMMUN = dict(couches=2, plongement=256, tetes=4, tetes_kv=2, dim_tete=64, contexte=4096, fusions=200)
DEFAUTS: dict[str, dict] = {
    # Phi-4-mini en petit : RoPE partielle (48 dimensions sur 64), LongRoPE (origine 512 < contexte : facteurs longs
    # pour un Plan.contexte > 512), attn_factor 1,19 sur les dimensions tournées, plongements liés, qkv et porte-haut
    # fusionnés ; fenetre : attention.sliding_window écrite (ignorée, comme llama.cpp)
    "phi3": dict(_COMMUN, ff=512, rope_dims=48, longrope=1, origine=512, attn_factor=1.19, lies=1, qkv=1, fenetre=16),
    # Ministral 3 en petit : YaRN (facteur 4, origine 16) et température β = 0,1 au-delà de 16 positions
    "mistral3": dict(_COMMUN, ff=512, yarn=4, origine=16, log_mul=0.1, temperature=0.1, lies=1),
    # gpt-oss en petit : couche 0 à fenêtre de 8, couche 1 complète ; YaRN facteur 4, origine 256 ; 4 experts dont 2
    "gpt-oss": dict(_COMMUN, experts=4, experts_actifs=2, ff_expert=128, fenetre=8, yarn=4, origine=256,
                    base=150000),
    # DeepSeek-V2-Lite en petit : couche 0 dense, puis experts (softmax, 1 partagé) ; MLA absorbée (k_b, v_b) ; YaRN
    "deepseek2": dict(couches=3, plongement=256, tetes=4, contexte=4096, fusions=200, q_lora=0, kv_lora=64,
                      rope_dims=32, nope=32, dim_v=32, denses=1, ff=512, experts=4, experts_actifs=2, ff_expert=64,
                      partages=1, absorbe=1, routeur=1, biais_choix=0, normer=0, echelle_poids=1.0, yarn=4,
                      origine=64, log_mul=0.0707),
}
ARCHITECTURES = tuple(DEFAUTS)


def _formats(formats) -> tuple[str, ...]:
    return (formats,) if isinstance(formats, str) else tuple(formats)


def poids_mxfp4(dims: tuple[int, ...], rng: np.random.Generator) -> np.ndarray:
    """Octets MXFP4 aléatoires : quartets quelconques, échelle E8M0 entre 2⁻¹⁰ et 2⁻⁴ (poids sous 0,75)."""
    n = int(np.prod(dims))
    blocs = rng.integers(0, 256, size=(n // 32, 17), dtype=np.uint8)
    blocs[:, 0] = rng.integers(118, 125, size=n // 32)
    return blocs.reshape(-1)


class _Tirage:
    """Formats et octets des matrices, tour à tour, et des petits tenseurs F32."""

    def __init__(self, formats, formats_experts, rng):
        self.formats, self.experts = _formats(formats), _formats(formats_experts or formats)
        self.rng, self.i, self.j = rng, 0, 0

    def _choisir(self, liste, k, ne0):
        f = liste[k % len(liste)]
        bloc = FB.TYPES[FB.NUMEROS[f]][1]
        if ne0 % bloc:
            f = "Q8_0" if ne0 % 32 == 0 else "F16"
        return f

    def matrice(self, nom: str, dims: tuple[int, ...]) -> FB.TenseurEcrit:
        if "_exps." in nom:
            f = self._choisir(self.experts, self.j, dims[0])
            self.j += 1
        else:
            f = self._choisir(self.formats, self.i, dims[0])
            self.i += 1
        octets = poids_mxfp4(dims, self.rng) if f == "MXFP4" else FB.poids_aleatoires(f, dims, self.rng, nom)
        return FB.TenseurEcrit(nom, dims, f, octets)

    def f32(self, nom: str, dims: tuple[int, ...], valeurs: np.ndarray | None = None) -> FB.TenseurEcrit:
        if valeurs is None:
            return FB.TenseurEcrit(nom, dims, "F32", FB.poids_aleatoires("F32", dims, self.rng, nom))
        v = np.ascontiguousarray(np.asarray(valeurs, dtype="<f4").reshape(-1))
        return FB.TenseurEcrit(nom, dims, "F32", v.view(np.uint8))


def _entete(arch: str, t: dict):
    c = FB._Cles()
    FB._general(c, arch)
    pre, bos, eos = TOKENISEURS["gpt-oss" if arch == "gptoss" else arch]
    vocab = FB.vocab_gpt2(SPECIAUX["gpt-oss" if arch == "gptoss" else arch], t["fusions"])
    return c, vocab, (pre, bos, eos)


def _tokeniseur(c, vocab, pre, bos, eos) -> None:
    FB._tokeniseur_gpt2(c, vocab, pre, {"bos": bos, "eos": eos})
    FB._fin(c)


def _phi3(t: dict, ti: _Tirage):
    E, F, H, Hkv, D, L = t["plongement"], t["ff"], t["tetes"], t["tetes_kv"], t["dim_tete"], t["couches"]
    c, vocab, tok = _entete("phi3", t)
    c.u32("phi3.context_length", t["contexte"])
    c.u32("phi3.rope.scaling.original_context_length", t["origine"])
    c.f32("phi3.rope.scaling.attn_factor", t["attn_factor"])
    c.u32("phi3.embedding_length", E)
    c.u32("phi3.feed_forward_length", F)
    c.u32("phi3.block_count", L)
    c.u32("phi3.attention.head_count", H)
    c.u32("phi3.attention.head_count_kv", Hkv)
    c.f32("phi3.attention.layer_norm_rms_epsilon", 1e-5)
    c.u32("phi3.rope.dimension_count", t["rope_dims"])
    c.f32("phi3.rope.freq_base", 10000.0)
    if t["fenetre"]:
        c.u32("phi3.attention.sliding_window", t["fenetre"])
    _tokeniseur(c, vocab, *tok)
    V = len(vocab.jetons)
    out = [ti.matrice("token_embd.weight", (E, V))]
    if t["longrope"]:
        p = t["rope_dims"] // 2
        out.append(ti.f32("rope_factors_long.weight", (p,), 1.0 + 3.0 * ti.rng.random(p)))
        out.append(ti.f32("rope_factors_short.weight", (p,), 1.0 + 0.2 * ti.rng.random(p)))
    for l in range(L):
        b = f"blk.{l}."
        out.append(ti.f32(b + "attn_norm.weight", (E,)))
        if t["qkv"]:
            out.append(ti.matrice(b + "attn_qkv.weight", (E, (H + 2 * Hkv) * D)))
        else:
            out += [ti.matrice(b + "attn_q.weight", (E, H * D)), ti.matrice(b + "attn_k.weight", (E, Hkv * D)),
                    ti.matrice(b + "attn_v.weight", (E, Hkv * D))]
        out.append(ti.matrice(b + "attn_output.weight", (H * D, E)))
        out.append(ti.f32(b + "ffn_norm.weight", (E,)))
        out.append(ti.matrice(b + "ffn_up.weight", (E, 2 * F)))
        out.append(ti.matrice(b + "ffn_down.weight", (F, E)))
    out.append(ti.f32("output_norm.weight", (E,)))
    if not t["lies"]:
        out.append(ti.matrice("output.weight", (E, V)))
    return c, out


def _mistral3(t: dict, ti: _Tirage):
    E, F, H, Hkv, D, L = t["plongement"], t["ff"], t["tetes"], t["tetes_kv"], t["dim_tete"], t["couches"]
    c, vocab, tok = _entete("mistral3", t)
    c.u32("mistral3.block_count", L)
    c.u32("mistral3.context_length", t["contexte"])
    c.u32("mistral3.embedding_length", E)
    c.u32("mistral3.feed_forward_length", F)
    c.u32("mistral3.attention.head_count", H)
    c.u32("mistral3.attention.head_count_kv", Hkv)
    c.f32("mistral3.rope.freq_base", 1000000.0)
    c.f32("mistral3.attention.layer_norm_rms_epsilon", 1e-5)
    c.u32("mistral3.attention.key_length", D)
    c.u32("mistral3.attention.value_length", D)
    c.u32("mistral3.rope.dimension_count", D)
    if t["yarn"] or t["temperature"]:
        c.u32("mistral3.rope.scaling.original_context_length", t["origine"])
    if t["yarn"]:
        c.texte("mistral3.rope.scaling.type", "yarn")
        c.f32("mistral3.rope.scaling.factor", t["yarn"])
        c.f32("mistral3.rope.scaling.yarn_beta_fast", 32.0)
        c.f32("mistral3.rope.scaling.yarn_beta_slow", 1.0)
        if t["log_mul"]:
            c.f32("mistral3.rope.scaling.yarn_log_multiplier", t["log_mul"])
    if t["temperature"]:
        c.f32("mistral3.attention.temperature_scale", t["temperature"])
    _tokeniseur(c, vocab, *tok)
    V = len(vocab.jetons)
    out = [ti.matrice("token_embd.weight", (E, V))]
    for l in range(L):
        b = f"blk.{l}."
        out += [ti.f32(b + "attn_norm.weight", (E,)), ti.matrice(b + "attn_q.weight", (E, H * D)),
                ti.matrice(b + "attn_k.weight", (E, Hkv * D)), ti.matrice(b + "attn_v.weight", (E, Hkv * D)),
                ti.matrice(b + "attn_output.weight", (H * D, E)), ti.f32(b + "ffn_norm.weight", (E,)),
                ti.matrice(b + "ffn_gate.weight", (E, F)), ti.matrice(b + "ffn_up.weight", (E, F)),
                ti.matrice(b + "ffn_down.weight", (F, E))]
    out.append(ti.f32("output_norm.weight", (E,)))
    if not t["lies"]:
        out.append(ti.matrice("output.weight", (E, V)))
    return c, out


def _gptoss(t: dict, ti: _Tirage, arch: str = "gpt-oss"):
    E, H, Hkv, D, L = t["plongement"], t["tetes"], t["tetes_kv"], t["dim_tete"], t["couches"]
    N, k, Fe = t["experts"], t["experts_actifs"], t["ff_expert"]
    c, vocab, tok = _entete(arch, t)
    a = arch + "."
    c.u32(a + "block_count", L)
    c.u32(a + "context_length", t["contexte"])
    c.u32(a + "embedding_length", E)
    c.u32(a + "feed_forward_length", Fe)
    c.u32(a + "attention.head_count", H)
    c.u32(a + "attention.head_count_kv", Hkv)
    c.f32(a + "rope.freq_base", float(t["base"]))
    c.f32(a + "attention.layer_norm_rms_epsilon", 1e-5)
    c.u32(a + "expert_count", N)
    c.u32(a + "expert_used_count", k)
    c.u32(a + "attention.key_length", D)
    c.u32(a + "attention.value_length", D)
    c.u32(a + "attention.sliding_window", t["fenetre"])
    c.u32(a + "expert_feed_forward_length", Fe)
    if t["yarn"]:
        c.texte(a + "rope.scaling.type", "yarn")
        c.f32(a + "rope.scaling.factor", t["yarn"])
        c.u32(a + "rope.scaling.original_context_length", t["origine"])
    _tokeniseur(c, vocab, *tok)
    V = len(vocab.jetons)
    out = [ti.matrice("token_embd.weight", (E, V))]
    for l in range(L):
        b = f"blk.{l}."
        out += [ti.f32(b + "attn_norm.weight", (E,)),
                ti.matrice(b + "attn_q.weight", (E, H * D)), ti.f32(b + "attn_q.bias", (H * D,)),
                ti.matrice(b + "attn_k.weight", (E, Hkv * D)), ti.f32(b + "attn_k.bias", (Hkv * D,)),
                ti.matrice(b + "attn_v.weight", (E, Hkv * D)), ti.f32(b + "attn_v.bias", (Hkv * D,)),
                ti.matrice(b + "attn_output.weight", (H * D, E)), ti.f32(b + "attn_output.bias", (E,)),
                ti.f32(b + "attn_sinks.weight", (H,), ti.rng.standard_normal(H)),
                ti.f32(b + "post_attention_norm.weight", (E,)),
                ti.f32(b + "ffn_gate_inp.weight", (E, N)), ti.f32(b + "ffn_gate_inp.bias", (N,)),
                ti.matrice(b + "ffn_gate_exps.weight", (E, Fe, N)), ti.f32(b + "ffn_gate_exps.bias", (Fe, N)),
                ti.matrice(b + "ffn_up_exps.weight", (E, Fe, N)), ti.f32(b + "ffn_up_exps.bias", (Fe, N)),
                ti.matrice(b + "ffn_down_exps.weight", (Fe, E, N)), ti.f32(b + "ffn_down_exps.bias", (E, N))]
    out += [ti.f32("output_norm.weight", (E,)), ti.matrice("output.weight", (E, V))]
    return c, out


def _deepseek2(t: dict, ti: _Tirage):
    E, H, L, Cl, R = t["plongement"], t["tetes"], t["couches"], t["kv_lora"], t["rope_dims"]
    nope, Dv, N, Fe, S, Fd, ql = t["nope"], t["dim_v"], t["experts"], t["ff_expert"], t["partages"], t["ff"], t["q_lora"]
    c, vocab, tok = _entete("deepseek2", t)
    a = "deepseek2."
    c.u32(a + "block_count", L)
    c.u32(a + "context_length", t["contexte"])
    c.u32(a + "embedding_length", E)
    c.u32(a + "feed_forward_length", Fd)
    c.u32(a + "attention.head_count", H)
    c.u32(a + "attention.head_count_kv", 1 if t["absorbe"] else H)
    c.f32(a + "rope.freq_base", 10000.0)
    c.f32(a + "attention.layer_norm_rms_epsilon", 1e-6)
    c.u32(a + "expert_used_count", t["experts_actifs"])
    c.u32(a + "leading_dense_block_count", t["denses"])
    c.u32(a + "vocab_size", len(vocab.jetons))
    if ql:
        c.u32(a + "attention.q_lora_rank", ql)
    c.u32(a + "attention.kv_lora_rank", Cl)
    if t["absorbe"]:
        c.u32(a + "attention.key_length", Cl + R)
        c.u32(a + "attention.value_length", Cl)
        c.u32(a + "attention.key_length_mla", nope + R)
        c.u32(a + "attention.value_length_mla", Dv)
    else:
        c.u32(a + "attention.key_length", nope + R)
        c.u32(a + "attention.value_length", Dv)
    c.u32(a + "expert_feed_forward_length", Fe)
    c.u32(a + "expert_count", N)
    c.u32(a + "expert_shared_count", S)
    c.f32(a + "expert_weights_scale", t["echelle_poids"])
    c.oui_non(a + "expert_weights_norm", bool(t["normer"]))
    c.u32(a + "expert_gating_func", t["routeur"])
    c.u32(a + "rope.dimension_count", R)
    if t["yarn"]:
        c.texte(a + "rope.scaling.type", "yarn")
        c.f32(a + "rope.scaling.factor", t["yarn"])
        c.u32(a + "rope.scaling.original_context_length", t["origine"])
        c.f32(a + "rope.scaling.yarn_log_multiplier", t["log_mul"])
    _tokeniseur(c, vocab, *tok)
    V = len(vocab.jetons)
    out = [ti.matrice("token_embd.weight", (E, V))]
    for l in range(L):
        b = f"blk.{l}."
        out.append(ti.f32(b + "attn_norm.weight", (E,)))
        if ql:
            out += [ti.matrice(b + "attn_q_a.weight", (E, ql)), ti.f32(b + "attn_q_a_norm.weight", (ql,)),
                    ti.matrice(b + "attn_q_b.weight", (ql, H * (nope + R)))]
        else:
            out.append(ti.matrice(b + "attn_q.weight", (E, H * (nope + R))))
        out += [ti.matrice(b + "attn_kv_a_mqa.weight", (E, Cl + R)), ti.f32(b + "attn_kv_a_norm.weight", (Cl,))]
        if t["absorbe"]:
            out += [ti.matrice(b + "attn_k_b.weight", (nope, Cl, H)), ti.matrice(b + "attn_v_b.weight", (Cl, Dv, H))]
        else:
            out.append(ti.matrice(b + "attn_kv_b.weight", (Cl, H * (nope + Dv))))
        out += [ti.matrice(b + "attn_output.weight", (H * Dv, E)), ti.f32(b + "ffn_norm.weight", (E,))]
        if l < t["denses"]:
            out += [ti.matrice(b + "ffn_gate.weight", (E, Fd)), ti.matrice(b + "ffn_up.weight", (E, Fd)),
                    ti.matrice(b + "ffn_down.weight", (Fd, E))]
        else:
            out.append(ti.f32(b + "ffn_gate_inp.weight", (E, N)))
            if t["biais_choix"]:
                out.append(ti.f32(b + "exp_probs_b.bias", (N,), 0.1 * ti.rng.standard_normal(N)))
            out += [ti.matrice(b + "ffn_gate_exps.weight", (E, Fe, N)), ti.matrice(b + "ffn_up_exps.weight", (E, Fe, N)),
                    ti.matrice(b + "ffn_down_exps.weight", (Fe, E, N))]
            if S:
                out += [ti.matrice(b + "ffn_gate_shexp.weight", (E, S * Fe)),
                        ti.matrice(b + "ffn_up_shexp.weight", (E, S * Fe)),
                        ti.matrice(b + "ffn_down_shexp.weight", (S * Fe, E))]
    out += [ti.f32("output_norm.weight", (E,)), ti.matrice("output.weight", (E, V))]
    return c, out


_CONSTRUCTEURS = {"phi3": _phi3, "mistral3": _mistral3, "gpt-oss": _gptoss, "deepseek2": _deepseek2}


def planifier(architecture: str, formats="Q8_0", formats_experts=None, graine: int | None = None, **tailles):
    """(meta, tenseurs) d'une miniature, sans rien écrire. architecture : phi3, mistral3, gpt-oss (ou « gptoss », la
    même avec le nom de la conversion d'Ollama), deepseek2."""
    cle = "gpt-oss" if architecture == "gptoss" else architecture
    if cle not in DEFAUTS:
        raise ValueError(f"architecture « {architecture} » inconnue de fabrique_a7 : {', '.join(ARCHITECTURES)}")
    inconnues = sorted(set(tailles) - set(DEFAUTS[cle]))
    if inconnues:
        raise TypeError(f"{architecture} : tailles inconnues {inconnues} (connues : {', '.join(DEFAUTS[cle])})")
    t = dict(DEFAUTS[cle], **tailles)
    rng = np.random.default_rng(zlib.crc32(architecture.encode()) if graine is None else graine)
    ti = _Tirage(formats, formats_experts, rng)
    if cle == "gpt-oss":
        meta, tenseurs = _gptoss(t, ti, architecture)
    else:
        meta, tenseurs = _CONSTRUCTEURS[cle](t, ti)
    return dict(meta), tenseurs


def fabriquer(architecture: str, dossier, formats="Q8_0", formats_experts=None, graine: int | None = None,
              **tailles) -> Path:
    """Écrit une miniature dans `dossier` (créé au besoin) et rend son chemin."""
    meta, tenseurs = planifier(architecture, formats, formats_experts, graine, **tailles)
    dossier = Path(dossier)
    dossier.mkdir(parents=True, exist_ok=True)
    empreinte = zlib.crc32(repr((_formats(formats), formats_experts, graine, sorted(tailles.items()))).encode())
    return FB.ecrire(dossier / f"{architecture}-{empreinte:08x}.gguf", meta, tenseurs)


__all__ = ["ARCHITECTURES", "DEFAUTS", "fabriquer", "planifier", "poids_mxfp4"]
