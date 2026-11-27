# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
deepseek2 : DeepSeek-V2-Lite (16B, 2,4B actifs), DeepSeek-V2 / V2.5, et les modèles à l'architecture de DeepSeek-V3
que llama.cpp convertit sous ce nom (Moonlight-16B-A3B de Moonshot…), écrits contre l'interface de calcul F (lot A7
de docs/multiplateforme.md). Attention latente (MLA) et experts avec experts partagés.

En-tête (clés deepseek2.*) : block_count L, embedding_length E, attention.head_count H, attention.q_lora_rank (0 ou
absent : q direct, comme V2-Lite), attention.kv_lora_rank C (512), rope.dimension_count R (64),
attention.key_length_mla (nope + R = 192) et attention.value_length_mla (128) — ou, conversions plus anciennes,
attention.key_length et value_length —, leading_dense_block_count, feed_forward_length (couches denses),
expert_count N, expert_used_count k, expert_shared_count S, expert_feed_forward_length Fe, expert_weights_scale,
expert_weights_norm, expert_gating_func (1 : softmax, 2 : sigmoïde), rope.scaling.* (YaRN de V2-Lite : factor 40,
original_context_length 4096, yarn_log_multiplier 0,0707).

Attention, pour T jetons (lecture de deepseek2.cpp de llama.cpp, pour comprendre) :
  q = lin(a, attn_q) — ou lin(rms(lin(a, attn_q_a), attn_q_a_norm), attn_q_b) —, par tête [q_nope (nope) | q_pe (R)]
  lin(a, attn_kv_a_mqa) = [c (C) | k_pe (R)] ; c = rms(c, attn_kv_a_norm) ; RoPE « normal » + YaRN sur q_pe et k_pe
  forme ABSORBÉE (attn_k_b (H, C, nope) et attn_v_b (H, v, C), conversions récentes) : une seule tête kv de C + R :
      Q = [attn_k_b_h · q_nope_h | q_pe_h] (T, H, C + R) ; K = [c | k_pe] (cache : C + R par jeton) ; V = c (la vue
      des C premières colonnes de K, pas de cache V) ; o = attention(Q, K, V) (T, H, C) ; o_h = attn_v_b_h · o_h
  forme EXPLICITE (attn_kv_b (H·(nope + v), C), conversions anciennes) : lin(c, attn_kv_b) = par tête
      [k_nope | v] ; K = [k_nope | k_pe répété par tête], Q = [q_nope | q_pe] ; caches K (H·(nope + R)) et V (H·v)
  échelle des scores : mscale² / √(nope + R), mscale = a·(1 + 0,1·ln f)·(1 + 0,1·m·ln f) (a : yarn_attn_factor de
  llama.cpp, f : facteur de YaRN, m : yarn_log_multiplier / 0,1) ; sans YaRN, 1/√(nope + R)
  x = x + lin(o, attn_output)
FFN : couches < leading_dense_block_count : SwiGLU dense (ffn_gate, ffn_up, ffn_down) ; ensuite :
  p = softmax(l) ou σ(l), l = lin(rms(x, ffn_norm), ffn_gate_inp) ; choix : k plus grands de p + exp_probs_b (biais
  de choix de V3, s'il est là) ; poids = p des choisis, ÷ leur somme si expert_weights_norm, × expert_weights_scale ;
  y = Σ poids · SwiGLU des experts + SwiGLU des experts partagés (ffn_*_shexp, largeur S·Fe).
Les groupes d'experts (expert_group_count) ne sont PAS appliqués : llama.cpp ne les applique pas non plus pour
deepseek2 (référence de justesse) ; ils ne concernent que les très gros modèles (V2 236B, V3 671B).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..catalogue import ModeleNonPrisEnCharge
from . import Plan, inscrire
from .transformeur_kv import Entete, TransformeurKV, lire_echelle_rope

ARCH = "deepseek2"
ACTIVATIONS_ROUTEUR = {1: "softmax", 2: "sigmoid"}       # expert_gating_func (llama.cpp : 3 = softmax_weight)


class Config:
    """Ce que deepseek2 lit de l'en-tête (voir l'en-tête du module)."""

    def __init__(self, gguf):
        if gguf.meta.get("general.architecture") != ARCH:
            raise ModeleNonPrisEnCharge(f"deepseek2.py lit general.architecture = « {ARCH} », pas "
                                        f"« {gguf.meta.get('general.architecture')} »")
        e = Entete(gguf, ARCH)
        self.couches = L = e.entier("block_count", obligatoire=True)
        self.plongement = E = e.entier("embedding_length", obligatoire=True)
        self.tetes = H = e.entier("attention.head_count", obligatoire=True)
        self.contexte = e.entier("context_length", obligatoire=True)
        self.eps = float(e.reel("attention.layer_norm_rms_epsilon", obligatoire=True))
        self.q_lora = e.entier("attention.q_lora_rank", 0, positif=False)
        self.kv_lora = C = e.entier("attention.kv_lora_rank", obligatoire=True)
        self.rope_dims = R = e.entier("rope.dimension_count", obligatoire=True)
        if R % 2:
            raise e.refus(f"{ARCH}.rope.dimension_count = {R} : pair attendu")
        if e.cle("attention.key_length_mla") is not None:
            Dqk, self.dim_v = e.entier("attention.key_length_mla"), e.entier("attention.value_length_mla",
                                                                              obligatoire=True)
        else:
            Dqk, self.dim_v = e.entier("attention.key_length", obligatoire=True), e.entier("attention.value_length",
                                                                                         obligatoire=True)
        self.nope = Dqk - R
        if self.nope <= 0:
            raise e.refus(f"têtes de {Dqk} dimensions pour une RoPE de {R} : rien hors RoPE")
        self.rope_base = float(e.cle("rope.freq_base", 10000.0))
        self.rope = lire_echelle_rope(e, R, self.rope_base, deepseek=True)
        f = self.rope.facteur if self.rope.type in ("yarn", "linear") else 1.0
        mscale = self.rope.attn_factor * (1.0 + 0.1 * math.log(f)) * (1.0 + 0.1 * self.rope.log_mul * math.log(f))
        self.echelle = mscale * mscale / math.sqrt(Dqk)
        self.denses = e.entier("leading_dense_block_count", 0, positif=False)
        self.experts = N = e.entier("expert_count", 0, positif=False)
        if self.denses < L and not N:
            raise e.refus("couches à experts sans deepseek2.expert_count")
        self.experts_actifs = k = e.entier("expert_used_count", 0, positif=False)
        if N and not 0 < k <= N:
            raise e.refus(f"{k} experts actifs pour {N}")
        self.partages = e.entier("expert_shared_count", 0, positif=False)
        self.echelle_poids = float(e.cle("expert_weights_scale", 0.0) or 0.0) or 1.0
        self.normer_poids = bool(e.cle("expert_weights_norm", False))
        fonction = int(e.cle("expert_gating_func", 1) or 1)
        if fonction not in ACTIVATIONS_ROUTEUR:
            raise e.refus(f"{ARCH}.expert_gating_func = {fonction} : 1 (softmax) ou 2 (sigmoïde) attendu")
        self.routeur = ACTIVATIONS_ROUTEUR[fonction]
        # Tenseurs
        V, E_emb = e.exiger("token_embd.weight")
        if E_emb != E:
            raise e.refus(f"token_embd.weight de largeur {E_emb}, {ARCH}.embedding_length = {E}")
        self.vocabulaire = V
        self.lies = not e.a("output.weight")
        vus = {"token_embd.weight", "output_norm.weight"}
        if not self.lies:
            e.exiger("output.weight", (V, E))
            vus.add("output.weight")
        e.exiger("output_norm.weight", (E,))
        self.absorbe = e.a("blk.0.attn_k_b.weight")
        if not self.absorbe and not e.a("blk.0.attn_kv_b.weight"):
            raise e.refus("ni attn_k_b / attn_v_b ni attn_kv_b dans la couche 0 : attention latente illisible")
        nope, Dv = self.nope, self.dim_v
        self.ff = Fd = e.entier("feed_forward_length", e.forme("blk.0.ffn_gate.weight")[0]
                                if e.a("blk.0.ffn_gate.weight") else None)
        Fe = self.ff_expert = e.entier("expert_feed_forward_length", 0, positif=False)
        S = self.partages
        for l in range(L):
            att = {"attn_norm.weight": (E,), "attn_kv_a_mqa.weight": (C + R, E), "attn_kv_a_norm.weight": (C,),
                   "attn_output.weight": (E, H * Dv), "ffn_norm.weight": (E,)}
            if self.q_lora:
                att |= {"attn_q_a.weight": (self.q_lora, E), "attn_q_a_norm.weight": (self.q_lora,),
                        "attn_q_b.weight": (H * (nope + R), self.q_lora)}
            else:
                att["attn_q.weight"] = (H * (nope + R), E)
            if self.absorbe:
                att |= {"attn_k_b.weight": (H, C, nope), "attn_v_b.weight": (H, Dv, C)}
            else:
                att["attn_kv_b.weight"] = (H * (nope + Dv), C)
            if l < self.denses:
                if not Fd:
                    raise e.refus("couche dense sans feed_forward_length")
                att |= {"ffn_gate.weight": (Fd, E), "ffn_up.weight": (Fd, E), "ffn_down.weight": (E, Fd)}
            else:
                if not Fe:
                    raise e.refus("couches à experts sans expert_feed_forward_length")
                att |= {"ffn_gate_inp.weight": (N, E), "ffn_gate_exps.weight": (N, Fe, E),
                        "ffn_up_exps.weight": (N, Fe, E), "ffn_down_exps.weight": (N, E, Fe)}
                if S:
                    att |= {"ffn_gate_shexp.weight": (S * Fe, E), "ffn_up_shexp.weight": (S * Fe, E),
                            "ffn_down_shexp.weight": (E, S * Fe)}
                if e.facultatif(f"blk.{l}.exp_probs_b.bias", (N,)):
                    vus.add(f"blk.{l}.exp_probs_b.bias")
            for nom, forme in att.items():
                e.exiger(f"blk.{l}.{nom}", forme)
                vus.add(f"blk.{l}.{nom}")
        if e.a(f"blk.{L}.attn_norm.weight"):
            raise e.refus(f"tenseurs au-delà de {ARCH}.block_count = {L} (couche MTP de V3 : pas encore lue)")
        e.aucun_inattendu(vus)


@inscrire(ARCH)
class DeepSeek2(TransformeurKV):
    """DeepSeek-V2(-Lite), V2.5 et l'architecture de V3 (voir l'en-tête du module)."""

    arch = ARCH

    def charger(self, gguf, F, plan: Plan | None = None) -> None:
        plan = self._verifier_plan(gguf, F, plan)
        cfg = self.cfg = Config(gguf)
        self.emb = F.poids(gguf, "token_embd.weight")
        self.tete = self.emb if cfg.lies else F.poids(gguf, "output.weight")
        self.norme = F.poids(gguf, "output_norm.weight", dense=True)
        self.facteurs = F.entree(cfg.rope.facteurs) if cfg.rope.facteurs is not None else None
        self.gain_pe = cfg.rope.gain                      # cos et sin de la RoPE × gain : q_pe et k_pe seulement
        self.couches: list[dict[str, Any]] = []
        for l in range(cfg.couches):
            b = f"blk.{l}."

            def p(nom, dense=False):
                return F.poids(gguf, b + nom, dense=dense) if b + nom in gguf.tenseurs else None
            c = {nom: p(nom + ".weight") for nom in
                 ("attn_q", "attn_q_a", "attn_q_b", "attn_kv_a_mqa", "attn_k_b", "attn_v_b", "attn_kv_b",
                  "attn_output", "ffn_gate", "ffn_up", "ffn_down", "ffn_gate_inp", "ffn_gate_exps", "ffn_up_exps",
                  "ffn_down_exps", "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp")}
            c.update({nom: p(nom + ".weight", True) for nom in
                      ("attn_norm", "attn_q_a_norm", "attn_kv_a_norm", "ffn_norm")})
            c["exp_probs_b"] = p("exp_probs_b.bias", True)
            c["dense"] = l < cfg.denses
            self.couches.append(c)
        C, R = cfg.kv_lora, cfg.rope_dims
        largeurs = ([{"K": C + R}] * cfg.couches if cfg.absorbe else
                    [{"K": cfg.tetes * (cfg.nope + R), "V": cfg.tetes * cfg.dim_v}] * cfg.couches)
        self._preparer(gguf, F, plan, largeurs=[dict(d) for d in largeurs], contexte=cfg.contexte,
                       vocabulaire=cfg.vocabulaire)

    def _entree(self, ids):
        return self.F.get_rows(self.emb, ids)

    def _sortie(self, x):
        return self.F.lin(self.F.rms_norm(x, self.norme, eps=self.cfg.eps), self.tete)

    def _tetes(self, T: int):
        """ids (T, H) i32 : 0 … H − 1 sur chaque ligne, pour appliquer attn_k_b et attn_v_b tête par tête (lin_id).
        Refait à chaque passe (jamais gardé d'une passe à l'autre : dans le jeton rejoué, c'est une constante du
        graphe tracé)."""
        return self.F.entree(np.tile(np.arange(self.cfg.tetes, dtype=np.int32), (T, 1)))

    def _rope(self, x, pos):
        F, cfg = self.F, self.cfg
        y = F.rope(x, pos, dims=cfg.rope_dims, mode="normal", base=cfg.rope_base, echelle=cfg.rope.echelle,
                   facteurs=self.facteurs)
        return y if self.gain_pe == 1.0 else F.scale(y, self.gain_pe)

    def _couches(self, x, pos, kv, vue, pos_q, par_pos):
        F, cfg = self.F, self.cfg
        T = F.forme(x)[0]
        H, C, R, nope, Dv = cfg.tetes, cfg.kv_lora, cfg.rope_dims, cfg.nope, cfg.dim_v
        ids = self._tetes(T) if cfg.absorbe else None
        for l, c in enumerate(self.couches):
            a = F.rms_norm(x, c["attn_norm"], eps=cfg.eps)
            if cfg.q_lora:
                q = F.lin(F.rms_norm(F.lin(a, c["attn_q_a"]), c["attn_q_a_norm"], eps=cfg.eps), c["attn_q_b"])
            else:
                q = F.lin(a, c["attn_q"])
            q = F.reshape(q, (T, H, nope + R))
            q_nope = F.contigu(F.vue(q, 2, 0, nope))
            q_pe = self._rope(F.contigu(F.vue(q, 2, nope, nope + R)), pos)                     # (T, H, R)
            ckv = F.lin(a, c["attn_kv_a_mqa"])                                                # (T, C + R)
            cmpr = F.rms_norm(self._colonnes(ckv, 0, C), c["attn_kv_a_norm"], eps=cfg.eps)   # (T, C)
            k_pe = self._rope(F.reshape(self._colonnes(ckv, C, C + R), (T, 1, R)), pos)        # (T, 1, R)
            if cfg.absorbe:
                Q =F.concat([F.lin_id(q_nope, c["attn_k_b"], ids), q_pe], axe=2)              # (T, H, C + R)
                K = self._cache(kv[l], "K", pos, F.concat([cmpr, F.reshape(k_pe, (T, R))], axe=1), vue, 1, C + R)
                V = F.vue(K, 2, 0, C)                                                          # (vue, 1, C)
                o = F.attention(Q, K, V, echelle=cfg.echelle, causale=True, pos_q=pos_q)       # (T, H, C)
                o = F.lin_id(o, c["attn_v_b"], ids)                                            # (T, H, v)
            else:
                kvb = F.reshape(F.lin(cmpr, c["attn_kv_b"]), (T, H, nope + Dv))
                k = F.concat([F.contigu(F.vue(kvb, 2, 0, nope)), F.repeat(k_pe, H, 1)], axe=2)  # (T, H, nope + R)
                v = F.contigu(F.vue(kvb, 2, nope, nope + Dv))
                Q = F.concat([q_nope, q_pe], axe=2)
                K = self._cache(kv[l], "K", pos, F.reshape(k, (T, H * (nope + R))), vue, H, nope + R)
                V = self._cache(kv[l], "V", pos, F.reshape(v, (T, H * Dv)), vue, H, Dv)
                o = F.attention(Q, K, V, echelle=cfg.echelle, causale=True, pos_q=pos_q)       # (T, H, v)
            x = F.add(x, F.lin(F.reshape(o, (T, H * Dv)), c["attn_output"]))
            a = F.rms_norm(x, c["ffn_norm"], eps=cfg.eps)
            if c["dense"]:
                f = F.lin(F.swiglu(F.lin(a, c["ffn_gate"]), F.lin(a, c["ffn_up"])), c["ffn_down"])
            else:
                f = self._experts(c, a, T)
            x = F.add(x, f)
        return x

    def _experts(self, c: dict, a, T: int):
        F, cfg = self.F, self.cfg
        logits = F.lin(a, c["ffn_gate_inp"])                                                  # (T, N)
        p = F.softmax(logits) if cfg.routeur == "softmax" else F.sigmoid(logits)
        choix = p if c["exp_probs_b"] is None else F.add(p, c["exp_probs_b"])
        ids = F.top_k(choix, cfg.experts_actifs)
        poids = F.gather(p, ids)
        if cfg.normer_poids:
            poids = F.div(poids, F.reshape(F.sum(poids, axe=-1), (T, 1)))
        if cfg.echelle_poids != 1.0:
            poids = F.scale(poids, cfg.echelle_poids)
        y = F.moe(a, (c["ffn_gate_exps"], c["ffn_up_exps"], c["ffn_down_exps"]), ids, poids, activation="silu")
        if cfg.partages:
            y = F.add(y, F.lin(F.swiglu(F.lin(a, c["ffn_gate_shexp"]), F.lin(a, c["ffn_up_shexp"])),
                               c["ffn_down_shexp"]))
        return y

    def fermer(self) -> None:
        super().fermer()
        self.couches, self.emb, self.tete, self.norme = [], None, None, None


__all__ = ["Config", "DeepSeek2"]
