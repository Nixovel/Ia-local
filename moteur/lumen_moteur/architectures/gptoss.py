# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
gpt-oss (gpt-oss-20b, gpt-oss-120b d'OpenAI), écrit contre l'interface de calcul F (lot A7 de
docs/multiplateforme.md). general.architecture = « gpt-oss » (conversion de llama.cpp) ; « gptoss » (conversion
d'Ollama) est lu avec les mêmes noms de tenseurs, refusé proprement si ses noms diffèrent.

En-tête (clés « {arch}.* ») : block_count L, embedding_length E, attention.head_count H, attention.head_count_kv,
attention.key_length / value_length (64), attention.layer_norm_rms_epsilon, attention.sliding_window W (128),
attention.sliding_window_pattern (facultatif : un booléen par couche), rope.freq_base (et rope.freq_base_swa),
rope.scaling.* (YaRN : factor 32, original_context_length 4096), expert_count N (32), expert_used_count k (4),
expert_feed_forward_length Fe.

Une couche, pour T jetons x (T, E) :
  attention   a = rms(x, attn_norm) ; q, k, v = lin(a, attn_q|k|v, biais) ; RoPE « neox » + YaRN (facteurs de
              fréquence) ; le gain de YaRN (cos et sin × (1 + 0,1·ln 32) dans ggml) multiplie les scores par gain² :
              pris dans l'échelle 1/√D ; fenêtre glissante W une couche sur deux (couches PAIRES, la première comprise :
              motif 2 de llama.cpp, comme les layer_types de transformers) ; puits attn_sinks (H,) : un logit de plus
              par tête au dénominateur seulement (F.attention, puits) ; x = x + lin(o, attn_output, biais)
  experts     a = rms(x, post_attention_norm) (la norme pré-FFN, au nom trompeur) ;
              routeur : l = lin(a, ffn_gate_inp, biais) ; ids = k plus grands de l ; poids = softmax des k logits
              choisis ; pour chaque choix e : g = lin(a, gate_e) + b_e, u = lin(a, up_e) + b'_e ;
              h = swiglu_oai(g, u) = min(g, 7)·σ(1,702·min(g, 7))·(clamp(u, −7, 7) + 1) ;
              y = Σ poids · (lin(h, down_e) + b''_e) ; x = x + y
logits = lin(rms(x, output_norm), output).

Formats : les experts des vrais fichiers sont en MXFP4. Son décodeur est écrit et vérifié au bit près contre ggml
(quants._mxfp4), mais n'est pas encore inscrit dans quants.DECODEURS (voir quants.py) : d'ici là, un fichier MXFP4 est
refusé au chargement avec la raison ; les tests l'activent par mock.patch.dict. Les autres tenseurs sont en F16, BF16,
Q8_0… selon le fichier.

Caches KV : linéaires pour toutes les couches (transformeur_kv.TransformeurKV), la fenêtre étant appliquée par
l'attention. Un cache circulaire de W places pour les couches à fenêtre (comme gemma4.py) diviserait par deux la
mémoire des caches : à faire quand on mesurera sur le vrai modèle.

À CONFIRMER en phase 2 contre llama-server : la troncature des bornes de YaRN (ggml tronque par défaut ; transformers
ne le fait pas pour gpt-oss, « truncate: false » : YARN_TRONQUE ci-dessous).
"""
from __future__ import annotations

from typing import Any

from ..catalogue import ModeleNonPrisEnCharge
from . import Plan, inscrire
from .transformeur_kv import Entete, TransformeurKV, lire_echelle_rope, swiglu_oai

ARCHS = ("gpt-oss", "gptoss")
YARN_TRONQUE = True          # bornes de la rampe de YaRN arrondies (floor, ceil), comme ggml par défaut
ALPHA, LIMITE = 1.702, 7.0   # swiglu_oai de gpt-oss (ggml_swiglu_oai, transformers GptOssExperts)


class Config:
    """Ce que gpt-oss lit de l'en-tête (voir l'en-tête du module) ; attribut vus : tenseurs lus."""

    def __init__(self, gguf, contexte_plan: int | None = None):
        arch = str(gguf.meta.get("general.architecture", ""))
        if arch not in ARCHS:
            raise ModeleNonPrisEnCharge(f"gptoss.py lit general.architecture = {' ou '.join(ARCHS)}, pas « {arch} »")
        e = Entete(gguf, arch)
        self.arch = arch
        self.couches = L = e.entier("block_count", obligatoire=True)
        self.plongement = E = e.entier("embedding_length", obligatoire=True)
        self.tetes = H = e.entier("attention.head_count", obligatoire=True)
        self.tetes_kv = Hkv = e.entier("attention.head_count_kv", H)
        if H % Hkv:
            raise e.refus(f"{H} têtes de requêtes pour {Hkv} têtes kv : il faut un multiple (GQA)")
        self.dim = D = e.entier("attention.key_length", E // H if E % H == 0 else None, obligatoire=True)
        self.dim_v = Dv = e.entier("attention.value_length", D)
        self.contexte = e.entier("context_length", obligatoire=True)
        self.eps = float(e.reel("attention.layer_norm_rms_epsilon", obligatoire=True))
        self.fenetre = W = e.entier("attention.sliding_window", obligatoire=True)
        motif = e.cle("attention.sliding_window_pattern")
        if motif is None:
            self.a_fenetre = tuple(l % 2 == 0 for l in range(L))           # motif 2 de llama.cpp : couches paires
        elif isinstance(motif, (list, tuple)) and len(motif) >= L:
            self.a_fenetre = tuple(bool(b) for b in motif[:L])
        else:
            raise e.refus(f"{arch}.attention.sliding_window_pattern = {motif!r} : un booléen par couche attendu")
        self.rope_dims = e.entier("rope.dimension_count", D)
        if self.rope_dims != D:
            raise e.refus(f"RoPE partielle ({self.rope_dims} dimensions sur {D}) : pas attendue chez gpt-oss")
        self.rope_base = float(e.cle("rope.freq_base", 10000.0))
        self.rope_base_fen = float(e.cle("rope.freq_base_swa", self.rope_base))
        self.rope = lire_echelle_rope(e, D, self.rope_base, tronquer=YARN_TRONQUE)
        self.rope_fen = (self.rope if self.rope_base_fen == self.rope_base else
                         lire_echelle_rope(e, D, self.rope_base_fen, tronquer=YARN_TRONQUE))
        self.experts = N = e.entier("expert_count", obligatoire=True)
        self.experts_actifs = k = e.entier("expert_used_count", obligatoire=True)
        if not 0 < k <= N:
            raise e.refus(f"{k} experts actifs pour {N}")
        V, E_emb = e.exiger("token_embd.weight")
        if E_emb != E:
            raise e.refus(f"token_embd.weight de largeur {E_emb}, {arch}.embedding_length = {E}")
        self.vocabulaire = V
        self.lies = not e.a("output.weight")
        vus = {"token_embd.weight", "output_norm.weight"}
        if not self.lies:
            e.exiger("output.weight", (V, E))
            vus.add("output.weight")
        e.exiger("output_norm.weight", (E,))
        if e.a("blk.0.ffn_gate_up_exps.weight"):
            raise e.refus("porte et haut des experts fusionnés (ffn_gate_up_exps) : pas la forme de gpt-oss attendue")
        self.ff_expert = Fe = e.entier("expert_feed_forward_length", e.exiger("blk.0.ffn_gate_exps.weight")[1])
        attendus = {
            "attn_norm.weight": (E,), "post_attention_norm.weight": (E,), "attn_sinks.weight": (H,),
            "attn_q.weight": (H * D, E), "attn_q.bias": (H * D,), "attn_k.weight": (Hkv * D, E),
            "attn_k.bias": (Hkv * D,), "attn_v.weight": (Hkv * Dv, E), "attn_v.bias": (Hkv * Dv,),
            "attn_output.weight": (E, H * Dv), "attn_output.bias": (E,),
            "ffn_gate_inp.weight": (N, E), "ffn_gate_inp.bias": (N,),
            "ffn_gate_exps.weight": (N, Fe, E), "ffn_gate_exps.bias": (N, Fe),
            "ffn_up_exps.weight": (N, Fe, E), "ffn_up_exps.bias": (N, Fe),
            "ffn_down_exps.weight": (N, E, Fe), "ffn_down_exps.bias": (N, E)}
        for l in range(L):
            for nom, forme in attendus.items():
                e.exiger(f"blk.{l}.{nom}", forme)
                vus.add(f"blk.{l}.{nom}")
        e.aucun_inattendu(vus)
        if W <= 0 and any(self.a_fenetre):
            raise e.refus(f"fenêtre glissante de {W} jetons")
        self.vus = vus


@inscrire(*ARCHS)
class GptOss(TransformeurKV):
    """gpt-oss (voir l'en-tête du module)."""

    arch = "gpt-oss"

    def charger(self, gguf, F, plan: Plan | None = None) -> None:
        plan = self._verifier_plan(gguf, F, plan)
        cfg = self.cfg = Config(gguf, plan.contexte)
        self.arch = cfg.arch
        self.emb = F.poids(gguf, "token_embd.weight")
        self.tete = self.emb if cfg.lies else F.poids(gguf, "output.weight")
        self.norme = F.poids(gguf, "output_norm.weight", dense=True)
        self.facteurs = F.entree(cfg.rope.facteurs) if cfg.rope.facteurs is not None else None
        self.facteurs_fen = (self.facteurs if cfg.rope_fen is cfg.rope else
                             (F.entree(cfg.rope_fen.facteurs) if cfg.rope_fen.facteurs is not None else None))
        self.couches: list[dict[str, Any]] = []
        for l in range(cfg.couches):
            b = f"blk.{l}."
            c = {nom: F.poids(gguf, b + nom + ".weight") for nom in
                 ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate_inp", "ffn_gate_exps", "ffn_up_exps",
                  "ffn_down_exps")}
            c.update({"b_" + nom: F.poids(gguf, b + nom + ".bias", dense=True) for nom in
                      ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate_inp", "ffn_gate_exps", "ffn_up_exps",
                       "ffn_down_exps")})
            c.update({nom: F.poids(gguf, b + nom + ".weight", dense=True) for nom in
                      ("attn_norm", "post_attention_norm", "attn_sinks")})
            c["fenetre"] = cfg.a_fenetre[l]
            gain = (cfg.rope_fen if c["fenetre"] else cfg.rope).gain
            c["echelle"] = cfg.dim ** -0.5 * gain * gain          # gain de YaRN sur q et k : scores × gain²
            self.couches.append(c)
        self._swiglu_oai = F.noyau("swiglu_oai", lambda g, u: swiglu_oai(F, g, u, ALPHA, LIMITE))
        largeurs = [{"K": cfg.tetes_kv * cfg.dim, "V": cfg.tetes_kv * cfg.dim_v} for _ in range(cfg.couches)]
        self._preparer(gguf, F, plan, largeurs=largeurs, contexte=cfg.contexte, vocabulaire=cfg.vocabulaire)

    def _entree(self, ids):
        return self.F.get_rows(self.emb, ids)

    def _sortie(self, x):
        return self.F.lin(self.F.rms_norm(x, self.norme, eps=self.cfg.eps), self.tete)

    def _couches(self, x, pos, kv, vue, pos_q, par_pos):
        F, cfg = self.F, self.cfg
        T = F.forme(x)[0]
        H, Hkv, D, Dv = cfg.tetes, cfg.tetes_kv, cfg.dim, cfg.dim_v
        for l, c in enumerate(self.couches):
            fen = c["fenetre"]
            base, facteurs = (cfg.rope_base_fen, self.facteurs_fen) if fen else (cfg.rope_base, self.facteurs)
            a = F.rms_norm(x, c["attn_norm"], eps=cfg.eps)
            q, k, v = (F.lin(a, c[n], c["b_" + n]) for n in ("attn_q", "attn_k", "attn_v"))
            q = F.rope(F.reshape(q, (T, H, D)), pos, dims=D, mode="neox", base=base, facteurs=facteurs)
            k = F.rope(F.reshape(k, (T, Hkv, D)), pos, dims=D, mode="neox", base=base, facteurs=facteurs)
            K = self._cache(kv[l], "K", pos, F.reshape(k, (T, Hkv * D)), vue, Hkv, D)
            V = self._cache(kv[l], "V", pos, v, vue, Hkv, Dv)
            o = F.attention(q, K, V, echelle=c["echelle"], causale=True, fenetre=cfg.fenetre if fen else None,
                            puits=c["attn_sinks"], pos_q=pos_q)
            x = F.add(x, F.lin(F.reshape(o, (T, H * Dv)), c["attn_output"], c["b_attn_output"]))
            x = F.add(x, self._experts(c, F.rms_norm(x, c["post_attention_norm"], eps=cfg.eps), T))
        return x

    def _experts(self, c: dict, a, T: int):
        """Routeur (top-k des logits, softmax sur les k choisis), experts à biais et swiglu_oai."""
        F, cfg = self.F, self.cfg
        k, E, Fe = cfg.experts_actifs, cfg.plongement, cfg.ff_expert
        logits = F.lin(a, c["ffn_gate_inp"], c["b_ffn_gate_inp"])                  # (T, N)
        ids = F.top_k(logits, k)                                                  # (T, k)
        poids = F.softmax(F.gather(logits, ids))                                  # (T, k)
        plats = F.reshape(ids, (T * k,))
        x3 = F.reshape(a, (T, 1, E))

        def biais(table, largeur):
            return F.reshape(F.get_rows(table, plats), (T, k, largeur))

        g = F.add(F.lin_id(x3, c["ffn_gate_exps"], ids), biais(c["b_ffn_gate_exps"], Fe))
        u = F.add(F.lin_id(x3, c["ffn_up_exps"], ids), biais(c["b_ffn_up_exps"], Fe))
        y = F.add(F.lin_id(self._swiglu_oai(g, u), c["ffn_down_exps"], ids), biais(c["b_ffn_down_exps"], E))
        return F.sum(F.mul(y, F.reshape(poids, (T, k, 1))), axe=1)

    def fermer(self) -> None:
        super().fermer()
        self.couches, self.emb, self.tete, self.norme = [], None, None, None


__all__ = ["ALPHA", "ARCHS", "Config", "GptOss", "LIMITE"]
