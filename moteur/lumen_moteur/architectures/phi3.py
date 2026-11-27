# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
phi3 : Phi-3-mini, Phi-3.5-mini, Phi-4 (14B) et Phi-4-mini, écrits contre l'interface de calcul F (lot A7 de
docs/multiplateforme.md). Leurs GGUF portent tous general.architecture = « phi3 ».

Une couche, pour T jetons x (T, E) : le transformeur classique (transformeur_kv.TransformeurDense) avec
  - q, k et v FUSIONNÉS dans attn_qkv (lignes : q, puis k, puis v ; GQA chez Phi-4-mini), ou séparés s'ils le sont ;
  - porte et haut FUSIONNÉS dans ffn_up (2·ff lignes : la porte, qui passe par SiLU, d'abord ; puis le haut) ;
  - RoPE « neox », partielle chez Phi-4-mini (rope.dimension_count = 96 sur des têtes de 128) ;
  - LongRoPE (Phi-3-mini-128k, Phi-3.5-mini, Phi-4-mini) : facteurs de fréquence rope_factors_long.weight si le
    contexte prévu (min(Plan.contexte, context_length)) dépasse rope.scaling.original_context_length, sinon
    rope_factors_short.weight (règle de llama.cpp, get_rope_factors) ; cos et sin multipliés par
    rope.scaling.attn_factor (dimensions tournées seulement) ;
  - plongements liés quand output.weight manque (Phi-4-mini).
La fenêtre glissante (attention.sliding_window de Phi-3-mini-4k) est IGNORÉE, comme le fait llama.cpp (« Phi SWA is
currently disabled ») : la référence de justesse est llama.cpp, et Ollama l'ignore donc aussi.

Refus propres, au chargement : clé ou tenseur absent, formes incohérentes, format non décodé, tenseur inattendu,
variante à experts (Phi-3.5-MoE : architecture « phimoe », pas « phi3 »).
"""
from __future__ import annotations

from ..catalogue import ModeleNonPrisEnCharge
from . import Plan, inscrire
from .transformeur_kv import ConfigDense, Entete, TransformeurDense, lire_dense, lire_echelle_rope

ARCH = "phi3"
LONGS, COURTS = "rope_factors_long.weight", "rope_factors_short.weight"


def lire_config(gguf, contexte_plan: int | None = None) -> ConfigDense:
    """La ConfigDense de ce GGUF phi3 (en-tête et formes des tenseurs, jamais les poids). contexte_plan : contexte
    prévu (Plan.contexte), pour choisir les facteurs LongRoPE ; None : celui de l'en-tête."""
    if gguf.meta.get("general.architecture") != ARCH:
        raise ModeleNonPrisEnCharge(f"phi3.py lit general.architecture = « {ARCH} », pas "
                                    f"« {gguf.meta.get('general.architecture')} »")
    e = Entete(gguf, ARCH)
    d = lire_dense(e, rope_mode="neox")
    vus = d.pop("_vus")
    rope = lire_echelle_rope(e, d["rope_dims"], d["rope_base"])
    facteurs = None
    paire = d["rope_dims"] // 2
    longs, courts = e.facultatif(LONGS, (paire,)), e.facultatif(COURTS, (paire,))
    if longs or courts:
        if rope.type not in ("none", "longrope"):
            raise e.refus(f"facteurs LongRoPE et mise à l'échelle « {rope.type} » à la fois : incohérent")
        origine = rope.origine or d["contexte"]
        prevu = min(int(contexte_plan), d["contexte"]) if contexte_plan else d["contexte"]
        facteurs = LONGS if (prevu > origine and longs) or not courts else COURTS
        vus |= {LONGS, COURTS}
    e.aucun_inattendu(vus)
    return ConfigDense(rope=rope, facteurs_rope=facteurs, **d)


@inscrire(ARCH)
class Phi3(TransformeurDense):
    """Phi-3, Phi-3.5, Phi-4 et Phi-4-mini (voir l'en-tête du module)."""

    arch = ARCH

    def charger(self, gguf, F, plan: Plan | None = None) -> None:
        plan = self._verifier_plan(gguf, F, plan)
        self.charger_dense(gguf, F, plan, lire_config(gguf, plan.contexte))


__all__ = ["Phi3", "lire_config"]
