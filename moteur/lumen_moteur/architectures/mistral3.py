# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
mistral3 : Ministral 3 (3B, 8B, 14B, décembre 2025) et les GGUF que llama.cpp convertit sous ce nom, écrits contre
l'interface de calcul F (lot A7 de docs/multiplateforme.md). Texte d'abord : la vision (fichier mmproj à part) viendra
plus tard ; avancer refuse les images.

À savoir : les GGUF de Mistral Small 3.1 et 3.2 (24B) publiés sur Hugging Face portent general.architecture =
« llama » (relevé par l'API de Hugging Face, le 27/11/2026, chez unsloth et bartowski) : ils passent déjà par
architectures/llama.py (lot A1) ; leur tokeniseur « tekken » est tokeniseurs/tekken.py. Ce module-ci lit la nouvelle
architecture « mistral3 ».

Une couche : le transformeur classique de Llama (transformeur_kv.TransformeurDense : q, k, v, porte et haut séparés,
RoPE « normal » sur des poids q et k permutés par la conversion, comme llama), avec deux ajouts lus dans l'en-tête :
  - YaRN (rope.scaling.type = yarn, factor, original_context_length, yarn_log_multiplier, yarn_beta_*), traduit en
    facteurs de fréquence et gain pour F.rope (transformeur_kv.lire_echelle_rope, règles de llama.cpp) ;
  - « température » des requêtes à la Llama 4 : après la RoPE, q est multiplié, par position,
    par s(pos) = 1 + β·ln(1 + ⌊pos / L⌋), β = attention.temperature_scale, L = rope.scaling.original_context_length
    (n_ctx_orig_yarn de llama.cpp ; attention.temperature_length n'est pas lue par llama.cpp pour mistral3). s vaut 1
    tant que pos < L. Calculé sur l'hôte et passé en tenseur (_par_position), donc aussi dans le jeton rejoué.
Vérifié contre llama-server (Ollama 0.40.18, processeur) sur les miniatures de tests/fabrique_a7.py, poids F32,
jusqu'à 40 jetons (au-delà de L = 16) : moins de 1e-3 d'écart de log-probabilité. Cela tranche deux points qu'on n'avait
pas pu lire dans llama.cpp : la température est bien la forme « log » (pas « pow » : (1 + pos/L)^β), et
rope.scaling.yarn_log_multiplier est lu TEL QUEL pour mistral3 (ms_tout = la clé), alors que deepseek2 la divise par
0,1. Reste à voir sur le vrai Ministral 3 (phase 2) la valeur que sa conversion écrit dans cette clé.

Refus propres : clé ou tenseur absent, formes incohérentes, format non décodé, tenseur inattendu, variante à experts.
"""
from __future__ import annotations

from ..catalogue import ModeleNonPrisEnCharge
from . import Plan, inscrire
from .transformeur_kv import ConfigDense, Entete, TransformeurDense, lire_dense, lire_echelle_rope

ARCH = "mistral3"
IGNORES = ("v.", "mm.")             # projecteur de vision, s'il est dans le même fichier (lot de vision à venir)


def lire_config(gguf) -> ConfigDense:
    """La ConfigDense de ce GGUF mistral3 (en-tête et formes des tenseurs, jamais les poids)."""
    if gguf.meta.get("general.architecture") != ARCH:
        raise ModeleNonPrisEnCharge(f"mistral3.py lit general.architecture = « {ARCH} », pas "
                                    f"« {gguf.meta.get('general.architecture')} »")
    e = Entete(gguf, ARCH)
    d = lire_dense(e, rope_mode="normal", qkv_fusionnes=False, porte_haut_fusionnes=False)
    vus = d.pop("_vus")
    rope = lire_echelle_rope(e, d["rope_dims"], d["rope_base"])
    facteurs = None
    if e.facultatif("rope_freqs.weight", (d["rope_dims"] // 2,)):
        if rope.facteurs is not None:
            raise e.refus("rope_freqs.weight et YaRN à la fois : incohérent")
        facteurs = "rope_freqs.weight"
        vus.add(facteurs)
    beta = float(e.cle("attention.temperature_scale", 0.0) or 0.0)
    temperature = None
    if beta:
        L = rope.origine
        if L <= 0:
            raise e.refus("attention.temperature_scale sans rope.scaling.original_context_length (llama.cpp le refuse "
                          "aussi)")
        temperature = (beta, int(L))
    e.aucun_inattendu(vus, IGNORES)
    return ConfigDense(rope=rope, facteurs_rope=facteurs, temperature=temperature, **d)


@inscrire(ARCH)
class Mistral3(TransformeurDense):
    """Ministral 3, texte (voir l'en-tête du module)."""

    arch = ARCH

    def charger(self, gguf, F, plan: Plan | None = None) -> None:
        plan = self._verifier_plan(gguf, F, plan)
        self.charger_dense(gguf, F, plan, lire_config(gguf))


__all__ = ["Mistral3", "lire_config"]
