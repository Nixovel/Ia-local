# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Analyseurs de sortie, un par famille de modèles : ils découpent, au fil des jetons, le texte, la réflexion et les
appels d'outils (sans rien montrer d'un appel à moitié écrit), et disent au serveur et au générateur ce qui est
propre à la famille : jetons d'arrêt, jeton de frontière de message (debut_reponse, pour les instantanés de
conversation), réglages de réflexion transmis au gabarit (think booléen ou niveau).

Le registre choisit la famille d'après l'en-tête GGUF (architecture, gabarit, jetons spéciaux), dans l'ordre de
REGISTRE ; les modules ne sont importés qu'au premier usage. Une famille nouvelle s'ajoute par inscrire().

  gemma4    reconnu par : architecture gemma4*, ou les jetons <|tool_call> et <|channel>
            appels : <|tool_call>call:nom{clé:<|"|>valeur<|"|>}<tool_call|>
            réflexion : <|channel>thought\\n…<channel|>
  gemma3    reconnu par : architecture gemma3* (et gemma2), ou les jetons <start_of_turn> et <end_of_turn>
            appels : {"name", "parameters"} nu (découpeur de llama3), seulement si des outils sont proposés ;
            pas de réflexion
  inkling2  reconnu par : architecture inkling2*, ou le jeton <|content_invoke_tool_json|>
            appels : <|message_model|>nom<|content_invoke_tool_json|>{json}<|end_message|> ;
            réflexion : <|message_model|><|content_thinking|>…<|end_message|>
  gpt-oss   reconnu par : architecture gpt-oss (gptoss chez Ollama), ou les jetons <|start|>, <|channel|>, <|message|>
            format harmony : <|channel|>analysis<|message|>… (réflexion), canal final ou commentary (texte) ;
            appels : … to=functions.nom … <|message|>{json}<|call|>
  mistral   reconnu par : architecture mistral*, ou les jetons [TOOL_CALLS] ou [INST], ou un gabarit à « [INST] »
            appels : [TOOL_CALLS]nom[ARGS]{json} (v11+), [TOOL_CALLS][{"name", "arguments"}] (v3, v7) ;
            réflexion : [THINK]…[/THINK] (Magistral), ou <think>…</think> écrit en texte (Magistral 2506)
  deepseek  reconnu par : architecture deepseek*, ou les jetons <｜tool▁calls▁begin｜> ou <｜User｜> et <｜Assistant｜>
            (distillations de R1 sur Qwen ou Llama comprises : placé avant llama3 et qwen2)
            appels : <｜tool▁call▁begin｜>function<｜tool▁sep｜>nom\\n```json\\n{…}\\n```<｜tool▁call▁end｜> (V2.5, V3,
            R1) ou nom<｜tool▁sep｜>{…} (V3.1) ou <｜DSML｜invoke name="nom">… (V4.1) ; réflexion : <think>…</think>
  phi       reconnu par : les jetons <|user|>, <|assistant|> et <|end|> (Phi-3, Phi-3.5, Phi-4-mini ; Phi-4 14B,
            ChatML, passe par qwen2) ; appels (Phi-4-mini) : <|tool_call|>[{json}]<|/tool_call|> ou functools[…]
  llama3    reconnu par : les jetons <|start_header_id|> et <|eot_id|>
            appels : {"name", "parameters"} nu, ou après <|python_tag|> ; pas de réflexion
  qwen35    reconnu par : un gabarit à « <function= » (Qwen3.8, Flash-Next, CYBER-FROST), ou l'architecture
            appels : <tool_call><function=nom><parameter=clé>…</tool_call> ; réflexion : <think>…</think>
  qwen2     reconnu par : ChatML (jeton <|im_start|>) ; Qwen2.5, WhiteRabbitNeo, mon-ia, Qwen3
            appels : <tool_call>{"name", "arguments"}</tool_call> ; réflexion : <think>…</think> s'il existe
Sans famille reconnue : qwen35 (le moteur historique).

Chaque famille est vérifiée sur les sorties brutes relevées avec Ollama (lot R0) : tests/test_outils.py.
"""
from __future__ import annotations

import importlib
from typing import Callable

from .commun import Analyseur, DecoupeurBase, appel_json, appels_json, noms_outils, objets_json  # noqa: F401


def _jetons(meta: dict) -> set[str]:
    return set(meta.get("tokenizer.ggml.tokens") or ())


def _architecture(meta: dict) -> str:
    return str(meta.get("general.architecture") or "")


def _gemma4(meta: dict, jetons: set[str]) -> bool:
    return _architecture(meta).startswith("gemma4") or {"<|tool_call>", "<|channel>"} <= jetons


def _gemma3(meta: dict, jetons: set[str]) -> bool:
    return _architecture(meta).startswith(("gemma3", "gemma2")) or {"<start_of_turn>", "<end_of_turn>"} <= jetons


def _inkling2(meta: dict, jetons: set[str]) -> bool:
    return _architecture(meta).startswith("inkling") or "<|content_invoke_tool_json|>" in jetons


def _harmony(meta: dict, jetons: set[str]) -> bool:
    return _architecture(meta) in ("gpt-oss", "gptoss") or {"<|start|>", "<|channel|>", "<|message|>"} <= jetons


def _mistral(meta: dict, jetons: set[str]) -> bool:
    return (_architecture(meta).startswith("mistral") or bool({"[TOOL_CALLS]", "[INST]"} & jetons)
            or "[INST]" in (meta.get("tokenizer.chat_template") or ""))


def _deepseek(meta: dict, jetons: set[str]) -> bool:
    return (_architecture(meta).startswith("deepseek") or "<｜tool▁calls▁begin｜>" in jetons
            or {"<｜User｜>", "<｜Assistant｜>"} <= jetons)


def _phi(meta: dict, jetons: set[str]) -> bool:
    return {"<|user|>", "<|assistant|>", "<|end|>"} <= jetons


def _llama3(meta: dict, jetons: set[str]) -> bool:
    return {"<|start_header_id|>", "<|eot_id|>"} <= jetons


def _qwen35(meta: dict, jetons: set[str]) -> bool:
    gabarit = meta.get("tokenizer.chat_template") or ""
    return "<function=" in gabarit or _architecture(meta) in ("qwen35", "qwen35moe", "qwen4exp")


def _qwen2(meta: dict, jetons: set[str]) -> bool:
    return "<|im_start|>" in jetons


# (famille, reconnaissance d'après l'en-tête, « module:Classe »), essayés dans l'ordre
REGISTRE: list[tuple[str, Callable[[dict, set[str]], bool], str]] = [
    ("gemma4", _gemma4, "lumen_moteur.outils_appel.gemma4:Gemma4"),
    ("gemma3", _gemma3, "lumen_moteur.outils_appel.gemma3:Gemma3"),
    ("inkling2", _inkling2, "lumen_moteur.outils_appel.inkling2:Inkling2"),
    ("gpt-oss", _harmony, "lumen_moteur.outils_appel.harmony:Harmony"),          # A7 : avant llama3 et qwen2
    ("mistral", _mistral, "lumen_moteur.outils_appel.mistral:Mistral"),          # A7 : avant deepseek (jetons d'abord)
    ("deepseek", _deepseek, "lumen_moteur.outils_appel.deepseek:Deepseek"),      # A7 : avant llama3, qwen2 (distillats)
    ("phi", _phi, "lumen_moteur.outils_appel.phi:Phi"),                          # A7
    ("llama3", _llama3, "lumen_moteur.outils_appel.llama3:Llama3"),
    ("qwen35", _qwen35, "lumen_moteur.outils_appel.qwen35:Qwen35"),
    ("qwen2", _qwen2, "lumen_moteur.outils_appel.qwen2:Qwen2"),
]
PAR_DEFAUT = "lumen_moteur.outils_appel.qwen35:Qwen35"


def inscrire(famille: str, reconnaitre: Callable[[dict, set[str]], bool], chemin: str,
             avant: str | None = None) -> None:
    """Ajoute une famille au registre (chemin « paquet.module:Classe »), à la fin ou juste avant la famille `avant`."""
    entree = (famille, reconnaitre, chemin)
    rangs = [k for k, (f, _, _) in enumerate(REGISTRE) if f == avant]
    REGISTRE.insert(rangs[0] if rangs else len(REGISTRE), entree)


def _classe(chemin: str) -> type[Analyseur]:
    module, nom = chemin.split(":")
    return getattr(importlib.import_module(module), nom)


def classe_pour(meta: dict) -> type[Analyseur]:
    """La classe d'analyseur qui convient à cet en-tête GGUF (qwen35 si aucune famille ne le reconnaît)."""
    jetons = _jetons(meta)
    for _, reconnaitre, chemin in REGISTRE:
        if reconnaitre(meta, jetons):
            return _classe(chemin)
    return _classe(PAR_DEFAUT)


def famille(meta: dict) -> str:
    return classe_pour(meta).famille


def analyseur(meta: dict | None, tok) -> Analyseur:
    """L'analyseur de ce modèle : famille d'après l'en-tête, jetons d'après son tokeniseur."""
    meta = meta or {}
    return classe_pour(meta)(tok, meta)
