# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Gabarit de discussion : transforme une conversation (messages, outils, réglage de réflexion) en texte pour le
modèle, avec le gabarit Jinja rangé dans le GGUF (clé tokenizer.chat_template).

Le gabarit de Qwen3.8 attend les mêmes aides que chez Hugging Face :
  - raise_exception(message) : erreur explicite ;
  - le filtre tojson SANS échappement HTML (« < » reste « < ») et sans forcer l'ASCII.
Variables comprises par Qwen3.8 : enable_thinking (False = pas de réflexion), reasoning_effort
(« low », « medium », « high » = « xhigh » par défaut), preserve_thinking (garder les réflexions passées).
"""
from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from jinja2.sandbox import ImmutableSandboxedEnvironment


class ErreurGabarit(ValueError):
    pass


def _lever(message: str):
    raise ErreurGabarit(message)


def _tojson(valeur: Any, indent: int | None = None, **_ignore) -> str:
    return json.dumps(valeur, ensure_ascii=False, indent=indent)


class Gabarit:
    def __init__(self, meta: dict):
        source = meta.get("tokenizer.chat_template")
        if not source:
            raise ErreurGabarit("ce modèle n'a pas de gabarit de discussion (tokenizer.chat_template)")
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        env.filters["tojson"] = _tojson
        env.globals["raise_exception"] = _lever
        env.globals["strftime_now"] = lambda fmt: datetime.now().strftime(fmt)
        self._gabarit = env.from_string(source)
        jetons = meta.get("tokenizer.ggml.tokens", [])
        bos, eos = meta.get("tokenizer.ggml.bos_token_id"), meta.get("tokenizer.ggml.eos_token_id")
        self._bos = jetons[bos] if bos is not None and bos < len(jetons) else ""
        self._eos = jetons[eos] if eos is not None and eos < len(jetons) else ""

    def rendre(
        self,
        messages: list[dict],
        outils: list[dict] | None = None,
        reflexion: bool | None = None,
        niveau: str | None = None,
        garder_reflexions: bool | None = None,
        invite_reponse: bool = True,
    ) -> str:
        """
        messages : [{"role": "system"|"user"|"assistant"|"tool", "content": …, "tool_calls": …, "reasoning_content": …}]
        outils : définitions au format OpenAI ({"type": "function", "function": {…}}).
        reflexion : None = comportement par défaut du modèle, False = sans réflexion, True = avec.
        niveau : « low », « medium » ou « high » (sinon le défaut du modèle).
        """
        variables: dict[str, Any] = {
            "messages": messages,
            "add_generation_prompt": invite_reponse,
            "bos_token": self._bos,
            "eos_token": self._eos,
        }
        if outils:
            variables["tools"] = outils
        if reflexion is not None:
            variables["enable_thinking"] = reflexion
        if niveau is not None:
            variables["reasoning_effort"] = niveau
        if garder_reflexions is not None:
            variables["preserve_thinking"] = garder_reflexions
        return self._gabarit.render(**variables)
