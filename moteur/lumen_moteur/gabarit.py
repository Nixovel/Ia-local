# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Gabarit de discussion : transforme une conversation (messages, outils, réglage de réflexion) en texte pour le
modèle, avec le gabarit Jinja rangé dans le GGUF (clé tokenizer.chat_template).

Les gabarits attendent les mêmes aides que chez Hugging Face :
  - raise_exception(message) : erreur explicite ;
  - le filtre tojson SANS échappement HTML (« < » reste « < ») et sans forcer l'ASCII, avec indent, sort_keys et
    separators (Inkling 2 : JSON compact aux clés triées) ;
  - la balise {% generation %}…{% endgeneration %} (Inkling 2), qui marque chez Hugging Face les réponses de
    l'assistant pour l'entraînement : ignorée ici, son contenu est rendu tel quel ;
  - break et continue dans les boucles (extension loopcontrols).
Variables comprises par Qwen3.8 : enable_thinking (False = pas de réflexion), reasoning_effort
(« low », « medium », « high » = « xhigh » par défaut), preserve_thinking (garder les réflexions passées).
Les autres familles lisent une partie de ces variables seulement : outils_appel/ dit lesquelles (Analyseur).

Messages adaptés aux gabarits officiels du lot A7 (adapter_messages ; chaque règle ne joue que si le gabarit lit ce
qu'elle touche, les gabarits des autres familles reçoivent les mêmes messages qu'avant) :
  - les arguments d'un appel passé restent un dictionnaire (tojson, items…) mais s'écrivent aussi en JSON quand le
    gabarit les colle à du texte (« '```json\\n' + tool['function']['arguments'] » de DeepSeek V2.5, V3, R1, qui les
    attendent en chaîne, comme OpenAI) ; avant, ce collage levait une erreur ;
  - contenu vide d'un message d'assistant à appels → None, si le gabarit teste « message['content'] is none »
    (DeepSeek V2.5 n'écrit ses appels qu'à cette condition ; llama.cpp envoie aussi null) ;
  - reasoning_content d'un message d'assistant à appels → aussi « thinking », si le gabarit lit message.thinking et
    jamais reasoning_content (gpt-oss : la réflexion qui précède un appel doit lui être rendue ; llama.cpp fait de
    même) ;
  - outils → clé « tools » du message système (en JSON, un message système vide est ajouté s'il n'y en a pas), si le
    gabarit lit message['tools'] (Phi-4-mini : ses outils vont entre <|tool|> et <|/tool|> du message système) ;
  - identifiants d'appels → 9 caractères alphanumériques (id des tool_calls et tool_call_id des réponses, la même
    correspondance des deux côtés), si le gabarit est celui de Mistral (« [TOOL_CALLS] ») : Mistral Small 3.1 exige
    exactement 9 caractères, 3.2 au moins 9 alphanumériques, et lèvent sinon une erreur ; un identifiant déjà conforme
    est gardé, un autre est remplacé par les 9 premiers chiffres hexadécimaux de son SHA-1 (stable d'un tour à l'autre) ;
  - outils décrits en tête du message système (DESCRIPTION_OUTILS_DEEPSEEK : liste en JSON et forme exacte d'un appel),
    si le gabarit est celui de DeepSeek (« <｜Assistant｜> » ou « <｜tool▁calls▁begin｜> ») et ne lit pas « tools » :
    les gabarits officiels de DeepSeek V2.5, V3 et R1 ne décrivent pas les outils au modèle (llama.cpp les ajoute de
    même au message système quand le gabarit ne sait pas le faire).
Variable « thinking » (DeepSeek V3.1 : <think> ou </think> après « <｜Assistant｜> ») : reçoit le réglage de réflexion
si le gabarit la lit comme variable (et pas seulement message.thinking).
"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from typing import Any

from jinja2 import nodes
from jinja2.ext import Extension, loopcontrols
from jinja2.sandbox import ImmutableSandboxedEnvironment


class ErreurGabarit(ValueError):
    pass


def _lever(message: str):
    raise ErreurGabarit(message)


def _tojson(valeur: Any, indent: int | None = None, sort_keys: bool = False, separators=None, **_ignore) -> str:
    return json.dumps(valeur, ensure_ascii=False, indent=indent, sort_keys=sort_keys,
                      separators=tuple(separators) if separators is not None else None)


class _Generation(Extension):
    """{% generation %}…{% endgeneration %} : le contenu, sans la balise."""

    tags = {"generation"}

    def parse(self, parser) -> list[nodes.Node]:
        next(parser.stream)
        return parser.parse_statements(("name:endgeneration",), drop_needle=True)


class _Arguments(dict):
    """Arguments d'un appel passé : un dictionnaire, qui s'écrit en JSON quand le gabarit le colle à du texte (+)."""

    def __add__(self, autre):
        return json.dumps(self, ensure_ascii=False) + autre if isinstance(autre, str) else NotImplemented

    def __radd__(self, autre):
        return autre + json.dumps(self, ensure_ascii=False) if isinstance(autre, str) else NotImplemented


def _appel_adapte(appel: Any) -> Any:
    if not isinstance(appel, dict):
        return appel
    appel = dict(appel)
    if isinstance(appel.get("arguments"), dict):
        appel["arguments"] = _Arguments(appel["arguments"])
    f = appel.get("function")
    if isinstance(f, dict) and isinstance(f.get("arguments"), dict):
        appel["function"] = {**f, "arguments": _Arguments(f["arguments"])}
    return appel


# Outils décrits au modèle quand un gabarit de DeepSeek ne le fait pas (texte pour le MODÈLE, en anglais comme ses
# gabarits ; la forme de l'appel est celle que outils_appel/deepseek.py lit : V2.5, V3, R1).
DESCRIPTION_OUTILS_DEEPSEEK = (
    "## Tools\nYou can call the following tools (JSON definitions):\n{outils}\n\n"
    "To call a tool, write exactly this, with one <｜tool▁call▁begin｜>…<｜tool▁call▁end｜> block per call:\n"
    "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>TOOL_NAME\n```json\n{{\"argument\": \"value\"}}\n```"
    "<｜tool▁call▁end｜><｜tool▁calls▁end｜>")
_ID_MISTRAL = re.compile(r"[A-Za-z0-9]{9}")


def identifiant_mistral(ident: Any) -> Any:
    """Un identifiant d'appel accepté par les gabarits de Mistral : gardé s'il fait 9 caractères alphanumériques,
    sinon les 9 premiers chiffres hexadécimaux de son SHA-1 (le même pour l'appel et pour sa réponse)."""
    if not isinstance(ident, str) or _ID_MISTRAL.fullmatch(ident):
        return ident
    return hashlib.sha1(ident.encode("utf-8")).hexdigest()[:9]


# Niveaux de réflexion des gabarits connus, du plus faible au plus fort
_ORDRE_NIVEAUX = ("none", "off", "minimal", "low", "medium", "high", "xhigh", "max")


def niveaux_acceptes(source: str) -> tuple[str, ...] | None:
    """Niveaux de réflexion que le gabarit vérifie (Qwen4 : « reasoning_effort not in ('xhigh', 'high', 'low',
    'off') » puis raise_exception ; DeepSeek V4.1 : « effort_levels = {'low': 50, 'high': 75, 'max': 100} », tout autre
    mot lève une erreur) ; None s'il n'en vérifie aucun et prend le niveau tel quel. La variable reçue
    seulement : Qwen3.8 vérifie « resolved_reasoning_effort », après avoir changé « high » en « xhigh »."""
    m = re.search(r"(?<![\w.])reasoning_effort\s+not\s+in\s*[(\[]([^)\]]*)[)\]]", source)
    m = m or re.search(r"(?<![\w.])effort_levels\s*=\s*\{([^}]*)\}", source)
    niveaux = tuple(re.findall(r"""['"]([^'"]+)['"]""", m.group(1))) if m else ()
    return niveaux or None


def niveau_accepte(acceptes: tuple[str, ...] | None, niveau: str) -> str:
    """Le niveau demandé s'il est accepté, sinon le plus proche que le gabarit accepte (à égale distance, le plus
    fort) : Lumen demande « medium » à tout gabarit qui connaît « xhigh », et celui de Qwen4 le refuse. « off » et
    « none » ne remplacent qu'eux-mêmes (avec enable_thinking=true, « off » lève une erreur)."""
    if not acceptes or niveau in acceptes or niveau not in _ORDRE_NIVEAUX:
        return niveau
    sans = ("none", "off")
    candidats = [n for n in acceptes if n in _ORDRE_NIVEAUX and (n not in sans) == (niveau not in sans)]
    if not candidats:
        return niveau
    i = _ORDRE_NIVEAUX.index(niveau)
    return min(candidats, key=lambda n: (abs(_ORDRE_NIVEAUX.index(n) - i), -_ORDRE_NIVEAUX.index(n)))


# Niveau que Lumen demande pour une réflexion normale (« Réflexion auto ») : la tête du prompt sans réflexion est
# rendue à ce niveau-là, pour que passer de l'un à l'autre ne change pas le début du prompt (voir fermeture_reflexion)
NIVEAU_PIVOT = "medium"
_SONDE_SYSTEME, _SONDE_UTILISATEUR = "SONDE-SYSTEME-LUMEN", "SONDE-UTILISATEUR-LUMEN"


def fermeture_reflexion(rendre) -> str | None:
    """
    Gabarits qui écrivent le réglage de réflexion EN TÊTE du prompt (Qwen4 : « Reasoning effort is set to off. »
    contre « … set to high. » dans le tout premier message système) : changer de réglage d'un message à l'autre
    change le début du prompt, et le moteur doit tout relire (≈ 15 s pour 6 000 jetons sur une RTX 5080), alors que
    « Réflexion auto » passe souvent de « sans réflexion » à « normale ».
    Ces gabarits coupent déjà la réflexion par la fin du prompt (« <think></think> ») : on peut donc rendre la tête
    au niveau pivot et couper la réflexion par la fin seule. Rend ce qu'il faut ajouter au prompt « avec réflexion »
    pour la couper (« </think> »), ou None si le gabarit n'en a pas besoin ou si la sonde ne le prouve pas :
      - la tête (avant le premier contenu) diffère entre avec et sans réflexion ;
      - le reste du prompt sans réflexion est celui avec réflexion, plus une fin ;
      - cette fin ferme la balise qui ouvre la réflexion à la fin du prompt avec réflexion (« <think> » → « </think> »).
    DeepSeek V4.1 ouvre OU ferme la réflexion (« <think> » avec, « </think> » sans, au même endroit) : la fin remplace
    alors la balise ouvrante (Gabarit.rendre), au lieu de la suivre.
    Qwen3.8 (même tête avec « medium » et sans réflexion), gpt-oss, Gemma, DeepSeek V3… : None, rendu inchangé.
    """
    msgs = [{"role": "system", "content": _SONDE_SYSTEME}, {"role": "user", "content": _SONDE_UTILISATEUR}]
    try:
        avec = rendre(msgs, reflexion=True, niveau=NIVEAU_PIVOT)
        sans = rendre(msgs, reflexion=False, niveau=None)
    except Exception:
        return None
    debuts = []
    for texte in (avec, sans):
        positions = [p for p in (texte.find(_SONDE_SYSTEME), texte.find(_SONDE_UTILISATEUR)) if p >= 0]
        if not positions:
            return None
        debuts.append(min(positions))
    (i_avec, i_sans), corps_avec, corps_sans = debuts, avec[debuts[0]:], sans[debuts[1]:]
    if avec[:i_avec] == sans[:i_sans]:
        return None
    if corps_avec.endswith("<think>") and corps_sans == corps_avec.removesuffix("<think>") + "</think>":
        return "</think>"
    if not corps_sans.startswith(corps_avec):
        return None
    fin = corps_sans[len(corps_avec):]
    ouvrante = re.search(r"<([A-Za-z_][\w|]*)>\s*$", avec)
    if not ouvrante or fin.strip() != f"</{ouvrante.group(1)}>":
        return None
    return fin


def _lit_variable(source: str, nom: str) -> bool:
    """Vrai si le gabarit lit `nom` comme variable (pas comme attribut : message.thinking ne compte pas)."""
    return re.search(rf"(?<![\w.'\"]){re.escape(nom)}(?![\w'\"])", source) is not None


def adapter_messages(source: str, messages: list[dict], outils: list[dict] | None) -> list[dict]:
    """Les messages tels que ce gabarit les attend (voir l'en-tête) ; copies, les messages reçus ne changent pas."""
    lit_thinking = "message.thinking" in source and "reasoning_content" not in source
    contenu_none = "message['content'] is none" in source
    mistral = "[TOOL_CALLS]" in source
    sortie = []
    for m in messages:
        if isinstance(m, dict) and isinstance(m.get("tool_calls"), list) and m["tool_calls"]:
            m = {**m, "tool_calls": [_appel_adapte(a) for a in m["tool_calls"]]}
            if lit_thinking and m.get("reasoning_content") and "thinking" not in m:
                m["thinking"] = m["reasoning_content"]
            if contenu_none and m.get("content") == "":
                m["content"] = None
            if mistral:
                m["tool_calls"] = [{**a, "id": identifiant_mistral(a["id"])} if isinstance(a, dict) and "id" in a
                                   else a for a in m["tool_calls"]]
        if mistral and isinstance(m, dict) and "tool_call_id" in m:
            m = {**m, "tool_call_id": identifiant_mistral(m["tool_call_id"])}
        sortie.append(m)
    deepseek = "<｜Assistant｜>" in source or "<｜tool▁calls▁begin｜>" in source
    if outils and deepseek and not _lit_variable(source, "tools"):
        description = DESCRIPTION_OUTILS_DEEPSEEK.format(outils="\n".join(
            json.dumps(o.get("function", o) if isinstance(o, dict) else o, ensure_ascii=False) for o in outils))
        k = next((k for k, m in enumerate(sortie) if isinstance(m, dict) and m.get("role") == "system"), None)
        if k is None:
            sortie.insert(0, {"role": "system", "content": description})
        else:
            avant = sortie[k].get("content") or ""
            sortie[k] = {**sortie[k], "content": f"{avant}\n\n{description}" if avant else description}
    if outils and "message['tools']" in source:
        liste = json.dumps([o.get("function", o) if isinstance(o, dict) else o for o in outils], ensure_ascii=False)
        k = next((k for k, m in enumerate(sortie) if isinstance(m, dict) and m.get("role") == "system"), None)
        if k is None:
            sortie.insert(0, {"role": "system", "content": ""})
            k = 0
        if sortie[k].get("tools") is None:
            sortie[k] = {**sortie[k], "tools": liste}
    return sortie


class Gabarit:
    def __init__(self, meta: dict):
        source = meta.get("tokenizer.chat_template")
        if not source:
            raise ErreurGabarit("ce modèle n'a pas de gabarit de discussion (tokenizer.chat_template)")
        self._source = source
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                            extensions=[_Generation, loopcontrols])
        env.filters["tojson"] = _tojson
        env.filters["from_json"] = json.loads                    # DeepSeek V4.1 : arguments d'appels passés en chaîne
        env.globals["raise_exception"] = _lever
        env.globals["strftime_now"] = lambda fmt: datetime.now().strftime(fmt)
        self._gabarit = env.from_string(source)
        self._niveaux = niveaux_acceptes(source)
        jetons = meta.get("tokenizer.ggml.tokens", [])
        bos, eos = meta.get("tokenizer.ggml.bos_token_id"), meta.get("tokenizer.ggml.eos_token_id")
        self._bos = jetons[bos] if bos is not None and bos < len(jetons) else ""
        self._eos = jetons[eos] if eos is not None and eos < len(jetons) else ""
        self._fermeture = fermeture_reflexion(self._rendre)
        self._ouvre_ou_ferme = self._fermeture is not None and not self._rendre(
            [{"role": "user", "content": "x"}], reflexion=False).endswith("<think>" + self._fermeture)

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
        niveau : « low », « medium » ou « high » (sinon le défaut du modèle) ; un niveau que le gabarit refuse
        devient le plus proche qu'il accepte (niveau_accepte).
        Sans réflexion, avec un gabarit qui écrit le réglage en tête (Qwen4) : tête au niveau pivot, réflexion coupée
        par la fin du prompt (fermeture_reflexion) ; le début du prompt ne change plus avec « Réflexion auto ».
        """
        if reflexion is False and self._fermeture is not None:
            prompt = self._rendre(messages, outils, True, NIVEAU_PIVOT, garder_reflexions, invite_reponse)
            if not invite_reponse:
                return prompt
            return (prompt.removesuffix("<think>") if self._ouvre_ou_ferme else prompt) + self._fermeture
        return self._rendre(messages, outils, reflexion, niveau, garder_reflexions, invite_reponse)

    def _rendre(self, messages, outils=None, reflexion=None, niveau=None, garder_reflexions=None,
                invite_reponse=True) -> str:
        variables: dict[str, Any] = {
            "messages": adapter_messages(self._source, messages, outils),
            "add_generation_prompt": invite_reponse,
            "bos_token": self._bos,
            "eos_token": self._eos,
        }
        if outils:
            variables["tools"] = outils
        if reflexion is not None:
            variables["enable_thinking"] = reflexion
            if _lit_variable(self._source, "thinking"):         # DeepSeek V3.1
                variables["thinking"] = reflexion
        if niveau is not None:
            variables["reasoning_effort"] = niveau_accepte(self._niveaux, niveau)
        if garder_reflexions is not None:
            variables["preserve_thinking"] = garder_reflexions
        return self._gabarit.render(**variables)
