# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
deepseek : DeepSeek V2, V2.5, V3, R1 (architecture deepseek2) et les distillations de R1 sur Qwen ou Llama (leur
vocabulaire a <｜User｜> et <｜Assistant｜>). Les balises sont des jetons ; ｜ est la barre pleine chasse (U+FF5C) et ▁
le « ▁ » de SentencePiece (U+2581).

  <think> … </think>                                         → réflexion (R1 ; ouverte d'avance si le prompt finit par
                                                               « <think> », comme le gabarit du premier R1)
  <｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>list_dir
  ```json
  {"path": "~"}
  ```<｜tool▁call▁end｜> … <｜tool▁calls▁end｜>                     → appels (V2.5, V3, R1 : un bloc par appel)
  <｜tool▁call▁begin｜>list_dir<｜tool▁sep｜>{"path": "~"}<｜tool▁call▁end｜>
                                                             → appel (V3.1 : le nom avant <｜tool▁sep｜>, JSON nu)
  <｜DSML｜tool_calls>
  <｜DSML｜invoke name="list_dir">
  <｜DSML｜parameter name="path" string="true">~</｜DSML｜parameter>
  </｜DSML｜invoke>
  </｜DSML｜tool_calls>                                        → appels (V4.1 ; seul ｜DSML｜ est un jeton, « < » et « </ »
                                                               sont du texte ; string="false" : valeur en JSON.
                                                               Le modèle écrit en fait « <｜DSML｜ calls> » et
                                                               « <｜DSML｜ invoke … » : les deux formes sont lues)
  le reste                                                   → texte

Rien d'un appel n'est montré avant <｜tool▁call▁end｜> (ou </｜DSML｜invoke>) ; un appel non refermé à la fin est tenté
quand même ; illisible, il est rendu en texte. DeepSeek-V2-Lite-Chat n'a ni outils ni réflexion : son texte passe tel quel.
Arrêts : <｜end▁of▁sentence｜>, <｜User｜> (le modèle écrirait le tour de l'utilisateur), <｜tool▁outputs▁begin｜> (il
inventerait le résultat d'un outil). Frontière des instantanés : <｜User｜>.

Les gabarits officiels ne décrivent pas les outils au modèle (ni V2.5, ni V3, ni R1 ; celui de V4.1 le fait) : c'est au
message système de le faire. Ils collent les arguments des appels passés à du texte : gabarit.py les y écrit en JSON (voir son en-tête).
"""
from __future__ import annotations

import json
import re
from typing import Any

from .commun import VISIBLES, Analyseur, DecoupeurBase, Evenements

APPELS_DEBUT, APPELS_FIN = "<｜tool▁calls▁begin｜>", "<｜tool▁calls▁end｜>"
APPEL_DEBUT, APPEL_FIN, SEPARATEUR = "<｜tool▁call▁begin｜>", "<｜tool▁call▁end｜>", "<｜tool▁sep｜>"
DSML = "｜DSML｜"
_RE_INVOQUE = re.compile(rf'<{DSML}\s*invoke\s+name="([^"\n]+)"\s*>(.*)', re.S)
_RE_INVOQUE_FIN = re.compile(rf'</{DSML}\s*invoke\s*>')
_RE_DSML_FIN = re.compile(rf'</{DSML}\s*\w*calls\s*>')
_RE_PARAMETRE = re.compile(rf'<{DSML}\s*parameter\s+name="([^"\n]+)"(?:\s+string="(true|false)")?\s*>(.*?)'
                           rf'(?:</{DSML}\s*parameter\s*>|(?=<{DSML}\s*parameter\s+name=)|\Z)', re.S)


def lire_appel_deepseek(avant: str, apres: str) -> dict | None:
    """Ce qui entoure <｜tool▁sep｜> → {"name", "arguments": dict} ; None si illisible.
    V2.5, V3, R1 : avant = « function », apres = « nom\\n```json\\n{…}\\n``` » ; V3.1 : avant = nom, apres = « {…} »."""
    avant = avant.strip()
    if avant in ("function", ""):
        nom, _, reste = apres.lstrip().partition("\n")
    else:
        nom, reste = avant, apres
    nom, reste = nom.strip(), reste.strip()
    if reste.startswith("```"):
        reste = reste[3:]
        if reste.startswith("json"):
            reste = reste[4:]
        fin = reste.rfind("```")
        if fin >= 0:                                    # bloc non refermé (fin de génération) : lu quand même
            reste = reste[:fin]
    try:
        arguments = json.loads(reste.strip() or "{}")
    except ValueError:
        return None
    if not nom or any(c.isspace() for c in nom) or not isinstance(arguments, dict):
        return None
    return {"name": nom, "arguments": arguments}


def lire_appel_dsml(texte: str, outils: list[dict] | None = None) -> dict | None:
    """Un bloc <｜DSML｜invoke name="…"> … → {"name", "arguments": dict} ; None si illisible. string="false" : JSON ;
    string="true" : texte tel quel, sauf si le schéma de l'outil n'accepte pas de texte (le modèle s'est trompé)."""
    m = _RE_INVOQUE.search(texte)
    if not m:
        return None
    nom, types = m.group(1).strip(), {}
    for o in outils or []:
        f = o.get("function", o) if isinstance(o, dict) else {}
        if isinstance(f, dict) and f.get("name") == nom:
            types = {k: (v or {}).get("type") for k, v in ((f.get("parameters") or {}).get("properties") or {}).items()}
    arguments: dict[str, Any] = {}
    for cle, en_texte, valeur in _RE_PARAMETRE.findall(_RE_INVOQUE_FIN.split(m.group(2))[0]):
        if en_texte == "false" or types.get(cle) in ("integer", "number", "boolean", "object", "array", "null"):
            try:
                arguments[cle] = json.loads(valeur)
                continue
            except ValueError:
                pass
        arguments[cle] = valeur
    return {"name": nom, "arguments": arguments} if nom else None


class DecoupeurDeepseek(DecoupeurBase):
    """Modes : texte, reflexion, outil (un appel, caché ; `_avant` garde ce qui précède <｜tool▁sep｜>), dsml (bloc
    <｜DSML｜tool_calls>, caché : un appel sort à chaque </｜DSML｜invoke>)."""

    def __init__(self, tok, mode: str = "texte", outils: list[dict] | None = None):
        super().__init__(tok, mode)
        self.outils, self.dsml = outils, tok.ids.get(DSML, -1)
        self._appels = 0                                # appels sortis du bloc DSML en cours
        self._chevron = ""                              # « < » ou « </ » en fin de texte : ｜DSML｜ suit peut-être
        g = tok.ids.get
        self.pense, self.fin_pense = g("<think>", -1), g("</think>", -1)
        self.debut, self.fin, self.sep = g(APPEL_DEBUT, -1), g(APPEL_FIN, -1), g(SEPARATEUR, -1)
        self._speciaux = set(tok.speciaux.values())
        self._avant: str | None = None

    def _conclure(self) -> Evenements:
        sortie = self._changer("texte")                 # vide le décodeur dans l'appel
        avant, apres = (self._avant, self._outil) if self._avant is not None else ("", self._outil)
        self._outil, self._avant = "", None
        appel = lire_appel_deepseek(avant, apres)
        if appel:
            return sortie + [("outil", appel)]
        brut = (avant + apres if avant.strip() != "function" else apres).strip()
        return sortie + ([("texte", brut)] if brut else [])

    # ---------- V4.1 : ｜DSML｜

    def _texte(self, morceau: str) -> Evenements:
        if self.dsml < 0 or self.mode not in VISIBLES:
            return super()._texte(morceau)
        morceau = self._chevron + morceau
        garde = 2 if morceau.endswith("</") else 1 if morceau.endswith("<") else 0
        self._chevron = morceau[len(morceau) - garde:]
        return super()._texte(morceau[:len(morceau) - garde])

    def _changer(self, mode: str) -> Evenements:
        sortie = self._texte(self._utf8.decode(b"", final=True))
        if self._chevron and self.mode in VISIBLES:     # rien ne le suivait : du texte ordinaire
            chevron, self._chevron = self._chevron, ""
            sortie += super()._texte(chevron)
        return sortie + super()._changer(mode)

    def _appels_dsml(self, fin: bool = False) -> Evenements:
        """Les appels refermés de `_outil`, qui ne garde que la suite ; fin : le dernier, même non refermé."""
        sortie: Evenements = []
        while (m := _RE_INVOQUE_FIN.search(self._outil)) or (fin and _RE_INVOQUE.search(self._outil)):
            k = m.end() if m else len(self._outil)
            bloc, self._outil = self._outil[:k], self._outil[k:]
            appel = lire_appel_dsml(bloc, self.outils)
            sortie.append(("outil", appel) if appel else ("texte", bloc.strip()))
        self._appels += len(sortie)
        return sortie

    def _fin_dsml(self) -> Evenements:
        """Fin du bloc : rien n'y a été lu comme un appel → montré tel quel plutôt que perdu."""
        brut, self._outil = self._outil.strip(), ""
        return [("texte", brut)] if brut and not self._appels else []

    def _ajouter_dsml(self, i: int) -> Evenements:
        """Dans un bloc DSML tout est du texte caché, jetons spéciaux compris (un fichier écrit peut contenir <think>)."""
        self._ordinaire(i)
        if not self._outil.rstrip().endswith(">"):
            return []
        sortie = self._appels_dsml()
        if _RE_DSML_FIN.search(self._outil):
            sortie += self._fin_dsml() + self._changer("texte")
        return sortie

    def ajouter(self, i: int) -> Evenements:
        if self.mode == "dsml":
            return self._ajouter_dsml(i)
        if i == self.dsml and self.mode in VISIBLES:
            chevron, self._chevron = self._chevron, ""
            sortie = self._changer("dsml")
            self._outil, self._appels = (chevron or "<") + DSML, 0
            return sortie
        if i == self.debut:
            sortie = self._conclure() if self.mode == "outil" else []
            sortie += self._changer("outil")
            self._outil, self._avant = "", None
            return sortie
        if self.mode == "outil":
            if i == self.sep and self._avant is None:
                self._texte(self._utf8.decode(b"", final=True))
                self._utf8.reset()
                self._avant, self._outil = self._outil, ""
                return []
            if i == self.fin:
                return self._conclure()
            if i in self._speciaux:
                return []
            return self._ordinaire(i)
        if i == self.pense:
            return self._changer("reflexion")
        if i == self.fin_pense:
            return self._changer("texte")
        if i in self._speciaux:
            return []                                   # <｜tool▁calls▁begin｜>, <｜tool▁calls▁end｜>, fin de tour…
        return self._ordinaire(i)

    def finir(self) -> Evenements:
        if self.mode == "outil":                        # appel non refermé : tenté quand même
            return self._conclure()
        if self.mode == "dsml":
            self._outil += self._utf8.decode(b"", final=True)
            return self._appels_dsml(fin=True) + self._fin_dsml()
        return self._changer(self.mode)


class Deepseek(Analyseur):
    famille = "deepseek"
    DEBUT = "<｜User｜>"
    ARRETS = ("<｜end▁of▁sentence｜>", "<｜User｜>", "<｜tool▁outputs▁begin｜>", "<|EOT|>")

    def reglages_reflexion(self, reflexion, niveau):
        """V4.1 : son gabarit refuse « medium » et connaît low (50), high (75, son défaut) et max (100)."""
        reflexion, niveau = super().reglages_reflexion(reflexion, niveau)
        if niveau and "'max'" in self.source_gabarit:
            niveau = {"medium": "high", "high": "max", "xhigh": "max"}.get(niveau, niveau)
            if niveau not in ("low", "high", "max") and not (niveau.isdigit() and 1 <= int(niveau) <= 100):
                niveau = None
        return reflexion, niveau

    def decoupeur(self, prompt: str, outils: list[dict] | None) -> DecoupeurDeepseek:
        return DecoupeurDeepseek(self.tok, "reflexion" if prompt.rstrip().endswith("<think>") else "texte", outils)
