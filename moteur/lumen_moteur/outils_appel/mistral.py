# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
mistral : Mistral Small 3.1 et 3.2, Magistral Small, Devstral, Mistral 7B v0.3 (jetons [INST], [TOOL_CALLS]…).

  [TOOL_CALLS]list_dir[ARGS]{"path": "~"}                  → appel (tekken v11 et suivants : Small 3.2, Magistral) ;
                                                             plusieurs appels : un [TOOL_CALLS] par appel
  [TOOL_CALLS]list_dir[CALL_ID]a1b2c3d4e[ARGS]{…}          → appel aussi (l'identifiant est ignoré)
  [TOOL_CALLS][{"name": "list_dir", "arguments": {…}}, …]  → appels (v3 et v7 : Mistral 7B v0.3, Small 3.1 ; un
                                                             « id » dans l'objet est ignoré)
  [THINK] … [/THINK]                                       → réflexion (Magistral 2507 et suivants)
  <think> … </think> écrits en texte                       → réflexion (Magistral 2506), seulement si le vocabulaire
                                                             n'a pas [THINK] et que le gabarit parle de « <think> »
  le reste                                                 → texte ; [INST], </s>… ne s'affichent pas

Rien d'un appel n'est montré avant la fin de son JSON (accolade ou crochet fermant, hors des chaînes) ; un appel non
refermé à la fin est tenté quand même ; un JSON illisible, ou un nom sans [ARGS], est rendu en texte. Arrêts : </s> (fin
de texte de l'en-tête) et [INST] (le modèle écrirait le tour de l'utilisateur). Frontière des instantanés : [INST].

À savoir côté serveur : les gabarits de Small 3.1 et 3.2 exigent des identifiants d'appels de 9 caractères
alphanumériques (« call_… » de 29 caractères y lève une erreur) ; c'est au serveur de les fabriquer ainsi.
"""
from __future__ import annotations

import json

from .balises import Balises, SuiviJson
from .commun import Analyseur, DecoupeurBase, Evenements, appels_json


class DecoupeurMistral(DecoupeurBase):
    """Modes : texte, reflexion, outil (caché). Dans un appel, la phase dit ce qu'on lit : debut (avant le premier
    caractère), nom, id ([CALL_ID]), args (objet après [ARGS]), json (liste ou objet de la forme v7)."""

    def __init__(self, tok, mode: str = "texte", balises_texte: bool = False):
        super().__init__(tok, mode)
        g = tok.ids.get
        self.appel, self.args, self.ident = g("[TOOL_CALLS]", -1), g("[ARGS]", -1), g("[CALL_ID]", -1)
        self.pense, self.fin_pense = g("[THINK]", -1), g("[/THINK]", -1)
        self._speciaux = set(tok.speciaux.values())
        self._balises = Balises(("<think>", "</think>")) if balises_texte else None
        self._phase, self._nom, self._suivi = "", "", SuiviJson()

    # ---------- texte et réflexion

    def _visible(self, s: str) -> Evenements:
        if self._balises is None:
            return self._texte(s)
        sortie: Evenements = []
        for genre, valeur in self._balises.lire(s):
            if genre == "texte":
                sortie += self._texte(valeur)
            else:
                sortie += self._changer("reflexion" if valeur == "<think>" else "texte")
        return sortie

    def _vider_balises(self) -> Evenements:
        return [e for _, v in (self._balises.vider() if self._balises else []) for e in self._texte(v)]

    # ---------- appels

    def _ouvrir_appel(self) -> Evenements:
        sortie = self._conclure() if self.mode == "outil" else self._vider_balises()
        sortie += self._changer("outil")
        self._outil, self._phase, self._nom, self._suivi = "", "debut", "", SuiviJson()
        return sortie

    def _conclure(self, vider: bool = True) -> Evenements:
        """L'appel en cours est fini (JSON refermé, autre [TOOL_CALLS], fin) : appels, ou texte s'il est illisible.
        vider=False quand le JSON se referme au milieu d'un jeton : les octets en attente sont au texte qui suit."""
        if vider:
            self._texte(self._utf8.decode(b"", final=True))
            self._utf8.reset()
        phase, corps, nom = self._phase, self._outil.strip(), self._nom
        self._outil, self._phase, self._nom = "", "", ""
        self.mode, self._debut, self._retenue = "texte", True, ""
        if phase == "json":
            appels = appels_json(corps)
            if appels:
                return [("outil", a) for a in appels]
        elif phase == "args" and nom:
            try:
                arguments = json.loads(corps or "{}")
            except ValueError:
                arguments = None
            if isinstance(arguments, dict):
                return [("outil", {"name": nom, "arguments": arguments})]
        brut = (nom + corps if phase == "args" else corps or nom).strip()
        return [("texte", brut)] if brut else []

    def _lire_appel(self, s: str) -> Evenements:
        sortie: Evenements = []
        while s and self.mode == "outil":
            if self._phase == "debut":
                t = s.lstrip()
                if not t:
                    return sortie
                self._phase, s = ("json" if t[0] in "[{" else "nom"), t
                continue
            if self._phase == "nom":
                k = s.find("{")
                if k < 0:
                    self._outil += s
                    return sortie
                # [ARGS] oublié : l'objet suit directement le nom
                self._nom, self._outil, self._phase, s = (self._outil + s[:k]).strip(), "", "args", s[k:]
                continue
            if self._phase == "id":
                return sortie
            fin = self._suivi.avancer(s)
            if fin < 0:
                self._outil += s
                return sortie
            self._outil += s[:fin]
            sortie += self._conclure(vider=False)
            s = s[fin:]
        if s:
            sortie += self._visible(s)                # après un appel : du texte (souvent rien que des blancs)
        return sortie

    # ---------- jetons

    def ajouter(self, i: int) -> Evenements:
        if i == self.appel:
            return self._ouvrir_appel()
        if self.mode == "outil":
            if i in (self.ident, self.args) and self._phase in ("debut", "nom", "id"):
                if self._phase != "id":
                    self._texte(self._utf8.decode(b"", final=True))
                    self._utf8.reset()
                    self._nom, self._outil = self._outil.strip(), ""
                self._phase = "id" if i == self.ident else "args"
                self._suivi = SuiviJson()
                return []
            if i in self._speciaux:
                return []
            return self._lire_appel(self._utf8.decode(self.tok.octets([i])))
        if i in (self.pense, self.fin_pense):
            return self._vider_balises() + self._changer("reflexion" if i == self.pense else "texte")
        if i in self._speciaux:
            return []
        return self._visible(self._utf8.decode(self.tok.octets([i])))

    def finir(self) -> Evenements:
        if self.mode == "outil":
            sortie = self._lire_appel(self._utf8.decode(b"", final=True))
            return sortie + (self._conclure() if self.mode == "outil" else [])
        return self._visible(self._utf8.decode(b"", final=True)) + self._vider_balises()


class Mistral(Analyseur):
    famille = "mistral"
    DEBUT = "[INST]"
    ARRETS = ("</s>", "[INST]")

    def decoupeur(self, prompt: str, outils: list[dict] | None) -> DecoupeurMistral:
        ouverte = prompt.rstrip().endswith("[THINK]")
        texte = "[THINK]" not in self.tok.ids and "<think>" in self.source_gabarit
        return DecoupeurMistral(self.tok, "reflexion" if ouverte else "texte", texte)
