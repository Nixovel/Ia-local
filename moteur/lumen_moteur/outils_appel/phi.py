# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
phi : Phi-3, Phi-3.5-mini, Phi-4-mini (jetons <|user|>, <|assistant|>, <|end|>). Phi-4 14B a un gabarit ChatML
(<|im_start|>…<|im_sep|>…<|im_end|>) : il passe par qwen2, comme Phi-4-reasoning (<think> y est un jeton).

  <|tool_call|>[{"name": "list_dir", "arguments": {"path": "~"}}]<|/tool_call|>   → appels (Phi-4-mini : un objet,
                                                                                   une liste, ou un objet par ligne ;
                                                                                   « parameters » accepté)
  functools[{"name": "list_dir", "arguments": {…}}]                               → appels aussi : la forme écrite en
                                                                                   texte, en tête de réponse et quand
                                                                                   des outils sont proposés
  <think> … </think>                                                              → réflexion, si ce sont des jetons
  le reste                                                                        → texte
Le gabarit officiel de Phi-4-mini ne dit rien de la forme des appels ; les deux formes ci-dessus sont celles que l'on
rencontre (le gabarit d'Ollama écrit <|tool_call|>…<|/tool_call|>, l'analyseur « phi4_mini_json » de vLLM lit
functools[…]) : à confirmer sur le vrai modèle. Phi-3 et Phi-3.5 n'ont pas d'appels.

Rien d'un appel n'est montré avant sa fin (<|/tool_call|>, ou le crochet fermant de functools[…]) ; un appel non
refermé à la fin est tenté quand même ; illisible, il est rendu en texte. Arrêts : <|end|>, <|endoftext|>, et <|user|>,
<|assistant|>, <|system|> (arrêts des Modelfile d'Ollama). Frontière des instantanés : <|user|>.
Les outils ne sont vus de Phi-4-mini que dans son message système (clé « tools ») : gabarit.py les y met.
"""
from __future__ import annotations

from .balises import SuiviJson
from .commun import Analyseur, DecoupeurBase, Evenements, appels_json, noms_outils

PREFIXE = "functools["


class DecoupeurPhi(DecoupeurBase):
    """Modes : texte, reflexion, outil (caché : entre <|tool_call|> et <|/tool_call|>, ou functools[…])."""

    def __init__(self, tok, outils: list[dict] | None, reflexion_ouverte: bool = False):
        super().__init__(tok, "reflexion" if reflexion_ouverte else "texte")
        g = tok.ids.get
        self.ouvre, self.ferme = g("<|tool_call|>", -1), g("<|/tool_call|>", -1)
        self.pense, self.fin_pense = g("<think>", -1), g("</think>", -1)
        self._speciaux = set(tok.speciaux.values())
        self._attente: str | None = "" if noms_outils(outils) and not reflexion_ouverte else None
        self._suivi: SuiviJson | None = None          # functools[…] en cours

    def _liberer(self) -> Evenements:
        """Le début retenu (blancs, début possible de « functools[ ») devient du texte."""
        texte, self._attente = self._attente or "", None
        return self._texte(texte) if texte else []

    def _conclure(self, vider: bool = True) -> Evenements:
        """L'appel en cours est fini. vider=False quand functools[…] se referme au milieu d'un jeton : les octets en
        attente dans le décodeur sont au texte qui suit."""
        if vider:
            self._texte(self._utf8.decode(b"", final=True))
            self._utf8.reset()
        self.mode, self._debut, self._retenue = "texte", True, ""
        sortie: Evenements = []
        corps, self._outil, prefixe = self._outil.strip(), "", self._suivi is not None
        self._suivi = None
        appels = appels_json(corps)
        if appels:
            return sortie + [("outil", a) for a in appels]
        brut = ("functools" + corps) if prefixe else corps
        return sortie + ([("texte", brut)] if brut else [])

    def _lire(self, s: str) -> Evenements:
        if self.mode == "outil" and self._suivi is not None:
            fin = self._suivi.avancer(s)
            if fin < 0:
                self._outil += s
                return []
            self._outil += s[:fin]
            sortie = self._conclure(vider=False)
            return sortie + (self._texte(s[fin:]) if s[fin:] else [])
        if self._attente is not None and self.mode == "texte":
            self._attente += s
            debut = self._attente.lstrip()
            if debut.startswith(PREFIXE):
                self._attente = None
                self.mode, self._outil, self._suivi = "outil", "", SuiviJson()
                return self._lire(debut[len("functools"):])
            if PREFIXE.startswith(debut):
                return []                               # peut-être le début de « functools[ » : on attend
            return self._liberer()
        return self._texte(s)

    def ajouter(self, i: int) -> Evenements:
        if i == self.ouvre:
            sortie = self._liberer() + (self._conclure() if self.mode == "outil" else [])
            sortie += self._changer("outil")
            self._outil, self._suivi = "", None
            return sortie
        if i == self.ferme:
            return self._conclure() if self.mode == "outil" else []
        if i in (self.pense, self.fin_pense) and self.mode != "outil":
            return self._liberer() + self._changer("reflexion" if i == self.pense else "texte")
        if i in self._speciaux:
            return []
        return self._lire(self._utf8.decode(self.tok.octets([i])))

    def finir(self) -> Evenements:
        sortie = self._lire(self._utf8.decode(b"", final=True))
        if self.mode == "outil":
            return sortie + self._conclure()
        return sortie + self._liberer()


class Phi(Analyseur):
    famille = "phi"
    DEBUT = "<|user|>"
    ARRETS = ("<|end|>", "<|endoftext|>", "<|user|>", "<|assistant|>", "<|system|>")

    def decoupeur(self, prompt: str, outils: list[dict] | None) -> DecoupeurPhi:
        return DecoupeurPhi(self.tok, outils, prompt.rstrip().endswith("<think>"))
