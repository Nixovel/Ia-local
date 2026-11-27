# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
gpt-oss (20B, 120B) : format « harmony » d'OpenAI. La réponse est une suite de messages ; le gabarit l'ouvre par
« <|start|>assistant » et le modèle écrit par exemple :

  <|channel|>analysis<|message|> … <|end|>                                  → réflexion
  <|start|>assistant<|channel|>final<|message|> … <|return|>               → texte
  <|start|>assistant<|channel|>commentary to=functions.list_dir <|constrain|>json<|message|>{"path": "~"}<|call|>
                                                                           → appel list_dir
  <|start|>assistant to=functions.list_dir<|channel|>commentary json<|message|>{…}<|call|>
                                                                           → appel aussi (destinataire dans le rôle :
                                                                             la forme que le gabarit donne aux appels
                                                                             passés)
  <|channel|>commentary<|message|> … <|end|>                               → texte (préambule montré à l'utilisateur)

L'en-tête d'un message (rôle, « to=destinataire », <|channel|> canal, <|constrain|> type) est retenu sans rien montrer
jusqu'à <|message|>. Un destinataire fait du message un appel, comme chez Ollama : « functions.nom » → nom, un outil
intégré (« browser.search ») garde son nom ; le corps est retenu jusqu'à <|call|> (ou la fin, ou un autre message),
puis lu en JSON ; illisible, il est rendu en texte. Sans destinataire : canal analysis → réflexion, final ou commentary
→ texte. Le message d'un autre rôle que l'assistant (le modèle qui imiterait un résultat d'outil) n'est pas montré.

<|end|> n'est PAS un arrêt : il ferme la réflexion, la réponse suit (llama.cpp le retire aussi de ses fins de
génération dès que <|return|> et <|call|> existent). Arrêts : <|return|>, <|call|>, <|endoftext|>. Le serveur ne passe
pas le jeton d'arrêt au découpeur : finir() referme le dernier message (un appel y sort donc à la fin de la génération,
quand <|call|> l'arrête).

Réflexion : le gabarit officiel ne lit que reasoning_effort (« low », « medium » par défaut, « high ») et gpt-oss
réfléchit toujours. Un niveau passe tel quel (« none », « minimal » → low ; « xhigh », « max » → high) ; think true →
le défaut du gabarit ; think false → « low », le plus court possible. Écart avec Ollama, dont le gabarit retire alors
la ligne « Reasoning: » (le gabarit officiel l'écrit toujours).
"""
from __future__ import annotations

import json
import re

from .commun import Analyseur, DecoupeurBase, Evenements

CANAL, CONTRAINTE = "<|channel|>", "<|constrain|>"
FINS = ("<|end|>", "<|return|>", "<|call|>")
_RE_DESTINATAIRE = re.compile(r"\bto=([^\s<]+)")
_RE_CANAL = re.compile(r"<\|channel\|>\s*([^\s<]+)")
NIVEAUX = {"none": "low", "minimal": "low", "low": "low", "medium": "medium", "high": "high", "xhigh": "high",
           "max": "high"}


def lire_entete(entete: str) -> dict:
    """« assistant<|channel|>commentary to=functions.f <|constrain|>json » → {"role", "canal", "destinataire"}."""
    destinataire = _RE_DESTINATAIRE.search(entete)
    canal = _RE_CANAL.search(entete)
    role = entete.split(CANAL, 1)[0].split("to=", 1)[0].strip()
    return {"role": role.split()[0] if role else "", "canal": canal.group(1) if canal else "",
            "destinataire": destinataire.group(1) if destinataire else ""}


class DecoupeurHarmony(DecoupeurBase):
    """Modes : entete (caché, jusqu'à <|message|>), reflexion, texte, outil (corps d'un appel, caché), muet (message
    d'un autre rôle : ni montré ni gardé)."""

    def __init__(self, tok, entete: str = "", ouvert: bool = False):
        super().__init__(tok, "entete")
        g = tok.ids.get
        self.debut, self.message = g("<|start|>", -1), g("<|message|>", -1)
        self.marques = {g(CANAL, -1): CANAL, g(CONTRAINTE, -1): CONTRAINTE}
        self.marques.pop(-1, None)
        self.fins = {g(f, -1) for f in FINS} - {-1}
        self._speciaux = set(tok.speciaux.values())
        self._outil = entete           # en-tête déjà écrit par le prompt (« assistant »)
        self._repris = len(entete)     # ce qui vient du prompt : jamais rendu en texte
        self._nom = ""
        if ouvert:
            self._ouvrir()

    def _vider(self) -> None:
        """Les octets en attente dans le décodeur rejoignent le mode caché en cours."""
        self._texte(self._utf8.decode(b"", final=True))
        self._utf8.reset()

    def _ouvrir(self) -> Evenements:
        """<|message|> : l'en-tête est complet, il dit ce qu'est le corps."""
        self._vider()
        entete = lire_entete(self._outil)
        self._outil, self._repris = "", 0
        destinataire = entete["destinataire"]
        if destinataire and destinataire not in ("assistant", "user", "all"):
            mode = "outil"
            self._nom = destinataire[len("functions."):] if destinataire.startswith("functions.") else destinataire
        elif entete["role"] not in ("", "assistant"):
            mode = "muet"
        elif entete["canal"] == "analysis":
            mode = "reflexion"
        else:
            mode = "texte"
        self.mode, self._debut, self._retenue = mode, True, ""
        return []

    def _appel(self, corps: str) -> dict | None:
        brut = corps.strip()
        try:
            arguments = json.loads(brut) if brut else {}
        except ValueError:
            return None
        if not self._nom or not isinstance(arguments, dict):
            return None
        return {"name": self._nom, "arguments": arguments}

    def _fermer(self) -> Evenements:
        """Fin du message en cours (<|end|>, <|call|>, <|return|>, nouveau <|start|>) ; on attend l'en-tête suivant."""
        mode = self.mode
        sortie = self._changer("entete")              # vide le décodeur dans le mode qui se referme
        corps, self._outil, self._repris = self._outil, "", 0
        if mode == "outil":
            appel = self._appel(corps)
            if appel:
                sortie.append(("outil", appel))
            elif corps.strip():                       # corps illisible : rendu en texte
                sortie.append(("texte", corps.strip()))
        return sortie

    def ajouter(self, i: int) -> Evenements:
        if self.mode == "entete":
            if i == self.message:
                return self._ouvrir()
            if i in self.marques:
                self._vider()
                self._outil += self.marques[i]
                return []
        if i == self.debut or i in self.fins:
            return self._fermer()
        if i in self._speciaux or self.mode == "muet":
            return []
        return self._ordinaire(i)

    def finir(self) -> Evenements:
        if self.mode == "entete":                     # pas de <|message|> : le modèle n'a pas suivi le format
            self._vider()
            ecrit, self._outil = self._outil[self._repris:], ""
            return [("texte", ecrit.strip())] if ecrit.strip() and CANAL not in ecrit else []
        return self._fermer()


class Harmony(Analyseur):
    famille = "gpt-oss"
    DEBUT = "<|start|>"
    ARRETS = ("<|return|>", "<|call|>", "<|endoftext|>")

    def __init__(self, tok, meta: dict | None = None):
        super().__init__(tok, meta)
        fin = tok.ids.get("<|end|>")
        if fin is not None and "<|return|>" in tok.ids and "<|call|>" in tok.ids:
            self.arrets.discard(fin)                  # même si l'en-tête le donne en fin de tour

    def reglages_reflexion(self, reflexion, niveau):
        if "reasoning_effort" not in self.source_gabarit:
            return None, None
        if reflexion is False:
            return None, "low"
        if isinstance(niveau, str):
            return None, NIVEAUX.get(niveau.strip().lower())
        return None, None

    def decoupeur(self, prompt: str, outils: list[dict] | None) -> DecoupeurHarmony:
        """Le prompt finit d'ordinaire par « <|start|>assistant » : l'en-tête est commencé. S'il va jusqu'à
        <|message|> (canal imposé par le gabarit), le corps est déjà ouvert."""
        k = prompt.rfind("<|start|>")
        queue = prompt[k + len("<|start|>"):] if k >= 0 else ""
        if k < 0 or any(f in queue for f in FINS):
            return DecoupeurHarmony(self.tok)
        if "<|message|>" in queue:
            return DecoupeurHarmony(self.tok, queue.split("<|message|>", 1)[0], ouvert=True)
        return DecoupeurHarmony(self.tok, queue)
