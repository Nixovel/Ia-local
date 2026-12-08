# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Lecture d'avance des experts de la couche suivante, sur un Mac (Flash-Next : modele.py, cache_experts.py), décembre 2026.

En génération, chaque couche attend ses experts absents du cache : le routeur de la couche l est lu par le processeur,
les experts manquants sont lus sur le SSD (≈ 0,36 ms pour un, 1,2 ms pour cinq), et la puce attend. Ensuite la puce
calcule (experts de l, attention de l + 1…) pendant que le SSD ne fait rien. Ici, au moment où le routeur de l est lu,
on lit AUSSI le routeur de la couche l + 1 appliqué à l'entrée du MoE de l (même attente : un produit de 512 × 2560 de
plus, ≈ 25 µs) ; ses RANG premiers choix absents du cache (au plus LIMITE par jeton et par couche) sont lus EN FOND
(cache_experts.ExpertsEnCache.anticiper : 4 fils à part, places réservées hors du LRU) pendant que la puce calcule.
Quand la couche l + 1 les demande, ils sont déjà là (ou presque) ; ceux qu'elle ne demande pas sont abandonnés sans
avoir rien évincé du cache.

Mesure de la prédiction (outil : rapport de ExpertsEnCache.stats()["lecture_avance"], et outils/mesure_opti.py) :
  justesse   = lectures d'avance qui ont servi / lectures d'avance lancées
  couverture = défauts évités / défauts qu'il y aurait eu (lectures d'avance utiles / toutes les lectures)
Diagnostic du 07/12/2026 (Flash-Next IQ3_XXS, rapide, 120 jetons, ≈ 53 défauts par jeton soit 1,1 par couche) : avec les
8 premiers choix prédits, 1,25 lecture d'avance par couche, 39 % servent, 44 % des défauts sont évités ; avec 4 : 0,46
lecture par couche, 53 % servent, 22 % des défauts évités ; avec 10 : 1,8, 33 %, 52 %.

Le texte ne change jamais : ce sont les mêmes experts, lus au même endroit, seulement plus tôt (et une demande attend
toujours la fin de leur lecture avant que la puce ne les lise).

Jamais plus lent (réglage automatique) : si, sur les FENETRE dernières lectures d'avance, moins de JUSTESSE_MIN ont servi,
la lecture d'avance se met en pause PAUSE passes (jetons), puis réessaie. LUMEN_LECTURE_AVANCE=0 la coupe, =1 la force.
"""
from __future__ import annotations

import os
import weakref

import numpy as np

RANG = 8                    # candidats : les RANG premiers choix du routeur de l + 1 sur l'entrée du MoE de l
LIMITE = 4                  # lectures d'avance au plus par jeton et par couche (les plus probables des absents)
FENETRE = 256               # lectures d'avance regardées pour juger la justesse
JUSTESSE_MIN = 0.2          # en deçà, pause
PAUSE = 64                  # passes sans lecture d'avance, avant de réessayer


def reglage_env() -> bool | None:
    """LUMEN_LECTURE_AVANCE : « 0 » (coupée), « 1 » (forcée, sans pause), sinon None (automatique)."""
    v = os.environ.get("LUMEN_LECTURE_AVANCE", "").strip().lower()
    if v in ("0", "non", "faux", "false", "no"):
        return False
    if v in ("1", "oui", "vrai", "true", "yes"):
        return True
    return None


class LectureAvance:
    """Lecture d'avance pour un modele.Modele (voir l'en-tête). actif : la passe suivante l'utilise-t-elle ?"""

    def __init__(self, modele, rang: int = RANG, limite: int = LIMITE, active: bool | None = None):
        self._modele = weakref.ref(modele)
        self.rang, self.limite = int(rang), int(limite)
        env = reglage_env()
        self.voulue = env if active is None else bool(active)   # None : automatique ; True : forcée ; False : coupée
        self.pause = 0
        self.passes = 0
        self._fenetre = [0, 0]                                   # lancées, utiles depuis le dernier jugement
        self._repere = None                                      # (lancées, utiles) du cache au dernier jugement

    @property
    def actif(self) -> bool:
        if self.voulue is False:
            return False
        ex = getattr(self._modele(), "experts", None)
        if ex is None or not hasattr(ex, "anticiper"):
            return False
        return self.voulue is True or self.pause == 0

    def candidats(self, logits: np.ndarray) -> list[int]:
        """Les experts à lire d'avance, du plus au moins probable : les `rang` premiers de chaque ligne (T jetons :
        tour à tour, rang par rang)."""
        L = np.asarray(logits, dtype=np.float32).reshape(-1, logits.shape[-1])
        r = min(self.rang, L.shape[1])
        tops = np.argsort(-L, axis=1, kind="stable")[:, :r]
        vus, sortie = set(), []
        for j in range(r):
            for t in range(tops.shape[0]):
                e = int(tops[t, j])
                if e not in vus:
                    vus.add(e)
                    sortie.append(e)
        return sortie

    def lancer(self, l: int, logits: np.ndarray) -> int:
        """Couche l (la suivante) : lit d'avance ses candidats absents du cache (au plus limite × jetons)."""
        ex = self._modele().experts
        T = int(np.asarray(logits).reshape(-1, logits.shape[-1]).shape[0])
        return ex.anticiper(l, self.candidats(logits), self.limite * T)

    def fin_de_passe(self) -> None:
        """Après la dernière couche : lectures d'avance inutilisées abandonnées ; réglage automatique (voir l'en-tête)."""
        ex = self._modele().experts
        if not hasattr(ex, "avance"):
            return
        with ex._verrou:
            ex._recycler_avance(None)
        self.passes += 1
        a = ex.avance
        if self._repere is None or self._repere[0] > a["lancees"]:                # cache neuf : on repart de zéro
            self._repere = (a["lancees"], a["utiles"])
        lancees, utiles = a["lancees"] - self._repere[0], a["utiles"] - self._repere[1]
        if lancees >= FENETRE:
            self._repere = (a["lancees"], a["utiles"])
            if self.voulue is None and utiles < JUSTESSE_MIN * lancees:
                self.pause = PAUSE
        elif self.pause:
            self.pause -= 1
            if self.pause == 0:
                self._repere = (a["lancees"], a["utiles"])

    def resume(self) -> dict:
        ex = self._modele().experts
        a = dict(getattr(ex, "avance", {}) or {})
        lancees = a.get("lancees", 0)
        lus = getattr(ex, "lus", 0)
        a.update(actif=self.actif, voulue=self.voulue, pause=self.pause, rang=self.rang, limite=self.limite,
                 justesse=round(a.get("utiles", 0) / lancees, 4) if lancees else None,
                 couverture=round(a.get("utiles", 0) / lus, 4) if lus else None)
        return a


__all__ = ["LIMITE", "LectureAvance", "RANG", "reglage_env"]
