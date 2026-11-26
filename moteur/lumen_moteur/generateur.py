# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Générateur : relie le modèle au serveur (protocole Generateur de serveur.py).

  - Lecture du prompt par morceaux (MORCEAU jetons), pour borner la mémoire.
  - Reprise des conversations : on garde l'état du modèle juste avant chaque « <|im_start|> » du prompt
    (frontières de message). La requête suivante d'une même conversation commence par ces jetons : on repart du
    plus long état qui correspond au lieu de tout relire (un état récurrent ne se « rembobine » pas, d'où les
    instantanés).
  - Choix du mot suivant : le plus probable si température 0, sinon tirage avec température, top-k et top-p.
"""
from __future__ import annotations

import time
from typing import Iterator

import numpy as np

from .modele import Etat, Modele
from .serveur import Echantillonnage

MORCEAU = 16384        # jetons lus par appel pendant la lecture du prompt (le modèle découpe lui-même : couche
                       # par couche, par morceaux de 512 jetons, chaque couche d'experts lue une seule fois)
INSTANTANES = 4        # instantanés gardés en mémoire : jusqu'à ~250 Mo chacun une fois la conversation avancée
                       # (états DeltaNet 112 Mo + caches d'attention), à garder sous contrôle sur un Mac de 32 Go


def choisir(logits: np.ndarray, ech: Echantillonnage, rng: np.random.Generator) -> int:
    if ech.temperature <= 0:
        return int(np.argmax(logits))
    z = logits.astype(np.float64) / ech.temperature
    k = min(ech.top_k, z.size) if ech.top_k and ech.top_k > 0 else z.size
    candidats = np.argpartition(-z, k - 1)[:k]
    candidats = candidats[np.argsort(-z[candidats])]
    p = np.exp(z[candidats] - z[candidats[0]])
    p /= p.sum()
    if 0 < ech.top_p < 1:
        garder = int(np.searchsorted(np.cumsum(p), ech.top_p) + 1)
        candidats, p = candidats[:garder], p[:garder] / p[:garder].sum()
    return int(rng.choice(candidats, p=p))


class GenerateurLumen:
    def __init__(self, modele: Modele, nom: str, contexte: int = 32768, debut_reponse: int | None = None,
                 journal=print):
        self.modele, self.nom, self.contexte = modele, nom, min(contexte, modele.contexte_max)
        self.chemin_modele = modele.chemin
        self.reutilises = 0
        self.debut_reponse = debut_reponse              # id de <|im_start|> : on garde l'état juste avant le dernier
        self.journal = journal
        self._instantanes: list[Etat] = []              # du plus récent au plus ancien
        self.max_instantanes = getattr(modele, "instantanes", INSTANTANES)   # 2 en mode mémoire « econome »

    # ---------- reprise

    def _reprendre(self, ids: list[int]) -> Etat:
        meilleur = None
        for e in self._instantanes:
            n = e.longueur
            if n <= len(ids) - 1 and ids[:n] == e.ids and (meilleur is None or n > meilleur.longueur):
                meilleur = e
        if meilleur is None:
            return self.modele.etat_neuf()
        self._instantanes.remove(meilleur)
        self._instantanes.insert(0, meilleur)
        return meilleur.copie()                          # on garde l'instantané intact pour la suite

    def _garder(self, etat: Etat) -> None:
        self._instantanes = [e for e in self._instantanes if e.ids != etat.ids]
        self._instantanes.insert(0, etat.copie())
        del self._instantanes[self.max_instantanes:]

    # ---------- génération

    def generer(self, ids: list[int], max_jetons: int, ech: Echantillonnage, arret: set[int]) -> Iterator[int]:
        t0 = time.perf_counter()
        etat = self._reprendre(ids)
        self.reutilises = etat.longueur
        # Points de sauvegarde : juste avant chaque « <|im_start|> » (frontière de message). Le tour suivant d'une
        # conversation ne réécrit pas toujours les messages à l'identique (Lumen met la date et le dossier au début
        # du DERNIER message de l'utilisateur seulement) : garder l'état à chaque frontière permet de reprendre au
        # moins les consignes et la liste des outils, qui ne changent jamais.
        # Deux points suffisent (l'historique se réécrit à l'identique d'un tour à l'autre) : la fin des consignes (le
        # premier <|im_start|> après elles, pour une nouvelle conversation) et le début de la réponse (le dernier).
        coupures = []
        if self.debut_reponse is not None:
            frontieres = [i for i in range(etat.longueur + 1, len(ids)) if ids[i] == self.debut_reponse]
            coupures = sorted(set(frontieres[:1] + frontieres[-1:]))
        reste = ids[etat.longueur :]
        logits = None
        while reste:
            pas = reste[:MORCEAU]
            suivante = next((c for c in coupures if etat.longueur < c < etat.longueur + len(pas)), None)
            if suivante is not None:                                     # s'arrêter pile au point de sauvegarde
                pas = reste[: suivante - etat.longueur]
            logits = self.modele.avancer(pas, etat)
            reste = reste[len(pas) :]
            if etat.longueur in coupures and reste:
                self._garder(etat)
        if logits is None:                               # tout le prompt était déjà lu (cas rare) : relire le dernier
            raise ValueError("prompt vide après reprise")
        self.journal(f"prompt : {len(ids)} jetons dont {self.reutilises} repris, lu en {time.perf_counter() - t0:.1f} s")

        rng = np.random.default_rng(ech.graine)
        t1, n = time.perf_counter(), 0
        try:
            while n < max_jetons:
                suivant = choisir(np.array(logits[-1]), ech, rng)
                n += 1
                yield suivant
                if suivant in arret or n >= max_jetons:
                    break
                logits = self.modele.avancer([suivant], etat)
        finally:
            dt = time.perf_counter() - t1
            if n > 1 and dt > 0:
                self.journal(f"réponse : {n} jetons, {(n - 1) / dt:.1f} jetons/s")
