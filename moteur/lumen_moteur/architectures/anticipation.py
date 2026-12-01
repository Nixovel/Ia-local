# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Jeton suivant lancé d'avance (lot O2), pour les architectures dont le jeton de génération est rejoué (F.rejouable par
mx.compile sur F-mlx : llama.py, qwen3.py, transformeur_kv.py).

Entre deux jetons, la puce attendait que Python reçoive les logits, que l'appelant choisisse le mot, puis que le
graphe suivant soit lancé : 0,3 ms par jeton pour un 7B, 0,5 à 1 ms pour un petit modèle (10 % de son temps). Ici,
dès que les logits du jeton p sont lancés, l'étape p + 1 est lancée aussi, sur le mot le plus probable (argmax calculé
sur la puce, sans rien lire sur l'hôte : l'étape rejouée prend les identifiants en tenseur). Quand l'appelant demande
ce mot-là (choix glouton : verifier_r0, température 0), le jeton p + 1 est déjà en calcul ; sinon il est refait.

Justesse
  - L'étape anticipée écrit ses clés et valeurs à la place de la position p + 1. Caches LINÉAIRES (la place q tient la
    position q) : une place au-delà de la longueur de l'état n'est jamais lue, et la bonne étape p + 1 la réécrit.
    Caches à fenêtre circulaires (Gemma 4) : la place réécrite tenait la position p + 1 − Cf, hors de la fenêtre de
    p + 1 et, d'après la condition de tronquer (n − c ≤ Cf − W), de celle de tout préfixe qu'on pourrait reprendre ;
    seul le premier tour (p + 1 = Cf, la place 0) est exclu (pari_possible). Rien de récurrent (Inkling, qwen35) :
    leurs états ne se réécrivent pas.
  - L'état reçoit tout de suite les caches de l'étape anticipée (sinon MLX ne pourrait pas écrire sur place et
    copierait tous les caches) ; rien d'autre n'est gardé d'eux ici. Longueur et identifiants ne changent qu'au retour
    du vrai jeton.
  - Un agrandissement des caches, un autre état, une autre position, un autre fil (le serveur sert chaque requête dans
    un fil neuf, et un tenseur paresseux appartient au flux de son fil) : l'anticipation est oubliée.

Coût d'un mauvais pari : un jeton de calcul perdu. On ne parie donc que si les SEUILS derniers mots demandés étaient
tous le plus probable (température > 0 : le pari s'arrête de lui-même) ; l'argmax de chaque jeton est calculé sur la
puce de toute façon (un lancement de quelques microsecondes), pour tenir ce compte.
"""
from __future__ import annotations

import threading
import weakref
from collections import deque

import numpy as np

SEUIL = 8                      # paris réussis (ou qui l'auraient été) d'affilée avant de parier


class Anticipation:
    def __init__(self):
        self._etat = None                         # weakref de l'état du dernier jeton
        self.position = -1                        # position du jeton anticipé (longueur de l'état à son retour)
        self.capacite = -1
        self.z = None                             # logits anticipés (paresseux), ou None si on n'a pas parié
        self.choix = None                         # argmax du dernier jeton, sur la puce (tableau (1,))
        self.historique: deque = deque(maxlen=SEUIL)
        self.fil = None                           # fil du dernier jeton (un tenseur paresseux reste à son fil)
        self.paris = self.reussis = 0

    def oublier(self) -> None:
        self._etat, self.z, self.choix, self.position = None, None, None, -1

    def parier(self) -> bool:
        return len(self.historique) == SEUIL and all(self.historique)


def un_jeton(arch, i: int, etat, lancer, caches_de, ranger, capacite: int, pari_possible=None):
    """Le jeton i à la position etat.longueur, avec anticipation du suivant (voir l'en-tête).
      lancer(ids, position, caches) → (logits paresseux (1, V), caches écrits) : l'étape rejouée, sans attente ;
                                      ids est un tenseur i32 (1,), position un entier
      caches_de(etat) → caches ; ranger(etat, caches) les y remet ; capacite : celle des caches de etat
      pari_possible(p) : la place p + 1 peut-elle être écrite d'avance sans risque (défaut : p + 1 < capacite) ?
    Rend les logits en NumPy et met etat à jour (longueur, ids)."""
    F = arch.F
    a = getattr(arch, "_anticipation", None)
    if a is None:
        a = arch._anticipation = Anticipation()
    p = etat.longueur
    fil = threading.get_ident()
    meme = (a._etat is not None and a._etat() is etat and a.position == p and a.capacite == capacite
            and a.fil == fil)
    z = None
    if meme and a.choix is not None:
        attendu = int(np.asarray(F.vers_numpy(a.choix)).reshape(-1)[0])
        a.historique.append(attendu == i)
        if a.z is not None and attendu == i:
            z = a.z                                              # déjà en calcul : ses caches sont dans etat
            a.reussis += 1
    a.z = None
    if z is None:
        z, caches = lancer(F.entree(np.array([i], dtype=np.int32)), p, caches_de(etat))
        ranger(etat, caches)
    choix = F.argmax(z)                                          # (1,), sur la puce
    suivant = None
    if a.parier() and p + 1 < capacite and (pari_possible is None or pari_possible(p)):
        a.paris += 1
        F.calculer_async(z, choix)
        suivant, caches = lancer(choix, p + 1, caches_de(etat))
        ranger(etat, caches)
        F.calculer_async(suivant, *caches)
    else:
        F.calculer_async(z, choix)
    a._etat, a.position, a.capacite, a.z, a.choix, a.fil = weakref.ref(etat), p + 1, capacite, suivant, choix, fil
    sortie = F.vers_numpy(z)
    etat.longueur = p + 1
    etat.ids.append(i)
    return sortie


__all__ = ["Anticipation", "SEUIL", "un_jeton"]
