# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Générateur : relie le modèle au serveur (protocole Generateur de serveur.py).

  - Le modèle est une Architecture (lumen_moteur/architectures/) : le générateur n'en voit que etat_neuf, avancer,
    copier_etat, contexte_max, chemin, instantanes et changer_memoire. Il ne dépend donc ni de MLX ni d'aucun backend
    de calcul, et sert toutes les architectures (qwen4exp : architectures/qwen4exp.py, enveloppe de modele.py).
  - Lecture du prompt par morceaux (MORCEAU jetons), pour borner la mémoire.
  - Reprise des conversations : on garde l'état du modèle juste avant le jeton de frontière de message du prompt
    (debut_reponse, donné par l'analyseur de la famille, outils_appel : « <|im_start|> » chez Qwen,
    « <|start_header_id|> » chez Llama 3, « <|turn> » chez Gemma 4, « <|end_message|> » chez Inkling 2). La requête
    suivante d'une même conversation commence par ces jetons : on repart du plus long état qui correspond au lieu de
    tout relire (un état récurrent ne se « rembobine » pas, d'où les instantanés, toujours copiés par
    Architecture.copier_etat).
  - Images (lot V1) : generer(…, images=…) reçoit les images placées du prompt (vision/, ImageEncodee avec debut et
    empreinte) et les passe à CHAQUE avancer de la lecture du prompt (l'architecture saute celles déjà lues et reprend
    une image coupée entre deux morceaux). Un instantané n'est repris que si les images qui le précèdent sont les
    mêmes (place, empreinte des pixels, nombre de jetons) : deux images différentes donnent les mêmes jetons
    <|image_pad|>, seule leur empreinte les distingue.
  - Choix du mot suivant : le plus probable si température 0, sinon tirage avec température, top-k et top-p.
  - Décodage spéculatif (lot M1) si le modèle a une tête MTP (Architecture.mtp) et qu'elle n'est pas coupée (mtp="non"
    au générateur, ou ech.brouillon = 0 pour une requête) : à chaque tour, la tête propose n jetons après le jeton
    choisi (n automatique de 1 à 4, ou 0 si le brouillon ne paie pas : speculation.Reglage ; au plus ech.brouillon),
    le modèle les vérifie en UNE passe
    (Architecture.verifier : n + 1 jetons), on garde le plus long préfixe accepté (speculation.accepter) puis le jeton
    du modèle qui le suit, et l'état revient à celui du dernier jeton gardé (Architecture.retenir). Un seul choix
    (choisir) est fait par jeton écrit, comme sans MTP : la sortie est la même avec et sans MTP, en mode déterministe
    comme avec échantillonnage (même graine).
"""
from __future__ import annotations

import time
from typing import Iterator

import numpy as np

from .architectures import Architecture, Etat
from .serveur import Echantillonnage
from .speculation import Reglage, accepter
from .speculation import choisir as choisir_jeton

MORCEAU = 16384        # jetons lus par appel pendant la lecture du prompt (le modèle découpe lui-même : couche
                       # par couche, par morceaux de 512 jetons, chaque couche d'experts lue une seule fois)
INSTANTANES = 4        # instantanés gardés en mémoire : jusqu'à ~250 Mo chacun une fois la conversation avancée
                       # (états DeltaNet 112 Mo + caches d'attention), à garder sous contrôle sur un Mac de 32 Go


choisir = choisir_jeton          # le jeton suivant (speculation.choisir) : le même calcul avec et sans MTP


def signature_images(images: list, n: int) -> tuple:
    """Ce qui distingue les images des n premiers jetons : (place, empreinte des pixels, nombre de jetons) de chacune ;
    () sans image. Deux préfixes de mêmes jetons ne sont le même état que si leurs signatures sont égales."""
    return tuple((int(im.debut), str(getattr(im, "empreinte", "")), int(getattr(im, "jetons", 0)))
                 for im in images if im.debut is not None and im.debut < n)


class GenerateurLumen:
    def __init__(self, modele: Architecture, nom: str, contexte: int = 32768, debut_reponse: int | None = None,
                 journal=print, mtp: str = "auto"):
        self.modele, self.nom, self.contexte = modele, nom, min(contexte, modele.contexte_max)
        if mtp not in ("auto", "non"):
            raise ValueError(f"mtp = « {mtp} » : auto ou non")
        self.mtp_actif = mtp == "auto"                  # « non » : jamais de brouillon, même si la tête est chargée
        self.reglage = Reglage()                        # n automatique et statistiques du MTP (lot M1)
        self.chemin_modele = modele.chemin
        self.reutilises = 0
        self.debut_reponse = debut_reponse              # frontière de message (Analyseur.debut_reponse) : on garde
                                                        # l'état juste avant la première et la dernière
        self.journal = journal
        # (état, images qui le précèdent : signature_images), du plus récent au plus ancien
        self._instantanes: list[tuple[Etat, tuple]] = []
        self.max_instantanes = getattr(modele, "instantanes", INSTANTANES)   # 2 en mode mémoire « econome »

    # ---------- réglage de mémoire à chaud

    def changer_memoire(self, memoire: str) -> dict:
        """Change le réglage de mémoire du modèle sans le recharger ; garde les instantanés les plus récents
        (2 en « econome », 4 en « rapide ») : une conversation en cours reprend sans relire son prompt. À appeler
        entre deux générations (le serveur tient son verrou)."""
        sortie = self.modele.changer_memoire(memoire)
        self.max_instantanes = getattr(self.modele, "instantanes", INSTANTANES)
        del self._instantanes[self.max_instantanes:]
        sortie["instantanes"] = len(self._instantanes)
        return sortie

    # ---------- décodage spéculatif (lot M1)

    def tete_mtp(self, ech: Echantillonnage | None = None):
        """La tête MTP à utiliser pour cette requête, ou None (pas de tête, MTP coupé, ou ech.brouillon == 0)."""
        tete = getattr(self.modele, "mtp", None)
        if tete is None or not self.mtp_actif or (ech is not None and getattr(ech, "brouillon", None) == 0):
            return None
        return tete

    def etat_mtp(self) -> dict:
        """Ce que /props annonce du MTP : tête chargée, actif, réglage et statistiques."""
        tete = getattr(self.modele, "mtp", None)
        return {"disponible": tete is not None, "actif": tete is not None and self.mtp_actif,
                "couches": int(getattr(tete, "nb_couches", 0) or 0) if tete is not None else 0,
                "raison": "" if tete is not None else str(getattr(self.modele, "mtp_raison", "") or "pas de tête MTP"),
                "brouillon": f"automatique, {self.reglage.n_min} à {self.reglage.n_max} jetons (0 s'il ne paie pas)",
                **self.reglage.resume()}

    # ---------- reprise

    def _reprendre(self, ids: list[int], images: list) -> Etat:
        meilleur = None                                  # indice dans _instantanes (jamais == sur un état : tenseurs)
        for k, (e, sig) in enumerate(self._instantanes):
            n = e.longueur
            if (n <= len(ids) - 1 and ids[:n] == e.ids and sig == signature_images(images, n)
                    and (meilleur is None or n > self._instantanes[meilleur][0].longueur)):
                meilleur = k
        if meilleur is None:
            return self.modele.etat_neuf()
        repris = self._instantanes.pop(meilleur)
        self._instantanes.insert(0, repris)
        return self.modele.copier_etat(repris[0])        # on garde l'instantané intact pour la suite

    def _garder(self, etat: Etat, images: list, copier: bool = True) -> None:
        sig = signature_images(images, etat.longueur)
        self._instantanes = [(e, s) for e, s in self._instantanes if (e.ids, s) != (etat.ids, sig)]
        self._instantanes.insert(0, (self.modele.copier_etat(etat) if copier else etat, sig))
        del self._instantanes[self.max_instantanes:]

    def _tronquable(self, n: int, c: int) -> bool:
        f = getattr(self.modele, "tronquable", None)
        try:
            return bool(f(n, c)) if callable(f) else False
        except Exception:                                 # architecture sans ce réglage : on coupe la lecture
            return False

    # ---------- génération

    def generer(self, ids: list[int], max_jetons: int, ech: Echantillonnage, arret: set[int],
                images: list | None = None) -> Iterator[int]:
        """images : les images placées du prompt (vision/, voir l'en-tête), ou None pour du texte."""
        t0 = time.perf_counter()
        images = list(images or [])
        etat = self._reprendre(ids, images)
        self.reutilises = etat.longueur
        # Points de sauvegarde : juste avant chaque frontière de message (« <|im_start|> » chez Qwen). Le tour suivant
        # d'une conversation ne réécrit pas toujours les messages à l'identique (Lumen met la date et le dossier au
        # début du DERNIER message de l'utilisateur seulement) : garder l'état à chaque frontière permet de reprendre
        # au moins les consignes et la liste des outils, qui ne changent jamais.
        # Deux points suffisent (l'historique se réécrit à l'identique d'un tour à l'autre) : la fin des consignes (la
        # première frontière après elles, pour une nouvelle conversation) et le début de la réponse (la dernière).
        coupures = []
        if self.debut_reponse is not None:
            frontieres = [i for i in range(etat.longueur + 1, len(ids)) if ids[i] == self.debut_reponse]
            coupures = sorted(set(frontieres[:1] + frontieres[-1:]))
        # Un point de sauvegarde que l'état final peut donner (Architecture.tronquer : caches KV sans récurrence,
        # llama, gemma4) est pris APRÈS la lecture, sans la couper : chaque coupure ajoutait une passe, qui relit
        # toutes les matrices (créneau puce du 27/11/2026 : lecture vue du serveur 5 à 20 % sous celle d'un appel
        # unique). Les autres (états récurrents : qwen35, inkling2) arrêtent la lecture comme avant.
        apres_coup = [c for c in coupures if self._tronquable(len(ids), c)]
        arrets = [c for c in coupures if c not in apres_coup]
        reste = ids[etat.longueur :]
        logits = None
        while reste:
            pas = reste[:MORCEAU]
            suivante = next((c for c in arrets if etat.longueur < c < etat.longueur + len(pas)), None)
            if suivante is not None:                                     # s'arrêter pile au point de sauvegarde
                pas = reste[: suivante - etat.longueur]
            logits = self.modele.avancer(pas, etat, images) if images else self.modele.avancer(pas, etat)
            reste = reste[len(pas) :]
            if etat.longueur in arrets and reste:
                self._garder(etat, images)
            for c in [c for c in apres_coup if c <= etat.longueur]:
                apres_coup.remove(c)
                if c < len(ids) and self._tronquable(etat.longueur, c):
                    self._garder(self.modele.tronquer(etat, c), images, copier=False)
        if logits is None:                               # tout le prompt était déjà lu (cas rare) : relire le dernier
            raise ValueError("prompt vide après reprise")
        self.journal(f"prompt : {len(ids)} jetons dont {self.reutilises} repris, lu en {time.perf_counter() - t0:.1f} s")

        rng = np.random.default_rng(ech.graine)
        t1, n = time.perf_counter(), 0
        tete = self.tete_mtp(ech)
        reg = self.reglage
        avant = (reg.proposes, reg.acceptes)
        capacite = min(self.contexte, int(getattr(self.modele, "capacite_max", 0) or self.contexte))
        try:
            z = np.array(logits[-1])
            while n < max_jetons:
                if not np.isfinite(z).all():
                    # Calcul faux (NaN, infini) : on s'arrête plutôt que d'écrire « !!!! » (le jeton 0 répété)
                    self.journal("ERREUR : probabilités invalides (NaN) : réponse arrêtée")
                    break
                suivant = choisir(z, ech, rng)
                while True:                               # suivant : choisi, pas encore lu par etat
                    n += 1
                    yield suivant
                    if suivant in arret or n >= max_jetons:
                        return
                    k = 0 if tete is None else min(reg.choisir(getattr(ech, "brouillon", None)), max_jetons - n - 1,
                                                   capacite - etat.longueur - 2)
                    if k < 1:
                        break
                    ta = time.perf_counter()
                    brouillon = tete.proposer(etat, suivant, k)
                    tb = time.perf_counter()
                    if not brouillon:
                        break
                    lv = np.asarray(self.modele.verifier([suivant] + brouillon, etat))
                    tc = time.perf_counter()
                    if not np.isfinite(lv).all():
                        self.modele.retenir(etat, len(brouillon) + 1)
                        z = lv[-1]
                        break                             # la boucle du dessus s'arrête sur les NaN
                    chauffe = bool(getattr(self.modele, "chauffe", False))      # graphe rejoué tracé : pas une mesure
                    acceptes, suivant = accepter(lv, brouillon, ech, rng)
                    self.modele.retenir(etat, 1 + len(acceptes))
                    reg.noter(len(brouillon), len(acceptes), tb - ta, tc - tb, mesure=not chauffe)
                    for t in acceptes:
                        n += 1
                        yield t
                        if t in arret or n >= max_jetons:
                            return
                if np.isfinite(z).all():                  # jeton par jeton (pas de tête, plus de place, ou n = 0)
                    td = time.perf_counter()
                    z = np.array(self.modele.avancer([suivant], etat)[-1])
                    if tete is not None and not getattr(self.modele, "chauffe", False):
                        reg.noter_pas(time.perf_counter() - td)
        finally:
            dt = time.perf_counter() - t1
            if n > 1 and dt > 0:
                mtp = ""
                if reg.proposes > avant[0]:
                    p, a = reg.proposes - avant[0], reg.acceptes - avant[1]
                    mtp = f" (MTP : {a}/{p} jetons de brouillon acceptés, {100 * a / p:.0f} %)"
                self.journal(f"réponse : {n} jetons, {(n - 1) / dt:.1f} jetons/s{mtp}")
