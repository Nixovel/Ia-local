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
  - Socles (décembre 2026) : l'état juste avant la PREMIÈRE frontière d'un prompt lu depuis le début (la fin du message
    système : consignes et liste des outils, les mêmes pour toute nouvelle conversation de Lumen) est gardé À PART des
    instantanés de conversation, jusqu'à SOCLES jeux de consignes (LRU). Avant, il passait dans la même liste : chaque
    requête y ajoute deux instantanés, et en mode econome (2 instantanés) celui des consignes était évincé dès le tour
    suivant ; toute NOUVELLE conversation relisait alors ses ≈ 3 300 jetons de consignes et d'outils (Flash-Next
    IQ3_XXS, econome : premier mot à 21 à 25 s au lieu de 3 à 4).
    Sur le disque (si le serveur donne un dossier : ~/.lumen/moteur/instantanes ; SOCLES_DISQUE fichiers et
    SOCLES_DISQUE_OCTETS au plus, 1 Gio : le disque est compté) : un nouveau socle y est écrit après
    la réponse (fil de fond), si l'architecture sait exporter son état (exporter_etat / importer_etat : qwen4exp) ; au
    démarrage suivant, une nouvelle conversation dont le début est le même le relit (≈ 0,2 s) au lieu de relire ses
    consignes. Clé du fichier : FORMAT_SOCLE, le fichier du modèle (taille, date), les sources du moteur (CONTENU de
    chaque .py : une vraie modification du code les invalide, plus une simple réécriture des fichiers) et les jetons
    eux-mêmes, revérifiés à la lecture. L'état relu est celui que la lecture aurait calculé, au bit près (mêmes
    tableaux) : même texte ensuite.
  - Budget des instantanés en octets (Architecture.octets_instantanes, s'il est donné) : un long document (100 000
    jetons : ≈ 3 Gio de caches d'attention chez Flash-Next) ne doit pas rester en mémoire en quatre exemplaires. Les
    plus anciens partent tant que la somme dépasse le budget (le plus récent reste toujours).
  - Arène élastique (Architecture.preparer_contexte : Flash-Next, 08/12/2026) : avant la lecture du prompt, la place
    réservée est celle du prompt et d'un bloc de réponse (contexte.reservation, blocs de contexte.BLOC jetons), pas le
    contexte entier ; pendant la réponse, un bloc de plus chaque fois qu'elle arrive au bout (entre deux jetons : rien
    ne lit alors l'arène ; elle ne fait que de la place). Avant, une requête sans max_tokens (toutes celles de Lumen)
    réservait le contexte entier et son préchauffage (max_tokens 1) le seul prompt : l'arène changeait de taille deux
    fois par message.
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
  - Jetons imposés (plafond de réflexion, « Répondre directement » : serveur.py) : generer(…, injection=f) appelle f()
    entre deux jetons, là où le dernier jeton rendu n'est pas encore lu par l'état ; s'il rend des jetons, ils sont lus
    d'un coup avec ce dernier (comme un petit morceau de prompt, la tête MTP suit), rendus tels quels, puis le choix
    reprend après eux. Même état, mêmes jetons suivants que si le prompt les avait contenus.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Iterator

import numpy as np

from .architectures import Architecture, Etat
from .contexte import reservation
from .serveur import Echantillonnage
from .speculation import Reglage, accepter
from .speculation import choisir as choisir_jeton

MORCEAU = 16384        # jetons lus par appel pendant la lecture du prompt (le modèle découpe lui-même : couche
                       # par couche, par morceaux de 512 jetons, chaque couche d'experts lue une seule fois)
INSTANTANES = 4        # instantanés gardés en mémoire : jusqu'à ~250 Mo chacun une fois la conversation avancée
                       # (états DeltaNet 112 Mo + caches d'attention), à garder sous contrôle sur un Mac de 32 Go
SOCLES = 2             # instantanés « socle » gardés À PART (voir l'en-tête : consignes et outils d'une nouvelle
                       # conversation) : deux jeux de consignes (mode Agent, sans outils…) sans s'évincer l'un l'autre
FORMAT_SOCLE = "socle-1"   # format des socles sur le disque (changer la valeur les invalide tous)
SOCLES_DISQUE = 4      # fichiers de socles gardés sur le disque, tous modèles confondus (les plus récents)…
SOCLES_DISQUE_OCTETS = 1 << 30    # … et 1 Gio au plus en tout (un socle de Flash-Next : ≈ 250 Mo pour 3 800 jetons
                       # de consignes et d'outils, cache de la tête MTP compris) ; un socle plus gros n'est pas écrit.
                       # Était 512 Mio : deux socles seulement y tenaient, et les jeux de consignes de Lumen (Agent + Web,
                       # sans outils, projet…) s'évinçaient l'un l'autre du disque
SOCLE_MAX = 16384      # jetons au plus d'un socle : au-delà, ce n'est pas un jeu de consignes mais un long premier
                       # message (un document sans message système) : un instantané ordinaire, jamais sur le disque
MARGE_RESERVE = 8      # jetons : une passe de vérification (1 + brouillon) ne doit pas dépasser la place réservée
MESSAGE_VIDE = 16      # jetons au plus d'un dernier message « vide » (préchauffage : « <|im_start|>user\n<|im_end|>\n »,
                       # 5 jetons chez Qwen) : la frontière d'avant lui est gardée aussi (voir generer)


choisir = choisir_jeton          # le jeton suivant (speculation.choisir) : le même calcul avec et sans MTP


def signature_images(images: list, n: int) -> tuple:
    """Ce qui distingue les images des n premiers jetons : (place, empreinte des pixels, nombre de jetons) de chacune ;
    () sans image. Deux préfixes de mêmes jetons ne sont le même état que si leurs signatures sont égales."""
    return tuple((int(im.debut), str(getattr(im, "empreinte", "")), int(getattr(im, "jetons", 0)))
                 for im in images if im.debut is not None and im.debut < n)


def octets_etat(etat) -> int:
    """Mémoire d'un état (octets) : ses tableaux (Etat.tableaux() de modele.py), sinon les tenseurs d'un EtatCouches
    qui disent leur taille (nbytes : F-mlx). Un tableau partagé entre deux états compte pour chacun (prudent)."""
    tableaux = getattr(etat, "tableaux", None)
    if callable(tableaux):
        return sum(int(getattr(a, "nbytes", 0) or 0) for a in tableaux())
    total = 0
    pile = [getattr(etat, "couches", None), getattr(etat, "extra", None)]
    while pile:
        v = pile.pop()
        if isinstance(v, dict):
            pile.extend(v.values())
        elif isinstance(v, (list, tuple)):
            pile.extend(v)
        elif v is not None and not isinstance(v, (bool, int, float, str, bytes)):
            total += int(getattr(v, "nbytes", 0) or 0)
    return total


def _signature_sources(racine: Path | None = None) -> str:
    """Contenu de chaque source du moteur (chemin et octets) : un socle écrit par un autre code n'est jamais relu.
    Avant le 08/12/2026 : taille et DATE de chaque fichier ; une fusion ou un « git checkout » qui réécrivait les
    fichiers sans rien y changer invalidait tous les socles (premier message après chaque mise à jour : consignes
    relues). ≈ 2 Mo lus une fois par démarrage. racine : le dossier lumen_moteur (tests : un autre dossier)."""
    racine = Path(racine) if racine is not None else Path(__file__).resolve().parent
    h = hashlib.sha256()
    for f in sorted(racine.rglob("*.py")):
        h.update(f"{f.relative_to(racine).as_posix()}:".encode())
        h.update(hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()[:16]


class GenerateurLumen:
    def __init__(self, modele: Architecture, nom: str, contexte: int = 32768, debut_reponse: int | None = None,
                 journal=print, mtp: str = "auto", dossier_instantanes: str | os.PathLike | None = None):
        """dossier_instantanes : où garder les socles sur le disque (voir l'en-tête) ; None : en mémoire seulement
        (tests, outils)."""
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
        # Socles (consignes et outils, voir l'en-tête), du plus récent au plus ancien ; toujours sans image
        self._socles: list[Etat] = []
        self.max_socles = SOCLES
        self._socle_neuf: Etat | None = None            # socle créé par la requête en cours, à écrire sur le disque
        self.dossier_instantanes = Path(dossier_instantanes).expanduser() if dossier_instantanes else None
        self._signature: str | None = None              # clé commune des socles de ce modèle (_signature_socles)
        self._ecriture: threading.Thread | None = None
        self.contexte_detail: dict | None = None        # contexte automatique : pourquoi cette valeur (/props)

    # ---------- contexte automatique (contexte.py, --contexte auto de __main__)

    def regler_contexte_auto(self, reglage, detail: dict) -> None:
        """Le contexte vient de contexte.py (reglage : mesures du démarrage) : il sera recalculé à chaque changement de
        mode de mémoire à chaud. detail : ce que /props annonce (lumen_contexte)."""
        self._reglage_contexte = reglage
        self.contexte_detail = dict(detail)

    def _recalculer_contexte(self, memoire: str) -> None:
        reglage = getattr(self, "_reglage_contexte", None)
        if reglage is None:
            return
        from . import contexte
        detail = reglage.pour(memoire)
        contexte.appliquer(self.modele, reglage, detail["contexte"])
        self.contexte = min(int(detail["contexte"]), self.modele.contexte_max)
        self.contexte_detail = detail
        self.journal(f"contexte : {self.contexte} jetons en mode {memoire} ({detail['raison']})")

    # ---------- réglage de mémoire à chaud

    def changer_memoire(self, memoire: str) -> dict:
        """Change le réglage de mémoire du modèle sans le recharger ; garde les instantanés les plus récents
        (2 en « econome », 4 en « rapide ») : une conversation en cours reprend sans relire son prompt. À appeler
        entre deux générations (le serveur tient son verrou)."""
        sortie = self.modele.changer_memoire(memoire)
        self._recalculer_contexte(memoire)
        self.max_instantanes = getattr(self.modele, "instantanes", INSTANTANES)
        del self._instantanes[self.max_instantanes:]
        self._borner_octets()
        sortie["instantanes"] = len(self._instantanes)
        sortie["contexte"] = self.contexte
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

    def _premiere_frontiere(self, ids: list[int]) -> int | None:
        """Place du socle d'un prompt : sa première frontière de message après le jeton 0 (fin des consignes), si elle
        n'est pas au-delà de SOCLE_MAX jetons ; sinon None."""
        if self.debut_reponse is None:
            return None
        return next((i for i in range(1, min(len(ids), SOCLE_MAX + 1)) if ids[i] == self.debut_reponse), None)

    def _reprendre(self, ids: list[int], images: list) -> Etat:
        meilleur, n_max = None, 0                        # (liste, indice) ; jamais == sur un état : tenseurs
        for k, (e, sig) in enumerate(self._instantanes):
            n = e.longueur
            if n <= len(ids) - 1 and n > n_max and ids[:n] == e.ids and sig == signature_images(images, n):
                meilleur, n_max = (self._instantanes, k), n
        for k, e in enumerate(self._socles):
            n = e.longueur
            if n <= len(ids) - 1 and n > n_max and ids[:n] == e.ids and signature_images(images, n) == ():
                meilleur, n_max = (self._socles, k), n
        c = self._premiere_frontiere(ids)
        if c is not None and n_max < c and signature_images(images, c) == ():
            lu = self._lire_socle(ids[:c])               # sur le disque : écrit lors d'un démarrage précédent
            if lu is not None:
                self._socles.insert(0, lu)
                del self._socles[self.max_socles:]
                meilleur, n_max = (self._socles, 0), c
        if meilleur is None:
            return self.modele.etat_neuf()
        liste, k = meilleur
        liste.insert(0, liste.pop(k))                    # le plus récemment repris en tête (LRU)
        repris = liste[0]
        return self.modele.copier_etat(repris if liste is self._socles else repris[0])   # l'original reste intact

    def _garder(self, etat: Etat, images: list, copier: bool = True, socle: bool = False) -> None:
        sig = signature_images(images, etat.longueur)
        if socle and sig == ():
            self._socles = [e for e in self._socles if e.ids != etat.ids]
            garde = self.modele.copier_etat(etat) if copier else etat
            self._socles.insert(0, garde)
            del self._socles[self.max_socles:]
            self._socle_neuf = garde
            return
        self._instantanes = [(e, s) for e, s in self._instantanes if (e.ids, s) != (etat.ids, sig)]
        self._instantanes.insert(0, (self.modele.copier_etat(etat) if copier else etat, sig))
        del self._instantanes[self.max_instantanes:]
        self._borner_octets()

    def _borner_octets(self) -> None:
        """Budget des instantanés en octets (Architecture.octets_instantanes ; voir l'en-tête) : les plus anciens
        partent tant que la somme le dépasse ; le plus récent reste."""
        budget = getattr(self.modele, "octets_instantanes", None)
        if not budget:
            return
        tailles = [octets_etat(e) for e, _ in self._instantanes]
        while len(self._instantanes) > 1 and sum(tailles) > budget:
            self._instantanes.pop()
            tailles.pop()

    # ---------- socles sur le disque

    def _signature_socles(self) -> str | None:
        """Ce qui doit être pareil pour relire un socle : format, architecture (signature_etat), fichier du modèle
        (taille et date de chaque morceau), sources du moteur. None : pas de socle sur le disque pour ce modèle."""
        if self._signature is None:
            if self.dossier_instantanes is None or not callable(getattr(self.modele, "exporter_etat", None)):
                self._signature = ""
            else:
                try:
                    chemin = Path(self.chemin_modele)
                    morceaux = sorted(chemin.parent.glob(chemin.name.replace("-00001-of-", "-*-of-"))) or [chemin]
                    fichiers = ";".join(f"{p.name}:{p.stat().st_size}:{p.stat().st_mtime_ns}" for p in morceaux)
                    sig = getattr(self.modele, "signature_etat", lambda: type(self.modele).__name__)()
                    self._signature = f"{FORMAT_SOCLE}|{sig}|{fichiers}|{_signature_sources()}"
                except OSError:
                    self._signature = ""
        return self._signature or None

    def _fichier_socle(self, ids: list[int]) -> Path | None:
        sig = self._signature_socles()
        if sig is None:
            return None
        h = hashlib.sha256(sig.encode())
        h.update(np.asarray(ids, dtype=np.int64).tobytes())
        return self.dossier_instantanes / f"socle-{h.hexdigest()[:32]}.npz"

    def _lire_socle(self, ids: list[int]) -> Etat | None:
        """Le socle de ces jetons écrit sur le disque, s'il y est, relu (jetons et signature revérifiés) ; sinon None."""
        f = self._fichier_socle(ids)
        if f is None or not f.exists():
            return None
        t0 = time.perf_counter()
        try:
            with np.load(f, allow_pickle=False) as z:
                meta = json.loads(bytes(z["__meta__"]).decode())
                if meta.get("signature") != self._signature_socles() or meta.get("ids") != list(ids):
                    return None
                tableaux = {k: z[k] for k in z.files if k != "__meta__"}
            etat = self.modele.importer_etat(tableaux, meta["etat"])
            etat.ids = list(ids)
            if etat.longueur != len(ids):
                raise ValueError(f"longueur {etat.longueur} pour {len(ids)} jetons")
        except Exception as e:                           # fichier abîmé ou d'un autre format : relu normalement
            self.journal(f"socle illisible ({f.name}) : {e}")
            return None
        os.utime(f)                                      # le plus récemment servi reste sur le disque
        self.journal(f"socle relu sur le disque : {len(ids)} jetons en {time.perf_counter() - t0:.2f} s")
        return etat

    def _ecrire_socle(self, etat: Etat) -> None:
        """Écrit le socle sur le disque, en fond (les tableaux sont copiés ici, dans le fil du calcul)."""
        f = self._fichier_socle(etat.ids)
        if f is None or f.exists():
            return
        try:
            tableaux, meta = self.modele.exporter_etat(etat)
        except Exception as e:
            self.journal(f"socle non écrit : {e}")
            return
        entete = json.dumps({"signature": self._signature_socles(), "ids": list(etat.ids), "etat": meta})
        taille = sum(int(t.nbytes) for t in tableaux.values())
        if taille > SOCLES_DISQUE_OCTETS:
            self.journal(f"socle non écrit : {taille >> 20} Mio, plus que {SOCLES_DISQUE_OCTETS >> 20} Mio")
            return

        def ecrire() -> None:
            try:
                f.parent.mkdir(parents=True, exist_ok=True)
                tmp = f.with_suffix(".tmp.npz")
                np.savez(tmp, __meta__=np.frombuffer(entete.encode(), dtype=np.uint8), **tableaux)
                os.replace(tmp, f)
                # Les plus récemment écrits ou relus restent, dans la limite du nombre et des octets
                anciens = sorted(f.parent.glob("socle-*.npz"), key=lambda p: p.stat().st_mtime, reverse=True)
                total = 0
                for i, p in enumerate(anciens):
                    total += p.stat().st_size
                    if i >= SOCLES_DISQUE or (total > SOCLES_DISQUE_OCTETS and p != f):
                        p.unlink(missing_ok=True)
            except OSError as e:
                self.journal(f"socle non écrit : {e}")

        if self._ecriture is not None:
            self._ecriture.join()
        self._ecriture = threading.Thread(target=ecrire, daemon=True, name="socle-disque")
        self._ecriture.start()

    def _reserver(self, jetons: int, jetons_prompt: int, a_lire: int, agrandir: bool) -> int | None:
        """Arène élastique (Architecture.preparer_contexte : Flash-Next) : la place de `jetons` jetons de conversation,
        les instantanés et socles en mémoire comptés à leurs vrais octets. Rend les jetons réservés, ou None si
        l'architecture n'a pas d'arène élastique (rien à suivre pendant la réponse)."""
        preparer = getattr(self.modele, "preparer_contexte", None)
        if not callable(preparer):
            return None
        gardes = sum(octets_etat(e) for e, _ in self._instantanes) + sum(octets_etat(e) for e in self._socles)
        # La plus longue conversation gardée (son instantané) : l'arène ne regrandit pas au-delà de ce que sa reprise
        # permettrait (sinon va-et-vient entre une longue conversation et une courte)
        repris_max = max((int(e.longueur) for e, _ in self._instantanes), default=0)
        preparer(jetons, jetons_prompt, gardes, getattr(self.modele, "octets_instantanes", None), a_lire=a_lire,
                 agrandir=agrandir, jetons_repris_max=repris_max)
        return int(jetons)

    def _tronquable(self, n: int, c: int) -> bool:
        f = getattr(self.modele, "tronquable", None)
        try:
            return bool(f(n, c)) if callable(f) else False
        except Exception:                                 # architecture sans ce réglage : on coupe la lecture
            return False

    # ---------- génération

    injection = True        # generer accepte des jetons imposés (serveur.py : plafond de réflexion, /lumen/conclure)

    def generer(self, ids: list[int], max_jetons: int, ech: Echantillonnage, arret: set[int],
                images: list | None = None, injection=None) -> Iterator[int]:
        """images : les images placées du prompt (vision/, voir l'en-tête), ou None pour du texte. injection : fonction
        appelée entre deux jetons, qui rend des jetons à imposer (voir l'en-tête), ou None."""
        t0 = time.perf_counter()
        images = list(images or [])
        etat = self._reprendre(ids, images)
        self.reutilises = etat.longueur
        # Contexte long (Flash-Next) : l'arène des experts fait de la place avant la lecture, ou la reprend ; la place
        # réservée est celle du prompt et d'un bloc de réponse (contexte.reservation), un bloc de plus si la réponse
        # s'allonge (voir la boucle plus bas), jamais le contexte entier d'avance
        reserve = self._reserver(reservation(len(ids), max_jetons, self.contexte), len(ids),
                                 len(ids) - etat.longueur, agrandir=True)
        # Points de sauvegarde : juste avant chaque frontière de message (« <|im_start|> » chez Qwen). Le tour suivant
        # d'une conversation ne réécrit pas toujours les messages à l'identique (Lumen met la date et le dossier au
        # début du DERNIER message de l'utilisateur seulement) : garder l'état à chaque frontière permet de reprendre
        # au moins les consignes et la liste des outils, qui ne changent jamais.
        # Deux points suffisent (l'historique se réécrit à l'identique d'un tour à l'autre) : la fin des consignes (la
        # première frontière après elles, pour une nouvelle conversation) et le début de la réponse (la dernière).
        # Plus, si le DERNIER message est vide (le préchauffage de Lumen : l'historique puis un message vide de
        # l'utilisateur), la frontière juste avant lui : c'est là que la vraie requête reprendra. Sans elle, un
        # préchauffage qui relisait toute une conversation (son instantané évincé) ne servait à rien : la requête
        # repartait de la fin des consignes (séance rejouée du 08/12/2026, econome : 117 s de préchauffage, puis 235 s
        # de relecture pour la vraie requête). Le dernier message est alors lu seul, « à la demande » (≈ 5 jetons).
        coupures = []
        if self.debut_reponse is not None:
            frontieres = [i for i in range(etat.longueur + 1, len(ids)) if ids[i] == self.debut_reponse]
            coupures = frontieres[:1] + frontieres[-1:]
            if len(frontieres) >= 2 and frontieres[-1] - frontieres[-2] <= MESSAGE_VIDE:
                coupures.append(frontieres[-2])
            coupures = sorted(set(coupures))
        # Le point de la fin des consignes devient un socle (gardé à part, et sur le disque) s'il n'a pas été repris
        socle = self._premiere_frontiere(ids)
        if socle is None or socle <= etat.longueur:
            socle = -1
        self._socle_neuf = None
        # Un point de sauvegarde que l'état final peut donner (Architecture.tronquer : caches KV sans récurrence,
        # llama, gemma4) est pris APRÈS la lecture, sans la couper : chaque coupure ajoutait une passe, qui relit
        # toutes les matrices (créneau puce du 27/11/2026 : lecture vue du serveur 5 à 20 % sous celle d'un appel
        # unique). Les autres (états récurrents : qwen35, inkling2) arrêtent la lecture comme avant.
        apres_coup = [c for c in coupures if self._tronquable(len(ids), c)]
        arrets = [c for c in coupures if c not in apres_coup]
        reste = ids[etat.longueur :]
        logits = None
        # Une architecture qui garde l'état aux points sans couper la lecture (Architecture.points_en_une_passe :
        # qwen4exp sur MLX, décembre 2026) lit chaque morceau d'un trait : avant, un ajout de l'agent (appel d'outil,
        # résultat, début de réponse) se lisait en 2 ou 3 passes, chacune relisant ses experts sur le SSD.
        une_passe = bool(getattr(self.modele, "points_en_une_passe", False)) and not images
        while reste and une_passe:
            pas = reste[:MORCEAU]
            debut = etat.longueur
            points = [c - debut for c in arrets if debut < c < debut + len(pas)]
            if points:
                logits, copies = self.modele.avancer_points(pas, etat, points)
                for c, copie in zip(points, copies):
                    self._garder(copie, images, copier=False, socle=debut + c == socle)
            else:
                logits = self.modele.avancer(pas, etat)
            reste = reste[len(pas) :]
        while reste:
            pas = reste[:MORCEAU]
            suivante = next((c for c in arrets if etat.longueur < c < etat.longueur + len(pas)), None)
            if suivante is not None:                                     # s'arrêter pile au point de sauvegarde
                pas = reste[: suivante - etat.longueur]
            logits = self.modele.avancer(pas, etat, images) if images else self.modele.avancer(pas, etat)
            reste = reste[len(pas) :]
            if etat.longueur in arrets and reste:
                self._garder(etat, images, socle=etat.longueur == socle)
            for c in [c for c in apres_coup if c <= etat.longueur]:
                apres_coup.remove(c)
                if c < len(ids) and self._tronquable(etat.longueur, c):
                    self._garder(self.modele.tronquer(etat, c), images, copier=False, socle=c == socle)
        if logits is None:                               # tout le prompt était déjà lu (cas rare) : relire le dernier
            raise ValueError("prompt vide après reprise")
        self.journal(f"prompt : {len(ids)} jetons dont {self.reutilises} repris, lu en {time.perf_counter() - t0:.1f} s")

        rng = np.random.default_rng(ech.graine)
        t1, n = time.perf_counter(), 0
        tete = self.tete_mtp(ech)
        reg = self.reglage
        if tete is not None:
            reg.debut_requete()                           # temps remesurés à chaque requête (speculation.py)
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
                impose = False
                while True:                               # suivant : choisi, pas encore lu par etat
                    n += 1
                    yield suivant
                    if suivant in arret or n >= max_jetons:
                        return
                    forces = list(injection() or []) if injection is not None else []
                    forces = forces[: max(0, min(max_jetons - n, capacite - etat.longueur - 2))]
                    if forces:
                        # Jetons imposés : lus d'un coup avec `suivant`, rendus tels quels ; le choix reprend après eux
                        if reserve is not None and reserve < self.contexte and \
                                etat.longueur + len(forces) + 1 + MARGE_RESERVE >= reserve:
                            reserve = self._reserver(reservation(etat.longueur + len(forces) + 1, max_jetons - n,
                                                                 self.contexte), 0, 0, agrandir=False)
                        z = np.array(self.modele.avancer([suivant] + forces, etat)[-1])
                        for t in forces:
                            n += 1
                            yield t
                        impose = True
                        break
                    if reserve is not None and reserve < self.contexte and etat.longueur + MARGE_RESERVE >= reserve:
                        # La réponse arrive au bout de la place réservée : un bloc de plus. Entre deux jetons, rien ne lit
                        # l'arène ; elle ne fait ici que de la place (sous la pression du plafond), jamais l'inverse.
                        # L'instantané de ce prompt est déjà pris : compté dans les octets gardés (jetons_prompt 0)
                        reserve = self._reserver(reservation(etat.longueur, max_jetons - n, self.contexte), 0, 0,
                                                 agrandir=False)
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
                if impose:                                # z : déjà les probabilités après les jetons imposés
                    continue
                if np.isfinite(z).all():                  # jeton par jeton (pas de tête, plus de place, ou n = 0)
                    td = time.perf_counter()
                    z = np.array(self.modele.avancer([suivant], etat)[-1])
                    if tete is not None and not getattr(self.modele, "chauffe", False):
                        reg.noter_pas(time.perf_counter() - td)
        finally:
            if self._socle_neuf is not None:              # après la réponse : le premier mot n'attend pas le disque
                neuf, self._socle_neuf = self._socle_neuf, None
                self._ecrire_socle(neuf)
            dt = time.perf_counter() - t1
            if n > 1 and dt > 0:
                mtp = ""
                if reg.proposes > avant[0]:
                    p, a = reg.proposes - avant[0], reg.acceptes - avant[1]
                    mtp = f" (MTP : {a}/{p} jetons de brouillon acceptés, {100 * a / p:.0f} %)"
                self.journal(f"réponse : {n} jetons, {(n - 1) / dt:.1f} jetons/s{mtp}")
