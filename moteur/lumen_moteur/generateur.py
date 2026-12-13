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
    Socle intermédiaire (« lumen_socle » de la requête, serveur.py) : la fin de la partie STABLE des consignes (juste
    avant la mémoire de l'utilisateur) est un socle de plus ; un souvenir retenu ne fait plus relire les consignes et
    les outils d'une nouvelle conversation (4 749 jetons identiques relus avant).
  - Cache sur le disque (décembre 2026, branche opti-cache ; cache_disque.py, docs/mlx-et-ssd.md § 14), si le serveur
    donne un dossier (~/.lumen/moteur/instantanes) et que l'architecture sait exporter son état (exporter_etat /
    importer_etat : qwen4exp sur MLX ; ailleurs, rien sur le disque) : les socles, et l'état de chaque conversation au
    début de sa dernière réponse, y sont écrits EN FOND, quand le moteur est au calme (DELAI_ECRITURE sans requête ;
    une génération qui commence met l'écriture en pause : le SSD sert aux experts), tableau par tableau (la copie
    d'un tableau se fait sous le verrou du calcul). Au démarrage suivant (inactivité, « Décharger », arrêt de Lumen),
    une requête dont le début est un état du disque le relit (≈ 0,2 à 1 s) au lieu de tout relire. L'arrêt (fermer)
    finit les écritures en attente, ARRET_MAX secondes au plus. Place bornée (conversations, octets ; LRU), jalons
    gardés tous les ESPACEMENT_JALONS jetons d'une conversation (un allègement de Lumen reprend au dernier). Clé :
    format, modèle (fichiers, signature_etat), sources du moteur qui CALCULENT les états (pas le serveur ni le
    générateur : _signature_sources), jetons revérifiés à la lecture ; l'état relu est celui de la mémoire, au bit près.
  - Socles préparés au démarrage (preparer_socles, lancé par __main__ une fois le serveur prêt) : les socles du disque
    devenus périmés (sources du moteur modifiées) sont relus EN FOND à partir de leurs jetons (gardés dans l'en-tête) ;
    une vraie requête passe devant (la lecture s'interrompt entre deux couches : Architecture.regler_interruption),
    sauf si elle commence par le socle en préparation : elle l'attend.
  - Fin de la réponse (décembre 2026) : l'état à la fin d'une réponse finie normalement est gardé (sans copie) jusqu'à
    la requête suivante ; si son rendu reprend la réponse jeton pour jeton, elle repart de là (l'agent ne relit pas sa
    propre réponse) ; sinon il est libéré avant tout calcul.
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
  - Brouillon par copie du contexte (décembre 2026, copie.py ; docs/mlx-et-ssd.md § 15) : avec la tête MTP et une
    architecture qui le permet (brouillon_copie : vérification exacte, qwen4exp sur MLX), quand les derniers jetons écrits
    se retrouvent plus tôt dans la conversation (un fichier recopié, l'« old_string » d'un edit_file), leur suite est
    proposée telle quelle (jusqu'à copie.K_MAX jetons, sans étape de brouillon) si son espérance de jetons par seconde
    (acceptation suivie par classe d'accord, temps de vérification mesurés) bat celle de la tête et du jeton seul. Même
    vérification, même choix des jetons : la sortie ne change pas. Coupé par défaut (LUMEN_COPIE=1 l'active) : sur
    Flash-Next, la tête MTP accepte déjà 92 à 99 % sur du code recopié, et chaque jeton vérifié de plus lit ses experts
    sur le SSD ; la copie n'a été plus rapide dans aucun des cas mesurés (§ 15).
  - Réglage de mémoire « auto » (décembre 2026, pression.py) : le modèle reste en econome ; un fil relève la mémoire du
    Mac et prête à l'arène des experts un bonus (Architecture.regler_bonus) quand elle est vraiment libre (une minute de
    relevés favorables, au calme), jusqu'à l'arène du mode rapide ; dès que la pression monte, le bonus est rendu,
    entre deux jetons si une réponse est en cours. Contexte, instantanés et réserve de tampons restent ceux d'econome.
  - Jetons imposés (plafond de réflexion, « Répondre directement » : serveur.py) : generer(…, injection=f) appelle f()
    entre deux jetons, là où le dernier jeton rendu n'est pas encore lu par l'état ; s'il rend des jetons, ils sont lus
    d'un coup avec ce dernier (comme un petit morceau de prompt, la tête MTP suit), rendus tels quels, puis le choix
    reprend après eux. Même état, mêmes jetons suivants que si le prompt les avait contenus.
"""
from __future__ import annotations

import hashlib
import os
import threading
import time
from pathlib import Path
from typing import Iterator

import numpy as np

from .architectures import Architecture, Etat, LectureInterrompue
from .cache_disque import Abandon, CacheDisque
from .contexte import reservation
from .copie import K_MAX as COPIE_MAX
from .copie import Copie, ReglageCopie
from . import pression
from .serveur import Echantillonnage
from .speculation import Reglage, accepter
from .speculation import choisir as choisir_jeton

MORCEAU = 16384        # jetons lus par appel pendant la lecture du prompt (le modèle découpe lui-même : couche
                       # par couche, par morceaux de 512 jetons, chaque couche d'experts lue une seule fois)
INSTANTANES = 4        # instantanés gardés en mémoire : jusqu'à ~250 Mo chacun une fois la conversation avancée
                       # (états DeltaNet 112 Mo + caches d'attention), à garder sous contrôle sur un Mac de 32 Go
SOCLES = 2             # instantanés « socle » gardés À PART (voir l'en-tête : consignes et outils d'une nouvelle
                       # conversation) : deux jeux de consignes (mode Agent, sans outils…) sans s'évincer l'un l'autre
FORMAT_ETATS = "etats-3"   # format des états sur le disque (changer la valeur les invalide tous) ; « socle-1 » : .npz
SOCLES_DISQUE = 8      # socles gardés sur le disque, tous modèles confondus (les plus récemment servis)…
SOCLES_DISQUE_OCTETS = 2 << 30    # … et 2 Gio au plus (un socle de Flash-Next : ≈ 250 Mo pour 3 800 jetons de
                       # consignes et d'outils, cache de la tête MTP compris ; avec les socles intermédiaires, deux par
                       # mode). Était 4 fichiers et 1 Gio (512 Mio avant le 08/12/2026)
CONVERSATIONS_DISQUE = 8          # conversations gardées sur le disque (LUMEN_CACHE_CONVERSATIONS)…
CONVERSATIONS_DISQUE_OCTETS = 8 << 30   # … et 8 Gio au plus (LUMEN_CACHE_GIO) : ≈ 0,64 Go pour 15 000 jetons
ESPACEMENT_JALONS = 2048   # une conversation garde sur le disque des jalons espacés d'au moins tant de jetons…
JALONS = 2                 # … au plus (en plus de son dernier état)
ECART_DISQUE = 256     # un état de conversation n'est écrit que s'il dépasse son socle d'au moins tant de jetons
GAIN_DISQUE = 64       # et n'est relu que s'il épargne au moins tant de jetons de plus que la mémoire
DELAI_ECRITURE = 2.0   # secondes de calme (aucune requête) avant d'écrire sur le disque l'état d'une conversation…
DELAI_JALON = 0.5      # … ou un socle, ou un état qui ouvre une nouvelle tranche de ESPACEMENT_JALONS jetons (un jalon :
                       # écrit même entre deux étapes de l'agent, pendant que l'outil tourne)
ARRET_MAX = 12.0       # secondes au plus pour finir les écritures à l'arrêt (Lumen attend 20 s avant SIGKILL)
DELAI_AUTO = 3.0       # réglage « auto » : secondes de calme (aucune requête) avant d'agrandir l'arène
EN_ATTENTE_MAX = 2     # états de conversation en attente d'écriture (une autre conversation chasse la plus ancienne)
SOCLES_A_PREPARER = 4  # socles périmés relus en fond au démarrage (LUMEN_CACHE_PREPARER ; 0 : aucun)
DELAI_PREPARATION = 0.5    # secondes de calme avant une lecture de fond
SOCLE_MIN = 64         # jetons au moins d'un socle intermédiaire (« lumen_socle »)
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


# Modules qui ne calculent pas les états (service, gabarit, jetons, choix des mots, place) : les modifier n'invalide pas
# les états du disque. Tout le reste (modèle, blocs, noyaux, formats, cache d'experts…) les invalide.
SOURCES_SANS_CALCUL = ("serveur.py", "generateur.py", "cache_disque.py", "__main__.py", "catalogue.py",
                       "telechargement.py", "gabarit.py", "tokeniseur.py", "embeddings.py", "contexte.py",
                       "speculation.py", "placement.py", "tokeniseurs/", "outils_appel/", "vision/")


def _signature_sources(racine: Path | None = None, sauf: tuple = SOURCES_SANS_CALCUL) -> str:
    """Contenu de chaque source du moteur qui calcule les états (chemin et octets) : un état écrit par un autre code
    n'est jamais relu. Avant le 08/12/2026 : taille et DATE de chaque fichier ; une fusion ou un « git checkout » qui
    réécrivait les fichiers sans rien y changer invalidait tous les socles. Depuis le 11/12/2026, les modules de
    service (sauf) ne comptent plus : une modification du serveur ou du générateur ne fait plus tout relire.
    ≈ 2 Mo lus une fois par démarrage. racine : le dossier lumen_moteur (tests : un autre dossier)."""
    racine = Path(racine) if racine is not None else Path(__file__).resolve().parent
    h = hashlib.sha256()
    for f in sorted(racine.rglob("*.py")):
        rel = f.relative_to(racine).as_posix()
        if any(rel == x or (x.endswith("/") and rel.startswith(x)) for x in sauf):
            continue
        h.update(f"{rel}:".encode())
        h.update(hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()[:16]


class _Tache:
    """Un état à écrire sur le disque (genre « socle » ou « conversation »), au calme depuis `delai` s au moins."""

    def __init__(self, genre: str, etat, delai: float | None = None):
        self.genre, self.etat, self.ids = genre, etat, list(etat.ids)
        self.delai = delai


class GenerateurLumen:
    def __init__(self, modele: Architecture, nom: str, contexte: int = 32768, debut_reponse: int | None = None,
                 journal=print, mtp: str = "auto", dossier_instantanes: str | os.PathLike | None = None,
                 cache: dict | None = None):
        """dossier_instantanes : où garder les états sur le disque (voir l'en-tête) ; None : en mémoire seulement
        (tests, outils). cache : réglages du cache sur le disque (__main__ : variables LUMEN_CACHE_…) : conversations,
        octets, socles, socles_octets, preparer, jalons, espacement, sel ; absents : les valeurs par défaut."""
        self.modele, self.nom, self.contexte = modele, nom, min(contexte, modele.contexte_max)
        if mtp not in ("auto", "non"):
            raise ValueError(f"mtp = « {mtp} » : auto ou non")
        self.mtp_actif = mtp == "auto"                  # « non » : jamais de brouillon, même si la tête est chargée
        self.reglage = Reglage()                        # n automatique et statistiques du MTP (lot M1)
        # Brouillon par copie du contexte (copie.py, décembre 2026) : COUPÉ par défaut (jamais plus rapide que la tête MTP
        # sur Flash-Next, mesuré : docs/mlx-et-ssd.md § 15) ; LUMEN_COPIE=1 l'active ; l'architecture doit le permettre
        # (brouillon_copie : vérification exacte, qwen4exp sur MLX)
        self.copie_active = os.environ.get("LUMEN_COPIE", "0").strip().lower() in ("1", "oui", "true")
        self.reglage_copie = ReglageCopie()
        self._copie: Copie | None = None                # index des n-grammes de la dernière requête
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
        self._fin: tuple[Etat, tuple] | None = None     # état à la fin de la dernière réponse (voir l'en-tête)
        self.dossier_instantanes = Path(dossier_instantanes).expanduser() if dossier_instantanes else None
        self.reglages_cache = dict(cache or {})
        self._signature: str | None = None              # clé commune des états de ce modèle (_signature_disque)
        self._identite: str = ""                        # le modèle seul (fichiers, signature_etat)
        self._cache_disque: CacheDisque | None = None
        self.contexte_detail: dict | None = None        # contexte automatique : pourquoi cette valeur (/props)
        # Verrou du calcul : une génération, une lecture de fond (socle préparé) ou la copie d'un tableau à la fois
        self._calcul = threading.Lock()
        self._cond = threading.Condition()              # file des écritures, calme du moteur
        self._attente = 0                               # requêtes en attente qui font céder une lecture de fond
        self._en_file = 0                               # toutes les requêtes en attente du verrou
        self._en_generation = False
        self._fin_generation = time.monotonic()
        self._preparation: list[int] | None = None      # jetons du socle en préparation (lecture de fond)
        self._file: list[_Tache] = []                   # états à écrire sur le disque
        self._ecrivain: threading.Thread | None = None
        self._arret = False
        self._limite_arret = float("inf")
        self._auto: pression.Arbitre | None = None      # réglage « auto » (demarrer_auto) ; None : mode fixe
        self._fil_auto: threading.Thread | None = None
        self._bonus_voulu: float | None = None          # descente demandée, faite entre deux jetons (_bonus_en_cours)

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
        entre deux générations (le serveur tient son verrou ; une lecture de fond cède la place).
        « auto » : le réglage econome, puis l'arène grandit quand le Mac a de la mémoire libre (demarrer_auto)."""
        auto = memoire == "auto"
        self.arreter_auto()
        base = "econome" if auto else memoire
        sortie: dict = {"deja": True}
        if getattr(self.modele, "memoire", None) != base or getattr(self.modele, "bonus_gio", 0.0):
            self._entrer()
            try:
                self._fin = None                         # la fin de la dernière réponse : libérée tout de suite
                sortie = self.modele.changer_memoire(base)
                self._recalculer_contexte(base)
                self.max_instantanes = getattr(self.modele, "instantanes", INSTANTANES)
                del self._instantanes[self.max_instantanes:]
                self._borner_octets()
            finally:
                self._sortir(generation=False)
        if auto:
            sortie["auto"] = self.demarrer_auto()
        sortie["instantanes"] = len(self._instantanes)
        sortie["contexte"] = self.contexte
        return sortie

    # ---------- réglage « auto » (pression.py) : l'arène des experts grandit quand la mémoire du Mac est libre

    @property
    def memoire_reglee(self) -> str | None:
        """« auto » si ce réglage est en place, sinon None (le mode du modèle fait foi)."""
        return "auto" if self._auto is not None else None

    def demarrer_auto(self) -> bool:
        """Passe en réglage « auto » (le modèle doit être en econome) : un fil relève la mémoire du Mac (pression.py)
        et règle le bonus d'arène (Architecture.regler_bonus). Sans relevé possible (autre système) ou sans arène
        réglable (autres architectures, PC), le réglage reste celui d'econome. Rend vrai si le fil tourne."""
        self.arreter_auto()
        regler = getattr(self.modele, "regler_bonus", None)
        nominal = getattr(self.modele, "budget_nominal", None)
        self._auto = pression.Arbitre(0.0, pression.lire_reglages())
        if not callable(regler) or not callable(nominal) or getattr(self.modele, "memoire", None) != "econome" \
                or pression.releve() is None:
            self._auto.raison = "pas de relevé de la mémoire ou d'arène réglable ici : réglage econome"
            return False
        base = float(nominal()) - float(getattr(self.modele, "bonus_gio", 0.0) or 0.0)
        self._auto.bonus_max = max(0.0, round(float(nominal("rapide")) - base, 3))
        arbitre = self._auto
        self._fil_auto = threading.Thread(target=self._surveiller, args=(arbitre,), daemon=True, name="memoire-auto")
        self._fil_auto.start()
        self.journal(f"mémoire auto : arène de {base:g} à {base + arbitre.bonus_max:g} Gio selon la mémoire libre du Mac")
        return True

    def arreter_auto(self) -> None:
        """Quitte le réglage « auto » : le fil s'arrête, le bonus est rendu (sous le verrou du calcul)."""
        arbitre, self._auto, self._bonus_voulu = self._auto, None, None
        with self._cond:
            self._cond.notify_all()
        if arbitre is not None and arbitre.bonus > 0:
            self._entrer()
            try:
                self._appliquer_bonus(arbitre, 0.0, "réglage changé")
            finally:
                self._sortir(generation=False)

    def etat_auto(self) -> dict | None:
        """Ce que /props annonce du réglage « auto » (lumen_memoire_auto), ou None hors de ce réglage."""
        a = self._auto
        if a is None:
            return None
        return {**a.resume(), "actif": self._fil_auto is not None and self._fil_auto.is_alive(),
                "arene_gio": float(getattr(self.modele, "budget_experts_gio", 0.0) or 0.0)}

    def _appliquer_bonus(self, arbitre, bonus: float, raison: str = "") -> None:
        """(verrou du calcul tenu) Met le bonus d'arène en place ; un échec laisse celui d'avant."""
        try:
            self.modele.regler_bonus(bonus)
        except Exception as x:                           # mémoire refusée, etc. : on garde l'arène d'avant
            self.journal(f"mémoire auto : bonus {bonus:g} Gio refusé ({x})")
            arbitre.historique.clear()
            return
        avant = arbitre.bonus
        arbitre.appliquer(bonus)
        if self._bonus_voulu == bonus:
            self._bonus_voulu = None
        self.journal(f"mémoire auto : bonus {avant:g} → {bonus:g} Gio ({raison or arbitre.raison})")

    def _surveiller(self, arbitre) -> None:
        """Fil « memoire-auto » : un relevé toutes les PERIODE_S (PERIODE_BONUS_S avec un bonus) ; une montée attend le
        calme (DELAI_AUTO sans requête), une descente se fait dès que possible : tout de suite si aucune réponse
        n'est en cours, sinon entre deux jetons de la réponse (_generer)."""
        while True:
            with self._cond:
                if self._arret or self._auto is not arbitre:
                    return
            r = pression.releve()
            if r is not None:
                voulu, urgent = arbitre.decider(r)
                if voulu != arbitre.bonus:
                    if urgent or voulu < arbitre.bonus:
                        self._bonus_voulu = voulu        # appliqué entre deux jetons si une réponse est en cours
                    pret = False
                    with self._cond:
                        if self._auto is arbitre and not self._arret:
                            pret = (not self._en_generation and self._en_file == 0) if voulu < arbitre.bonus \
                                else self._calme(DELAI_AUTO)
                    if pret:
                        self._entrer()
                        try:
                            if self._auto is arbitre and voulu != arbitre.bonus:
                                self._appliquer_bonus(arbitre, voulu)
                        finally:
                            self._sortir(generation=False)
            with self._cond:
                if self._arret or self._auto is not arbitre:
                    return
                self._cond.wait(pression.PERIODE_BONUS_S if arbitre.bonus > 0 else pression.PERIODE_S)

    def _bonus_en_cours(self) -> None:
        """(pendant une réponse, verrou tenu) Une descente demandée par le fil « memoire-auto » : faite tout de suite."""
        voulu, arbitre = self._bonus_voulu, self._auto
        if voulu is None or arbitre is None:
            return
        if voulu < arbitre.bonus:
            self._appliquer_bonus(arbitre, voulu)
        else:
            self._bonus_voulu = None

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
                **self.reglage.resume(),
                "copie": {"active": self._copie_possible(), **self.reglage_copie.resume()}}

    def _copie_possible(self) -> bool:
        return self.copie_active and bool(getattr(self.modele, "brouillon_copie", False))

    def _index_copie(self, ids: list[int]) -> Copie:
        """L'index des n-grammes du prompt : prolongé si le prompt commence par la suite déjà indexée (requête suivante
        d'une conversation), sinon refait (≈ 10 ms pour 16 000 jetons)."""
        c = self._copie
        if c is None or len(c.ids) > len(ids) or ids[: len(c.ids)] != c.ids:
            c = Copie()
        c.ajouter(ids[len(c.ids):])
        self._copie = c
        return c

    # ---------- verrou du calcul

    socles_intermediaires = True    # generer(…, socle=k) : serveur.py le passe (« lumen_socle » de la requête)

    def _entrer(self, ids: list[int] | None = None, generation: bool = False) -> None:
        """Prend le verrou du calcul. Une lecture de fond (socle préparé au démarrage) cède la place, sauf si `ids`
        commence par le socle qu'elle prépare : la requête l'attend alors (il finit plus vite qu'elle ne le relirait)."""
        prep = self._preparation
        profite = prep is not None and ids is not None and len(ids) > len(prep) and ids[: len(prep)] == prep
        with self._cond:
            self._en_file += 1
            self._attente += 0 if profite else 1
        try:
            self._calcul.acquire()
        finally:
            with self._cond:
                self._en_file -= 1
                self._attente -= 0 if profite else 1
                self._en_generation = self._en_generation or generation

    def _sortir(self, generation: bool = True) -> None:
        with self._cond:
            if generation:
                self._en_generation = False
                self._fin_generation = time.monotonic()
            self._calcul.release()
            self._cond.notify_all()

    def _calme(self, delai: float | None = None) -> bool:
        """(sous self._cond) Aucune requête en cours ni en attente, aucune lecture de fond, depuis `delai` s
        (DELAI_ECRITURE par défaut)."""
        delai = DELAI_ECRITURE if delai is None else delai
        return (not self._en_generation and self._en_file == 0 and self._preparation is None
                and time.monotonic() - self._fin_generation >= delai)

    # ---------- reprise

    def _premiere_frontiere(self, ids: list[int]) -> int | None:
        """Place du socle d'un prompt : sa première frontière de message après le jeton 0 (fin des consignes), si elle
        n'est pas au-delà de SOCLE_MAX jetons ; sinon None."""
        if self.debut_reponse is None:
            return None
        return next((i for i in range(1, min(len(ids), SOCLE_MAX + 1)) if ids[i] == self.debut_reponse), None)

    def _reprendre(self, ids: list[int], images: list) -> Etat:
        fin, self._fin = self._fin, None                 # gardé jusqu'à cette requête seulement
        meilleur, n_max = None, 0                        # (liste, indice) ; jamais == sur un état : tenseurs
        for k, (e, sig) in enumerate(self._instantanes):
            n = e.longueur
            if n <= len(ids) - 1 and n > n_max and ids[:n] == e.ids and sig == signature_images(images, n):
                meilleur, n_max = (self._instantanes, k), n
        for k, e in enumerate(self._socles):
            n = e.longueur
            if n <= len(ids) - 1 and n > n_max and ids[:n] == e.ids and signature_images(images, n) == ():
                meilleur, n_max = (self._socles, k), n
        if fin is not None:
            # Fin de la réponse précédente : reprise si la requête la redonne jeton pour jeton (sans copie : elle ne
            # sert qu'une fois) ; sinon libérée ici, avant tout calcul
            e, sig = fin
            n = e.longueur
            if n <= len(ids) - 1 and n > n_max and ids[:n] == e.ids and sig == signature_images(images, n):
                self.journal(f"reprise à la fin de la réponse précédente : {n} jetons ({n - n_max} de plus que les "
                             f"instantanés)")
                return e
            fin = e = None
        d = self._disque()
        if d is not None:
            e = d.meilleure(ids, self._signature, plus_que=n_max)
            if e is not None and (e.genre == "socle" or e.longueur - n_max >= GAIN_DISQUE) \
                    and signature_images(images, e.longueur) == ():
                lu = self._lire_disque(e, ids)
                if lu is not None and e.genre == "conversation":
                    return lu                            # l'état relu sert tel quel (rien à garder en double)
                if lu is not None:
                    self._socles = [s for s in self._socles if s.ids != lu.ids]
                    self._socles.insert(0, lu)
                    del self._socles[self.max_socles:]
                    meilleur, n_max = (self._socles, 0), e.longueur
        if meilleur is None:
            return self.modele.etat_neuf()
        liste, k = meilleur
        liste.insert(0, liste.pop(k))                    # le plus récemment repris en tête (LRU)
        repris = liste[0]
        return self.modele.copier_etat(repris if liste is self._socles else repris[0])   # l'original reste intact

    def _garder(self, etat: Etat, images: list, copier: bool = True, socle: bool = False) -> Etat:
        """Garde l'état (copié, sauf copier=False) comme instantané, ou comme socle (socle=True, sans image) ; rend
        l'état gardé."""
        sig = signature_images(images, etat.longueur)
        if socle and sig == ():
            self._socles = [e for e in self._socles if e.ids != etat.ids]
            garde = self.modele.copier_etat(etat) if copier else etat
            self._socles.insert(0, garde)
            del self._socles[self.max_socles:]
            return garde
        self._instantanes = [(e, s) for e, s in self._instantanes if (e.ids, s) != (etat.ids, sig)]
        garde = self.modele.copier_etat(etat) if copier else etat
        self._instantanes.insert(0, (garde, sig))
        del self._instantanes[self.max_instantanes:]
        self._borner_octets()
        return garde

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

    # ---------- états sur le disque (cache_disque.py)

    def _signature_disque(self) -> str | None:
        """Ce qui doit être pareil pour relire un état : format, modèle (signature_etat, taille et date de chaque
        morceau du fichier), sources du moteur qui calculent les états, et le « sel » des réglages (mesures). None :
        rien sur le disque pour ce modèle (pas de dossier, ou l'architecture ne sait pas exporter son état)."""
        if self._signature is None:
            if self.dossier_instantanes is None or not callable(getattr(self.modele, "exporter_etat", None)):
                self._signature = ""
            else:
                try:
                    chemin = Path(self.chemin_modele)
                    morceaux = sorted(chemin.parent.glob(chemin.name.replace("-00001-of-", "-*-of-"))) or [chemin]
                    fichiers = ";".join(f"{p.name}:{p.stat().st_size}:{p.stat().st_mtime_ns}" for p in morceaux)
                    sig = getattr(self.modele, "signature_etat", lambda: type(self.modele).__name__)()
                    self._identite = f"{sig}|{fichiers}"
                    sel = str(self.reglages_cache.get("sel") or "")
                    self._signature = f"{FORMAT_ETATS}|{self._identite}|{_signature_sources()}" + (f"|{sel}" if sel
                                                                                                    else "")
                except OSError:
                    self._signature = ""
        return self._signature or None

    def _disque(self) -> CacheDisque | None:
        """Le cache sur le disque (créé à la première demande), ou None (voir _signature_disque)."""
        if self._cache_disque is None and self._signature_disque() is not None:
            r = self.reglages_cache
            # Une conversation : son dernier état et ses jalons (JALONS fichiers de plus au plus)
            fichiers = int(r.get("conversations", CONVERSATIONS_DISQUE)) * (1 + int(r.get("jalons", JALONS)))
            limites = {"socle": (int(r.get("socles", SOCLES_DISQUE)), int(r.get("socles_octets", SOCLES_DISQUE_OCTETS))),
                       "conversation": (fichiers, int(r.get("octets", CONVERSATIONS_DISQUE_OCTETS)))}
            self._cache_disque = CacheDisque(self.dossier_instantanes, limites, journal=self.journal,
                                             espacement=int(r.get("espacement", ESPACEMENT_JALONS)),
                                             jalons=int(r.get("jalons", JALONS)))
            self._cache_disque.charger()
            # Anciens socles (.npz, format « socle-1 ») : illisibles par ce code, effacés
            for f in self.dossier_instantanes.glob("socle-*.npz"):
                f.unlink(missing_ok=True)
        return self._cache_disque

    def etat_cache_disque(self) -> dict | None:
        """Ce que /props annonce du cache sur le disque (lumen_cache_disque), ou None s'il n'y en a pas."""
        d = self._disque()
        if d is None:
            return None
        sortie = d.stats()
        with self._cond:
            sortie["en_attente"] = [{"genre": t.genre, "jetons": len(t.ids)} for t in self._file]
        sortie["valides"] = len(d.entrees(self._signature))
        return sortie

    def _lire_disque(self, e, ids: list[int]) -> Etat | None:
        """L'état d'une entrée du disque (jetons revérifiés), ou None (fichier abîmé : effacé)."""
        t0 = time.perf_counter()
        try:
            tableaux, meta = self._cache_disque.lire(e)
            etat = self.modele.importer_etat(tableaux, meta)
            etat.ids = list(ids[: e.longueur])
            if etat.longueur != e.longueur or etat.ids != e.ids.tolist():
                raise ValueError(f"longueur {etat.longueur} pour {e.longueur} jetons")
        except Exception as x:                           # fichier abîmé ou d'un autre format : relu normalement
            self.journal(f"état illisible sur le disque ({e.fichier.name}) : {x}")
            self._cache_disque.retirer(e)
            return None
        dt = time.perf_counter() - t0
        if e.genre == "socle":
            self.journal(f"socle relu sur le disque : {e.longueur} jetons en {dt:.2f} s")
        else:
            self.journal(f"conversation relue sur le disque : {e.longueur} jetons ({e.octets / 2**30:.2f} Gio) en "
                         f"{dt:.2f} s")
        return etat

    def _a_ecrire(self, genre: str, etat: Etat) -> None:
        """Met un état dans la file des écritures (fil « cache-disque », au calme). Un état de conversation remplace
        ceux de la même conversation encore en attente ; au plus EN_ATTENTE_MAX conversations attendent."""
        d = self._disque()
        if d is None:
            return
        delai = DELAI_JALON
        if genre == "conversation":
            esp = int(self.reglages_cache.get("espacement", ESPACEMENT_JALONS))
            ecrit = d.meilleure(list(etat.ids) + [-1], self._signature, genres=("conversation",))
            if esp <= 0 or (ecrit is not None and ecrit.longueur // esp >= etat.longueur // esp):
                delai = None                             # pas un jalon : au calme (DELAI_ECRITURE)
        t = _Tache(genre, etat, delai)
        with self._cond:
            if self._arret:
                return
            if genre == "conversation":
                n = len(t.ids)
                self._file = [x for x in self._file if not (x.genre == "conversation" and len(x.ids) <= n
                                                            and t.ids[: len(x.ids)] == x.ids)]
                conv = [x for x in self._file if x.genre == "conversation"]
                for x in conv[: max(0, len(conv) - EN_ATTENTE_MAX + 1)]:
                    self._file.remove(x)
                    self.journal(f"cache disque : état de {len(x.ids)} jetons abandonné (une autre conversation)")
            elif any(x.genre == genre and x.ids == t.ids for x in self._file):
                return
            self._file.append(t)
            if self._ecrivain is None or not self._ecrivain.is_alive():
                self._ecrivain = threading.Thread(target=self._ecrire_en_fond, daemon=True, name="cache-disque")
                self._ecrivain.start()
            self._cond.notify_all()

    def _attendre_calme(self, delai: float | None = None) -> None:
        """Pendant une écriture : pause tant qu'une requête calcule ou attend (le SSD sert aux experts) ; à l'arrêt,
        aucune pause, mais Abandon passé ARRET_MAX."""
        with self._cond:
            while not self._arret and not self._calme(delai):
                self._cond.wait(0.1)
        if self._arret and time.monotonic() > self._limite_arret:
            raise Abandon()

    def _verrou_ou_abandon(self) -> None:
        """Le verrou du calcul ; à l'arrêt, une seconde au plus (une génération encore en cours n'est pas attendue :
        l'arrêt ne s'allonge pas), sinon Abandon."""
        if self._arret:
            if not self._calcul.acquire(timeout=max(0.0, min(1.0, self._limite_arret - time.monotonic()))):
                raise Abandon()
        else:
            self._calcul.acquire()

    def _materialiser(self, a) -> np.ndarray:
        """Un tableau (MLX ou NumPy) en NumPy contigu, sous le verrou du calcul (MLX : rien ne calcule en même temps)."""
        self._verrou_ou_abandon()
        try:
            return np.ascontiguousarray(np.asarray(a))
        finally:
            self._calcul.release()

    def _ecrire_en_fond(self) -> None:
        """Fil « cache-disque » : écrit les états de la file, au calme (socles d'abord), jusqu'à l'arrêt."""
        while True:
            with self._cond:
                while True:
                    pretes = [x for x in self._file if self._arret or self._calme(x.delai)]
                    if pretes or (self._arret and not self._file):
                        break
                    self._cond.wait(0.1 if self._file else None)
                if not self._file:
                    return
                t = next((x for x in pretes if x.genre == "socle"), pretes[0])
                self._file.remove(t)
            try:
                self._ecrire_etat(t)
            except Abandon:
                self.journal(f"cache disque : écriture de {len(t.ids)} jetons abandonnée (arrêt)")
            except Exception as x:                       # le moteur continue sans cet état
                self.journal(f"cache disque : état de {len(t.ids)} jetons non écrit : {x}")

    def _ecrire_etat(self, t: _Tache) -> None:
        d = self._disque()
        self._verrou_ou_abandon()
        try:
            try:
                tableaux, meta = self.modele.exporter_etat(t.etat, numpy=False)
            except TypeError:                            # architecture sans l'option : tableaux NumPy d'un coup
                tableaux, meta = self.modele.exporter_etat(t.etat)
        finally:
            self._calcul.release()
        t0 = time.perf_counter()
        e = d.ecrire(t.genre, self._signature, self._identite, t.ids, tableaux, meta,
                     attendre=lambda: self._attendre_calme(t.delai), materialiser=self._materialiser)
        if e is not None:
            self.journal(f"cache disque : {t.genre} de {e.longueur} jetons écrit ({e.octets / 2**30:.2f} Gio) en "
                         f"{time.perf_counter() - t0:.2f} s (disque {e.entete.get('disque_s', 0):.2f} s)")

    def fermer(self, delai: float = ARRET_MAX) -> dict:
        """Arrêt du moteur : plus de lecture de fond ; les écritures en attente sont finies sans attendre le calme,
        `delai` secondes au plus (au-delà, abandonnées : rien de faux sur le disque). Rend {ecrits, duree_s}."""
        t0 = time.monotonic()
        d = self._cache_disque
        avant = d.ecrits if d is not None else 0
        with self._cond:
            self._arret = True
            self._limite_arret = t0 + delai
            attente = len(self._file)
            self._cond.notify_all()
        if self._ecrivain is not None:
            self._ecrivain.join(delai + 1)
        ecrits = (d.ecrits - avant) if d is not None else 0
        dt = time.monotonic() - t0
        if attente or ecrits:
            self.journal(f"arrêt : {ecrits} état(s) écrit(s) sur le disque en {dt:.1f} s ({attente} en attente)")
        return {"ecrits": ecrits, "duree_s": round(dt, 2)}

    # ---------- socles préparés au démarrage

    def preparer_socles(self, nombre: int | None = None) -> int:
        """À lancer dans un fil une fois le serveur prêt : relit EN FOND les socles périmés du disque (même modèle,
        sources du moteur modifiées), les plus récemment servis d'abord, `nombre` au plus (SOCLES_A_PREPARER) ; les
        garde en mémoire (SOCLES) et les écrit sur le disque. Une vraie requête passe devant (voir _entrer). Rend le
        nombre de socles préparés."""
        nombre = int(self.reglages_cache.get("preparer", SOCLES_A_PREPARER) if nombre is None else nombre)
        d = self._disque()
        if d is None or nombre <= 0:
            return 0
        valides = {e.ids.tobytes() for e in d.entrees(self._signature, "socle")}
        perimes = [e for e in d.entrees(genre="socle") if e.modele == self._identite and e.signature != self._signature]
        for e in [e for e in perimes if e.ids.tobytes() in valides]:
            d.retirer(e)                                 # déjà refait
        perimes = [e for e in perimes if e.ids.tobytes() not in valides][:nombre]
        # Du plus court au plus long : la partie stable des consignes d'un mode (socle intermédiaire) d'abord, puis la
        # fin de ses consignes repart d'elle (_lire_en_fond reprend le plus long socle déjà prêt qui la commence)
        perimes.sort(key=lambda e: e.longueur)
        faits = 0
        for e in perimes:
            if self._arret:
                break
            ids = e.ids.tolist()
            if any(s.ids == ids for s in self._socles) or any(np.array_equal(x.ids, e.ids)
                                                              for x in d.entrees(self._signature, "socle")):
                d.retirer(e)                             # refait entre-temps par une vraie requête
                continue
            etat = self._lire_en_fond(ids)
            if etat is None:
                continue
            d.retirer(e)
            valides.add(e.ids.tobytes())
            faits += 1
            self._a_ecrire("socle", etat)
        return faits

    def _lire_en_fond(self, ids: list[int], essais: int = 3) -> Etat | None:
        """Lit `ids` depuis un état neuf, au calme, et garde le résultat comme socle ; None si interrompu `essais` fois
        (une requête passe devant à chaque fois) ou à l'arrêt."""
        for _ in range(essais):
            with self._cond:
                while not self._arret and not self._calme(DELAI_PREPARATION):
                    self._cond.wait(0.5)
                if self._arret:
                    return None
                self._preparation = list(ids)
            self._calcul.acquire()
            interruptible = self.modele.regler_interruption(lambda: self._attente > 0 or self._arret)
            t0 = time.perf_counter()
            try:
                if self._attente:
                    continue
                base = max((s for s in self._socles if s.longueur < len(ids) and ids[: s.longueur] == s.ids),
                           key=lambda s: s.longueur, default=None)
                etat = self.modele.etat_neuf() if base is None else self.modele.copier_etat(base)
                for i in range(etat.longueur, len(ids), MORCEAU):
                    self.modele.avancer(ids[i : i + MORCEAU], etat)
                garde = self._garder(etat, [], copier=True, socle=True)     # copie calculée : rien de paresseux
                self.journal(f"socle préparé en fond : {len(ids)} jetons en {time.perf_counter() - t0:.1f} s"
                             + (f" (repris de {base.longueur})" if base is not None else "")
                             + ("" if interruptible else " (sans interruption possible)"))
                return garde
            except LectureInterrompue:
                self.journal(f"socle en préparation ({len(ids)} jetons) : "
                             + ("arrêt du moteur" if self._arret else "une requête passe devant")
                             + f" après {time.perf_counter() - t0:.1f} s")
            finally:
                self.modele.regler_interruption(None)
                with self._cond:
                    self._preparation = None
                    self._calcul.release()
                    self._cond.notify_all()
        return None

    # ---------- arène élastique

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
                images: list | None = None, injection=None, socle: int | None = None) -> Iterator[int]:
        """images : les images placées du prompt (vision/, voir l'en-tête), ou None pour du texte. injection : fonction
        appelée entre deux jetons, qui rend des jetons à imposer (voir l'en-tête), ou None. socle : place (en jetons)
        d'un socle intermédiaire (fin de la partie stable des consignes : « lumen_socle », serveur.py), ou None."""
        self._entrer(ids, generation=True)
        try:
            yield from self._generer(ids, max_jetons, ech, arret, images, injection, socle)
        finally:
            self._sortir()

    def _generer(self, ids, max_jetons, ech, arret, images, injection, socle_demande) -> Iterator[int]:
        t0 = time.perf_counter()
        if self._bonus_voulu is not None:
            self._bonus_en_cours()
        images = list(images or [])
        etat = self._reprendre(ids, images)
        self.reutilises = etat.longueur
        # Contexte long (Flash-Next) : l'arène des experts fait de la place avant la lecture, ou la reprend ; la place
        # réservée est celle du prompt et d'un bloc de réponse (contexte.reservation), un bloc de plus si la réponse
        # s'allonge (voir la boucle plus bas), jamais le contexte entier d'avance
        reserve = self._reserver(reservation(len(ids), max_jetons, self.contexte), len(ids),
                                 len(ids) - etat.longueur, agrandir=True)
        # Points de sauvegarde : juste avant une frontière de message (« <|im_start|> » chez Qwen). La requête suivante
        # d'une conversation reprend au début de la réponse de celle-ci (la dernière frontière) : l'historique se
        # réécrit à l'identique d'un tour à l'autre. Plus, pour une nouvelle conversation, la fin des consignes (la
        # première frontière : un socle) et la fin de leur partie stable (socle intermédiaire, « lumen_socle »).
        # Plus, si le DERNIER message est vide (le préchauffage de Lumen : l'historique puis un message vide de
        # l'utilisateur), la frontière juste avant lui : c'est là que la vraie requête reprendra. Sans elle, un
        # préchauffage qui relisait toute une conversation (son instantané évincé) ne servait à rien : la requête
        # repartait de la fin des consignes (séance rejouée du 08/12/2026, econome : 117 s de préchauffage, puis 235 s
        # de relecture pour la vraie requête). Le dernier message est alors lu seul, « à la demande » (≈ 5 jetons).
        # Jusqu'au 11/12/2026, la première frontière après la reprise était gardée aussi : en econome (2 instantanés),
        # une requête qui en ajoutait deux évinçait celui qu'elle venait de reprendre (requête de correction du code :
        # le message suivant relisait 1 875 jetons au lieu de 87, scripts/test-prefixe.mjs).
        coupures, socles, vide, derniere = [], set(), None, None
        if self.debut_reponse is not None:
            frontieres = [i for i in range(etat.longueur + 1, len(ids)) if ids[i] == self.debut_reponse]
            coupures = frontieres[-1:]
            derniere = frontieres[-1] if frontieres else None
            if len(frontieres) >= 2 and frontieres[-1] - frontieres[-2] <= MESSAGE_VIDE:
                vide = frontieres[-2]
                coupures.append(vide)
            premiere = self._premiere_frontiere(ids)
            if premiere is not None and premiere > etat.longueur:
                socles.add(premiere)
        if socle_demande is not None and etat.longueur < int(socle_demande) < len(ids) \
                and SOCLE_MIN <= int(socle_demande) <= SOCLE_MAX and signature_images(images, int(socle_demande)) == ():
            socles.add(int(socle_demande))
        coupures = sorted(set(coupures) | socles)
        gardes: dict[int, Etat] = {}                     # point → état gardé par cette requête

        def garder(e: Etat, c: int, copier: bool = True) -> None:
            gardes[c] = self._garder(e, images, copier=copier, socle=c in socles)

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
                    garder(copie, debut + c, copier=False)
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
                garder(etat, etat.longueur)
            for c in [c for c in apres_coup if c <= etat.longueur]:
                apres_coup.remove(c)
                if c < len(ids) and self._tronquable(etat.longueur, c):
                    garder(self.modele.tronquer(etat, c), c, copier=False)
        if logits is None:                               # tout le prompt était déjà lu (cas rare) : relire le dernier
            raise ValueError("prompt vide après reprise")
        self.journal(f"prompt : {len(ids)} jetons dont {self.reutilises} repris, lu en {time.perf_counter() - t0:.1f} s")
        # Sur le disque, au calme : les socles neufs, et l'état d'où repartira la requête suivante de cette
        # conversation (avant le message vide d'un préchauffage, sinon le début de la réponse)
        for c in sorted(socles):
            if c in gardes:
                self._a_ecrire("socle", gardes[c])
        utile = gardes.get(vide if vide is not None else derniere)
        if utile is not None and utile.longueur not in socles and signature_images(images, utile.longueur) == ():
            base = max((s.longueur for s in self._socles if s.longueur <= utile.longueur
                        and utile.ids[: s.longueur] == s.ids), default=0)
            if utile.longueur - base >= ECART_DISQUE:
                self._a_ecrire("conversation", utile)

        rng = np.random.default_rng(ech.graine)
        t1, n = time.perf_counter(), 0
        tete = self.tete_mtp(ech)
        reg = self.reglage
        if tete is not None:
            reg.debut_requete()                           # temps remesurés à chaque requête (speculation.py)
        avant = (reg.proposes, reg.acceptes)
        # Brouillon par copie (copie.py) : avec la tête MTP (même vérification exacte), si l'architecture le permet
        index_copie = self._index_copie(ids) if tete is not None and self._copie_possible() else None
        rc = self.reglage_copie
        avant_copie = (rc.proposes, rc.acceptes)
        capacite = min(self.contexte, int(getattr(self.modele, "capacite_max", 0) or self.contexte))
        fin_naturelle = False
        try:
            z = derniere_ligne(logits)
            while n < max_jetons:
                if not np.isfinite(z).all():
                    # Calcul faux (NaN, infini) : on s'arrête plutôt que d'écrire « !!!! » (le jeton 0 répété)
                    self.journal("ERREUR : probabilités invalides (NaN) : réponse arrêtée")
                    break
                suivant = choisir(z, ech, rng)
                impose = False
                while True:                               # suivant : choisi, pas encore lu par etat
                    n += 1
                    fin_naturelle = suivant in arret      # (le serveur s'arrête au jeton d'arrêt : noté avant)
                    if index_copie is not None:
                        index_copie.ajouter((suivant,))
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
                        fin_naturelle = False
                        for t in forces:
                            n += 1
                            if index_copie is not None:
                                index_copie.ajouter((t,))
                            yield t
                        impose = True
                        break
                    if self._bonus_voulu is not None:
                        self._bonus_en_cours()          # réglage « auto » : la mémoire du Mac manque, l'arène rend
                    if reserve is not None and reserve < self.contexte and etat.longueur + MARGE_RESERVE >= reserve:
                        # La réponse arrive au bout de la place réservée : un bloc de plus. Entre deux jetons, rien ne lit
                        # l'arène ; elle ne fait ici que de la place (sous la pression du plafond), jamais l'inverse.
                        # L'instantané de ce prompt est déjà pris : compté dans les octets gardés (jetons_prompt 0)
                        reserve = self._reserver(reservation(etat.longueur, max_jetons - n, self.contexte), 0, 0,
                                                 agrandir=False)
                    limite = min(max_jetons - n - 1, capacite - etat.longueur - 2)
                    if getattr(ech, "brouillon", None) is not None:
                        limite = min(limite, int(ech.brouillon))
                    accord, kc = 0, 0
                    if index_copie is not None and limite >= 1:
                        # Une suite déjà vue se recopie ? Proposée si elle rapporte plus que la tête (ou le jeton seul)
                        suite, accord = index_copie.chercher(min(COPIE_MAX, limite))
                        if suite:
                            kc = rc.choisir(accord, len(suite), reg.temps_verif, reg.debit(limite), limite)
                    ta = time.perf_counter()
                    if kc >= 1:
                        brouillon = suite[:kc]
                    else:
                        k = 0 if tete is None else min(reg.choisir(getattr(ech, "brouillon", None)), limite)
                        if k < 1:
                            break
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
                    if kc >= 1:
                        rc.noter(accord, len(brouillon), len(acceptes))
                        if not chauffe:
                            reg.noter_verif(len(brouillon) + 1, tc - tb)
                    else:
                        reg.noter(len(brouillon), len(acceptes), tb - ta, tc - tb, mesure=not chauffe)
                    for t in acceptes:
                        n += 1
                        fin_naturelle = t in arret
                        if index_copie is not None:
                            index_copie.ajouter((t,))
                        yield t
                        if t in arret or n >= max_jetons:
                            return
                if impose:                                # z : déjà les probabilités après les jetons imposés
                    continue
                if np.isfinite(z).all():                  # jeton par jeton (pas de tête, plus de place, ou n = 0)
                    td = time.perf_counter()
                    z = derniere_ligne(self.modele.avancer([suivant], etat))
                    if tete is not None and not getattr(self.modele, "chauffe", False):
                        reg.noter_pas(time.perf_counter() - td)
        finally:
            if fin_naturelle and n > 1 and etat.longueur > len(ids):
                # Fin de la réponse (voir l'en-tête) : reprise si la requête suivante la redonne jeton pour jeton.
                # Calculée tout de suite : la requête suivante est servie par un autre fil
                tableaux = getattr(etat, "tableaux", None)
                if callable(tableaux):
                    attendre_tableaux(tableaux())
                self._fin = (etat, signature_images(images, etat.longueur))
            dt = time.perf_counter() - t1
            if n > 1 and dt > 0:
                mtp = ""
                if reg.proposes > avant[0]:
                    p, a = reg.proposes - avant[0], reg.acceptes - avant[1]
                    mtp = f" (MTP : {a}/{p} jetons de brouillon acceptés, {100 * a / p:.0f} %)"
                if rc.proposes > avant_copie[0]:
                    p, a = rc.proposes - avant_copie[0], rc.acceptes - avant_copie[1]
                    mtp += f" (copie : {a}/{p} jetons acceptés)"
                self.journal(f"réponse : {n} jetons, {(n - 1) / dt:.1f} jetons/s{mtp}")


def derniere_ligne(logits) -> np.ndarray:
    """La dernière ligne des logits, à nous : sans copie (1 Mo par jeton pour 248 320 jetons) si le tableau NumPy rendu
    possède déjà sa mémoire."""
    if isinstance(logits, np.ndarray) and logits.flags.owndata:
        return logits[-1]
    return np.array(logits[-1])


def attendre_tableaux(tableaux: list) -> None:
    """Calcule tout de suite les tableaux MLX d'un état (rien à faire pour NumPy) : un calcul paresseux reste attaché
    au flux du fil qui l'a créé, et la requête suivante est servie par un autre fil."""
    mx = __import__("sys").modules.get("mlx.core")
    if mx is not None:
        a = [t for t in tableaux if isinstance(t, mx.array)]
        if a:
            mx.eval(a)
