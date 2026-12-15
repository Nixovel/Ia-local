# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Architectures de modèles, écrites UNE fois contre l'interface de calcul F (calcul/interface.py) :
docs/multiplateforme.md § 4.1 et § 4.2. Le générateur ne voit que le protocole Architecture ci-dessous ; le backend
(MLX, ggml, NumPy) ne se voit qu'à travers F.

  Architecture        classe abstraite : charger(gguf, F, plan), etat_neuf(), avancer(ids, etat, images=None)
                      → logits, copier_etat(etat), tronquable(n, c) et tronquer(etat, c) (instantané d'un préfixe
                      pris après coup : caches KV sans récurrence), tête MTP facultative (attribut mtp) et
                      vérification de son brouillon (verifier(ids, etat), retenir(etat, n)) ; drapeau `embeddings` : un
                      encodeur de plongements (classe(nom).embeddings, sans rien charger), qui offre encoder(textes)
                      → (n, dimension) au lieu de générer
  Etat                ce que le générateur attend d'un état de séquence : longueur, ids, copie()
  EtatCouches         un Etat tout fait : un dictionnaire de tenseurs F par couche, copié par F.copier
  TeteMTP             prédiction multi-jetons : brouillons, vérifiés ensuite par avancer
  Plan                plan de placement et réglages de chargement (provisoire : le lot C3 le complète)
  inscrire(*noms)     décorateur : inscrit une classe pour des valeurs de general.architecture
  classe(nom)         la classe inscrite pour `nom`, son module importé à la demande
  ouvrir(gguf, F, plan=None)  l'architecture de ce GGUF, chargée
  connues()           valeurs de general.architecture inscrites ou prévues

Registre : chaque architecture vit dans son module (llama.py, qwen35.py…) et s'y inscrit elle-même ; MODULES dit quel
module importer pour quelle valeur de general.architecture. Rien n'est importé d'avance : ouvrir un modèle Llama
n'importe pas le code de Gemma, et ce module n'importe ni MLX ni ggml.
"""
from __future__ import annotations

import abc
import importlib
import importlib.util
from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence, runtime_checkable

from ..calcul.interface import InterfaceCalcul
from ..catalogue import ModeleNonPrisEnCharge

# general.architecture → module de lumen_moteur/architectures/ (lots A1 à A6 et E1 de la feuille de route)
MODULES: dict[str, str] = {
    "llama": "llama", "qwen2": "llama", "mistral": "llama",           # A1
    "qwen35": "qwen35",                                               # A2
    "qwen35moe": "qwen35moe",                                         # G1 (experts lus sur le SSD)
    "gemma4": "gemma4",                                               # A3
    "qwen3": "qwen3", "qwen3moe": "qwen3", "gemma3": "gemma3",        # A4
    "inkling2_loop": "inkling2",                                      # A5
    "qwen4exp": "qwen4exp",                                           # enveloppe de modele.py (MLX) ; sur F : A6 / P4
    "nomic-bert": "nomic_bert",                                       # E1
    "phi3": "phi3", "mistral3": "mistral3", "deepseek2": "deepseek2",  # A7
    "gpt-oss": "gptoss", "gptoss": "gptoss",                          # A7 (« gptoss » : conversion d'Ollama)
    "deepseek41": "deepseek41",                                       # DeepSeek V4.1 (calcul ggml seulement)
}


class LectureInterrompue(Exception):
    """Une lecture de fond (socle préparé au démarrage, generateur.py) cède la place à une vraie requête : levée entre
    deux couches par une architecture qui sait s'interrompre (Architecture.regler_interruption). L'état passé à
    avancer est alors à moitié mis à jour : l'appelant le jette."""


class ArchitectureInconnue(ModeleNonPrisEnCharge):
    """Aucune classe pour ce general.architecture ; le message, en français, se montre tel quel."""


def rejeu_ggml_permis() -> bool:
    """Lot P3 : jeton de génération (et vérification MTP) rejoué sur F-ggml, sauf LUMEN_GGML_REJEU=0 (comparaisons,
    repli en cas de doute). Lu au chargement du modèle."""
    import os
    return os.environ.get("LUMEN_GGML_REJEU", "").strip().lower() not in ("0", "non", "faux", "false", "no")


# ---------------------------------------------------------------------------------------------------------------
# États

@runtime_checkable
class Etat(Protocol):
    """
    État d'une séquence, tel que generateur.py s'en sert :
      longueur   jetons déjà lus (= position du prochain jeton)
      ids        ces jetons, dans l'ordre (le générateur compare les préfixes pour reprendre une conversation)
      copie()    copie indépendante : avancer sur l'une ne change pas l'autre (instantanés de conversation, retour
                 arrière après un brouillon MTP refusé). Un état récurrent (GDN, convolutions) ne se « rembobine »
                 pas : la copie est le seul moyen de revenir en arrière.
    """

    longueur: int
    ids: list[int]

    def copie(self) -> "Etat":
        ...


def _copier_valeur(F: InterfaceCalcul, v):
    if v is None or isinstance(v, (bool, int, float, str, bytes)):
        return v
    if isinstance(v, (list, tuple)):
        return type(v)(_copier_valeur(F, w) for w in v)
    if isinstance(v, dict):
        return {k: _copier_valeur(F, w) for k, w in v.items()}
    return F.copier(v)                                           # un tenseur du backend


@dataclass
class EtatCouches:
    """
    Etat générique : `couches[l]` est un dictionnaire de la couche l (caches K et V, état S et convolution d'une couche
    GDN…), `extra` l'état hors couches (dernier état caché pour la tête MTP, historique d'une table n-gram…). Les
    tenseurs sont copiés par F.copier, les nombres et les chaînes tels quels.
    """

    F: InterfaceCalcul
    couches: list[dict[str, Any]]
    longueur: int = 0
    ids: list[int] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    def copie(self) -> "EtatCouches":
        F = self.F
        return EtatCouches(F, [_copier_valeur(F, c) for c in self.couches], self.longueur, list(self.ids),
                           _copier_valeur(F, self.extra))


# ---------------------------------------------------------------------------------------------------------------
# Plan de chargement

@dataclass
class Plan:
    """
    Réglages de chargement d'une architecture. Provisoire : le planificateur de placement (lot C3, placement.py) y
    ajoutera la répartition des couches et des experts entre carte graphique, RAM et SSD.
      contexte          jetons de contexte à prévoir (taille des caches KV)
      type_kv           "f16", "f32" ou "q8_0" (F.cache_kv)
      memoire           "rapide" ou "econome" (cache d'experts, instantanés : modele.MODES_MEMOIRE)
      budget_experts_gio  mémoire de l'arène des experts ; None : selon `memoire`
      couches_sur_carte   None : toutes ; sinon les N premières sur la carte, le reste sur le processeur
      experts_sur_cpu     experts calculés sur le processeur, le reste sur la carte
      mtp                 charger la tête MTP (couches « nextn ») si le modèle en a une (lot M1) ; False : ni ses poids
                          ni son cache KV (le serveur la coupe par --mtp non)
      mtp_force           garder la tête MTP même là où elle ne paie pas d'ordinaire (--mtp oui) : sur F-ggml, quand la
                          carte sert et que des couches restent sur le processeur, elle est coupée par défaut (lot P3)
    """

    contexte: int = 32768
    type_kv: str = "f16"
    memoire: str = "rapide"
    budget_experts_gio: float | None = None
    couches_sur_carte: int | None = None
    experts_sur_cpu: bool = False
    mtp: bool = True
    mtp_force: bool = False


# ---------------------------------------------------------------------------------------------------------------
# Protocoles

class TeteMTP(abc.ABC):
    """
    Prédiction multi-jetons (couches « nextn » du GGUF : Qwen3.5, Gemma 4…), pour le décodage spéculatif (lot M1).
    Le générateur choisit `suivant` avec les logits du modèle, demande un brouillon, puis le vérifie en UNE passe :
        brouillon = arch.mtp.proposer(etat, suivant, n)
        logits = arch.verifier([suivant] + brouillon, etat)        # (n + 1, V) : avancer, tous les logits
        … garde le plus long préfixe que le modèle aurait choisi lui-même, k jetons du brouillon …
        arch.retenir(etat, 1 + k)                                  # etat = celui de [suivant] + k jetons acceptés
    En mode déterministe, la sortie est identique avec et sans MTP : seuls les jetons que le modèle aurait choisis
    sont gardés, et l'état retenu est celui qu'aurait donné la lecture jeton par jeton.
    """

    nb_couches: int = 1                       # nextn_predict_layers

    @abc.abstractmethod
    def proposer(self, etat: Etat, suivant: int, n: int = 1) -> list[int]:
        """n jetons de brouillon après `suivant` (le jeton que le modèle vient de choisir, pas encore lu par etat),
        à partir de l'état caché que le dernier avancer a gardé dans etat ; la tête enchaîne sur ses propres
        sorties. Ne change pas l'état logique de etat (une tête peut écrire des lignes de son cache au-delà de ce
        qu'il contient, que la vérification réécrit)."""


class Architecture(abc.ABC):
    """
    Une architecture de modèle, écrite contre F. Cycle de vie :
        arch = classe(gguf.meta["general.architecture"])()
        arch.charger(gguf, F, plan)
        etat = arch.etat_neuf()
        logits = arch.avancer(ids, etat)          # autant de fois que nécessaire
    Après charger, les attributs ci-dessous sont remplis.
    """

    noms: tuple[str, ...] = ()                # valeurs de general.architecture lues par cette classe (inscrire)
    F: InterfaceCalcul
    chemin: str = ""                          # fichier du modèle (morceau 1)
    contexte_max: int = 0                     # longueur de contexte de l'en-tête ({arch}.context_length)
    vocabulaire: int = 0                      # taille du vocabulaire = largeur des logits
    instantanes: int = 4                      # instantanés de conversation que le générateur peut garder
    mtp: TeteMTP | None = None                # tête MTP, si le modèle en a une
    vision: bool = False                      # accepte des images dans avancer
    embeddings: bool = False                  # True : encodeur de plongements (nomic_bert.py, lot E1) : il n'a ni
                                              # génération ni cache KV ; encoder(textes) remplace etat_neuf et avancer
    calcul_interne: bool = False             # True : calcule avec son propre backend, sans F (charger reçoit F=None) ;
                                              # qwen4exp.py, enveloppe de modele.py sur MLX, jusqu'au lot A6
    contexte_extensible: bool = False         # True : ses caches grandissent à la demande (rien n'est pré-alloué
                                              # d'après Plan.contexte) ; sur un Mac (MLX), __main__ peut alors lui
                                              # donner le contexte que permet la mémoire (contexte.py, --contexte auto).
    contexte_defaut_auto: int | None = None   # contexte de « --contexte auto » pour une archi NON extensible (caches
                                              # pré-alloués) qui tient bien plus que CONTEXTE_DEFAUT pour peu de
                                              # mémoire (deepseek41). None : CONTEXTE_DEFAUT. Borné au context_length
                                              # du modèle ; LUMEN_CONTEXTE=<n> (--contexte <n>) passe devant.
                                              # qwen4exp et qwen35 ; les autres gardent 32 768 (gemma4 pré-alloue)
    octets_instantanes: int | None = None     # budget des instantanés de conversation en octets (generateur.py),
                                              # donné par __main__ avec le contexte ; None : pas de budget

    @abc.abstractmethod
    def charger(self, gguf, F: InterfaceCalcul, plan: Plan | None = None) -> None:
        """Lit l'en-tête et les poids du GGUF ouvert `gguf` (gguf.ouvrir) par F.poids, selon `plan` (None : Plan()).
        Refuse un fichier illisible par ArchitectureInconnue ou catalogue.ModeleNonPrisEnCharge, avec la raison en
        français, plutôt que de planter au milieu du calcul."""

    @abc.abstractmethod
    def etat_neuf(self) -> Etat:
        """État d'une séquence vide (longueur 0)."""

    @abc.abstractmethod
    def avancer(self, ids: Sequence[int], etat: Etat, images=None, *, tous_les_logits: bool = False):
        """
        Lit les jetons `ids` (au moins un) à la suite de ce que contient `etat`, met etat à jour (longueur augmentée
        de len(ids), ids prolongés) et rend les logits : ceux du dernier jeton, (1, V), ou de tous, (T, V), si
        tous_les_logits. Les logits sont un np.ndarray float32, ou un objet que np.asarray convertit (F-mlx peut
        rendre un mx.array encore en calcul, pour que la puce travaille pendant que Python avance).
        Découper ids en plusieurs appels donne les mêmes logits qu'un seul appel, aux arrondis près : le générateur
        lit les longs prompts par morceaux et reprend les conversations à partir d'instantanés.
        images : images déjà prétraitées (vision/, lots V1 à V3), placées aux jetons d'image de ids ; None pour du
        texte. Une architecture sans vision refuse des images.
        """

    def copier_etat(self, etat: Etat) -> Etat:
        """Copie indépendante de etat (par défaut etat.copie())."""
        return etat.copie()

    points_en_une_passe: bool = False         # True : avancer_points lit un segment d'un trait en gardant l'état à
                                              # chaque point (qwen4exp sur MLX : les experts de chaque couche ne sont
                                              # lus qu'une fois sur le SSD) ; sinon le générateur coupe la lecture

    def avancer_points(self, ids: Sequence[int], etat: Etat, points: Sequence[int]):
        """Comme avancer(ids, etat), et rend (logits, [état après ids[:c] pour chaque c de points]) : des copies
        indépendantes, aux mêmes nombres (aux arrondis près) que si la lecture avait été coupée à chaque point. Par
        défaut : coupée à chaque point (une passe par morceau), comme le faisait le générateur."""
        copies, fait = [], 0
        logits = None
        for c in sorted({int(c) for c in points if 0 < int(c) < len(ids)}) + [len(ids)]:
            logits = self.avancer(list(ids[fait:c]), etat)
            if c < len(ids):
                copies.append(self.copier_etat(etat))
            fait = c
        return logits, copies

    def regler_interruption(self, interrompre) -> bool:
        """interrompre : fonction sans argument, appelée entre deux couches d'une longue lecture ; si elle rend vrai,
        avancer lève LectureInterrompue (l'état passé est alors à jeter). None : plus d'interruption. Rend False si
        l'architecture ne sait pas s'interrompre (par défaut) : la lecture va alors à son terme."""
        return False

    def tronquable(self, n: int, c: int) -> bool:
        """Vrai si l'état d'une séquence de n jetons peut donner, par tronquer, celui de ses c premiers jetons (0 < c
        ≤ n) : le générateur lit alors un prompt d'un trait et prend ses instantanés après coup, au lieu de couper la
        lecture à chaque frontière de message (une passe de plus à chaque fois). Par défaut non : un état récurrent
        (GDN, convolutions) ne se rembobine pas."""
        return False

    def tronquer(self, etat: Etat, c: int) -> Etat:
        """Copie indépendante de l'état de etat après ses c premiers jetons (seulement si tronquable(longueur, c))."""
        raise NotImplementedError(f"{type(self).__name__} : état non tronquable")

    # ---------- décodage spéculatif (lot M1, voir TeteMTP)

    def verifier(self, ids: Sequence[int], etat: Etat):
        """avancer(ids, etat, tous_les_logits=True) → (len(ids), V), en gardant de quoi revenir ensuite à l'état d'un
        préfixe de ids (retenir). Par défaut : une copie de etat avant la lecture ; une architecture peut faire mieux
        (qwen35 : seuls les états GDN se recalculent, à partir des projections déjà faites)."""
        self._avant_verification = (etat, self.copier_etat(etat), [int(i) for i in ids])
        return self.avancer(ids, etat, tous_les_logits=True)

    def retenir(self, etat: Etat, n: int) -> None:
        """Ramène etat à son état après les n premiers jetons du dernier verifier (1 ≤ n ≤ len(ids)) : exactement
        celui qu'aurait donné avancer(ids[:n]). Par défaut : la copie reprise, puis ces n jetons relus."""
        vu, copie, ids = getattr(self, "_avant_verification", (None, None, []))
        self._avant_verification = None
        if vu is not etat or not 1 <= n <= len(ids):
            raise ValueError("retenir : pas de verifier en cours sur cet état, ou n hors de [1, len(ids)]")
        if n < len(ids):
            vars(etat).update(vars(copie))
            self.avancer(ids[:n], etat)

    def changer_memoire(self, memoire: str) -> dict:
        """Change le réglage de mémoire (« rapide », « econome ») sans recharger ; par défaut, sans effet (seuls les
        modèles à experts lus sur le SSD en ont un)."""
        return {"memoire": memoire, "pris_en_compte": False}

    def fermer(self) -> None:
        """Libère les poids et les arènes (par défaut, rien : le ramasse-miettes s'en charge)."""


# ---------------------------------------------------------------------------------------------------------------
# Registre

_REGISTRE: dict[str, type[Architecture]] = {}


def inscrire(*noms: str):
    """Décorateur : inscrit la classe pour ces valeurs de general.architecture (au moins une)."""
    if not noms:
        raise ValueError("inscrire : au moins une valeur de general.architecture")

    def decorer(cls: type[Architecture]) -> type[Architecture]:
        if not (isinstance(cls, type) and issubclass(cls, Architecture)):
            raise TypeError(f"{cls!r} ne dérive pas d'Architecture")
        for nom in noms:
            autre = _REGISTRE.get(nom)
            if autre is not None and autre is not cls:
                raise ValueError(f"architecture « {nom} » déjà inscrite par {autre.__name__}")
            _REGISTRE[nom] = cls
        cls.noms = tuple(dict.fromkeys(cls.noms + noms))
        return cls

    return decorer


def desinscrire(*noms: str) -> None:
    """Retire ces noms du registre (tests)."""
    for nom in noms:
        _REGISTRE.pop(nom, None)


def classe(nom: str) -> type[Architecture]:
    """La classe de `nom` (general.architecture), son module importé à la première demande."""
    if nom not in _REGISTRE and nom in MODULES:
        chemin = f"{__name__}.{MODULES[nom]}"
        if importlib.util.find_spec(chemin) is None:
            raise ArchitectureInconnue(f"architecture « {nom} » pas encore écrite pour le moteur multiplateforme "
                                       f"(architectures/{MODULES[nom]}.py)")
        importlib.import_module(chemin)
    cls = _REGISTRE.get(nom)
    if cls is None:
        raise ArchitectureInconnue(f"architecture « {nom} » non prise en charge (connues : {', '.join(connues())})")
    return cls


def ouvrir(gguf, F: InterfaceCalcul, plan: Plan | None = None) -> Architecture:
    """L'architecture du GGUF ouvert `gguf` (d'après general.architecture), chargée avec F."""
    nom = gguf.meta.get("general.architecture")
    if not nom:
        raise ArchitectureInconnue("en-tête sans general.architecture : fichier GGUF incomplet")
    arch = classe(str(nom))()
    arch.charger(gguf, F, plan if plan is not None else Plan())
    return arch


def connues() -> list[str]:
    return sorted(set(_REGISTRE) | set(MODULES))


__all__ = ["Architecture", "ArchitectureInconnue", "Etat", "EtatCouches", "MODULES", "Plan", "TeteMTP", "classe",
           "connues", "desinscrire", "inscrire", "ouvrir"]
