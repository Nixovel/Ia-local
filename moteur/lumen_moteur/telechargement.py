# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Téléchargement d'un modèle GGUF depuis Hugging Face, sans Ollama ni bibliothèque extérieure (urllib seulement), sous
Mac, Linux et Windows (le même module sert install.sh et install.ps1 ; docs/multiplateforme.md, § 6 n° 10).

Sources acceptées :
  hf.co/owner/repo:Q4_K_M         syntaxe d'Ollama : le GGUF du dépôt dont le nom contient l'étiquette, casse ignorée ;
                                  un nom où elle forme un mot entier passe avant (« Q2_K » choisit …-Q2_K.gguf, pas
                                  …-Q2_K_L.gguf ni …-UD-Q2_K_XL.gguf). Sans étiquette (ou « latest ») : Q4_K_M s'il
                                  existe, sinon la première de ETIQUETTES présente. « owner/repo:Q4_K_M » marche aussi.
  owner/repo --fichier NOM.gguf   un fichier précis (son chemin dans le dépôt, ou son seul nom) ;
  owner/repo/chemin/NOM.gguf      idem ;
  https://huggingface.co/owner/repo/resolve/main/NOM.gguf    (ou …/blob/…, ou une autre révision que main).
Un GGUF en morceaux (« …-00001-of-00003.gguf ») est pris en entier, et le fichier de vision du dépôt (mmproj) aussi
s'il y en a un : F16, sinon BF16, sinon Q8_0 (option --sans-vision pour s'en passer).

Déroulement :
  1. liste des fichiers : GET {HF}/api/models/{repo}/tree/{révision}?recursive=1 (champs path, size et lfs.oid, le
     SHA-256 des gros fichiers) ;
  2. place sur le disque (shutil.disk_usage) : ce qui reste à télécharger plus MARGE, sinon rien ne commence ;
  3. chaque fichier : GET {HF}/{repo}/resolve/{révision}/{path} (Hugging Face redirige vers son CDN) dans
     « NOM.gguf.part » ; après une coupure, reprise avec « Range: bytes=N- » et nouvel essai après une attente
     croissante. Le SHA-256 est calculé au fil de l'eau et comparé à la fin : un fichier faux est refusé (son .part est
     effacé), un fichier juste est renommé NOM.gguf. Relancer la même commande reprend là où elle s'était arrêtée ;
  4. preparation.preparer : fiche lumen.json à côté du modèle (identifiant = la source demandée, pris en charge par
     le moteur ou non et pourquoi, profil d'experts à faire…), pour que Lumen le propose aussitôt.

Destination par défaut : ~/.lumen/modeles/<nom du modèle en minuscules>/ (la bibliothèque de Lumen).

Progression : une ligne JSON par événement sur la sortie standard. Chaque ligne porte les champs du flux NDJSON de
/api/pull d'Ollama, pour que src/lib/pull.ts serve tel quel : « status » (« pulling manifest », « pulling <empreinte
courte> », « verifying sha256 digest », « writing manifest », « success »), « digest » (sha256:… du fichier en cours),
« total » et « completed » (octets pour l'ensemble des fichiers), « error » en cas d'échec. En plus :
  {"evenement": "liste", "source"}                                   (avant de lire la liste des fichiers)
  {"evenement": "debut", "depot", "revision", "dossier", "fichiers": [{nom, taille, chemin_depot}], "deja"}
  {"evenement": "reprise", "fichier", "octets_fichier"}              (un .part d'une fois précédente est repris)
  {"evenement": "progression", "fichier", "pourcent", "vitesse", "restant_s"}
        vitesse en octets/s (moyenne glissante sur FENETRE s) ; restant_s : secondes restantes estimées (null tant
        que la vitesse est inconnue) ; au plus une ligne toutes les INTERVALLE s
  {"evenement": "nouvel_essai", "fichier", "essai", "attente_s", "raison", "octets_fichier"}   (coupure : on reprend)
  {"evenement": "verification", "fichier", "sha256", "attendu", "ok"}  (empreinte calculée, comparée à celle de HF)
  {"evenement": "preparation"}                                       (écriture de la fiche lumen.json)
  {"evenement": "fini", "chemin", "dossier", "fichiers", "vision", "taille", "duree_s", "etat", "pris_en_charge",
   "raison", "profil", "fiche", "identifiant"}                       (etat, raison… : voir preparation.py)
  {"evenement": "erreur", "error", "message"}                        (message en français, à montrer tel quel)
Code de sortie : 0 si le modèle est là et vérifié, 1 sinon (la dernière ligne porte alors « error »), 130 si
interrompu (Ctrl-C ou arrêt demandé : relancer reprend le téléchargement).

Options des installateurs (install.sh, install.ps1, qui prennent leurs arguments dans scripts/conseil-modele.mjs) :
  --sha256 NOM=EMPREINTE   (répétable) empreinte attendue par le catalogue de Lumen (src/lib/catalogue-moteur.json) :
                           avant tout téléchargement, chaque fichier nommé doit être parmi ceux choisis et avoir cette
                           empreinte dans la liste de Hugging Face, sinon rien ne commence (le dépôt a changé) ; elle
                           sert aussi à vérifier un fichier dont Hugging Face ne donne pas l'empreinte (comparer_attendus).
  --lisible                la progression en clair, en français, pour un terminal (Afficheur) au lieu des lignes JSON :
                           une ligne par étape, et une barre qui se met à jour sur place dans un terminal.

  .venv/bin/python -m lumen_moteur.telechargement hf.co/unsloth/Qwen3-0.6B-GGUF:Q4_K_M
  .venv/bin/python -m lumen_moteur.telechargement unsloth/gemma-3-4b-it-GGUF --fichier gemma-3-4b-it-Q8_0.gguf \\
      --dossier ~/.lumen/modeles/gemma-3-4b
Certificats : contexte_tls, le contexte par défaut de Python, plus (sous Windows) les racines et intermédiaires du
magasin de Windows lus par ssl.enum_certificates ; un certificat refusé arrête tout de suite, sans nouvel essai, avec
un message qui nomme l'hôte (message_certificat).
Variables : HF_TOKEN (jeton Hugging Face, pour les modèles protégés ; envoyé seulement à Hugging Face, jamais au CDN
vers lequel il redirige) ; LUMEN_HF_URL (autre adresse que https://huggingface.co : tests, miroir).
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import re
import shutil
import signal
import ssl
import sys
import time
import urllib.error
import urllib.request
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from urllib.parse import quote, unquote, urlsplit

from . import preparation
from .gguf import morceaux
from .preparation import base_modele, contient_mot, est_vision, nom_propre, rang_vision, taille_lisible, verrouiller

HF = "https://huggingface.co"
HOTES_HF = ("huggingface.co", "www.huggingface.co", "hf.co")
DOSSIER_MODELES = Path("~/.lumen/modeles")
MARGE = 10**9                     # octets laissés libres en plus du modèle (un disque plein gêne tout le système)
BLOC = 1 << 20                    # octets lus et écrits d'un coup
DELAI = 60.0                      # secondes sans recevoir un octet avant de tenir la connexion pour coupée
ESSAIS = 10                       # coupures de suite, sans aucun progrès entre elles, avant d'abandonner
ATTENTE = 2.0                     # attente avant le premier nouvel essai, doublée à chaque échec (MAX_ATTENTE au plus)
MAX_ATTENTE = 120.0
INTERVALLE = 0.5                  # secondes entre deux événements « progression »
FENETRE = 10.0                    # secondes de la moyenne glissante de la vitesse
AGENT = "lumen-moteur/1 (python-urllib)"
# Étiquettes essayées dans l'ordre quand la source n'en donne pas (comme Ollama : Q4_K_M d'abord)
ETIQUETTES = ("Q4_K_M", "Q4_K_S", "Q4_0", "IQ4_XS", "IQ4_NL", "Q5_K_M", "Q5_K_S", "Q6_K", "Q8_0", "Q3_K_M",
              "Q3_K_L", "Q2_K", "BF16", "F16", "F32")
_MORCEAU = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$")
_DEPOT = re.compile(r"^[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*$")
_REESSAYER = (408, 425, 429, 500, 502, 503, 504)       # réponses passagères : on réessaie

Signaleur = Callable[..., None]


def imprimer(evenement: str, **champs) -> None:
    """Un événement = une ligne JSON sur la sortie standard (lue par Lumen)."""
    print(json.dumps({"evenement": evenement, **champs}, ensure_ascii=False), flush=True)


class ErreurTelechargement(Exception):
    """Le téléchargement ne peut pas aboutir ; le message dit pourquoi et quoi faire, en français."""


class _Coupure(Exception):
    """Coupure passagère (réseau, serveur surchargé) : on reprend après une attente (`attente` : imposée par HF)."""

    def __init__(self, raison: str, attente: float | None = None):
        super().__init__(raison)
        self.attente = attente


class _Plage(Exception):
    """Le serveur refuse la reprise demandée (réponse 416) : on repart de zéro."""


@dataclass
class Fichier:
    """Un fichier du dépôt : chemin dans le dépôt, taille en octets, SHA-256 (None hors LFS : petits fichiers)."""
    chemin: str
    taille: int
    sha256: str | None = None

    @property
    def nom(self) -> str:
        return self.chemin.rsplit("/", 1)[-1]

    @property
    def statut(self) -> str:
        """« pulling <empreinte courte> », comme Ollama."""
        return f"pulling {self.sha256[:12] if self.sha256 else self.nom}"

    @property
    def digest(self) -> str | None:
        return f"sha256:{self.sha256}" if self.sha256 else None


@dataclass
class Source:
    """Ce que demande l'utilisateur : un dépôt, une révision, et un fichier ou une étiquette (ou ni l'un ni l'autre)."""
    depot: str
    revision: str = "main"
    chemin: str | None = None          # fichier demandé : chemin dans le dépôt, ou seul nom
    etiquette: str | None = None       # « Q4_K_M » (syntaxe hf.co/owner/repo:Q4_K_M)


@dataclass
class Choix:
    """Ce qui sera téléchargé : les morceaux du modèle (dans l'ordre) et le fichier de vision éventuel."""
    modele: list[Fichier]
    vision: Fichier | None = None

    @property
    def fichiers(self) -> list[Fichier]:
        return self.modele + ([self.vision] if self.vision else [])


# ---------- la source et le choix des fichiers (sans réseau)

def _depot_etiquette(texte: str) -> Source:
    depot, _, etiquette = texte.partition(":")
    etiquette = etiquette.strip()
    return Source(depot.strip().strip("/"), etiquette=None if etiquette.lower() in ("", "latest") else etiquette)


def analyser_source(source: str, fichier: str | None = None, base: str = HF) -> Source:
    """Lit une source (voir l'en-tête du module) ; `fichier` : option --fichier ; `base` : adresse de Hugging Face."""
    s = source.strip()
    hotes = set(HOTES_HF) | {urlsplit(base).netloc.lower()}
    nu = s.split("://", 1)[-1]
    if "://" in s or nu.split("/", 1)[0].lower() in hotes:
        u = urlsplit(s if "://" in s else "https://" + s)
        if u.netloc.lower() not in hotes:
            raise ErreurTelechargement(f"Adresse « {source} » non reconnue : seules les adresses de Hugging Face "
                                       f"(huggingface.co, hf.co) sont acceptées.")
        parties = [unquote(p) for p in u.path.split("/") if p]
        if len(parties) >= 3 and parties[2] in ("resolve", "blob"):
            if len(parties) < 5:
                raise ErreurTelechargement(f"Adresse « {source} » incomplète : il manque le nom du fichier après "
                                           f"/{parties[2]}/<révision>/.")
            src = Source(f"{parties[0]}/{parties[1]}", parties[3], "/".join(parties[4:]))
        elif len(parties) >= 2:
            src = _depot_etiquette("/".join(parties[:2]))           # …/tree/main et la suite sont ignorés
        else:
            raise ErreurTelechargement(f"Adresse « {source} » incomplète : il faut au moins "
                                       f"huggingface.co/<auteur>/<modèle>.")
    else:
        parties = [p for p in s.split("/") if p]
        src = Source("/".join(parties[:2]), chemin="/".join(parties[2:])) if len(parties) > 2 else _depot_etiquette(s)
    if fichier:
        src.chemin = fichier.strip().strip("/")
    if not _DEPOT.match(src.depot):
        raise ErreurTelechargement(
            f"Source « {source} » non reconnue : écrivez par exemple hf.co/unsloth/Qwen3-0.6B-GGUF:Q4_K_M, "
            f"unsloth/Qwen3-0.6B-GGUF --fichier NOM.gguf, ou une adresse https://huggingface.co/…/resolve/main/NOM.gguf.")
    return src


def _note(texte: str, etiquette: str) -> int:
    """2 : l'étiquette est un mot entier du nom ; 1 : elle y est seulement contenue ; 0 : absente (casse ignorée)."""
    if contient_mot(texte, etiquette):
        return 2
    return 1 if etiquette.lower() in texte.lower() else 0


def _grouper(modeles: list[Fichier]) -> dict[str, list[Fichier]]:
    """Fichiers GGUF regroupés par modèle : clé = chemin sans « .gguf » ni « -0000k-of-0000N », morceaux dans l'ordre."""
    groupes: dict[str, list[Fichier]] = {}
    for f in sorted(modeles, key=lambda f: f.chemin):
        groupes.setdefault(f.chemin[: len(f.chemin) - len(f.nom)] + base_modele(f.nom), []).append(f)
    return groupes


def _resume(groupes: dict[str, list[Fichier]]) -> str:
    noms = sorted({cle.rsplit("/", 1)[-1] for cle in groupes})
    return ", ".join(noms[:15]) + (" …" if len(noms) > 15 else "")


def _verifier_complet(groupe: list[Fichier], depot: str) -> None:
    if not _MORCEAU.match(groupe[0].nom):
        return
    attendus = [p.as_posix() for p in morceaux(Path(groupe[0].chemin))]
    presents = {f.chemin for f in groupe}
    manquants = [a.rsplit("/", 1)[-1] for a in attendus if a not in presents]
    if manquants:
        raise ErreurTelechargement(f"Le dépôt {depot} n'a pas tous les morceaux de {base_modele(groupe[0].nom)} "
                                   f"(il manque {', '.join(manquants)}) : impossible d'en faire un modèle complet.")


def _par_etiquette(groupes: dict[str, list[Fichier]], etiquette: str | None, depot: str) -> list[Fichier]:
    if not groupes:
        raise ErreurTelechargement(f"Le dépôt {depot} ne contient aucun fichier GGUF : il n'est sans doute pas au "
                                   f"format GGUF (cherchez une version « …-GGUF » de ce modèle).")
    if etiquette:
        notes = {cle: _note(cle, etiquette) for cle in groupes}
        candidats = [cle for cle, n in notes.items() if n]
        if not candidats:
            raise ErreurTelechargement(f"Aucun fichier GGUF de {depot} ne correspond à l'étiquette « {etiquette} ». "
                                       f"Disponibles : {_resume(groupes)}.")
        return groupes[min(candidats, key=lambda c: (-notes[c], len(c), c))]
    for e in ETIQUETTES:
        entiers = [cle for cle in groupes if _note(cle, e) == 2]
        if entiers:
            return groupes[min(entiers, key=lambda c: (len(c), c))]
    if len(groupes) == 1:
        return next(iter(groupes.values()))
    raise ErreurTelechargement(f"{depot} contient plusieurs modèles GGUF : précisez lequel avec une étiquette "
                               f"(par exemple hf.co/{depot}:Q4_K_M) ou --fichier. Disponibles : {_resume(groupes)}.")


def choisir_vision(fichiers: list[Fichier], principal: Fichier | None = None) -> Fichier | None:
    """Le fichier de vision (mmproj) à prendre avec `principal` : de préférence dans le même dossier du dépôt (sinon à
    la racine), en F16, puis BF16, puis Q8_0, puis le plus petit."""
    visions = [f for f in fichiers if f.nom.lower().endswith(".gguf") and est_vision(f.nom)]
    if not visions:
        return None
    if principal is not None:
        dossier = principal.chemin[: len(principal.chemin) - len(principal.nom)]
        proches = [f for f in visions if f.chemin.startswith(dossier) and "/" not in f.chemin[len(dossier):]]
        visions = proches or [f for f in visions if "/" not in f.chemin] or visions
    return min(visions, key=lambda f: (rang_vision(f.nom), f.taille, f.chemin))


def choisir(fichiers: list[Fichier], chemin: str | None = None, etiquette: str | None = None, vision: bool = True,
            depot: str = "") -> Choix:
    """Les fichiers à télécharger parmi ceux du dépôt : un fichier précis (`chemin`, tous ses morceaux s'il est
    découpé), sinon le modèle qui correspond le mieux à `etiquette` ; plus le fichier de vision si `vision`."""
    ggufs = [f for f in fichiers if f.nom.lower().endswith(".gguf")]
    groupes = _grouper([f for f in ggufs if not est_vision(f.nom)])
    if chemin:
        cible = chemin.strip("/")
        nom = cible.rsplit("/", 1)[-1].lower()
        trouves = [f for f in ggufs if f.chemin == cible] or [f for f in ggufs if f.nom.lower() == nom]
        if not trouves:
            if not nom.endswith(".gguf"):                            # --fichier Q4_K_M : une étiquette, en fait
                return choisir(fichiers, None, cible, vision, depot)
            raise ErreurTelechargement(f"Le fichier « {chemin} » n'est pas dans {depot}. "
                                       f"Modèles GGUF du dépôt : {_resume(groupes) or 'aucun'}.")
        f = trouves[0]
        if est_vision(f.nom):
            return Choix([f])
        groupe = groupes[f.chemin[: len(f.chemin) - len(f.nom)] + base_modele(f.nom)]
    else:
        groupe = _par_etiquette(groupes, etiquette, depot)
    _verifier_complet(groupe, depot)
    return Choix(groupe, choisir_vision(ggufs, groupe[0]) if vision else None)


def comparer_attendus(choix: Choix, attendus: dict[str, str], depot: str) -> None:
    """Empreintes attendues par le catalogue de Lumen (option --sha256, {nom du fichier: SHA-256}) : chaque fichier
    nommé doit être parmi ceux choisis, avec cette empreinte dans la liste de Hugging Face ; sinon le dépôt a changé et
    rien n'est téléchargé. Un fichier dont Hugging Face ne donne pas l'empreinte reçoit celle-ci : il sera vérifié."""
    par_nom = {f.nom: f for f in choix.fichiers}
    for nom, attendu in attendus.items():
        attendu = attendu.strip().lower()
        f = par_nom.get(nom)
        if f is None:
            raise ErreurTelechargement(
                f"{nom}, attendu par le catalogue de Lumen, n'est pas parmi les fichiers choisis dans {depot} "
                f"({', '.join(par_nom) or 'aucun'}) : le dépôt a peut-être changé. Rien n'a été téléchargé.")
        if f.sha256 and f.sha256 != attendu:
            raise ErreurTelechargement(
                f"{nom} n'a pas, sur Hugging Face, l'empreinte SHA-256 attendue par le catalogue de Lumen "
                f"({f.sha256[:12]}… au lieu de {attendu[:12]}…) : le dépôt a peut-être changé. Rien n'a été "
                f"téléchargé.")
        f.sha256 = attendu


def dossier_par_defaut(choix: Choix) -> Path:
    """~/.lumen/modeles/<nom du modèle> : nom du fichier sans « .gguf » ni « -0000k-of-0000N », en minuscules."""
    return DOSSIER_MODELES.expanduser() / nom_propre(base_modele(choix.modele[0].nom))


def verifier_place(dossier: Path, besoin: int, marge: int = MARGE) -> None:
    """Refuse de commencer si le disque de `dossier` n'a pas `besoin` + `marge` octets libres."""
    p = Path(dossier)
    while not p.exists() and p != p.parent:
        p = p.parent
    libre = shutil.disk_usage(p).free
    if libre < besoin + marge:
        raise ErreurTelechargement(
            f"Pas assez de place sur le disque pour ce modèle : il faut {taille_lisible(besoin + marge)} "
            f"({taille_lisible(besoin)} à télécharger et {taille_lisible(marge)} de marge) dans {dossier}, il reste "
            f"{taille_lisible(libre)}. Libérez de la place puis relancez : ce qui est déjà téléchargé sera repris.")


def _sha256(chemin: Path) -> str:
    h = hashlib.sha256()
    with open(chemin, "rb") as f:
        while bloc := f.read(BLOC):
            h.update(bloc)
    return h.hexdigest()


def _deja_present(dossier: Path, f: Fichier) -> int:
    """Octets de `f` déjà sur le disque (fichier fini ou .part d'une fois précédente)."""
    for p in (dossier / f.nom, dossier / f"{f.nom}.part"):
        if p.exists():
            return min(p.stat().st_size, f.taille)
    return 0


# ---------- le réseau

def message_http(code: int, entetes, depot: str, avec_jeton: bool) -> str:
    """Message clair, en français, pour une réponse d'erreur de Hugging Face."""
    erreur = (entetes.get("X-Error-Code") or "") if entetes else ""
    texte = (entetes.get("X-Error-Message") or "") if entetes else ""
    page = f"https://huggingface.co/{depot}"
    if erreur == "GatedRepo" or (code == 403 and "gated" in texte.lower()):
        if avec_jeton:
            return (f"Le modèle {depot} est protégé et votre compte Hugging Face n'y a pas encore accès : ouvrez {page}, "
                    f"acceptez ses conditions d'utilisation, puis relancez.")
        return (f"Le modèle {depot} est protégé : Hugging Face demande d'accepter ses conditions d'utilisation avant de "
                f"le télécharger. Ouvrez {page}, connectez-vous et acceptez-les, créez un jeton d'accès "
                f"(https://huggingface.co/settings/tokens), mettez-le dans la variable HF_TOKEN, puis relancez.")
    if erreur == "RevisionNotFound":
        return f"La révision demandée n'existe pas dans le modèle {depot}."
    if erreur == "EntryNotFound":
        return f"Ce fichier n'existe pas (ou plus) dans le modèle {depot} : relancez pour reprendre la liste à jour."
    if code in (401, 404):
        if avec_jeton and code == 401:
            return (f"Hugging Face refuse le jeton HF_TOKEN, ou le modèle {depot} est privé : vérifiez le jeton et le "
                    f"nom du modèle ({page}).")
        return (f"Le modèle {depot} est introuvable sur Hugging Face : vérifiez son nom sur {page}. S'il est privé, "
                f"donnez un jeton d'accès dans la variable HF_TOKEN.")
    return f"Hugging Face a répondu {code} pour le modèle {depot}{' : ' + texte if texte else ''}."


def _raison(e: BaseException) -> str:
    return str(e) or type(e).__name__


def contexte_tls(systeme: str | None = None, magasin: Callable | None = None) -> ssl.SSLContext:
    """Contexte TLS des téléchargements : ssl.create_default_context() (vérification du certificat et du nom d'hôte,
    racines du système : Mac et Linux inchangés). Sous Windows (`systeme` : sys.platform par défaut), les racines
    (« ROOT ») et les intermédiaires (« CA ») du magasin de certificats de Windows y sont en plus chargés un par un,
    avec la bibliothèque standard (ssl.enum_certificates, ou `magasin` pour les tests) : ceux qui servent à
    l'authentification d'un serveur, encodés en X.509 ; un certificat illisible ou un magasin fermé est sauté sans
    faire échouer le reste.
    Limite : seules les racines déjà PRÉSENTES dans le magasin sont lues. Un Windows neuf ne l'y installe qu'à la
    demande, quand Windows lui-même vérifie un site : install.ps1 le fait pour Hugging Face et ses serveurs de fichiers
    (« Certificats »), et un refus de certificat est dit tout de suite (message_certificat), sans nouvel essai."""
    contexte = ssl.create_default_context()
    if (systeme or sys.platform) not in ("win32", "Windows"):
        return contexte
    lire = magasin or getattr(ssl, "enum_certificates", None)
    if lire is None:
        return contexte
    serveur = ssl.Purpose.SERVER_AUTH.oid
    for nom in ("ROOT", "CA"):
        try:
            certificats = list(lire(nom))
        except OSError:                                   # PermissionError compris : magasin fermé
            continue
        for certificat, codage, confiance in certificats:
            if codage != "x509_asn" or not (confiance is True or serveur in (confiance or ())):
                continue
            try:
                contexte.load_verify_locations(cadata=certificat)
            except (ssl.SSLError, ValueError):            # certificat abîmé : les autres suffisent
                pass
    return contexte


def message_certificat(url: str, e: ssl.SSLCertVerificationError) -> str:
    """Message clair, en français, pour un certificat refusé (rien n'a été envoyé ni téléchargé)."""
    hote = urlsplit(url).hostname or url
    detail = getattr(e, "verify_message", "") or _raison(e)
    conseil = ("Sous Windows, un système neuf n'installe ses certificats racines qu'à la demande : ouvrez une fois "
               f"https://{hote} dans Edge (ou relancez l'installation de Lumen), puis relancez. "
               if sys.platform == "win32" else "")
    return (f"Le certificat de {hote} est refusé ({detail}) : la connexion n'est pas sûre, rien n'a été téléchargé. "
            f"{conseil}Vérifiez aussi la date et l'heure de l'ordinateur, et qu'aucun proxy ou antivirus n'intercepte "
            f"les connexions.")


def _attente_imposee(entetes) -> float | None:
    """En-tête Retry-After (en secondes) d'une réponse 429/503, s'il y en a un."""
    try:
        return min(MAX_ATTENTE, max(0.0, float(entetes.get("Retry-After"))))
    except (TypeError, ValueError, AttributeError):
        return None


class _Redirections(urllib.request.HTTPRedirectHandler):
    """Suit les redirections (Hugging Face → son CDN) en gardant « Range », mais n'envoie le jeton qu'au même hôte.
    `vers` : la dernière adresse vers laquelle on a été redirigé (pour nommer l'hôte d'un certificat refusé)."""

    vers: str | None = None

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        nouvelle = super().redirect_request(req, fp, code, msg, headers, newurl)
        if nouvelle is not None and urlsplit(newurl).netloc.lower() != urlsplit(req.full_url).netloc.lower():
            nouvelle.remove_header("Authorization")
        if nouvelle is not None:
            self.vers = newurl
        return nouvelle


class _Part:
    """Le fichier « .part » en cours : octets écrits et SHA-256 de ces octets, toujours d'accord avec le disque."""

    def __init__(self, sortie, nom: str):
        self.sortie, self.nom, self.h, self.ecrit = sortie, nom, hashlib.sha256(), 0

    def ecrire(self, bloc: bytes) -> None:
        try:
            self.sortie.write(bloc)
        except OSError as e:
            raise ErreurTelechargement(f"Écriture impossible de {self.nom} ({e.strerror or e}) : disque plein ou "
                                       f"débranché ? Relancez une fois réglé, le téléchargement reprendra.") from None
        self.h.update(bloc)
        self.ecrit += len(bloc)

    def vider(self, synchro: bool = False) -> None:
        try:
            self.sortie.flush()
            if synchro:
                os.fsync(self.sortie.fileno())
        except OSError as e:
            raise ErreurTelechargement(f"Écriture impossible de {self.nom} ({e.strerror or e}).") from None

    def recommencer(self) -> None:
        self.vider()
        self.sortie.truncate(0)
        self.sortie.seek(0, os.SEEK_END)
        self.h, self.ecrit = hashlib.sha256(), 0


class Telechargeur:
    """Un téléchargement : réglages de robustesse et suivi de la progression (événements envoyés à `signaler`)."""

    def __init__(self, signaler: Signaleur = imprimer, base: str | None = None, jeton: str | None = None,
                 attente: float = ATTENTE, essais: int = ESSAIS, delai: float = DELAI, marge: int = MARGE,
                 intervalle: float = INTERVALLE, contexte: ssl.SSLContext | None = None):
        self.signaler = signaler
        self.base = (base or os.environ.get("LUMEN_HF_URL") or HF).rstrip("/")
        self.jeton = (os.environ.get("HF_TOKEN") or "").strip() if jeton is None else jeton
        self.attente, self.essais, self.delai, self.marge, self.intervalle = attente, essais, delai, marge, intervalle
        tls = urllib.request.HTTPSHandler(context=contexte or contexte_tls())   # magasin de Windows (contexte_tls)
        self._redirections = _Redirections()
        self.ouvreur = urllib.request.build_opener(self._redirections, tls)
        self.total = 0
        self.octets: dict[str, int] = {}             # octets sur le disque, par fichier
        self._mesures: deque = deque()               # (instant, octets) pour la vitesse
        self._dernier = 0.0

    def _fait(self) -> int:
        return sum(self.octets.values())

    def _signal(self, evenement: str, status: str, f: Fichier | None = None, **champs) -> None:
        """Un événement, avec les champs de /api/pull d'Ollama : status, digest, total, completed."""
        if f is not None and f.digest:
            champs.setdefault("digest", f.digest)
        if self.total:
            champs.setdefault("total", self.total)
            champs.setdefault("completed", self._fait())
        self.signaler(evenement, status=status, **champs)

    # --- requêtes

    def _ouvrir(self, url: str, entetes: dict, depot: str):
        req = urllib.request.Request(url, headers={"User-Agent": AGENT, **entetes})
        if self.jeton:
            req.add_header("Authorization", f"Bearer {self.jeton}")
        self._redirections.vers = None
        try:
            return self.ouvreur.open(req, timeout=self.delai)
        except urllib.error.HTTPError as e:
            code, entetes_rep = e.code, e.headers
            e.close()
            if code == 416:
                raise _Plage() from None
            if code in _REESSAYER:
                raise _Coupure(f"Hugging Face a répondu {code}", _attente_imposee(entetes_rep)) from None
            raise ErreurTelechargement(message_http(code, entetes_rep, depot, bool(self.jeton))) from None
        except urllib.error.URLError as e:
            if isinstance(e.reason, ssl.SSLCertVerificationError):     # réessayer n'y changerait rien
                raise ErreurTelechargement(message_certificat(self._redirections.vers or url, e.reason)) from None
            raise _Coupure(f"connexion impossible ({_raison(e.reason)})") from None
        except ssl.SSLCertVerificationError as e:
            raise ErreurTelechargement(message_certificat(self._redirections.vers or url, e)) from None
        except (OSError, http.client.HTTPException) as e:
            raise _Coupure(f"connexion coupée ({_raison(e)})") from None

    def _avec_essais(self, faire, quoi: str):
        echecs = 0
        while True:
            try:
                return faire()
            except _Coupure as e:
                echecs += 1
                if echecs > self.essais:
                    raise ErreurTelechargement(f"{quoi} : abandon après {echecs} échecs de suite ({e}). Vérifiez la "
                                               f"connexion Internet, puis relancez.") from None
                attente = e.attente if e.attente is not None else min(MAX_ATTENTE, self.attente * 2 ** (echecs - 1))
                self._signal("nouvel_essai", "pulling manifest", fichier=None, essai=echecs,
                             attente_s=round(attente, 2), raison=str(e), octets_fichier=0)
                time.sleep(attente)

    def lister(self, depot: str, revision: str = "main") -> list[Fichier]:
        """Tous les fichiers du dépôt (sous-dossiers compris), avec taille et SHA-256 (LFS)."""
        url = f"{self.base}/api/models/{depot}/tree/{quote(revision, safe='')}?recursive=1"
        fichiers: list[Fichier] = []
        while url:
            def page(url=url):
                with self._ouvrir(url, {"Accept": "application/json"}, depot) as rep:
                    try:
                        brut = rep.read()
                    except (OSError, http.client.HTTPException) as e:
                        raise _Coupure(f"connexion coupée ({_raison(e)})") from None
                    return brut, rep.headers.get("Link", "")
            brut, lien = self._avec_essais(page, f"Liste des fichiers de {depot}")
            try:
                entrees = json.loads(brut)
            except ValueError:
                entrees = None
            if not isinstance(entrees, list):
                raise ErreurTelechargement(f"Réponse illisible de Hugging Face pour la liste des fichiers de {depot}.")
            for e in entrees:
                if not isinstance(e, dict) or e.get("type") != "file" or not e.get("path"):
                    continue
                lfs = e.get("lfs") or {}
                sha = lfs.get("oid")
                fichiers.append(Fichier(str(e["path"]), int(e.get("size") or lfs.get("size") or 0),
                                        sha.lower() if isinstance(sha, str) else None))
            m = re.search(r'<([^>]+)>\s*;\s*rel="?next"?', lien or "")
            url = m.group(1) if m and urlsplit(m.group(1)).netloc == urlsplit(self.base).netloc else None
        return fichiers

    # --- progression

    def _repartir(self) -> None:
        self._mesures = deque([(time.monotonic(), self._fait())])

    def _progression(self, f: Fichier, octets: int, force: bool = False) -> None:
        self.octets[f.nom] = octets
        maintenant = time.monotonic()
        if not force and maintenant - self._dernier < self.intervalle:
            return
        self._dernier = maintenant
        fait = self._fait()
        self._mesures.append((maintenant, fait))
        while len(self._mesures) > 2 and maintenant - self._mesures[0][0] > FENETRE:
            self._mesures.popleft()
        t0, o0 = self._mesures[0]
        vitesse = (fait - o0) / (maintenant - t0) if maintenant > t0 and fait >= o0 else None
        restant = (self.total - fait) / vitesse if vitesse else None
        self._signal("progression", f.statut, f, fichier=f.nom,
                     pourcent=round(100 * fait / self.total, 1) if self.total else 100.0,
                     vitesse=round(vitesse) if vitesse is not None else None,
                     restant_s=round(restant) if restant is not None else None)

    # --- un fichier

    def _une_requete(self, url: str, f: Fichier, p: _Part, depot: str) -> None:
        """Une requête GET : écrit ce qu'elle reçoit dans le .part ; lève _Coupure si la connexion lâche avant la fin."""
        entetes = {"Range": f"bytes={p.ecrit}-"} if p.ecrit else {}
        try:
            rep = self._ouvrir(url, entetes, depot)
        except _Plage:
            p.recommencer()                          # le .part ne correspond plus au fichier du serveur
            return
        with rep:
            if rep.status == 206:
                m = re.match(r"bytes (\d+)-\d+/(\d+|\*)", rep.headers.get("Content-Range", ""))
                if not m or int(m.group(1)) != p.ecrit:
                    p.recommencer()
                    raise _Coupure("reprise mal comprise par le serveur : on repart de zéro", attente=0)
                if m.group(2) != "*" and int(m.group(2)) != f.taille:
                    raise ErreurTelechargement(f"{f.nom} a changé sur Hugging Face pendant le téléchargement "
                                               f"({taille_lisible(int(m.group(2)))} au lieu de "
                                               f"{taille_lisible(f.taille)}) : relancez pour repartir de la version "
                                               f"à jour.")
            else:
                if p.ecrit:
                    p.recommencer()                  # le serveur ignore « Range » : tout le fichier arrive
                longueur = rep.headers.get("Content-Length")
                if longueur and longueur.isdigit() and int(longueur) != f.taille:
                    raise ErreurTelechargement(f"{f.nom} a changé sur Hugging Face ({taille_lisible(int(longueur))} "
                                               f"au lieu de {taille_lisible(f.taille)}) : relancez pour repartir de "
                                               f"la version à jour.")
            while p.ecrit < f.taille:
                try:
                    bloc = rep.read(min(BLOC, f.taille - p.ecrit))
                except (OSError, http.client.HTTPException, ValueError) as e:
                    raise _Coupure(f"connexion coupée ({_raison(e)})") from None
                if not bloc:
                    raise _Coupure("connexion fermée avant la fin du fichier")
                p.ecrire(bloc)
                self._progression(f, p.ecrit)

    def _verification(self, f: Fichier, empreinte: str) -> bool:
        ok = empreinte == f.sha256
        self._signal("verification", "verifying sha256 digest", f, fichier=f.nom, sha256=empreinte,
                     attendu=f.sha256, ok=ok)
        return ok

    def _deja_la(self, f: Fichier, final: Path) -> str:
        taille = final.stat().st_size
        if taille != f.taille:
            raise ErreurTelechargement(f"Un autre fichier {f.nom} ({taille_lisible(taille)} au lieu de "
                                       f"{taille_lisible(f.taille)}) est déjà dans {final.parent} : déplacez-le ou "
                                       f"choisissez un autre dossier (--dossier), puis relancez.")
        empreinte = _sha256(final)
        if f.sha256 and not self._verification(f, empreinte):
            raise ErreurTelechargement(f"{f.nom}, déjà présent dans {final.parent}, n'est pas celui de Hugging Face "
                                       f"(empreinte SHA-256 différente) : déplacez-le ou choisissez un autre dossier "
                                       f"(--dossier), puis relancez.")
        self._progression(f, f.taille, force=True)
        return empreinte

    def telecharger_fichier(self, f: Fichier, dossier: Path, src: Source) -> str:
        """Télécharge `f` dans dossier/f.nom (repris depuis dossier/f.nom.part) ; rend son SHA-256, vérifié s'il est
        connu. Un fichier dont l'empreinte n'est pas la bonne est refusé : son .part est effacé."""
        final, part = dossier / f.nom, dossier / f"{f.nom}.part"
        if final.exists():
            return self._deja_la(f, final)
        url = f"{self.base}/{src.depot}/resolve/{quote(src.revision, safe='')}/{quote(f.chemin, safe='/')}"
        with open(part, "a+b") as sortie:
            if not verrouiller(sortie):
                raise ErreurTelechargement(f"{f.nom} est déjà en train d'être téléchargé par une autre commande : "
                                           f"attendez qu'elle finisse.")
            p = _Part(sortie, f.nom)
            deja = os.fstat(sortie.fileno()).st_size
            if deja > f.taille:
                p.recommencer()
                deja = 0
            if deja:
                sortie.seek(0)
                while bloc := sortie.read(BLOC):     # l'empreinte reprend avec ce qui est déjà là
                    p.h.update(bloc)
                sortie.seek(0, os.SEEK_END)
                p.ecrit = deja
                self.octets[f.nom] = deja
                self._signal("reprise", f.statut, f, fichier=f.nom, octets_fichier=deja)
                self._repartir()
            echecs = 0
            while p.ecrit < f.taille:
                avant = p.ecrit
                try:
                    self._une_requete(url, f, p, src.depot)
                except _Coupure as e:
                    p.vider()
                    echecs = 1 if p.ecrit > avant else echecs + 1
                    if echecs > self.essais:
                        raise ErreurTelechargement(
                            f"Téléchargement de {f.nom} abandonné après {echecs} coupures de suite ({e}). Vérifiez la "
                            f"connexion Internet puis relancez : il reprendra à {taille_lisible(p.ecrit)} sur "
                            f"{taille_lisible(f.taille)}.") from None
                    attente = e.attente if e.attente is not None else min(MAX_ATTENTE, self.attente * 2 ** (echecs - 1))
                    self._signal("nouvel_essai", f.statut, f, fichier=f.nom, essai=echecs,
                                 attente_s=round(attente, 2), raison=str(e), octets_fichier=p.ecrit)
                    time.sleep(attente)
            p.vider(synchro=True)
            empreinte = p.h.hexdigest()
        if f.sha256 and not self._verification(f, empreinte):
            part.unlink(missing_ok=True)
            self.octets[f.nom] = 0
            raise ErreurTelechargement(
                f"{f.nom} est arrivé abîmé : son empreinte SHA-256 ({empreinte[:12]}…) n'est pas celle annoncée par "
                f"Hugging Face ({f.sha256[:12]}…). Le fichier est refusé et effacé ; relancez le téléchargement pour "
                f"le reprendre de zéro.")
        os.replace(part, final)
        self._progression(f, f.taille, force=True)
        return empreinte

    # --- tout le modèle

    def lancer(self, source: str, dossier: str | os.PathLike | None = None, fichier: str | None = None,
               vision: bool = True, preparer: bool = True, calibrer_maintenant: bool = False,
               attendus: dict[str, str] | None = None) -> dict:
        t0 = time.monotonic()
        self._signal("liste", "pulling manifest", source=source)
        src = analyser_source(source, fichier, self.base)
        choix = choisir(self.lister(src.depot, src.revision), src.chemin, src.etiquette, vision, src.depot)
        if attendus:
            comparer_attendus(choix, attendus, src.depot)
        dest = Path(dossier).expanduser().absolute() if dossier else dossier_par_defaut(choix)
        presents = {f.nom: _deja_present(dest, f) for f in choix.fichiers}
        verifier_place(dest, sum(f.taille - presents[f.nom] for f in choix.fichiers), self.marge)
        dest.mkdir(parents=True, exist_ok=True)
        self.total, self.octets = sum(f.taille for f in choix.fichiers), dict(presents)
        self._signal("debut", "pulling manifest", source=source, depot=src.depot, revision=src.revision,
                     dossier=str(dest), deja=self._fait(),
                     fichiers=[{"nom": f.nom, "taille": f.taille, "chemin_depot": f.chemin} for f in choix.fichiers])
        self._repartir()
        empreintes: dict[str, str] = {}
        for f in choix.fichiers:
            empreintes[f.nom] = self.telecharger_fichier(f, dest, src)
        modele = dest / choix.modele[0].nom
        identifiant = source.strip()
        if re.match(r"https?://", identifiant, re.I):
            # Adresse complète (révision figée) : le nom lisible du fichier sert d'identifiant, l'adresse reste dans
            # source.demande. Sinon le modèle s'appellerait « lumen-https---huggingface.co-…-resolve-<révision>-… ».
            identifiant = re.sub(r"-\d{5}-of-\d{5}$", "", choix.modele[0].nom.removesuffix(".gguf"))
        resultat = {"chemin": str(modele), "dossier": str(dest), "fichiers": [f.nom for f in choix.modele],
                    "vision": choix.vision.nom if choix.vision else None, "taille": self.total,
                    "duree_s": round(time.monotonic() - t0, 1), "identifiant": identifiant, "etat": None,
                    "pris_en_charge": None, "raison": None, "profil": None, "fiche": None}
        if preparer:
            self._signal("preparation", "writing manifest")
            verifies = all(f.sha256 for f in choix.fichiers)
            fiche = preparation.preparer(
                modele, sha256=empreintes, calibrer_maintenant=calibrer_maintenant,
                source={"type": "huggingface", "demande": identifiant, "depot": src.depot, "revision": src.revision,
                        "etiquette": src.etiquette, "fichiers": [f.chemin for f in choix.fichiers]},
                complement={"identifiant": identifiant,
                            "verification": {"etat": "faite" if verifies else "a_faire", "date": preparation._maintenant(),
                                             "ecarts": [], "raison": "SHA-256 vérifié pendant le téléchargement"
                                             if verifies else "Hugging Face n'a pas donné le SHA-256 de tous les "
                                                              "fichiers (taille seule vérifiée)"}})
            resultat.update(etat=fiche["etat"], pris_en_charge=fiche["pris_en_charge"], raison=fiche["raison"],
                            profil=(fiche.get("profil") or {}).get("etat"), fiche=fiche.get("fiche"))
        self._signal("fini", "success", **resultat)
        return resultat


def telecharger(source: str, dossier: str | os.PathLike | None = None, fichier: str | None = None, *,
                vision: bool = True, preparer: bool = True, calibrer_maintenant: bool = False,
                attendus: dict[str, str] | None = None, signaler: Signaleur = imprimer, **reglages) -> dict:
    """Télécharge le modèle `source` (voir l'en-tête du module) et le prépare ; rend le contenu de l'événement « fini ».
    Lève ErreurTelechargement (message en français) si ce n'est pas possible. `attendus` : empreintes attendues
    (comparer_attendus). `reglages` : ceux de Telechargeur (base, jeton, attente, essais, delai, marge, intervalle)."""
    return Telechargeur(signaler, **reglages).lancer(source, dossier, fichier, vision, preparer, calibrer_maintenant,
                                                     attendus)


def _duree_lisible(s: float | None) -> str:
    """« 45 s », « 12 min », « 2 h 05 »."""
    if s is None:
        return "?"
    s = max(0, int(round(s)))
    if s < 60:
        return f"{s} s"
    if s < 3600:
        return f"{s // 60} min"
    return f"{s // 3600} h {s % 3600 // 60:02d}"


class Afficheur:
    """Progression en clair, en français (option --lisible : install.sh et install.ps1), au lieu des lignes JSON. Une
    ligne par étape ; la progression se réécrit sur place dans un terminal, et n'est écrite qu'à chaque dixième
    franchi ailleurs (journal). Se branche comme `signaler` de Telechargeur : afficheur(evenement, **champs)."""

    def __init__(self, sortie=None):
        self.sortie = sortie if sortie is not None else sys.stdout
        try:
            self.terminal = bool(self.sortie.isatty())
        except (AttributeError, ValueError):
            self.terminal = False
        self._en_cours = 0                  # longueur de la ligne de progression en cours (terminal)
        self._dixieme = -1                  # hors terminal : dernier dixième écrit

    def _ligne(self, texte: str) -> None:
        if self._en_cours:                  # la progression reste affichée, la suite commence en dessous
            self.sortie.write("\n")
            self._en_cours = 0
        self.sortie.write(f"  {texte}\n")
        self.sortie.flush()

    def _progression(self, c: dict) -> None:
        total, fait = c.get("total") or 0, c.get("completed") or 0
        pourcent = c.get("pourcent") if c.get("pourcent") is not None else (100 * fait / total if total else 100.0)
        morceaux = [f"{pourcent:.1f} %".replace(".", ","), f"{taille_lisible(fait)} sur {taille_lisible(total)}"]
        if c.get("vitesse"):
            morceaux.append(f"{taille_lisible(int(c['vitesse']))}/s")
        if c.get("restant_s") is not None:
            morceaux.append(f"reste ≈ {_duree_lisible(c['restant_s'])}")
        texte = "  " + " · ".join(morceaux)
        if self.terminal:
            self.sortie.write("\r" + texte.ljust(self._en_cours))
            self._en_cours = len(texte)
            self.sortie.flush()
        elif int(pourcent // 10) > self._dixieme:
            self._dixieme = int(pourcent // 10)
            self._ligne(texte.strip())

    def __call__(self, evenement: str, **c) -> None:
        if evenement == "progression":
            self._progression(c)
        elif evenement == "liste":
            self._ligne("Hugging Face : liste des fichiers du modèle…")
        elif evenement == "debut":
            fichiers = c.get("fichiers") or []
            deja = c.get("deja") or 0
            texte = (f"{len(fichiers)} fichier{'s' if len(fichiers) > 1 else ''}, {taille_lisible(c.get('total') or 0)}, "
                     f"rangé{'s' if len(fichiers) > 1 else ''} dans {c.get('dossier')}")
            if deja:
                texte += f" (déjà {taille_lisible(deja)} sur le disque : la suite reprend)"
            self._ligne(texte)
        elif evenement == "reprise":
            self._ligne(f"Reprise de {c.get('fichier')} à {taille_lisible(c.get('octets_fichier') or 0)}")
        elif evenement == "nouvel_essai":
            self._ligne(f"! Connexion coupée ({c.get('raison')}) : nouvel essai n° {c.get('essai')} dans "
                        f"{_duree_lisible(c.get('attente_s'))}")
        elif evenement == "verification":
            self._ligne(f"✓ {c.get('fichier')} : empreinte SHA-256 vérifiée" if c.get("ok") else
                        f"✗ {c.get('fichier')} : empreinte SHA-256 incorrecte")
        elif evenement == "preparation":
            self._ligne("Préparation pour le moteur de Lumen…")
        elif evenement == "fini":
            if c.get("pris_en_charge") is False:
                self._ligne(f"! Téléchargé dans {c.get('dossier')}, mais le moteur ne le lit pas sur cet ordinateur : "
                            f"{c.get('raison')}")
            else:
                self._ligne(f"✓ Prêt : {c.get('identifiant')} ({taille_lisible(c.get('taille') or 0)}, en "
                            f"{_duree_lisible(c.get('duree_s'))}), dans {c.get('dossier')}")
        elif evenement == "erreur":
            self._ligne(f"✗ {c.get('message') or c.get('error')}")


def _erreur(message: str, signaler: Signaleur = imprimer) -> None:
    signaler("erreur", error=message, message=message)


def _arret(*_) -> None:
    raise KeyboardInterrupt


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m lumen_moteur.telechargement", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source", help="hf.co/owner/repo:Q4_K_M, owner/repo (avec --fichier) ou adresse huggingface.co")
    p.add_argument("--dossier", help="où ranger le modèle (défaut : ~/.lumen/modeles/<nom du modèle>)")
    p.add_argument("--fichier", help="fichier précis du dépôt (chemin ou nom)")
    p.add_argument("--sans-vision", action="store_true", help="ne pas prendre le fichier de vision (mmproj)")
    p.add_argument("--sans-preparation", action="store_true", help="ne pas écrire la fiche lumen.json")
    p.add_argument("--calibrer-maintenant", action="store_true",
                   help="lancer la calibration du profil d'experts si aucun moteur ne tourne (voir preparation.py)")
    p.add_argument("--sha256", action="append", default=[], metavar="NOM=EMPREINTE",
                   help="empreinte attendue d'un fichier (répétable) : vérifiée avant et après le téléchargement")
    p.add_argument("--lisible", action="store_true", help="progression en clair pour un terminal, au lieu du JSON")
    a = p.parse_args(argv)
    attendus = {}
    for valeur in a.sha256:
        nom, _, empreinte = valeur.partition("=")
        if not nom or not re.fullmatch(r"[0-9a-fA-F]{64}", empreinte.strip()):
            p.error(f"--sha256 {valeur} : écrivez NOM=EMPREINTE, l'empreinte en 64 chiffres hexadécimaux")
        attendus[nom.strip()] = empreinte.strip().lower()
    signaler = Afficheur() if a.lisible else imprimer
    signal.signal(signal.SIGTERM, _arret)                          # arrêt demandé par Lumen : comme Ctrl-C
    try:
        telecharger(a.source, a.dossier, a.fichier, vision=not a.sans_vision, preparer=not a.sans_preparation,
                    calibrer_maintenant=a.calibrer_maintenant, attendus=attendus or None, signaler=signaler)
    except ErreurTelechargement as e:
        _erreur(str(e), signaler)
        return 1
    except KeyboardInterrupt:
        _erreur("Téléchargement interrompu ; relancez la même commande pour le reprendre là où il s'est arrêté.",
                signaler)
        return 130
    except Exception as e:                                          # imprévu : on le dit en une ligne, sans trace
        _erreur(f"Erreur inattendue pendant le téléchargement ({type(e).__name__} : {e}) ; relancez pour reprendre.",
                signaler)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
