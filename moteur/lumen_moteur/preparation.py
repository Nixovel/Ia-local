# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Rendre un modèle « prêt » sans que l'utilisateur ait rien à faire, dès qu'il est sur le disque (telechargement.py
appelle preparer à la fin de chaque téléchargement), et reprendre les modèles déjà téléchargés par Ollama
(docs/multiplateforme.md, § 9). Marche sous Mac, Linux et Windows (installateurs install.sh et install.ps1).

  preparer(chemin) -> dict
      Lit l'en-tête du GGUF seul (catalogue.diagnostic : ≈ 0,1 s, sans MLX ni puce graphique) et écrit à côté du
      modèle sa fiche lumen.json (voir FICHE plus bas). Si le modèle a des experts (MoE) et pas encore de profil de
      préchauffage (moteur/profils/<nom>.npy, voir chemin_profil), la calibration (outils/profil.py --calibrer) est
      planifiée. Elle n'est lancée qu'avec calibrer_maintenant=True (--calibrer-maintenant), et seulement si aucun
      moteur ne tourne (ports 8080 de Strata et 8081 du moteur de Lumen libres), car elle occupe la puce graphique
      plusieurs minutes ; sinon elle reste « planifiee » ou « reportee », et un prochain appel avec
      --calibrer-maintenant la lancera. Elle tourne alors dans un processus détaché (journal dans JOURNAUX), une à
      la fois (verrou), et met la fiche à jour quand elle a fini.
  importer_ollama(destination=~/.lumen/modeles) -> list[dict]
      Les modèles déjà téléchargés par Ollama (OLLAMA_MODELS, sinon ~/.ollama/models, %USERPROFILE%\\.ollama\\models
      sous Windows), rendus visibles par Lumen sans rien retélécharger. Manifestes lus dans manifests-v2/ (liens
      symboliques vers un manifeste rangé dans blobs/, ou fichiers simples sous Windows) puis dans manifests/ (JSON),
      <hôte>/<espace>/<modèle>/<étiquette>. Un nom vu dans les deux n'est pris qu'une fois ; plusieurs noms qui
      partagent le même fichier de poids (même empreinte) donnent UN dossier, les autres noms y sont des alias.
      <destination>/<nom>/modele.gguf et mmproj.gguf sont des LIENS PHYSIQUES vers les blobs d'Ollama (aucune place
      en plus, et les données restent si Ollama disparaît). Lien impossible (autre volume, système de fichiers
      sans liens) : rien n'est copié, la fiche garde une référence vers le blob et le rapport avertit. Les fichiers
      d'Ollama ne sont jamais modifiés ni effacés ; relancer ne refait rien de ce qui est fait. La vérification des
      SHA-256 (long : 79 Go chez l'utilisateur) est marquée « a_faire », pour verifier() en tâche de fond.
  verifier(chemin) -> dict
      Compare le SHA-256 de chaque fichier à celui de sa fiche (pour un modèle d'Ollama : le nom de son blob) et note
      le résultat dans la fiche (« verification »). Jamais lancé d'office.

FICHE lumen.json (« <nom du fichier>.lumen.json » si le dossier contient plusieurs modèles) :
  {"version": 1, "etat": "pret" | "non_pris_en_charge" | "incomplet" | "illisible",
   "identifiant": nom sous lequel Lumen le connaît (nom d'origine dans Ollama, ou source demandée au téléchargement),
   "nom": "lumen-…" (comme catalogue.nom_modele ; nom du dossier pour un fichier « modele.gguf »),
   "fichier": morceau 1, "fichiers": [tous les morceaux], "taille": octets, "date": préparation (UTC),
   "source": {"type": "huggingface" | "ollama", …} | null, "sha256": {fichier: hex},
   "verification": {"etat": "faite" | "a_faire" | "echec", …} | null,
   "architecture", "titre", "contexte", "pris_en_charge": bool, "raison": pourquoi le moteur ne sait pas le lire,
   "vision": "mmproj….gguf" | null, "experts": {"nombre", "actifs"} | null (pas un MoE),
   "profil": {"etat": "fait" | "a_faire" | "inutile", "chemin"},
   "calibration": null | {"etat": "planifiee" | "reportee" | "lancee" | "en_cours" | "finie" | "echec" | "impossible",
                          "raison", "commande", "journal", "pid", "date"},
   modèles repris d'Ollama, en plus : "params" (couche .params : stop, temperature, top_p, num_ctx…), "system",
   "gabarit_ollama" (pour mémoire : le moteur prend tokenizer.chat_template du GGUF), "gabarit_different" et
   "gabarit_ecarts" (indicatif), "alias" ([{identifiant, params, system, gabarit_ollama, …}] : autres noms du même
   fichier), et "reference" ({fichier: blob}) si le lien physique a été impossible}
  « pret » : le moteur sait le lire (le profil d'experts n'est qu'un plus : cache préchauffé au chargement).

  .venv/bin/python -m lumen_moteur.preparation ~/.lumen/modeles/qwen3-0.6b-q4_k_m/Qwen3-0.6B-Q4_K_M.gguf
  .venv/bin/python -m lumen_moteur.preparation --importer-ollama [--destination D] [--ollama DOSSIER_OLLAMA]
  .venv/bin/python -m lumen_moteur.preparation --tout [DOSSIER…] [--calibrer-maintenant]
      (sans DOSSIER : ~/.lumen/modeles plus LUMEN_MODELES_DIRS, ou ~/modeles-geants et ~/modeles-ia, comme Lumen)
  .venv/bin/python -m lumen_moteur.preparation --verifier CHEMIN
Chaque commande imprime un objet JSON sur la sortie standard ({"erreur": message} et code 1 en cas d'échec).
"""
from __future__ import annotations

import argparse
import errno
import hashlib
import json
import os
import re
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

try:                                                       # Mac et Linux
    import fcntl
except ImportError:                                        # Windows
    fcntl = None
    import msvcrt

from .catalogue import diagnostic
from .gguf import morceaux, ouvrir

MOTEUR = Path(__file__).resolve().parent.parent           # moteur/
DOSSIER_PROFILS = MOTEUR / "profils"                      # comme modele.chemin_profil
OUTIL_PROFIL = MOTEUR / "outils" / "profil.py"
BIBLIOTHEQUE = Path("~/.lumen/modeles")                   # modèles téléchargés et repris d'Ollama
JOURNAUX = Path("~/.lumen/moteur").expanduser()           # journal et verrou de la calibration
PORTS_MOTEURS = (8080, 8081)                              # Strata et le moteur de Lumen
DOSSIERS_MODELES = ("~/modeles-geants", "~/modeles-ia")   # comme agent/moteurs.ts (LUMEN_MODELES_DIRS)
VERSION_FICHE = 1
VISION = ("F16", "BF16", "Q8_0")                          # formats préférés du fichier de vision (mmproj)
NOMS_GENERIQUES = ("modele", "model")                     # fichier sans nom propre : le dossier le nomme
COUCHE = "application/vnd.ollama.image."                  # + model, projector, params, system, template, license
LIMITE_TEXTE = 1 << 20                                    # octets lus au plus d'une couche .params/.system/.template
_MORCEAU = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$")
_EMPREINTE = re.compile(r"sha256[:-]([0-9a-f]{64})")
_EN_ATTENTE = ("planifiee", "reportee", "lancee", "en_cours")


class ErreurPreparation(ValueError):
    """Le chemin donné ne désigne pas un modèle à préparer ; le message dit pourquoi, en français."""


class _LienImpossible(Exception):
    """Lien physique impossible vers un blob d'Ollama ; rien n'a été copié."""


# ---------- outils partagés avec telechargement.py

def base_modele(nom: str) -> str:
    """Nom d'un modèle sans « .gguf » ni « -0000k-of-0000N » (comme modele.chemin_profil et catalogue.nom_modele)."""
    nom = nom[:-5] if nom.lower().endswith(".gguf") else nom
    return re.sub(r"-\d{5}-of-\d{5}$", "", nom)


def est_vision(nom: str) -> bool:
    """Fichier de vision (projecteur d'images, « mmproj ») plutôt que modèle de langue."""
    return "mmproj" in nom.lower()


def est_mtp(nom: str) -> bool:
    """Tête de prédiction multi-jetons à part (« mtp-q2_0.gguf » de Flash-Next, au format de Strata), annexe d'un
    modèle comme le mmproj : rattachée au modèle de son dossier (catalogue, champ « mtp »), jamais listée seule."""
    n = nom.lower()
    return n.startswith("mtp-") and n.endswith(".gguf")


def est_engram(nom: str) -> bool:
    """Table Engram de DeepSeek V4.1 (« …-Engram-IQ4_NL.gguf ») : un fichier du modèle de son dossier, pas un modèle."""
    n = nom.lower()
    return "engram" in n and n.endswith(".gguf")


def contient_mot(texte: str, mot: str) -> bool:
    """`mot` est dans `texte` comme un mot entier, casse ignorée : « Q2_K » est dans « x-Q2_K.gguf » mais pas dans
    « x-Q2_K_L.gguf » ni « x-UD-Q2_K_XL.gguf » ; « F16 » n'est pas dans « mmproj-BF16.gguf »."""
    return re.search(rf"(?<![a-z0-9]){re.escape(mot.lower())}(?![a-z0-9_])", texte.lower()) is not None


def rang_vision(nom: str) -> int:
    """0 pour un mmproj F16, 1 pour BF16, 2 pour Q8_0, 3 pour les autres (F32…)."""
    return next((i for i, fmt in enumerate(VISION) if contient_mot(nom, fmt)), len(VISION))


def taille_lisible(n: int) -> str:
    if n >= 10**9:
        return f"{n / 1e9:.1f} Go".replace(".", ",")
    if n >= 10**6:
        return f"{n / 1e6:.0f} Mo"
    return f"{max(n, 0) / 1e3:.0f} ko"


def nom_propre(texte: str) -> str:
    """Nom de dossier sûr sur tous les systèmes : minuscules, chiffres, « . », « _ » et « - »."""
    return re.sub(r"[^a-z0-9._-]+", "-", texte.lower()).strip("-.") or "modele"


def verrouiller(f) -> bool:
    """Verrou exclusif, sans attendre, sur le fichier ouvert `f` (fcntl.flock sous Mac et Linux, msvcrt.locking sur
    le premier octet sous Windows). False s'il est déjà pris par un autre processus. Rendu à la fermeture."""
    try:
        if fcntl is not None:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        else:
            position = f.tell()
            f.seek(0)
            try:
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            finally:
                f.seek(position)
    except OSError:
        return False
    return True


def deverrouiller(f) -> None:
    try:
        if fcntl is not None:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        else:
            position = f.tell()
            f.seek(0)
            try:
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            finally:
                f.seek(position)
    except OSError:
        pass


def _maintenant() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _lire_json(p: Path) -> dict | None:
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return d if isinstance(d, dict) else None


def _ecrire(chemin: Path, fiche: dict) -> None:
    tmp = chemin.with_name(f".{chemin.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(fiche, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, chemin)


# ---------- où sont les modèles, comment ils s'appellent

def _est_principal(nom: str) -> bool:
    """Fichier qui désigne un modèle : un GGUF, pas caché, pas un fichier de vision, pas un morceau 2..N."""
    if not nom.endswith(".gguf") or nom.startswith(".") or est_vision(nom) or est_mtp(nom) or est_engram(nom):
        return False
    m = _MORCEAU.match(nom)
    return not m or int(m.group(2)) == 1


def modeles_du_dossier(dossier: Path) -> list[Path]:
    """Les modèles d'un dossier (sans ses sous-dossiers)."""
    if not dossier.is_dir():
        return []
    return [p for p in sorted(dossier.iterdir()) if p.is_file() and _est_principal(p.name)]


def trouver_modeles(dossiers, profondeur: int = 4) -> list[Path]:
    """Les modèles de `dossiers` et de leurs sous-dossiers (comme catalogue.lister, fichiers de vision exclus)."""
    vus, trouves = set(), []
    for dossier in dossiers:
        racine = Path(dossier).expanduser()
        if not racine.is_dir():
            continue
        for base, sous, noms in os.walk(racine):
            if len(Path(base).relative_to(racine).parts) >= profondeur:
                sous[:] = []
            sous[:] = sorted(d for d in sous if not d.startswith("."))
            for n in sorted(noms):
                p = Path(base) / n
                if _est_principal(n) and p.resolve() not in vus:
                    vus.add(p.resolve())
                    trouves.append(p.absolute())
    return trouves


def nom_de_base(chemin: str | os.PathLike, dossier: str | os.PathLike | None = None) -> str:
    """Nom du modèle sans extension : celui du fichier, ou celui de son dossier si le fichier n'a pas de nom propre
    (« modele.gguf » d'un modèle repris d'Ollama, blob « sha256-… »)."""
    chemin = Path(chemin)
    base = base_modele(chemin.name)
    if base.lower() in NOMS_GENERIQUES or _EMPREINTE.fullmatch(base):
        base = Path(dossier or chemin.parent).name
    return base


def chemin_profil(chemin: str | os.PathLike, dossier: str | os.PathLike | None = None) -> Path:
    """Profil d'usage des experts du modèle : moteur/profils/<nom>.npy. Même nom que modele.chemin_profil pour un
    fichier nommé ; pour « modele.gguf », le nom du dossier (modele.chemin_profil devra suivre la même règle)."""
    return DOSSIER_PROFILS / f"{nom_de_base(chemin, dossier)}.npy"


def chemin_fiche(chemin: str | os.PathLike) -> Path:
    """lumen.json si le modèle est seul dans son dossier (ou si lumen.json est déjà le sien), sinon
    <nom du fichier>.lumen.json, pour que deux modèles d'un même dossier ne se disputent pas la même fiche."""
    chemin = Path(chemin)
    commune = chemin.parent / "lumen.json"
    fiche = _lire_json(commune)
    if fiche is not None and fiche.get("fichier") == chemin.name:
        return commune
    if fiche is None and all(p.name == chemin.name for p in modeles_du_dossier(chemin.parent)):
        return commune
    return chemin.parent / f"{base_modele(chemin.name)}.lumen.json"


def lire_fiche(chemin: str | os.PathLike) -> dict | None:
    """La fiche lumen.json du modèle `chemin`, ou None s'il n'en a pas encore (ou si elle est illisible)."""
    fiche = _lire_json(chemin_fiche(chemin))
    return fiche if fiche is not None and fiche.get("fichier") == Path(chemin).name else None


# ---------- calibration du profil de préchauffage

def ports_occupes(ports=PORTS_MOTEURS) -> list[int]:
    """Les ports de `ports` où un serveur répond sur cette machine (un moteur tourne : la puce graphique est prise)."""
    occupes = []
    for port in ports:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.3):
                occupes.append(port)
        except OSError:
            pass
    return occupes


def calibration_en_cours() -> bool:
    """Une calibration tient le verrou (JOURNAUX/calibration.verrou) ?"""
    verrou = JOURNAUX / "calibration.verrou"
    if not verrou.exists():
        return False
    with open(verrou, "a+b") as f:
        if not verrouiller(f):
            return True
        deverrouiller(f)
    return False


def commande_calibration(chemin: Path) -> list[str]:
    """outils/profil.py --calibrer : charge le modèle, relève l'usage des experts et écrit moteur/profils/<nom>.npy."""
    return [sys.executable, str(OUTIL_PROFIL), "--modele", str(chemin), "--calibrer"]


def _lancer_calibration(chemin: Path) -> tuple[int, Path]:
    """Lance executer_calibration dans un processus détaché (il survit à celui-ci) ; rend (pid, journal)."""
    JOURNAUX.mkdir(parents=True, exist_ok=True)
    journal = JOURNAUX / f"calibration-{nom_de_base(chemin)}.log"
    detache = ({"creationflags": subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP}
               if os.name == "nt" else {"start_new_session": True})
    with open(journal, "ab") as sortie:
        proc = subprocess.Popen([sys.executable, "-m", "lumen_moteur.preparation", "--executer-calibration",
                                 str(chemin)], cwd=MOTEUR, stdin=subprocess.DEVNULL, stdout=sortie,
                                stderr=subprocess.STDOUT, **detache)
    return proc.pid, journal


def _noter_calibration(chemin: Path, **champs) -> None:
    if lire_fiche(chemin) is None:
        preparer(chemin)
    fiche = lire_fiche(chemin) or {}
    fiche["calibration"] = {**(fiche.get("calibration") or {}), **champs}
    _ecrire(chemin_fiche(chemin), fiche)


def executer_calibration(chemin: str | os.PathLike) -> int:
    """Dans le processus détaché lancé par preparer : calibre (outils/profil.py --calibrer), puis met la fiche à jour.
    Une seule calibration à la fois (verrou), et seulement si aucun moteur ne tourne au moment de commencer."""
    chemin = Path(chemin).expanduser().absolute()
    JOURNAUX.mkdir(parents=True, exist_ok=True)
    with open(JOURNAUX / "calibration.verrou", "a+b") as verrou:
        if not verrouiller(verrou):
            _noter_calibration(chemin, etat="reportee", raison="une autre calibration occupe déjà la puce graphique")
            return 0
        occupes = ports_occupes()
        if occupes:
            _noter_calibration(chemin, etat="reportee",
                               raison=f"un moteur tourne (port {', '.join(map(str, occupes))}) : la calibration "
                                      f"attendra qu'il soit arrêté")
            return 0
        commande = commande_calibration(chemin)
        _noter_calibration(chemin, etat="en_cours", raison=None, pid=os.getpid(), date=_maintenant())
        print(f"{_maintenant()} calibration de {chemin.name} : {' '.join(commande)}", flush=True)
        code = subprocess.run(commande, cwd=MOTEUR).returncode
        if code == 0 and chemin_profil(chemin).exists():
            _noter_calibration(chemin, etat="finie", raison=None, pid=None, date=_maintenant())
        else:
            code = code or 1
            _noter_calibration(chemin, etat="echec", pid=None, date=_maintenant(),
                               raison=f"outils/profil.py --calibrer a échoué (code {code}) : voir le journal ; "
                                      f"pour réessayer à la main : {' '.join(commande)}")
    preparer(chemin)
    return code


def _profil(chemin: Path, dossier: Path, fiche: dict, ancienne: dict | None,
            maintenant: bool) -> tuple[dict, dict | None]:
    """(profil, calibration) de la fiche ; lance la calibration si c'est demandé et possible."""
    if not fiche["experts"]:
        return {"etat": "inutile", "chemin": None}, None
    profil = chemin_profil(chemin, dossier)
    if profil.exists():
        if ancienne and ancienne.get("etat") in _EN_ATTENTE:
            ancienne = {**ancienne, "etat": "finie", "raison": None, "pid": None}
        return {"etat": "fait", "chemin": str(profil)}, ancienne
    a_faire = {"etat": "a_faire", "chemin": str(profil)}
    if not fiche["pris_en_charge"]:
        return a_faire, {"etat": "impossible", "raison": "le moteur de Lumen ne sait pas encore lire ce modèle",
                         "commande": None, "journal": None, "pid": None, "date": _maintenant()}
    ancienne = ancienne or {}
    if ancienne.get("etat") == "echec":                          # pas de nouvel essai automatique après un échec
        return a_faire, ancienne
    if ancienne.get("etat") in ("lancee", "en_cours") and calibration_en_cours():
        return a_faire, ancienne
    cal = {"etat": "planifiee", "commande": commande_calibration(chemin), "journal": None, "pid": None,
           "date": _maintenant(),
           "raison": "à lancer quand la puce graphique est libre (option --calibrer-maintenant, aucun moteur en marche)"}
    if not maintenant:
        return a_faire, cal
    occupes = ports_occupes()
    if occupes:
        cal.update(etat="reportee", raison=f"un moteur tourne (port {', '.join(map(str, occupes))}) : la calibration "
                                           f"attendra qu'il soit arrêté")
        return a_faire, cal
    if calibration_en_cours():
        cal.update(etat="reportee", raison="une autre calibration occupe déjà la puce graphique")
        return a_faire, cal
    pid, journal = _lancer_calibration(chemin)
    cal.update(etat="lancee", raison=None, pid=pid, journal=str(journal))
    return a_faire, cal


# ---------- préparation d'un modèle

def _experts(g) -> dict | None:
    """{"nombre", "actifs"} si le modèle est un mélange d'experts (clé expert_count, ou tenseurs « …_exps »)."""
    arch = g.meta.get("general.architecture", "")
    try:
        nombre = int(g.meta.get(f"{arch}.expert_count") or 0)
        actifs = int(g.meta.get(f"{arch}.expert_used_count") or 0)
    except (TypeError, ValueError):
        nombre, actifs = 0, 0
    if nombre <= 1 and not any(re.search(r"_exps(\.weight)?$", nom) for nom in g.tenseurs):
        return None
    return {"nombre": nombre or None, "actifs": actifs or None}


def _vision(chemin: Path) -> str | None:
    """Le fichier de vision du modèle dans son dossier : celui qui porte son nom, sinon (s'il est seul dans le
    dossier) n'importe lequel ; F16, puis BF16, puis Q8_0."""
    visions = sorted(p.name for p in chemin.parent.glob("*.gguf") if est_vision(p.name) and not p.name.startswith("."))
    if not visions:
        return None
    base = base_modele(chemin.name).lower()
    siennes = [n for n in visions if base in n.lower()]
    if not siennes and len(modeles_du_dossier(chemin.parent)) > 1:
        return None                                              # à quel modèle est-il ? on ne devine pas
    return min(siennes or visions, key=lambda n: (rang_vision(n), n))


def preparer(chemin: str | os.PathLike, source: dict | str | None = None, sha256: dict | None = None,
             calibrer_maintenant: bool = False, complement: dict | None = None,
             dossier: str | os.PathLike | None = None) -> dict:
    """Écrit la fiche lumen.json du modèle `chemin` (fichier GGUF, morceau quelconque, ou dossier d'un seul modèle)
    et la rend, avec en plus « chemin » (le modèle) et « fiche » (la fiche).
    `source` et `sha256` ({fichier: hex}) viennent de celui qui a apporté le modèle ; à défaut, ceux de la fiche
    précédente sont gardés. `complement` : champs ajoutés tels quels (identifiant, params d'Ollama…).
    `dossier` : où écrire la fiche quand le fichier est ailleurs (blob d'Ollama gardé en référence)."""
    chemin = Path(chemin).expanduser().absolute()
    if chemin.is_dir():
        trouves = modeles_du_dossier(chemin)
        if len(trouves) != 1:
            raise ErreurPreparation(f"{chemin} contient {len(trouves) or 'aucun'} modèle(s) GGUF : donnez le "
                                    f"fichier lui-même (ou --tout pour tous les préparer)")
        chemin = trouves[0]
    if est_vision(chemin.name):
        raise ErreurPreparation(f"{chemin.name} est un fichier de vision (mmproj), pas un modèle : donnez le modèle")
    m = _MORCEAU.match(chemin.name)
    if m and int(m.group(2)) != 1:
        chemin = morceaux(chemin)[0]
    if not chemin.exists():
        raise ErreurPreparation(f"fichier introuvable : {chemin}")
    if dossier is None:
        dossier, ou = chemin.parent, chemin_fiche(chemin)
    else:
        dossier = Path(dossier).expanduser().absolute()
        ou = dossier / "lumen.json"
    fichiers = morceaux(chemin)
    ancienne = _lire_json(ou) or {}
    if ancienne.get("fichier") != chemin.name:
        ancienne = {}
    taille = sum(f.stat().st_size for f in fichiers if f.exists())
    empreintes = dict(ancienne.get("sha256") or {}) if ancienne.get("taille") == taille else {}
    empreintes.update(sha256 or {})
    reference = (complement or {}).get("reference") or {}
    fiche = {"version": VERSION_FICHE, "etat": None, "identifiant": ancienne.get("identifiant"),
             "nom": f"lumen-{nom_de_base(chemin, dossier).lower()}", "fichier": chemin.name,
             "fichiers": [f.name for f in fichiers], "taille": taille, "date": _maintenant(),
             "source": source if source is not None else ancienne.get("source"),
             "sha256": {n: v for n, v in sorted(empreintes.items()) if (dossier / n).exists() or n in reference},
             "verification": None,
             "architecture": None, "titre": None, "contexte": None, "pris_en_charge": False, "raison": None,
             "vision": None, "experts": None, "profil": None, "calibration": None}
    if fiche["sha256"] == ancienne.get("sha256"):
        fiche["verification"] = ancienne.get("verification")      # mêmes fichiers : le résultat tient toujours
    try:
        g = ouvrir(chemin, leger=True)
    except FileNotFoundError as e:
        fiche.update(etat="incomplet", raison=str(e))
    except (ValueError, OSError) as e:
        fiche.update(etat="illisible", raison=f"fichier illisible ({e})")
    else:
        try:
            arch = g.meta.get("general.architecture")
            fiche.update(architecture=arch, titre=g.meta.get("general.name"),
                         contexte=g.meta.get(f"{arch}.context_length"), experts=_experts(g))
            try:
                raison = diagnostic(g)
            except Exception as e:                               # en-tête inattendu : on le dit, sans planter
                raison = f"en-tête inattendu ({type(e).__name__} : {e})"
            fiche.update(pris_en_charge=raison is None, raison=raison,
                         etat="pret" if raison is None else "non_pris_en_charge")
        finally:
            g.fermer()
    fiche["vision"] = _vision(chemin) if dossier == chemin.parent else None
    fiche["profil"], fiche["calibration"] = _profil(chemin, dossier, fiche, ancienne.get("calibration"),
                                                    calibrer_maintenant)
    if not complement:                                          # gardés d'une préparation précédente
        for cle in ("params", "system", "gabarit_ollama", "gabarit_different", "gabarit_ecarts", "alias", "reference"):
            if cle in ancienne:
                fiche[cle] = ancienne[cle]
        if fiche.get("reference"):
            fiche["vision"] = ancienne.get("vision")
    fiche.update(complement or {})
    # Même nom que le listeur (catalogue.nom_modele) : « lumen- » + identifiant (nom d'origine d'Ollama s'il y en a un)
    from .catalogue import identifiant_modele, nom_lumen
    fiche["nom"] = nom_lumen(identifiant_modele(chemin, fiche, dossier))
    _ecrire(ou, fiche)
    return {**fiche, "chemin": str(chemin), "fiche": str(ou)}


def preparer_tout(dossiers, calibrer_maintenant: bool = False) -> list[dict]:
    """preparer pour chaque modèle de `dossiers` ; une seule calibration lancée à la fois."""
    fiches, lancee = [], False
    for p in trouver_modeles(dossiers):
        try:
            fiche = preparer(p, calibrer_maintenant=calibrer_maintenant and not lancee)
        except (OSError, ValueError) as e:
            fiche = {"fichier": p.name, "chemin": str(p), "etat": "illisible", "raison": str(e)}
        lancee = lancee or (fiche.get("calibration") or {}).get("etat") == "lancee"
        fiches.append(fiche)
    return fiches


def _sha256(chemin: Path) -> str:
    h = hashlib.sha256()
    with open(chemin, "rb") as f:
        while bloc := f.read(1 << 20):
            h.update(bloc)
    return h.hexdigest()


def verifier(chemin: str | os.PathLike) -> dict:
    """Compare le SHA-256 de chaque fichier à celui de la fiche et note le résultat dans sa « verification ».
    Long (de l'ordre de 2 Go/s) : à lancer en tâche de fond, par exemple au premier chargement du modèle."""
    chemin = Path(chemin).expanduser().absolute()
    ou = chemin / "lumen.json" if chemin.is_dir() else chemin_fiche(chemin)
    fiche = _lire_json(ou)
    if fiche is None:
        raise ErreurPreparation(f"pas de fiche lumen.json pour {chemin} : préparez d'abord le modèle")
    reference = fiche.get("reference") or {}
    ecarts, vus = [], 0
    for nom, attendu in (fiche.get("sha256") or {}).items():
        p = Path(reference[nom]) if nom in reference else ou.parent / nom
        if not p.exists():
            ecarts.append(f"{nom} : fichier absent")
            continue
        vus += 1
        if _sha256(p) != str(attendu).lower():
            ecarts.append(f"{nom} : empreinte SHA-256 différente de {str(attendu)[:12]}… (fichier abîmé ou remplacé)")
    if not vus and not ecarts:
        ecarts.append("aucune empreinte connue pour ce modèle")
    fiche["verification"] = {"etat": "echec" if ecarts else "faite", "date": _maintenant(), "ecarts": ecarts}
    _ecrire(ou, fiche)
    return {**fiche, "fiche": str(ou)}


# ---------- reprise des modèles d'Ollama

def dossier_ollama(racine: str | os.PathLike | None = None) -> Path:
    """Dossier des modèles d'Ollama : `racine`, sinon OLLAMA_MODELS, sinon ~/.ollama/models (%USERPROFILE% sous
    Windows)."""
    return Path(racine or os.environ.get("OLLAMA_MODELS") or Path.home() / ".ollama" / "models").expanduser()


def _noms_ollama(parties: tuple[str, ...]) -> tuple[str, str]:
    """(nom tel qu'Ollama l'affiche, nom propre pour le dossier) d'après le chemin du manifeste :
    registry.ollama.ai/library/qwen3/8b → (« qwen3:8b », « qwen3-8b ») ;
    ollama.com/library/inkling-2-mini-uncensored/q4_k → (« inkling-2-mini-uncensored:q4_k », …) ;
    hf.co/unsloth/gemma-3-4b-it-GGUF/Q4_K_M → (« hf.co/unsloth/gemma-3-4b-it-GGUF:Q4_K_M », « gemma-3-4b-it-q4_k_m »)."""
    *chemin, etiquette = parties
    if len(chemin) >= 2 and chemin[0] in ("registry.ollama.ai", "ollama.com"):
        chemin = chemin[1:]
        if len(chemin) >= 2 and chemin[0] == "library":
            chemin = chemin[1:]
    nom = "/".join(chemin) + f":{etiquette}"
    if chemin and chemin[0] in ("hf.co", "huggingface.co"):
        mots = [re.sub(r"(?i)[-_.]gguf$", "", chemin[-1])]
    elif len(chemin) > 1 and "." in chemin[0]:                  # autre registre : son nom d'hôte ne sert à rien
        mots = list(chemin[1:])
    else:
        mots = list(chemin)
    if etiquette != "latest":
        mots.append(etiquette)
    return nom, nom_propre("-".join(mots))


def _lire_manifeste(p: Path, blobs: Path) -> list:
    """Les couches d'un manifeste : fichier JSON (manifests/), lien symbolique vers un manifeste rangé dans blobs/
    (manifests-v2/), ou, sous Windows, fichier simple qui contient le manifeste ou son empreinte."""
    brut = p.read_bytes()                                        # suit le lien symbolique
    try:
        donnees = json.loads(brut)
    except ValueError:
        donnees = None
    if not isinstance(donnees, dict):                            # pas le manifeste lui-même : sa référence ?
        m = _EMPREINTE.search(brut[:4096].decode("utf-8", "replace"))
        if not m:
            raise ValueError("ni JSON ni référence vers un blob")
        donnees = json.loads((blobs / f"sha256-{m.group(1)}").read_bytes())
    couches = donnees.get("layers") if isinstance(donnees, dict) else None
    if not isinstance(couches, list):
        raise ValueError("pas de liste « layers »")
    return couches


def _blob(blobs: Path, couches: list, type_: str) -> tuple[Path, str] | None:
    """(fichier, sha256) de la couche `type_` (« model », « projector »…) du manifeste ; None si absente."""
    for c in couches:
        if isinstance(c, dict) and c.get("mediaType") == COUCHE + type_:
            m = _EMPREINTE.fullmatch(str(c.get("digest", "")))
            return (blobs / f"sha256-{m.group(1)}", m.group(1)) if m else None
    return None


def _texte(blobs: Path, couches: list, type_: str) -> str | None:
    b = _blob(blobs, couches, type_)
    if b is None or not b[0].is_file():
        return None
    with open(b[0], "rb") as f:
        return f.read(LIMITE_TEXTE).decode("utf-8", "replace")


def _est_gguf(p: Path) -> bool:
    try:
        with open(p, "rb") as f:
            return f.read(4) == b"GGUF"
    except OSError:
        return False


_JETONS = re.compile(r"<\|[^|<>\s]{1,40}\|>|<｜[^｜<>]{1,40}｜>|\[/?INST\]|</?(?:start_of_turn|end_of_turn|tool_call|"
                     r"tool_response|think|turn)>")


def comparer_gabarits(ollama: str | None, gguf: str | None) -> tuple[bool | None, list[str]]:
    """Le gabarit d'Ollama (langage Go) diffère-t-il de tokenizer.chat_template du GGUF (Jinja) ? Les deux langages
    ne se comparent pas mot à mot : on compare les jetons spéciaux employés et la prise en charge des outils.
    Indicatif. None : rien à comparer (pas de gabarit d'Ollama)."""
    if not ollama:
        return None, []
    if not gguf:
        return True, ["le GGUF n'a pas de gabarit (tokenizer.chat_template) : seul celui d'Ollama existe"]
    ecarts = []
    jo, jg = set(_JETONS.findall(ollama)), set(_JETONS.findall(gguf))
    if jo - jg:
        ecarts.append(f"jetons du gabarit d'Ollama absents de celui du GGUF : {' '.join(sorted(jo - jg))}")
    if jg - jo:
        ecarts.append(f"jetons du gabarit du GGUF absents de celui d'Ollama : {' '.join(sorted(jg - jo))}")
    outils_o, outils_g = ".Tools" in ollama, "tools" in gguf
    if outils_g and not outils_o:
        ecarts.append("le gabarit d'Ollama ne propose pas les outils, celui du GGUF oui")
    elif outils_o and not outils_g:
        ecarts.append("le gabarit d'Ollama propose les outils, celui du GGUF non")
    return bool(ecarts), ecarts


def _gabarit_gguf(chemin: Path) -> str | None:
    try:
        g = ouvrir(chemin, leger=True)
    except (OSError, ValueError):
        return None
    try:
        t = g.meta.get("tokenizer.chat_template")
        return t if isinstance(t, str) else None
    finally:
        g.fermer()


def _lier(source: Path, cible: Path) -> str:
    """Lien physique cible → source : « cree », ou « deja » s'il existe ; jamais de copie, jamais de remplacement.
    Une copie de même taille compte aussi comme « deja » : bibliothèque déplacée sur un autre disque (lien physique
    impossible), son empreinte reste contrôlée par la vérification de la fiche."""
    if cible.exists() or cible.is_symlink():
        try:
            if os.path.samefile(source, cible):
                return "deja"
            if cible.is_file() and not cible.is_symlink() and cible.stat().st_size == source.stat().st_size:
                return "deja"
        except OSError:
            pass
        raise _LienImpossible(f"{cible} existe déjà et n'est pas ce fichier d'Ollama : rien n'est remplacé")
    try:
        os.link(source, cible)
    except OSError as e:
        if e.errno == errno.EXDEV or getattr(e, "winerror", None) == 17:          # 17 : ERROR_NOT_SAME_DEVICE
            raise _LienImpossible(f"le dossier d'Ollama ({source.parent}) et {cible.parent} sont sur deux volumes "
                                  f"différents : un lien physique y est impossible") from None
        raise _LienImpossible(f"lien physique impossible vers {cible} ({e.strerror or e})") from None
    return "cree"


def _dossier_pour(destination: Path, propre: str, identifiant: str) -> Path:
    """Le dossier du modèle : <destination>/<nom propre>, ou « -2 », « -3 »… s'il est pris par un autre modèle."""
    for i in range(1, 1000):
        d = destination / (propre if i == 1 else f"{propre}-{i}")
        if not d.exists():
            return d
        fiche = _lire_json(d / "lumen.json")
        if fiche is not None:
            if fiche.get("identifiant") == identifiant and (fiche.get("source") or {}).get("type") == "ollama":
                return d
        elif not any(d.iterdir()):
            return d
    raise _LienImpossible(f"trop de dossiers « {propre}-… » dans {destination}")


def _lire_entree(nom: str, manifeste: Path, blobs: Path) -> dict:
    """Ce qu'un manifeste d'Ollama dit d'un modèle (ou pourquoi on l'ignore : clé « raison »)."""
    entree = {"nom": nom, "manifeste": str(manifeste), "raison": None}
    try:
        couches = _lire_manifeste(manifeste, blobs)
    except (OSError, ValueError) as e:
        return {**entree, "raison": f"manifeste d'Ollama illisible ({e})"}
    poids = _blob(blobs, couches, "model")
    if poids is None:
        return {**entree, "raison": "pas de fichier de poids GGUF dans ce modèle d'Ollama"}
    if not poids[0].is_file():
        return {**entree, "raison": "fichier de poids absent du dossier d'Ollama (téléchargement inachevé ?)"}
    if not _est_gguf(poids[0]):
        return {**entree, "raison": "les poids de ce modèle d'Ollama ne sont pas au format GGUF"}
    vision = _blob(blobs, couches, "projector")
    if vision is not None and not (vision[0].is_file() and _est_gguf(vision[0])):
        vision = None
    params = _texte(blobs, couches, "params")
    try:
        params = json.loads(params) if params else None
    except ValueError:
        params = None
    return {**entree, "poids": poids, "vision": vision, "params": params if isinstance(params, dict) else None,
            "system": _texte(blobs, couches, "system"), "gabarit": _texte(blobs, couches, "template")}


def _reglages(entree: dict, gabarit_gguf: str | None) -> dict:
    different, ecarts = comparer_gabarits(entree["gabarit"], gabarit_gguf)
    return {"identifiant": entree["nom"], "params": entree["params"], "system": entree["system"],
            "gabarit_ollama": entree["gabarit"], "gabarit_different": different, "gabarit_ecarts": ecarts}


def _importer_groupe(groupe: list[dict], destination: Path, racine: Path) -> list[dict]:
    """Un fichier de poids d'Ollama (et tous les noms qui le partagent) : liens physiques + fiche ; un rapport par nom."""
    principal = groupe[0]
    _, propre = _noms_ollama(tuple(principal["parties"]))
    source_poids, empreinte = principal["poids"]
    vision = next((e["vision"] for e in groupe if e["vision"]), None)
    rapport = {"nom": principal["nom"], "manifeste": principal["manifeste"], "etat": None, "raison": None,
               "dossier": None, "modele": None, "vision": None, "preparation": None}
    try:
        dossier = _dossier_pour(destination, propre, principal["nom"])
    except _LienImpossible as e:
        return [{**rapport, "etat": "impossible", "raison": str(e)}]
    dossier.mkdir(parents=True, exist_ok=True)
    cible, cible_vision = dossier / "modele.gguf", dossier / "mmproj.gguf"
    reference, etats, crees = {}, [], []
    try:
        for s, c in [(source_poids, cible)] + ([(vision[0], cible_vision)] if vision else []):
            etats.append(_lier(s, c))
            if etats[-1] == "cree":
                crees.append(c)
    except _LienImpossible as e:
        for c in crees:                     # nos liens créés à l'instant (le blob d'Ollama, lui, ne bouge pas)
            try:
                c.unlink()
            except OSError:
                pass
        reference = {"modele.gguf": str(source_poids), **({"mmproj.gguf": str(vision[0])} if vision else {})}
        rapport["raison"] = (f"{e} : rien n'est copié, Lumen lira le modèle directement dans le dossier d'Ollama "
                             f"(s'il y est supprimé, il disparaîtra aussi de Lumen). Pour le ranger sans référence, "
                             f"choisissez une destination sur le même volume (--destination).")
    sha = {"modele.gguf": empreinte, **({"mmproj.gguf": vision[1]} if vision else {})}
    ancienne = _lire_json(dossier / "lumen.json")
    verification = {"etat": "a_faire", "raison": "SHA-256 de chaque fichier à comparer au nom de son blob, en tâche "
                                                 "de fond (verifier : long sur les gros modèles)"}
    if ancienne and ancienne.get("sha256") == sha and (ancienne.get("verification") or {}).get("etat") in (
            "faite", "echec"):
        verification = ancienne["verification"]                  # déjà vérifié : on garde le résultat
    gabarit_gguf = _gabarit_gguf(source_poids)
    complement = {**_reglages(principal, gabarit_gguf),
                  "alias": [_reglages(e, gabarit_gguf) for e in groupe[1:]], "verification": verification}
    if reference:
        complement.update(reference=reference, vision="mmproj.gguf" if vision else None)
    source = {"type": "ollama", "nom": principal["nom"], "manifeste": principal["manifeste"], "racine": str(racine),
              "blob": f"sha256:{empreinte}", "taille": source_poids.stat().st_size,
              "projecteur": f"sha256:{vision[1]}" if vision else None}
    deja = (not reference and all(x == "deja" for x in etats) and ancienne is not None
            and all(ancienne.get(k) == v for k, v in complement.items()) and ancienne.get("source") == source)
    if deja:
        fiche, etat = ancienne, "deja"
    else:
        fiche = preparer(source_poids if reference else cible, source=source, sha256=sha, complement=complement,
                         dossier=dossier if reference else None)
        etat = "reference" if reference else ("deja" if all(x == "deja" for x in etats) else "importe")
    resume = {k: fiche.get(k) for k in ("etat", "pris_en_charge", "raison")}
    rapports = [{**rapport, "etat": etat, "dossier": str(dossier), "modele": str(source_poids if reference else cible),
                 "vision": (str(vision[0]) if reference else str(cible_vision)) if vision else None,
                 "preparation": resume}]
    for e in groupe[1:]:
        rapports.append({**rapport, "nom": e["nom"], "manifeste": e["manifeste"], "etat": "alias",
                         "raison": f"même fichier que {principal['nom']} : alias dans sa fiche",
                         "dossier": str(dossier), "modele": rapports[0]["modele"], "vision": rapports[0]["vision"],
                         "preparation": resume})
    return rapports


def importer_ollama(destination: str | os.PathLike | None = None, racine: str | os.PathLike | None = None) -> list[dict]:
    """Reprend les modèles d'Ollama (voir l'en-tête du module) ; un rapport par nom : etat « importe », « deja »,
    « reference » (lien physique impossible : rien copié, fiche vers le blob), « alias » (même fichier qu'un autre
    nom), « impossible » ou « ignore » (raison donnée)."""
    racine = dossier_ollama(racine)
    destination = Path(destination or BIBLIOTHEQUE).expanduser().absolute()
    blobs = racine / "blobs"
    vus, ignores, groupes = set(), [], {}
    for sous in ("manifests-v2", "manifests"):
        base = racine / sous
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*")):
            parties = p.relative_to(base).parts
            if any(x.startswith(".") for x in parties) or not (p.is_file() or p.is_symlink()) or len(parties) < 2:
                continue
            nom, _ = _noms_ollama(parties)
            if nom in vus:                                       # déjà lu dans manifests-v2
                continue
            vus.add(nom)
            entree = {**_lire_entree(nom, p, blobs), "parties": list(parties)}
            if entree["raison"]:
                ignores.append({"nom": nom, "manifeste": str(p), "etat": "ignore", "raison": entree["raison"],
                                "dossier": None, "modele": None, "vision": None, "preparation": None})
            else:
                groupes.setdefault(entree["poids"][1], []).append(entree)
    rapports = []
    for groupe in groupes.values():
        rapports.extend(_importer_groupe(groupe, destination, racine))
    return rapports + ignores


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m lumen_moteur.preparation", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("chemin", nargs="?", help="modèle GGUF à préparer (ou dossier d'un seul modèle)")
    p.add_argument("--importer-ollama", action="store_true", help="reprendre les modèles d'Ollama (liens physiques)")
    p.add_argument("--destination", help="où les ranger (défaut : ~/.lumen/modeles)")
    p.add_argument("--ollama", help="dossier des modèles d'Ollama (défaut : OLLAMA_MODELS ou ~/.ollama/models)")
    p.add_argument("--tout", nargs="*", metavar="DOSSIER", help="préparer tous les modèles de ces dossiers")
    p.add_argument("--verifier", action="store_true", help="vérifier les SHA-256 du modèle CHEMIN (long)")
    p.add_argument("--calibrer-maintenant", action="store_true",
                   help="lancer la calibration du profil d'experts si aucun moteur ne tourne")
    p.add_argument("--executer-calibration", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    avec_chemin = a.verifier or a.executer_calibration
    if sum((a.chemin is not None and not avec_chemin, a.importer_ollama, a.tout is not None, avec_chemin)) != 1 \
            or (avec_chemin and not a.chemin):
        p.error("donnez un CHEMIN, --importer-ollama, --tout ou --verifier CHEMIN (un seul à la fois)")
    try:
        if a.executer_calibration:
            return executer_calibration(a.chemin)
        if a.verifier:
            sortie = verifier(a.chemin)
        elif a.importer_ollama:
            sortie = {"importes": importer_ollama(a.destination, a.ollama)}
        elif a.tout is not None:
            dossiers = a.tout or [str(BIBLIOTHEQUE), *([d for d in (os.environ.get("LUMEN_MODELES_DIRS") or "")
                                                        .split(os.pathsep) if d] or DOSSIERS_MODELES)]
            sortie = {"modeles": preparer_tout(dossiers, a.calibrer_maintenant)}
        else:
            sortie = preparer(a.chemin, calibrer_maintenant=a.calibrer_maintenant)
    except (OSError, ValueError) as e:
        json.dump({"erreur": str(e)}, sys.stdout, ensure_ascii=False)
        sys.stdout.write("\n")
        return 1
    json.dump(sortie, sys.stdout, ensure_ascii=False, default=str)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
