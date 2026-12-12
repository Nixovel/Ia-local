# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Serveur HTTP du moteur, compatible avec le sous-ensemble de l'API OpenAI qu'utilise Lumen (comme Strata) :
  GET  /v1/models, /props, /health
  POST /v1/chat/completions  (flux SSE ou réponse unique ; réflexion séparée ; appels d'outils)
  POST /lumen/memoire {"memoire": "rapide"|"econome"|"auto"}   (propre à Lumen) change le réglage de mémoire À CHAUD, sans
       recharger le modèle ni perdre les conversations gardées : attend la fin de la génération en cours, puis
       → 200 {"memoire", "applique": true, "duree_s", "attente_s", "empreinte_avant_octets", "empreinte_apres_octets", …}
       → 400 mode inconnu ; 501 générateur sans ce réglage (faux moteur des tests, par exemple)
  POST /v1/embeddings (OpenAI), /api/embed et /lumen/api/embed (Ollama)   plongements : lumen_moteur/embeddings.py ;
       un processus de discussion y répond 503 (aucun modèle d'embeddings chargé)

Prédiction multi-jetons (MTP, lot M1) : active par défaut si le modèle a une tête MTP (qwen35), coupée par
« --mtp non » (ou LUMEN_MTP=non) au lancement. Une requête peut la couper ou la borner : « draft_num_predict » (option
d'Ollama, à la racine ou dans « options » ; 0 : sans MTP) ou « speculative.n_max » (llama-server). /props l'annonce dans
« lumen_mtp » : disponible, actif, couches, raison (si absente), n du brouillon, taux d'acceptation, temps mesurés.

Un modèle d'embeddings (nomic-bert : drapeau Architecture.embeddings) a son propre processus, servi par
ServeurEmbeddings : les routes d'embeddings, /v1/models et /props ("embeddings": true) ; /v1/chat/completions y
répond 400 (« modèle d'embeddings : pas de discussion »), /lumen/memoire 501.

La génération elle-même est fournie par un « générateur » (voir Generateur) : notre moteur, ou un faux
générateur pour les tests. Le serveur s'occupe du reste : gabarit, jetons, découpage de la sortie.

Découpage de la sortie, jeton par jeton : par l'analyseur de la famille du modèle (lumen_moteur/outils_appel/, choisi
d'après l'en-tête GGUF), qui donne aussi les jetons d'arrêt et les réglages de réflexion du gabarit. Chez Qwen3.8 :
  <think> … </think>          → reasoning_content
  <tool_call> … </tool_call>  → tool_calls (format XML du modèle : <function=nom><parameter=clé>valeur</parameter>)
  le reste                    → content

Réflexion : chat_template_kwargs.enable_thinking (booléen) et reasoning_effort (niveau), comme les envoie
agent/strata.ts ; à défaut, « think » (booléen ou niveau, comme chez Ollama). L'analyseur les traduit dans les
variables que son gabarit comprend.
Plafond de réflexion (propre à Lumen, src/lib/reflexion.ts) : « reflexion_max » (jetons) et « reflexion_fin » (phrase).
Passé reflexion_max jetons de réflexion, le moteur écrit la phrase dans la réflexion, la referme (jeton « </think »
de la famille : Analyseur.fin_reflexion) et le modèle continue : il écrit sa réponse à la suite, dans la MÊME génération,
tout son brouillon en tête (rien n'est relu). POST /lumen/conclure {"texte"?} fait de même tout de suite pour la
génération en cours (« Répondre directement ») → {"applique": bool} (false : rien ne réfléchit, ou famille sans jeton
de fin de réflexion, ou générateur sans injection : faux générateur des tests). /props annonce « lumen_reflexion ».
Les jetons imposés passent par le générateur (generer(…, injection=…)) : ils sont lus d'un coup, comme un petit
morceau de prompt, puis la génération reprend après eux.
Socle intermédiaire (propre à Lumen, agent/strata.ts) : « lumen_socle » = nombre de caractères (points de code) du
début STABLE du contenu du message système (consignes et outils d'un mode, jusqu'à la mémoire de l'utilisateur). Le
serveur trouve ce texte dans le prompt rendu, en déduit la place en jetons (le plus long début commun entre les jetons
de ce début de prompt et ceux du prompt entier) et la passe au générateur (generer(…, socle=k)), qui y garde un
socle (en mémoire et sur le disque). Ignoré s'il est illisible, ou si le générateur ne le connaît pas.
Prompt plus long que le contexte : erreur 400 « … exceeds the available context size … » (libellé de llama-server,
que src/chat.ts reconnaît), avant toute réponse, même en flux.

Images (lot V1, lumen_moteur/vision/) : avec un projecteur de vision (fichier mmproj, chargé par __main__.py),
/props annonce modalities.vision et /v1/models input_modalities ["text", "image"]. Un message porte ses images en
contenu OpenAI ({"type": "image_url", "image_url": {"url": "data:image/png;base64,…"}}, ou une url en chaîne ; le
champ « images » d'Ollama est traduit ainsi par agent/strata.ts, texte d'abord). Le contenu reste une liste pour le
gabarit, qui écrit <|vision_start|><|image_pad|><|vision_end|> par image ; les images sont décodées
(erreur 400 si l'une est illisible, ou si le modèle n'a pas de projecteur), encodées dans l'ordre, puis placées
(chaque <|image_pad|> → n jetons) avant la vérification du contexte. Le générateur les reçoit pour la lecture du
prompt et ne reprend un instantané que si ses images sont les mêmes.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Iterator, Protocol

from . import embeddings, outils_appel
from .gabarit import Gabarit
from .outils_appel.qwen35 import Decoupeur, lire_appel_outil  # noqa: F401  (anciens noms de ce module)
from .tokeniseur import Tokeniseur


@dataclass
class Echantillonnage:
    temperature: float = 0.6
    top_p: float = 0.95
    top_k: int = 20
    graine: int | None = None
    brouillon: int | None = None     # MTP (lot M1) : jetons de brouillon au plus ; None : automatique ; 0 : coupé


class Generateur(Protocol):
    nom: str                 # nom du modèle annoncé dans /v1/models
    contexte: int            # nombre maximal de jetons (prompt + réponse)
    chemin_modele: str
    reutilises: int          # jetons du dernier prompt repris d'un cache (au lieu d'être relus)

    def generer(self, ids: list[int], max_jetons: int, ech: Echantillonnage, arret: set[int]) -> Iterator[int]:
        """Lit le prompt `ids` puis produit les jetons un par un, jusqu'à un jeton d'arrêt (inclus) ou max_jetons."""
        ...


# ---------- requêtes

class ContexteDepasse(ValueError):
    """Prompt plus long que le contexte : erreur 400, au libellé de llama-server (« exceeds the available context
    size »), que src/chat.ts reconnaît pour raccourcir la conversation."""

    def __init__(self, jetons: int, contexte: int):
        super().__init__(f"le prompt ({jetons} jetons) dépasse le contexte du moteur ({contexte}) : the request "
                         f"({jetons} tokens) exceeds the available context size ({contexte} tokens), try increasing it")
        self.jetons, self.contexte = jetons, contexte


def _reflexion_demandee(corps: dict, kw: dict) -> tuple[bool | None, str | None]:
    """(réflexion, niveau) demandés : chat_template_kwargs d'abord (agent/strata.ts), sinon « think » (booléen ou
    niveau, comme l'API d'Ollama) ou « reasoning_effort » (OpenAI)."""
    reflexion, niveau = kw.get("enable_thinking"), kw.get("reasoning_effort")
    if reflexion is None and niveau is None:
        think = corps.get("think", corps.get("reasoning_effort"))
        if isinstance(think, bool):
            reflexion = think
        elif isinstance(think, str) and think.strip():
            reflexion, niveau = True, think.strip()
    return reflexion, niveau


def _plafond_reflexion(corps: dict) -> tuple[int | None, str]:
    """(reflexion_max, reflexion_fin) demandés (voir l'en-tête) ; (None, "") sans plafond. Un plafond illisible ou
    inférieur à 1 est ignoré (la requête n'est pas refusée pour si peu)."""
    v = corps.get("reflexion_max")
    try:
        n = None if v is None or isinstance(v, bool) else int(v)
    except (TypeError, ValueError):
        n = None
    fin = corps.get("reflexion_fin")
    return (n if n and n > 0 else None), (fin.strip()[:400] if isinstance(fin, str) else "")


def _brouillon_demande(corps: dict) -> int | None:
    """Jetons de brouillon MTP demandés (lot M1) : « draft_num_predict » (option d'Ollama, à la racine ou dans
    « options »), ou « speculative.n_max » (llama-server) ; 0 coupe le MTP pour cette requête ; None : automatique."""
    options = corps.get("options") if isinstance(corps.get("options"), dict) else {}
    for v in (corps.get("draft_num_predict"), options.get("draft_num_predict"), corps.get("speculative.n_max")):
        if v is not None and not isinstance(v, bool):
            try:
                return max(0, int(v))
            except (TypeError, ValueError):
                raise ValueError(f"draft_num_predict = {v!r} : un entier ≥ 0 attendu") from None
    return None


def identifiant_appel() -> str:
    """Identifiant d'un appel d'outil rendu au client : 9 caractères alphanumériques (ceux qu'exigent les gabarits de
    Mistral Small 3.1 et 3.2 quand l'appel revient dans l'historique ; « call_ » + 24 les faisait échouer)."""
    return uuid.uuid4().hex[:9]


def _messages_pour_gabarit(messages: list[dict]) -> list[dict]:
    """OpenAI → gabarit : les arguments d'outils (chaîne JSON chez OpenAI) deviennent des dictionnaires."""
    sortie = []
    for m in messages:
        m = dict(m)
        if m.get("tool_calls"):
            appels = []
            for a in m["tool_calls"]:
                f = dict(a.get("function", a))
                if isinstance(f.get("arguments"), str):
                    try:
                        f["arguments"] = json.loads(f["arguments"] or "{}")
                    except ValueError:
                        f["arguments"] = {}
                appels.append({**a, "function": f, **f})
            m["tool_calls"] = appels
        sortie.append(m)
    return sortie


def images_des_messages(messages: list[dict]) -> list[str]:
    """Les images des messages, dans l'ordre où le gabarit les écrit : les éléments d'un contenu en liste qui ont
    « image_url » ou « image », ou le type « image » (règle du gabarit de Qwen3.5). Une image sans data URL ni base64
    lève ValueError (erreur 400)."""
    sources = []
    for m in messages:
        contenu = m.get("content")
        if not isinstance(contenu, list):
            continue
        for e in contenu:
            if not isinstance(e, dict) or not ("image_url" in e or "image" in e or e.get("type") == "image"):
                continue
            v = e.get("image_url", e.get("image"))
            if isinstance(v, dict):
                v = v.get("url") or v.get("data")
            if v is None:
                v = e.get("url") or e.get("data")
            if not isinstance(v, str) or not v.strip():
                raise ValueError("image sans contenu : une data URL « data:image/png;base64,… » est attendue")
            sources.append(v)
    return sources


def memoire_mlx() -> dict | None:
    """Mémoire de MLX dans ce processus (octets) : active, pic depuis le démarrage, tampons libres ; None si MLX n'est
    pas chargé (PC, embeddings : rien n'est importé ici)."""
    mx = sys.modules.get("mlx.core")
    if mx is None:
        return None
    try:
        return {"active": int(mx.get_active_memory()), "pic": int(mx.get_peak_memory()),
                "tampons": int(mx.get_cache_memory())}
    except (AttributeError, RuntimeError):
        return None


def empreinte_octets() -> int:
    """Mémoire du processus en RAM (octets) ; 0 si inconnue (Linux : Lumen lit la RSS lui-même, avec ps).
    macOS : empreinte physique (ri_phys_footprint de proc_pid_rusage), comme le « Mémoire » du Moniteur d'activité ;
    elle compte la mémoire de la puce graphique de MLX, que la RSS sous-estime.
    Windows : ensemble de travail (WorkingSetSize de GetProcessMemoryInfo), les pages vraiment en RAM, projections
    mmap des poids comprises (un modèle lu sur le processeur seul y est tout entier). Pas la mémoire privée engagée :
    avec une carte, elle suit ce qui est sur la carte (mesuré sur un moteur chargé : 15,6 Go engagés, 3 Go en RAM au
    plus haut, 12,6 Gio sur la carte), qui serait alors comptée deux fois."""
    try:
        import ctypes

        if os.name == "nt":
            return _ensemble_de_travail()
        import struct

        tampon = ctypes.create_string_buffer(512)
        if ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage(os.getpid(), 4, tampon) != 0:
            return 0
        return struct.unpack_from("<Q", tampon, 16 + 7 * 8)[0]      # rusage_info_v4 : 8e champ après l'uuid
    except (OSError, AttributeError):
        return 0


def _ensemble_de_travail(pid: int | None = None) -> int:
    """Windows : ensemble de travail du processus `pid` (ce processus par défaut), en octets ; 0 si illisible."""
    import ctypes
    from ctypes import wintypes

    class Compteurs(ctypes.Structure):                   # PROCESS_MEMORY_COUNTERS
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
            (n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                                           "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                                           "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]

    noyau = ctypes.WinDLL("kernel32", use_last_error=True)
    noyau.GetCurrentProcess.restype = wintypes.HANDLE
    noyau.OpenProcess.restype = wintypes.HANDLE
    noyau.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    noyau.CloseHandle.argtypes = [wintypes.HANDLE]
    noyau.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Compteurs), wintypes.DWORD]
    noyau.K32GetProcessMemoryInfo.restype = wintypes.BOOL
    # PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ : lecture seule (pour un autre processus, dans les tests)
    poignee = noyau.GetCurrentProcess() if pid is None else noyau.OpenProcess(0x1000 | 0x0010, False, pid)
    if not poignee:
        return 0
    try:
        c = Compteurs(cb=ctypes.sizeof(Compteurs))
        return int(c.WorkingSetSize) if noyau.K32GetProcessMemoryInfo(poignee, ctypes.byref(c), c.cb) else 0
    finally:
        if pid is not None:
            noyau.CloseHandle(poignee)


def memoire_carte_windows(pid: int | None = None) -> int | None:
    """Windows : mémoire dédiée de la carte graphique occupée par le processus `pid` (ce processus par défaut), en
    octets, toutes cartes confondues : le compteur « \\GPU Process Memory(pid_…)\\Dedicated Usage » du système, celui
    de la colonne « Mémoire GPU dédiée » du Gestionnaire des tâches (tampons CUDA, contexte et réserve de ggml-cuda
    compris). nvidia-smi ne la donne pas par processus sous Windows. 0 si le processus n'a rien sur la carte ; None si
    le compteur est illisible."""
    import ctypes
    from ctypes import wintypes

    class Valeur(ctypes.Structure):                      # PDH_FMT_COUNTERVALUE (CStatus, puis l'union en LONGLONG)
        _fields_ = [("CStatus", wintypes.DWORD), ("largeValue", ctypes.c_longlong)]

    class Element(ctypes.Structure):                     # PDH_FMT_COUNTERVALUE_ITEM_W
        _fields_ = [("szName", ctypes.c_wchar_p), ("FmtValue", Valeur)]

    PDH_FMT_LARGE, PDH_MORE_DATA, PDH_NO_DATA = 0x400, 0x800007D2, 0x800007D5
    try:
        pdh = ctypes.WinDLL("pdh")
    except OSError:
        return None
    pdh.PdhOpenQueryW.argtypes = [wintypes.LPCWSTR, ctypes.c_size_t, ctypes.POINTER(ctypes.c_void_p)]
    pdh.PdhAddEnglishCounterW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR, ctypes.c_size_t,
                                          ctypes.POINTER(ctypes.c_void_p)]
    pdh.PdhCollectQueryData.argtypes = [ctypes.c_void_p]
    pdh.PdhGetFormattedCounterArrayW.argtypes = [ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD),
                                                 ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p]
    pdh.PdhCloseQuery.argtypes = [ctypes.c_void_p]
    for f in (pdh.PdhOpenQueryW, pdh.PdhAddEnglishCounterW, pdh.PdhCollectQueryData,
              pdh.PdhGetFormattedCounterArrayW, pdh.PdhCloseQuery):
        f.restype = wintypes.DWORD
    requete, compteur = ctypes.c_void_p(), ctypes.c_void_p()
    if pdh.PdhOpenQueryW(None, 0, ctypes.byref(requete)) != 0:
        return None
    try:
        # « pid_1234_* » : une instance par carte (luid) ; le « _ » écarte pid_12345
        chemin = f"\\GPU Process Memory(pid_{os.getpid() if pid is None else int(pid)}_*)\\Dedicated Usage"
        if pdh.PdhAddEnglishCounterW(requete, chemin, 0, ctypes.byref(compteur)) != 0:
            return None
        r = pdh.PdhCollectQueryData(requete)
        if r == PDH_NO_DATA:
            return 0
        if r != 0:
            return None
        taille, nombre = wintypes.DWORD(0), wintypes.DWORD(0)
        r = pdh.PdhGetFormattedCounterArrayW(compteur, PDH_FMT_LARGE, ctypes.byref(taille), ctypes.byref(nombre), None)
        if r != PDH_MORE_DATA:
            return 0 if r == 0 or not nombre.value else None
        tampon = ctypes.create_string_buffer(taille.value)
        if pdh.PdhGetFormattedCounterArrayW(compteur, PDH_FMT_LARGE, ctypes.byref(taille), ctypes.byref(nombre),
                                            tampon) != 0:
            return None
        elements = ctypes.cast(tampon, ctypes.POINTER(Element))
        return sum(max(0, int(elements[i].FmtValue.largeValue)) for i in range(nombre.value)
                   if elements[i].FmtValue.CStatus in (0, 1))      # PDH_CSTATUS_VALID_DATA, _NEW_DATA
    finally:
        pdh.PdhCloseQuery(requete)


def octets_carte(F) -> int | None:
    """Mémoire de ce processus sur une carte graphique à part (octets), pour size_vram de /api/ps (agent/moteurs.ts) :
    0 sur le processeur seul ; sous Windows, mesurée (memoire_carte_windows) ; ailleurs, au moins les poids rangés sur
    la carte (arène de ggml). None si on ne sait pas : pas de calcul connu (faux générateur des tests, qwen4exp), ou
    MLX (mémoire unifiée du Mac : Lumen compte alors tout sur la puce)."""
    if F is None:
        return None
    m = getattr(F, "m", None)                            # ggml : le Moteur de calcul/ggml/graphe.py
    if m is None:
        return None if getattr(F, "puce", "cpu") != "cpu" else 0
    if getattr(m, "be_carte", None) is None:
        return 0
    if os.name == "nt":
        mesure = memoire_carte_windows()
        if mesure is not None:
            return mesure
    arene = getattr(m, "arene_carte", None)
    return int(arene.octets) if arene is not None else 0


class Serveur:
    embeddings = False                                  # processus de discussion (voir ServeurEmbeddings)

    def __init__(self, gen: Generateur, tok: Tokeniseur, gabarit: Gabarit, meta: dict,
                 analyseur: outils_appel.Analyseur | None = None, projecteur=None):
        self.gen, self.tok, self.gabarit, self.meta = gen, tok, gabarit, meta
        self.projecteur = projecteur                    # vision/ (déjà branché sur le modèle), ou None : texte seul
        # Dernières images encodées, par empreinte des pixels : Lumen renvoie toutes les images d'une conversation à
        # chaque tour, on ne les réencode pas (1,5 à 2,5 s chacune sur le processeur)
        self._images: dict[tuple, Any] = {}
        # Famille du modèle (outils_appel), d'après l'en-tête : découpage de la sortie, arrêts, réflexion
        self.analyseur = analyseur or outils_appel.analyseur(meta, tok)
        self.arret = self.analyseur.arrets
        self._verrou = threading.Lock()                 # une génération à la fois
        # Génération en cours (plafond de réflexion, /lumen/conclure) : découpeur, phrase à écrire avant de refermer
        self._en_cours: dict | None = None
        self._socles_connus: dict[str, int] = {}        # début stable du prompt → place en jetons (lumen_socle)

    # Réponse de /props : ce que lit agent/strata.ts (gabarit, fichier, capacités)
    def props(self) -> dict:
        return {
            "model_alias": self.gen.nom,
            "model_path": self.gen.chemin_modele,
            "chat_template": self.meta.get("tokenizer.chat_template", ""),
            "chat_template_caps": {"supports_tools": True, "supports_tool_calls": True, "supports_system_role": True},
            "modalities": {"vision": self.projecteur is not None},
            # Projecteur de vision (fichier mmproj) et nombre maximal de jetons par image
            "lumen_vision": None if self.projecteur is None else {
                "projecteur": getattr(self.projecteur, "chemin", ""),
                "max_jetons": getattr(self.projecteur, "max_jetons", None)},
            "default_generation_settings": {"n_ctx": self.gen.contexte},
            # Contexte choisi d'après la mémoire (contexte.py, --contexte auto) : plafond, place, raison ; None sinon
            "lumen_contexte": getattr(self.gen, "contexte_detail", None),
            "build_info": "Lumen moteur",
            "embeddings": False,
            # Réglage de mémoire du moteur (« rapide », « econome » ou « auto ») : Lumen le compare au réglage choisi
            "lumen_memoire": self.memoire(),
            # Réglage « auto » (pression.py) : bonus d'arène en place, son maximum, la raison, le dernier relevé ; None
            # hors de ce réglage
            "lumen_memoire_auto": self.gen.etat_auto() if hasattr(self.gen, "etat_auto") else None,
            # Mémoire réelle du processus (octets) en RAM, et sur la carte graphique : /api/ps de Lumen (size, size_vram)
            "lumen_empreinte_octets": empreinte_octets(),
            # Mémoire de MLX (Mac) : active, pic depuis le démarrage, tampons libres gardés ; None sans MLX chargé
            "lumen_mlx_octets": memoire_mlx(),
            "lumen_carte_octets": octets_carte(getattr(getattr(self.gen, "modele", None), "F", None)),
            # Cache d'experts (places, réussites, lectures sur le SSD) : mesures et diagnostic
            "lumen_cache": self._stats_cache(),
            # Prédiction multi-jetons (lot M1) : tête chargée, active, taux d'acceptation, n du brouillon
            # Plafond de réflexion et « Répondre directement » (voir l'en-tête) : possibles avec ce modèle ?
            "lumen_reflexion": {"plafond": self._peut_refermer(), "conclure": self._peut_refermer()},
            "lumen_mtp": self.gen.etat_mtp() if hasattr(self.gen, "etat_mtp") else {"disponible": False,
                                                                                    "actif": False},
            # Plan de placement (placement.Plan.vers_dict, lot P3 : F-ggml avec une carte) ; Lumen en tire size_vram
            # dans /lumen/api/ps (agent/moteurs.ts). None : pas de plan (Mac, processeur seul)
            "lumen_plan": self._plan(),
            # États gardés sur le disque d'un démarrage à l'autre (cache_disque.py) : fichiers, octets, lectures,
            # écritures ; None : pas de cache sur le disque (architecture sans export d'état, PC, tests)
            "lumen_cache_disque": self.gen.etat_cache_disque() if hasattr(self.gen, "etat_cache_disque") else None,
        }

    def _plan(self) -> dict | None:
        plan = getattr(getattr(getattr(self.gen, "modele", None), "F", None), "plan", None)
        return plan.vers_dict() if hasattr(plan, "vers_dict") else None

    def _stats_cache(self) -> dict | None:
        experts = getattr(getattr(self.gen, "modele", None), "experts", None)
        return experts.stats() if hasattr(experts, "stats") else None

    def memoire(self) -> str | None:
        """Réglage de mémoire en cours (« rapide », « econome » ou « auto »), si le générateur en a un."""
        return (getattr(self.gen, "memoire_reglee", None) or getattr(getattr(self.gen, "modele", None), "memoire", None)
                or getattr(self.gen, "memoire", None))

    def changer_memoire(self, memoire: str) -> dict:
        """Réglage de mémoire à chaud (voir l'en-tête) : entre deux générations, sous le même verrou."""
        if not hasattr(self.gen, "changer_memoire"):
            raise NotImplementedError("ce générateur n'a pas de réglage de mémoire")
        if memoire not in ("rapide", "econome", "auto"):
            raise ValueError(f"réglage de mémoire « {memoire} » inconnu (rapide, econome ou auto)")
        t0 = time.perf_counter()
        with self._verrou:                              # une génération en cours finit d'abord
            t1 = time.perf_counter()
            avant = empreinte_octets()
            if self.memoire() == memoire:
                detail = {"deja": True}
            else:
                detail = self.gen.changer_memoire(memoire)
            apres = empreinte_octets()
            t2 = time.perf_counter()
        print(f"mémoire : réglage « {memoire} » appliqué en {t2 - t1:.2f} s (attente {t1 - t0:.1f} s), empreinte "
              f"{avant / 2**30:.1f} → {apres / 2**30:.1f} Gio", flush=True)
        return {"memoire": memoire, "applique": True, "duree_s": round(t2 - t1, 3), "attente_s": round(t1 - t0, 3),
                "empreinte_avant_octets": avant, "empreinte_apres_octets": apres, **detail}

    def modeles(self) -> dict:
        return {"object": "list", "data": [{
            "id": self.gen.nom, "object": "model", "owned_by": "lumen", "status": {"value": "loaded"},
            "context_length": self.gen.contexte, "max_model_len": self.gen.contexte,
            "architecture": {"input_modalities": ["text", "image"] if self.projecteur is not None else ["text"],
                             "output_modalities": ["text"]},
        }]}

    def prompt(self, corps: dict) -> str:
        """Le texte que voit le modèle : gabarit, outils, réflexion traduite pour la famille (Analyseur)."""
        kw = corps.get("chat_template_kwargs") or {}
        reflexion, niveau = self.analyseur.reglages_reflexion(*_reflexion_demandee(corps, kw))
        return self.gabarit.rendre(
            _messages_pour_gabarit(corps.get("messages") or []), outils=corps.get("tools") or None,
            reflexion=reflexion, niveau=niveau, garder_reflexions=kw.get("preserve_thinking"),
        )

    def completer(self, corps: dict) -> Iterator[dict]:
        """Prépare la réponse puis rend l'itérateur de ses évènements : {"reflexion"|"texte": str}, {"outil": appel},
        puis {"fin": …}. Gabarit, jetons et contexte sont vérifiés ici, tout de suite : une erreur (ValueError,
        ContexteDepasse) part en 400 avant la moindre réponse, même en flux."""
        outils = corps.get("tools") or None
        sources = images_des_messages(corps.get("messages") or [])
        if sources and self.projecteur is None:
            raise ValueError("ce modèle ne lit pas les images : aucun projecteur de vision (fichier mmproj) chargé")
        pretes = [self.projecteur.pretraiter(s) for s in sources]      # image illisible : 400 avant toute réponse
        prompt = self.prompt(corps)
        ids = self.tok.encoder(prompt)
        images: list = []
        if pretes:
            t0 = time.perf_counter()
            with self._verrou:                          # le backend de calcul ne sert qu'à un calcul à la fois
                encodees = [self._encoder(p) for p in pretes]
            ids, images = self.projecteur.placer(ids, encodees, self.meta)
            print(f"images : {len(images)} prête(s) en {time.perf_counter() - t0:.1f} s, "
                  f"{sum(im.jetons for im in images)} jetons", flush=True)
        reste = self.gen.contexte - len(ids)
        if reste <= 0:
            raise ContexteDepasse(len(ids), self.gen.contexte)
        max_jetons = min(int(corps.get("max_tokens") or corps.get("max_completion_tokens") or reste), reste)
        ech = Echantillonnage(
            temperature=float(corps.get("temperature", 0.6)), top_p=float(corps.get("top_p", 0.95)),
            top_k=int(corps.get("top_k", 20)), graine=corps.get("seed"), brouillon=_brouillon_demande(corps),
        )
        socle = self.place_socle(corps, prompt, ids) if getattr(self.gen, "socles_intermediaires", False) else None
        return self._produire(ids, max_jetons, ech, self.analyseur.decoupeur(prompt, outils), images,
                              plafond=_plafond_reflexion(corps), socle=socle)

    SOCLE_MIN_CARACTERES = 200                          # un début stable plus court ne vaut pas un socle

    def place_socle(self, corps: dict, prompt: str, ids: list[int]) -> int | None:
        """Place en jetons du socle intermédiaire demandé par « lumen_socle » (voir l'en-tête), ou None."""
        v = corps.get("lumen_socle")
        if isinstance(v, bool) or not isinstance(v, (int, float)) or int(v) < self.SOCLE_MIN_CARACTERES:
            return None
        messages = corps.get("messages") or []
        systeme = messages[0].get("content") if messages and messages[0].get("role") == "system" else None
        if not isinstance(systeme, str) or int(v) > len(systeme):
            return None
        stable = systeme[: int(v)]
        i = prompt.find(stable)
        if i < 0:
            return None
        debut = prompt[: i + len(stable)]
        cle = hashlib.sha256(debut.encode()).hexdigest()
        k = self._socles_connus.get(cle)
        if k is None:
            jetons = self.tok.encoder(debut)
            # le plus long début commun : une fusion de jetons à la jonction ne décale rien
            k = next((j for j, (a, b) in enumerate(zip(jetons, ids)) if a != b), min(len(jetons), len(ids)))
            self._socles_connus[cle] = k
            while len(self._socles_connus) > 32:
                del self._socles_connus[next(iter(self._socles_connus))]
        return k if 0 < k < len(ids) else None

    # ---------- plafond de réflexion, « Répondre directement » (voir l'en-tête)

    FIN_PLAFOND = "Temps de réflexion écoulé : je m'appuie sur ce que j'ai déjà décidé et je réponds maintenant."
    FIN_CONCLURE = "On me demande de répondre tout de suite : je m'appuie sur ce que j'ai déjà décidé et je réponds maintenant."

    def _peut_refermer(self) -> bool:
        return self.analyseur.fin_reflexion() is not None and bool(getattr(self.gen, "injection", False))

    def _fermeture(self, phrase: str) -> list[int]:
        """Jetons imposés pour refermer la réflexion : la phrase (sans jetons spéciaux : elle vient d'une requête), le jeton
        de fin de réflexion, puis la ligne vide que le gabarit met avant la réponse."""
        return (self.tok.encoder("\n\n" + phrase.strip() + "\n", speciaux=False) + [self.analyseur.fin_reflexion()]
                + self.tok.encoder("\n\n", speciaux=False))

    def conclure(self, texte: str | None = None) -> dict:
        """Referme tout de suite la réflexion de la génération en cours (POST /lumen/conclure) : la phrase est écrite au
        prochain jeton, puis le modèle répond à la suite. Sans effet si rien ne réfléchit."""
        en_cours = self._en_cours
        if en_cours is None or not self._peut_refermer():
            return {"applique": False, "raison": "aucune génération" if en_cours is None else "pas possible avec ce modèle"}
        if en_cours["referme"] or getattr(en_cours["decoupe"], "mode", None) != "reflexion":
            return {"applique": False, "raison": "pas en réflexion"}
        en_cours["phrase"] = (str(texte).strip()[:400] if texte else "") or self.FIN_CONCLURE
        en_cours["raison"] = "à la demande"
        return {"applique": True}

    IMAGES_GARDEES = 8                                  # ≤ 8 × 1 024 jetons × E × 4 octets (≈ 170 Mo pour le 27B)

    def _encoder(self, prete):
        """L'image prétraitée encodée, ou reprise du cache si ses pixels (empreinte, taille) y sont déjà ; à appeler
        sous le verrou. Les images gardées ne sont jamais modifiées (placer en fait des copies)."""
        cle = (prete.empreinte, prete.taille)
        image = self._images.pop(cle, None)
        if image is None:
            image = self.projecteur.encoder(prete)
        self._images[cle] = image                       # la plus récente en dernier
        while len(self._images) > self.IMAGES_GARDEES:
            del self._images[next(iter(self._images))]
        return image

    def _produire(self, ids: list[int], max_jetons: int, ech: Echantillonnage, decoupe,
                  images: list | None = None, plafond: tuple[int | None, str] = (None, ""),
                  socle: int | None = None) -> Iterator[dict]:
        n, raison = 0, "length"
        avec_images = {"images": images} if images else {}       # les faux générateurs des tests n'en ont pas
        if socle is not None:
            avec_images["socle"] = socle                        # (place_socle : seulement si le générateur le connaît)
        reflexion_max, reflexion_fin = plafond
        en_cours: dict = {"decoupe": decoupe, "phrase": None, "raison": "", "referme": False}
        pensee = 0                                              # jetons de réflexion écrits

        def injection() -> list[int]:
            """Appelée par le générateur entre deux jetons (tous les jetons rendus sont déjà passés par le découpeur) :
            les jetons qui referment la réflexion, si on l'a demandé et qu'elle est toujours ouverte."""
            phrase = en_cours["phrase"]
            if phrase is None:
                return []
            en_cours["phrase"] = None
            if getattr(decoupe, "mode", None) != "reflexion":
                return []                                       # refermée par le modèle entre-temps
            en_cours["referme"] = True
            print(f"réflexion refermée ({en_cours['raison']}) après {pensee} jetons", flush=True)
            return self._fermeture(phrase)

        avec_injection = {"injection": injection} if self._peut_refermer() else {}
        with self._verrou:
            self._en_cours = en_cours
            try:
                for i in self.gen.generer(ids, max_jetons, ech, self.arret, **avec_images, **avec_injection):
                    n += 1
                    if i in self.arret:
                        raison = "stop"
                        break
                    for genre, valeur in decoupe.ajouter(i):
                        yield {genre: valeur}
                    if avec_injection and not en_cours["referme"] and getattr(decoupe, "mode", None) == "reflexion":
                        pensee += 1
                        if reflexion_max and pensee >= reflexion_max and en_cours["phrase"] is None:
                            en_cours["phrase"] = reflexion_fin or self.FIN_PLAFOND
                            en_cours["raison"] = f"plafond de {reflexion_max} jetons"
                else:
                    raison = "length" if n >= max_jetons else "stop"
                for genre, valeur in decoupe.finir():
                    yield {genre: valeur}
            finally:
                self._en_cours = None
        yield {"fin": raison, "jetons_prompt": len(ids), "jetons_sortie": n, "reutilises": self.gen.reutilises}


PAS_DE_DISCUSSION = ("modèle d'embeddings : pas de discussion (ce moteur ne sert que les plongements : /v1/embeddings, "
                     "/api/embed)")


class ServeurEmbeddings:
    """Le processus d'un modèle d'embeddings (embeddings.charger) : mêmes /v1/models, /props et /health que Serveur,
    les routes d'embeddings, et un refus clair pour la discussion et le réglage de mémoire."""

    embeddings = True

    def __init__(self, encodeur, nom: str, meta: dict):
        self.encodeur, self.nom, self.meta = encodeur, nom, meta

    def props(self) -> dict:
        e = self.encodeur
        return {
            "model_alias": self.nom,
            "model_path": getattr(e, "chemin", ""),
            "chat_template": "",
            "chat_template_caps": {"supports_tools": False, "supports_tool_calls": False,
                                   "supports_system_role": False},
            "modalities": {"vision": False},
            "default_generation_settings": {"n_ctx": e.capacite},
            "build_info": "Lumen moteur",
            "embeddings": True,
            "embedding_length": e.dimension,
            "lumen_calcul": getattr(getattr(e, "F", None), "nom", None),
            "lumen_memoire": None,
            "lumen_empreinte_octets": empreinte_octets(),
            "lumen_carte_octets": octets_carte(getattr(e, "F", None)),
            "lumen_cache": None,
        }

    def modeles(self) -> dict:
        return {"object": "list", "data": [{
            "id": self.nom, "object": "model", "owned_by": "lumen", "status": {"value": "loaded"},
            "context_length": self.encodeur.capacite, "max_model_len": self.encodeur.capacite,
            "architecture": {"input_modalities": ["text"], "output_modalities": ["embedding"]},
            "embeddings": True, "embedding_length": self.encodeur.dimension,
        }]}

    def memoire(self) -> None:
        return None

    def changer_memoire(self, memoire: str) -> dict:
        raise NotImplementedError("modèle d'embeddings : pas de réglage de mémoire")


# ---------- HTTP

def _gestionnaire(serveur: Serveur | ServeurEmbeddings):
    class Gestionnaire(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):                    # pas de journal à chaque requête
            pass

        def _json(self, statut: int, donnees: Any):
            corps = json.dumps(donnees, ensure_ascii=False).encode()
            self.send_response(statut)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(corps)))
            self.end_headers()
            self.wfile.write(corps)

        def do_GET(self):
            chemin = self.path.split("?")[0]
            if chemin == "/v1/models":
                return self._json(200, serveur.modeles())
            if chemin == "/props":
                return self._json(200, serveur.props())
            if chemin == "/health":
                return self._json(200, {"status": "ok"})
            self._json(404, {"error": {"message": f"route inconnue : {chemin}"}})

        def do_POST(self):
            chemin = self.path.split("?")[0]
            if chemin not in ("/v1/chat/completions", "/lumen/memoire", "/lumen/conclure") and chemin not in embeddings.ROUTES:
                return self._json(404, {"error": {"message": "route inconnue"}})
            try:
                corps = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            except ValueError:
                return self._json(400, {"error": {"message": "JSON invalide"}})
            if chemin in embeddings.ROUTES:
                return self._json(*embeddings.repondre(corps, chemin, getattr(serveur, "encodeur", None)))
            if chemin == "/lumen/conclure":
                if serveur.embeddings:
                    return self._json(200, {"applique": False, "raison": PAS_DE_DISCUSSION})
                return self._json(200, serveur.conclure((corps or {}).get("texte")))
            if chemin == "/lumen/memoire":
                try:
                    return self._json(200, serveur.changer_memoire(str((corps or {}).get("memoire") or "")))
                except NotImplementedError as e:
                    return self._json(501, {"error": {"message": str(e)}})
                except ValueError as e:
                    return self._json(400, {"error": {"message": str(e)}})
            if serveur.embeddings:
                return self._json(400, {"error": {"code": 400, "message": PAS_DE_DISCUSSION,
                                                  "type": "invalid_request_error"}})
            ident, cree, modele = f"chatcmpl-{uuid.uuid4().hex[:24]}", int(time.time()), serveur.gen.nom
            try:
                evenements = serveur.completer(corps)
                if corps.get("stream"):
                    self._flux(evenements, corps, ident, cree, modele)
                else:
                    self._unique(evenements, ident, cree, modele)
            except (BrokenPipeError, ConnectionResetError):
                pass                                       # le client est parti (bouton « Arrêter ») : on s'arrête
            except ContexteDepasse as e:                   # mêmes champs que llama-server
                self._json(400, {"error": {"code": 400, "message": str(e), "type": "exceed_context_size_error",
                                           "n_prompt_tokens": e.jetons, "n_ctx": e.contexte}})
            except ValueError as e:
                self._json(400, {"error": {"message": str(e)}})

        def _flux(self, evenements, corps, ident, cree, modele):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            def envoyer(donnees: dict):
                self.wfile.write(f"data: {json.dumps(donnees, ensure_ascii=False)}\n\n".encode())
                self.wfile.flush()

            def morceau(delta: dict, fin: str | None = None):
                envoyer({"id": ident, "object": "chat.completion.chunk", "created": cree, "model": modele,
                         "choices": [{"index": 0, "delta": delta, "finish_reason": fin}]})

            morceau({"role": "assistant", "content": ""})
            nb_outils = 0
            for ev in evenements:
                if "reflexion" in ev:
                    morceau({"reasoning_content": ev["reflexion"]})
                elif "texte" in ev:
                    morceau({"content": ev["texte"]})
                elif "outil" in ev:
                    a = ev["outil"]
                    morceau({"tool_calls": [{"index": nb_outils, "id": identifiant_appel(), "type": "function",
                                             "function": {"name": a["name"], "arguments": json.dumps(a["arguments"], ensure_ascii=False)}}]})
                    nb_outils += 1
                elif "fin" in ev:
                    morceau({}, "tool_calls" if nb_outils else ev["fin"])
                    if (corps.get("stream_options") or {}).get("include_usage"):
                        envoyer({"id": ident, "object": "chat.completion.chunk", "created": cree, "model": modele, "choices": [],
                                 "usage": {"prompt_tokens": ev["jetons_prompt"], "completion_tokens": ev["jetons_sortie"],
                                           "total_tokens": ev["jetons_prompt"] + ev["jetons_sortie"],
                                           "prompt_tokens_details": {"cached_tokens": ev["reutilises"]}}})
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            self.close_connection = True

        def _unique(self, evenements, ident, cree, modele):
            texte, reflexion, appels, fin = "", "", [], {}
            for ev in evenements:
                texte += ev.get("texte", "")
                reflexion += ev.get("reflexion", "")
                if "outil" in ev:
                    a = ev["outil"]
                    appels.append({"id": identifiant_appel(), "type": "function",
                                   "function": {"name": a["name"], "arguments": json.dumps(a["arguments"], ensure_ascii=False)}})
                if "fin" in ev:
                    fin = ev
            message: dict[str, Any] = {"role": "assistant", "content": texte}
            if reflexion:
                message["reasoning_content"] = reflexion
            if appels:
                message["tool_calls"] = appels
            self._json(200, {
                "id": ident, "object": "chat.completion", "created": cree, "model": modele,
                "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls" if appels else fin.get("fin", "stop")}],
                "usage": {"prompt_tokens": fin.get("jetons_prompt", 0), "completion_tokens": fin.get("jetons_sortie", 0),
                          "total_tokens": fin.get("jetons_prompt", 0) + fin.get("jetons_sortie", 0),
                          "prompt_tokens_details": {"cached_tokens": fin.get("reutilises", 0)}},
            })

    return Gestionnaire


def servir(serveur: Serveur | ServeurEmbeddings, hote: str = "127.0.0.1", port: int = 8080) -> ThreadingHTTPServer:
    """Démarre le serveur HTTP (dans un fil séparé) et le renvoie ; .shutdown() pour l'arrêter."""
    http = ThreadingHTTPServer((hote, port), _gestionnaire(serveur))
    http.daemon_threads = True
    threading.Thread(target=http.serve_forever, daemon=True).start()
    return http
