# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Mesures du chantier « optimiser les modèles qu'on a » (décembre 2026 : Flash-Next d'abord, puis Qwen3.8 27B) :

  aiguille      un long prompt (60 000 à 100 000 jetons : la doc du moteur, coupée à --jetons) avec un fait caché
                à --profondeur (0,5 = au milieu), envoyé à un serveur du moteur ; on relève le temps de lecture, le
                premier mot, la réponse (le fait est-il retrouvé ?) et l'empreinte mémoire du processus du serveur
                (--pid : actuelle et maximale, relevées toutes les 2 s, plus l'échange sur disque du système).
  premier-mot   de VRAIES requêtes de Lumen (consignes et outils du mode Agent + Recherche Internet, extraits de
                src/lib/agent.ts et src/lib/toolbox.ts : mesures/requete-lumen-agent-web.json ; repères de date et de
                dossier au début du message, comme turnContext) : nouvelles conversations et tours suivants, dans
                l'ordre où Lumen les envoie. Pour chaque requête : premier mot (réflexion comprise), jetons du prompt
                et jetons repris d'un instantané, texte de la réponse (mode déterministe : à comparer avant / après
                avec --comparer).
  mtp           un serveur dont le modèle a une tête MTP (Qwen3.8 27B) : mêmes questions avec le brouillon que demande
                Lumen (draft_num_predict 4) et sans (0), vitesses et textes comparés, /props → lumen_mtp.
  segments      SANS serveur : un segment de T jetons après les consignes, lu « à la demande » (experts choisis
                seulement) ou couche par couche (tous les experts absents), cache remis à neuf avant chaque essai :
                le seuil modele.SEUIL_COUCHE entre les deux.
  vitesse       SANS serveur (Flash-Next et sa tête MTP chargés dans ce processus) : jetons/s avant / MTP seul / lecture
                d'avance seule / les deux, cache d'experts neuf puis chaud, sur des requêtes longues (réflexion comprise,
                mode Agent avec la vraie requête de Lumen) ; acceptation du MTP, justesse de la lecture d'avance ; textes
                de tous les réglages comparés (identiques attendus).
  exactitude    SANS serveur : la vérification d'un brouillon (Modele.verifier, retenir) rend-elle AU BIT PRÈS les
                logits de la lecture jeton par jeton (contexte court, puis long : indexeur clairsemé) ?
  seance        lance le serveur du code à mesurer comme Lumen le lance (--contexte auto, --memoire) et rejoue une
                séance de Lumen telle qu'il l'envoie : préchauffage à l'ouverture et pendant la frappe (max_tokens 1),
                requêtes SANS max_tokens, étapes de l'agent après un appel d'outil (résultats fixes), deux
                conversations, puis un redémarrage (socle relu sur le disque ?) ; relève lectures de prompt,
                redimensionnements de l'arène, jetons/s, empreinte ; --comparer : textes identiques d'une séance à
                l'autre. S'arrête si le moteur de l'utilisateur démarre (jamais deux gros modèles en mémoire).
  ajouts        comme seance (serveur lancé comme Lumen, --moteur), mais pour les petits ajouts au-dessus d'une longue
                conversation reprise : écriture à ≈ 2 000 jetons, prompt neuf de ≈ 4 400, puis à ≈ 5 000, 10 000 et
                15 000 jetons le préchauffage de Lumen (≈ 5 jetons neufs) et des étapes d'agent (résultats d'outils de
                100, 500 et 800 jetons), écriture à ≈ 10 000 et 16 000 ; --comparer : séries côte à côte.
  cache         (branche opti-cache) le serveur lancé comme Lumen, une conversation d'agent qui grandit (≈ 5 000, 10 000,
                15 000 jetons) ; à chaque palier, au calme, le cache sur le disque est mis de côté, un message est envoyé
                (reprise en mémoire), le serveur arrêté (durée de l'arrêt), le cache remis tel qu'il était, le serveur
                relancé, et le MÊME message renvoyé (reprise après redémarrage) : lecture, premier mot, textes
                identiques ? Puis le premier message d'une NOUVELLE conversation en mode Agent juste après le chargement,
                les socles du disque périmés (sources « modifiées » : LUMEN_CACHE_SEL ; ancien code : socles effacés),
                envoyé tout de suite puis après --delais secondes. Taille du cache, écritures, lectures, empreinte.
  rejouer       les requêtes de Lumen écrites par scripts/test-prefixe.mjs (LUMEN_PREFIXE_CORPS=fichier.jsonl : vrai
                code de Lumen, vrai pont), rejouées dans l'ordre sur le serveur lancé comme Lumen (max_tokens 1, --pause
                entre deux, comme un outil qui tourne) : jetons repris et lecture de chaque requête (correction du
                code, nouvelle conversation après un souvenir, sauts d'allègement de la mémoire pleine).
  verification  SANS serveur (modèle chargé dans ce processus, qwen4exp seulement) : coût d'une passe de k jetons
                (k = 1 à 5, chemin de génération) par rapport à k passes d'un jeton, cache d'experts compris (k
                jetons, c'est l'union de leurs experts) : ce que coûterait la vérification d'un brouillon MTP.

  .venv/bin/python outils/mesure_opti.py aiguille --url http://127.0.0.1:8096 --pid 1234 --jetons 60000
  .venv/bin/python outils/mesure_opti.py premier-mot --url http://127.0.0.1:8096 --json mesures/premier-mot-….json
  .venv/bin/python outils/mesure_opti.py premier-mot --comparer mesures/premier-mot-avant.json mesures/….json
  .venv/bin/python outils/mesure_opti.py verification --modele ~/modeles-geants/flash-next-iq3_xxs/…-00001-of-00002.gguf
  .venv/bin/python outils/mesure_opti.py seance --memoire econome --moteur /chemin/du/code/moteur --etat-dir /tmp/etat \
      --redemarrer --json mesures/seance-….json
  .venv/bin/python outils/mesure_opti.py seance --comparer mesures/seance-avant.json mesures/seance-apres.json
  .venv/bin/python outils/mesure_opti.py ajouts --moteur /chemin/du/code/moteur --etat-dir /tmp/etat --json mesures/….json
  .venv/bin/python outils/mesure_opti.py cache --moteur /chemin/du/code/moteur --etat-dir /tmp/etat --json mesures/….json
  LUMEN_PREFIXE_CORPS=/tmp/corps.jsonl node scripts/test-prefixe.mjs
  .venv/bin/python outils/mesure_opti.py rejouer --corps /tmp/corps.jsonl --moteur … --etat-dir /tmp/etat --json …

Rien n'est téléchargé ; un seul modèle chargé à la fois (le serveur mesuré, ou ce processus pour « verification »).
"""
from __future__ import annotations

import argparse
import ctypes
import json
import struct
import subprocess
import sys
import threading
import time
import urllib.request
from datetime import datetime
from pathlib import Path

ICI = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ICI))

GIO = 2 ** 30
REQUETE_LUMEN = ICI / "mesures" / "requete-lumen-agent-web.json"
AIGUILLE = "Le code secret du portail du jardin de Margaux Vidalenc est 7419-QX-58."
QUESTION_AIGUILLE = ("Quel est le code secret du portail du jardin de Margaux Vidalenc, cité quelque part dans ce "
                     "document ? Réponds seulement par le code.")


# ---------------------------------------------------------------------------------------------------------------------
# Mémoire d'un processus (macOS : proc_pid_rusage, rusage_info_v4)

def empreinte(pid: int) -> tuple[int, int]:
    """(empreinte physique actuelle, empreinte maximale depuis le lancement) du processus `pid`, en octets ; (0, 0) si
    illisible. Même mesure que serveur.empreinte_octets (Moniteur d'activité), lue de l'extérieur."""
    try:
        tampon = ctypes.create_string_buffer(512)
        if ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage(pid, 4, tampon) != 0:
            return 0, 0
        return struct.unpack_from("<Q", tampon, 16 + 7 * 8)[0], struct.unpack_from("<Q", tampon, 16 + 28 * 8)[0]
    except (OSError, AttributeError):
        return 0, 0


def echange_mio() -> float:
    """Mémoire échangée sur le disque par le système (vm.swapusage « used »), en Mio."""
    sortie = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    for morceau in sortie.split("  "):
        if morceau.strip().startswith("used"):
            v = morceau.split("=")[1].strip()
            return float(v[:-1]) * (1024 if v.endswith("G") else 1)
    return 0.0


class Releve(threading.Thread):
    """Relève toutes les `pas` secondes l'empreinte du processus `pid` (maximum observé) et l'échange du système."""

    def __init__(self, pid: int | None, pas: float = 2.0):
        super().__init__(daemon=True)
        self.pid, self.pas, self.fin = pid, pas, threading.Event()
        self.max_octets, self.echange_debut, self.echange_max = 0, echange_mio(), 0.0
        self.points: list[tuple[float, int]] = []

    def run(self) -> None:
        t0 = time.perf_counter()
        while not self.fin.wait(self.pas):
            if self.pid:
                e, _ = empreinte(self.pid)
                self.max_octets = max(self.max_octets, e)
                self.points.append((round(time.perf_counter() - t0, 1), e))
            self.echange_max = max(self.echange_max, echange_mio())

    def arreter(self) -> dict:
        self.fin.set()
        self.join(timeout=5)
        actuelle, depuis_lancement = empreinte(self.pid) if self.pid else (0, 0)
        return {"empreinte_fin_gio": round(actuelle / GIO, 2), "empreinte_max_relevee_gio": round(self.max_octets / GIO, 2),
                "empreinte_max_depuis_lancement_gio": round(depuis_lancement / GIO, 2),
                "echange_debut_mio": round(self.echange_debut), "echange_max_mio": round(self.echange_max)}


# ---------------------------------------------------------------------------------------------------------------------
# Client : une requête en flux, minutée

def demander(url: str, corps: dict, delai: float = 3600) -> dict:
    """POST /v1/chat/completions en flux (SSE) ; rend premier mot (secondes, réflexion comprise), texte, réflexion,
    appels d'outils, jetons du prompt et jetons repris (usage), durée totale."""
    corps = {**corps, "stream": True, "stream_options": {"include_usage": True}}
    req = urllib.request.Request(f"{url}/v1/chat/completions", data=json.dumps(corps).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    premier = None
    texte, reflexion, appels, usage = [], [], [], {}
    with urllib.request.urlopen(req, timeout=delai) as r:
        for ligne in r:
            ligne = ligne.strip()
            if not ligne.startswith(b"data:"):
                continue
            donnee = ligne[5:].strip()
            if donnee == b"[DONE]":
                break
            ev = json.loads(donnee)
            if ev.get("usage"):
                usage = ev["usage"]
            for choix in ev.get("choices") or []:
                d = choix.get("delta") or {}
                morceaux = [d.get("content"), d.get("reasoning_content")]
                if premier is None and (any(morceaux) or d.get("tool_calls")):
                    premier = time.perf_counter() - t0
                texte.append(d.get("content") or "")
                reflexion.append(d.get("reasoning_content") or "")
                appels.extend(d.get("tool_calls") or [])
    return {"premier_mot_s": round(premier, 2) if premier is not None else None,
            "total_s": round(time.perf_counter() - t0, 2), "texte": "".join(texte), "reflexion": "".join(reflexion),
            "appels": appels, "jetons_prompt": usage.get("prompt_tokens"),
            "jetons_repris": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "jetons_sortie": usage.get("completion_tokens")}


def props(url: str) -> dict:
    with urllib.request.urlopen(f"{url}/props", timeout=30) as r:
        return json.loads(r.read())


# ---------------------------------------------------------------------------------------------------------------------
# aiguille

def document(jetons: int, profondeur: float, chemin_modele: str) -> tuple[str, int]:
    """La doc du moteur (docs/*.md puis README.md, répétée s'il le faut) coupée par paragraphes à ≈ `jetons` jetons,
    avec AIGUILLE insérée à `profondeur` (0 = début, 1 = fin) ; rend (texte, jetons comptés par le tokeniseur du
    modèle)."""
    from lumen_moteur.gguf import ouvrir
    from lumen_moteur.tokeniseur import Tokeniseur
    g = ouvrir(str(Path(chemin_modele).expanduser()))
    tok = Tokeniseur(g.meta)
    sources = sorted((ICI / "docs").glob("*.md")) + [ICI / "README.md"]
    paragraphes = [p for f in sources for p in f.read_text().split("\n\n") if p.strip()]
    choisis, n, i = [], 0, 0
    while n < jetons:
        p = paragraphes[i % len(paragraphes)]
        choisis.append(p)
        n += len(tok.encoder(p + "\n\n"))
        i += 1
    place = max(1, int(len(choisis) * profondeur))
    choisis.insert(place, AIGUILLE)
    texte = "\n\n".join(choisis)
    return texte, len(tok.encoder(texte))


def aiguille(a) -> dict:
    texte, n = document(a.jetons, a.profondeur, a.modele)
    print(f"document : {n} jetons, fait caché à {a.profondeur:.0%}", flush=True)
    corps = {"model": "lumen", "temperature": 0, "max_tokens": 40, "chat_template_kwargs": {"enable_thinking": False},
             "messages": [{"role": "user", "content": f"Voici un document.\n\n{texte}\n\nQuestion : {QUESTION_AIGUILLE}"}]}
    releve = Releve(a.pid)
    releve.start()
    r = demander(a.url, corps)
    memoire = releve.arreter()
    trouve = "7419-QX-58" in r["texte"].replace(" ", "")
    sortie = {"test": "aiguille", "heure": datetime.now().isoformat(timespec="seconds"), "jetons_document": n,
              "profondeur": a.profondeur, **{k: r[k] for k in ("premier_mot_s", "total_s", "texte", "jetons_prompt",
                                                              "jetons_repris")},
              "trouve": trouve, **memoire, "contexte_annonce": props(a.url).get("default_generation_settings")}
    sortie["lecture_jetons_s"] = round(n / r["premier_mot_s"], 1) if r["premier_mot_s"] else None
    print(json.dumps(sortie, ensure_ascii=False, indent=1), flush=True)
    return sortie


# ---------------------------------------------------------------------------------------------------------------------
# premier-mot

QUESTIONS = [
    "Bonjour ! Tu peux me dire en deux phrases ce que tu sais faire ?",
    "Quelle est la différence entre un processus et un fil d'exécution ?",
    "Donne-moi trois idées de dîner rapide avec des pâtes.",
    "Explique simplement ce qu'est une adresse IP.",
]
SUITES = ["Merci ! Et en une seule phrase ?", "D'accord, et pour un enfant de dix ans ?"]


def _repere(minute: int) -> str:
    # turnContext de src/lib/agent.ts : repères au début du message de l'utilisateur, son heure d'envoi arrondie à
    # l'heure (nowRounded) ; `minute` ne sert qu'à passer à l'heure suivante au bout de 60
    h = 10 + minute // 60
    return (f"[Repères : nous sommes le lundi 7 décembre 2026, entre {h} h et {h + 1} h (fuseau Europe/Paris) ; dossier "
            "de travail : /Users/arthur.]")


def premier_mot(a) -> dict:
    req = json.loads(Path(a.requete).read_text())
    base = {"model": "lumen", "temperature": 0, "max_tokens": a.max_jetons, "tools": req["tools"],
            "chat_template_kwargs": {"enable_thinking": not a.sans_reflexion}}
    systeme = {"role": "system", "content": req["system"]}
    mesures = []

    def envoyer(nom: str, messages: list) -> dict:
        r = demander(a.url, {**base, "messages": messages})
        ligne = {"nom": nom, **{k: r[k] for k in ("premier_mot_s", "total_s", "jetons_prompt", "jetons_repris",
                                                   "jetons_sortie")},
                 "texte": r["texte"], "reflexion": r["reflexion"], "appels": r["appels"]}
        mesures.append(ligne)
        print(f"{nom:28s} premier mot {ligne['premier_mot_s']:>6} s, prompt {ligne['jetons_prompt']} jetons dont "
              f"{ligne['jetons_repris']} repris, total {ligne['total_s']} s", flush=True)
        return r

    # Préchauffage comme Lumen à l'ouverture (preparerALOuverture → prewarm) : consignes + un message vide, 1 jeton
    if a.prechauffage:
        envoyer("préchauffage (ouverture)", [systeme, {"role": "user", "content": ""}])
    minute = 0
    for i, q in enumerate(QUESTIONS[: a.conversations]):
        minute += 3
        histoire = [systeme, {"role": "user", "content": f"{_repere(minute)}\n\n{q}"}]
        r = envoyer(f"nouvelle conversation {i + 1}", histoire)
        for j, s in enumerate(SUITES[: a.suites]):
            minute += 1
            histoire = histoire + [{"role": "assistant", "content": r["texte"]},
                                   {"role": "user", "content": f"{_repere(minute)}\n\n{s}"}]
            r = envoyer(f"  suite {j + 1}", histoire)
    sortie = {"test": "premier-mot", "heure": datetime.now().isoformat(timespec="seconds"), "url": a.url,
              "reflexion": not a.sans_reflexion, "requetes": mesures}
    try:
        p = props(a.url)
        sortie["moteur"] = {"memoire": p.get("lumen_memoire"), "contexte": p.get("default_generation_settings"),
                            "empreinte_gio": round((p.get("lumen_empreinte_octets") or 0) / GIO, 2)}
    except OSError:
        pass
    return sortie


def comparer(avant: str, apres: str) -> None:
    """Les textes de deux séries premier-mot, requête par requête (mode déterministe : ils doivent être identiques)."""
    A, B = (json.loads(Path(f).read_text())["requetes"] for f in (avant, apres))
    pareils = 0
    for x, y in zip(A, B):
        meme = (x["texte"], x["reflexion"], json.dumps(x["appels"])) == (y["texte"], y["reflexion"], json.dumps(y["appels"]))
        pareils += meme
        print(f"{x['nom']:28s} {'identique' if meme else 'DIFFÉRENT'}   premier mot {x['premier_mot_s']} → "
              f"{y['premier_mot_s']} s   repris {x['jetons_repris']} → {y['jetons_repris']}")
    print(f"{pareils}/{min(len(A), len(B))} réponses identiques")


# ---------------------------------------------------------------------------------------------------------------------
# verification (sans serveur)

def verification(a) -> dict:
    """Charge qwen4exp dans ce processus, lit une vraie question de Lumen (consignes + outils), écrit --jetons jetons
    en mode déterministe, puis REJOUE cette suite par passes de k jetons (k = 1 à 5) à partir de l'état d'après le
    prompt : chaque passe lit k jetons déjà connus (le cas d'un brouillon entièrement accepté), le temps de la passe
    compte la lecture des experts absents du cache (union des experts des k jetons). Rapport : ms par passe, ms par
    jeton, et coût d'une passe de k jetons / une passe d'un jeton, au même endroit de la conversation."""
    import mlx.core as mx
    import numpy as np
    from lumen_moteur.gabarit import Gabarit
    from lumen_moteur.gguf import ouvrir
    from lumen_moteur.modele import Modele
    from lumen_moteur.tokeniseur import Tokeniseur

    chemin = str(Path(a.modele).expanduser())
    m = Modele(chemin, memoire=a.memoire)
    m.charger(journal=lambda s: print(s, flush=True))
    g = ouvrir(chemin)
    tok, gab = Tokeniseur(g.meta), Gabarit(g.meta)
    req = json.loads(Path(a.requete).read_text())
    messages = [{"role": "system", "content": req["system"]},
                {"role": "user", "content": f"{_repere(3)}\n\nÉcris un petit texte de présentation de Lyon : histoire, "
                                            "quartiers, gastronomie."}]
    ids = tok.encoder(gab.rendre(messages, outils=req["tools"], reflexion=False))
    e0 = m.etat_neuf()
    t0 = time.perf_counter()
    z = m.avancer(ids, e0)
    mx.eval(z)
    print(f"prompt : {len(ids)} jetons lus en {time.perf_counter() - t0:.1f} s", flush=True)
    base = e0.copie()
    # 1. La suite de référence, jeton par jeton (déterministe)
    suite, e = [], e0
    t1 = time.perf_counter()
    z = np.array(z[-1])
    for _ in range(a.jetons + 6):
        t = int(np.argmax(z))
        suite.append(t)
        z = np.array(m.avancer([t], e)[-1])
    dt = time.perf_counter() - t1
    print(f"référence : {len(suite)} jetons en {dt:.1f} s ({len(suite) / dt:.1f} jetons/s) : "
          f"{tok.decoder(suite)[:160]!r}", flush=True)
    profil = np.load(m.chemin_profil()) if m.chemin_profil().exists() else None

    def cache_neuf() -> None:
        """--cache-neuf : le cache d'experts revient à son état du démarrage (arène neuve, préchauffée par le profil),
        pour que chaque série lise sur le SSD les experts de SES jetons, comme une vraie génération (sinon le rejeu
        trouve en cache les experts que la référence vient de lire)."""
        import gc
        from lumen_moteur.cache_experts import ExpertsEnCache
        budget = m.budget_experts_gio
        m.experts.fermer()
        m.experts = None
        gc.collect()
        mx.clear_cache()
        m.experts = ExpertsEnCache(m.gguf, budget, nb_couches=m.nb_couches, profil=profil)
        if profil is not None:
            m.experts.prechauffer(profil)

    resultats, lectures = {}, {}
    for tour in range(a.tours):
        for k in a.k:
            if a.cache_neuf:
                cache_neuf()
            e = base.copie()
            mx.eval(e.tableaux())
            lus0 = m.experts.lus
            temps, n = [], 0
            while n + k <= a.jetons:
                tp = time.perf_counter()
                lv = m.avancer(suite[n : n + k], e, tous_les_logits=True)
                mx.eval(lv)
                temps.append(time.perf_counter() - tp)
                n += k
            # Moyenne (et non médiane) : avec un cache neuf, les lectures sur le SSD font partie du coût
            moyenne = float(np.mean(temps)) * 1000
            resultats.setdefault(k, []).append(moyenne)
            lectures.setdefault(k, []).append((m.experts.lus - lus0) / len(temps))
            print(f"tour {tour + 1}, k = {k} : {len(temps)} passes, moyenne {moyenne:.1f} ms par passe "
                  f"(médiane {np.median(temps) * 1000:.1f}), {moyenne / k:.1f} ms par jeton, "
                  f"{lectures[k][-1]:.0f} experts lus sur le SSD par passe", flush=True)
    un = min(resultats[1]) if 1 in resultats else None
    rapport = {k: {"ms_passe": round(min(v), 1), "ms_jeton": round(min(v) / k, 1),
                   "cout_relatif": round(min(v) / un, 3) if un else None,
                   "experts_lus_par_passe": round(float(np.mean(lectures[k])), 1)}
               for k, v in sorted(resultats.items())}
    sortie = {"test": "verification", "heure": datetime.now().isoformat(timespec="seconds"), "modele": chemin,
              "memoire": a.memoire, "cache_neuf": a.cache_neuf, "jetons_prompt": len(ids),
              "jetons_rejoues": a.jetons, "reference_jetons_s": round(len(suite) / dt, 2), "par_k": rapport,
              "stats_cache": m.experts.stats() if hasattr(m.experts, "stats") else None}
    print(json.dumps(sortie, ensure_ascii=False, indent=1), flush=True)
    return sortie


# ---------------------------------------------------------------------------------------------------------------------
# mtp : le MTP d'un serveur (qwen35 : 27B) est-il actif, et que rapporte-t-il ?

QUESTIONS_MTP = [
    ("court", "Explique en quelques phrases pourquoi le ciel est bleu."),
    ("histoire", "Écris une courte histoire (une dizaine de phrases) sur un phare et une mouette."),
    ("code", "Écris une fonction Python qui trie une liste de dictionnaires par la clé « age », avec un exemple."),
]


def mtp(a) -> dict:
    """Mêmes questions, mode déterministe, sans réflexion : avec le MTP tel que Lumen le demande (draft_num_predict 4,
    src/lib/ollama.ts) puis coupé (draft_num_predict 0). Vitesse de génération ((jetons − 1) / temps après le premier
    mot), textes comparés, état du MTP annoncé par /props (lumen_mtp)."""
    lignes = []
    for nom, q in QUESTIONS_MTP:
        for brouillon in (4, 0):
            corps = {"model": "lumen", "temperature": 0, "max_tokens": a.max_jetons, "draft_num_predict": brouillon,
                     "chat_template_kwargs": {"enable_thinking": False}, "messages": [{"role": "user", "content": q}]}
            r = demander(a.url, corps)
            n, dt = r["jetons_sortie"] or 0, r["total_s"] - (r["premier_mot_s"] or 0)
            lignes.append({"test": nom, "brouillon": brouillon, "jetons": n, "jetons_s": round((n - 1) / dt, 2),
                           "premier_mot_s": r["premier_mot_s"], "texte": r["texte"]})
            print(f"{nom:9s} brouillon {brouillon} : {n} jetons, {(n - 1) / dt:5.2f} jetons/s", flush=True)
    for nom, _ in QUESTIONS_MTP:
        avec, sans = (next(x for x in lignes if x["test"] == nom and x["brouillon"] == b) for b in (4, 0))
        print(f"{nom:9s} ×{avec['jetons_s'] / sans['jetons_s']:.2f}, textes {'identiques' if avec['texte'] == sans['texte'] else 'DIFFÉRENTS'}")
    return {"test": "mtp", "heure": datetime.now().isoformat(timespec="seconds"), "mesures": lignes,
            "lumen_mtp": props(a.url).get("lumen_mtp")}


# ---------------------------------------------------------------------------------------------------------------------
# segments (sans serveur) : seuil entre lecture « à la demande » et lecture couche par couche

def segments(a) -> dict:
    """Charge qwen4exp, lit les consignes d'une vraie requête de Lumen (le socle), puis, pour chaque longueur T de
    --tailles, lit un segment de T jetons (texte de la doc) après ce socle par les deux chemins de modele.py : « couche »
    (_avancer_par_couche : tous les experts absents de chaque couche lus en fond, une couche d'avance) et « demande »
    (avancer ordinaire : seuls les experts choisis par le routeur, lus quand il les demande), en forçant
    modele.SEUIL_COUCHE. Avant chaque essai, le cache d'experts revient à son état du démarrage. On relève le temps du
    segment, les experts lus, et la vitesse des 16 jetons écrits ensuite (le chemin « demande » range dans le cache ce
    qu'il lit : la génération qui suit en profite ou en pâtit)."""
    import gc
    import mlx.core as mx
    import numpy as np
    from lumen_moteur import modele as M
    from lumen_moteur.cache_experts import ExpertsEnCache
    from lumen_moteur.gabarit import Gabarit
    from lumen_moteur.gguf import ouvrir
    from lumen_moteur.tokeniseur import Tokeniseur

    chemin = str(Path(a.modele).expanduser())
    m = M.Modele(chemin, memoire=a.memoire)
    m.charger(journal=lambda s: print(s, flush=True))
    g = ouvrir(chemin)
    tok, gab = Tokeniseur(g.meta), Gabarit(g.meta)
    req = json.loads(Path(a.requete).read_text())
    socle = tok.encoder(gab.rendre([{"role": "system", "content": req["system"]}], outils=req["tools"], reflexion=False))
    socle = socle[: max(i for i, t in enumerate(socle) if t == tok.ids.get("<|im_start|>"))]
    texte = tok.encoder((ICI / "docs" / "blocs.md").read_text())
    e0 = m.etat_neuf()
    mx.eval(m.avancer(socle, e0))
    base = e0.copie()
    profil = np.load(m.chemin_profil()) if m.chemin_profil().exists() else None
    print(f"socle : {len(socle)} jetons", flush=True)

    def cache_neuf() -> None:
        m.experts.fermer()
        m.experts = None
        gc.collect()
        mx.clear_cache()
        m.experts = ExpertsEnCache(m.gguf, m.budget_experts_gio, nb_couches=m.nb_couches, profil=profil)
        if profil is not None:
            m.experts.prechauffer(profil)

    seuil = M.SEUIL_COUCHE
    lignes = []
    try:
        for T in a.tailles:
            for chemin_lu in ("couche", "demande"):
                M.SEUIL_COUCHE = T - 1 if chemin_lu == "couche" else T
                cache_neuf()
                e = base.copie()
                mx.eval(e.tableaux())
                lus0 = m.experts.lus
                t0 = time.perf_counter()
                z = np.array(m.avancer(texte[:T], e)[-1])
                dt = time.perf_counter() - t0
                lus = m.experts.lus - lus0
                t1 = time.perf_counter()
                for _ in range(16):
                    z = np.array(m.avancer([int(np.argmax(z))], e)[-1])
                gen = 16 / (time.perf_counter() - t1)
                lignes.append({"T": T, "chemin": chemin_lu, "segment_s": round(dt, 2), "experts_lus": lus,
                               "generation_jetons_s": round(gen, 2)})
                print(f"T = {T:4d}  {chemin_lu:8s} segment {dt:6.2f} s, {lus:6d} experts lus, puis {gen:5.1f} jetons/s",
                      flush=True)
    finally:
        M.SEUIL_COUCHE = seuil
    return {"test": "segments", "heure": datetime.now().isoformat(timespec="seconds"), "modele": chemin,
            "memoire": a.memoire, "socle": len(socle), "mesures": lignes}


# ---------------------------------------------------------------------------------------------------------------------
# vitesse (sans serveur) : MTP et lecture d'avance de Flash-Next, avant / MTP seul / lecture d'avance seule / les deux

QUESTIONS_VITESSE = [
    ("maths", None, "Combien de nombres entiers entre 1 et 1000 sont divisibles par 3 ou par 7, mais pas par 21 ? "
                    "Explique ton raisonnement étape par étape."),
    ("histoire", None, "Écris une histoire d'environ 400 mots sur un gardien de phare et une mouette qui devient son "
                       "amie."),
    ("code", None, "Écris en Python une classe LRUCache avec les méthodes get et put en O(1), sans OrderedDict, puis "
                   "des tests unitaires avec unittest."),
    ("agent", "lumen", "Explique-moi en détail comment fonctionne une connexion TCP : la poignée de main, le contrôle "
                       "de flux et la fermeture."),
]
CONFIGS = {"avant": (0, False), "mtp": (None, False), "avance": (0, True), "les-deux": (None, True)}


def _charger_flashnext(chemin: str, memoire: str, mtp: bool = True):
    """L'architecture qwen4exp chargée comme le serveur la charge : avec sa tête MTP (si son fichier est là ; l'arène des
    experts lui cède sa place) ou sans (mtp=False : le moteur d'avant, arène entière)."""
    from lumen_moteur import architectures as A
    from lumen_moteur.gguf import ouvrir
    g = ouvrir(chemin)
    arch = A.ouvrir(g, None, A.Plan(memoire=memoire, mtp=mtp))
    return g, arch


def _cache_neuf(m) -> None:
    """Le cache d'experts revient à son état du démarrage (arène neuve, même budget, préchauffée par le profil)."""
    import gc
    import mlx.core as mx
    import numpy as np
    from lumen_moteur.cache_experts import ExpertsEnCache
    profil = np.load(m.chemin_profil()) if m.chemin_profil().exists() else None
    budget = m.budget_experts_gio
    m.experts.fermer()
    m.experts = None
    gc.collect()
    mx.clear_cache()
    m.experts = ExpertsEnCache(m.gguf, budget, nb_couches=m.nb_couches, profil=profil)
    if profil is not None:
        m.experts.prechauffer(profil)


def vitesse(a) -> dict:
    """Charge Flash-Next (qwen4exp) dans ce processus avec sa tête MTP, puis, pour chaque question (réflexion comprise,
    mode déterministe) et chaque réglage (--configs : avant = ni MTP ni lecture d'avance, mtp, avance, les-deux), écrit
    --jetons jetons par le générateur du serveur (GenerateurLumen, celui de Lumen) : d'abord cache d'experts NEUF (remis
    à son état du démarrage), puis CHAUD (la même requête relancée, cache laissé tel quel). Mêmes conditions pour tous
    les réglages ; instantanés de conversation vidés avant chaque requête (le prompt est relu). Relève jetons/s (après
    le premier jeton), acceptation du MTP, justesse et couverture de la lecture d'avance, experts lus, empreinte ; et
    compare les textes (jetons) de tous les réglages : ils doivent être IDENTIQUES."""
    import mlx.core as mx
    import numpy as np
    from lumen_moteur.gabarit import Gabarit
    from lumen_moteur.generateur import GenerateurLumen
    from lumen_moteur.serveur import Echantillonnage, empreinte_octets
    from lumen_moteur.tokeniseur import Tokeniseur

    chemin = str(Path(a.modele).expanduser())
    besoin_mtp = any(CONFIGS[c][0] is None for c in a.configs)
    g, arch = _charger_flashnext(chemin, a.memoire, mtp=besoin_mtp and not a.sans_mtp)
    m = arch.modele
    tok, gab = Tokeniseur(g.meta), Gabarit(g.meta)
    req = json.loads(Path(a.requete).read_text())
    gen = GenerateurLumen(arch, "mesure", 32768, debut_reponse=tok.ids.get("<|im_start|>"), journal=lambda s: None)
    arret = {tok.ids["<|im_end|>"], tok.ids["<|endoftext|>"]}
    print(f"mémoire {a.memoire} : arène {m.budget_experts_gio:g} Gio, MTP {'chargé' if arch.mtp else 'absent : ' + arch.mtp_raison}, "
          f"empreinte {empreinte_octets() / GIO:.2f} Gio", flush=True)
    lignes, textes = [], {}
    for nom, genre, q in QUESTIONS_VITESSE:
        if nom not in a.questions:
            continue
        messages = [{"role": "user", "content": q}]
        outils = None
        if genre == "lumen":
            messages = [{"role": "system", "content": req["system"]},
                        {"role": "user", "content": f"{_repere(3)}\n\n{q}"}]
            outils = req["tools"]
        ids = tok.encoder(gab.rendre(messages, outils=outils, reflexion=True))
        for config in a.configs:
            brouillon, avance = CONFIGS[config]
            m.lecture_avance.voulue = avance if avance else False
            for cache in a.cache:
                ex = None                          # aucune référence à l'ancienne arène : jamais deux en mémoire
                if cache == "neuf":
                    _cache_neuf(m)
                gen._instantanes.clear()
                gen._socles.clear()
                reg = gen.reglage
                avant_mtp = (reg.proposes, reg.acceptes)
                ex = m.experts
                av0, lus0 = dict(ex.avance), ex.lus
                ech = Echantillonnage(temperature=0, brouillon=brouillon)
                t0 = time.perf_counter()
                sortie, t1 = [], None
                for t in gen.generer(ids, a.jetons, ech, arret):
                    if t1 is None:
                        t1 = time.perf_counter()
                    sortie.append(t)
                t2 = time.perf_counter()
                n = len(sortie)
                vit = (n - 1) / (t2 - t1) if n > 1 else 0.0
                p, acc = reg.proposes - avant_mtp[0], reg.acceptes - avant_mtp[1]
                av = {k: ex.avance[k] - av0.get(k, 0) for k in ("lancees", "utiles", "perdues", "annulees")}
                lus = ex.lus - lus0
                ligne = {"question": nom, "config": config, "cache": cache, "jetons_prompt": len(ids), "jetons": n,
                         "jetons_s": round(vit, 2), "premier_jeton_s": round(t1 - t0, 2),
                         "mtp_proposes": p, "mtp_acceptes": acc, "acceptation": round(acc / p, 3) if p else None,
                         "experts_lus_par_jeton": round(lus / max(1, n), 1),
                         "avance": av, "justesse_avance": round(av["utiles"] / av["lancees"], 3) if av["lancees"] else None,
                         "couverture_avance": round(av["utiles"] / lus, 3) if lus else None,
                         "empreinte_gio": round(empreinte_octets() / GIO, 2)}
                ligne["texte"] = tok.decoder(sortie)
                ligne["ids"] = sortie
                lignes.append(ligne)
                textes.setdefault((nom, cache), {})[config] = sortie
                print(f"{nom:8s} {config:8s} cache {cache:5s} : {n} jetons, {vit:5.2f} jetons/s"
                      + (f", MTP {acc}/{p} ({100 * acc / p:.0f} %)" if p else "")
                      + (f", avance {av['utiles']}/{av['lancees']} servent" if av["lancees"] else "")
                      + f", {ligne['experts_lus_par_jeton']} experts lus/jeton", flush=True)
                if a.texte:
                    print("   ", repr(tok.decoder(sortie)[:200]), flush=True)
    identiques = {}
    for (nom, cache), par in textes.items():
        ref = next(iter(par.values()))
        identiques[f"{nom}/{cache}"] = all(v == ref for v in par.values())
        print(f"{nom}/{cache} : textes {'IDENTIQUES' if identiques[f'{nom}/{cache}'] else 'DIFFÉRENTS'} "
              f"({', '.join(par)})", flush=True)
    resume = {}
    for config in a.configs:
        for cache in a.cache:
            v = [l["jetons_s"] for l in lignes if l["config"] == config and l["cache"] == cache]
            if v:
                resume[f"{config}/{cache}"] = round(float(np.mean(v)), 2)
    print(json.dumps(resume, ensure_ascii=False), flush=True)
    return {"test": "vitesse", "heure": datetime.now().isoformat(timespec="seconds"), "modele": chemin,
            "memoire": a.memoire, "arene_gio": m.budget_experts_gio, "mtp": arch.mtp is not None,
            "mtp_raison": arch.mtp_raison, "jetons_max": a.jetons, "mesures": lignes, "textes_identiques": identiques,
            "moyennes_jetons_s": resume, "lecture_avance": m.lecture_avance.resume(),
            "telechargement_en_cours": _telechargement_en_cours()}


def comparer_vitesse(fichiers: list[str]) -> None:
    """Textes de plusieurs séries « vitesse » (par exemple sans tête MTP chargée, puis avec) : pour chaque question et
    chaque état du cache, les jetons de tous les réglages de tous les fichiers doivent être identiques."""
    par: dict = {}
    for f in fichiers:
        for l in json.loads(Path(f).read_text())["mesures"]:
            par.setdefault((l["question"], l["cache"]), []).append((f"{Path(f).stem}:{l['config']}", l["ids"]))
    tous = 0
    for (q, c), v in sorted(par.items()):
        ref = v[0][1]
        pareils = all(ids == ref for _, ids in v)
        tous += pareils
        print(f"{q:9s} cache {c:5s} : {'IDENTIQUES' if pareils else 'DIFFÉRENTS'} ({len(v)} réponses : "
              f"{', '.join(n for n, _ in v)})")
    print(f"{tous}/{len(par)} groupes identiques")


def _telechargement_en_cours() -> bool:
    """Un téléchargement (hf download) occupe-t-il le réseau et le SSD pendant la mesure ?"""
    try:
        sortie = subprocess.run(["pgrep", "-f", "hf download"], capture_output=True, text=True).stdout
        return bool(sortie.strip())
    except OSError:
        return False


def exactitude(a) -> dict:
    """SANS serveur : la vérification d'un brouillon (Modele.verifier, retenir) donne-t-elle AU BIT PRÈS les logits de
    la lecture jeton par jeton ? Écrit --jetons jetons un par un (référence), puis les relit par passes de T jetons
    (motif de T et de n gardés), et compare chaque ligne de logits, et le pas qui suit chaque retenir."""
    import mlx.core as mx
    import numpy as np
    from lumen_moteur.gabarit import Gabarit
    from lumen_moteur.tokeniseur import Tokeniseur

    g, arch = _charger_flashnext(str(Path(a.modele).expanduser()), a.memoire)
    m = arch.modele
    tok, gab = Tokeniseur(g.meta), Gabarit(g.meta)
    req = json.loads(Path(a.requete).read_text())
    rapport = {}
    for nom, messages, outils in (
            ("court", [{"role": "user", "content": "Écris une fonction Python qui calcule la suite de Fibonacci."}], None),
            ("long (indexeur clairsemé)", [{"role": "system", "content": req["system"]},
                                           {"role": "user", "content": "Cherche la météo à Lyon demain."}], req["tools"])):
        ids = tok.encoder(gab.rendre(messages, outils=outils, reflexion=True))
        e = m.etat_neuf()
        z = m.avancer(ids, e)
        mx.eval(z)
        base = e.copie()
        L, s = [np.array(z[-1])], []
        for _ in range(a.jetons):
            s.append(int(np.argmax(L[-1])))
            L.append(np.array(m.avancer([s[-1]], e)[-1]))
        e2, j, i, lignes, ecarts = base.copie(), 0, 0, 0, 0
        motif = [(3, 3), (3, 1), (2, 2), (4, 2), (3, 3), (5, 5), (2, 1), (4, 4), (3, 2), (5, 1)]
        while j < a.jetons - 1:
            T, n = motif[i % len(motif)]
            i += 1
            T = min(T, a.jetons - j)
            lv = np.array(m.verifier(s[j : j + T], e2))
            for r in range(T):
                lignes += 1
                ecarts += int(not np.array_equal(lv[r], L[j + r + 1]))
            n = max(1, min(n, T))
            m.retenir(e2, n)
            j += n
        suivant = np.array_equal(np.array(m.avancer([s[j]], e2)[-1]), L[j + 1]) if j < a.jetons else True
        rapport[nom] = {"jetons_prompt": len(ids), "lignes_verifiees": lignes, "lignes_differentes": ecarts,
                        "pas_suivant_identique": bool(suivant)}
        print(nom, json.dumps(rapport[nom], ensure_ascii=False), flush=True)
    return {"test": "exactitude", "heure": datetime.now().isoformat(timespec="seconds"), "memoire": a.memoire,
            "resultats": rapport}


# ---------------------------------------------------------------------------------------------------------------------
# seance : une vraie séance de Lumen rejouée contre un serveur du moteur lancé ici (décembre 2026)

# Ce que Lumen envoie vraiment (src/chat.ts, src/lib/ollama.ts, agent/strata.ts) : à l'ouverture, un préchauffage
# (consignes + un message vide, num_predict 1 → max_tokens 1, sans flux) ; pendant la frappe d'un message, le même
# préchauffage avec l'historique de la conversation ; puis la vraie requête, en flux, SANS max_tokens (Lumen ne borne
# pas la réponse) ; après un appel d'outil, l'étape suivante de l'agent (sans préchauffage). Réflexion : « medium »
# (Qwen3.8, tuned de ollama.ts) ; aucune pour une salutation (réflexion automatique de src/lib/reflexion.ts).
# (conversation, question, réflexion) ; « A » revient à la fin (une conversation reprise après une autre).
SEANCE = [
    ("A", "Bonjour ! Tu peux me dire en deux phrases ce que tu sais faire ?", False),
    ("A", "Quelle est la différence entre un processus et un fil d'exécution ? Réponds en quelques lignes.", True),
    ("A", "Cherche sur le web ce qu'est l'attention clairsemée dans les grands modèles de langage, lis la meilleure "
          "page, et résume-la-moi en cinq points.", True),
    ("A", "D'accord. Et concrètement, qu'est-ce que ça change pour la mémoire de mon Mac ? En quelques phrases.", True),
    ("B", "Donne-moi trois idées de dîner rapide avec des pâtes.", True),
    ("B", "Et une version végétarienne de la deuxième ?", True),
    ("A", "Merci ! Résume toute notre discussion en trois phrases.", True),
]
RESULTATS_RECHERCHE = (
    "1. Sparse attention — Wikipédia : l'attention clairsemée ne calcule les scores que pour une partie des paires de "
    "jetons. https://fr.wikipedia.org/wiki/Attention_clairsemee\n"
    "2. Notes techniques du moteur Lumen : attention QSA, indexeur et blocs de 4 jetons. "
    "https://exemple.org/lumen/attention\n"
    "3. Longformer, BigBird : fenêtres glissantes et jetons globaux. https://exemple.org/longformer\n"
    "4. DeepSeek Sparse Attention : un indexeur choisit les 2 048 positions utiles. https://exemple.org/dsa\n"
    "5. Forum : faut-il plus de RAM pour un long contexte ? https://exemple.org/forum/ram")


def _resultat_outil(appel: dict, page: str) -> str:
    """Résultat d'outil fixe (déterministe) : liste de résultats pour web_search, la « page » pour web_fetch /
    web_view / read_file, un accusé de réception sinon."""
    nom = (appel.get("function") or {}).get("name", "")
    if nom == "web_search":
        return RESULTATS_RECHERCHE
    if nom in ("web_fetch", "web_view", "read_file"):
        return page
    return "OK."


def _flux_borne(url: str, corps: dict, plafond: int, delai: float = 3600) -> dict:
    """Comme demander, mais coupe la connexion après `plafond` morceaux de réponse (le moteur s'arrête alors, comme
    au bouton « Arrêter » de Lumen) : une réponse qui ne finirait pas ne bloque pas la séance."""
    corps = {**corps, "stream": True, "stream_options": {"include_usage": True}}
    req = urllib.request.Request(f"{url}/v1/chat/completions", data=json.dumps(corps).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    premier, n, coupee = None, 0, False
    texte, reflexion, appels, usage = [], [], {}, {}
    with urllib.request.urlopen(req, timeout=delai) as r:
        for ligne in r:
            ligne = ligne.strip()
            if not ligne.startswith(b"data:"):
                continue
            donnee = ligne[5:].strip()
            if donnee == b"[DONE]":
                break
            ev = json.loads(donnee)
            if ev.get("usage"):
                usage = ev["usage"]
            for choix in ev.get("choices") or []:
                d = choix.get("delta") or {}
                if premier is None and (d.get("content") or d.get("reasoning_content") or d.get("tool_calls")):
                    premier = time.perf_counter() - t0
                texte.append(d.get("content") or "")
                reflexion.append(d.get("reasoning_content") or "")
                for c in d.get("tool_calls") or []:
                    appels[c.get("index", len(appels))] = c
                if d.get("content") or d.get("reasoning_content") or d.get("tool_calls"):
                    n += 1                         # (le premier morceau ne porte que le rôle : pas compté)
            if n >= plafond:
                coupee = True
                break
    return {"premier_mot_s": round(premier, 2) if premier is not None else None,
            "total_s": round(time.perf_counter() - t0, 2), "texte": "".join(texte), "reflexion": "".join(reflexion),
            "appels": [appels[k] for k in sorted(appels)], "coupee": coupee, "jetons_prompt": usage.get("prompt_tokens"),
            "jetons_repris": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "jetons_sortie": usage.get("completion_tokens")}


def _unique(url: str, corps: dict, delai: float = 3600) -> dict:
    """Requête sans flux (le préchauffage de Lumen)."""
    req = urllib.request.Request(f"{url}/v1/chat/completions", data=json.dumps({**corps, "stream": False}).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=delai) as r:
        j = json.loads(r.read())
    u = j.get("usage") or {}
    return {"total_s": round(time.perf_counter() - t0, 2), "jetons_prompt": u.get("prompt_tokens"),
            "jetons_repris": (u.get("prompt_tokens_details") or {}).get("cached_tokens")}


class _Gardien(threading.Thread):
    """Arrête NOTRE serveur si le moteur de l'utilisateur démarre (port 8081, ou un autre « lumen_moteur » qui n'est
    pas le nôtre ni un simple --lister) : jamais deux gros modèles en mémoire à la fois."""

    def __init__(self, proc: subprocess.Popen):
        super().__init__(daemon=True)
        self.proc, self.fin, self.alerte = proc, threading.Event(), ""

    def autre_moteur(self) -> str:
        sortie = subprocess.run(["pgrep", "-fl", "lumen_moteur"], capture_output=True, text=True).stdout
        for ligne in sortie.splitlines():
            pid, _, cmd = ligne.partition(" ")
            # un processus Python « -m lumen_moteur » (pas un shell dont la commande cite ce nom, pas un --lister)
            if ("python" in cmd.split(" ", 1)[0].lower() and "-m lumen_moteur" in cmd and "--lister" not in cmd
                    and int(pid) != self.proc.pid):
                return ligne
        ecoute = subprocess.run(["lsof", "-nP", "-iTCP:8081", "-sTCP:LISTEN"], capture_output=True, text=True).stdout
        return ecoute.strip()

    def run(self) -> None:
        while not self.fin.wait(1.0):
            autre = self.autre_moteur()
            if autre:
                self.alerte = autre
                print(f"\n!!! autre moteur détecté, arrêt de la mesure : {autre}", flush=True)
                self.proc.terminate()
                try:
                    self.proc.wait(10)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                return


def _lancer_serveur(a, journal: Path) -> subprocess.Popen:
    """Le serveur du code à mesurer, lancé comme Lumen le lance (agent/moteurs.ts), sur un autre port."""
    import os
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "LUMEN_ETAT_DIR": str(Path(a.etat_dir).expanduser())}
    cmd = [a.python, "-m", "lumen_moteur", "--modele", str(Path(a.modele).expanduser()), "--nom", "lumen-mesure",
           "--hote", "127.0.0.1", "--port", str(a.port), "--memoire", a.memoire, "--contexte", "auto"]
    f = open(journal, "a")
    f.write(f"=== {datetime.now().isoformat(timespec='seconds')} {' '.join(cmd)} (dans {a.moteur})\n")
    f.flush()
    proc = subprocess.Popen(cmd, cwd=str(Path(a.moteur).expanduser()), env=env, stdout=f, stderr=subprocess.STDOUT)
    t0 = time.time()
    while time.time() - t0 < 300:
        if proc.poll() is not None:
            raise RuntimeError(f"le serveur s'est arrêté (code {proc.returncode}) : voir {journal}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{a.port}/health", timeout=2) as r:
                if r.status == 200:
                    return proc
        except OSError:
            pass
        time.sleep(1)
    proc.kill()
    raise RuntimeError("le serveur n'a pas démarré en 5 min")


def _lignes_journal(journal: Path, depuis: int) -> tuple[list[str], int]:
    with open(journal) as f:
        f.seek(depuis)
        texte = f.read()
        return texte.splitlines(), f.tell()


def _analyser(lignes: list[str]) -> dict:
    """Ce que le moteur a écrit pendant une requête : redimensionnements de l'arène, lecture du prompt, vitesse."""
    import re
    d: dict = {"arene": [], "socle_disque": None}
    for l in lignes:
        if m := re.search(r"arène des experts ([\d.]+) → ([\d.]+) Gio en ([\d.]+) s", l):
            d["arene"].append({"avant": float(m[1]), "apres": float(m[2]), "s": float(m[3])})
        elif m := re.search(r"prompt : (\d+) jetons dont (\d+) repris, lu en ([\d.]+) s", l):
            d["prompt"], d["repris"], d["lecture_s"] = int(m[1]), int(m[2]), float(m[3])
        elif m := re.search(r"réponse : (\d+) jetons, ([\d.]+) jetons/s(?: \(MTP : (\d+)/(\d+))?", l):
            if int(m[1]) < d.get("reponse", 0):
                continue                     # la ligne en retard d'une requête coupée (« Arrêter ») : pas celle-ci
            d["reponse"], d["jetons_s"] = int(m[1]), float(m[2])
            if m[3]:
                d["mtp"] = [int(m[3]), int(m[4])]
        elif m := re.search(r"socle relu sur le disque : (\d+) jetons en ([\d.]+) s", l):
            d["socle_disque"] = {"jetons": int(m[1]), "s": float(m[2])}
    return d


def seance(a) -> dict:
    """Lance le moteur à mesurer (--moteur : son dossier, comme Lumen le lance : --contexte auto, --memoire), puis
    rejoue SEANCE comme Lumen l'envoie (voir plus haut), en mode déterministe ; relève pour chaque requête la lecture
    du prompt, les redimensionnements de l'arène, la vitesse d'écriture (journal du moteur), le premier mot et
    l'empreinte du processus. --redemarrer : arrête le serveur et le relance, puis une nouvelle conversation (socle
    relu sur le disque ?). Le serveur est toujours arrêté à la fin."""
    req = json.loads(Path(a.requete).read_text())
    systeme = {"role": "system", "content": req["system"]}
    page = Path(a.page).read_text()[: a.page_caracteres]
    base = {"model": "lumen", "temperature": 0, "tools": req["tools"]}
    journal = Path(a.journal_moteur or f"/tmp/seance-{a.memoire}.log")
    url = f"http://127.0.0.1:{a.port}"
    mesures: list[dict] = []
    resume: dict = {"interrompue": ""}

    def kw(reflexion: bool) -> dict:
        return {"enable_thinking": True, "reasoning_effort": "medium"} if reflexion else {"enable_thinking": False}

    def noter(genre: str, conv: str, r: dict, lignes: list[str], extra: dict | None = None) -> dict:
        ligne = {"genre": genre, "conversation": conv, **_analyser(lignes), **r, **(extra or {})}
        mesures.append(ligne)
        ar = " ".join(f"arène {x['avant']:g}→{x['apres']:g} ({x['s']} s)" for x in ligne["arene"])
        print(f"{genre:17s} {conv} prompt {ligne.get('prompt')} (repris {ligne.get('repris')}) lu en "
              f"{ligne.get('lecture_s')} s ; réponse {ligne.get('reponse')} jetons à {ligne.get('jetons_s')} j/s ; "
              f"total {r.get('total_s')} s {ar}" + (" COUPÉE" if r.get("coupee") else ""), flush=True)
        return ligne

    proc = _lancer_serveur(a, journal)
    gardien = _Gardien(proc)
    gardien.start()
    releve = Releve(proc.pid)
    releve.start()
    try:
        lignes, pos = _lignes_journal(journal, 0)
        prets = [l for l in lignes if "Prêt en" in l]
        resume["demarrage"] = prets[-1] if prets else ""
        historiques: dict[str, list] = {}
        minute = 0
        # Ouverture : préchauffage des consignes (aucune conversation ouverte)
        r = _unique(url, {**base, "messages": [systeme, {"role": "user", "content": ""}], "max_tokens": 1,
                          "chat_template_kwargs": kw(True)})
        lignes, pos = _lignes_journal(journal, pos)
        noter("ouverture", "-", r, lignes)
        for conv, question, reflexion in SEANCE:
            if gardien.alerte:
                break
            minute += 2
            h = historiques.setdefault(conv, [])
            # Pendant la frappe : préchauffage avec l'historique et un message vide (pour une nouvelle conversation, il
            # serait identique à celui de l'ouverture : sauté, comme warmedKey de src/chat.ts)
            if h:
                r = _unique(url, {**base, "messages": [systeme, *h, {"role": "user", "content": ""}], "max_tokens": 1,
                                  "chat_template_kwargs": kw(reflexion)})
                lignes, pos = _lignes_journal(journal, pos)
                noter("prechauffage", conv, r, lignes)
            h.append({"role": "user", "content": f"{_repere(minute)}\n\n{question}"})
            for etape in range(a.etapes):
                if gardien.alerte:
                    break
                r = _flux_borne(url, {**base, "messages": [systeme, *h], "chat_template_kwargs": kw(reflexion)},
                                a.plafond)
                lignes, pos = _lignes_journal(journal, pos)
                noter("envoi" if etape == 0 else "etape-agent", conv, r, lignes, {"question": question})
                assistant = {"role": "assistant", "content": r["texte"]}
                if r["reflexion"]:
                    assistant["reasoning_content"] = r["reflexion"]
                if not r["appels"] or r["coupee"]:
                    h.append(assistant)
                    break
                assistant["tool_calls"] = [{"id": c.get("id") or f"call_{i}", "type": "function",
                                            "function": c["function"]} for i, c in enumerate(r["appels"])]
                h.append(assistant)
                for c in assistant["tool_calls"]:
                    h.append({"role": "tool", "tool_call_id": c["id"], "content": _resultat_outil(c, page)})
        if a.redemarrer and not gardien.alerte:
            gardien.fin.set()
            proc.terminate()
            proc.wait(60)
            proc = _lancer_serveur(a, journal)
            gardien = _Gardien(proc)
            gardien.start()
            releve.pid = proc.pid
            _, pos = _lignes_journal(journal, 0)
            q = SEANCE[0][1]
            r = _flux_borne(url, {**base, "messages": [systeme, {"role": "user", "content": f"{_repere(minute + 2)}\n\n{q}"}],
                                  "chat_template_kwargs": kw(False)}, a.plafond)
            lignes, pos = _lignes_journal(journal, pos)
            noter("apres-redemarrage", "C", r, lignes, {"question": q})
        try:
            resume["props"] = {k: v for k, v in props(url).items()
                               if k in ("lumen_cache", "lumen_mtp", "lumen_contexte", "lumen_memoire")}
        except OSError:
            pass
    finally:
        resume["interrompue"] = gardien.alerte
        gardien.fin.set()
        memoire = releve.arreter()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(60)
            except subprocess.TimeoutExpired:
                proc.kill()
    envois = [m for m in mesures if m.get("jetons_s")]
    resume.update({
        "jetons_s_moyenne": round(sum(m["jetons_s"] for m in envois) / len(envois), 2) if envois else None,
        "jetons_s_ponderee": (round(sum(m["jetons_s"] * m["reponse"] for m in envois)
                                    / max(1, sum(m["reponse"] for m in envois)), 2) if envois else None),
        "lecture_prompt_s": round(sum(m.get("lecture_s") or 0 for m in mesures), 1),
        "redimensionnements": sum(len(m["arene"]) for m in mesures),
        "redimensionnement_s": round(sum(x["s"] for m in mesures for x in m["arene"]), 1),
        **memoire})
    print(json.dumps(resume, ensure_ascii=False, indent=1), flush=True)
    return {"test": "seance", "heure": datetime.now().isoformat(timespec="seconds"), "memoire": a.memoire,
            "moteur": str(a.moteur), "requetes": mesures, "resume": resume}


# ---------------------------------------------------------------------------------------------------------------------
# ajouts : petits ajouts de prompt au-dessus d'une longue conversation reprise (résultats d'outils du mode Agent)

AJOUTS_DOCS = ("attention.md", "blocs.md", "formats.md", "mlx-et-ssd.md", "multiplateforme.md")
QUESTION_AJOUTS = ("Lis les pages de documentation du moteur que je vais te donner l'une après l'autre (avec web_fetch), "
                   "puis explique-moi comment le moteur lit un long prompt.")
QUESTION_ECRITURE = ("Merci, ça suffit : n'appelle plus aucun outil. Résume maintenant en détail, point par point, ce "
                     "que tu as appris de ces pages.")


class _Decoupe:
    """La doc du moteur (texte d'outil déterministe), coupée en morceaux de n jetons pris à la suite (jamais deux fois
    le même texte : un expert déjà lu pour un morceau ne fausse pas la mesure du suivant)."""

    def __init__(self, chemin_modele: str, moteur: Path):
        from lumen_moteur.gabarit import Gabarit
        from lumen_moteur.gguf import ouvrir
        from lumen_moteur.tokeniseur import Tokeniseur
        g = ouvrir(str(Path(chemin_modele).expanduser()))
        self.tok, self.gab = Tokeniseur(g.meta), Gabarit(g.meta)
        g.fermer()
        texte = "\n\n".join((moteur / "docs" / f).read_text() for f in AJOUTS_DOCS)
        self.ids, self.pos = self.tok.encoder(texte), 0

    def morceau(self, n: int) -> str:
        if self.pos + n > len(self.ids):
            self.pos = 0
        t = self.tok.decoder(self.ids[self.pos : self.pos + n])
        self.pos += n
        return t

    def jetons(self, messages: list, outils, reflexion: bool = True) -> int:
        """Jetons du prompt rendu (arguments des appels d'outils en objets, comme le serveur les passe au gabarit)."""
        ms = []
        for m in messages:
            if m.get("tool_calls"):
                m = {**m, "tool_calls": [{**c, "function": {**c["function"],
                                                            "arguments": json.loads(c["function"]["arguments"])}}
                                         for c in m["tool_calls"]]}
            ms.append(m)
        return len(self.tok.encoder(self.gab.rendre(ms, outils=outils, reflexion=reflexion)))


def ajouts(a) -> dict:
    """Lance le moteur à mesurer comme Lumen (--contexte auto, --memoire, tête MTP), puis, en mode déterministe :
    une écriture à ≈ 2 000 jetons (conversation sans outils), un prompt NEUF de ≈ 4 400 jetons (consignes et outils
    du mode Agent + Web, question, un premier résultat d'outil ; aucun socle sur le disque), puis une conversation
    d'agent qui grandit : à ≈ 5 000, 10 000 et 15 000 jetons, le préchauffage de Lumen (historique + message vide,
    ≈ 5 jetons neufs), puis des étapes d'agent (appel d'outil + résultat de --tailles jetons), chacune reprise sur la
    précédente ; entre deux paliers, un gros résultat d'outil. Écriture (--ecriture jetons) à ≈ 10 000 et 16 000.
    Relève, pour chaque requête : jetons neufs, lecture du prompt (journal du moteur), premier mot, redimensionnements
    de l'arène ; pour les écritures : jetons/s et acceptation du MTP ; l'empreinte du processus (relevé toutes les 2 s).
    Les textes (réponses, réflexion) sont gardés : --comparer les met côte à côte (identiques attendus)."""
    req = json.loads(Path(a.requete).read_text())
    moteur = Path(a.moteur).expanduser()
    decoupe = _Decoupe(a.modele, ICI)                        # même texte quel que soit le code mesuré
    systeme = {"role": "system", "content": req["system"]}
    outils = req["tools"]
    base = {"model": "lumen", "temperature": 0, "tools": outils}
    kw = {"enable_thinking": True, "reasoning_effort": "medium"}
    journal = Path(a.journal_moteur or f"/tmp/ajouts-{a.memoire}.log")
    url = f"http://127.0.0.1:{a.port}"
    mesures: list[dict] = []
    resume: dict = {"interrompue": ""}
    appel = [0]

    def outil(n: int) -> list:
        """Un appel d'outil de l'agent (web_fetch d'une page) et son résultat de n jetons."""
        appel[0] += 1
        i = appel[0]
        c = {"id": f"call_{i}", "type": "function",
             "function": {"name": "web_fetch", "arguments": json.dumps({"url": f"https://exemple.org/lumen/doc-{i}"})}}
        return [{"role": "assistant", "content": "", "tool_calls": [c]},
                {"role": "tool", "tool_call_id": c["id"], "content": decoupe.morceau(n)}]

    def noter(genre: str, palier, r: dict, lignes: list[str], extra: dict | None = None) -> dict:
        d = {"genre": genre, "palier": palier, **_analyser(lignes), **r, **(extra or {})}
        if d.get("prompt") is not None and d.get("repris") is not None:
            d["neufs"] = d["prompt"] - d["repris"]
        mesures.append(d)
        ar = " ".join(f"arène {x['avant']:g}→{x['apres']:g} ({x['s']} s)" for x in d["arene"])
        print(f"{genre:12s} {str(palier):>6s} : prompt {d.get('prompt')} (neufs {d.get('neufs')}) lu en "
              f"{d.get('lecture_s')} s ; premier mot {r.get('premier_mot_s')} s"
              + (f" ; écriture {d.get('reponse')} jetons à {d.get('jetons_s')} j/s" if genre == "ecriture" else "")
              + (f" MTP {d['mtp'][0]}/{d['mtp'][1]}" if genre == "ecriture" and d.get("mtp") else "") + f" {ar}",
              flush=True)
        return d

    def envoyer(messages: list, genre: str, palier, plafond: int, outils_req=True) -> dict:
        nonlocal pos
        corps = {**base, "messages": messages, "chat_template_kwargs": kw}
        if not outils_req:
            corps.pop("tools")
        r = _flux_borne(url, corps, plafond)
        lignes, pos = _lignes_journal(journal, pos)
        attente = time.time()
        while genre == "ecriture" and (_analyser(lignes).get("reponse") or 0) < 20 and time.time() - attente < 15:
            time.sleep(0.5)                                # la ligne « réponse » s'écrit quand le moteur s'arrête
            plus, pos = _lignes_journal(journal, pos)
            lignes += plus
        return noter(genre, palier, r, lignes)

    etat_dir = Path(a.etat_dir).expanduser()
    if (etat_dir / "moteur" / "instantanes").exists():
        for f in (etat_dir / "moteur" / "instantanes").glob("socle-*"):
            f.unlink()                                       # prompt neuf : aucun socle d'une mesure précédente
    proc = _lancer_serveur(a, journal)
    gardien = _Gardien(proc)
    gardien.start()
    releve = Releve(proc.pid)
    releve.start()
    pos = 0
    try:
        lignes, pos = _lignes_journal(journal, 0)
        prets = [l for l in lignes if "Prêt en" in l]
        resume["demarrage"] = prets[-1] if prets else ""
        # 1. Écriture à ≈ 2 000 jetons : un document dans le message, sans consignes ni outils
        doc = decoupe.morceau(1950)
        envoyer([{"role": "user", "content": f"{doc}\n\nRésume ce texte en détail."}], "ecriture", 2000, a.ecriture,
                outils_req=False)
        # 2. Prompt neuf de ≈ 4 400 jetons : consignes + outils, question, premier appel d'outil et son résultat
        h = [{"role": "user", "content": f"{_repere(2)}\n\n{QUESTION_AJOUTS}"}]
        sans = decoupe.jetons([systeme, *h, *outil(1)], outils)        # (le morceau de 1 jeton est jeté)
        h += outil(max(100, a.neuf - sans))
        envoyer([systeme, *h], "neuf", a.neuf, 1)
        for palier in a.paliers:
            if gardien.alerte:
                break
            actuel = decoupe.jetons([systeme, *h], outils)
            if palier - actuel > 200:                          # gros résultat d'outil jusqu'au palier
                h += outil(palier - actuel - 60)
                envoyer([systeme, *h], "croissance", palier, 1)
            # Préchauffage de Lumen pendant la frappe : l'historique et un message vide, max_tokens 1, sans flux
            r = _unique(url, {**base, "messages": [systeme, *h, {"role": "user", "content": ""}], "max_tokens": 1,
                              "chat_template_kwargs": kw})
            lignes, pos = _lignes_journal(journal, pos)
            noter("prechauffage", palier, r, lignes)
            for n in a.tailles:
                if gardien.alerte:
                    break
                h += outil(max(5, n - 50))                     # ≈ n jetons neufs avec l'appel et le début de réponse
                envoyer([systeme, *h], f"ajout {n}", palier, 1)
            if palier in a.paliers_ecriture and not gardien.alerte:
                h2 = h + [{"role": "user", "content": QUESTION_ECRITURE}]
                envoyer([systeme, *h2], "ecriture", palier, a.ecriture)
        try:
            resume["props"] = {k: v for k, v in props(url).items()
                               if k in ("lumen_cache", "lumen_mtp", "lumen_contexte", "lumen_memoire")}
        except OSError:
            pass
    finally:
        resume["interrompue"] = gardien.alerte
        gardien.fin.set()
        memoire = releve.arreter()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(60)
            except subprocess.TimeoutExpired:
                proc.kill()
    resume.update(memoire)
    print(json.dumps(resume, ensure_ascii=False, indent=1), flush=True)
    return {"test": "ajouts", "heure": datetime.now().isoformat(timespec="seconds"), "memoire": a.memoire,
            "moteur": str(moteur), "requetes": mesures, "resume": resume}


def comparer_ajouts(fichiers: list[str]) -> None:
    """Plusieurs séries « ajouts » côte à côte : lecture du prompt (et écriture) requête par requête, textes comparés."""
    series = [json.loads(Path(f).read_text()) for f in fichiers]
    print("requête".ljust(26) + " | ".join(Path(f).stem[-28:].rjust(28) for f in fichiers))
    pareils = total = 0
    for i, ref in enumerate(series[0]["requetes"]):
        autres = [s["requetes"][i] if i < len(s["requetes"]) else None for s in series[1:]]
        cellules = []
        for m in [ref, *autres]:
            if m is None:
                cellules.append("absente".rjust(28))
                continue
            c = f"{m.get('neufs')} neufs {m.get('lecture_s')} s"
            if m["genre"] == "ecriture":
                c += f" {m.get('jetons_s')} j/s"
            cellules.append(c.rjust(28))
        meme = all(x is not None and (x.get("texte"), x.get("reflexion")) == (ref.get("texte"), ref.get("reflexion"))
                   for x in autres)
        pareils += meme
        total += 1
        print(f"{ref['genre']:12s} {str(ref['palier']):>6s}  " + " | ".join(cellules) + ("" if meme else "  (texte différent)"))
    print(f"{pareils}/{total} réponses identiques ; empreinte max : "
          + ", ".join(str(s["resume"].get("empreinte_max_relevee_gio")) for s in series) + " Gio")


def comparer_seances(fichiers: list[str]) -> None:
    """Textes (réponse, réflexion, appels d'outils) de plusieurs séances, requête par requête : identiques attendus en
    mode déterministe ; et les chiffres côte à côte."""
    series = [json.loads(Path(f).read_text()) for f in fichiers]

    def par_cle(s: dict) -> dict:
        """Réponses rangées par (conversation, question, étape de l'agent) : deux séances dont une réponse diffère
        (un appel d'outil de plus ou de moins) restent comparables question par question."""
        sortie, etape = {}, {}
        for m in s["requetes"]:
            if m["genre"] in ("ouverture", "prechauffage"):
                continue
            k = (m["conversation"], m.get("question", ""))
            etape[k] = 0 if m["genre"] != "etape-agent" else etape.get(k, 0) + 1
            sortie[(*k, etape[k])] = m
        return sortie

    def cle(m: dict) -> tuple:
        return m["texte"], m["reflexion"], json.dumps([c.get("function") for c in m["appels"]], ensure_ascii=False)

    tables = [par_cle(s) for s in series]
    pareils = total = 0
    for k, ref in tables[0].items():
        autres = [t.get(k) for t in tables[1:]]
        meme = all(x is not None and cle(x) == cle(ref) for x in autres)
        pareils += meme
        total += 1
        chiffres = " | ".join("absente" if m is None else
                              f"{m.get('prompt')} jetons (repris {m.get('repris')}), lu {m.get('lecture_s')} s, "
                              f"{m.get('reponse')} jetons à {m.get('jetons_s')} j/s" for m in [ref, *autres])
        print(f"{k[0]} {k[1][:38]:38s} étape {k[2]} {'identique' if meme else 'DIFFÉRENT'}   {chiffres}")
    print(f"{pareils}/{total} réponses identiques")


# ---------------------------------------------------------------------------------------------------------------------
# cache : conversations reprises après un redémarrage, premier message après le chargement (branche opti-cache)

# Bloc mémoire de Lumen (src/lib/memoire.ts : consigne, puis les souvenirs) au bout des consignes, comme dans une vraie
# requête : la partie stable (lumen_socle, agent/strata.ts debutStable) s'arrête juste avant les souvenirs
MEMOIRE_EXEMPLE = ("Mémoire : Lumen garde, sur cet ordinateur seulement, ce que l'utilisateur t'a appris sur lui, et te le "
                   "redonne au début de chaque conversation (« Ce que tu sais de l'utilisateur », ci-dessous).\n"
                   "- Sers-toi de ces souvenirs naturellement, sans les réciter. S'ils contredisent ce qu'il dit "
                   "maintenant, crois ce qu'il dit maintenant.\nCe que tu sais de l'utilisateur :\nIdentité :\n"
                   "- [1] L'utilisateur s'appelle Arthur.\nPréférences :\n- [2] Il code surtout en Python et en "
                   "TypeScript.\nMatériel :\n- [3] Son Mac a 32 Go de mémoire.")
QUESTION_SONDE = "En une phrase : quel est le sujet principal des pages lues jusqu'ici ?"
QUESTION_NOUVELLE = "Liste les fichiers de mon dossier personnel, puis dis-moi lequel est le plus gros."


def _systeme_lumen(req: dict) -> tuple[dict, int]:
    """Message système d'une vraie requête Agent + Web, mémoire de l'utilisateur au bout ; et lumen_socle (agent/strata.ts
    debutStable : points de code avant « \nCe que tu sais de l'utilisateur »)."""
    contenu = f"{req['system'].rstrip()}\n\n{MEMOIRE_EXEMPLE}"
    return {"role": "system", "content": contenu}, contenu.index("\nCe que tu sais de l'utilisateur")


def _arreter(proc: subprocess.Popen, journal: Path, pos: int) -> dict:
    """SIGTERM (comme Lumen), puis la durée jusqu'à la fin du processus et ce que le moteur a écrit en s'arrêtant."""
    import re
    t0 = time.perf_counter()
    proc.terminate()
    try:
        proc.wait(60)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(10)
    duree = time.perf_counter() - t0
    lignes, pos = _lignes_journal(journal, pos)
    ecrit = next((l for l in lignes if l.startswith("arrêt :")), "")
    m = re.search(r"(\d+) état\(s\) écrit\(s\) sur le disque en ([\d.]+) s", ecrit)
    return {"arret_s": round(duree, 2), "ecrits_a_l_arret": int(m[1]) if m else 0,
            "ecriture_a_l_arret_s": float(m[2]) if m else 0.0, "ligne": ecrit}


def _attendre_ecritures(url: str, journal: Path, pos: int, minimum: float, maximum: float = 120) -> tuple[list, int]:
    """Calme : au moins `minimum` s, puis (nouveau code) jusqu'à ce que plus aucun état n'attende d'être écrit."""
    time.sleep(minimum)
    t0 = time.time()
    while time.time() - t0 < maximum:
        try:
            c = props(url).get("lumen_cache_disque")
        except OSError:
            break
        if not c or not c.get("en_attente"):
            break
        time.sleep(0.5)
    time.sleep(0.5)
    return _lignes_journal(journal, pos)


def _ecritures(lignes: list[str]) -> list[dict]:
    import re
    sortie = []
    for l in lignes:
        if m := re.search(r"cache disque : (\w+) de (\d+) jetons écrit \(([\d.]+) Gio\) en ([\d.]+) s \(disque ([\d.]+) s\)", l):
            sortie.append({"genre": m[1], "jetons": int(m[2]), "gio": float(m[3]), "s": float(m[4]),
                           "disque_s": float(m[5])})
    return sortie


def _cloner(src: Path, dst: Path) -> None:
    """Copie d'un dossier par clones APFS (cp -c : aucune donnée recopiée). Une vraie copie de 1 à 2 Gio, juste avant
    une requête, la ralentissait de 0,6 à 1,2 s (cache du système, Mac qui échange déjà) : c'était l'outil, pas le
    moteur."""
    import shutil
    shutil.rmtree(dst, ignore_errors=True)
    if src.exists():
        r = subprocess.run(["cp", "-c", "-R", str(src), str(dst)], capture_output=True)
        if r.returncode != 0:
            shutil.copytree(src, dst)


def _taille_dossier(d: Path) -> int:
    return sum(f.stat().st_size for f in d.rglob("*") if f.is_file()) if d.exists() else 0


def cache(a) -> dict:
    """Voir l'en-tête (« cache »). Mode déterministe, réflexion coupée pour le message sonde (texte court et comparable),
    « medium » pour le reste ; tous les relevés viennent du journal du moteur."""
    import os
    import re
    import shutil
    req = json.loads(Path(a.requete).read_text())
    decoupe = _Decoupe(a.modele, ICI)
    systeme, socle = _systeme_lumen(req)
    outils = req["tools"]
    base = {"model": "lumen", "temperature": 0, "tools": outils, "lumen_socle": socle}
    kw = {"enable_thinking": True, "reasoning_effort": "medium"}
    journal = Path(a.journal_moteur or f"/tmp/cache-{a.memoire}.log")
    url = f"http://127.0.0.1:{a.port}"
    etat_dir = Path(a.etat_dir).expanduser()
    inst = etat_dir / "moteur" / "instantanes"
    copie = etat_dir / "copie-instantanes"
    shutil.rmtree(inst, ignore_errors=True)
    shutil.rmtree(copie, ignore_errors=True)
    mesures: list[dict] = []
    mesures_lignes: list[str] = []
    resume: dict = {"interrompue": ""}
    appel = [0]
    sel = [""]

    def lancer():
        os.environ["LUMEN_CACHE_SEL"] = sel[0]
        t0 = time.perf_counter()
        proc = _lancer_serveur(a, journal)
        return proc, round(time.perf_counter() - t0, 1)

    def outil(n: int) -> list:
        appel[0] += 1
        i = appel[0]
        c = {"id": f"call_{i}", "type": "function",
             "function": {"name": "web_fetch", "arguments": json.dumps({"url": f"https://exemple.org/lumen/doc-{i}"})}}
        return [{"role": "assistant", "content": "", "tool_calls": [c]},
                {"role": "tool", "tool_call_id": c["id"], "content": decoupe.morceau(n)}]

    def envoyer(messages, genre, palier, plafond, reflexion=True) -> dict:
        nonlocal pos
        corps = {**base, "messages": messages, "chat_template_kwargs": kw if reflexion else {"enable_thinking": False}}
        r = _flux_borne(url, corps, plafond)
        time.sleep(0.3)
        lignes, pos = _lignes_journal(journal, pos)
        d = {"genre": genre, "palier": palier, **_analyser(lignes), **r}
        for l in lignes:
            if m := re.search(r"conversation relue sur le disque : (\d+) jetons \(([\d.]+) Gio\) en ([\d.]+) s", l):
                d["conversation_disque"] = {"jetons": int(m[1]), "gio": float(m[2]), "s": float(m[3])}
        if d.get("prompt") is not None and d.get("repris") is not None:
            d["neufs"] = d["prompt"] - d["repris"]
        mesures.append(d)
        mesures_lignes.append("\n".join(lignes))
        print(f"{genre:22s} {str(palier):>6s} : prompt {d.get('prompt')} (repris {d.get('repris')}, neufs "
              f"{d.get('neufs')}) lu en {d.get('lecture_s')} s ; premier mot {r.get('premier_mot_s')} s"
              + (f" ; disque {d['conversation_disque']}" if d.get("conversation_disque") else "")
              + (f" ; socle disque {d['socle_disque']}" if d.get("socle_disque") else ""), flush=True)
        return d

    proc, _ = lancer()
    gardien = _Gardien(proc)
    gardien.start()
    releve = Releve(proc.pid)
    releve.start()
    pos = 0
    paliers = []
    try:
        _, pos = _lignes_journal(journal, 0)
        h = [{"role": "user", "content": f"{_repere(2)}\n\n{QUESTION_AJOUTS}"}]
        h += outil(300)
        envoyer([systeme, *h], "neuf", 0, 1)
        minute = 4
        for palier in a.paliers:
            if gardien.alerte:
                break
            # Croissance jusqu'au palier : résultats d'outils de ≤ 2 500 jetons (étapes de l'agent)
            while not gardien.alerte:
                actuel = decoupe.jetons([systeme, *h], outils)
                if palier - actuel <= 300:
                    break
                h += outil(min(2500, palier - actuel - 80))
                envoyer([systeme, *h], "croissance", palier, 1)
            minute += 2
            sonde = h + [{"role": "user", "content": f"{_repere(minute)}\n\n{QUESTION_SONDE}"}]
            # Au calme : l'état de la conversation est écrit (nouveau code) ; le cache est mis de côté tel quel
            lignes, pos = _attendre_ecritures(url, journal, pos, a.calme)
            ecrites = _ecritures(lignes)
            _cloner(inst, copie)
            taille = _taille_dossier(inst)
            m1 = envoyer([systeme, *sonde], "sonde en memoire", palier, a.sonde, reflexion=False)
            gardien.fin.set()
            arret = _arreter(proc, journal, pos)
            _, pos = _lignes_journal(journal, pos)
            # Le cache remis tel qu'il était au calme, avant la sonde : la reprise part du même état
            _cloner(copie, inst)
            proc, chargement = lancer()
            gardien = _Gardien(proc)
            gardien.start()
            releve.pid = proc.pid
            _, pos = _lignes_journal(journal, pos)
            m2 = envoyer([systeme, *sonde], "sonde apres redemarrage", palier, a.sonde, reflexion=False)
            p = {"palier": palier, "prompt": m2.get("prompt"), "memoire_lecture_s": m1.get("lecture_s"),
                 "memoire_premier_mot_s": m1.get("premier_mot_s"), "redemarrage_lecture_s": m2.get("lecture_s"),
                 "redemarrage_repris": m2.get("repris"), "redemarrage_premier_mot_s": m2.get("premier_mot_s"),
                 "disque": m2.get("conversation_disque"), "textes_identiques": m1.get("texte") == m2.get("texte"),
                 "texte_memoire": m1.get("texte"), "texte_redemarrage": m2.get("texte"), "ecritures": ecrites,
                 "cache_octets": taille, "chargement_s": chargement, **arret}
            paliers.append(p)
            print(f"  palier {palier} : reprise en mémoire {m1.get('lecture_s')} s, après redémarrage "
                  f"{m2.get('lecture_s')} s ({m2.get('repris')} repris), textes identiques : {p['textes_identiques']} ; "
                  f"arrêt {arret['arret_s']} s ; cache {taille / GIO:.2f} Gio ; écritures {ecrites}", flush=True)
            h = sonde + [{"role": "assistant", "content": m2.get("texte") or "D'accord."},
                         {"role": "user", "content": f"{_repere(minute)}\n\nLis aussi les pages suivantes."}]
        # Étapes libres de l'agent : la réponse du modèle (réflexion, appel d'outil) renvoyée telle quelle, comme Lumen
        # (réflexion courte : ses notes sont la réflexion entière) ; la requête suivante reprend-elle la fin de la
        # réponse (« reprise à la fin de la réponse précédente », nouveau code) au lieu de la relire ?
        libres = []
        for k in range(a.etapes_libres):
            if gardien.alerte:
                break
            minute += 2
            q = h + [{"role": "user", "content": f"{_repere(minute)}\n\nLis la page https://exemple.org/lumen/doc-{90 + k} "
                                                 "avec web_fetch, sans rien dire avant."}]
            m = envoyer([systeme, *q], "etape libre", "-", a.plafond_libre)
            assistant = {"role": "assistant", "content": m.get("texte") or ""}
            if m.get("reflexion"):
                assistant["reasoning_content"] = m["reflexion"].strip()
            if m.get("appels") and not m.get("coupee"):
                assistant["tool_calls"] = [{"id": c.get("id") or f"call_l{k}", "type": "function",
                                            "function": c["function"]} for c in m["appels"]]
                suite = q + [assistant] + [{"role": "tool", "tool_call_id": c["id"], "content": decoupe.morceau(150)}
                                           for c in assistant["tool_calls"]]
            else:
                suite = q + [assistant, {"role": "user", "content": f"{_repere(minute)}\n\nMerci."}]
            n = envoyer([systeme, *suite], "apres etape libre", "-", 1)
            lignes, pos = _lignes_journal(journal, pos)
            libres.append({"prompt": n.get("prompt"), "repris": n.get("repris"), "neufs": n.get("neufs"),
                           "lecture_s": n.get("lecture_s"), "reponse": m.get("reponse"), "coupee": m.get("coupee"),
                           "fin_reprise": any("fin de la réponse précédente" in l for l in mesures_lignes[-1:])})
        resume["etapes_libres"] = libres
        # Premier message d'une nouvelle conversation en mode Agent, juste après le chargement, socles périmés
        premiers = []
        for i, delai in enumerate(a.delais):
            if gardien.alerte:
                break
            gardien.fin.set()
            _arreter(proc, journal, pos)
            sel[0] = f"modifie-{i}"                      # nouveau code : toutes les signatures changent
            if a.effacer_socles:                          # ancien code : il ne connaît pas LUMEN_CACHE_SEL
                for f in list(inst.glob("socle-*")):
                    f.unlink()
            proc, chargement = lancer()
            gardien = _Gardien(proc)
            gardien.start()
            releve.pid = proc.pid
            _, pos = _lignes_journal(journal, pos)
            time.sleep(delai)
            minute += 2
            m = envoyer([systeme, {"role": "user", "content": f"{_repere(minute)}\n\n{QUESTION_NOUVELLE}"}],
                        f"premier message +{delai} s", "-", a.sonde)
            lignes, pos = _lignes_journal(journal, 0)
            prepares = [l for l in lignes[-200:] if "socle préparé en fond" in l or "passe devant" in l]
            premiers.append({"delai_s": delai, "prompt": m.get("prompt"), "repris": m.get("repris"),
                             "lecture_s": m.get("lecture_s"), "premier_mot_s": m.get("premier_mot_s"),
                             "chargement_s": chargement, "preparation": prepares[-4:]})
        resume["paliers"] = paliers
        resume["premier_message"] = premiers
        try:
            resume["props"] = {k: v for k, v in props(url).items()
                               if k in ("lumen_cache_disque", "lumen_memoire", "lumen_contexte")}
        except OSError:
            pass
    finally:
        resume["interrompue"] = gardien.alerte
        gardien.fin.set()
        memoire = releve.arreter()
        if proc.poll() is None:
            resume["dernier_arret"] = _arreter(proc, journal, pos)
    resume["cache_octets_fin"] = _taille_dossier(inst)
    resume.update(memoire)
    print(json.dumps({k: v for k, v in resume.items() if k != "props"}, ensure_ascii=False, indent=1), flush=True)
    return {"test": "cache", "heure": datetime.now().isoformat(timespec="seconds"), "memoire": a.memoire,
            "moteur": str(a.moteur), "requetes": mesures, "resume": resume}


def rejouer(a) -> dict:
    """Voir l'en-tête (« rejouer »)."""
    import re
    import shutil
    lignes_corps = [json.loads(l) for l in Path(a.corps).read_text().splitlines() if l.strip()]
    choisis = [l for l in lignes_corps if any(l["id"].startswith(f"{c}/") for c in a.conversations)]
    journal = Path(a.journal_moteur or f"/tmp/rejouer-{a.memoire}.log")
    url = f"http://127.0.0.1:{a.port}"
    shutil.rmtree(Path(a.etat_dir).expanduser() / "moteur" / "instantanes", ignore_errors=True)
    mesures: list[dict] = []
    resume: dict = {"interrompue": ""}
    proc = _lancer_serveur(a, journal)
    gardien = _Gardien(proc)
    gardien.start()
    releve = Releve(proc.pid)
    releve.start()
    try:
        _, pos = _lignes_journal(journal, 0)
        for l in choisis:
            if gardien.alerte:
                break
            corps = {k: v for k, v in l["corps"].items() if k not in ("stream", "stream_options")}
            corps.update({"max_tokens": 1, "temperature": 0, "model": "lumen"})
            r = _unique(url, corps)
            time.sleep(0.2)
            lignes, pos = _lignes_journal(journal, pos)
            d = {"id": l["id"], **_analyser(lignes), "total_s": r.get("total_s")}
            for x in lignes:
                if m := re.search(r"conversation relue sur le disque : (\d+) jetons \(([\d.]+) Gio\) en ([\d.]+) s", x):
                    d["conversation_disque"] = {"jetons": int(m[1]), "s": float(m[3])}
                if "fin de la réponse précédente" in x:
                    d["fin_reponse"] = True
            d["neufs"] = (d.get("prompt") or 0) - (d.get("repris") or 0)
            mesures.append(d)
            print(f"{l['id'][:60]:60s} prompt {d.get('prompt')} repris {d.get('repris')} lu en {d.get('lecture_s')} s"
                  + (f" disque {d['conversation_disque']}" if d.get("conversation_disque") else ""), flush=True)
            time.sleep(a.pause)
        for c in a.conversations:
            ms = [m for m in mesures if m["id"].startswith(f"{c}/")]
            resume[c] = {"requetes": len(ms), "neufs": sum(m["neufs"] for m in ms),
                         "lecture_s": round(sum(m.get("lecture_s") or 0 for m in ms), 1)}
    finally:
        resume["interrompue"] = gardien.alerte
        gardien.fin.set()
        resume.update(releve.arreter())
        if proc.poll() is None:
            resume["arret"] = _arreter(proc, journal, 0)
    print(json.dumps(resume, ensure_ascii=False, indent=1), flush=True)
    return {"test": "rejouer", "heure": datetime.now().isoformat(timespec="seconds"), "memoire": a.memoire,
            "moteur": str(a.moteur), "requetes": mesures, "resume": resume}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="cmd", required=True)
    pa = sp.add_parser("aiguille")
    pa.add_argument("--url", default="http://127.0.0.1:8096")
    pa.add_argument("--pid", type=int)
    pa.add_argument("--jetons", type=int, default=60000)
    pa.add_argument("--profondeur", type=float, default=0.5)
    pa.add_argument("--modele", default="~/modeles-geants/flash-next-iq3_xxs/"
                                        "Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_XXS-00001-of-00002.gguf",
                    help="pour compter les jetons avec son tokeniseur")
    pa.add_argument("--json")
    pp = sp.add_parser("premier-mot")
    pp.add_argument("--url", default="http://127.0.0.1:8096")
    pp.add_argument("--requete", default=str(REQUETE_LUMEN))
    pp.add_argument("--conversations", type=int, default=3)
    pp.add_argument("--suites", type=int, default=1)
    pp.add_argument("--max-jetons", type=int, default=48)
    pp.add_argument("--sans-reflexion", action="store_true")
    pp.add_argument("--prechauffage", action="store_true", help="commencer par le préchauffage de l'ouverture")
    pp.add_argument("--comparer", nargs=2, metavar=("AVANT", "APRES"))
    pp.add_argument("--json")
    pv = sp.add_parser("verification")
    pv.add_argument("--modele", required=True)
    pv.add_argument("--memoire", default="rapide", choices=("rapide", "econome"))
    pv.add_argument("--requete", default=str(REQUETE_LUMEN))
    pv.add_argument("--jetons", type=int, default=60, help="jetons rejoués (multiple commun des k : 60)")
    pv.add_argument("-k", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    pv.add_argument("--tours", type=int, default=2)
    pv.add_argument("--cache-neuf", action="store_true",
                    help="cache d'experts remis à son état du démarrage avant chaque série (lectures SSD réalistes)")
    pv.add_argument("--json")
    pm = sp.add_parser("mtp")
    pm.add_argument("--url", default="http://127.0.0.1:8096")
    pm.add_argument("--max-jetons", type=int, default=200)
    pm.add_argument("--json")
    ps = sp.add_parser("segments")
    ps.add_argument("--modele", required=True)
    ps.add_argument("--memoire", default="econome", choices=("rapide", "econome"))
    ps.add_argument("--requete", default=str(REQUETE_LUMEN))
    ps.add_argument("--tailles", type=int, nargs="+", default=[48, 65, 96, 128, 192, 256, 384])
    ps.add_argument("--json")
    pz = sp.add_parser("vitesse")
    pz.add_argument("--modele", default="~/modeles-geants/flash-next-iq3_xxs/"
                                        "Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_XXS-00001-of-00002.gguf")
    pz.add_argument("--memoire", default="rapide", choices=("rapide", "econome"))
    pz.add_argument("--requete", default=str(REQUETE_LUMEN))
    pz.add_argument("--jetons", type=int, default=320)
    pz.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    pz.add_argument("--questions", nargs="+", default=[q[0] for q in QUESTIONS_VITESSE])
    pz.add_argument("--cache", nargs="+", default=["neuf", "chaud"], choices=("neuf", "chaud"))
    pz.add_argument("--texte", action="store_true", help="montrer le début de chaque réponse")
    pz.add_argument("--sans-mtp", action="store_true", help="ne pas charger la tête MTP (arène entière)")
    pz.add_argument("--comparer", nargs="+", metavar="JSON", help="comparer les textes de séries déjà faites")
    pz.add_argument("--json")
    pe = sp.add_parser("exactitude")
    pe.add_argument("--modele", default="~/modeles-geants/flash-next-iq3_xxs/"
                                        "Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_XXS-00001-of-00002.gguf")
    pe.add_argument("--memoire", default="econome", choices=("rapide", "econome"))
    pe.add_argument("--requete", default=str(REQUETE_LUMEN))
    pe.add_argument("--jetons", type=int, default=40)
    pe.add_argument("--json")
    pq = sp.add_parser("seance")
    pq.add_argument("--modele", default="~/modeles-geants/flash-next-iq3_xxs/"
                                        "Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_XXS-00001-of-00002.gguf")
    pq.add_argument("--memoire", default="econome", choices=("rapide", "econome"))
    pq.add_argument("--moteur", default=str(ICI), help="dossier « moteur » du code à mesurer (lancé tel quel)")
    pq.add_argument("--python", default=sys.executable)
    pq.add_argument("--port", type=int, default=8097)
    pq.add_argument("--etat-dir", help="LUMEN_ETAT_DIR du serveur (jamais celui de l'utilisateur)")
    pq.add_argument("--journal-moteur", help="sortie du serveur (défaut : /tmp/seance-<memoire>.log)")
    pq.add_argument("--requete", default=str(REQUETE_LUMEN))
    pq.add_argument("--page", default=str(ICI / "docs" / "attention.md"), help="« page web » lue par web_fetch")
    pq.add_argument("--page-caracteres", type=int, default=14000)
    pq.add_argument("--plafond", type=int, default=1500, help="morceaux de réponse au plus (puis « Arrêter »)")
    pq.add_argument("--etapes", type=int, default=4, help="étapes de l'agent au plus par message")
    pq.add_argument("--redemarrer", action="store_true", help="relancer le serveur puis une nouvelle conversation")
    pq.add_argument("--comparer", nargs="+", metavar="JSON", help="comparer les textes de séances déjà faites")
    pq.add_argument("--json")
    pj = sp.add_parser("ajouts")
    pj.add_argument("--modele", default="~/modeles-geants/flash-next-iq3_xxs/"
                                        "Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_XXS-00001-of-00002.gguf")
    pj.add_argument("--memoire", default="econome", choices=("rapide", "econome"))
    pj.add_argument("--moteur", default=str(ICI), help="dossier « moteur » du code à mesurer (lancé tel quel)")
    pj.add_argument("--python", default=sys.executable)
    pj.add_argument("--port", type=int, default=18082)
    pj.add_argument("--etat-dir", help="LUMEN_ETAT_DIR du serveur (jamais celui de l'utilisateur ; ses socles sont "
                                       "effacés avant la mesure)")
    pj.add_argument("--journal-moteur", help="sortie du serveur (défaut : /tmp/ajouts-<memoire>.log)")
    pj.add_argument("--requete", default=str(REQUETE_LUMEN))
    pj.add_argument("--neuf", type=int, default=4400, help="jetons du prompt neuf")
    pj.add_argument("--paliers", type=int, nargs="+", default=[5000, 10000, 15000])
    pj.add_argument("--tailles", type=int, nargs="+", default=[100, 500, 800], help="résultats d'outils ajoutés")
    pj.add_argument("--paliers-ecriture", type=int, nargs="*", default=[10000, 15000])
    pj.add_argument("--ecriture", type=int, default=200, help="morceaux de réponse des mesures d'écriture")
    pj.add_argument("--comparer", nargs="+", metavar="JSON")
    pj.add_argument("--json")
    for nom in ("cache", "rejouer"):
        pc = sp.add_parser(nom)
        pc.add_argument("--modele", default="~/modeles-geants/flash-next-iq3_xxs/"
                                            "Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_XXS-00001-of-00002.gguf")
        pc.add_argument("--memoire", default="econome", choices=("rapide", "econome"))
        pc.add_argument("--moteur", default=str(ICI), help="dossier « moteur » du code à mesurer (lancé tel quel)")
        pc.add_argument("--python", default=sys.executable)
        pc.add_argument("--port", type=int, default=18082)
        pc.add_argument("--etat-dir", required=True, help="LUMEN_ETAT_DIR du serveur (jamais ~/.lumen ; vidé avant)")
        pc.add_argument("--journal-moteur")
        pc.add_argument("--json")
    pc = sp.choices["cache"]
    pc.add_argument("--requete", default=str(REQUETE_LUMEN))
    pc.add_argument("--paliers", type=int, nargs="+", default=[5000, 10000, 15000])
    pc.add_argument("--sonde", type=int, default=24, help="morceaux de réponse du message sonde")
    pc.add_argument("--calme", type=float, default=4.0, help="secondes sans requête avant de mettre le cache de côté")
    pc.add_argument("--delais", type=float, nargs="*", default=[0, 60],
                    help="premier message d'une nouvelle conversation, tant de secondes après le chargement")
    pc.add_argument("--etapes-libres", type=int, default=2, help="étapes de l'agent écrites librement par le modèle")
    pc.add_argument("--plafond-libre", type=int, default=400, help="morceaux de réponse d'une étape libre")
    pc.add_argument("--effacer-socles", action="store_true",
                    help="ancien code : socles effacés avant chaque premier message (sources « modifiées »)")
    pr = sp.choices["rejouer"]
    pr.add_argument("--corps", required=True, help="fichier écrit par test-prefixe.mjs (LUMEN_PREFIXE_CORPS)")
    pr.add_argument("--conversations", nargs="+", default=["A", "E", "C"])
    pr.add_argument("--pause", type=float, default=1.0, help="secondes entre deux requêtes (l'outil qui tourne)")
    a = p.parse_args()
    if a.cmd == "ajouts" and a.comparer:
        comparer_ajouts(a.comparer)
        return
    if a.cmd == "ajouts" and not a.etat_dir:
        p.error("ajouts : --etat-dir obligatoire (un dossier à part, jamais ~/.lumen)")
    if a.cmd == "seance" and a.comparer:
        comparer_seances(a.comparer)
        return
    if a.cmd == "seance" and not a.etat_dir:
        p.error("seance : --etat-dir obligatoire (un dossier à part, jamais ~/.lumen)")
    if a.cmd == "premier-mot" and a.comparer:
        comparer(*a.comparer)
        return
    if a.cmd == "vitesse" and a.comparer:
        comparer_vitesse(a.comparer)
        return
    sortie = {"aiguille": aiguille, "premier-mot": premier_mot, "verification": verification,
              "segments": segments, "mtp": mtp, "vitesse": vitesse, "exactitude": exactitude, "seance": seance,
              "ajouts": ajouts, "cache": cache, "rejouer": rejouer}[a.cmd](a)
    if a.json:
        Path(a.json).write_text(json.dumps(sortie, ensure_ascii=False, indent=1))
        print(f"→ {a.json}")


if __name__ == "__main__":
    main()
