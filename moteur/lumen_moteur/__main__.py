# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Lance le moteur de Lumen : ouvre le modèle par le registre des architectures (lumen_moteur/architectures/) et sert
l'API compatible OpenAI (la même que Strata).

  .venv/bin/python -m lumen_moteur --modele ~/modeles-geants/flash-next-q2_0/…-00001-of-00002.gguf --port 8081
  .venv/bin/python -m lumen_moteur --lister ~/modeles-geants ~/modeles-ia
      → JSON {"modeles": [{nom, chemin, fichiers, taille, modifie, architecture, titre, contexte, pris_en_charge,
        raison, identifiant, vision, fiche}]} : tous les GGUF de ces dossiers et de ~/.lumen/modeles, et ce que le
        moteur en pense (en-têtes seulement, ≈ 0,1 s par fichier, sans MLX ; voir catalogue.py). Lumen s'en sert
        pour proposer chaque modèle lisible sous « lumen/<nom> » ; embeddings: true marque un modèle d'embeddings
        (nomic-embed-text), que Lumen ne propose pas en discussion.

Vision (lot V1) : le projecteur du modèle (--mmproj, sinon le fichier de vision que le catalogue rattache au modèle :
mmproj.gguf de son dossier ou de sa fiche lumen.json) se charge sur le même backend par vision.ouvrir, au plus
1 024 jetons par image (--vision-max-jetons, ou la variable LUMEN_VISION_MAX_JETONS : une plus grande image est réduite
avant l'encodeur, proportions gardées) ; --mmproj aucun s'en passe. Un projecteur illisible,
ou d'une famille sans encodeur, ne bloque pas le modèle : il est servi en texte seul, avec la raison dans le journal.
Un modèle qui calcule sans F (qwen4exp sur un Mac : MLX et noyaux Metal, calcul_interne) a quand même son projecteur :
l'interface F (calcul.charger(), F-mlx sur la puce) est alors chargée pour lui seul (lot V1 bis).

Un modèle d'embeddings (drapeau Architecture.embeddings) se charge par embeddings.charger, sur le processeur
(LUMEN_CALCUL_EMBEDDINGS, sinon mlx-cpu, ggml-cpu ou numpy), et se sert par serveur.ServeurEmbeddings : /v1/embeddings,
/api/embed, /lumen/api/embed, /v1/models, /props ; pas de discussion.

Rien n'importe MLX avant le chargement d'un modèle qui en a besoin : --lister et la partie commune marchent sous
Linux et Windows sans MLX. Arrêt : Ctrl-C ou SIGTERM sous Mac et Linux ; Ctrl-C ou Ctrl+Pause sous Windows, qui n'a
pas de SIGTERM (Lumen y ferme l'arbre de processus).
"""
import argparse
import json
import os
import signal
import sys
import threading
import time


CONTEXTE_DEFAUT = 32768        # --contexte auto ailleurs que pour un modèle extensible sur un Mac (l'ancien défaut)


def dossier_instantanes() -> str | None:
    """Où le générateur garde les états (socles et conversations) d'un démarrage à l'autre : LUMEN_ETAT_DIR (sinon
    ~/.lumen)/moteur/instantanes ; LUMEN_CACHE_DISQUE=0 (ou l'ancien LUMEN_SOCLES_DISQUE=0) : en mémoire seulement."""
    non = ("0", "non", "faux", "false", "no")
    if any(os.environ.get(v, "").strip().lower() in non for v in ("LUMEN_CACHE_DISQUE", "LUMEN_SOCLES_DISQUE")):
        return None
    base = os.environ.get("LUMEN_ETAT_DIR") or os.path.expanduser("~/.lumen")
    return os.path.join(base, "moteur", "instantanes")


# Réglages du cache sur le disque (generateur.py, cache_disque.py ; docs/mlx-et-ssd.md § 14) : variable → (clé, type,
# facteur). Absente ou illisible : la valeur par défaut du générateur.
REGLAGES_CACHE = {
    "LUMEN_CACHE_CONVERSATIONS": ("conversations", int, 1),     # conversations gardées (8)
    "LUMEN_CACHE_GIO": ("octets", float, 1 << 30),               # Gio pour les conversations (8)
    "LUMEN_CACHE_SOCLES": ("socles", int, 1),                    # socles gardés (8)
    "LUMEN_CACHE_SOCLES_GIO": ("socles_octets", float, 1 << 30), # Gio pour les socles (2)
    "LUMEN_CACHE_JALONS": ("jalons", int, 1),                    # jalons d'une conversation (2)
    "LUMEN_CACHE_ESPACEMENT": ("espacement", int, 1),            # jetons entre deux jalons (2048)
    "LUMEN_CACHE_PREPARER": ("preparer", int, 1),                # socles périmés relus au démarrage (4 ; 0 : aucun)
    "LUMEN_CACHE_SEL": ("sel", str, None),                       # mesures : comme si les sources avaient changé
}


def reglages_cache(env=None) -> dict:
    """Les réglages du cache sur le disque lus dans l'environnement (REGLAGES_CACHE)."""
    env = os.environ if env is None else env
    sortie = {}
    for var, (cle, type_, facteur) in REGLAGES_CACHE.items():
        brut = str(env.get(var, "")).strip()
        if not brut:
            continue
        try:
            v = type_(brut.replace(",", ".")) if type_ is not str else brut
        except ValueError:
            print(f"{var} = « {brut} » ignoré (nombre attendu)", file=sys.stderr, flush=True)
            continue
        if type_ is not str:
            if v < 0:
                continue
            v = int(v * facteur)
        sortie[cle] = v
    return sortie


def preparer_arret(posix: bool | None = None):
    """À appeler juste avant de lancer les fils du serveur ; rend la fonction qui attend l'ordre d'arrêt.
      Mac, Linux : SIGINT (Ctrl-C) et SIGTERM (arrêt par Lumen) sont bloqués dans ce fil et dans les fils lancés
        ensuite (ils héritent du masque), puis attendus par sigwait : un fil du serveur n'est jamais interrompu au
        milieu d'une réponse.
      Windows : ni SIGTERM ni pthread_sigmask. Ctrl-C (SIGINT) et Ctrl+Pause (SIGBREAK) lèvent un drapeau, attendu
        par pas de 0,5 s (les gestionnaires de signaux ne tournent que dans le fil principal, entre deux attentes).
    posix : forcer l'une ou l'autre voie (tests) ; par défaut, selon que ce Python a signal.pthread_sigmask."""
    if posix is None:
        posix = hasattr(signal, "pthread_sigmask")
    if posix:
        signaux = {signal.SIGINT, signal.SIGTERM}
        signal.pthread_sigmask(signal.SIG_BLOCK, signaux)
        return lambda: signal.sigwait(signaux)
    arret = threading.Event()
    for nom in ("SIGINT", "SIGBREAK"):
        if hasattr(signal, nom):
            signal.signal(getattr(signal, nom), lambda *_: arret.set())

    def attendre() -> None:
        while not arret.wait(0.5):
            pass

    return attendre


def _sorties_utf8() -> None:
    """Sorties en UTF-8 et ligne par ligne, même redirigées vers un fichier (Lumen lit le JSON de --lister et le
    journal de ~/.lumen/moteur/ en UTF-8 ; sous Windows, une sortie redirigée suivrait sinon la page de code ANSI)."""
    for flux in (sys.stdout, sys.stderr):
        if hasattr(flux, "reconfigure"):
            flux.reconfigure(encoding="utf-8", line_buffering=True)


def _projecteur(option: str | None, chemin: str, architecture: str, F, modele, max_jetons: int | None = None):
    """Le projecteur de vision branché sur `modele`, ou None (pas de fichier de vision, « --mmproj aucun », ou
    projecteur refusé : la raison va au journal et le modèle reste servi en texte seul). max_jetons : None → la
    variable LUMEN_VISION_MAX_JETONS, sinon 1 024 (vision/qwen35.py)."""
    if option and option.strip().lower() == "aucun":
        return None
    if option:
        fichier = os.path.expanduser(option)
    else:
        from .catalogue import decrire
        fichier = decrire(chemin).get("vision")
    if not fichier:
        return None
    from . import calcul, vision
    from .catalogue import ModeleNonPrisEnCharge
    try:
        if F is None:
            # Le modèle de texte calcule sans F (qwen4exp sur un Mac : modele.py, MLX et noyaux Metal) ; l'encodeur
            # d'images, lui, est écrit contre F : F-mlx sur la puce, chargé pour lui seul (même processus, même MLX)
            F = calcul.charger()
        projecteur = vision.ouvrir(architecture, fichier, F, max_jetons=max_jetons)
        projecteur.brancher(modele)
        return projecteur
    except (ModeleNonPrisEnCharge, calcul.CalculIndisponible, OSError, ValueError) as e:
        print(f"Vision désactivée ({os.path.basename(str(fichier))}) : {e}", file=sys.stderr, flush=True)
        return None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modele", help="fichier GGUF (le morceau 1 s'il y en a plusieurs)")
    p.add_argument("--lister", nargs="*", metavar="DOSSIER",
                   help="lister les modèles de ces dossiers et de ~/.lumen/modeles (JSON)")
    p.add_argument("--hote", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8081)
    p.add_argument("--contexte", default="auto",
                   help="jetons de contexte, ou « auto » (défaut) : sur un Mac, ce que permet la mémoire pour un modèle "
                        "extensible (qwen4exp, qwen35 : contexte.py ; jamais moins de 32 768 ni plus que celui de "
                        "l'entraînement) ; ailleurs 32 768")
    p.add_argument("--nom", help="nom annoncé dans /v1/models (par défaut : tiré du nom du fichier)")
    p.add_argument("--memoire", choices=("rapide", "econome", "auto"), default=None,
                   help="rapide (défaut : grand cache d'experts, ≈ 20 Go), econome (≈ 11 à 14 Go, un peu plus lent) ou "
                        "auto (econome, et le cache d'experts grandit jusqu'à celui de rapide quand la mémoire du Mac "
                        "est vraiment libre, rendu dès que la pression monte : pression.py) ; sans l'option : variable "
                        "LUMEN_MEMOIRE")
    p.add_argument("--mmproj", help="projecteur de vision (par défaut : celui du dossier du modèle ; « aucun » : sans)")
    p.add_argument("--vision-max-jetons", type=int, default=None,
                   help="jetons par image au plus (défaut : variable LUMEN_VISION_MAX_JETONS, sinon 1024) ; une plus "
                        "grande image est réduite avant l'encodeur")
    p.add_argument("--mtp", choices=("auto", "oui", "non"), default=None,
                   help="prédiction multi-jetons (décodage spéculatif) : auto (défaut : active si le modèle a une tête "
                        "MTP, sauf avec une carte graphique qui laisse des couches au processeur, où elle ne paie pas), "
                        "oui (active même alors) ou non (tête ni chargée ni utilisée) ; sans l'option : variable "
                        "LUMEN_MTP")
    a = p.parse_args()
    _sorties_utf8()
    if a.lister is not None:
        from .catalogue import lister
        dossiers = a.lister or [os.path.expanduser("~/modeles-geants"), os.path.expanduser("~/modeles-ia")]
        json.dump({"modeles": lister(dossiers)}, sys.stdout, ensure_ascii=False)
        sys.stdout.write("\n")
        return
    if not a.modele:
        p.error("--modele est obligatoire (ou --lister)")
    memoire = a.memoire or os.environ.get("LUMEN_MEMOIRE", "").strip().lower() or "rapide"
    if memoire not in ("rapide", "econome", "auto"):
        p.error(f"LUMEN_MEMOIRE = « {memoire} » : valeurs possibles rapide, econome ou auto")
    reglage_memoire, memoire = memoire, ("econome" if memoire == "auto" else memoire)   # auto : econome au départ
    mtp = a.mtp or os.environ.get("LUMEN_MTP", "").strip().lower() or "auto"
    if mtp not in ("auto", "oui", "non"):
        p.error(f"LUMEN_MTP = « {mtp} » : valeurs possibles auto, oui ou non")
    mtp_force = mtp == "oui"
    mtp = "non" if mtp == "non" else "auto"           # le générateur ne connaît que auto (tête utilisée) et non
    contexte_auto = str(a.contexte).strip().lower() == "auto"
    if not contexte_auto:
        try:
            a.contexte = int(a.contexte)
        except ValueError:
            p.error(f"--contexte « {a.contexte} » : un nombre de jetons, ou auto")
        if a.contexte < 1:
            p.error("--contexte : au moins 1 jeton")

    # Carte NVIDIA et paquet .basalt à côté du modèle : le moteur rapide (rapide.py) sert à notre place, mêmes routes et
    # même nom. Absent, désactivé ou en échec : on continue ici, comme avant
    from . import rapide
    raison = rapide.raison_absence(a.modele)
    if raison is None:
        from .catalogue import nom_modele
        code = rapide.servir(os.path.expanduser(a.modele), a.nom or nom_modele(os.path.expanduser(a.modele)), a.hote, a.port,
                             None if contexte_auto else a.contexte, reglage_memoire,
                             images=(a.mmproj or "").strip().lower() != "aucun")
        if code is not None:
            sys.exit(code)
        raison = "il n'a pas démarré (voir plus haut dans ce journal)"
    if rapide.sans_poids(os.path.expanduser(a.modele)):
        print(f"Le moteur de Lumen ne peut pas lire {os.path.basename(a.modele)} : ce modèle ne tourne qu'avec le moteur "
              f"rapide, et {raison}", file=sys.stderr, flush=True)
        sys.exit(2)

    from . import architectures, calcul, contexte, embeddings, outils_appel
    from .catalogue import ModeleNonPrisEnCharge, nom_modele
    from .gabarit import Gabarit
    from .generateur import GenerateurLumen
    from .gguf import ouvrir
    from .serveur import Serveur, ServeurEmbeddings, servir
    from .tokeniseur import Tokeniseur, pris_en_charge

    chemin = os.path.expanduser(a.modele)
    t0 = time.perf_counter()
    try:
        g = ouvrir(chemin)
        nom_arch = g.meta.get("general.architecture")
        if not nom_arch:
            raise architectures.ArchitectureInconnue("en-tête sans general.architecture : fichier GGUF incomplet")
        cls = architectures.classe(str(nom_arch))
        raison = pris_en_charge(g.meta)
        if raison:
            raise ModeleNonPrisEnCharge(raison)
        if cls.embeddings:
            # Modèle d'embeddings : sur le processeur (LUMEN_CALCUL_EMBEDDINGS), sans générateur ni gabarit
            encodeur = embeddings.charger(chemin, plan=architectures.Plan(
                contexte=CONTEXTE_DEFAUT if contexte_auto else a.contexte))
        else:
            # Le backend de calcul (LUMEN_CALCUL) ; qwen4exp calcule lui-même avec MLX (architectures/qwen4exp.py)
            F = None if cls.calcul_interne else calcul.charger()
            regler_memoire = getattr(F, "regler_memoire", None)     # F-ggml : borne le réarrangement des poids
            if callable(regler_memoire):
                regler_memoire(memoire)
            tok, gabarit = Tokeniseur(g.meta), Gabarit(g.meta)
            # --contexte auto : un modèle extensible sur un Mac est chargé pour son contexte d'entraînement (ses caches
            # grandissent à la demande), puis borné après le chargement à ce que permet la mémoire (contexte.py)
            extensible = (contexte_auto and getattr(cls, "contexte_extensible", False)
                          and (F is None or getattr(F, "nom", "") == "mlx"))
            # Archi non extensible qui tient un long contexte pour peu de mémoire (contexte_defaut_auto, deepseek41) :
            # ce contexte-là, jamais plus que celui du modèle
            ctx_modele = int(g.meta.get(f"{nom_arch}.context_length") or CONTEXTE_DEFAUT)
            defaut_auto = min(getattr(cls, "contexte_defaut_auto", None) or CONTEXTE_DEFAUT, ctx_modele)
            contexte_plan = (ctx_modele if extensible
                             else defaut_auto if contexte_auto else a.contexte)
            modele = architectures.ouvrir(g, F, architectures.Plan(contexte=contexte_plan, memoire=memoire,
                                                                   mtp=mtp == "auto", mtp_force=mtp_force))
    except (ModeleNonPrisEnCharge, calcul.CalculIndisponible, FileNotFoundError) as e:
        # Message clair (Lumen le montre tel quel, depuis la fin du journal) au lieu d'une trace Python
        print(f"Le moteur de Lumen ne peut pas lire {os.path.basename(chemin)} : {e}", file=sys.stderr, flush=True)
        sys.exit(2)
    nom = a.nom or nom_modele(chemin)
    if cls.embeddings:
        attendre_arret = preparer_arret()
        http = servir(ServeurEmbeddings(encodeur, nom, g.meta), a.hote, a.port)
        print(f"Prêt en {time.perf_counter() - t0:.1f} s : http://{a.hote}:{a.port}/v1 (modèle d'embeddings « {nom} », "
              f"{encodeur.dimension} dimensions, calcul {encodeur.F.nom})", flush=True)
        attendre_arret()
        http.shutdown()
        return
    projecteur = _projecteur(a.mmproj, chemin, str(nom_arch), F, modele, a.vision_max_jetons)
    # Contexte (décembre 2026) : mesuré une fois le modèle et son projecteur chargés
    reglage, detail_contexte = None, None
    if extensible:
        reglage = contexte.mesurer(modele, g.meta, memoire)
        detail_contexte = reglage.pour(memoire)
        contexte_plan = detail_contexte["contexte"]
        contexte.appliquer(modele, reglage, contexte_plan)
    # Famille du modèle (outils_appel) : découpage de la sortie, arrêts, frontière de message des instantanés
    analyseur = outils_appel.analyseur(g.meta, tok)
    gen = GenerateurLumen(modele, nom, contexte_plan, debut_reponse=analyseur.debut_reponse, mtp=mtp,
                          dossier_instantanes=dossier_instantanes(), cache=reglages_cache())
    if reglage is not None:
        gen.regler_contexte_auto(reglage, detail_contexte)
    if reglage_memoire == "auto":
        gen.demarrer_auto()                       # sans relevé possible (PC) ou sans arène réglable : reste econome
    # Ctrl-C et arrêt : bloqués avant de lancer les fils du serveur, puis attendus ici
    attendre_arret = preparer_arret()
    http = servir(Serveur(gen, tok, gabarit, g.meta, analyseur, projecteur=projecteur), a.hote, a.port)
    budget = getattr(modele, "budget_experts_gio", None)
    nom_memoire = "auto (econome au départ)" if reglage_memoire == "auto" else memoire
    detail = f"mémoire {nom_memoire} : {budget:g} Gio d'experts" if budget is not None else f"mémoire {nom_memoire}"
    detail += f", contexte {gen.contexte} jetons" + (f" ({detail_contexte['raison']})" if detail_contexte else "")
    if projecteur is not None:
        detail += f", vision : {os.path.basename(projecteur.chemin)} ({projecteur.max_jetons} jetons par image au plus)"
    if getattr(modele, "mtp", None) is not None:
        detail += ", MTP actif (brouillon automatique de 1 à 4 jetons)" if mtp == "auto" else ""
    elif mtp == "auto" and getattr(modele, "mtp_raison", ""):
        detail += f", sans MTP ({modele.mtp_raison})"
    print(f"Prêt en {time.perf_counter() - t0:.0f} s : http://{a.hote}:{a.port}/v1 (modèle « {nom} », {detail})",
          flush=True)
    # Socles périmés (sources du moteur modifiées) relus en fond ; une vraie requête passe devant (generateur.py)
    threading.Thread(target=gen.preparer_socles, daemon=True, name="socles").start()
    attendre_arret()
    t1 = time.perf_counter()
    http.shutdown()
    # Arrêt (inactivité, « Décharger », arrêt de Lumen) : les états en attente finissent d'être écrits sur le disque
    gen.fermer()
    print(f"Arrêté en {time.perf_counter() - t1:.1f} s", flush=True)


if __name__ == "__main__":
    main()
