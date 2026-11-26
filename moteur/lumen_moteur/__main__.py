# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Lance le moteur de Lumen : charge le modèle et sert l'API compatible OpenAI (la même que Strata).

  .venv/bin/python -m lumen_moteur --modele ~/modeles-geants/flash-next-q2_0/…-00001-of-00002.gguf --port 8081
  .venv/bin/python -m lumen_moteur --lister ~/modeles-geants ~/modeles-ia
      → JSON {"modeles": [{nom, chemin, fichiers, taille, modifie, architecture, titre, contexte, pris_en_charge,
        raison}]} : tous les GGUF de ces dossiers et ce que le moteur en pense (en-têtes seulement, ≈ 0,1 s par
        fichier, sans MLX). Lumen s'en sert pour proposer chaque modèle lisible sous « lumen/<nom> ».
"""
import argparse
import json
import os
import signal
import sys
import time


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modele", help="fichier GGUF (le morceau 1 s'il y en a plusieurs)")
    p.add_argument("--lister", nargs="*", metavar="DOSSIER", help="lister les modèles de ces dossiers (JSON)")
    p.add_argument("--hote", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8081)
    p.add_argument("--contexte", type=int, default=32768)
    p.add_argument("--nom", help="nom annoncé dans /v1/models (par défaut : tiré du nom du fichier)")
    p.add_argument("--memoire", choices=("rapide", "econome"), default=None,
                   help="rapide (défaut : grand cache d'experts, ≈ 20 Go) ou econome (≈ 11 à 14 Go, un peu plus lent) ;"
                        " sans l'option : variable LUMEN_MEMOIRE")
    a = p.parse_args()
    if a.lister is not None:
        from .catalogue import lister
        dossiers = a.lister or [os.path.expanduser("~/modeles-geants"), os.path.expanduser("~/modeles-ia")]
        json.dump({"modeles": lister(dossiers)}, sys.stdout, ensure_ascii=False)
        sys.stdout.write("\n")
        return
    if not a.modele:
        p.error("--modele est obligatoire (ou --lister)")
    memoire = a.memoire or os.environ.get("LUMEN_MEMOIRE", "").strip().lower() or "rapide"
    if memoire not in ("rapide", "econome"):
        p.error(f"LUMEN_MEMOIRE = « {memoire} » : valeurs possibles rapide ou econome")

    from .catalogue import ModeleNonPrisEnCharge, nom_modele
    from .gabarit import Gabarit
    from .generateur import GenerateurLumen
    from .modele import Modele
    from .serveur import Serveur, servir
    from .tokeniseur import Tokeniseur

    # Journal écrit ligne par ligne même quand la sortie va dans un fichier (Lumen la redirige vers ~/.lumen/moteur/)
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)

    chemin = os.path.expanduser(a.modele)
    t0 = time.perf_counter()
    try:
        modele = Modele(chemin, memoire=memoire)
    except (ModeleNonPrisEnCharge, FileNotFoundError) as e:
        # Message clair (Lumen le montre tel quel, depuis la fin du journal) au lieu d'une trace Python
        print(f"Le moteur de Lumen ne peut pas lire {os.path.basename(chemin)} : {e}", file=sys.stderr, flush=True)
        sys.exit(2)
    tok, gabarit = Tokeniseur(modele.meta), Gabarit(modele.meta)
    modele.charger()
    nom = a.nom or nom_modele(chemin)
    gen = GenerateurLumen(modele, nom, a.contexte, debut_reponse=tok.ids.get("<|im_start|>"))
    # Ctrl-C et arrêt : bloqués avant de lancer les fils du serveur, puis attendus ici (sigwait)
    signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT, signal.SIGTERM})
    http = servir(Serveur(gen, tok, gabarit, modele.meta), a.hote, a.port)
    print(f"Prêt en {time.perf_counter() - t0:.0f} s : http://{a.hote}:{a.port}/v1 (modèle « {nom} », mémoire "
          f"{memoire} : {modele.budget_experts_gio:g} Gio d'experts)", flush=True)
    signal.sigwait({signal.SIGINT, signal.SIGTERM})
    http.shutdown()


if __name__ == "__main__":
    main()
