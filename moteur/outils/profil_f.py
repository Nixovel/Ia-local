# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Profil d'usage des experts d'un modèle calculé par F avec une carte graphique (architecture qui compte `usage_total` :
deepseek41) : lit des textes variés, répond à des questions variées, et écrit combien de fois chaque expert a servi dans
moteur/profils/<nom>.npy. Le moteur place ensuite les plus demandés sur la carte, puis en RAM, dès le chargement.
outils/profil.py fait la même chose sur un Mac (MLX).

  .venv/Scripts/python outils/profil_f.py --modele MODELE.gguf [--jetons 160] [--lecture 6000] [--sortie FICHIER.npy]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ICI = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ICI))

from lumen_moteur import architectures, calcul, outils_appel  # noqa: E402
from lumen_moteur.gabarit import Gabarit  # noqa: E402
from lumen_moteur.gguf import ouvrir  # noqa: E402
from lumen_moteur.preparation import chemin_profil  # noqa: E402
from lumen_moteur.tokeniseur import Tokeniseur  # noqa: E402

# (question, réflexion) : sujets, langues et formes variés ; aucune n'est une question de mesure
QUESTIONS = [
    ("Quelle est la capitale de l'Australie et pourquoi n'est-ce pas Sydney ?", False),
    ("Écris un poème de huit vers sur l'automne en Bretagne.", False),
    ("Explique la différence entre TCP et UDP, avec un exemple d'usage pour chacun.", False),
    ("Donne une recette simple de crêpes pour quatre personnes.", False),
    ("Résume l'histoire de la Révolution française en dix lignes.", False),
    ("Write a short email to a colleague asking to move tomorrow's meeting to Friday.", False),
    ("Écris une fonction JavaScript qui trie un tableau d'objets par date, puis explique-la.", False),
    ("Combien font 17 × 23 ? Détaille le calcul, puis vérifie-le autrement.", True),
    ("Quels sont les avantages et les inconvénients du télétravail ? Fais une liste.", False),
    ("Explique comment fonctionne la photosynthèse à un enfant de dix ans.", False),
    ("Traduis en anglais : « Le chat dort sur le canapé pendant que la pluie tombe. »", False),
    ("Écris un script bash qui sauvegarde un dossier dans une archive datée.", False),
    ("Mon site affiche une page blanche en React après le build. Par où je commence pour trouver la cause ?", True),
    ("Prove that the square root of 2 is irrational.", True),
    ("Fais-moi un programme de musculation sur trois jours pour un débutant.", False),
    ("Écris en Rust une fonction qui lit un fichier CSV et calcule la moyenne d'une colonne.", False),
    ("Quel temps fera-t-il demain à Nantes ?", True),
    ("Raconte une blague courte, puis explique pourquoi elle est drôle.", False),
    ("Crée une page HTML avec un bouton qui change la couleur du fond.", False),
    ("salut sa va ? tu peu maider a ecrire un message pour mon proprio stp, le chaufage marche plus", False),
]
OUTILS = [{"type": "function", "function": {"name": n, "description": d, "parameters": {"type": "object", "properties": p}}}
          for n, d, p in (("chercher_web", "Cherche sur Internet.", {"requete": {"type": "string"}}),
                          ("lire_fichier", "Lit un fichier texte.", {"chemin": {"type": "string"}}),
                          ("commande", "Exécute une commande.", {"commande": {"type": "string"}}))]


def textes(longueur: int) -> list[str]:
    """Des textes du dépôt : documentation en français, Python, TypeScript."""
    racine = ICI.parent
    noms = ("docs/fonctionnalites.md", "moteur/lumen_moteur/generateur.py", "src/lib/agent.ts", "README.md")
    return [(racine / n).read_text(encoding="utf-8")[:longueur] for n in noms if (racine / n).exists()]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modele", required=True)
    p.add_argument("--jetons", type=int, default=160, help="jetons écrits par question")
    p.add_argument("--lecture", type=int, default=6000, help="caractères lus dans chacun des textes du dépôt")
    p.add_argument("--sortie", help="défaut : moteur/profils/<nom>.npy")
    a = p.parse_args()
    for flux in (sys.stdout, sys.stderr):
        flux.reconfigure(encoding="utf-8", line_buffering=True)
    g = ouvrir(str(Path(a.modele).expanduser()))
    tok, gabarit = Tokeniseur(g.meta), Gabarit(g.meta)
    arrets = outils_appel.analyseur(g.meta, tok).arrets
    modele = architectures.ouvrir(g, calcul.charger(), architectures.Plan(contexte=8192))
    if getattr(modele, "usage_total", None) is None:
        raise SystemExit("cette architecture ne compte pas l'usage de ses experts")
    try:
        t0, lus, ecrits = time.perf_counter(), 0, 0
        for texte in textes(a.lecture):
            ids = tok.encoder(texte)
            modele.avancer(ids, modele.etat_neuf())
            lus += len(ids)
            print(f"lu : {len(ids)} jetons ({time.perf_counter() - t0:.0f} s)")
        for k, (question, reflexion) in enumerate(QUESTIONS):
            outils = OUTILS if k % 4 == 0 else None
            ids = tok.encoder(gabarit.rendre([{"role": "user", "content": question}], outils, reflexion=reflexion))
            etat = modele.etat_neuf()
            logits, n = np.asarray(modele.avancer(ids, etat)), 0
            while n < a.jetons and (i := int(np.argmax(logits[-1]))) not in arrets:
                logits, n = np.asarray(modele.avancer([i], etat)), n + 1
            lus, ecrits = lus + len(ids), ecrits + n
            print(f"question {k + 1}/{len(QUESTIONS)} : {n} jetons ({time.perf_counter() - t0:.0f} s)")
        usage = modele.usage_total.copy()
    finally:
        modele.fermer()
    sortie = Path(a.sortie) if a.sortie else chemin_profil(g.fichiers[0])
    sortie.parent.mkdir(exist_ok=True)
    np.save(sortie, usage.astype(np.int32))
    print(f"→ {sortie} : {lus} jetons lus, {ecrits} écrits, {int((usage > 0).sum())} experts vus sur {usage.size}")


if __name__ == "__main__":
    main()
