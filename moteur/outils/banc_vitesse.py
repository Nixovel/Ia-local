# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Banc de vitesse automatique (décembre 2026, branche opti-ecriture ; docs/mlx-et-ssd.md § 15) : une séance Agent réaliste
rejouée sur le serveur du moteur lancé COMME LUMEN LE LANCE (--memoire, --contexte auto, tête MTP, vision), comparée à
une référence enregistrée dans mesures/ ; toute régression au-delà d'une marge est signalée, en français. ≈ 5 min en
econome (Flash-Next IQ3_XXS), jamais plus de 10.

  cd moteur && .venv/bin/python -m outils.banc_vitesse                 # compare à mesures/banc-vitesse-econome.json
  .venv/bin/python -m outils.banc_vitesse --enregistrer                # (re)fait la référence
  .venv/bin/python -m outils.banc_vitesse --memoire rapide --json /tmp/banc.json

La séance (mode déterministe, réflexion « medium » sauf pour le code, comme Lumen) :
  question     nouvelle conversation en mode Agent (consignes et outils de Lumen, ≈ 3 400 jetons lus : un prompt neuf),
               question courte ; écriture
  ecriture-2k  un document de ≈ 2 000 jetons à résumer (sans consignes) ; écriture
  code         un fichier Python à réécrire avec une modification (recopie) ; écriture, réflexion coupée
  edit_file    l'agent a lu le fichier (read_file) et doit le corriger : appel edit_file (old_string recopié)
  ajout-100, ajout-500, ajout-800   étapes de l'agent au-dessus d'une conversation reprise (résultats d'outils)
  ecriture-11k, ecriture-16k        la conversation d'agent grossie par des résultats d'outils (la doc du moteur), le
               préchauffage de Lumen (historique et message vide, max_tokens 1), puis « résume » ; écriture à ≈ 11 000 et
               16 000 jetons (arène des experts, acceptation du MTP)
  reprise      arrêt du moteur (SIGTERM, comme Lumen), relance, et le même message : lecture du prompt (cache disque)
Relevés (journal du moteur) : lecture du prompt, jetons/s, acceptation du MTP et de la copie, redimensionnements de
l'arène ; empreinte maximale du processus et échange du système (toutes les 2 s) ; textes (identiques à la référence
attendus, sauf changement voulu des calculs).

Comparaison : moyenne pondérée des écritures plus lente que la référence de plus de --marge-vitesse (6 %), une écriture
seule de plus de 12 % (le bruit d'une séance à l'autre atteint ±8 %), une lecture plus longue de plus de --marge-lecture
(15 %, et 0,5 s), empreinte maximale de plus de 1 Gio, pic de mémoire de MLX (/props → lumen_mlx_octets) de plus de
0,5 Gio : RÉGRESSION (code de sortie 1). Un texte différent
est signalé (« à vérifier »), sans être une régression. Code 2 : séance impossible (moteur de l'utilisateur détecté sur
8081 : jamais deux gros modèles en mémoire ; serveur qui ne démarre pas).
Le dossier d'état du serveur (--etat-dir) est un dossier temporaire neuf, effacé à la fin ; jamais ~/.lumen.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

ICI = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ICI))
sys.path.insert(0, str(ICI / "outils"))

import mesure_opti as MO  # noqa: E402

MODELE = ("~/modeles-geants/flash-next-iq3_xxs/"
          "Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_XXS-00001-of-00002.gguf")
MARGE_VITESSE, MARGE_LECTURE, MARGE_LECTURE_S, MARGE_EMPREINTE = 0.06, 0.15, 0.5, 1.0
MARGE_ETAPE = 0.12          # une écriture seule : le bruit d'une séance à l'autre atteint ±8 % (même code, Mac qui
                            # échange déjà : 13,0 / 11,9 jetons/s pour le code, 11,6 / 10,5 à 11 000 jetons) ; la
                            # moyenne pondérée des écritures, elle, est jugée à MARGE_VITESSE

# Outil edit_file de Lumen (src/lib/agent.ts), absent de la requête enregistrée (mesures/requete-lumen-agent-web.json)
EDIT_FILE = {"type": "function", "function": {
    "name": "edit_file",
    "description": "Modifie un fichier existant en remplaçant un passage exact par un autre, sans retaper le reste : à "
                   "préférer à write_file pour toute correction ou modification. old_string doit être recopié tel quel "
                   "depuis le fichier (indentation comprise) et n'y apparaître qu'une fois : ajoute des lignes voisines "
                   "s'il le faut.",
    "parameters": {"type": "object", "properties": {
        "path": {"type": "string", "description": "Chemin du fichier"},
        "old_string": {"type": "string", "description": "Le passage exact à remplacer (une ou quelques lignes)"},
        "new_string": {"type": "string", "description": "Le nouveau texte (vide pour supprimer le passage)"},
        "replace_all": {"type": "boolean", "description": "true pour remplacer toutes les occurrences de old_string "
                                                          "(optionnel)"}},
        "required": ["path", "old_string", "new_string"]}}}

# Un fichier de code figé (la séance doit rester la même d'une version du moteur à l'autre)
STATS_PY = '''"""Petites statistiques sur des listes de nombres (module d'exemple)."""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class Resume:
    nombre: int
    moyenne: float
    mediane: float
    ecart_type: float
    minimum: float
    maximum: float


def moyenne(valeurs: list[float]) -> float:
    total = 0.0
    for v in valeurs:
        total += v
    return total / len(valeurs)


def mediane(valeurs: list[float]) -> float:
    tries = sorted(valeurs)
    n = len(tries)
    milieu = n // 2
    if n % 2 == 1:
        return tries[milieu]
    return (tries[milieu - 1] + tries[milieu]) / 2


def ecart_type(valeurs: list[float]) -> float:
    m = moyenne(valeurs)
    somme = 0.0
    for v in valeurs:
        somme += (v - m) ** 2
    return math.sqrt(somme / len(valeurs))


def resumer(valeurs: list[float]) -> Resume:
    return Resume(
        nombre=len(valeurs),
        moyenne=moyenne(valeurs),
        mediane=mediane(valeurs),
        ecart_type=ecart_type(valeurs),
        minimum=min(valeurs),
        maximum=max(valeurs),
    )


def lire_fichier(chemin: str) -> list[float]:
    valeurs = []
    with open(chemin, encoding="utf-8") as f:
        for ligne in f:
            ligne = ligne.strip()
            if not ligne or ligne.startswith("#"):
                continue
            valeurs.append(float(ligne.replace(",", ".")))
    return valeurs


if __name__ == "__main__":
    import sys
    r = resumer(lire_fichier(sys.argv[1]))
    print(f"{r.nombre} valeurs : moyenne {r.moyenne:.3f}, médiane {r.mediane:.3f}, écart-type {r.ecart_type:.3f}")
'''
QUESTION_COURTE = "Quelle est la différence entre un processus et un fil d'exécution ? Réponds en quelques lignes."
QUESTION_CODE = ("Réécris le fichier COMPLET en renommant la fonction `moyenne` en `moyenne_arithmetique` (et tous ses "
                 "appels), sans rien changer d'autre. Donne seulement le code.")
QUESTION_EDIT = ("Dans /Users/lumen/projet/stats.py, la fonction ecart_type plante sur une liste vide (division par "
                 "zéro) : corrige-la pour qu'elle renvoie 0.0 dans ce cas, et fais pareil pour moyenne.")


def _copie(lignes: list[str]) -> list[int] | None:
    for l in lignes:
        if m := re.search(r"\(copie : (\d+)/(\d+) jetons acceptés\)", l):
            return [int(m[1]), int(m[2])]
    return None


class Seance:
    """La séance (voir l'en-tête) contre un serveur lancé ici ; mesures[nom] = relevés d'une étape."""

    def __init__(self, a):
        self.a = a
        self.url = f"http://127.0.0.1:{a.port}"
        self.journal = Path(a.etat_dir) / "moteur.log"
        self.req = json.loads(Path(MO.REQUETE_LUMEN).read_text())
        self.systeme = {"role": "system", "content": self.req["system"]}
        self.outils = self.req["tools"] + [EDIT_FILE]
        self.decoupe = MO._Decoupe(a.modele, ICI)
        self.mesures: dict[str, dict] = {}
        self.pos = 0
        self.proc = self.gardien = self.releve = None
        self.appel = 0

    # ---------- serveur

    def lancer(self) -> None:
        self.proc = MO._lancer_serveur(self.a, self.journal)
        self.gardien = MO._Gardien(self.proc)
        self.gardien.start()
        if self.releve is None:
            self.releve = MO.Releve(self.proc.pid)
            self.releve.start()
        else:
            self.releve.pid = self.proc.pid
        lignes, self.pos = MO._lignes_journal(self.journal, self.pos)
        prets = [l for l in lignes if "Prêt en" in l]
        self.mesures.setdefault("_demarrage", {"ligne": prets[-1] if prets else ""})

    def mlx(self) -> dict | None:
        """Pic de mémoire de MLX depuis le démarrage du serveur (/props → lumen_mlx_octets), en Gio."""
        try:
            m = MO.props(self.url).get("lumen_mlx_octets") or {}
        except OSError:
            return None
        return {k: round(v / MO.GIO, 2) for k, v in m.items()} or None

    def arreter(self) -> dict:
        self.mesures["_mlx_avant_arret"] = self.mlx()
        self.gardien.fin.set()
        r = MO._arreter(self.proc, self.journal, self.pos)
        _, self.pos = MO._lignes_journal(self.journal, self.pos)
        return r

    def interrompue(self) -> str:
        return self.gardien.alerte if self.gardien is not None else ""

    # ---------- requêtes

    def envoyer(self, nom: str, messages: list, plafond: int, reflexion: bool = True, outils=True) -> dict:
        corps = {"model": "lumen", "temperature": 0, "messages": messages,
                 "chat_template_kwargs": ({"enable_thinking": True, "reasoning_effort": "medium"} if reflexion
                                          else {"enable_thinking": False})}
        if outils:
            corps["tools"] = self.outils
        r = MO._flux_borne(self.url, corps, plafond)
        lignes, self.pos = MO._lignes_journal(self.journal, self.pos)
        attente = time.time()
        while (MO._analyser(lignes).get("reponse") or 0) < min(20, plafond) and time.time() - attente < 15:
            time.sleep(0.5)                                  # la ligne « réponse » s'écrit quand le moteur s'arrête
            plus, self.pos = MO._lignes_journal(self.journal, self.pos)
            lignes += plus
        d = {**MO._analyser(lignes), **r, "copie": _copie(lignes)}
        d["neufs"] = (d.get("prompt") or 0) - (d.get("repris") or 0)
        self.mesures[nom] = d
        ar = " ".join(f"arène {x['avant']:g}→{x['apres']:g}" for x in d.get("arene", []))
        ecrit = (f" ; {d.get('reponse')} jetons à {d.get('jetons_s')} j/s"
                 + (f", MTP {d['mtp'][0]}/{d['mtp'][1]}" if d.get("mtp") else "")
                 + (f", copie {d['copie'][0]}/{d['copie'][1]}" if d.get("copie") else "")) if plafond > 1 else ""
        print(f"  {nom:14s} prompt {d.get('prompt')} (neufs {d['neufs']}) lu en {d.get('lecture_s')} s{ecrit} {ar}",
              flush=True)
        return d

    def prechauffer(self, nom: str, messages: list) -> dict:
        """Le préchauffage de Lumen pendant la frappe (src/chat.ts) : l'historique et un message vide, max_tokens 1."""
        r = MO._unique(self.url, {"model": "lumen", "temperature": 0, "tools": self.outils, "max_tokens": 1,
                                  "messages": [*messages, {"role": "user", "content": ""}],
                                  "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "medium"}})
        lignes, self.pos = MO._lignes_journal(self.journal, self.pos)
        d = {**MO._analyser(lignes), **r}
        self.mesures[nom] = d
        print(f"  {nom:14s} prompt {d.get('prompt')} (repris {d.get('repris')}) lu en {d.get('lecture_s')} s", flush=True)
        return d

    def outil(self, n: int) -> list:
        """Un appel web_fetch de l'agent et son résultat de n jetons (la doc du moteur, jamais deux fois le même)."""
        self.appel += 1
        c = {"id": f"call_{self.appel}", "type": "function",
             "function": {"name": "web_fetch", "arguments": json.dumps({"url": f"https://exemple.org/doc-{self.appel}"})}}
        return [{"role": "assistant", "content": "", "tool_calls": [c]},
                {"role": "tool", "tool_call_id": c["id"], "content": self.decoupe.morceau(n)}]

    def jetons(self, messages: list) -> int:
        return self.decoupe.jetons(messages, self.outils)

    def jouer(self) -> None:
        a, S = self.a, self.systeme
        self.lancer()
        etapes = [
            ("question", lambda: self.envoyer("question", [S, {"role": "user", "content":
                                                               f"{MO._repere(2)}\n\n{QUESTION_COURTE}"}], a.ecriture)),
            ("ecriture-2k", lambda: self.envoyer("ecriture-2k", [{"role": "user", "content":
                                                                   f"{self.decoupe.morceau(1950)}\n\nRésume ce texte en "
                                                                   f"détail."}], a.ecriture, outils=False)),
            ("code", lambda: self.envoyer("code", [{"role": "user", "content":
                                                    f"Voici mon fichier stats.py :\n\n```python\n{STATS_PY}```\n\n"
                                                    f"{QUESTION_CODE}"}], a.code, reflexion=False, outils=False)),
            ("edit_file", self._edit),
        ]
        for _, f in etapes:
            if self.interrompue():
                return
            f()
        # Conversation d'agent qui grandit
        h = [{"role": "user", "content": f"{MO._repere(6)}\n\n{MO.QUESTION_AJOUTS}"}]
        h += self.outil(max(100, 4400 - self.jetons([S, *h])))
        self.envoyer("agent-4k", [S, *h], 1)
        for n in (100, 500, 800):
            if self.interrompue():
                return
            h += self.outil(max(5, n - 50))
            self.envoyer(f"ajout-{n}", [S, *h], 1)
        fin = {"role": "user", "content": MO.QUESTION_ECRITURE}
        for palier in (11400, 16400):
            while not self.interrompue() and self.jetons([S, *h, fin]) < palier - 300:
                h += self.outil(min(3600, palier - self.jetons([S, *h, fin]) - 60))
                self.envoyer("croissance", [S, *h], 1)
            if self.interrompue():
                return
            self.prechauffer(f"prechauffage-{palier // 1000}k", [S, *h])
            self.envoyer(f"ecriture-{palier // 1000}k", [S, *h, fin], a.ecriture)
        # Reprise après un redémarrage : la même requête, relue depuis le cache sur le disque
        self.mesures["arret"] = self.arreter()
        self.lancer()
        self.envoyer("reprise", [S, *h, fin], 24)
        self.mesures["_mlx_fin"] = self.mlx()

    def _edit(self) -> None:
        c = {"id": "call_lu", "type": "function",
             "function": {"name": "read_file", "arguments": json.dumps({"path": "/Users/lumen/projet/stats.py"})}}
        self.envoyer("edit_file", [self.systeme, {"role": "user", "content": f"{MO._repere(4)}\n\n{QUESTION_EDIT}"},
                                   {"role": "assistant", "content": "", "tool_calls": [c]},
                                   {"role": "tool", "tool_call_id": "call_lu", "content": STATS_PY}], self.a.edit)

    def fermer(self) -> dict:
        memoire = self.releve.arreter() if self.releve is not None else {}
        if self.gardien is not None:
            self.gardien.fin.set()
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(60)
            except Exception:
                self.proc.kill()
        return memoire


# ---------------------------------------------------------------------------------------------------------------------
# Comparaison avec la référence

ECRITURES = ("question", "ecriture-2k", "code", "edit_file", "ecriture-11k", "ecriture-16k")
LECTURES = ("question", "ecriture-2k", "code", "edit_file", "agent-4k", "ajout-100", "ajout-500", "ajout-800",
            "prechauffage-11k", "prechauffage-16k", "reprise")


def comparer(actuel: dict, ref: dict, a) -> tuple[list[str], int]:
    """Lignes du rapport (en français) et nombre de régressions."""
    lignes, regressions = [], 0
    m, r = actuel["mesures"], ref["mesures"]
    lignes.append(f"{'étape':16s} {'mesure':10s} {'référence':>10s} {'maintenant':>10s}  verdict")
    somme = {"x": 0.0, "y": 0.0, "n": 0}
    for nom in ECRITURES:
        x, y = m.get(nom, {}), r.get(nom, {})
        if x.get("jetons_s") is None or y.get("jetons_s") is None:
            continue
        ecart = x["jetons_s"] / y["jetons_s"] - 1
        mauvais = ecart < -MARGE_ETAPE
        regressions += mauvais
        verdict = "RÉGRESSION" if mauvais else ("mieux" if ecart > MARGE_ETAPE else "ok")
        lignes.append(f"{nom:16s} {'jetons/s':10s} {y['jetons_s']:>10.2f} {x['jetons_s']:>10.2f}  {verdict} "
                      f"({100 * ecart:+.0f} %)")
        n = (x.get("reponse") or 0) + (y.get("reponse") or 0)
        somme["x"] += x["jetons_s"] * n
        somme["y"] += y["jetons_s"] * n
        somme["n"] += n
    if somme["n"]:
        ecart = somme["x"] / somme["y"] - 1
        mauvais = ecart < -a.marge_vitesse
        regressions += mauvais
        lignes.append(f"{'écritures':16s} {'moyenne':10s} {somme['y'] / somme['n']:>10.2f} {somme['x'] / somme['n']:>10.2f}  "
                      f"{'RÉGRESSION' if mauvais else 'mieux' if ecart > a.marge_vitesse else 'ok'} ({100 * ecart:+.0f} %)")
    for nom in LECTURES:
        x, y = m.get(nom, {}), r.get(nom, {})
        if x.get("lecture_s") is None or y.get("lecture_s") is None:
            continue
        haut = y["lecture_s"] * (1 + a.marge_lecture) + MARGE_LECTURE_S
        mauvais = x["lecture_s"] > haut
        regressions += mauvais
        mieux = x["lecture_s"] < y["lecture_s"] * (1 - a.marge_lecture) - MARGE_LECTURE_S
        lignes.append(f"{nom:16s} {'lecture s':10s} {y['lecture_s']:>10.1f} {x['lecture_s']:>10.1f}  "
                      f"{'RÉGRESSION' if mauvais else 'mieux' if mieux else 'ok'}")
    p_ref = (r.get("_mlx_avant_arret") or {}).get("pic")
    p = (m.get("_mlx_avant_arret") or {}).get("pic")
    if p_ref and p:
        mauvais = p > p_ref + MARGE_EMPREINTE / 2
        regressions += mauvais
        lignes.append(f"{'pic de MLX':16s} {'Gio':10s} {p_ref:>10.2f} {p:>10.2f}  {'RÉGRESSION' if mauvais else 'ok'}")
    e_ref, e = ref["resume"].get("empreinte_max_relevee_gio"), actuel["resume"].get("empreinte_max_relevee_gio")
    if e_ref and e:
        mauvais = e > e_ref + MARGE_EMPREINTE
        regressions += mauvais
        lignes.append(f"{'empreinte':16s} {'max Gio':10s} {e_ref:>10.2f} {e:>10.2f}  {'RÉGRESSION' if mauvais else 'ok'}")
    def texte(d: dict) -> tuple:
        return d.get("texte"), d.get("reflexion"), json.dumps([c.get("function") for c in d.get("appels") or []],
                                                              ensure_ascii=False)
    differents = [n for n in m if not n.startswith("_") and n in r and n not in ("arret",) and texte(m[n]) != texte(r[n])]
    if differents:
        lignes.append(f"textes différents de la référence (à vérifier : un changement des calculs ?) : "
                      f"{', '.join(differents)}")
    else:
        lignes.append("textes : tous identiques à la référence")
    return lignes, regressions


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modele", default=MODELE)
    p.add_argument("--memoire", default="econome", choices=("econome", "rapide", "auto"))
    p.add_argument("--port", type=int, default=18082)
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--moteur", default=str(ICI), help="dossier « moteur » du code à mesurer (défaut : celui-ci) : par "
                                                       "exemple un « git archive » d'une version précédente")
    p.add_argument("--etat-dir", help="dossier d'état du serveur (défaut : un dossier temporaire neuf, effacé à la fin)")
    p.add_argument("--reference", help="référence (défaut : mesures/banc-vitesse-<memoire>.json)")
    p.add_argument("--enregistrer", action="store_true", help="écrire la séance comme nouvelle référence")
    p.add_argument("--marge-vitesse", type=float, default=MARGE_VITESSE)
    p.add_argument("--marge-lecture", type=float, default=MARGE_LECTURE)
    p.add_argument("--ecriture", type=int, default=220, help="morceaux de réponse des écritures")
    p.add_argument("--code", type=int, default=600)
    p.add_argument("--edit", type=int, default=500)
    p.add_argument("--json", help="écrire aussi la séance dans ce fichier")
    a = p.parse_args()
    a.modele = str(Path(a.modele).expanduser())
    a.moteur = str(Path(a.moteur).expanduser())
    temporaire = a.etat_dir is None
    a.etat_dir = tempfile.mkdtemp(prefix="lumen-banc-") if temporaire else str(Path(a.etat_dir).expanduser())
    if Path(a.etat_dir).resolve() == (Path.home() / ".lumen").resolve():
        p.error("--etat-dir : jamais ~/.lumen")
    Path(a.etat_dir).mkdir(parents=True, exist_ok=True)
    reference = Path(a.reference) if a.reference else ICI / "mesures" / f"banc-vitesse-{a.memoire}.json"
    autre = MO._Gardien.autre_moteur(MO._Gardien(type("P", (), {"pid": -1})()))
    if autre:
        print(f"Un autre moteur tourne (« {autre} ») : banc annulé (jamais deux gros modèles en mémoire).")
        return 2
    print(f"Banc de vitesse : {Path(a.modele).name}, mémoire {a.memoire}, serveur sur {a.port}, état dans {a.etat_dir}",
          flush=True)
    t0 = time.time()
    s = Seance(a)
    erreur = ""
    try:
        s.jouer()
    except (RuntimeError, OSError) as e:
        erreur = str(e)
    finally:
        memoire = s.fermer()
        if temporaire:
            shutil.rmtree(a.etat_dir, ignore_errors=True)
    if erreur:
        print(f"Séance impossible : {erreur}")
        return 2
    if s.interrompue():
        print(f"Séance interrompue : {s.interrompue()}")
        return 2
    sortie = {"test": "banc-vitesse", "heure": datetime.now().isoformat(timespec="seconds"), "memoire": a.memoire,
              "modele": Path(a.modele).name, "duree_s": round(time.time() - t0), "mesures": s.mesures,
              "resume": memoire}
    pic = (s.mesures.get("_mlx_avant_arret") or {}).get("pic")
    print(f"Séance faite en {sortie['duree_s']} s ; empreinte max relevée {memoire.get('empreinte_max_relevee_gio')} "
          f"Gio, pic de MLX {pic} Gio, échange du système {memoire.get('echange_debut_mio')} → "
          f"{memoire.get('echange_max_mio')} Mio", flush=True)
    if a.json:
        Path(a.json).write_text(json.dumps(sortie, ensure_ascii=False, indent=1))
    if a.enregistrer:
        reference.write_text(json.dumps(sortie, ensure_ascii=False, indent=1))
        print(f"Référence enregistrée : {reference}")
        return 0
    if not reference.exists():
        print(f"Pas de référence ({reference}) : lancer d'abord avec --enregistrer.")
        return 0
    lignes, regressions = comparer(sortie, json.loads(reference.read_text()), a)
    print("\n".join(lignes))
    print(f"\n{regressions} régression(s) au-delà des marges (vitesse {100 * a.marge_vitesse:.0f} % en moyenne, "
          f"{100 * MARGE_ETAPE:.0f} % par écriture, lecture "
          f"{100 * a.marge_lecture:.0f} % + {MARGE_LECTURE_S} s)." if regressions else
          "\nAucune régression au-delà des marges.")
    return 1 if regressions else 0


if __name__ == "__main__":
    sys.exit(main())
