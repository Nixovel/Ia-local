# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Vérifie une architecture écrite contre l'interface F (lots A1 et suivants) contre les références d'Ollama (lot R0) :
rejoue le prompt EXACT rendu par Ollama (« prompt_rendu » de mesures/ollama-<modèle>-*.json), en mode déterministe (le
mot le plus probable), et compare chaque mot et sa log-probabilité aux 64 premiers relevés par /api/generate raw (le
fil exact des jetons). Après un mot différent, on continue sur le chemin de la référence, pour comparer mot à mot.

  nice -n 19 .venv/bin/python outils/verifier_r0.py --modele huihui_ai/qwen2.5-coder-abliterate:7b --backend ggml-cpu
  … --reference mesures/ollama-mon-ia_latest-20261126-205428.json mesures/ollama-WhiteRabbitNeo_…json
                (même fichier GGUF : chargé une seule fois ; sinon un modèle après l'autre, jamais deux ensemble)
  … --tests court histoire code --mots 32 --kv q8_0
  … --brut      en plus : les sorties brutes des cas d'outils (mesures/ollama-brut-<famille>.json), mot à mot
  … --vitesse   en plus : lecture du prompt « long » (≈ 2 300 jetons) et génération de 64 mots, comparées à Ollama
                sur la même puce (configs « cpu » ou « gpu » de R0 ; critère A1 : au moins 0,9 fois)
  … --image     en plus : le test d'image de R0 (mesures/r0-image-test.png, lot V1) avec le projecteur du modèle
                (« projecteur » de la référence, ou --mmproj) : lecture du texte (« LUMEN 2026 », à rendre EXACTEMENT)
                et description, en mode déterministe, sur le prompt rendu par Ollama ; --tests sans valeur : l'image seule
  … --lister    les références R0 et leur fichier GGUF

Critère (« justesse commune », docs/multiplateforme.md § 11), sur 3 questions × 32 mots :
  - au moins 90/96 mots identiques ;
  - chaque écart est une quasi-égalité : chez la référence, moins de 0,3 de log-probabilité entre son mot et le nôtre ;
  - écart moyen de log-probabilité (mots identiques) inférieur à 0,05.
Le résultat est écrit dans mesures/verif-r0-<modèle>-<backend>-<date>.json (sauf --sans-fichier).

Garde-fous : jamais la puce graphique sans --puce (créneau du coordinateur, docs/multiplateforme.md § 11) ; jamais un
vrai modèle sur la référence numpy (un 7B y demanderait plus de 50 Go : poids décodés en float32). Ollama n'est pas
appelé : seuls ses fichiers de mesures sont lus.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ICI = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ICI))

from lumen_moteur import architectures, calcul  # noqa: E402
from lumen_moteur.gguf import ouvrir  # noqa: E402
from lumen_moteur.tokeniseur import Tokeniseur  # noqa: E402

MESURES = ICI / "mesures"
TESTS = ("court", "histoire", "code")
MOTS = 32
SEUIL_MOTS = 90 / 96           # proportion de mots identiques exigée
SEUIL_QUASI = 0.3              # écart de log-probabilité, chez la référence, d'une quasi-égalité
SEUIL_ECART = 0.05             # écart moyen de log-probabilité sur les mots identiques
NUMPY_MAX_OCTETS = 2_000_000_000   # au-delà, la référence numpy est refusée (poids décodés en float32)


# ---------------------------------------------------------------------------------------------------------------
# Références

def references() -> list[Path]:
    """Les fichiers R0 des modèles (pas les sorties brutes ni les jetons), du plus ancien au plus récent."""
    return sorted(p for p in MESURES.glob("ollama-*.json") if not p.name.startswith("ollama-brut-"))


def trouver(nom: str) -> Path:
    """Un chemin de fichier R0, ou le plus récent pour un nom de modèle d'Ollama (« mon-ia:latest »…)."""
    p = Path(nom).expanduser()
    if p.exists():
        return p
    trouves = []
    for r in references():
        try:
            if json.loads(r.read_text(encoding="utf-8")).get("modele") in (nom, f"{nom}:latest"):
                trouves.append(r)
        except (OSError, ValueError):
            continue
    if not trouves:
        raise SystemExit(f"aucune référence R0 pour « {nom} » dans {MESURES} (voir --lister)")
    return trouves[-1]


def fichier_gguf(ref: dict) -> Path:
    """Le GGUF qu'Ollama a chargé pour cette référence (ligne du llama-server relevée par R0)."""
    for config in ref.get("configs", {}).values():
        chemin = ((config.get("chargement") or {}).get("fichiers") or {}).get("modele")
        if chemin:
            return Path(chemin)
    raise SystemExit(f"{ref.get('nom')} : chemin du modèle absent de la référence (configs.*.chargement.fichiers)")


# ---------------------------------------------------------------------------------------------------------------
# Rejeu

def log_softmax(z) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64).reshape(-1)
    m = z.max()
    return z - m - math.log(np.exp(z - m).sum())


class Vocabulaire:
    """Octets ↔ identifiants du tokeniseur, pour retrouver le jeton exact de la référence (ses « octets »)."""

    def __init__(self, tok, taille: int):
        self.tok = tok
        self.par_octets: dict[bytes, int] = {}
        # Jetons de repli octet par octet (« <0x2C> » d'un SentencePiece : Phi-3, Gemma) : pris seulement si aucun
        # jeton ordinaire n'a ces octets. Ils viennent AVANT les jetons ordinaires dans ces vocabulaires (« <0x2C> »
        # id 47, « , » id 29892 chez Phi-3.5) : le premier venu faisait suivre à verifier_r0 un chemin que la
        # référence n'a pas pris (lot A7).
        jetons = getattr(tok, "jetons", None) or []
        replis: dict[bytes, int] = {}
        for i in range(taille):
            try:
                b = tok.octets([i])
            except (IndexError, KeyError):
                continue
            if not b:
                continue
            j = jetons[i] if i < len(jetons) else ""
            if isinstance(j, str) and len(j) == 6 and j.startswith("<0x") and j.endswith(">"):
                replis.setdefault(b, i)
            else:
                self.par_octets.setdefault(b, i)            # le premier gagne (jetons ordinaires avant les doublons)
        for b, i in replis.items():
            self.par_octets.setdefault(b, i)

    def id(self, octets: bytes) -> int | None:
        return self.par_octets.get(bytes(octets))


def ids_du_prompt(tok, texte: str, attendus: int | None) -> tuple[list[int], str]:
    """Jetons du prompt rendu, avec ou sans les jetons ajoutés par llama.cpp (BOS de Llama 3) : on prend la variante
    qui a le nombre de jetons compté par Ollama (prompt_eval_count). Rend (ids, note)."""
    avec, sans = tok.encoder_prompt(texte), tok.encoder(texte)
    if attendus is None or len(avec) == attendus:
        return avec, ""
    if len(sans) == attendus:
        return sans, "sans les jetons ajoutés (le prompt rendu les contient déjà)"
    return avec, f"ATTENTION : {len(avec)} jetons ici, {attendus} chez Ollama (tokeniseur, lot T1)"


def rejouer(arch, tok, vocab: Vocabulaire, prompt_ids: list[int], attendus: list[dict], mots: int) -> dict:
    """Lit le prompt, puis compare `mots` mots à la référence (liste {jeton, logprob, octets, top}) en suivant son
    chemin. Rend le détail : mots identiques, écarts, quasi-égalités, temps."""
    etat = arch.etat_neuf()
    t0 = time.perf_counter()
    logits = arch.avancer(prompt_ids, etat)
    t_prompt = time.perf_counter() - t0
    lignes, nos, ecarts = [], [], []
    t1 = time.perf_counter()
    n = min(mots, len(attendus))
    for i in range(n):
        lp = log_softmax(np.asarray(logits)[-1])
        choisi = int(np.argmax(lp))
        att = attendus[i]
        ref_id = vocab.id(bytes(att["octets"])) if att.get("octets") is not None else None
        notre_texte = tok.decoder([choisi])
        identique = (tok.octets([choisi]) == bytes(att["octets"])) if att.get("octets") is not None \
            else notre_texte == att["jeton"]
        ligne = {"i": i, "nous": notre_texte, "nous_logprob": round(float(lp[choisi]), 5), "ref": att["jeton"],
                 "ref_logprob": att["logprob"], "identique": identique}
        if identique:
            if att.get("logprob") is not None:          # None : jeton retenu par llama-server (reference_llamacpp.py)
                ecarts.append(abs(float(lp[choisi]) - att["logprob"]))
        else:
            top_ref = {t: v for t, v in att.get("top") or []}
            if notre_texte in top_ref:
                ligne["ecart_ref"] = round(att["logprob"] - top_ref[notre_texte], 5)
                ligne["quasi_egalite"] = ligne["ecart_ref"] < SEUIL_QUASI
            else:
                ligne["ecart_ref"] = None                      # notre mot n'est pas dans le top de la référence
                ligne["quasi_egalite"] = False
            if ref_id is not None:
                ligne["ecart_nous"] = round(float(lp[choisi] - lp[ref_id]), 5)
            ligne["notre_top"] = [(tok.decoder([int(j)]), round(float(lp[j]), 3)) for j in np.argsort(-lp)[:3]]
            ligne["top_ref"] = [(t, round(v, 3)) for t, v in (att.get("top") or [])[:3]]
        lignes.append(ligne)
        nos.append(choisi)
        if i + 1 == n:
            break
        suivant = choisi if identique or ref_id is None else ref_id       # on suit le chemin de la référence
        logits = arch.avancer([suivant], etat)
    dt = time.perf_counter() - t1
    return {"jetons_prompt": len(prompt_ids), "mots": len(lignes), "identiques": sum(l["identique"] for l in lignes),
            "ecart_moyen": float(np.mean(ecarts)) if ecarts else None,
            "ecarts": [l for l in lignes if not l["identique"]], "texte": tok.decoder(nos),
            "prompt_s": round(t_prompt, 3), "jetons_par_s": round(max(len(lignes) - 1, 0) / dt, 2) if dt > 0 else None,
            "lignes": lignes}


def rejouer_brut(arch, tok, vocab: Vocabulaire, cas: dict, mots: int) -> dict:
    """Un cas de mesures/ollama-brut-<famille>.json : prompt exact, puis les jetons bruts (texte seul, sans
    log-probabilités), comparés un à un en suivant le chemin de la référence."""
    attendus = cas.get("brut_jetons") or []
    prompt_ids, note = ids_du_prompt(tok, cas["prompt"], (cas.get("generate") or {}).get("prompt_eval_count"))
    etat = arch.etat_neuf()
    logits = arch.avancer(prompt_ids, etat)
    pareil, nos, premier_ecart = 0, [], None
    for i, texte in enumerate(attendus[:mots]):
        choisi = int(np.argmax(np.asarray(logits)[-1]))
        nos.append(choisi)
        if tok.decoder([choisi]) == texte:
            pareil += 1
            suivant = choisi
        else:
            premier_ecart = i if premier_ecart is None else premier_ecart
            suivant = vocab.id(texte.encode("utf-8"))
            if suivant is None:                                # jeton coupé au milieu d'un caractère : on s'arrête
                break
        if i + 1 < min(mots, len(attendus)):
            logits = arch.avancer([suivant], etat)
    return {"id": cas["id"], "mots": len(nos), "identiques": pareil, "premier_ecart": premier_ecart,
            "texte": tok.decoder(nos), "ref": "".join(attendus[: len(nos)]), "note": note}


def vitesse(arch, tok, ref: dict, config: str, mots: int = 64) -> dict | None:
    """Vitesses comparables à R0 : lecture du prompt « long » (≈ 2 300 jetons, d'un coup comme Ollama), puis `mots`
    mots en mode déterministe ; comparées à ref["configs"][config]["resume"] (« cpu » : Ollama num_gpu 0)."""
    t = next((t for t in ref.get("tests", []) if t["id"] == "long" and t.get("prompt_rendu")), None)
    if t is None:
        return None
    ids, _ = ids_du_prompt(tok, t["prompt_rendu"], t.get("jetons_prompt"))
    etat = arch.etat_neuf()
    t0 = time.perf_counter()
    logits = np.asarray(arch.avancer(ids, etat))
    lecture = len(ids) / (time.perf_counter() - t0)
    t1 = time.perf_counter()
    for _ in range(mots):
        logits = np.asarray(arch.avancer([int(np.argmax(logits[-1]))], etat))
    generation = mots / (time.perf_counter() - t1)
    r = {"config": config, "lecture_jetons": len(ids), "lecture_par_s": round(lecture, 2),
         "generation_jetons": mots, "generation_par_s": round(generation, 2)}
    ollama = ((ref.get("configs") or {}).get(config) or {}).get("resume")
    if ollama:
        r["ollama"] = {k: ollama.get(k) for k in ("lecture_par_s", "generation_par_s")}
        r["rapports"] = {k: round(r[k] / ollama[k], 3) for k in ("lecture_par_s", "generation_par_s") if ollama.get(k)}
        r["au_moins_0_9"] = all(v >= 0.9 for v in r["rapports"].values())
    return r


MEDIA_OLLAMA = re.compile(r"<__ollama_media_[0-9a-f]+__>")


def verifier_image(arch, tok, ref: dict, F, mmproj: Path | None = None) -> dict | None:
    """Test d'image de R0 (lot V1) : l'image encodée par notre projecteur à la place du marqueur d'Ollama dans le
    prompt rendu, puis réponse déterministe (mot le plus probable) jusqu'à <|im_end|> ou num_predict. La lecture doit
    rendre exactement le texte d'Ollama ; la description est donnée à côté de la sienne."""
    import hashlib

    from lumen_moteur.vision import qwen35 as vision

    infos = ref.get("image")
    rendus = ref.get("prompts_rendus") or {}
    if not infos or "image_lecture" not in rendus:
        return None
    chemin_image = ICI / infos["fichier"]
    if hashlib.sha256(chemin_image.read_bytes()).hexdigest() != infos.get("sha256"):
        raise SystemExit(f"{chemin_image} n'est plus l'image de R0 (SHA-256 différent)")
    chemin = Path(mmproj).expanduser() if mmproj else Path(ref.get("projecteur") or "")
    if not chemin.is_file():
        raise SystemExit(f"projecteur introuvable ({chemin}) : donner --mmproj")
    t0 = time.perf_counter()
    projecteur = vision.ouvrir(chemin, F)
    projecteur.brancher(arch)
    charge_s = time.perf_counter() - t0
    image = projecteur.encoder(chemin_image)
    print(f"image : {image.origine[1]} × {image.origine[0]} → {image.taille[1]} × {image.taille[0]} pixels, "
          f"{image.details['pieces']} pièces, {image.jetons} jetons, encodée en {image.duree_s:.2f} s "
          f"(projecteur chargé en {charge_s:.1f} s)")
    _, pad, _ = vision.jetons_vision({"tokenizer.ggml.tokens": tok.jetons})
    arrets = {tok.ids[j] for j in ("<|im_end|>", "<|endoftext|>") if j in tok.ids}
    sortie = {"projecteur": str(chemin), "jetons_image": image.jetons, "taille": image.taille,
              "encodage_s": image.duree_s, "details": image.details, "cas": {}}
    for cle in ("lecture", "description"):
        attendu = infos.get(cle) or {}
        texte = MEDIA_OLLAMA.sub("<|vision_start|><|image_pad|><|vision_end|>", rendus[f"image_{cle}"])
        ids, images = vision.deplier(tok.encoder_prompt(texte), [image], pad)
        etat = arch.etat_neuf()
        t1 = time.perf_counter()
        logits = arch.avancer(ids, etat, images)
        prompt_s = time.perf_counter() - t1
        nos, t2 = [], time.perf_counter()
        for _ in range(int(attendu.get("num_predict") or 64)):
            choisi = int(np.argmax(np.asarray(logits)[-1]))
            if choisi in arrets:
                break
            nos.append(choisi)
            logits = arch.avancer([choisi], etat)
        gen_s = time.perf_counter() - t2
        notre = tok.decoder(nos).strip()
        ollama = (attendu.get("texte") or "").strip()
        r = {"jetons_prompt": len(ids), "jetons_prompt_ollama": attendu.get("jetons_prompt"), "texte": notre,
             "ollama": ollama, "identique": notre == ollama, "prompt_s": round(prompt_s, 2),
             "jetons_par_s": round(len(nos) / gen_s, 2) if gen_s > 0 and nos else None}
        sortie["cas"][cle] = r
        print(f"image {cle:11s} prompt {len(ids)} jetons (Ollama {attendu.get('jetons_prompt')}) lu en "
              f"{prompt_s:.1f} s | {'IDENTIQUE' if r['identique'] else 'différent'} | {r['jetons_par_s']} jetons/s\n"
              f"   nous   : {notre!r}\n   Ollama : {ollama!r}")
    sortie["texte_exact"] = sortie["cas"]["lecture"]["texte"] == infos.get("texte_attendu")
    print(f"BILAN image : lecture {'EXACTE' if sortie['texte_exact'] else 'PAS EXACTE'} "
          f"({sortie['cas']['lecture']['texte']!r}, attendu {infos.get('texte_attendu')!r})")
    projecteur.fermer()
    arch.vision = False
    return sortie


# ---------------------------------------------------------------------------------------------------------------
# Verdict

def verdict(resultats: list[dict]) -> dict:
    mots = sum(r["mots"] for r in resultats)
    identiques = sum(r["identiques"] for r in resultats)
    ecarts = [l for r in resultats for l in r["ecarts"]]
    moyennes = [r["ecart_moyen"] for r in resultats if r["ecart_moyen"] is not None]
    poids = [r["identiques"] for r in resultats if r["ecart_moyen"] is not None]
    ecart_moyen = float(np.average(moyennes, weights=poids)) if moyennes and sum(poids) else None
    quasi = all(l.get("quasi_egalite") for l in ecarts)
    juste = (mots > 0 and identiques >= math.ceil(SEUIL_MOTS * mots) and quasi
             and (ecart_moyen is None or ecart_moyen < SEUIL_ECART))
    return {"mots": mots, "identiques": identiques, "ecarts_quasi_egalites": quasi, "ecart_moyen": ecart_moyen,
            "juste": juste}


def _court(nom: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", nom).strip("_")


# ---------------------------------------------------------------------------------------------------------------

def _garde_fous(backend: str, puce: bool, gguf_chemin: Path) -> None:
    b = calcul.BACKENDS.get(backend)
    if b is None:
        raise SystemExit(f"backend « {backend} » inconnu (connus : {', '.join(calcul.connus())})")
    if b.puce == "gpu" and not puce:
        raise SystemExit(f"{backend} calcule sur la puce graphique : seulement dans un créneau du coordinateur, avec "
                         f"--puce (docs/multiplateforme.md § 11)")
    taille = sum(p.stat().st_size for p in [gguf_chemin] if p.exists())
    if backend == "numpy" and taille > NUMPY_MAX_OCTETS:
        raise SystemExit(f"{gguf_chemin.name} ({taille / 1e9:.1f} Go) : jamais un vrai modèle sur la référence numpy "
                         f"(plus de 50 Go pour un 7B) ; prendre ggml-cpu ou mlx-cpu")


def main(arguments=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--reference", nargs="*", default=[], help="fichiers R0 (mesures/ollama-<modèle>-*.json)")
    p.add_argument("--modele", nargs="*", default=[], help="noms Ollama : la référence R0 la plus récente de chacun")
    p.add_argument("--backend", default="ggml-cpu", help="valeur de LUMEN_CALCUL (défaut : ggml-cpu)")
    p.add_argument("--puce", action="store_true", help="autoriser un backend sur la puce graphique (créneau)")
    p.add_argument("--tests", nargs="*", default=list(TESTS))
    p.add_argument("--mots", type=int, default=MOTS)
    p.add_argument("--kv", default=None, help="type du cache KV (f16, f32, q8_0) ; défaut : celui d'Ollama dans R0")
    p.add_argument("--brut", action="store_true", help="comparer aussi les sorties brutes des cas d'outils")
    p.add_argument("--mots-brut", type=int, default=48)
    p.add_argument("--vitesse", action="store_true", help="mesurer lecture (prompt « long ») et génération, comparées "
                                                         "à Ollama sur la même puce (configs cpu ou gpu de R0)")
    p.add_argument("--seulement-vitesse", action="store_true", help="--vitesse sans la comparaison des mots")
    p.add_argument("--image", action="store_true", help="test d'image de R0 avec le projecteur du modèle (lot V1)")
    p.add_argument("--mmproj", help="projecteur à la place de celui de la référence")
    p.add_argument("--gguf", help="fichier GGUF à la place de celui de la référence (miniature, autre copie)")
    p.add_argument("--sans-fichier", action="store_true", help="ne pas écrire mesures/verif-r0-*.json")
    p.add_argument("--lister", action="store_true")
    a = p.parse_args(arguments)

    if a.lister:
        for r in references():
            d = json.loads(r.read_text(encoding="utf-8"))
            try:
                g = fichier_gguf(d)
            except SystemExit:
                g = "?"
            print(f"{r.name}\n   {d.get('modele')} · {d.get('architecture')} · {d.get('quantification')} · {g}")
        return 0
    chemins = [trouver(r) for r in a.reference] + [trouver(m) for m in a.modele]
    if not chemins:
        p.error("donner --reference ou --modele (ou --lister)")

    charge: tuple[tuple, object, object, Vocabulaire] | None = None
    code = 0
    for chemin in chemins:
        ref = json.loads(chemin.read_text(encoding="utf-8"))
        gguf_chemin = Path(a.gguf).expanduser() if a.gguf else fichier_gguf(ref)
        _garde_fous(a.backend, a.puce, gguf_chemin)
        kv = a.kv or str((ref.get("reglages") or {}).get("OLLAMA_KV_CACHE_TYPE") or "f16").lower()
        if charge is None or charge[0] != (gguf_chemin, kv):
            if charge is not None:                                 # un seul vrai modèle chargé à la fois
                charge[1].fermer()
                charge = None
                gc.collect()
            try:
                F = calcul.charger(a.backend)
            except calcul.CalculIndisponible as e:
                print(f"backend {a.backend} indisponible : {e}", file=sys.stderr)
                return 3
            g = ouvrir(gguf_chemin)
            t0 = time.perf_counter()
            arch = architectures.ouvrir(g, F, architectures.Plan(contexte=8192, type_kv=kv))
            print(f"{gguf_chemin.name} chargé en {time.perf_counter() - t0:.1f} s ({a.backend}, cache KV {kv})")
            tok = Tokeniseur(g.meta)
            charge = ((gguf_chemin, kv), arch, tok, Vocabulaire(tok, len(tok.jetons)))
        _, arch, tok, vocab = charge
        print(f"référence : {chemin.name} ({ref.get('modele')})")

        tests = {t["id"]: t for t in ref.get("tests", [])}
        resultats = []
        for nom in ([] if a.seulement_vitesse else a.tests):
            t = tests.get(nom)
            if t is None or not t.get("prompt_rendu") or not t.get("logprobs"):
                print(f"   {nom} : absent de la référence (ou sans prompt rendu ni log-probabilités)")
                continue
            ids, note = ids_du_prompt(tok, t["prompt_rendu"], t.get("jetons_prompt"))
            r = rejouer(arch, tok, vocab, ids, t["logprobs"], a.mots)
            r["id"], r["note"] = nom, note
            resultats.append(r)
            moyen = f"{r['ecart_moyen']:.4f}" if r["ecart_moyen"] is not None else "—"
            print(f"{nom:9s} prompt {r['jetons_prompt']} jetons lu en {r['prompt_s']:.1f} s | {r['identiques']}/"
                  f"{r['mots']} mots identiques | écart moyen de log-probabilité {moyen} | {r['jetons_par_s']} jetons/s"
                  + (f" | {note}" if note else ""))
            for e in r["ecarts"]:
                quasi = "quasi-égalité" if e["quasi_egalite"] else "VRAI ÉCART"
                lp_ref = "—" if e["ref_logprob"] is None else f"{e['ref_logprob']:.3f}"
                print(f"   mot {e['i']} : nous {e['nous']!r} ({e['nous_logprob']:.3f}) | Ollama {e['ref']!r} "
                      f"({lp_ref}) | écart chez Ollama {e['ecart_ref']} → {quasi} | notre top "
                      f"{e['notre_top']} | top Ollama {e['top_ref']}")
            print(f"   nous   : {r['texte']!r}")
            print(f"   Ollama : {t['texte'][: len(r['texte']) + 10]!r}")
        v = verdict(resultats)
        if resultats:
            moyen = f"{v['ecart_moyen']:.4f}" if v["ecart_moyen"] is not None else "—"
            print(f"BILAN {ref.get('modele')} ({a.backend}, cache KV {kv}) : {v['identiques']}/{v['mots']} mots "
                  f"identiques, écarts {'tous quasi-égaux' if v['ecarts_quasi_egalites'] else 'PAS tous quasi-égaux'}"
                  f", écart moyen {moyen} → {'JUSTE' if v['juste'] else 'PAS JUSTE'}")
            code = code or (0 if v["juste"] else 1)

        vit = None
        if a.vitesse or a.seulement_vitesse:
            config = "cpu" if calcul.BACKENDS[a.backend].puce == "cpu" else "gpu"
            vit = vitesse(arch, tok, ref, config)
            if vit is None:
                print("   vitesse : pas de test « long » dans la référence")
            else:
                ol = vit.get("ollama")
                comp = ((f" | Ollama ({config}) : lecture {ol['lecture_par_s']}, génération {ol['generation_par_s']} "
                         f"→ rapports {vit['rapports']}" + (" (au moins 0,9)" if vit["au_moins_0_9"] else
                                                             " (MOINS de 0,9)"))
                        if ol else f" | pas de mesure Ollama « {config} » dans R0")
                print(f"VITESSE lecture {vit['lecture_par_s']} jetons/s ({vit['lecture_jetons']} jetons), génération "
                      f"{vit['generation_par_s']} jetons/s{comp}")

        bruts = []
        if a.brut:
            fichier_brut = MESURES / f"ollama-brut-{ref.get('famille')}.json"
            if fichier_brut.exists():
                brut = json.loads(fichier_brut.read_text(encoding="utf-8"))
                if brut.get("modele") != ref.get("modele"):
                    print(f"   (sorties brutes relevées sur {brut.get('modele')}, pas sur ce modèle : ignorées)")
                else:
                    for cas in brut.get("cas", []):
                        rb = rejouer_brut(arch, tok, vocab, cas, a.mots_brut)
                        bruts.append(rb)
                        print(f"   brut {rb['id']:12s} {rb['identiques']}/{rb['mots']} jetons identiques"
                              + (f" (premier écart au jeton {rb['premier_ecart']})" if rb["premier_ecart"] is not None
                                 else "") + f" | nous : {rb['texte'][:90]!r}")

        image = None
        if a.image:
            image = verifier_image(arch, tok, ref, calcul.charger(a.backend), Path(a.mmproj) if a.mmproj else None)
            if image is None:
                print("   image : pas de test d'image dans la référence")
            else:
                code = code or (0 if image["texte_exact"] else 1)

        if not a.sans_fichier:
            sortie = MESURES / (f"verif-r0-{_court(ref.get('modele', chemin.stem))}-{a.backend}-"
                                f"{datetime.now():%Y%m%d-%H%M%S}.json")
            sortie.write_text(json.dumps({"reference": chemin.name, "modele": ref.get("modele"), "gguf": str(gguf_chemin),
                                          "backend": a.backend, "type_kv": kv, "date": datetime.now().isoformat(
                                              timespec="seconds"), "verdict": v, "tests": resultats, "bruts": bruts,
                                          "vitesse": vit, **({"image": image} if a.image else {})},
                                         ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"   écrit : {sortie.relative_to(ICI)}")
    if charge is not None:
        charge[1].fermer()
    return code


if __name__ == "__main__":
    sys.exit(main())
