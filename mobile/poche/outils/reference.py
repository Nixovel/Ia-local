# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Référence du moteur de poche : le moteur du Mac (moteur/lumen_moteur), calcul ggml sur le processeur, sert d'oracle.

  python reference.py MODELE.gguf DOSSIER
    écrit dans DOSSIER : prompt.txt (identifiants du prompt), reference.json (production gloutonne : identifiants et
    texte), bpe.tsv (morceaux pré-découpés et leurs identifiants, pour poche-essai --bpe)

À lancer avec le Python du moteur : moteur/.venv/bin/python, LUMEN_CALCUL=ggml-cpu.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "moteur"))

from lumen_moteur import calcul, gguf  # noqa: E402
from lumen_moteur.architectures import Plan, ouvrir  # noqa: E402
from lumen_moteur.tokeniseur import Tokeniseur  # noqa: E402
from lumen_moteur.tokeniseurs.commun import decouper, partitionner  # noqa: E402

TEXTES = [
    "Bonjour ! Quelle est la capitale de l'Australie ? Réponds en une phrase.",
    "Paul a 3 boîtes de 12 œufs. Il en casse 5 puis en donne 10 à sa voisine.",
    "L'été 2026 : 35,5 °C à Lyon — «canicule» ; voir https://exemple.fr/météo?ville=Lyon&j=2.",
    "def calcul(x):\n    return x ** 2  # carré\n\n\n\tfin\r\n",
    "Ça, c'est déjà ŒUVRE naïve : 你好, мир, こんにちは 🙂👍🏽 — 1234567890",
    "<tool_call>\n<function=meteo>\n<parameter=ville>\nLyon\n</parameter>\n</function>\n</tool_call>",
    "   espaces   multiples   \n\n\n   et fin   ",
]


def main(chemin: str, dossier: str) -> None:
    os.makedirs(dossier, exist_ok=True)
    g = gguf.ouvrir(chemin)
    tok = Tokeniseur(g.meta)
    gemma4 = g.meta.get("general.architecture") == "gemma4"
    # 1. BPE des morceaux, tels que le tokeniseur du Mac les découpe (gemma4 : espaces écrits « ▁ », pas d'octets)
    with open(os.path.join(dossier, "bpe.tsv"), "w") as f:
        for texte in TEXTES:
            for morceau in partitionner(texte, tok._a_isoler, True):
                if isinstance(morceau, int):
                    continue
                if gemma4:
                    morceau = morceau.replace(" ", "\u2581")
                for mot in decouper(morceau, tok._motifs):
                    ids = (tok._bpe(mot) if gemma4 else
                           tok._bpe(mot.encode("utf-8").decode("latin-1").translate(tok._latin1_vers_car)))
                    f.write(mot.encode("utf-8").hex() + "\t" + ",".join(map(str, ids)) + "\n")
    # 2. Production gloutonne de 40 jetons (le prompt encodé comme serveur.py : le gabarit écrit lui-même <bos>)
    if gemma4:
        prompt = ("<bos><|turn>system\nTu es Lumen, un assistant. Réponds en français.<turn|>\n"
                  "<|turn>user\nQuelle est la capitale de l'Australie ? Explique en deux phrases.<turn|>\n"
                  "<|turn>model\n<|channel>thought\n<channel|>")
    else:
        prompt = ("<|im_start|>system\nTu es Lumen, un assistant. Réponds en français.<|im_end|>\n"
                  "<|im_start|>user\nQuelle est la capitale de l'Australie ? Explique en deux phrases.<|im_end|>\n"
                  "<|im_start|>assistant\n<think>\n\n</think>\n\n")
    ids = tok.encoder(prompt)
    with open(os.path.join(dossier, "prompt.txt"), "w") as f:
        f.write(",".join(map(str, ids)))
    F = calcul.charger()
    arch = ouvrir(g, F, Plan(contexte=4096))
    etat = arch.etat_neuf()
    logits = arch.avancer(ids, etat)
    sortie = []
    for _ in range(40):
        i = int(logits[-1].argmax() if logits.ndim == 2 else logits.argmax())
        sortie.append(i)
        logits = arch.avancer([i], etat)
    with open(os.path.join(dossier, "reference.json"), "w") as f:
        json.dump({"backend": F.nom, "prompt": len(ids), "ids": sortie, "texte": tok.decoder(sortie)}, f,
                  ensure_ascii=False)
    print(json.dumps({"backend": F.nom, "prompt": len(ids), "texte": tok.decoder(sortie)}, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
