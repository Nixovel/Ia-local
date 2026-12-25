# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Fiche sans poids d'un modèle servi par le moteur rapide seul (lumen_moteur/rapide.py).

  python outils/fiche_rapide.py MODELE-00001-of-0000N.gguf [SORTIE.gguf]

Écrit un GGUF de quelques Mo : tout l'en-tête du modèle (nom, contexte, gabarit, tokeniseur), aucun tenseur, et la clé
« lumen.rapide_seul ». Rangé à côté du paquet .basalt, il suffit à Lumen : même nom, mêmes réglages, mêmes
conversations. Les gros fichiers GGUF peuvent alors partir ; on y perd le secours du moteur habituel (et le modèle ne
tourne plus que sur une carte NVIDIA). Cet outil n'efface rien.
"""
import re
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lumen_moteur.gguf import _Lecteur                                    # noqa: E402
from lumen_moteur.rapide import CLE_SANS_POIDS                             # noqa: E402

BOOLEEN = 7                                                                # type d'une valeur booléenne (GGUF v3)


def ecrire(source: Path, sortie: Path) -> Path:
    with open(source, "rb") as f:
        lec = _Lecteur(f, leger=True)
        if f.read(4) != b"GGUF" or lec.lire("<I", 4) != 3:
            raise ValueError(f"{source.name} n'est pas un GGUF version 3")
        lec.lire("<Q", 8)                                                  # nombre de tenseurs : aucun dans la fiche
        gardes = []
        for _ in range(lec.lire("<Q", 8)):
            debut = f.tell()
            cle = lec.chaine()
            lec.valeur(lec.lire("<I", 4))
            if not cle.startswith("split.") and cle != CLE_SANS_POIDS:     # la fiche tient en un seul fichier
                gardes.append((debut, f.tell()))
        cle = CLE_SANS_POIDS.encode()
        with open(sortie, "xb") as s:                                      # « x » : jamais par-dessus un fichier
            s.write(b"GGUF" + struct.pack("<IQQ", 3, 0, len(gardes) + 1))
            for a, b in gardes:                                            # recopiés tels quels, octet pour octet
                f.seek(a)
                s.write(f.read(b - a))
            s.write(struct.pack("<Q", len(cle)) + cle + struct.pack("<IB", BOOLEEN, 1))
    return sortie


def main() -> None:
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    source = Path(sys.argv[1])
    nom = re.sub(r"-\d{5}-of-\d{5}(?=\.gguf$)", "", source.name)
    sortie = Path(sys.argv[2]) if len(sys.argv) == 3 else source.with_name(nom)
    ecrire(source, sortie)
    print(f"{sortie} : {sortie.stat().st_size / 2**20:.1f} Mio")


if __name__ == "__main__":
    main()
