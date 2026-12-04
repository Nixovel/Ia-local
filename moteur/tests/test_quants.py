# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""Vérifie les décodeurs (bit à bit identiques à ceux de Strata) et le passage sans perte au format affine de MLX."""
import collections
import sys
import unittest
from pathlib import Path

try:
    import mlx.core as mx
except ImportError:                     # Linux, Windows : MLX n'existe que sur Mac
    raise unittest.SkipTest("MLX absent : tests du calcul sur la puce Apple") from None
import numpy as np

from lumen_moteur.gguf import TYPES, ouvrir
from lumen_moteur.quants import decoder, vers_affine
from test_gguf import MODELE

OUTILS_STRATA = Path("~/.local/share/strata/terminal/0.1.69/tools").expanduser()


def _echantillons(m, types, par_type=4):
    groupes = collections.defaultdict(list)
    for t in m.tenseurs.values():
        if t.nom_type in types:
            groupes[t.nom_type].append(t)
    for ts in groupes.values():
        yield from ts[:: max(1, len(ts) // par_type)][:par_type]


@unittest.skipUnless(MODELE.exists(), "modèle absent de cette machine")
class TestQuants(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = ouvrir(MODELE)

    @classmethod
    def tearDownClass(cls):
        cls.m.fermer()

    @unittest.skipUnless((OUTILS_STRATA / "strata_quants.py").exists(), "décodeur de Strata absent")
    def test_identique_a_strata(self):
        sys.path.insert(0, str(OUTILS_STRATA))
        import strata_quants as S

        for t in _echantillons(self.m, {"F32", "F16", "BF16", "Q8_0", "Q2_0", "IQ4_NL", "IQ4_XS", "Q3_K", "Q4_K", "Q5_K", "Q6_K"}):
            _, _, ob = TYPES[t.type]
            brut = bytes(self.m.octets(t.nom)[: min(t.nb_octets, 1 << 20) // ob * ob])
            a = decoder(t.nom_type, brut)
            b = np.asarray(S.dequantize(np.frombuffer(brut, np.uint8).copy(), t.nom_type), np.float32).reshape(-1)
            self.assertTrue(np.array_equal(a.view(np.uint32), b.view(np.uint32)), t.nom)

    def test_affine_mlx_sans_perte(self):
        for t in _echantillons(self.m, {"Q2_0", "Q8_0", "Q3_K", "Q4_K", "Q5_K"}):
            if len(t.dims) != 2:
                continue
            colonnes, lignes = t.dims
            lignes = min(lignes, 1024)
            octets = self.m.octets(t.nom)[: lignes * (t.nb_octets // t.dims[1])]
            ref = decoder(t.nom_type, octets).reshape(lignes, colonnes)
            codes, ech, biais, bits, groupe = vers_affine(t.nom_type, octets, lignes, colonnes)
            W = np.array(mx.dequantize(codes, ech, biais, group_size=groupe, bits=bits).astype(mx.float32))
            self.assertTrue(np.array_equal(W, ref), f"{t.nom} ({t.nom_type} → {bits} bits, groupe {groupe})")


if __name__ == "__main__":
    unittest.main()
