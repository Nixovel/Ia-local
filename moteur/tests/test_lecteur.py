# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""Vérifie le lecteur disque multiplateforme (lumen_moteur/es/lecteur.py, lot S2), sans MLX ni puce graphique.

Un fichier temporaire de quelques centaines de Mo (LUMEN_TEST_LECTEUR_MIO, 256 par défaut ; dossier :
LUMEN_TEST_LECTEUR_DOSSIER, sinon le dossier temporaire), rempli d'octets pseudo-aléatoires, de taille non alignée sur
le secteur. Chaque lecture est comparée à une lecture mmap du même fichier : 1 000 plages au hasard (alignées ou non),
lectures en parallèle, plages en fin de fichier, erreurs.

Les chemins absents de cette machine (vrai Windows, O_DIRECT de Linux) sont sautés, avec la raison. Le code Windows
tourne aussi partout contre un faux kernel32 qui impose les contraintes de FILE_FLAG_NO_BUFFERING.

Lancer : .venv/bin/python -m unittest tests.test_lecteur -v
"""
import ast
import ctypes
import itertools
import mmap
import os
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

from lumen_moteur.es import lecteur
from lumen_moteur.es.lecteur import (SECTEUR, AlignementImpossible, ErreurLecteur, FichierAbsent, Lecteur,
                                     LectureIncomplete, plage_alignee, tampon_aligne)

MIO = int(os.environ.get("LUMEN_TEST_LECTEUR_MIO", "256"))
TAILLE = MIO * 2**20 + 1234      # pas un multiple du secteur : la dernière plage alignée dépasse la fin du fichier
PLAGES = 1000
GRAINE = 20261126
ICI = lecteur._systeme_courant()

_dossier: tempfile.TemporaryDirectory
_chemin: str
_fichier = None
_ref: mmap.mmap                  # la référence : le fichier vu par mmap


def setUpModule():
    global _dossier, _chemin, _fichier, _ref
    _dossier = tempfile.TemporaryDirectory(prefix="lumen-lecteur-", dir=os.environ.get("LUMEN_TEST_LECTEUR_DOSSIER"))
    _chemin = os.path.join(_dossier.name, "octets.bin")
    hasard = random.Random(GRAINE)
    with open(_chemin, "wb") as f:
        reste = TAILLE
        while reste:
            n = min(reste, 16 << 20)
            f.write(hasard.randbytes(n))
            reste -= n
    _fichier = open(_chemin, "rb")
    _ref = mmap.mmap(_fichier.fileno(), 0, access=mmap.ACCESS_READ)


def tearDownModule():
    _ref.close()
    _fichier.close()
    _dossier.cleanup()


def plages_au_hasard(n: int, graine: int) -> list[tuple[int, int]]:
    """n plages (décalage, taille) : un quart alignées sur le secteur, un dixième au décalage aligné mais de taille
    quelconque, un dixième collées à la fin du fichier, le reste quelconques (petites, ou de la taille d'un expert)."""
    h = random.Random(graine)
    plages = []
    for _ in range(n):
        x = h.random()
        if x < 0.25:
            t = h.randrange(1, 65) * SECTEUR
            d = h.randrange((TAILLE - t) // SECTEUR + 1) * SECTEUR
        elif x < 0.35:
            t = h.randrange(1, 300_000)
            d = h.randrange((TAILLE - t) // SECTEUR + 1) * SECTEUR
        elif x < 0.45:
            t = h.randrange(1, 3 * SECTEUR)
            d = TAILLE - t - h.choice([0, 0, h.randrange(2 * SECTEUR)])
        else:
            t = h.randrange(1, 65_536) if h.random() < 0.5 else h.randrange(65_536, 1_600_000)
            d = h.randrange(TAILLE - t + 1)
        plages.append((d, t))
    return plages


class Verifications:
    """Essais communs à tous les modes : chaque octet lu est comparé à mmap."""

    def verifier(self, obtenu, d: int, t: int, contexte: str) -> None:
        attendu = _ref[d : d + t]
        obtenu = bytes(obtenu)
        if obtenu != attendu:
            if len(obtenu) != len(attendu):
                self.fail(f"{contexte} : plage [{d}, {d + t}) : {len(obtenu)} octets au lieu de {len(attendu)}")
            i = next(k for k in range(t) if obtenu[k] != attendu[k])
            self.fail(f"{contexte} : plage [{d}, {d + t}) fausse à partir de l'octet {i}")

    def essai_lire(self, lec: Lecteur, plages, nom: str) -> None:
        """lire() vers une adresse quelconque, dans une destination plus grande que la plage : les octets autour ne
        doivent pas bouger. Les plages alignées sont relues vers une destination alignée (lecture sans rebond)."""
        h = random.Random(len(plages))
        grand = tampon_aligne(4 << 20)
        for d, t in plages:
            o, marge = h.randrange(32), h.randrange(32)
            tampon = bytearray(t + 64)
            lec.lire(d, t, memoryview(tampon)[o : o + t + marge])
            self.verifier(memoryview(tampon)[o : o + t], d, t, f"{nom}, lire")
            if any(tampon[:o]) or any(memoryview(tampon)[o + t :]):
                self.fail(f"{nom}, lire : octets écrits hors de la plage [{d}, {d + t})")
            if d % SECTEUR == 0 and t % SECTEUR == 0 and t <= len(grand):
                lec.lire(d, t, grand[:t])
                self.verifier(grand[:t], d, t, f"{nom}, lire vers une destination alignée")

    def essai_lire_aligne(self, lec: Lecteur, plages, nom: str) -> None:
        grand = tampon_aligne(4 << 20)
        for d, t in plages:
            debut, longueur = lec.plage_alignee(d, t)
            u = lec.lire_aligne(d, t, grand)
            self.assertEqual(u, d - debut)
            fin = min(debut + longueur, TAILLE)
            self.verifier(grand[: fin - debut], debut, fin - debut, f"{nom}, lire_aligne")

    @staticmethod
    def arene(plages):
        """Une arène où chaque plage a sa place, à une adresse impaire."""
        arene = bytearray(sum(t + 3 for _, t in plages))
        demandes, pos = [], 0
        for d, t in plages:
            pos += 3
            demandes.append((d, t, memoryview(arene)[pos : pos + t]))
            pos += t
        return arene, demandes

    def essai_fils(self, lec: Lecteur, plages, nom: str) -> None:
        # 1) le réservoir du lecteur
        _, demandes = self.arene(plages)
        self.assertEqual(lec.lire_plusieurs(demandes), [None] * len(demandes))
        self.assertGreater(len(lec._reservoir._threads), 1, f"{nom} : les lectures n'ont pas été réparties")
        for d, t, vue in demandes:
            self.verifier(vue, d, t, f"{nom}, lire_plusieurs")
        # 2) lectures alignées en parallèle, chacune dans sa destination alignée
        places = [tampon_aligne(lec.plage_alignee(d, t)[1]) for d, t in plages]
        utiles = lec.lire_plusieurs([(d, t, p) for (d, t), p in zip(plages, places)], alignee=True)
        for (d, t), p, u in zip(plages, places, utiles):
            self.verifier(p[u : u + t], d, t, f"{nom}, lire_plusieurs alignées")
        # 3) des fils extérieurs (comme ceux de cache_experts.py) : chacun son tampon de rebond
        _, demandes = self.arene(plages)
        with ThreadPoolExecutor(12) as fils:
            list(fils.map(lambda q: lec.lire(*q), demandes))
        for d, t, vue in demandes:
            self.verifier(vue, d, t, f"{nom}, fils extérieurs")

    def essai_fin(self, lec: Lecteur, nom: str) -> None:
        s = SECTEUR
        bout = TAILLE - TAILLE % s
        cas = [(TAILLE - 1, 1), (TAILLE - 1234, 1234), (TAILLE - 1235, 1235), (bout, TAILLE - bout), (bout - s, s),
               (bout - s, s + 1), (TAILLE - 5000, 5000), (TAILLE - 3 * s, 3 * s), (TAILLE - 40_000_123, 40_000_123),
               (TAILLE, 0), (0, 0)]
        grand = tampon_aligne(41 << 20)
        for d, t in cas:
            dest = bytearray(t + 1)
            lec.lire(d, t, memoryview(dest)[1:])
            self.verifier(memoryview(dest)[1:], d, t, f"{nom}, fin du fichier, lire")
            u = lec.lire_aligne(d, t, grand)
            self.assertEqual(u, d % s)
            self.verifier(grand[u : u + t], d, t, f"{nom}, fin du fichier, lire_aligne")
        for d, t in [(TAILLE - 10, 11), (TAILLE, 1), (TAILLE + 1, 0), (TAILLE + 5 * s, 3)]:
            with self.assertRaisesRegex(LectureIncomplete, "dépasse la fin du fichier"):
                lec.lire(d, t, bytearray(t + 1))
            with self.assertRaisesRegex(LectureIncomplete, "dépasse la fin du fichier"):
                lec.lire_aligne(d, t, grand)

    def essai_raccourci(self, options: dict, nom: str) -> None:
        """Fichier raccourci après l'ouverture : lecture incomplète, pas d'octets faux."""
        petit = os.path.join(_dossier.name, "petit.bin")
        with open(petit, "wb") as f:
            f.write(random.Random(5).randbytes(3 * SECTEUR + 5))
        lec = Lecteur(petit, **options)
        try:
            os.truncate(petit, SECTEUR)
            with self.assertRaisesRegex(LectureIncomplete, "octets lus sur"):
                lec.lire(SECTEUR + 7, 100, bytearray(100))
            with self.assertRaisesRegex(LectureIncomplete, "octets lus sur"):
                lec.lire_aligne(SECTEUR + 7, 100, tampon_aligne(2 * SECTEUR))
        finally:
            lec.fermer()
            os.remove(petit)


# ---------- les modes de ce système

def modes_ici() -> list[tuple[str, dict]]:
    """Modes toujours possibles ici. O_DIRECT (Linux) a son test, car un système de fichiers peut le refuser ;
    sous Windows, le mode par défaut est déjà la lecture sans tampon."""
    modes = [("par défaut", {}), ("avec le cache du système", {"sans_cache": False, "direct": False})]
    if ICI in ("macos", "posix"):
        modes.append(("lecture directe (plages alignées)", {"direct": True}))
    return modes


class TestLecteurIci(Verifications, unittest.TestCase):
    """Les modes de ce système, sur 1 000 plages au hasard comparées à mmap."""

    def test_lire_1000_plages(self):
        plages = plages_au_hasard(PLAGES, 1)
        for nom, options in modes_ici():
            with self.subTest(mode=nom), Lecteur(_chemin, **options) as lec:
                self.assertEqual(lec.taille, TAILLE)
                self.essai_lire(lec, plages, f"{lec.mode} ({nom})")

    def test_lire_aligne_1000_plages(self):
        plages = plages_au_hasard(PLAGES, 2)
        for nom, options in modes_ici():
            with self.subTest(mode=nom), Lecteur(_chemin, **options) as lec:
                self.essai_lire_aligne(lec, plages, f"{lec.mode} ({nom})")

    def test_fils_paralleles(self):
        plages = plages_au_hasard(300, 3)
        for nom, options in modes_ici():
            with self.subTest(mode=nom), Lecteur(_chemin, fils=16, **options) as lec:
                self.essai_fils(lec, plages, f"{lec.mode} ({nom})")

    def test_fin_de_fichier(self):
        for nom, options in modes_ici():
            with self.subTest(mode=nom), Lecteur(_chemin, **options) as lec:
                self.essai_fin(lec, f"{lec.mode} ({nom})")

    def test_fichier_raccourci(self):
        for nom, options in modes_ici():
            with self.subTest(mode=nom):
                self.essai_raccourci(options, nom)

    def test_morceaux(self):
        """Lectures plus longues qu'un appel système (MORCEAU) ou que le tampon de rebond (REBOND)."""
        plages = plages_au_hasard(150, 4)
        with mock.patch.object(lecteur, "MORCEAU", 5 * SECTEUR), mock.patch.object(lecteur, "REBOND", 3 * SECTEUR):
            for nom, options in modes_ici():
                with self.subTest(mode=nom), Lecteur(_chemin, **options) as lec:
                    self.essai_lire(lec, plages, f"{lec.mode} ({nom}), petits morceaux")
                    self.essai_lire_aligne(lec, plages, f"{lec.mode} ({nom}), petits morceaux")

    def test_lire_aligne_sans_alignement_exige(self):
        """Hors lecture directe, lire_aligne accepte une destination quelconque."""
        with Lecteur(_chemin, direct=False) as lec:
            if lec.direct:
                self.skipTest("lecture directe imposée sur ce système")
            dest = bytearray(3 * SECTEUR + 1)
            u = lec.lire_aligne(5000, 3000, memoryview(dest)[1:])
            self.verifier(memoryview(dest)[1 + u : 1 + u + 3000], 5000, 3000, "lire_aligne, destination quelconque")


class TestErreurs(unittest.TestCase):
    def test_fichier_absent(self):
        absent = os.path.join(_dossier.name, "absent", "modele.gguf")
        with self.assertRaisesRegex(FichierAbsent, "fichier absent") as e:
            Lecteur(absent)
        self.assertIsInstance(e.exception, FileNotFoundError)

    def test_dossier(self):
        with self.assertRaisesRegex(ErreurLecteur, "n'est pas un fichier ordinaire"):
            Lecteur(_dossier.name)

    def test_arguments(self):
        with Lecteur(_chemin) as lec:
            with self.assertRaisesRegex(ValueError, "négatifs"):
                lec.lire(-1, 10, bytearray(10))
            with self.assertRaisesRegex(ValueError, "trop petite"):
                lec.lire(0, 10, bytearray(9))
            with self.assertRaisesRegex(ValueError, "lecture seule"):
                lec.lire(0, 10, bytes(10))
            with self.assertRaisesRegex(TypeError, "une mémoire est attendue"):
                lec.lire(0, 10, 12345)
            with self.assertRaisesRegex(AlignementImpossible, "trop petite pour la plage alignée"):
                lec.lire_aligne(10, 10, bytearray(100))
        with self.assertRaisesRegex(ValueError, "puissance de 2"):
            Lecteur(_chemin, alignement=3000)
        with self.assertRaisesRegex(ValueError, "au moins 512"):
            Lecteur(_chemin, direct=True, alignement=256)
        with self.assertRaisesRegex(ValueError, "de 1 à 64"):
            Lecteur(_chemin, fils=0)
        with self.assertRaisesRegex(ValueError, "système inconnu"):
            Lecteur(_chemin, systeme="amiga")

    def test_destination_non_alignee_en_lecture_directe(self):
        if ICI not in ("macos", "posix"):
            self.skipTest("lecture directe toujours possible seulement sous macOS (Linux : TestLinux ; Windows : "
                          "TestWindows et TestWindowsSimule)")
        with Lecteur(_chemin, direct=True) as lec:
            t = tampon_aligne(3 * SECTEUR)
            with self.assertRaisesRegex(AlignementImpossible, "non alignée"):
                lec.lire_aligne(100, 10, t[1:])
            lec.lire(100, 10, t[1:11])                              # lire() passe par le tampon de rebond
            self.assertEqual(bytes(t[1:11]), _ref[100:110])

    def test_lecteur_ferme(self):
        lec = Lecteur(_chemin)
        lec.fermer()
        lec.fermer()                                                # deux fois : sans effet
        with self.assertRaisesRegex(ErreurLecteur, "lecteur fermé"):
            lec.lire(0, 1, bytearray(1))
        with self.assertRaisesRegex(ErreurLecteur, "lecteur fermé"):
            lec.soumettre(0, 1, bytearray(1))

    def test_une_erreur_parmi_plusieurs(self):
        """lire_plusieurs attend toutes les lectures, puis lève la première erreur."""
        with Lecteur(_chemin) as lec:
            dests = [bytearray(100) for _ in range(40)]
            demandes = [(i * 100_003, 100, dests[i]) for i in range(40)]
            demandes[7] = (TAILLE - 50, 100, dests[7])
            with self.assertRaises(LectureIncomplete):
                lec.lire_plusieurs(demandes)
            for i, (d, t, dest) in enumerate(demandes):
                if i != 7:
                    self.assertEqual(bytes(dest), _ref[d : d + t])


class TestOutils(unittest.TestCase):
    def test_plage_alignee(self):
        self.assertEqual(plage_alignee(0, 0), (0, 0))
        self.assertEqual(plage_alignee(1, 1), (0, SECTEUR))
        self.assertEqual(plage_alignee(SECTEUR, SECTEUR), (SECTEUR, SECTEUR))
        self.assertEqual(plage_alignee(SECTEUR - 1, 2), (0, 2 * SECTEUR))
        self.assertEqual(plage_alignee(10_000, 1_382_400, 512), (9728, 1_382_912))

    def test_tampon_aligne(self):
        for a in (512, SECTEUR, 65_536, 1 << 20):                   # au-delà de la page : décalage dans un plus grand
            t = tampon_aligne(10_000, a)
            self.assertEqual(len(t), 10_000)
            self.assertEqual(lecteur._adresse(t) % a, 0)
            self.assertFalse(any(t))
            t[:] = b"\x01" * 10_000

    def test_prefixe_long(self):
        p = lecteur._prefixe_long
        self.assertEqual(p("C:\\Users\\lumen\\modele.gguf"), "\\\\?\\C:\\Users\\lumen\\modele.gguf")
        self.assertEqual(p("\\\\nas\\modeles\\m.gguf"), "\\\\?\\UNC\\nas\\modeles\\m.gguf")
        self.assertEqual(p("\\\\?\\D:\\m.gguf"), "\\\\?\\D:\\m.gguf")
        self.assertEqual(p("\\\\.\\PhysicalDrive0"), "\\\\.\\PhysicalDrive0")

    def test_fcntl_seulement_sous_macos(self):
        """`import fcntl` casse sous Windows : il n'apparaît que dans la classe macOS."""
        lieux = []

        def visiter(noeud, classe):
            for enfant in ast.iter_child_nodes(noeud):
                if isinstance(enfant, ast.Import) and any(a.name == "fcntl" for a in enfant.names):
                    lieux.append(classe)
                if isinstance(enfant, ast.ImportFrom) and enfant.module == "fcntl":
                    lieux.append(classe)
                visiter(enfant, enfant.name if isinstance(enfant, ast.ClassDef) else classe)

        visiter(ast.parse(Path(lecteur.__file__).read_text(encoding="utf-8")), None)
        self.assertEqual(lieux, ["_Mac"])

    def test_sans_mlx_ni_numpy(self):
        code = ("import sys, lumen_moteur.es.lecteur; "
                "print(sorted({m.split('.')[0] for m in sys.modules} & {'mlx', 'numpy'}))")
        sortie = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parent.parent,
                                capture_output=True, text=True, check=True).stdout.strip()
        self.assertEqual(sortie, "[]")

    def test_banc_tourne(self):
        """Vérifie seulement que le banc tourne (8 lectures de 64 Kio) : ce n'est pas une mesure."""
        resultats = lecteur.banc(_chemin, taille=65_536, nombre=8, fils=2)
        self.assertEqual(len(resultats), len(lecteur.modes_disponibles()))
        for r in resultats:
            self.assertEqual(r["lectures"], 8)
            self.assertGreater(r["go_par_s"], 0)
            self.assertTrue(r["mode"])


# ---------- par système

@unittest.skipUnless(ICI == "macos", "macOS seulement : F_NOCACHE")
class TestMacOS(unittest.TestCase):
    def test_meme_appel_que_cache_experts(self):
        """Par défaut : fcntl(fd, F_NOCACHE, 1) à l'ouverture, puis preadv(fd, [destination], décalage) en un seul
        appel, comme cache_experts._lire jusqu'ici."""
        import fcntl
        with mock.patch.object(fcntl, "fcntl", wraps=fcntl.fcntl) as f:
            with Lecteur(_chemin) as lec:
                f.assert_called_once_with(lec._es.fd, 48, 1)
                self.assertEqual(lec.mode, "macOS · preadv + F_NOCACHE")
                self.assertFalse(lec.direct)
                cible = memoryview(bytearray(1_382_400))
                with mock.patch.object(os, "preadv", wraps=os.preadv) as p:
                    lec.lire(12_345_678, len(cible), cible)
                p.assert_called_once()
                fd, iov, decalage = p.call_args.args
                self.assertEqual((fd, decalage, len(iov), len(iov[0])), (lec._es.fd, 12_345_678, 1, 1_382_400))
                self.assertEqual(bytes(cible), _ref[12_345_678 : 12_345_678 + 1_382_400])
            with Lecteur(_chemin, sans_cache=False):
                f.assert_called_once()                              # avec le cache : pas de F_NOCACHE


@unittest.skipUnless(ICI == "linux", "Linux seulement : posix_fadvise et O_DIRECT (labo Linux de agent/lab.ts)")
class TestLinux(Verifications, unittest.TestCase):
    def test_fadvise(self):
        with mock.patch.object(os, "posix_fadvise", wraps=os.posix_fadvise) as f, Lecteur(_chemin) as lec:
            self.assertEqual(lec.mode, "Linux · preadv + fadvise(DONTNEED)")
            f.assert_called_once_with(lec._es.fd, 0, 0, os.POSIX_FADV_RANDOM)
            lec.lire(5000, 10_000, bytearray(10_000))
            page = mmap.PAGESIZE
            debut = 5000 - 5000 % page
            f.assert_called_with(lec._es.fd, debut, -(-15_000 // page) * page - debut, os.POSIX_FADV_DONTNEED)

    def test_o_direct(self):
        if not hasattr(os, "O_DIRECT"):
            self.skipTest("ce Python n'a pas os.O_DIRECT")
        try:
            lec = Lecteur(_chemin, direct=True)
        except AlignementImpossible as e:
            self.skipTest(f"O_DIRECT refusé dans {_dossier.name} (LUMEN_TEST_LECTEUR_DOSSIER pour un autre) : {e}")
        with lec:
            try:
                lec.lire(0, SECTEUR, tampon_aligne(SECTEUR))
            except AlignementImpossible as e:
                self.skipTest(f"lecture O_DIRECT refusée dans {_dossier.name} : {e}")
            self.assertEqual(lec.mode, "Linux · preadv + O_DIRECT")
            self.essai_lire(lec, plages_au_hasard(PLAGES, 11), lec.mode)
            self.essai_lire_aligne(lec, plages_au_hasard(PLAGES, 12), lec.mode)
            self.essai_fils(lec, plages_au_hasard(300, 13), lec.mode)
            self.essai_fin(lec, lec.mode)
            with self.assertRaisesRegex(AlignementImpossible, "non alignée"):
                lec.lire_aligne(100, 10, tampon_aligne(3 * SECTEUR)[1:])
        self.essai_raccourci({"direct": True}, "O_DIRECT")


@unittest.skipUnless(ICI == "windows", "Windows seulement : vrai kernel32 (VM Windows de agent/lab.ts) ; le même code "
                                       "tourne ici contre un faux kernel32 (TestWindowsSimule)")
class TestWindows(Verifications, unittest.TestCase):
    def test_sans_tampon(self):
        with Lecteur(_chemin) as lec:
            self.assertTrue(lec.direct)
            self.assertEqual(lec.mode, "Windows · ReadFile + FILE_FLAG_NO_BUFFERING")
            self.essai_lire(lec, plages_au_hasard(PLAGES, 21), lec.mode)
            self.essai_lire_aligne(lec, plages_au_hasard(PLAGES, 22), lec.mode)
            self.essai_fils(lec, plages_au_hasard(300, 23), lec.mode)
            self.essai_fin(lec, lec.mode)
            with self.assertRaisesRegex(AlignementImpossible, "non alignée"):
                lec.lire_aligne(100, 10, tampon_aligne(3 * SECTEUR)[1:])
            with self.assertRaisesRegex(AlignementImpossible, "sans tampon refusée"):
                lec._es.lire(1, tampon_aligne(SECTEUR))
        self.essai_raccourci({}, "sans tampon")

    def test_chemin_long(self):
        """Plus de 260 caractères, sans préfixe « \\\\?\\ » : le lecteur l'ajoute."""
        base = "\\\\?\\" + os.path.abspath(_dossier.name)
        haut = base + "\\" + "dossier-au-nom-assez-long-0"
        dossier = haut + "".join(f"\\dossier-au-nom-assez-long-{i}" for i in range(1, 12))
        os.makedirs(dossier)
        try:
            fichier = dossier + "\\petit.bin"
            donnees = random.Random(7).randbytes(3 * SECTEUR + 11)
            with open(fichier, "wb") as f:
                f.write(donnees)
            sans_prefixe = fichier[4:]
            self.assertGreater(len(sans_prefixe), 260)
            with Lecteur(sans_prefixe) as lec:
                dest = bytearray(len(donnees))
                lec.lire(0, len(donnees), dest)
                self.assertEqual(bytes(dest), donnees)
        finally:
            shutil.rmtree(haut)


# ---------- le code Windows contre un faux kernel32 (sur toute machine)

class FauxKernel32:
    """Imite les fonctions de kernel32 dont se sert le lecteur Windows : contraintes de FILE_FLAG_NO_BUFFERING
    (décalage, taille et adresse multiples du secteur, sinon ERROR_INVALID_PARAMETER), lectures asynchrones
    (ERROR_IO_PENDING une fois sur deux, puis GetOverlappedResult) et ERROR_HANDLE_EOF à la fin du fichier."""

    STATUS_END_OF_FILE = 0xC0000011

    def __init__(self):
        self._suivant = itertools.count(1000)
        self._tours = itertools.count()
        self._erreur = threading.local()
        self._verrou = threading.Lock()
        self.fichiers: dict[int, tuple] = {}          # poignée → (fichier Python, drapeaux)
        self.evenements: set[int] = set()
        self.ouvertures: list[tuple[str, int]] = []   # (nom, drapeaux) reçus par CreateFileW
        self.en_attente = self.immediates = self.fins = self.refus = 0

    def derniere_erreur(self) -> int:
        return getattr(self._erreur, "code", 0)

    def _echec(self, code: int, retour=0):
        self._erreur.code = code
        return retour

    def CreateFileW(self, nom, acces, partage, securite, disposition, drapeaux, modele):
        self.ouvertures.append((nom, drapeaux))
        if not nom.startswith("\\\\?\\"):
            raise AssertionError(f"chemin sans préfixe long : {nom}")
        chemin = nom[4:]
        if os.path.isdir(chemin):
            return self._echec(lecteur.ERROR_ACCESS_DENIED, lecteur.POIGNEE_INVALIDE)
        try:
            f = open(chemin, "rb")
        except FileNotFoundError:
            return self._echec(lecteur.ERROR_PATH_NOT_FOUND, lecteur.POIGNEE_INVALIDE)
        h = next(self._suivant)
        with self._verrou:
            self.fichiers[h] = (f, drapeaux)
        return h

    def GetFileSizeEx(self, h, ptaille):
        ptaille._obj.value = os.fstat(self.fichiers[h][0].fileno()).st_size
        return 1

    def CreateEventW(self, securite, manuel, initial, nom):
        assert manuel and not initial
        h = next(self._suivant)
        with self._verrou:
            self.evenements.add(h)
        return h

    def ReadFile(self, h, adresse, n, plu, pov):
        f, drapeaux = self.fichiers[h]
        ov = pov._obj
        decalage = ov.Offset | ov.OffsetHigh << 32
        assert plu is None and ov.hEvent in self.evenements and 0 < n <= 0xFFFFFFFF
        if drapeaux & lecteur.FILE_FLAG_NO_BUFFERING and (decalage % SECTEUR or n % SECTEUR or adresse % SECTEUR):
            with self._verrou:
                self.refus += 1
            return self._echec(lecteur.ERROR_INVALID_PARAMETER)
        with self._verrou:
            f.seek(decalage)
            donnees = f.read(n)
            attente = next(self._tours) % 2 == 1
            if attente:
                self.en_attente += 1
            elif donnees:
                self.immediates += 1
            if not donnees:
                self.fins += 1
        ctypes.memmove(adresse, donnees, len(donnees))
        ov.Internal, ov.InternalHigh = (0 if donnees else self.STATUS_END_OF_FILE), len(donnees)
        if attente:
            return self._echec(lecteur.ERROR_IO_PENDING)
        return 1 if donnees else self._echec(lecteur.ERROR_HANDLE_EOF)

    def GetOverlappedResult(self, h, pov, plu, attendre):
        ov = pov._obj
        assert attendre
        if ov.Internal == self.STATUS_END_OF_FILE:
            return self._echec(lecteur.ERROR_HANDLE_EOF)
        plu._obj.value = ov.InternalHigh
        return 1

    def CloseHandle(self, h):
        with self._verrou:
            if h in self.evenements:
                self.evenements.discard(h)
            else:
                self.fichiers.pop(h)[0].close()
        return 1


class TestWindowsSimule(Verifications, unittest.TestCase):
    """Le code Windows (CreateFileW, ReadFile + OVERLAPPED, alignement sans tampon, chemins longs, fin de fichier)
    contre un faux kernel32, sur toute machine. Le vrai kernel32 se teste dans TestWindows (VM Windows)."""

    def setUp(self):
        self.faux = FauxKernel32()
        for nom, valeur in (("_kernel32", lambda: self.faux), ("_derniere_erreur", self.faux.derniere_erreur)):
            p = mock.patch.object(lecteur, nom, valeur)
            p.start()
            self.addCleanup(p.stop)

    def tout_est_ferme(self):
        self.assertEqual((self.faux.fichiers, self.faux.evenements), ({}, set()))

    def test_sans_tampon_1000_plages(self):
        with Lecteur(_chemin, systeme="windows") as lec:
            self.assertTrue(lec.direct)
            self.assertEqual(lec.mode, "Windows · ReadFile + FILE_FLAG_NO_BUFFERING")
            nom, drapeaux = self.faux.ouvertures[-1]
            self.assertTrue(nom.startswith("\\\\?\\"))
            self.assertEqual(drapeaux & (lecteur.FILE_FLAG_NO_BUFFERING | lecteur.FILE_FLAG_OVERLAPPED),
                             lecteur.FILE_FLAG_NO_BUFFERING | lecteur.FILE_FLAG_OVERLAPPED)
            self.assertEqual(lec.taille, TAILLE)
            self.essai_lire(lec, plages_au_hasard(PLAGES, 31), lec.mode)
            self.essai_lire_aligne(lec, plages_au_hasard(PLAGES, 32), lec.mode)
            self.essai_fin(lec, lec.mode)
            self.assertEqual(self.faux.refus, 0)                    # aucune lecture mal alignée n'est partie
            with self.assertRaisesRegex(AlignementImpossible, "non alignée"):
                lec.lire_aligne(100, 10, tampon_aligne(3 * SECTEUR)[1:])
            with self.assertRaisesRegex(AlignementImpossible, "sans tampon refusée"):
                lec._es.lire(1, tampon_aligne(SECTEUR))
        self.assertGreater(self.faux.en_attente, 0)
        self.assertGreater(self.faux.immediates, 0)
        self.tout_est_ferme()

    def test_avec_cache(self):
        with Lecteur(_chemin, systeme="windows", sans_cache=False) as lec:
            self.assertFalse(lec.direct)
            self.assertEqual(lec.mode, "Windows · ReadFile (cache de Windows)")
            self.assertFalse(self.faux.ouvertures[-1][1] & lecteur.FILE_FLAG_NO_BUFFERING)
            self.essai_lire(lec, plages_au_hasard(PLAGES, 33), lec.mode)
            self.essai_lire_aligne(lec, plages_au_hasard(PLAGES, 34), lec.mode)
            self.essai_fin(lec, lec.mode)
        self.assertGreater(self.faux.fins, 0)                       # ERROR_HANDLE_EOF vu, et compris
        self.tout_est_ferme()

    def test_fils_paralleles(self):
        with Lecteur(_chemin, systeme="windows", fils=16) as lec:
            self.essai_fils(lec, plages_au_hasard(300, 35), lec.mode)
            self.assertLessEqual(len(self.faux.evenements), 16 + 12 + 1)   # un événement par fil, pas par lecture
        self.tout_est_ferme()

    def test_rebond_par_morceaux(self):
        with mock.patch.object(lecteur, "REBOND", 3 * SECTEUR), mock.patch.object(lecteur, "MORCEAU", 2 * SECTEUR):
            with Lecteur(_chemin, systeme="windows") as lec:
                self.essai_lire(lec, plages_au_hasard(200, 36), lec.mode)
                self.essai_fin(lec, lec.mode)
        self.assertEqual(self.faux.refus, 0)

    def test_erreurs(self):
        with self.assertRaisesRegex(FichierAbsent, "fichier absent"):
            Lecteur(os.path.join(_dossier.name, "absent.gguf"), systeme="windows")
        with self.assertRaisesRegex(ErreurLecteur, "n'est pas un fichier ordinaire"):
            Lecteur(_dossier.name, systeme="windows")
        self.essai_raccourci({"systeme": "windows"}, "Windows simulé")
        self.tout_est_ferme()


if __name__ == "__main__":
    unittest.main()
