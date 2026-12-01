# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Vérifie la liste des modèles (catalogue.lister et python -m lumen_moteur --lister), sans MLX ni puce graphique, sur de
faux GGUF réduits à leur en-tête :
  - contrat JSON : les champs d'avant, plus identifiant, vision et fiche ; nom = « lumen- » + identifiant en
    minuscules (caractères hors de [a-z0-9._-] → « - ») ; les noms des modèles actuels ne changent pas ;
  - la bibliothèque ~/.lumen/modeles est lue aussi (HOME remplacé par un dossier temporaire) : identifiant de
    lumen.json, nom du dossier pour un modele.gguf, modèle repris d'Ollama « en référence » (fiche sans fichier) ;
  - fichiers de vision (mmproj*.gguf, GGUF d'architecture clip) : pas listés comme modèles, rattachés au modèle de
    leur dossier ;
  - profils d'experts : même règle de nom que preparation.chemin_profil (modele.chemin_profil s'en sert) ;
  - diagnostic : le tokeniseur est jugé par tokeniseur.pris_en_charge, l'architecture d'abord ;
  - règle par backend (catalogue.regle) : un faux Linux ou Windows (ggml-cpu) accepte toutes les architectures justes
    sur ggml-cpu (qwen35…), le Mac (mlx) non ; chaque refus dit pourquoi et pour quel système.

Lancer : .venv/bin/python -m unittest discover -s tests -p test_catalogue.py
"""
import contextlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from lumen_moteur import catalogue, preparation
from lumen_moteur.catalogue import diagnostic, identifiant_modele, lister, nom_lumen, nom_modele

MOTEUR = Path(__file__).resolve().parent.parent
CHAMPS = ["nom", "chemin", "fichiers", "taille", "modifie", "architecture", "titre", "contexte", "pris_en_charge",
          "raison", "embeddings", "identifiant", "vision", "fiche"]
# Les modèles de l'utilisateur au 26/11/2026 (Lumen garde leurs conversations sous ces noms)
ACTUELS = {
    "Qwen3.8-Flash-Next-GSQ-RCO-abliterated-Q2_0-00001-of-00002.gguf":
        "lumen-qwen3.8-flash-next-gsq-rco-abliterated-q2_0",
    "Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_XXS-00001-of-00002.gguf":
        "lumen-qwen3.8-flash-next-gsq-rco-abliterated-iq3_xxs",
    "CYBER-FROST-3.8-Q2_K_S.gguf": "lumen-cyber-frost-3.8-q2_k_s",
}
DOSSIERS_ACTUELS = [Path("~/modeles-geants").expanduser(), Path("~/modeles-ia").expanduser()]


def entete_gguf(chemin: Path, **cles: str) -> Path:
    """Un GGUF version 3 sans tenseur, avec des clés de type chaîne (« general_architecture » → general.architecture)."""
    corps = bytearray(b"GGUF") + (3).to_bytes(4, "little") + (0).to_bytes(8, "little")
    corps += len(cles).to_bytes(8, "little")
    for cle, valeur in cles.items():
        k, v = cle.replace("_", ".", 1).encode(), valeur.encode()
        corps += len(k).to_bytes(8, "little") + k + (8).to_bytes(4, "little") + len(v).to_bytes(8, "little") + v
    chemin.parent.mkdir(parents=True, exist_ok=True)
    chemin.write_bytes(bytes(corps))
    return chemin


def modele(chemin: Path, arch: str = "llama") -> Path:
    return entete_gguf(chemin, general_architecture=arch, general_name=chemin.stem)


def ecrire_fiche(chemin: Path, **fiche) -> Path:
    chemin.write_text(json.dumps({"version": 1, **fiche}, ensure_ascii=False), encoding="utf-8")
    return chemin


@contextlib.contextmanager
def faux_systeme(systeme: str, machine: str, calcul: str | None = None):
    """platform.system et platform.machine remplacés (catalogue.regle et calcul.choisir les lisent), LUMEN_CALCUL donné
    ou retiré."""
    env = {k: v for k, v in os.environ.items() if k != "LUMEN_CALCUL"}
    if calcul is not None:
        env["LUMEN_CALCUL"] = calcul
    with mock.patch("platform.system", return_value=systeme), mock.patch("platform.machine", return_value=machine), \
            mock.patch.dict(os.environ, env, clear=True):
        yield


class TestNoms(unittest.TestCase):
    def test_regle_du_nom(self):
        self.assertEqual(nom_lumen("Qwen3.8-Flash-Next-GSQ-RCO-abliterated-Q2_0"),
                         "lumen-qwen3.8-flash-next-gsq-rco-abliterated-q2_0")
        self.assertEqual(nom_lumen("hf.co/huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF:UD-Q4_K_XL"),
                         "lumen-hf.co-huihui-ai-huihui-qwen3.8-27b-abliterated-gguf-ud-q4_k_xl")
        self.assertEqual(nom_lumen("Mon modèle (v2)"), "lumen-mon-mod-le--v2-")    # un « - » par caractère
        self.assertEqual(nom_lumen("qwen3:4b"), "lumen-qwen3-4b")

    def test_noms_des_modeles_actuels_inchanges(self):
        for fichier, nom in ACTUELS.items():
            self.assertEqual(nom_modele(Path("/absent") / fichier), nom)
            ancien = "lumen-" + fichier.removesuffix(".gguf").removesuffix("-00001-of-00002").lower()
            self.assertEqual(nom, ancien)

    def test_identifiant(self):
        self.assertEqual(identifiant_modele("/m/Gros-Modele-00001-of-00003.gguf"), "Gros-Modele")
        self.assertEqual(identifiant_modele("/m/qwen-ollama/modele.gguf"), "qwen-ollama")
        self.assertEqual(identifiant_modele("/m/qwen-ollama/modele.gguf", {"identifiant": "qwen3:4b"}), "qwen3:4b")
        self.assertEqual(identifiant_modele("/m/qwen-ollama/modele.gguf", {"identifiant": ""}), "qwen-ollama")

    def test_profils_des_modeles_actuels_et_de_deux_modele_gguf(self):
        """modele.chemin_profil suit preparation.chemin_profil : mêmes profils qu'avant pour les modèles nommés, un
        profil par dossier pour les modele.gguf."""
        for fichier in ACTUELS:
            p = preparation.chemin_profil(Path("/absent") / fichier)
            self.assertEqual(p.parent, MOTEUR / "profils")
            self.assertEqual(p.name, fichier.removesuffix(".gguf").removesuffix("-00001-of-00002") + ".npy")
        existants = {p.name for p in (MOTEUR / "profils").glob("*.npy")}
        for fichier in ACTUELS:                                         # les profils calibrés sont toujours trouvés
            nom = preparation.chemin_profil(Path("/absent") / fichier).name
            if existants:
                self.assertIn(nom, existants)
        a = preparation.chemin_profil("/b/qwen-a/modele.gguf")
        b = preparation.chemin_profil("/b/qwen-b/modele.gguf")
        self.assertNotEqual(a, b)
        self.assertEqual((a.name, b.name), ("qwen-a.npy", "qwen-b.npy"))
        source = (MOTEUR / "lumen_moteur" / "modele.py").read_text(encoding="utf-8")
        self.assertIn("from .preparation import chemin_profil", source)

    @unittest.skipUnless(all(d.is_dir() for d in DOSSIERS_ACTUELS), "modèles de l'utilisateur absents de cette machine")
    def test_vrais_dossiers(self):
        """En-têtes seulement (≈ 0,2 s) : les noms des modèles de l'utilisateur sont ceux d'avant."""
        fiches = lister(DOSSIERS_ACTUELS, bibliotheque=False)
        noms = {f["nom"] for f in fiches}
        presents = {nom for fichier, nom in ACTUELS.items()
                    if any((d / sous / fichier).exists() for d in DOSSIERS_ACTUELS for sous in os.listdir(d)
                           if (d / sous).is_dir())}
        self.assertLessEqual(presents, noms)
        for f in fiches:
            self.assertEqual(list(f), CHAMPS)
            self.assertEqual(f["nom"], nom_lumen(f["identifiant"]))


class TestLister(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="lumen-catalogue-")
        t = Path(self._tmp.name)
        self.home, self.d = t / "maison", t / "modeles"
        self.biblio = self.home / ".lumen" / "modeles"
        self.env = mock.patch.dict(os.environ, {"HOME": str(self.home), "USERPROFILE": str(self.home)})
        self.env.start()
        d = self.d
        # un modèle seul et deux projecteurs : le F16 est choisi
        self.petit = modele(d / "petit" / "Petit-Modele-Q4_K_M.gguf")
        entete_gguf(d / "petit" / "mmproj-Petit-Modele-Q8_0.gguf", general_architecture="clip")
        self.mmproj_f16 = entete_gguf(d / "petit" / "mmproj-Petit-Modele-F16.gguf", general_architecture="clip")
        # deux modèles : le projecteur va à celui dont il porte le nom, pas à l'autre
        self.alpha, self.beta = modele(d / "duo" / "alpha.gguf", "qwen2"), modele(d / "duo" / "beta.gguf", "qwen2")
        self.mmproj_alpha = entete_gguf(d / "duo" / "mmproj-alpha-F16.gguf", general_architecture="clip")
        # projecteur sans « mmproj » dans son nom, reconnu à son architecture clip
        self.texte = modele(d / "clip" / "texte.gguf", "gemma4")
        self.encodeur = entete_gguf(d / "clip" / "encodeur.gguf", general_architecture="clip")
        # modèle en deux morceaux
        self.gros = modele(d / "gros" / "Gros-00001-of-00002.gguf")
        modele(d / "gros" / "Gros-00002-of-00002.gguf")
        # fiche lumen.json avec un identifiant
        self.nomme = modele(d / "nomme" / "x.gguf")
        self.fiche_nomme = ecrire_fiche(d / "nomme" / "lumen.json", fichier="x.gguf", identifiant="MonModele:7b")
        # bibliothèque : modèle repris d'Ollama (liens physiques modele.gguf et mmproj.gguf, fiche)
        b = self.biblio
        self.repris = modele(b / "huihui-qwen3.8-27b" / "modele.gguf", "qwen35")
        self.repris_vision = entete_gguf(b / "huihui-qwen3.8-27b" / "mmproj.gguf", general_architecture="clip")
        self.ident_repris = "hf.co/huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF:UD-Q4_K_XL"
        self.fiche_repris = ecrire_fiche(b / "huihui-qwen3.8-27b" / "lumen.json", fichier="modele.gguf",
                                         identifiant=self.ident_repris, vision="mmproj.gguf")
        # bibliothèque : modele.gguf sans fiche
        self.sans_fiche = modele(b / "sans-fiche" / "modele.gguf", "qwen2")
        # bibliothèque : repris d'Ollama sans lien physique possible (autre volume) : fiche seule, blobs ailleurs
        blobs = t / "ollama" / "blobs"
        self.blob = modele(blobs / ("sha256-" + "a" * 64), "inkling2_loop")
        self.blob_vision = entete_gguf(blobs / ("sha256-" + "b" * 64), general_architecture="clip")
        (b / "autre-volume").mkdir(parents=True)
        self.fiche_ref = ecrire_fiche(b / "autre-volume" / "lumen.json", fichier=self.blob.name,
                                      identifiant="inkling-2-mini-uncensored:q4_k", vision="mmproj.gguf",
                                      reference={"modele.gguf": str(self.blob), "mmproj.gguf": str(self.blob_vision)})

    def tearDown(self):
        self.env.stop()
        self._tmp.cleanup()

    def test_contrat(self):
        fiches = lister([self.d])
        par_nom = {f["nom"]: f for f in fiches}
        self.assertEqual(sorted(par_nom), sorted([
            "lumen-petit-modele-q4_k_m", "lumen-alpha", "lumen-beta", "lumen-texte", "lumen-gros",
            "lumen-monmodele-7b", "lumen-hf.co-huihui-ai-huihui-qwen3.8-27b-abliterated-gguf-ud-q4_k_xl",
            "lumen-sans-fiche", "lumen-inkling-2-mini-uncensored-q4_k"]))
        self.assertEqual([f["nom"] for f in fiches], sorted(par_nom))              # triés par nom
        for f in fiches:
            self.assertEqual(list(f), CHAMPS, f["nom"])
            self.assertEqual(f["nom"], nom_lumen(f["identifiant"]))
            self.assertNotIn("mmproj", Path(f["chemin"]).name)                     # les projecteurs ne sont pas des
            self.assertNotEqual(f["architecture"], "clip")                         # modèles
        self.assertEqual(par_nom["lumen-gros"]["identifiant"], "Gros")
        self.assertEqual(len(par_nom["lumen-gros"]["fichiers"]), 2)
        self.assertEqual(par_nom["lumen-petit-modele-q4_k_m"]["identifiant"], "Petit-Modele-Q4_K_M")

    def test_vision(self):
        par_nom = {f["nom"]: f for f in lister([self.d])}
        self.assertEqual(par_nom["lumen-petit-modele-q4_k_m"]["vision"], str(self.mmproj_f16))
        self.assertEqual(par_nom["lumen-alpha"]["vision"], str(self.mmproj_alpha))
        self.assertIsNone(par_nom["lumen-beta"]["vision"])                         # on ne devine pas
        self.assertEqual(par_nom["lumen-texte"]["vision"], str(self.encodeur))      # GGUF clip
        self.assertIsNone(par_nom["lumen-gros"]["vision"])
        self.assertEqual(par_nom[f"{nom_lumen(self.ident_repris)}"]["vision"], str(self.repris_vision))
        self.assertEqual(par_nom["lumen-inkling-2-mini-uncensored-q4_k"]["vision"], str(self.blob_vision))

    def test_fiches_et_bibliotheque(self):
        par_nom = {f["nom"]: f for f in lister([self.d])}
        nomme = par_nom["lumen-monmodele-7b"]
        self.assertEqual((nomme["identifiant"], nomme["fiche"]), ("MonModele:7b", str(self.fiche_nomme)))
        repris = par_nom[nom_lumen(self.ident_repris)]
        self.assertEqual((repris["identifiant"], repris["fiche"], repris["chemin"]),
                         (self.ident_repris, str(self.fiche_repris), str(self.repris)))
        self.assertEqual(repris["architecture"], "qwen35")
        sans = par_nom["lumen-sans-fiche"]
        self.assertEqual((sans["identifiant"], sans["fiche"]), ("sans-fiche", None))
        ref = par_nom["lumen-inkling-2-mini-uncensored-q4_k"]
        self.assertEqual((ref["chemin"], ref["fiche"], ref["architecture"]),
                         (str(self.blob), str(self.fiche_ref), "inkling2_loop"))
        self.assertIsNone(par_nom["lumen-alpha"]["fiche"])
        # sans la bibliothèque, ou avec elle donnée deux fois : jamais de doublon
        seuls = {f["nom"] for f in lister([self.d], bibliotheque=False)}
        self.assertNotIn("lumen-sans-fiche", seuls)
        self.assertIn("lumen-alpha", seuls)
        deux_fois = [f["nom"] for f in lister([self.d, self.biblio])]
        self.assertEqual(sorted(deux_fois), sorted(par_nom))

    def test_decrire_seul(self):
        f = catalogue.decrire(self.repris)
        self.assertEqual(list(f), CHAMPS)
        self.assertEqual((f["identifiant"], f["vision"], f["fiche"]),
                         (self.ident_repris, str(self.repris_vision), str(self.fiche_repris)))

    def test_ligne_de_commande(self):
        """La commande que Lumen appelle : JSON sur la sortie standard, code 0, bibliothèque comprise."""
        r = subprocess.run([sys.executable, "-m", "lumen_moteur", "--lister", str(self.d)], cwd=MOTEUR,
                           capture_output=True, text=True, timeout=60, env=dict(os.environ))
        self.assertEqual(r.returncode, 0, r.stderr)
        sortie = json.loads(r.stdout)["modeles"]
        self.assertEqual([f["nom"] for f in sortie], [f["nom"] for f in lister([self.d])])
        self.assertTrue(all(list(f) == CHAMPS for f in sortie))


class _FauxGguf:
    def __init__(self, meta):
        self.meta, self.tenseurs = meta, {}


class TestDiagnostic(unittest.TestCase):
    def setUp(self):
        # Ces tests disent la règle du Mac (calcul mlx) : même résultat sous Linux, ou avec LUMEN_CALCUL donné
        systeme = faux_systeme("Darwin", "arm64")
        systeme.__enter__()
        self.addCleanup(systeme.__exit__, None, None, None)

    def test_tokeniseur_par_le_registre(self):
        """Le tokeniseur est jugé par tokeniseur.pris_en_charge ; l'architecture est refusée d'abord."""
        base = {"general.architecture": "qwen4exp"}
        connu = diagnostic(_FauxGguf({**base, "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "qwen2"}))
        self.assertIn("en-tête incomplet", connu)                       # tokeniseur accepté : on va plus loin
        inconnu = diagnostic(_FauxGguf({**base, "tokenizer.ggml.model": "inconnu"}))
        self.assertIn("tokeniseur « inconnu »", inconnu)
        autre = diagnostic(_FauxGguf({"general.architecture": "rwkv7", "tokenizer.ggml.model": "inconnu"}))
        self.assertIn("architecture « rwkv7 » non prise en charge", autre)           # jamais écrite : refusée partout
        llama = diagnostic(_FauxGguf({"general.architecture": "llama", "tokenizer.ggml.model": "inconnu"}))
        self.assertIn("tokeniseur « inconnu »", llama)                  # llama accepté (créneau puce) : tokeniseur
        bert = diagnostic(_FauxGguf({"general.architecture": "nomic-bert", "tokenizer.ggml.model": "inconnu"}))
        self.assertIn("tokeniseur « inconnu »", bert)                   # nomic-bert accepté : son tokeniseur juge

    def test_embeddings_seul_nomic_bert_en_plus(self):
        """Lot E1 : nomic-bert est accepté et marqué embeddings (en accord avec le drapeau du registre). Créneaux puce
        du 27/11/2026 : llama, puis qwen2, qwen35, gemma4 et inkling2_loop (architectures écrites contre F, justes et
        au moins 0,9 fois Ollama) acceptées en plus, jugées par la lecture d'en-tête de leur module ; mistral3 (lot A7,
        Ministral 3 contre llama-server sur la puce) ; qwen3, gemma3 et phi3 (lot O2, créneau puce du 28/11/2026) ;
        qwen35moe (lot G1, Qwen3.5-397B, experts lus sur le SSD, créneau puce du 28/11/2026)."""
        from lumen_moteur import architectures
        self.assertEqual(catalogue.ARCHITECTURES_F, ("llama", "qwen2", "qwen35", "gemma4", "inkling2_loop", "mistral3",
                                                     "qwen3", "gemma3", "phi3", "qwen35moe"))
        self.assertEqual(catalogue.ARCHITECTURES, ("qwen4exp", "nomic-bert") + catalogue.ARCHITECTURES_F)
        for nom in catalogue.ARCHITECTURES_F:
            self.assertFalse(architectures.classe(nom).embeddings, nom)
            self.assertIn(nom, catalogue._LECTEURS_F)
        self.assertEqual(catalogue.EMBEDDINGS, ("nomic-bert",))
        for nom in catalogue.EMBEDDINGS:
            self.assertTrue(architectures.classe(nom).embeddings, nom)
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import fabrique
        with tempfile.TemporaryDirectory() as d:
            fabrique.fabriquer("nomic-bert", "F16", d)
            fabrique.fabriquer("llama", "Q8_0", d, gabarit="maison")
            fabrique.fabriquer("qwen2", "Q8_0", d, gabarit="maison")
            fiches = {f["architecture"]: f for f in lister([d], bibliotheque=False)}
        self.assertEqual((fiches["nomic-bert"]["pris_en_charge"], fiches["nomic-bert"]["embeddings"]), (True, True))
        self.assertIsNone(fiches["nomic-bert"]["raison"])
        self.assertEqual((fiches["llama"]["pris_en_charge"], fiches["llama"]["embeddings"]), (True, False))
        self.assertIsNone(fiches["llama"]["raison"])
        self.assertEqual((fiches["qwen2"]["pris_en_charge"], fiches["qwen2"]["embeddings"]), (True, False))
        self.assertIsNone(fiches["qwen2"]["raison"])

    def test_architectures_f_jugees_par_leur_module(self):
        """Un en-tête llama incomplet est refusé avec la raison de son module (sans lire les poids) ; les lecteurs des
        autres architectures F (qwen35…), prêts pour leur prochaine mesure, jugent aussi un en-tête complet."""
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import fabrique
        from lumen_moteur.gguf import ouvrir
        with tempfile.TemporaryDirectory() as d:
            g = ouvrir(fabrique.fabriquer("llama", "Q8_0", d, gabarit="maison"), leger=True)
            self.assertIsNone(diagnostic(g))
            del g.meta["llama.attention.head_count"]
            raison = diagnostic(g)
            self.assertIsNotNone(raison)
            self.assertNotIn("non prise en charge : le moteur", raison)
            g = ouvrir(fabrique.fabriquer("qwen35", "Q8_0", d, gabarit="maison"), leger=True)
            self.assertIsNone(catalogue._diagnostic_f(g, "qwen35"))
            self.assertIsNone(diagnostic(g))                                  # qwen35 acceptée sur la puce
            del g.meta["qwen35.block_count"]
            raison = diagnostic(g)
            self.assertIsNotNone(raison)
            self.assertNotIn("non prise en charge : le moteur", raison)


class TestRegleParSysteme(unittest.TestCase):
    """Règle par backend (catalogue.regle) : sur PC (ggml-cpu, ou LUMEN_CALCUL imposé), toutes les architectures justes
    contre Ollama sur ggml-cpu ; sur Mac (mlx), ARCHITECTURES ; qwen4exp sur Mac à puce Apple seulement. Chaque refus dit
    pourquoi, et pour quel système."""

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import fabrique
        import fabrique_a7                                   # miniatures du lot A7 (mistral3, gpt-oss…)
        cls._tmp = tempfile.TemporaryDirectory(prefix="lumen-regle-")
        cls.d = Path(cls._tmp.name)
        for arch in dict.fromkeys(catalogue.ARCHITECTURES_GGML + catalogue.ARCHITECTURES_F + ("nomic-bert", "qwen4exp")):
            if arch in fabrique_a7.DEFAUTS:
                fabrique_a7.fabriquer(arch, cls.d / arch)
                continue
            fabrique.fabriquer(arch, "F16" if arch == "nomic-bert" else "Q8_0", cls.d / arch,
                               gabarit=None if arch == "nomic-bert" else "maison")
        # Une architecture jamais écrite (« rwkv7 ») : la miniature qwen3 sous un autre nom, refusée partout
        plan = fabrique.planifier("qwen3", "Q8_0", gabarit="maison")
        plan.meta["general.architecture"] = fabrique.Valeur(fabrique.CHAINE, "rwkv7")
        (cls.d / "rwkv7").mkdir()
        fabrique.ecrire(cls.d / "rwkv7" / "rwkv7-miniature.gguf", plan.meta, plan.tenseurs)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def fiches(self, systeme: str, machine: str, calcul: str | None = None) -> dict:
        with faux_systeme(systeme, machine, calcul):
            return {f["architecture"]: f for f in lister([self.d], bibliotheque=False)}

    def test_faux_linux_et_le_mac_acceptent_qwen35(self):
        """qwen35 juste sur ggml-cpu (PC) et, depuis le second créneau puce du 27/11/2026, au moins 0,9 fois Ollama
        sur la puce (Mac) : acceptée des deux côtés."""
        linux = self.fiches("Linux", "x86_64", "ggml-cpu")["qwen35"]
        self.assertEqual((linux["pris_en_charge"], linux["raison"]), (True, None))
        mac = self.fiches("Darwin", "arm64")["qwen35"]
        self.assertEqual((mac["pris_en_charge"], mac["raison"]), (True, None))

    def test_pc_toutes_les_architectures_justes_sur_ggml_cpu(self):
        for systeme, machine, calcul in (("Linux", "x86_64", "ggml-cpu"), ("Linux", "aarch64", None),
                                         ("Windows", "ARM64", None), ("Windows", "AMD64", "ggml-cpu")):
            with self.subTest(systeme=systeme, machine=machine, calcul=calcul):
                fiches = self.fiches(systeme, machine, calcul)
                for arch in ("llama", "qwen2", "qwen35", "gemma4", "inkling2_loop", "qwen3", "gemma3", "qwen3moe",
                             "mistral3", "gpt-oss", "deepseek2", "nomic-bert"):
                    self.assertEqual((fiches[arch]["pris_en_charge"], fiches[arch]["raison"]), (True, None), arch)
                self.assertTrue(fiches["nomic-bert"]["embeddings"])
                ici = f"sous {systeme} (calcul ggml-cpu)"
                self.assertFalse(fiches["qwen4exp"]["pris_en_charge"])           # MLX et Metal : pas sur PC
                self.assertIn(f"architecture « qwen4exp » non prise en charge {ici}", fiches["qwen4exp"]["raison"])
                self.assertIn("Mac à puce Apple seulement", fiches["qwen4exp"]["raison"])
                self.assertFalse(fiches["rwkv7"]["pris_en_charge"])              # jamais écrite : refusée
                self.assertIn(f"architecture « rwkv7 » non prise en charge {ici}", fiches["rwkv7"]["raison"])
                self.assertIn("llama, qwen2, qwen35, gemma4, inkling2_loop, qwen3, gemma3, mistral3, gpt-oss, phi3, qwen3moe, "
                              "deepseek2 et les embeddings nomic-bert", fiches["rwkv7"]["raison"])

    def test_mac(self):
        fiches = self.fiches("Darwin", "arm64")
        for arch in ("nomic-bert",) + catalogue.ARCHITECTURES_F:
            self.assertEqual((fiches[arch]["pris_en_charge"], fiches[arch]["raison"]), (True, None), arch)
        for arch in set(catalogue.ARCHITECTURES_GGML) - set(catalogue.ARCHITECTURES_F):
            self.assertFalse(fiches[arch]["pris_en_charge"], arch)
            self.assertIn("sur Mac (calcul mlx)", fiches[arch]["raison"])
        self.assertNotIn("non prise en charge", fiches["qwen4exp"]["raison"] or "")   # architecture acceptée
        self.assertIn("sur Mac (calcul mlx) : le moteur de Lumen y lit", fiches["rwkv7"]["raison"])

    def test_regle(self):
        with faux_systeme("Darwin", "arm64"):
            r = catalogue.regle()
            self.assertEqual((r.systeme, r.calcul, r.architectures), ("Mac", "mlx", catalogue.ARCHITECTURES))
            self.assertEqual(catalogue.regle({"LUMEN_CALCUL": "mlx-cpu"}).architectures, catalogue.ARCHITECTURES)
            impose = catalogue.regle({"LUMEN_CALCUL": "ggml-cpu"})       # Mac en mode PC : qwen4exp calcule seul
            self.assertEqual(impose.architectures, ("qwen4exp", "nomic-bert") + catalogue.ARCHITECTURES_GGML)
        with faux_systeme("Linux", "x86_64"):
            r = catalogue.regle()
            self.assertEqual((r.systeme, r.calcul, r.ici), ("Linux", "ggml-cpu", "sous Linux (calcul ggml-cpu)"))
            self.assertEqual(r.architectures, ("nomic-bert",) + catalogue.ARCHITECTURES_GGML)
            self.assertEqual(catalogue.regle({"LUMEN_CALCUL": "ggml-vulkan"}).calcul, "ggml-vulkan")
            self.assertEqual(catalogue.regle({"LUMEN_CALCUL": "cuda-maison"}).architectures, r.architectures)
        with faux_systeme("Windows", "ARM64"):
            self.assertEqual(catalogue.regle().ici, "sous Windows (calcul ggml-cpu)")

    def test_ligne_de_commande_avec_lumen_calcul(self):
        """La commande que Lumen appelle hérite de son environnement : LUMEN_CALCUL=ggml-cpu y vaut règle du PC, sur ce
        Mac comme ailleurs (vrai sous-processus, rien de remplacé)."""
        maison = self.d / "maison"                                   # bibliothèque vide : seules nos miniatures
        env = {**os.environ, "LUMEN_CALCUL": "ggml-cpu", "HOME": str(maison), "USERPROFILE": str(maison)}
        r = subprocess.run([sys.executable, "-m", "lumen_moteur", "--lister", str(self.d)], cwd=MOTEUR, env=env,
                           capture_output=True, text=True, encoding="utf-8", timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        fiches = {f["architecture"]: f for f in json.loads(r.stdout)["modeles"]}
        for arch in catalogue.ARCHITECTURES_GGML:
            self.assertTrue(fiches[arch]["pris_en_charge"], (arch, fiches[arch]["raison"]))


if __name__ == "__main__":
    unittest.main()
