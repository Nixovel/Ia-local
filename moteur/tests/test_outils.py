# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
"""
Lot T2 (docs/multiplateforme.md § 11) : analyseurs de sortie par famille, lumen_moteur/outils_appel/.

  1. registre : chaque modèle de l'utilisateur (en-tête GGUF seulement) et chaque miniature de la fabrique reçoit sa
     famille, ses jetons d'arrêt et sa frontière de message ;
  2. relevés R0 (mesures/ollama-brut-<famille>.json) : les 10 sorties brutes de chaque famille, rejouées JETON PAR
     JETON avec le vrai tokeniseur (lot T1), donnent exactement ce qu'Ollama en tirait : texte, réflexion, appels et
     leurs arguments ; un appel n'apparaît qu'au jeton qui le referme ;
  3. formats que R0 n'a pas produits : <tool_call>{json} de Qwen2.5, <|python_tag|> de Llama 3, arguments non textuels
     de Gemma 4, appels illisibles ou non refermés… ;
  4. réflexion : think booléen ou niveau → variables de chaque gabarit, prompts comparés à ceux d'Ollama ;
  5. le serveur en flux (SSE) avec un modèle non Qwen ;
  6. contrat d'erreur : prompt plus long que le contexte → 400 « exceeds the available context size » ;
  7. gabarit : balise {% generation %} d'inkling2_loop, tojson(sort_keys, separators).

Ni MLX, ni puce graphique, ni Ollama : les modèles ne sont lus qu'en en-tête (ignorés s'ils sont absents).
Lancer : cd moteur && .venv/bin/python -m unittest discover -s tests -p "test_outils.py"
"""
import importlib.util
import json
import re
import socket
import unittest
import urllib.error
import urllib.request
from functools import lru_cache
from pathlib import Path

import fabrique as F
from lumen_moteur import outils_appel
from lumen_moteur.gabarit import Gabarit
from lumen_moteur.gguf import ouvrir
from lumen_moteur.outils_appel.gemma4 import lire_appel_gemma4
from lumen_moteur.serveur import Serveur, _reflexion_demandee, servir
from lumen_moteur.tokeniseur import Tokeniseur, _table_octets
from test_gguf import MODELE as FLASH_NEXT

ICI = Path(__file__).resolve().parent.parent
MESURES = ICI / "mesures"
BLOBS = Path.home() / ".ollama" / "models" / "blobs"
CYBER_FROST = Path.home() / "modeles-ia" / "cyber-frost-3.8" / "CYBER-FROST-3.8-Q2_K_S.gguf"

# Famille du relevé R0 → (modèle qui l'a fourni, début du SHA-256 de son GGUF, famille du registre) :
# outils/reference_ollama.py (BRUT), condensats relevés le 2026-11-26 (docs/multiplateforme.md § 8)
R0 = {
    "qwen35": ("Huihui Qwen3.8 27B", "ebbc66b45cf3", "qwen35"),
    "qwen2": ("qwen2.5-coder-abliterate 7B", "3f77a775700b", "qwen2"),
    "llama": ("BaronLLM 8B", "a83740b3417d", "llama3"),
    "gemma4": ("Gemma4 26B A4B", "3c13133469e4", "gemma4"),
    "inkling2": ("Inkling-2-Mini", "36e99f1f56ca", "inkling2"),
}
AUTRES = {  # les autres modèles de l'utilisateur
    "9edfe9f5aaef": ("WhiteRabbitNeo 2.5, mon-ia", "qwen2"),
    "49d470957ceb": ("Qwen3.8 9B Distill", "qwen35"),
    "59656d7494d6": ("Gemma4 12B", "gemma4"),
}
# Ce qui referme un appel : l'appel ne doit sortir qu'au jeton qui écrit cette fin
FERMETURE = {"qwen35": "</tool_call>", "qwen2": "</tool_call>", "llama": "}", "gemma4": "<tool_call|>",
             "inkling2": "<|end_message|>"}
CAR = _table_octets()


def _module(nom: str, chemin: Path):
    spec = importlib.util.spec_from_file_location(nom, chemin)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


REFERENCE = _module("reference_ollama", ICI / "outils" / "reference_ollama.py")
OUTILS = REFERENCE.OUTILS                       # les 5 outils de Lumen, tels que R0 les a proposés


# ---------- aides

@lru_cache(maxsize=None)
def entete(chemin: str) -> dict:
    """Clés de l'en-tête d'un GGUF (tokeniseur compris), sans les poids."""
    g = ouvrir(chemin)
    try:
        return g.meta
    finally:
        g.fermer()


def blob(empreinte: str) -> str:
    fichiers = sorted(BLOBS.glob(f"sha256-{empreinte}*"))
    if not fichiers:
        raise unittest.SkipTest(f"GGUF sha256-{empreinte}… absent de cette machine")
    return str(fichiers[0])


@lru_cache(maxsize=None)
def modele_r0(famille: str):
    """(en-tête, tokeniseur, analyseur, gabarit) du modèle qui a fourni le relevé R0 de cette famille."""
    meta = entete(blob(R0[famille][1]))
    tok = Tokeniseur(meta)
    return meta, tok, outils_appel.analyseur(meta, tok), Gabarit(meta)


@lru_cache(maxsize=None)
def releve(famille: str) -> dict:
    return json.loads((MESURES / f"ollama-brut-{famille}.json").read_text(encoding="utf-8"))


def ids_bruts(tok, morceaux: list[str]) -> list[int]:
    """Texte de chaque jeton relevé → son identifiant dans le vrai vocabulaire (un jeton relevé = un identifiant)."""
    ids = []
    for m in morceaux:
        if m in tok.speciaux:
            ids.append(tok.speciaux[m])
            continue
        cle = m.replace(" ", "▁") if tok.famille == "gemma4" else "".join(CAR[o] for o in m.encode("utf-8"))
        if cle not in tok.ids:
            raise AssertionError(f"jeton relevé {m!r} absent du vocabulaire")
        ids.append(tok.ids[cle])
    return ids


def remettre_controles_inkling2(tok, morceaux: list[str], ollama: dict) -> list[int]:
    """Le texte brut d'Inkling 2 relevé par R0 a perdu ses jetons de contrôle (Ollama ne les rend pas). On les remet
    là où le gabarit les met : un message de réflexion, puis un message de texte ou un message par appel (nom, puis
    JSON), puis la fin d'échantillonnage. La frontière réflexion / suite vient du découpage d'Ollama (le texte brut ne
    la porte plus) ; les noms et le JSON de chaque appel se lisent dans le texte même."""
    g = tok.ids.__getitem__
    ids, brut = ids_bruts(tok, morceaux), "".join(morceaux)
    bords = [0]
    for m in morceaux:
        bords.append(bords[-1] + len(m))

    def jeton_a(position: int) -> int:
        if position not in bords:
            raise AssertionError(f"pas de frontière de jeton au caractère {position}")
        return bords.index(position)

    reflexion = ollama.get("thinking") or ""
    assert brut.startswith(reflexion)
    k, base = jeton_a(len(reflexion)), len(reflexion)
    sortie = [g("<|message_model|>"), g("<|content_thinking|>")] + ids[:k] + [g("<|end_message|>")]
    if ollama.get("tool_calls"):
        for appel in ollama["tool_calls"]:
            nom = appel["function"]["name"]
            assert brut.startswith(nom, base), (nom, brut[base:base + 40])
            k_nom = jeton_a(base + len(nom))
            _, fin = json.JSONDecoder().raw_decode(brut, base + len(nom))
            k_fin = jeton_a(fin)
            sortie += ([g("<|message_model|>")] + ids[k:k_nom] + [g("<|content_invoke_tool_json|>")] + ids[k_nom:k_fin]
                       + [g("<|end_message|>")])
            k, base = k_fin, fin
        assert base == len(brut), brut[base:]
    else:
        sortie += [g("<|message_model|>"), g("<|content_text|>")] + ids[k:] + [g("<|end_message|>")]
    return sortie + [g("<|content_model_end_sampling|>")]


def rejouer(analyseur, prompt: str, outils, ids: list[int]) -> list[tuple[int, str, object]]:
    """Jetons un par un → [(rang du jeton, genre, valeur)] ; rang len(ids) pour ce que rend finir()."""
    d = analyseur.decoupeur(prompt, outils)
    evenements = []
    for n, i in enumerate(ids):
        evenements += [(n, genre, valeur) for genre, valeur in d.ajouter(i)]
    return evenements + [(len(ids), genre, valeur) for genre, valeur in d.finir()]


def resume(evenements) -> tuple[str, str, list]:
    texte = "".join(v for _, g, v in evenements if g == "texte")
    reflexion = "".join(v for _, g, v in evenements if g == "reflexion")
    return texte, reflexion, [(v["name"], v["arguments"]) for _, g, v in evenements if g == "outil"]


def attendu(ollama: dict) -> tuple[str, str, list]:
    return (ollama.get("content") or "", ollama.get("thinking") or "",
            [(t["function"]["name"], t["function"]["arguments"]) for t in ollama.get("tool_calls") or []])


def vers_openai(messages: list[dict]) -> list[dict]:
    """Messages d'Ollama → ceux qu'agent/strata.ts envoie au moteur : identifiant à chaque appel, arguments en JSON,
    résultat d'outil relié par tool_call_id."""
    sortie, attente, n = [], [], 0
    for m in messages:
        if m["role"] == "assistant":
            appels = []
            for c in m.get("tool_calls") or []:
                n += 1
                attente.append((f"call_{n}", c["function"]["name"]))
                appels.append({"id": f"call_{n}", "type": "function", "function": {
                    "name": c["function"]["name"], "arguments": json.dumps(c["function"]["arguments"])}})
            x = {"role": "assistant", "content": m.get("content") or ""}
            if m.get("thinking"):
                x["reasoning_content"] = m["thinking"]
            if appels:
                x["tool_calls"] = appels
            sortie.append(x)
        elif m["role"] == "tool":
            k = next((k for k, (_, nom) in enumerate(attente) if nom == m.get("tool_name")), 0)
            sortie.append({"role": "tool", "tool_call_id": attente.pop(k)[0], "content": m.get("content") or ""})
        else:
            sortie.append({"role": m["role"], "content": m.get("content") or ""})
    return sortie


def kwargs_strata(think) -> dict:
    """chat_template_kwargs qu'agent/strata.ts tire de « think » (Ollama)."""
    if think is False:
        return {"enable_thinking": False}
    if think is None:
        return {}
    return {"enable_thinking": True, **({"reasoning_effort": think} if isinstance(think, str) else {})}


class _Muet:
    """Générateur qui ne doit pas servir (prompt rendu seulement), ou qui récite des identifiants."""
    nom, chemin_modele, reutilises = "essai", "/essai.gguf", 0

    def __init__(self, contexte: int = 1 << 20, ids: list[int] | None = None):
        self.contexte, self.ids, self.appels = contexte, ids or [], 0

    def generer(self, ids, max_jetons, ech, arret):
        self.appels += 1
        yield from self.ids[:max_jetons]


def serveur(famille: str) -> Serveur:
    meta, tok, analyseur, gabarit = modele_r0(famille)
    return Serveur(_Muet(), tok, gabarit, meta, analyseur)


def prompt_moteur(famille: str, messages: list[dict], outils, think) -> str:
    """Le prompt que rend le moteur pour une requête de Lumen (passée par agent/strata.ts)."""
    corps = {"messages": vers_openai(messages), "chat_template_kwargs": kwargs_strata(think)}
    if outils:
        corps["tools"] = outils
    return serveur(famille).prompt(corps)


def _port_libre() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# ---------- 1. registre

class TestRegistre(unittest.TestCase):
    def test_modeles_de_l_utilisateur(self):
        vus = 0
        for nom, empreinte, famille in [(n, e, f) for n, e, f in R0.values()] + [
                (n, e, f) for e, (n, f) in AUTRES.items()]:
            with self.subTest(nom):
                fichiers = sorted(BLOBS.glob(f"sha256-{empreinte}*"))
                if not fichiers:
                    self.skipTest(f"{nom} absent")
                self.assertEqual(outils_appel.famille(entete(str(fichiers[0]))), famille)
                vus += 1
        for nom, chemin in (("Flash-Next", FLASH_NEXT), ("CYBER-FROST", CYBER_FROST)):
            with self.subTest(nom):
                if not chemin.exists():
                    self.skipTest(f"{nom} absent")
                meta = entete(str(chemin))
                tok = Tokeniseur(meta)
                a = outils_appel.analyseur(meta, tok)
                self.assertEqual(a.famille, "qwen35")
                # Comme avant le registre : arrêt sur <|im_end|> et <|endoftext|>, instantanés avant <|im_start|>
                self.assertEqual(a.arrets, {tok.ids["<|im_end|>"], tok.ids["<|endoftext|>"]})
                self.assertEqual(a.debut_reponse, tok.ids["<|im_start|>"])
                vus += 1
        if not vus:                                # chaque sous-test a sauté : rien à vérifier sur cette machine
            self.skipTest("aucun modèle de l'utilisateur sur cette machine")

    def test_arrets_et_frontieres(self):
        for famille, debut, arrets in [
            ("qwen35", "<|im_start|>", {"<|im_end|>", "<|endoftext|>"}),
            ("qwen2", "<|im_start|>", {"<|im_end|>", "<|endoftext|>", "<|im_start|>"}),
            ("llama", "<|start_header_id|>", {"<|eot_id|>", "<|eom_id|>", "<|end_of_text|>"}),
            ("gemma4", "<|turn>", {"<eos>", "<turn|>", "<|tool_response>"}),
            ("inkling2", "<|end_message|>", {"<|content_model_end_sampling|>", "<|message_user|>"}),
        ]:
            with self.subTest(famille):
                _, tok, a, _ = modele_r0(famille)
                self.assertEqual(a.debut_reponse, tok.ids[debut])
                self.assertLessEqual({tok.ids[j] for j in arrets}, a.arrets)
                self.assertIn(entete(blob(R0[famille][1]))["tokenizer.ggml.eos_token_id"], a.arrets)

    def test_miniatures_de_la_fabrique(self):
        """Les gabarits maison (structure des jetons de chaque famille) : la famille se reconnaît sans vrai modèle."""
        for arch, famille, reglages in [
            ("llama", "llama3", {}), ("qwen2", "qwen2", {}), ("qwen3", "qwen2", {}), ("qwen3moe", "qwen2", {}),
            ("qwen35", "qwen35", {}), ("gemma4", "gemma4", {}), ("inkling2_loop", "inkling2", {}),
            ("qwen4exp", "qwen35", {"couches": 1, "intervalle": 4, "couches_ple": ()}),
        ]:
            with self.subTest(arch):
                plan = F.planifier(arch, "Q8_0", gabarit="maison", **reglages)
                meta = {cle: v.valeur for cle, v in plan.meta.items()}
                self.assertEqual(outils_appel.famille(meta), famille)

    def test_sans_en_tete(self):
        """En-tête vide et tokeniseur minimal (tests/test_cache_variable.py) : qwen35, comme le moteur historique."""
        class Tok:
            ids = {"<|im_end|>": 1, "<|endoftext|>": 2}

        a = outils_appel.analyseur({}, Tok())
        self.assertEqual((a.famille, a.arrets, a.debut_reponse), ("qwen35", {1, 2}, None))

    def test_inscrire(self):
        meta = {"tokenizer.ggml.tokens": ["<|im_start|>", "<|essai|>"]}
        self.assertEqual(outils_appel.famille(meta), "qwen2")
        outils_appel.inscrire("essai", lambda m, jetons: "<|essai|>" in jetons,
                              "lumen_moteur.outils_appel.llama3:Llama3", avant="qwen2")
        try:
            self.assertEqual([f for f, _, _ in outils_appel.REGISTRE][-2:], ["essai", "qwen2"])
            self.assertEqual(outils_appel.famille(meta), "llama3")
        finally:
            del outils_appel.REGISTRE[[f for f, _, _ in outils_appel.REGISTRE].index("essai")]


# ---------- 2. relevés R0 : brut → ce qu'Ollama en tirait

class TestRelevesR0(unittest.TestCase):
    def verifier_famille(self, famille: str):
        meta, tok, analyseur, _ = modele_r0(famille)
        cas = releve(famille)["cas"]
        self.assertEqual(len(cas), 10)
        for c in cas:
            with self.subTest(c["id"]):
                self.assertEqual("".join(c["brut_jetons"]), c["brut"])
                if famille == "inkling2":
                    ids = remettre_controles_inkling2(tok, c["brut_jetons"], c["ollama"])
                    self.assertEqual(len(ids), c["generate"]["eval_count"])    # autant de jetons que chez Ollama
                else:
                    ids = ids_bruts(tok, c["brut_jetons"])
                    self.assertEqual(len(ids), c["generate"]["eval_count"] - 1)  # le jeton d'arrêt n'est pas relevé
                    self.assertEqual(tok.decoder(ids), c["brut"])
                outils = OUTILS if c["outils"] else None
                evenements = rejouer(analyseur, c["prompt"], outils, ids)
                texte, reflexion, appels = resume(evenements)
                contenu, pensee, appels_ollama = attendu(c["ollama"])
                if c["coherent"]:
                    self.assertEqual(texte, contenu)
                    self.assertEqual(reflexion, pensee)
                    self.assertEqual(appels, appels_ollama)
                else:
                    # Ollama a tiré une autre génération que celle de /api/generate (R0 : « coherent » faux) : on
                    # compare ce que les deux ont en commun
                    self.assertEqual(appels, appels_ollama)
                    if contenu in c["brut"]:
                        self.assertEqual(texte, contenu)
                    else:                               # JSON illisible chez les deux : tout est du texte
                        self.assertEqual((texte, appels), (c["brut"], []))
                    self.assertEqual(bool(reflexion), bool(pensee))
                # Flux : un appel sort au jeton qui le referme, jamais avant ; rien de lui n'est montré en texte
                for n, genre, _ in evenements:
                    if genre == "outil" and n < len(ids):
                        self.assertTrue(tok.decoder(ids[:n + 1]).endswith(FERMETURE[famille]), n)
                if appels_ollama:
                    self.assertNotIn("texte", {g for _, g, _ in evenements})

    def test_qwen35(self):
        self.verifier_famille("qwen35")

    def test_qwen2(self):
        self.verifier_famille("qwen2")

    def test_llama(self):
        self.verifier_famille("llama")

    def test_gemma4(self):
        self.verifier_famille("gemma4")

    def test_inkling2(self):
        self.verifier_famille("inkling2")

    def test_rien_d_un_appel_llama_avant_sa_fin(self):
        """Llama 3 : l'objet est retenu jusqu'à sa dernière accolade (« { » seul ne dit pas si c'est un appel)."""
        _, tok, analyseur, _ = modele_r0("llama")
        c = next(c for c in releve("llama")["cas"] if c["id"] == "liste")
        ids = ids_bruts(tok, c["brut_jetons"])
        evenements = rejouer(analyseur, c["prompt"], OUTILS, ids)
        self.assertEqual([(n, g) for n, g, _ in evenements], [(len(ids) - 1, "outil")])


# ---------- 3. formats fabriqués, avec les vrais tokeniseurs

class TestFormats(unittest.TestCase):
    def decouper(self, famille: str, sortie: str, outils=OUTILS, prompt: str = "") -> tuple[str, str, list]:
        _, tok, analyseur, _ = modele_r0(famille)
        return resume(rejouer(analyseur, prompt, outils, tok.encoder(sortie)))

    def test_qwen2_tool_call_json(self):
        sortie = ('Je regarde.\n\n<tool_call>\n{"name": "list_dir", "arguments": {"path": "~/Bureau"}}\n</tool_call>\n'
                  '<tool_call>\n{"name": "read_file", "arguments": "{\\"path\\": \\"a.txt\\"}"}\n</tool_call>')
        self.assertEqual(self.decouper("qwen2", sortie), ("Je regarde.", "", [
            ("list_dir", {"path": "~/Bureau"}), ("read_file", {"path": "a.txt"})]))
        # « parameters » au lieu d'« arguments », appel non refermé à la fin : tenté quand même
        self.assertEqual(self.decouper("qwen2", '<tool_call>\n{"name": "list_dir", "parameters": {"path": "."}}'),
                         ("", "", [("list_dir", {"path": "."})]))
        # JSON illisible : rendu en texte, comme qwen35 pour un XML illisible
        self.assertEqual(self.decouper("qwen2", '<tool_call>\n{"name": "list_dir", "arguments": {path}}\n</tool_call>'),
                         ('\n{"name": "list_dir", "arguments": {path}}\n', "", []))
        # Bloc ```json``` sans <tool_call> (Qwen2.5-Coder, R0) : du texte
        bloc = '```json\n{"name": "list_dir", "arguments": {"path": "~"}}\n```'
        self.assertEqual(self.decouper("qwen2", bloc), (bloc, "", []))

    def test_llama3(self):
        deux = '{"name":"list_dir","parameters":{"path":"a"}};{"name":"read_file","arguments":{"path":"b"}}'
        self.assertEqual(self.decouper("llama", deux), ("", "", [("list_dir", {"path": "a"}),
                                                                  ("read_file", {"path": "b"})]))
        # Accolades et guillemets échappés DANS une chaîne : l'objet ne se referme pas trop tôt
        ecrire = '{"name": "write_file", "parameters": {"path": "x.py", "content": "d = {\\"a\\": 1}\\n"}}'
        self.assertEqual(self.decouper("llama", ecrire)[2],
                         [("write_file", {"path": "x.py", "content": 'd = {"a": 1}\n'})])
        # <|python_tag|> (Llama 3.1), même après du texte
        balise = 'Je liste.<|python_tag|>{"name": "list_dir", "parameters": {"path": "~"}}'
        self.assertEqual(self.decouper("llama", balise), ("Je liste.", "", [("list_dir", {"path": "~"})]))
        # Ce qui n'est pas un appel : JSON d'un autre genre, outil inconnu, texte d'abord, pas d'outils proposés
        for sortie, outils in [('{"resultat": 391}', OUTILS), ('{"name": "effacer_tout", "parameters": {}}', OUTILS),
                               ('Voici : {"name": "list_dir", "parameters": {"path": "~"}}', OUTILS),
                               ('{"name": "list_dir", "parameters": {"path": "~"}}', None)]:
            with self.subTest(sortie):
                self.assertEqual(self.decouper("llama", sortie, outils), (sortie, "", []))
        # Objet jamais refermé : du texte à la fin, rien avant
        self.assertEqual(self.decouper("llama", '{"name": "list_dir", "parameters": {"path"'),
                         ('{"name": "list_dir", "parameters": {"path"', "", []))

    def test_gemma4_arguments(self):
        self.assertEqual(lire_appel_gemma4('call:f{n:3,x:-1.5,ok:true,rien:null,l:[<|"|>a<|"|>,2],'
                                           'o:{k:<|"|>v, w : {}<|"|>},vide:{}}'),
                         {"name": "f", "arguments": {"n": 3, "x": -1.5, "ok": True, "rien": None, "l": ["a", 2],
                                                     "o": {"k": "v, w : {}"}, "vide": {}}})
        self.assertEqual(lire_appel_gemma4("call:list_dir{}"), {"name": "list_dir", "arguments": {}})
        for illisible in ('call:f{path:<|"|>a}', "call:f{a:1", "call:{a:1}", 'call:f{a:1} reste'):
            self.assertIsNone(lire_appel_gemma4(illisible), illisible)
        sortie = '<|tool_call>call:run_command{command:<|"|>echo "a\\b"\nfin<|"|>,cwd:<|"|>~<|"|>}<tool_call|>'
        self.assertEqual(self.decouper("gemma4", sortie)[2],
                         [("run_command", {"command": 'echo "a\\b"\nfin', "cwd": "~"})])
        # Appel illisible : en texte ; appel non refermé : tenté à la fin
        self.assertEqual(self.decouper("gemma4", '<|tool_call>call:f{a:<|"|>x}<tool_call|>'),
                         ('call:f{a:<|"|>x}', "", []))
        self.assertEqual(self.decouper("gemma4", '<|tool_call>call:list_dir{path:<|"|>~<|"|>}')[2],
                         [("list_dir", {"path": "~"})])

    def test_gemma4_canal(self):
        # think false : le prompt referme un canal vide, la réponse est du texte
        self.assertEqual(self.decouper("gemma4", "Canberra.", prompt="<|turn>model\n<|channel>thought\n<channel|>"),
                         ("Canberra.", "", []))
        # Canal laissé ouvert par le prompt (avec ou sans la ligne du nom)
        self.assertEqual(self.decouper("gemma4", "Je pense.<channel|>Canberra.", prompt="<|channel>thought\n"),
                         ("Canberra.", "Je pense.", []))
        self.assertEqual(self.decouper("gemma4", "thought\nJe pense.<channel|>Canberra.", prompt="<|channel>"),
                         ("Canberra.", "Je pense.", []))
        # Canal refermé sans retour à la ligne : réflexion vide
        self.assertEqual(self.decouper("gemma4", "<|channel>thought<channel|>Canberra."), ("Canberra.", "", []))

    def test_inkling2(self):
        debut = "<|message_model|><|content_thinking|>Je réfléchis.<|end_message|>"
        self.assertEqual(self.decouper("inkling2", debut + "<|message_model|><|content_text|>Canberra.<|end_message|>"
                                       "<|content_model_end_sampling|>"), ("Canberra.", "Je réfléchis.", []))
        # JSON sans nom : celui de l'en-tête ; « arguments » accepté
        sans_nom = (debut + '<|message_model|>list_dir<|content_invoke_tool_json|>{"arguments":{"path":"~"}}'
                    '<|end_message|>')
        self.assertEqual(self.decouper("inkling2", sans_nom), ("", "Je réfléchis.", [("list_dir", {"path": "~"})]))
        # JSON illisible : en texte ; appel non refermé : tenté à la fin
        illisible = '<|message_model|>f<|content_invoke_tool_json|>{"name":"f",<|end_message|>'
        self.assertEqual(self.decouper("inkling2", illisible), ('{"name":"f",', "", []))
        ouvert = '<|message_model|>list_dir<|content_invoke_tool_json|>{"name":"list_dir","args":{"path":"."}}'
        self.assertEqual(self.decouper("inkling2", ouvert)[2], [("list_dir", {"path": "."})])

    def test_qwen2_fermeture_isolee(self):
        """Un « </tool_call> » de trop ne relit pas le dernier appel. (qwen35 garde le comportement historique, qui le
        double : voir outils_appel/qwen35.py.)"""
        sortie = '<tool_call>\n{"name": "list_dir", "arguments": {"path": "~"}}\n</tool_call></tool_call>'
        self.assertEqual(self.decouper("qwen2", sortie), ("", "", [("list_dir", {"path": "~"})]))


# ---------- 4. réflexion : think → variables du gabarit

class TestReflexion(unittest.TestCase):
    def test_demande(self):
        self.assertEqual(_reflexion_demandee({}, {"enable_thinking": True, "reasoning_effort": "medium"}),
                         (True, "medium"))
        self.assertEqual(_reflexion_demandee({"think": "low"}, {}), (True, "low"))
        self.assertEqual(_reflexion_demandee({"think": False}, {}), (False, None))
        self.assertEqual(_reflexion_demandee({"reasoning_effort": "high"}, {}), (True, "high"))
        self.assertEqual(_reflexion_demandee({"think": "low"}, {"enable_thinking": False}), (False, None))
        self.assertEqual(_reflexion_demandee({}, {}), (None, None))

    def test_prompts_d_ollama(self):
        """Mêmes prompts qu'Ollama (R0, `_debug_render_only`) pour la même requête de Lumen, réflexion comprise."""
        for famille in ("inkling2", "gemma4", "qwen35"):
            for c in releve(famille)["cas"]:
                with self.subTest(f"{famille}/{c['id']}"):
                    nous = prompt_moteur(famille, c["messages"], OUTILS if c["outils"] else None, c["think"])
                    ollama = c["prompt"]
                    if famille == "gemma4":
                        ollama = "<bos>" + ollama              # Ollama laisse <bos> au tokeniseur, le gabarit l'écrit
                    if famille == "qwen35" and c["outils"]:
                        # Ollama range les clés de chaque outil à sa façon (« required » avant « properties ») : on
                        # compare tout sauf la liste des outils
                        coupe = lambda p: re.sub(r"<tools>.*?</tools>", "<tools/>", p, flags=re.S)  # noqa: E731
                        nous, ollama = coupe(nous), coupe(ollama)
                    self.assertEqual(nous, ollama)

    def test_niveaux(self):
        question = [{"role": "user", "content": "Bonjour"}]
        # Qwen3.8 : niveaux du gabarit (true = xhigh, consigne en tête)
        p = {t: prompt_moteur("qwen35", question, None, t) for t in (None, True, False, "low", "medium", "high")}
        self.assertTrue(p[False].endswith("<think>\n\n</think>\n\n"))
        self.assertTrue(p["medium"].endswith("<think>\n") and "Reasoning effort" not in p["medium"])
        for t in (None, True, "high"):
            self.assertIn("Reasoning effort is set to xhigh", p[t])
        self.assertIn("Reasoning effort is set to low", p["low"])
        # Gemma 4 : réfléchit sans consigne (comme Ollama) ; false l'en empêche ; un niveau vaut « oui »
        p = {t: prompt_moteur("gemma4", question, None, t) for t in (None, True, False, "high")}
        for t in (None, True, "high"):
            self.assertIn("<|think|>", p[t])
            self.assertTrue(p[t].endswith("<|turn>model\n"))
        self.assertNotIn("<|think|>", p[False])
        self.assertTrue(p[False].endswith("<|turn>model\n<|channel>thought\n<channel|>"))
        gemma = json.loads(next(MESURES.glob("ollama-hf.co_HauhauCS_Gemma4-26B*.json")).read_text(encoding="utf-8"))
        court = next(t for t in REFERENCE.TESTS if t["id"] == "court")              # relevé avec think false
        self.assertEqual(prompt_moteur("gemma4", court["messages"], None, False),
                         "<bos>" + gemma["prompts_rendus"]["court"])
        # Inkling 2 : reasoning_effort seulement ; false → « none » (0)
        for t, valeur in ((None, "0.9"), (True, "0.9"), (False, "0"), ("low", "0.2"), ("medium", "0.7"),
                          ("high", "0.9")):
            self.assertIn(f"Thinking effort level: {valeur}<|end_message|>",
                          prompt_moteur("inkling2", question, None, t))
        # Qwen2.5 et Llama 3 : pas de réflexion, think ne change rien
        for famille in ("qwen2", "llama"):
            prompts = {prompt_moteur(famille, question, OUTILS, t) for t in (None, True, False, "medium")}
            self.assertEqual(len(prompts), 1, famille)


# ---------- 5. le serveur en flux, avec un modèle non Qwen

class TestFlux(unittest.TestCase):
    def requete(self, famille: str, cas: str, flux: bool):
        meta, tok, analyseur, gabarit = modele_r0(famille)
        c = next(c for c in releve(famille)["cas"] if c["id"] == cas)
        if famille == "inkling2":
            ids = remettre_controles_inkling2(tok, c["brut_jetons"], c["ollama"])
        else:
            ids = ids_bruts(tok, c["brut_jetons"]) + [min(analyseur.arrets)]
        port = _port_libre()
        http = servir(Serveur(_Muet(ids=ids), tok, gabarit, meta), port=port)
        try:
            corps = {"messages": vers_openai(c["messages"]), "tools": OUTILS, "stream": flux,
                     "chat_template_kwargs": kwargs_strata(c["think"])}
            req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                         data=json.dumps(corps).encode(), headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as r:
                corps_reponse = r.read().decode()
        finally:
            http.shutdown()
            http.server_close()
        return c, corps_reponse

    def test_sse(self):
        for famille, cas in (("gemma4", "deux_appels"), ("inkling2", "reflexion_max"), ("llama", "ecrire")):
            with self.subTest(famille):
                c, corps = self.requete(famille, cas, True)
                reflexion, texte, appels, fin = "", "", [], None
                for ligne in corps.splitlines():
                    if not ligne.startswith("data:") or ligne == "data: [DONE]":
                        continue
                    for choix in json.loads(ligne[5:])["choices"]:
                        d = choix["delta"]
                        reflexion += d.get("reasoning_content") or ""
                        texte += d.get("content") or ""
                        appels += [(a["function"]["name"], json.loads(a["function"]["arguments"]))
                                   for a in d.get("tool_calls") or []]
                        fin = choix["finish_reason"] or fin
                self.assertEqual((texte, reflexion, appels), attendu(c["ollama"]))
                self.assertEqual(fin, "tool_calls")

    def test_reponse_unique(self):
        c, corps = self.requete("gemma4", "reprise", False)
        message = json.loads(corps)["choices"][0]["message"]
        contenu, pensee, _ = attendu(c["ollama"])
        self.assertEqual((message["content"], message["reasoning_content"]), (contenu, pensee))
        self.assertNotIn("tool_calls", message)


# ---------- 6. contrat d'erreur : prompt plus long que le contexte

class TestContexte(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        plan = F.planifier("qwen35", "Q8_0", gabarit="maison")
        cls.meta = {cle: v.valeur for cle, v in plan.meta.items()}
        cls.tok = Tokeniseur(cls.meta)

    def poster(self, gen: _Muet, corps: dict) -> tuple[int, dict | str]:
        port = _port_libre()
        http = servir(Serveur(gen, self.tok, Gabarit(self.meta), self.meta), port=port)
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(corps).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, r.read().decode()
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())
        finally:
            http.shutdown()
            http.server_close()

    def test_prompt_trop_long(self):
        long = {"messages": [{"role": "user", "content": "Bonjour, ça va ? " * 40}]}
        for flux in (False, True):
            with self.subTest(flux=flux):
                gen = _Muet(contexte=64, ids=[self.tok.ids["<|im_end|>"]])
                code, rep = self.poster(gen, {**long, "stream": flux})
                self.assertEqual(code, 400)                         # même en flux : avant toute réponse
                erreur = rep["error"]
                # src/chat.ts (isContextFull) reconnaît ce libellé
                self.assertRegex(erreur["message"], r"(?i)invalid tool call arguments|unexpected end of JSON|"
                                                    r"exceeds the available context size")
                self.assertIn("exceeds the available context size", erreur["message"])
                self.assertEqual((erreur["type"], erreur["n_ctx"]), ("exceed_context_size_error", 64))
                self.assertGreater(erreur["n_prompt_tokens"], 64)
                self.assertEqual(gen.appels, 0)                     # rien n'a été généré

    def test_prompt_qui_tient(self):
        gen = _Muet(contexte=4096, ids=self.tok.encoder("Salut.<|im_end|>"))
        code, rep = self.poster(gen, {"messages": [{"role": "user", "content": "Bonjour"}]})
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(rep)["choices"][0]["message"]["content"], "Salut.")

    def test_limite(self):
        """Le prompt doit laisser au moins un jeton de réponse : len(prompt) == contexte est refusé (llama-server)."""
        corps = {"messages": [{"role": "user", "content": "Bonjour"}]}
        n = len(self.tok.encoder(Serveur(_Muet(), self.tok, Gabarit(self.meta), self.meta).prompt(corps)))
        self.assertEqual(self.poster(_Muet(contexte=n), corps)[0], 400)
        self.assertEqual(self.poster(_Muet(contexte=n + 1, ids=[self.tok.ids["<|im_end|>"]]), corps)[0], 200)


# ---------- 7. gabarit

class TestGabarit(unittest.TestCase):
    def rendre(self, source: str, **variables) -> str:
        return Gabarit({"tokenizer.chat_template": source}).rendre(variables.pop("messages", []), **variables)

    def test_generation(self):
        source = ("{%- for m in messages -%}{%- if m.role == 'assistant' -%}{%- generation -%}[{{ m.content }}]"
                  "{%- endgeneration -%}{%- else -%}<{{ m.content }}>{%- endif -%}{%- endfor -%}")
        self.assertEqual(self.rendre(source, messages=[{"role": "user", "content": "a"},
                                                       {"role": "assistant", "content": "b"}]), "<a>[b]")

    def test_tojson(self):
        valeur = "{{ {'b': 1, 'a': [1, 'é<']} | tojson(sort_keys=true, separators=(',', ':')) }}"
        self.assertEqual(self.rendre(valeur), '{"a":[1,"é<"],"b":1}')
        self.assertEqual(self.rendre("{{ {'b': 1, 'a': 2} | tojson }}"), '{"b": 1, "a": 2}')     # comme avant
        self.assertEqual(self.rendre("{{ {'a': 1} | tojson(indent=2) }}"), '{\n  "a": 1\n}')

    def test_boucles(self):
        self.assertEqual(self.rendre("{%- for i in range(5) -%}{%- if i == 2 -%}{%- break -%}{%- endif -%}{{ i }}"
                                     "{%- endfor -%}"), "01")

    def test_vrai_gabarit_inkling2(self):
        meta, _, _, gabarit = modele_r0("inkling2")
        self.assertIn("generation", meta["tokenizer.chat_template"])
        texte = gabarit.rendre([{"role": "system", "content": "Tu es Lumen."}, {"role": "user", "content": "Salut"},
                                {"role": "assistant", "content": "Bonjour !", "reasoning_content": "Il salue."}])
        self.assertEqual(texte, "<|message_system|><|content_text|>Tu es Lumen.<|end_message|>"
                                "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>"
                                "<|message_user|><|content_text|>Salut<|end_message|>"
                                "<|message_model|><|content_thinking|>Il salue.<|end_message|>"
                                "<|message_model|><|content_text|>Bonjour !<|end_message|>"
                                "<|content_model_end_sampling|>")


if __name__ == "__main__":
    unittest.main()
