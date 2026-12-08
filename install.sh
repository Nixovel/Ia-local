#!/usr/bin/env bash
# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
# ──────────────────────────────────────────────────────────────────────────────
#  Installateur de Lumen — macOS et Linux (Windows : install.ps1)
#
#  Une commande installe tout :
#    curl -fsSL https://raw.githubusercontent.com/Nixovel/Ia-local/main/install.sh | bash
#  ou, depuis le dossier du dépôt :  ./install.sh
#
#  Étapes : machine → Lumen → Node.js (portable) → moteur de Lumen (Mac à puce Apple : Python et MLX dans
#           moteur/.venv ; Linux : Python et ggml, sur le processeur) → modèle conseillé pour cette machine (la seule
#           question : tapez « oui ») → dépendances et construction → téléchargement du modèle → vérification →
#           commande « lumen » et raccourcis → lancement.
#  Le modèle conseillé dépend de la mémoire et de la place sur le disque : le plus capable qui reste fluide ici, dans une
#  famille que le moteur lit sur ce système (catalogue de Lumen : src/lib/catalogue-moteur.json, conseil :
#  scripts/conseil-modele.mjs). « liste » ou un numéro en choisit un autre. Il est téléchargé par le moteur
#  (python -m lumen_moteur.telechargement : empreinte SHA-256 vérifiée, reprise après coupure, rangé dans
#  ~/.lumen/modeles, préparé tout seul) : il est prêt dans Lumen sans rien régler.
#  Relançable à volonté : ce qui est déjà en place est gardé, un téléchargement coupé reprend là où il s'était arrêté.
#  Aucun mot de passe administrateur : tout s'installe dans votre dossier personnel.
#
#  Options :
#    --dry-run      à blanc : montre ce qui serait fait, sans rien installer, écrire ni télécharger (ou LUMEN_DRY_RUN=1)
#    --modele       seulement le choix et le téléchargement du modèle (c'est ce que fait « lumen modele »)
#    --help         cette aide
#    Avec curl :    curl -fsSL …/install.sh | bash -s -- --dry-run
#  Variables d'environnement :
#    LUMEN_REPO=compte/depot   dépôt GitHub à installer      LUMEN_BRANCH=main     branche
#    LUMEN_HOME=~/.lumen       dossier d'installation        LUMEN_NO_MODEL=1      ne pas proposer de modèle
#    LUMEN_NO_LAUNCH=1         ne pas lancer Lumen à la fin   LUMEN_NO_SHORTCUTS=1  ni raccourci ni commande « lumen »
#    LUMEN_PYTHON=/chemin/python3   Python 3.12 à 3.15 à utiliser pour le moteur (sinon trouvé ou installé tout seul)
#    LUMEN_MODELES_DIRS        autres dossiers de modèles, « : » entre deux (~/modeles-geants:~/modeles-ia) ; les
#                              téléchargements vont dans ~/.lumen/modeles
#  À blanc seulement (essais) : LUMEN_SIMULER_SYSTEME=mac|linux, LUMEN_SIMULER_MEMOIRE_GO=16,
#    LUMEN_SIMULER_LIBRE_GO=200 : le conseil comme sur cette machine-là
# ──────────────────────────────────────────────────────────────────────────────
set -euo pipefail

REPO="${LUMEN_REPO:-Nixovel/Ia-local}"
BRANCH="${LUMEN_BRANCH:-main}"
LUMEN_HOME="${LUMEN_HOME:-$HOME/.lumen}"
NODE_LINE="v24" # Node.js LTS installé si besoin

# Python portable (python-build-standalone, compilé par Astral) installé dans ~/.lumen/python si aucun Python
# 3.12 à 3.15 ne convient déjà. Même version sur Mac, Linux et Windows (install.ps1). Empreintes relevées dans le fichier
# SHA256SUMS officiel de la publication 20261110 : le fichier téléchargé doit être exactement celui-ci.
#   Mac à puce Apple   aarch64-apple-darwin        Linux ARM64   aarch64-unknown-linux-gnu (59 041 869 octets)
#   Linux x86-64       x86_64-unknown-linux-gnu (77 155 083 octets)
PY_PUBLICATION="20261110"
PY_VERSION="3.13.18"

# Les modèles proposés (dépôt et révision figés, fichiers, octets, SHA-256) sont ceux du catalogue de Lumen,
# src/lib/catalogue-moteur.json, le même que l'interface ; scripts/conseil-modele.mjs y choisit celui de cette machine.

bold=$'\033[1m'; amber=$'\033[38;5;215m'; green=$'\033[32m'; red=$'\033[31m'; dim=$'\033[2m'; reset=$'\033[0m'
[ -t 1 ] || { bold=; amber=; green=; red=; dim=; reset=; }
step() { printf '\n%s▸ %s%s\n' "$amber$bold" "$1" "$reset"; }
ok() { printf '  %s✓%s %s\n' "$green" "$reset" "$1"; }
info() { printf '  %s%s%s\n' "$dim" "$1" "$reset"; }
warn() { printf '  %s!%s %s\n' "$amber" "$reset" "$1"; }
die() { printf '\n  %s✗ %s%s\n\n' "$red" "$1" "$reset" >&2; exit 1; }
has() { command -v "$1" >/dev/null 2>&1; }
# Barre de progression seulement dans un terminal (sinon des centaines de lignes dans les journaux)
PROGRESS="-s"
[ -t 2 ] && PROGRESS="--progress-bar"
export npm_config_update_notifier=false npm_config_fund=false npm_config_audit=false

aide() { sed -n '3,/^set -euo pipefail$/p' "${BASH_SOURCE[0]:-$0}" 2>/dev/null | sed '$d' | sed 's/^# \{0,1\}//' || true; }

DRY=0
MODE=complet
for arg in "$@"; do
  case "$arg" in
    --dry-run | --a-blanc) DRY=1 ;;
    --modele | --modèle) MODE=modele ;;
    -h | --help) aide; exit 0 ;;
    *) die "Option inconnue : $arg (voir ./install.sh --help)" ;;
  esac
done
[ "${LUMEN_DRY_RUN:-}" = 1 ] && DRY=1

# À blanc : chaque action qui changerait quelque chose est seulement décrite
would() { printf '  %s[à blanc]%s %s\n' "$dim" "$reset" "$1"; }
run() { if [ "$DRY" = 1 ]; then would "$*"; else "$@"; fi; }

# Question à laquelle il faut répondre « oui » pour de vrai : Entrée, « non » ou pas de terminal valent non.
# Lue sur le terminal même quand le script arrive par « curl | bash ». Code 2 : pas de terminal pour demander.
ask_oui() {
  local answer=""
  { printf '  %s %s[oui/Non]%s ' "$1" "$dim" "$reset" >/dev/tty; } 2>/dev/null || return 2
  read -r answer </dev/tty 2>/dev/null || answer=""
  case "$(printf '%s' "$answer" | tr '[:upper:]' '[:lower:]')" in o | oui | y | yes) return 0 ;; *) return 1 ;; esac
}

sha256_de() { if has sha256sum; then sha256sum "$1" | awk '{print $1}'; else shasum -a 256 "$1" | awk '{print $1}'; fi; }
en_clair() { case "$1" in "$HOME"/*) printf '~/%s' "${1#"$HOME"/}" ;; *) printf '%s' "$1" ;; esac; } # chemin affiché avec « ~ »

printf '\n%s  Lumen%s — installation de votre interface IA locale\n' "$amber$bold" "$reset"
printf '%s  par Nixovel · https://github.com/Nixovel/Ia-local · © 2026, tous droits réservés%s\n' "$dim" "$reset"
[ "$DRY" = 1 ] && printf '\n  %sMode à blanc : rien ne sera installé, écrit ni téléchargé.%s\n' "$amber" "$reset"

# ── 1. Machine ────────────────────────────────────────────────────────────────
step "Votre ordinateur"
case "$(uname -s)" in
  Darwin) OS=darwin; MACOS_VERSION="$(sw_vers -productVersion 2>/dev/null || echo 0)"; OS_NAME="macOS $MACOS_VERSION" ;;
  Linux) OS=linux; MACOS_VERSION=0; OS_NAME="$( (. /etc/os-release 2>/dev/null && echo "$PRETTY_NAME") || echo Linux)" ;;
  *) die "Système non pris en charge : $(uname -s). Sous Windows, utilisez install.ps1." ;;
esac
case "$(uname -m)" in
  arm64 | aarch64) ARCH=arm64 ;;
  x86_64 | amd64) ARCH=x64 ;;
  *) die "Processeur non pris en charge : $(uname -m)" ;;
esac
# Terminal lancé avec Rosetta sur un Mac à puce Apple : c'est quand même une puce Apple
if [ "$OS" = darwin ] && [ "$ARCH" = x64 ] && [ "$(sysctl -in sysctl.proc_translated 2>/dev/null)" = 1 ]; then ARCH=arm64; fi
if [ "$OS" = darwin ]; then
  RAM_GB=$(($(sysctl -n hw.memsize) / 1073741824))
  PUCE="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo "processeur $ARCH")"
else
  # Arrondie au Go le plus proche, comme « lumen doctor » (le noyau garde une part : 16 Go s'affichent ≈ 15,6 Go)
  RAM_GB="$(awk '/MemTotal/ { printf "%d", $2 / 1048576 + 0.5; exit }' /proc/meminfo 2>/dev/null || true)"
  RAM_GB="${RAM_GB:-0}"
  PUCE="$(awk -F': *' '/^model name/ { print $2; exit }' /proc/cpuinfo 2>/dev/null || true)"
  PUCE="${PUCE:-processeur $ARCH}"
fi
# À blanc seulement : se comporter comme sur une autre machine, pour essayer le conseil de modèle sans elle
# (LUMEN_SIMULER_SYSTEME, LUMEN_SIMULER_MEMOIRE_GO, LUMEN_SIMULER_LIBRE_GO). Rien n'est installé à blanc.
SIM_SYSTEME="" SIM_TEXTE="" LIBRE_SIMULE=""
if [ "$DRY" = 1 ]; then
  case "${LUMEN_SIMULER_SYSTEME:-}" in
    "") ;;
    linux) SIM_SYSTEME=linux OS=linux MACOS_VERSION=0 OS_NAME="Linux (simulé)" ;;
    mac) SIM_SYSTEME=mac OS=darwin ARCH=arm64 MACOS_VERSION=15 OS_NAME="macOS (simulé)" ;;
    *) die "LUMEN_SIMULER_SYSTEME : « mac » ou « linux »." ;;
  esac
  [ -z "$SIM_SYSTEME" ] || SIM_TEXTE="système $SIM_SYSTEME"
  if [ -n "${LUMEN_SIMULER_MEMOIRE_GO:-}" ]; then
    case "$LUMEN_SIMULER_MEMOIRE_GO" in *[!0-9]*) die "LUMEN_SIMULER_MEMOIRE_GO : un nombre entier de Go." ;; esac
    RAM_GB="$LUMEN_SIMULER_MEMOIRE_GO" SIM_TEXTE="${SIM_TEXTE:+$SIM_TEXTE, }$RAM_GB Go de mémoire"
  fi
  if [ -n "${LUMEN_SIMULER_LIBRE_GO:-}" ]; then
    case "$LUMEN_SIMULER_LIBRE_GO" in *[!0-9]*) die "LUMEN_SIMULER_LIBRE_GO : un nombre entier de Go." ;; esac
    LIBRE_SIMULE="$LUMEN_SIMULER_LIBRE_GO" SIM_TEXTE="${SIM_TEXTE:+$SIM_TEXTE, }$LIBRE_SIMULE Go libres"
  fi
fi
# Python portable de cette machine (nom de la cible chez python-build-standalone, empreinte, platform.machine())
case "$OS-$ARCH" in
  darwin-arm64) PY_CIBLE=aarch64-apple-darwin PY_MACHINE=arm64
    PY_SHA256=1afd3983237c2a10277345f235be730e9cb49a123e0574ed252dbf3a841a24e4 ;;
  linux-arm64) PY_CIBLE=aarch64-unknown-linux-gnu PY_MACHINE=aarch64
    PY_SHA256=d25a65036d5e149db902fa52ad65878d0c00e9301360ec197832f99063087e9e ;;
  linux-x64) PY_CIBLE=x86_64-unknown-linux-gnu PY_MACHINE=x86_64
    PY_SHA256=50c774f6674740739f791c05a9177ed03e2fe02abebda9bca3512eb7309b37cc ;;
  *) PY_CIBLE="" PY_MACHINE="" PY_SHA256="" ;; # Mac Intel : pas de moteur, donc pas de Python à installer
esac
PY_FICHIER="cpython-$PY_VERSION+$PY_PUBLICATION-$PY_CIBLE-install_only.tar.gz"
PY_URL="https://github.com/astral-sh/python-build-standalone/releases/download/$PY_PUBLICATION/cpython-$PY_VERSION%2B$PY_PUBLICATION-$PY_CIBLE-install_only.tar.gz"
LIBRE_GO=$(df -Pk "$HOME" 2>/dev/null | awk 'NR == 2 { printf "%d", $4 * 1024 / 1e9 }')
LIBRE_GO=${LIBRE_GO:-0}
[ -z "$LIBRE_SIMULE" ] || LIBRE_GO="$LIBRE_SIMULE"
ok "$OS_NAME · $PUCE · ${RAM_GB} Go de mémoire · ${LIBRE_GO} Go libres sur le disque"
[ -z "$SIM_TEXTE" ] || warn "Simulation à blanc : $SIM_TEXTE (rien n'est installé)."
has curl || die "« curl » est nécessaire. Installez-le avec le gestionnaire de paquets de votre système, puis relancez."

# Où le moteur de Lumen sait tourner aujourd'hui
if [ "$OS" = darwin ] && [ "$ARCH" = arm64 ] && [ "${MACOS_VERSION%%.*}" -ge 14 ]; then
  PLATEFORME=mac
  ok "Le moteur de Lumen fonctionne sur ce Mac"
elif [ "$OS" = darwin ] && [ "$ARCH" = arm64 ]; then
  PLATEFORME=mac-ancien
  warn "Le moteur de Lumen demande macOS 14 (Sonoma) ou plus récent : mettez à jour macOS, puis relancez l'installation."
elif [ "$OS" = darwin ]; then
  PLATEFORME=mac-intel
  warn "Le moteur de Lumen demande un Mac à puce Apple (M1 ou plus récent) : sur ce Mac Intel, Lumen s'installe sans moteur."
else
  # Linux : glibc 2.28 ou plus (Ubuntu 20.04, Debian 10, Fedora 29 et plus récents), le minimum des roues de NumPy
  # (manylinux_2_28) et des bibliothèques ggml livrées avec Lumen
  GLIBC="$(getconf GNU_LIBC_VERSION 2>/dev/null | awk '{print $2}' || true)"
  [ "$SIM_SYSTEME" != linux ] || GLIBC="2.39" # simulé à blanc : une distribution récente
  if [ -z "$GLIBC" ]; then
    PLATEFORME=linux-sans-glibc
    warn "Le moteur de Lumen demande une distribution Linux à glibc (Ubuntu, Debian, Fedora…) : ici (Alpine ou musl ?), Lumen s'installe sans moteur."
  elif awk -v v="$GLIBC" 'BEGIN { split(v, a, "."); exit !(a[1] > 2 || (a[1] == 2 && a[2] >= 28)) }'; then
    PLATEFORME=linux
    ok "Le moteur de Lumen fonctionne sous Linux, sur le processeur (cartes graphiques bientôt)"
  else
    PLATEFORME=linux-ancien
    warn "Le moteur de Lumen demande glibc 2.28 ou plus (Ubuntu 20.04, Debian 10…) ; ce système a la glibc $GLIBC : Lumen s'installe sans moteur."
  fi
fi
BIBLIOTHEQUE="$HOME/.lumen/modeles" # où Lumen télécharge les modèles du moteur (agent/bibliotheque.ts), sur tous les systèmes
# Système pour le conseil de modèle (scripts/conseil-modele.mjs) : règle du Mac ou du PC
case "$PLATEFORME" in mac) SYSTEME_MOTEUR=mac ;; *) SYSTEME_MOTEUR=linux ;; esac

# Dossiers des modèles du moteur (les mêmes que ceux où Lumen les cherche : agent/moteurs.ts)
IFS=: read -r -a MODELES_DIRS <<<"${LUMEN_MODELES_DIRS:-$HOME/modeles-geants:$HOME/modeles-ia}"
for i in "${!MODELES_DIRS[@]}"; do
  d="${MODELES_DIRS[$i]}"
  case "$d" in "~") d="$HOME" ;; "~/"*) d="$HOME/${d#\~/}" ;; esac
  MODELES_DIRS[$i]="$d"
done

# ── 2. Lumen ──────────────────────────────────────────────────────────────────
step "Lumen"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" 2>/dev/null && pwd || echo "")"
# « lumen update » lance l'install.sh de l'appli installée elle-même ($LUMEN_HOME/app) : c'est une mise à jour (git pull
# plus bas), pas un dossier de développement, sinon la mise à jour serait sautée. Sans git, rien ne change sur place.
APP_INSTALLEE=0
if [ -n "$SCRIPT_DIR" ] && [ "$MODE" != modele ] && has git && [ -d "$LUMEN_HOME/app/.git" ] \
  && [ "$(cd "$LUMEN_HOME/app" 2>/dev/null && pwd -P)" = "$(cd "$SCRIPT_DIR" 2>/dev/null && pwd -P)" ]; then
  APP_INSTALLEE=1
fi
if [ "$APP_INSTALLEE" = 0 ] && [ -n "$SCRIPT_DIR" ] && [ -f "$SCRIPT_DIR/package.json" ] && grep -q '"name": "lumen"' "$SCRIPT_DIR/package.json"; then
  APP_DIR="$SCRIPT_DIR"
  ok "Dossier du dépôt : $APP_DIR"
elif [ "$MODE" = modele ]; then
  APP_DIR="$LUMEN_HOME/app"
  [ -f "$APP_DIR/package.json" ] || die "Lumen n'est pas encore installé : lancez d'abord l'installation complète."
  ok "Lumen : $APP_DIR"
else
  APP_DIR="$LUMEN_HOME/app"
  if [ "$DRY" = 1 ]; then
    if [ -d "$APP_DIR/.git" ]; then would "mettrait à jour $APP_DIR (git pull)"; else would "téléchargerait Lumen ($REPO) dans $APP_DIR"; fi
  elif has git; then
    if [ -d "$APP_DIR/.git" ]; then
      if git -C "$APP_DIR" pull --ff-only --quiet; then ok "Mis à jour : $APP_DIR"; else warn "Mise à jour impossible (modifications locales ?) : la version déjà installée est gardée."; fi
    else
      mkdir -p "$LUMEN_HOME"
      git clone --quiet --depth 1 --branch "$BRANCH" "https://github.com/$REPO.git" "$APP_DIR" && ok "Téléchargé dans $APP_DIR"
    fi
  else
    # Sans git : archive du dépôt (le moteur garde son dossier .venv : il est remis en place après)
    tmp="$(mktemp -d)"
    curl -fsSL "https://codeload.github.com/$REPO/tar.gz/refs/heads/$BRANCH" | tar -xz -C "$tmp"
    nouveau="$(find "$tmp" -mindepth 1 -maxdepth 1 -type d | head -1)"
    [ -d "$APP_DIR/moteur/.venv" ] && mv "$APP_DIR/moteur/.venv" "$nouveau/moteur/.venv"
    rm -rf "$APP_DIR"
    mkdir -p "$LUMEN_HOME"
    mv "$nouveau" "$APP_DIR"
    rm -rf "$tmp"
    ok "Téléchargé dans $APP_DIR"
  fi
fi
MOTEUR_DIR="$APP_DIR/moteur"
VENV="$MOTEUR_DIR/.venv"
if [ "$OS" = darwin ]; then EXIGENCES="$MOTEUR_DIR/requirements-mac.txt"; else EXIGENCES="$MOTEUR_DIR/requirements-linux.txt"; fi
PY_PORTABLE="$LUMEN_HOME/python/bin/python3"
JOURNAL_MOTEUR="$LUMEN_HOME/moteur-installation.log"

# ── 3. Node.js ────────────────────────────────────────────────────────────────
node_ok() {
  # Vite 8 : Node 20.19+ ou 22.12+
  "$1" -e 'const [a,b]=process.versions.node.split(".").map(Number);process.exit(a>22||(a===22&&b>=12)||(a===20&&b>=19)?0:1)' 2>/dev/null
}
NODE_DIR="$LUMEN_HOME/node"
installer_node() {
  step "Node.js (fait tourner l'interface)"
  if has node && node_ok node; then
    ok "Node.js $(node -v) déjà installé"
  elif [ -x "$NODE_DIR/bin/node" ] && node_ok "$NODE_DIR/bin/node"; then
    export PATH="$NODE_DIR/bin:$PATH"
    ok "Node.js $(node -v) (portable, $NODE_DIR)"
  elif [ "$DRY" = 1 ]; then
    would "installerait Node.js $NODE_LINE (portable, empreinte SHA-256 vérifiée) dans $NODE_DIR"
  else
    info "Installation de Node.js $NODE_LINE (portable, dans $NODE_DIR, sans droits administrateur)…"
    local base sums file expected actual tmp
    base="https://nodejs.org/dist/latest-$NODE_LINE.x"
    sums="$(curl -fsSL "$base/SHASUMS256.txt")"
    file="$(printf '%s\n' "$sums" | awk '{print $2}' | grep -E "^node-v[0-9.]+-$OS-$ARCH\.tar\.gz$" | head -1)"
    [ -n "$file" ] || die "Aucune version de Node.js pour $OS-$ARCH."
    expected="$(printf '%s\n' "$sums" | awk -v f="$file" '$2 == f {print $1}')"
    tmp="$(mktemp -d)"
    curl -fL $PROGRESS "$base/$file" -o "$tmp/$file"
    actual="$(sha256_de "$tmp/$file")"
    [ "$actual" = "$expected" ] || die "Empreinte SHA-256 de Node.js incorrecte : téléchargement corrompu."
    rm -rf "$NODE_DIR"
    mkdir -p "$NODE_DIR"
    tar -xzf "$tmp/$file" -C "$NODE_DIR" --strip-components 1
    rm -rf "$tmp"
    export PATH="$NODE_DIR/bin:$PATH"
    ok "Node.js $(node -v) installé (empreinte vérifiée)"
  fi
}

# ── 4. Moteur de Lumen : une fonction par plateforme ──────────────────────────
# Partout : Python 3.12 à 3.15 (déjà là, sinon portable), puis moteur/.venv aux versions de moteur/requirements-<système>.txt
# (roues précompilées seulement), refait s'il est abîmé. Rien n'est réinstallé si tout est déjà à la bonne version.
#   Mac à puce Apple   MLX, NumPy, regex, Jinja2, Pillow ; le moteur calcule sur la puce graphique (MLX et Metal).
#   Linux              NumPy, regex, Jinja2, Pillow, et les bibliothèques ggml déjà compilées de
#                      moteur/ggml/build-linux-<arch>/ ; le moteur calcule sur le processeur (cartes graphiques : bientôt).

# Les paquets du moteur sont-ils là, aux bonnes versions ? (lu sans charger MLX : la puce graphique n'est pas touchée)
venv_a_jour() {
  [ -x "$VENV/bin/python" ] && [ -f "$EXIGENCES" ] && "$VENV/bin/python" - "$EXIGENCES" >/dev/null 2>&1 <<'PY'
import importlib.metadata as md, sys
for ligne in open(sys.argv[1], encoding="utf-8"):
    ligne = ligne.split("#")[0].strip()
    if not ligne:
        continue
    nom, version = (x.strip() for x in ligne.split("=="))
    try:
        if md.version(nom) != version:
            sys.exit(1)
    except md.PackageNotFoundError:
        sys.exit(1)
PY
}

# « Python 3.x, MLX y » (Mac) ou « Python 3.x, NumPy y » (Linux) de l'environnement du moteur (sans charger MLX ;
# jamais d'erreur affichée)
versions_moteur() {
  "$VENV/bin/python" -c 'import importlib.metadata as m, platform
def v(n):
    try: return m.version(n)
    except m.PackageNotFoundError: return None
mlx, numpy = v("mlx"), v("numpy")
calcul = ("MLX " + mlx) if mlx else ("NumPy " + (numpy or "absent"))
print(f"Python {platform.python_version()}, {calcul}")' 2>/dev/null || echo "version inconnue"
}

# Python 3.12 à 3.15, pour le processeur de cette machine. Sous Linux, il doit aussi savoir créer un environnement :
# le Python d'une distribution sans le paquet « python3-venv » ne le sait pas (il est alors sauté).
python_convient() {
  local verif=""
  [ "$OS" = linux ] && verif="import ensurepip, venv; ensurepip.version(); "
  [ -n "$1" ] && [ -x "$1" ] && [ -n "$PY_MACHINE" ] &&
    "$1" -c "${verif}import platform, sys; sys.exit(0 if (3, 12) <= sys.version_info[:2] <= (3, 15) and platform.machine() == '$PY_MACHINE' else 1)" >/dev/null 2>&1
}

trouver_python() {
  local c v candidats=()
  [ -n "${LUMEN_PYTHON:-}" ] && candidats+=("$LUMEN_PYTHON")
  candidats+=("$PY_PORTABLE")
  if [ "$OS" = darwin ]; then
    for v in 13 14 15 12; do candidats+=("/opt/homebrew/bin/python3.$v" "/Library/Frameworks/Python.framework/Versions/3.$v/bin/python3"); done
    c="$(command -v python3 2>/dev/null || true)"
    # /usr/bin/python3 sans les outils de développement d'Apple ouvrirait une fenêtre d'installation : on l'évite
    if [ -n "$c" ] && { [ "$c" != /usr/bin/python3 ] || xcode-select -p >/dev/null 2>&1; }; then candidats+=("$c"); fi
  else
    for v in 13 14 15 12; do c="$(command -v "python3.$v" 2>/dev/null || true)"; [ -z "$c" ] || candidats+=("$c"); done
    c="$(command -v python3 2>/dev/null || true)"
    [ -z "$c" ] || candidats+=("$c")
  fi
  for c in "${candidats[@]}"; do
    if python_convient "$c"; then printf '%s\n' "$c"; return 0; fi
  done
  return 1
}

installer_python_portable() {
  info "Installation de Python $PY_VERSION (portable, dans $LUMEN_HOME/python, sans droits administrateur)…"
  local tmp
  tmp="$(mktemp -d)"
  curl -fL $PROGRESS "$PY_URL" -o "$tmp/$PY_FICHIER" || { rm -rf "$tmp"; die "Téléchargement de Python impossible : vérifiez la connexion, puis relancez."; }
  [ "$(sha256_de "$tmp/$PY_FICHIER")" = "$PY_SHA256" ] || { rm -rf "$tmp"; die "Empreinte SHA-256 de Python incorrecte : téléchargement corrompu."; }
  # GNU tar échoue parfois sous émulation (Rosetta, docs/multiplateforme.md § 10.2) : bsdtar en secours
  tar -xzf "$tmp/$PY_FICHIER" -C "$tmp" 2>/dev/null || { has bsdtar && bsdtar -xzf "$tmp/$PY_FICHIER" -C "$tmp"; } ||
    { rm -rf "$tmp"; die "Impossible de décompresser Python ($PY_FICHIER)."; }
  rm -rf "$LUMEN_HOME/python"
  mkdir -p "$LUMEN_HOME"
  mv "$tmp/python" "$LUMEN_HOME/python"
  rm -rf "$tmp"
  python_convient "$PY_PORTABLE" || die "Le Python portable ne démarre pas sur cet ordinateur."
  ok "Python $("$PY_PORTABLE" -c 'import platform; print(platform.python_version())') installé (empreinte vérifiée)"
}

# Crée moteur/.venv avec ce Python ($1) ; « --clear » ($2) le refait de zéro. Si ce Python ne sait pas le faire (Linux
# sans « python3-venv »), le Python portable prend le relais.
creer_venv() {
  if [ "$DRY" = 1 ]; then would "$1 -m venv ${2:+$2 }$VENV"; return 0; fi
  mkdir -p "$LUMEN_HOME"
  "$1" -m venv ${2:+"$2"} "$VENV" >>"$JOURNAL_MOTEUR" 2>&1 && return 0
  [ "$1" != "$PY_PORTABLE" ] || die "Impossible de créer l'environnement du moteur : voir $JOURNAL_MOTEUR"
  warn "Ce Python ($1) ne sait pas créer l'environnement du moteur : le Python portable prend le relais."
  { [ -x "$PY_PORTABLE" ] && python_convient "$PY_PORTABLE"; } || installer_python_portable
  "$PY_PORTABLE" -m venv --clear "$VENV" >>"$JOURNAL_MOTEUR" 2>&1 || die "Impossible de créer l'environnement du moteur : voir $JOURNAL_MOTEUR"
}

installer_paquets() {
  "$VENV/bin/python" -m pip install --disable-pip-version-check --no-input --only-binary=:all: -r "$EXIGENCES" >>"$JOURNAL_MOTEUR" 2>&1
}

# moteur/.venv aux versions de $EXIGENCES ; $1 : les paquets, en clair (« MLX, NumPy, regex et Jinja2 »)
preparer_venv() {
  local py
  [ -f "$EXIGENCES" ] || { [ "$DRY" = 1 ] && [ ! -d "$MOTEUR_DIR" ]; } || die "Fichier introuvable : $EXIGENCES (Lumen incomplet ? relancez l'installation)."
  if venv_a_jour; then
    ok "Moteur prêt : $(en_clair "$VENV") ($(versions_moteur))"
    return 0
  fi
  if [ "$DRY" != 1 ]; then mkdir -p "$LUMEN_HOME"; : >"$JOURNAL_MOTEUR"; fi
  if py="$(trouver_python)"; then
    ok "Python $("$py" -c 'import platform; print(platform.python_version())') trouvé : $py"
  elif [ "$DRY" = 1 ]; then
    would "installerait Python $PY_VERSION portable (python-build-standalone, empreinte SHA-256 vérifiée) dans $LUMEN_HOME/python"
    py="$PY_PORTABLE"
  else
    installer_python_portable
    py="$PY_PORTABLE"
  fi
  if [ -x "$VENV/bin/python" ] && python_convient "$VENV/bin/python"; then
    info "Environnement du moteur déjà là : mise à niveau des paquets."
  elif [ -e "$VENV" ]; then
    # Environnement abîmé, venu d'une autre machine ou trop ancien (il se recrée en quelques secondes : rien d'autre n'y vit)
    creer_venv "$py" --clear
  else
    creer_venv "$py"
  fi
  if [ "$DRY" = 1 ]; then
    would "installerait dans $VENV : $(grep -v '^#' "$EXIGENCES" 2>/dev/null | tr '\n' ' ')"
    return 0
  fi
  info "Installation de $1 (quelques minutes la première fois)…"
  if ! installer_paquets; then
    warn "L'installation n'a pas abouti : l'environnement du moteur est refait de zéro, puis elle reprend."
    creer_venv "$py" --clear
    installer_paquets || die "L'installation des paquets du moteur a échoué : voir $JOURNAL_MOTEUR"
  fi
  venv_a_jour || die "Les paquets du moteur ne sont pas aux versions attendues : voir $JOURNAL_MOTEUR"
  ok "Moteur installé : $(en_clair "$VENV") ($(versions_moteur))"
}

# Le moteur répond-il ? Sa liste de modèles sur un dossier vide (n'utilise ni MLX, ni ggml, ni la puce graphique)
controle_lister() {
  local vide
  if [ "$DRY" != 1 ] || venv_a_jour; then
    vide="$(mktemp -d)"
    if (cd "$MOTEUR_DIR" && "$VENV/bin/python" -m lumen_moteur --lister "$vide") 2>/dev/null | grep -q '"modeles"'; then
      ok "Le moteur se lance correctement"
    else
      warn "Le moteur ne se lance pas encore : « lumen doctor » donnera le détail."
    fi
    rmdir "$vide" 2>/dev/null || true
  fi
}

moteur_mac() {
  preparer_venv "MLX, NumPy, regex et Jinja2"
  controle_lister
  # Dossiers où ranger les modèles : Lumen y trouve tout seul ceux que le moteur sait lire
  for d in "${MODELES_DIRS[@]}"; do
    if [ -d "$d" ]; then ok "Dossier des modèles : $(en_clair "$d")"; else run mkdir -p "$d"; [ "$DRY" = 1 ] || ok "Dossier des modèles créé : $(en_clair "$d")"; fi
  done
}

# Bibliothèques de calcul ggml déjà compilées, livrées avec Lumen dans moteur/ggml/build-linux-<arch>/
# (moteur/outils/compiler_ggml.py) : chaque fichier vérifié par SHA-256, puis chargé sur le processeur ; ggml y retient
# la variante au meilleur score pour ce processeur (AVX2, AVX-512, AMX… ou NEON, dotprod, SVE…). Rien n'est copié
# ailleurs : le moteur les prend là (lumen_moteur/calcul/ggml/_lib.py). Contrôle : moteur/outils/controle_installation.py.
ggml_moteur() {
  local dossier="$MOTEUR_DIR/ggml/build-$OS-$ARCH" phrase code=0
  if [ ! -f "$dossier/SHA256SUMS" ]; then
    warn "Les bibliothèques de calcul (ggml) pour $OS-$ARCH ne sont pas encore livrées dans cette version de Lumen."
    info "Le moteur reconnaît déjà vos modèles ; « lumen update » apportera de quoi les faire tourner."
    return 0
  fi
  if [ "$DRY" = 1 ] && ! venv_a_jour; then
    would "vérifierait les empreintes SHA-256 de $(en_clair "$dossier"), puis y choisirait la variante adaptée au processeur"
    return 0
  fi
  phrase="$(cd "$MOTEUR_DIR" && "$VENV/bin/python" outils/controle_installation.py --ggml 2>/dev/null)" || code=$?
  case "$code" in
    0) ok "$phrase" ;;
    2) warn "$phrase" ;;
    *)
      warn "${phrase:-Les bibliothèques de calcul (ggml) ne se chargent pas sur cet ordinateur.}"
      info "Relancez l'installation ; si le problème reste, « lumen doctor » donnera le détail."
      ;;
  esac
}

# Emplacement des cartes graphiques (lots P2 : Vulkan, P3 : CUDA, docs/multiplateforme.md § 11). Pour l'instant, le
# moteur ne calcule que sur le processeur. Plus tard, build-linux-<arch>/ contiendra aussi libggml-vulkan.so (toujours
# installé : léger, toutes marques) et libggml-cuda.so (proposé si une carte NVIDIA est là) : vérifiés avec le reste
# (SHA256SUMS), ils seront choisis ici selon la carte repérée.
cartes_graphiques_linux() {
  local carte=""
  if has nvidia-smi; then carte="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || true)"; fi
  if [ -z "$carte" ] && has lspci; then
    carte="$(lspci 2>/dev/null | grep -iE ' (vga compatible|3d|display) controller' | head -1 | sed 's/^[^ ]* [^:]*: //' || true)"
  fi
  info "Le moteur calcule sur le processeur pour l'instant ; les cartes graphiques (Vulkan, puis CUDA pour NVIDIA) arrivent bientôt."
  [ -z "$carte" ] || info "Carte graphique repérée : $carte. Elle servira dès que ce sera prêt (« lumen update »)."
}

# Linux (x86-64 ou ARM64, glibc 2.28 ou plus) : le moteur calcule sur le processeur, avec ggml
moteur_linux() {
  preparer_venv "NumPy, regex, Jinja2 et Pillow"
  ggml_moteur
  controle_lister
  # Où Lumen range les modèles qu'il télécharge pour le moteur : le moteur les y reconnaît tout seul
  if [ -d "$BIBLIOTHEQUE" ]; then ok "Dossier des modèles : $(en_clair "$BIBLIOTHEQUE")"; else run mkdir -p "$BIBLIOTHEQUE"; [ "$DRY" = 1 ] || ok "Dossier des modèles créé : $(en_clair "$BIBLIOTHEQUE")"; fi
  cartes_graphiques_linux
}

# Mac Intel ou macOS trop ancien : le moteur s'appuie sur MLX, qui demande une puce Apple et macOS 14 ou plus récent.
# Linux sans glibc (Alpine…) ou trop ancien : ni Python portable, ni roues de NumPy, ni ggml livrés pour lui.
moteur_non_pris_en_charge() {
  case "$PLATEFORME" in
    mac-ancien) warn "Mettez macOS à jour (14 Sonoma ou plus récent), puis relancez : le moteur s'installera tout seul." ;;
    linux-ancien) warn "Le moteur demande glibc 2.28 ou plus récente : avec une version plus récente de votre distribution, relancez l'installation." ;;
    linux-sans-glibc) warn "Le moteur n'est pas pris en charge sur les systèmes sans glibc (Alpine, musl) pour l'instant." ;;
    *) warn "Le moteur de Lumen s'appuie sur MLX, qui ne fonctionne que sur les puces Apple : il n'est pas pris en charge sur ce Mac pour l'instant." ;;
  esac
}

preparer_moteur() {
  step "Moteur de Lumen (fait tourner les modèles d'IA)"
  case "$PLATEFORME" in
    mac) moteur_mac ;;
    linux) moteur_linux ;;
    *) moteur_non_pris_en_charge ;;
  esac
}

# ── 5. Choix du modèle ────────────────────────────────────────────────────────
# Modèles déjà prêts pour le moteur (noms « lumen-… »), d'après sa liste : en-têtes des fichiers seulement, sans MLX.
# Il lit toujours ~/.lumen/modeles, en plus des dossiers de LUMEN_MODELES_DIRS qui existent. Avec « empreintes » : en
# plus, une ligne « sha256:<empreinte> » par fichier noté dans leur fiche lumen.json (un modèle repris d'Ollama porte
# un autre nom que celui du catalogue, mais c'est le même fichier : comme catalogueInstalle dans Lumen).
modeles_prets() {
  local dirs=() d
  for d in "${MODELES_DIRS[@]}"; do [ -d "$d" ] && dirs+=("$d"); done
  [ -x "$VENV/bin/python" ] || return 0
  [ ${#dirs[@]} -gt 0 ] || [ -d "$BIBLIOTHEQUE" ] || return 0
  (cd "$MOTEUR_DIR" && "$VENV/bin/python" -m lumen_moteur --lister ${dirs[@]+"${dirs[@]}"} 2>/dev/null) |
    "$VENV/bin/python" -c 'import json, sys
for m in json.load(sys.stdin)["modeles"]:
    if not m.get("pris_en_charge") or m.get("embeddings"):
        continue
    print(m["nom"])
    if sys.argv[1:] == ["empreintes"] and m.get("fiche"):
        try:
            empreintes = (json.load(open(m["fiche"], encoding="utf-8")).get("sha256") or {}).values()
        except (OSError, ValueError, AttributeError):
            empreintes = ()
        for e in empreintes:
            print("sha256:" + str(e).lower())' "$@" 2>/dev/null || true
}

# Node.js de Lumen (déjà installé, ou portable dans ~/.lumen/node) : il lit le catalogue pour le conseil
trouver_node() {
  if has node && node_ok node; then return 0; fi
  if [ -x "$NODE_DIR/bin/node" ] && node_ok "$NODE_DIR/bin/node"; then export PATH="$NODE_DIR/bin:$PATH"; return 0; fi
  return 1
}

# Réponse tapée sur le terminal (même avec « curl | bash »), en minuscules, dans REPONSE ; code 2 : pas de terminal
demander() {
  REPONSE=""
  { printf '  %s %s[%s]%s ' "$1" "$dim" "$2" "$reset" >/dev/tty; } 2>/dev/null || return 2
  read -r REPONSE </dev/tty 2>/dev/null || REPONSE=""
  REPONSE="$(printf '%s' "$REPONSE" | tr '[:upper:]' '[:lower:]' | sed 's/^[[:space:]]*//; s/[[:space:]]*$//')"
}

# Ce que propose scripts/conseil-modele.mjs (format tsv) : une case par modèle, dans l'ordre de la liste (n° 1 en
# premier : le conseil, s'il y en a un)
A_TELECHARGER=0
MODE_MEMOIRE=""
MODELE_TITRE="" MODELE_TAILLE="" MODELE_DOSSIER="" MODELE_ARGS=""
L_ROLE=() L_TITRE=() L_TAILLE=() L_RESTE=() L_RESTE_TXT=() L_NOM=() L_USAGE=() L_DESC=() L_GEANT=() L_PLACE=()
L_BESOIN=() L_DOSSIER=() L_MEMOIRE=() L_ARGS=() L_SHA=() L_MESSAGES=()
PRETS="" PRETS_SHA=""

lire_conseil() {
  local ligne num role titre taille reste reste_txt nom usage desc geant place besoin dossier memoire args sha
  while IFS= read -r ligne; do
    case "$ligne" in
      '') ;;
      '#'*) L_MESSAGES+=("${ligne#\#}") ;;
      *)
        IFS=$'\t' read -r num role titre taille reste reste_txt nom usage desc geant place besoin dossier memoire args sha <<<"$ligne"
        L_ROLE+=("$role") L_TITRE+=("$titre") L_TAILLE+=("$taille") L_RESTE+=("$reste") L_RESTE_TXT+=("$reste_txt")
        L_NOM+=("$nom") L_USAGE+=("$usage") L_DESC+=("$desc") L_GEANT+=("$geant") L_PLACE+=("$place")
        L_BESOIN+=("$besoin") L_DOSSIER+=("$dossier") L_MEMOIRE+=("$memoire") L_ARGS+=("$args") L_SHA+=("$sha")
        ;;
    esac
  done <<<"$1"
}

# Le modèle n° $1 + 1 de la liste est-il déjà prêt ? Même nom, ou même fichier (empreinte de son premier fichier)
est_pret() {
  [ -n "$PRETS_SHA" ] || return 1
  printf '%s\n' "$PRETS_SHA" | grep -qxF -e "${L_NOM[$1]}" -e "sha256:${L_SHA[$1]}"
}

afficher_liste() {
  local i marque
  printf '\n'
  for i in "${!L_TITRE[@]}"; do
    marque=""
    if est_pret "$i"; then marque=" · déjà prêt"; fi
    [ "${L_PLACE[$i]}" = 1 ] || marque="$marque · il faut ${L_BESOIN[$i]} libres"
    printf '  %2d. %s%s%s (%s) · %s%s %s— %s%s\n' "$((i + 1))" "$bold" "${L_TITRE[$i]}" "$reset" "${L_TAILLE[$i]}" \
      "${L_USAGE[$i]}" "$marque" "$dim" "${L_DESC[$i]}" "$reset"
  done
  info "Tous les modèles du catalogue : dans Lumen, page Modèles."
}

# Retient le modèle n° $1 de la liste pour le téléchargement (fait après la préparation de Lumen)
retenir() {
  local i=$(($1 - 1))
  if est_pret "$i"; then ok "${L_TITRE[$i]} est déjà prêt : rien à télécharger."; return 0; fi
  if [ "${L_PLACE[$i]}" != 1 ]; then
    warn "Pas assez de place pour ${L_TITRE[$i]} : il faut ${L_BESOIN[$i]} libres sur le disque (le modèle et une marge)."
    info "Libérez de l'espace, puis tapez « lumen modele »."
    return 0
  fi
  A_TELECHARGER=1
  MODELE_TITRE="${L_TITRE[$i]}" MODELE_TAILLE="${L_RESTE_TXT[$i]}" MODELE_DOSSIER="${L_DOSSIER[$i]}" MODELE_ARGS="${L_ARGS[$i]}"
  if [ "${L_GEANT[$i]}" = 1 ] && [ "${L_MEMOIRE[$i]}" != - ]; then MODE_MEMOIRE="${L_MEMOIRE[$i]}"; fi
  if [ "$MODE" = modele ]; then ok "D'accord : le téléchargement commence."; else ok "D'accord : le téléchargement se fera après la préparation de Lumen."; fi
}

# Un autre modèle : la liste, un numéro, puis « oui ». $1 : numéro déjà tapé (ou vide).
choisir_dans_liste() {
  local n=${#L_TITRE[@]} choix="$1" reponse=0 i
  afficher_liste
  if [ -z "$choix" ]; then
    demander "Numéro du modèle (Entrée : aucun) :" "1-$n" || { info "Rien n'est téléchargé. Plus tard : « lumen modele »."; return 0; }
    choix="$REPONSE"
  fi
  case "$choix" in '' | *[!0-9]*) info "Rien n'est téléchargé. Plus tard : « lumen modele »."; return 0 ;; esac
  if [ "$choix" -lt 1 ] || [ "$choix" -gt "$n" ]; then warn "Pas de modèle n° $choix : rien n'est téléchargé. Plus tard : « lumen modele »."; return 0; fi
  i=$((choix - 1))
  if est_pret "$i" || [ "${L_PLACE[$i]}" != 1 ]; then retenir "$choix"; return 0; fi
  [ "${L_GEANT[$i]}" != 1 ] || info "Modèle géant : le moteur en garde une partie en mémoire et lit le reste sur le disque ; long à télécharger (de 30 minutes à quelques heures)."
  ask_oui "Télécharger ${L_TITRE[$i]} (${L_RESTE_TXT[$i]}) ? Tapez « oui » pour confirmer :" || reponse=$?
  case "$reponse" in
    0) retenir "$choix" ;;
    *) info "Rien n'est téléchargé. Plus tard : « lumen modele »." ;;
  esac
}

# Le modèle conseillé pour cette machine (mémoire, place sur le disque, familles que le moteur lit sur ce système),
# téléchargé seulement après un « oui » tapé ; « liste » ou un numéro en choisit un autre.
choisir_modele() {
  case "$PLATEFORME" in mac | linux) ;; *) return 0 ;; esac
  step "Modèle d'IA"
  if [ "${LUMEN_NO_MODEL:-}" = 1 ]; then info "Aucun modèle proposé (LUMEN_NO_MODEL=1)."; return 0; fi
  PRETS_SHA="$(modeles_prets empreintes)"
  PRETS="$(printf '%s\n' "$PRETS_SHA" | grep -v '^sha256:' || true)"
  if [ -n "$PRETS" ]; then
    ok "Le moteur a déjà $(printf '%s\n' "$PRETS" | wc -l | tr -d ' ') modèle(s) prêt(s) : $(printf '%s\n' "$PRETS" | sed 's/^/lumen\//' | paste -sd ',' - | sed 's/,/, /g')"
    if [ "$MODE" != modele ]; then info "Pour en ajouter un : « lumen modele »."; return 0; fi
  fi
  local outil="$APP_DIR/scripts/conseil-modele.mjs" sortie code=0
  if [ ! -f "$outil" ] || ! trouver_node; then
    if [ "$DRY" = 1 ]; then
      would "proposerait le modèle conseillé pour ${RAM_GB} Go de mémoire (catalogue de Lumen, lu une fois Lumen et Node.js en place)"
    else
      warn "Conseil de modèle impossible (${outil##*/} ou Node.js introuvable) : Lumen s'installe sans modèle."
      info "Plus tard : « lumen modele », ou dans Lumen, page Modèles."
    fi
    return 0
  fi
  sortie="$(node "$outil" --systeme "$SYSTEME_MOTEUR" --memoire "$RAM_GB" ${LIBRE_SIMULE:+--libre "$LIBRE_SIMULE"} --format tsv 2>&1)" || code=$?
  if [ "$code" != 0 ]; then
    warn "Conseil de modèle impossible : $(printf '%s\n' "$sortie" | tail -1)"
    info "Plus tard : « lumen modele », ou dans Lumen, page Modèles."
    return 0
  fi
  lire_conseil "$sortie"
  local m texte
  for m in ${L_MESSAGES[@]+"${L_MESSAGES[@]}"}; do
    texte="${m#*$'\t'}"
    case "$m" in avertissement*) warn "$texte" ;; *) info "$texte" ;; esac
  done
  if [ ${#L_TITRE[@]} -eq 0 ]; then info "Lumen s'installe quand même. Plus tard : « lumen modele »."; return 0; fi
  if [ "${L_ROLE[0]}" != conseil ]; then
    # Aucun modèle ne tient sur le disque : la liste, pour savoir combien de place libérer
    afficher_liste
    return 0
  fi
  local machine="votre PC"
  [ "$SYSTEME_MOTEUR" != mac ] || machine="votre Mac"
  printf '\n  Conseillé pour %s (%s Go de mémoire) : %s%s%s (%s)\n' "$machine" "$RAM_GB" "$bold" "${L_TITRE[0]}" "$reset" "${L_TAILLE[0]}"
  info "${L_DESC[0]}"
  if est_pret 0; then
    ok "Il est déjà prêt dans Lumen."
  else
    info "Fluide sur cette machine ; téléchargé depuis Hugging Face, vérifié (SHA-256), rangé dans $(en_clair "${L_DOSSIER[0]}")"
    info "et préparé tout seul : prêt dans Lumen sans rien régler."
    [ "${L_RESTE_TXT[0]}" = "${L_TAILLE[0]}" ] || info "Déjà en partie téléchargé : il reste ${L_RESTE_TXT[0]}, la suite reprend là où elle s'était arrêtée."
  fi
  if [ "$DRY" = 1 ]; then would "proposerait aussi, avec « liste » :"; afficher_liste; fi
  local reponse=0
  if est_pret 0; then
    [ "$MODE" = modele ] || return 0
    demander "Tapez « liste » pour télécharger un autre modèle, ou Entrée pour terminer :" "liste/Entrée" || reponse=$?
  else
    demander "Télécharger ${L_TITRE[0]} (${L_RESTE_TXT[0]}) ? Tapez « oui » pour confirmer, ou « liste » pour en choisir un autre :" "oui/Non/liste" || reponse=$?
  fi
  if [ "$reponse" = 2 ]; then info "Pas de terminal pour vous le demander : rien n'est téléchargé. Plus tard : « lumen modele »."; return 0; fi
  case "$REPONSE" in
    o | oui | y | yes) if est_pret 0; then info "Rien à télécharger."; else retenir 1; fi ;;
    l | liste | a | autre | autres) choisir_dans_liste "" ;;
    '' | *[!0-9]*) info "Rien n'est téléchargé. Plus tard : « lumen modele »." ;;
    *) choisir_dans_liste "$REPONSE" ;;
  esac
}

# Mode Économe enregistré pour le moteur quand un modèle géant est choisi sur un Mac de 24 à 31 Go (si vous n'avez pas
# déjà choisi) ; Réglages le change
regler_memoire() {
  [ "$MODE_MEMOIRE" = econome ] || return 0
  local f="${LUMEN_ETAT_DIR:-$HOME/.lumen}/moteurs.json"
  if [ "$DRY" = 1 ]; then would "enregistrerait le mode Économe du moteur dans $f (s'il n'est pas déjà réglé)"; return 0; fi
  has node || return 0
  node -e '
    const fs = require("fs"), path = require("path"), f = process.argv[1]
    let j = {}
    try { j = JSON.parse(fs.readFileSync(f, "utf8")) ?? {} } catch {}
    if (j.memoire) process.exit(0)
    j.version ??= 1
    j.memoire = "econome"
    fs.mkdirSync(path.dirname(f), { recursive: true })
    fs.writeFileSync(f + ".tmp", JSON.stringify(j, null, 1))
    fs.renameSync(f + ".tmp", f)
  ' "$f" && ok "Mémoire du moteur : mode Économe (adapté à ${RAM_GB} Go ; modifiable dans Réglages)"
}

# ── 6. Dépendances et construction ────────────────────────────────────────────
construire() {
  step "Dépendances de Lumen"
  if [ "$DRY" = 1 ]; then
    would "npm ci (dépendances de l'interface) puis npm run build (construction), dans $APP_DIR"
    would "noterait les repères de la mise à jour au lancement (scripts/reconstruction.mjs : dépendances, moteur, ggml)"
    return 0
  fi
  cd "$APP_DIR"
  info "npm ci (quelques minutes la première fois)…"
  npm ci --no-audit --no-fund --loglevel=error
  ok "Dépendances installées"
  info "Construction de l'application…"
  mkdir -p "$LUMEN_HOME"
  npm run build --silent >"$LUMEN_HOME/build.log" 2>&1 || die "La construction a échoué : voir $LUMEN_HOME/build.log"
  ok "Application construite"
  # Mise à jour au lancement (scripts/reconstruction.mjs) : après un simple « git pull », Lumen refait tout seul, avant
  # de servir, ce qui ne correspond plus (npm ci, construction, paquets du moteur). dist/ vient d'être marqué par la
  # construction ; ici, les dépendances, le moteur et les bibliothèques ggml sont notés comme vérifiés, pour que le
  # premier lancement n'ait rien à refaire. Sans effet sur l'installation si cela échoue.
  if [ -f scripts/reconstruction.mjs ]; then node scripts/reconstruction.mjs --sans-attente >/dev/null 2>&1 || true; fi
}

# ── 7. Téléchargement du modèle (seulement après un « oui ») ───────────────────
# Par le moteur lui-même, comme la page Modèles de Lumen (moteur/lumen_moteur/telechargement.py) : place sur le disque
# vérifiée avant de commencer, empreintes SHA-256 du catalogue comparées à Hugging Face puis au fichier reçu, reprise
# après une coupure (relancer « lumen modele » reprend là où il s'est arrêté), rangé dans ~/.lumen/modeles/<modèle>/ et
# préparé (fiche lumen.json) : le modèle est prêt dans Lumen sans rien régler.
telecharger_modele() {
  [ "$A_TELECHARGER" = 1 ] || return 0
  step "Téléchargement de $MODELE_TITRE ($MODELE_TAILLE)"
  local args=() garder="" code=0
  read -r -a args <<<"$MODELE_ARGS"
  if [ "$DRY" = 1 ]; then
    would "python -m lumen_moteur.telechargement ${args[0]} … --lisible (dans $(en_clair "$MOTEUR_DIR"))"
    would "  place vérifiée, empreintes SHA-256 du catalogue, reprise après coupure, rangé dans $(en_clair "$MODELE_DOSSIER"), préparé pour Lumen"
    return 0
  fi
  if [ ! -x "$VENV/bin/python" ]; then
    warn "Le moteur n'est pas installé : rien n'est téléchargé. Relancez l'installation, puis tapez « lumen modele »."
    return 0
  fi
  [ "$OS" = darwin ] && has caffeinate && garder="caffeinate -i" # le Mac ne se met pas en veille pendant le téléchargement
  info "De quelques minutes à quelques heures selon la taille et la connexion ; Ctrl+C l'arrête, « lumen modele » le reprend."
  (cd "$MOTEUR_DIR" && $garder "$VENV/bin/python" -m lumen_moteur.telechargement "${args[@]}" --lisible) || code=$?
  case "$code" in
    0) ok "$MODELE_TITRE est prêt : dans Lumen, choisissez « $MODELE_TITRE »." ;;
    130) warn "Téléchargement interrompu : « lumen modele » le reprendra là où il s'est arrêté." ;;
    *) warn "Le téléchargement n'a pas abouti (raison ci-dessus) : « lumen modele » le reprendra là où il s'est arrêté." ;;
  esac
}

# ── 8. Vérification ───────────────────────────────────────────────────────────
verifier() {
  step "Vérification"
  if [ -f "$APP_DIR/scripts/doctor.mjs" ] && has node; then
    (cd "$APP_DIR" && node scripts/doctor.mjs --quiet) || warn "Certaines vérifications ont échoué (détails ci-dessus)."
  else
    [ "$DRY" = 1 ] && would "node scripts/doctor.mjs --quiet (tout vérifier)"
  fi
}

# ── 9. Commande « lumen » et raccourcis ───────────────────────────────────────
raccourcis() {
  [ "${LUMEN_NO_SHORTCUTS:-}" != 1 ] || return 0
  step "Raccourcis"
  if [ "$DRY" = 1 ]; then
    would "écrirait la commande $LUMEN_HOME/bin/lumen (lancer, « lumen modele », « lumen doctor », « lumen update »)"
    would "ajouterait $LUMEN_HOME/bin au PATH (ligne « # lumen-path » dans ~/.zshrc ou ~/.bashrc, une seule fois)"
    if [ "$OS" = darwin ]; then would "construirait l'application de bureau ~/Applications/Lumen.app (bureau/mac : sa fenêtre, une icône dans la barre des menus ; sinon un lanceur qui ouvre le navigateur)"; else would "ajouterait Lumen au menu des applications"; fi
    return 0
  fi
  mkdir -p "$LUMEN_HOME/bin"
  local NODE_BIN
  NODE_BIN="$(dirname "$(command -v node)")"
  cat >"$LUMEN_HOME/bin/lumen" <<LAUNCHER
#!/usr/bin/env bash
# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
# Lance Lumen : le serveur local, puis le navigateur. Le moteur de Lumen démarre tout seul quand vous choisissez un modèle.
# Après un simple « git pull », Lumen se remet d'abord à jour (scripts/reconstruction.mjs).
#   lumen          lancer                 lumen modele   choisir et télécharger un modèle
#   lumen doctor   tout vérifier          lumen update   mettre à jour
export PATH="$NODE_BIN:\$PATH"
APP_DIR="$APP_DIR"
URL="http://127.0.0.1:4173"
cd "\$APP_DIR" || exit 1
case "\${1:-}" in
  "") ;;
  update) exec bash "\$APP_DIR/install.sh" ;;
  modele | modèle) exec bash "\$APP_DIR/install.sh" --modele ;;
  doctor) exec node scripts/doctor.mjs ;;
  *) echo "Commandes : lumen, lumen modele, lumen doctor, lumen update"; exit 1 ;;
esac
# Application de bureau installée (bureau/mac) : c'est elle qui lance Lumen, dans sa fenêtre
if [ "$OS" = darwin ] && grep -q LumenAdresse "\$HOME/Applications/Lumen.app/Contents/Info.plist" 2>/dev/null; then exec open "\$HOME/Applications/Lumen.app"; fi
up() { curl -fsS --max-time 2 "\$1" >/dev/null 2>&1; }
openurl() { if [ "$OS" = darwin ]; then open "\$1"; else (xdg-open "\$1" >/dev/null 2>&1 &); fi; }
if up "\$URL"; then openurl "\$URL"; exit 0; fi # déjà lancé
: >"$LUMEN_HOME/lumen.log"
# Navigateur ouvert dès que le port répond : la page « Lumen se met à jour » s'il y a une mise à jour, puis Lumen
( for _ in \$(seq 1 240); do up "\$URL" && break; sleep 0.5; done; openurl "\$URL" ) &
ouvreur=\$!
trap 'kill \$ouvreur 2>/dev/null; exit 130' INT TERM HUP
# Après un « git pull » : dépendances (npm ci), interface (vite build) et paquets du moteur remis à jour AVANT de servir
# (scripts/reconstruction.mjs ; détails dans $LUMEN_HOME/build.log). Rien à faire : quelques millisecondes.
if [ -f scripts/reconstruction.mjs ]; then node scripts/reconstruction.mjs --port 4173 >>"$LUMEN_HOME/lumen.log" 2>&1 || true; fi
node node_modules/vite/bin/vite.js preview --host 127.0.0.1 --port 4173 --strictPort >>"$LUMEN_HOME/lumen.log" 2>&1 &
pid=\$!
# Ctrl-C ou fenêtre fermée : Lumen reçoit SIGINT et arrête aussi le moteur qu'il a démarré (sa mémoire est rendue)
trap 'kill -INT \$pid 2>/dev/null' INT TERM HUP EXIT
echo "Lumen tourne sur \$URL — fermez cette fenêtre (ou Ctrl+C) pour l'arrêter."
wait \$pid
LAUNCHER
  chmod +x "$LUMEN_HOME/bin/lumen"
  ok "Commande : $LUMEN_HOME/bin/lumen"

  # Commande « lumen » dans le terminal (ligne ajoutée une seule fois)
  local rc
  for rc in "$HOME/.zshrc" "$HOME/.bashrc"; do
    if [ -f "$rc" ] || { [ "$rc" = "$HOME/.zshrc" ] && [ "$OS" = darwin ]; }; then
      grep -q '# lumen-path' "$rc" 2>/dev/null || printf '\nexport PATH="%s/bin:$PATH" # lumen-path\n' "$LUMEN_HOME" >>"$rc"
    fi
  done

  if [ "$OS" = darwin ]; then
    local APP="$HOME/Applications/Lumen.app"
    # Application de bureau (bureau/mac/Lumen.swift, compilée ici, sans rien télécharger) : sa fenêtre, une icône dans la
    # barre des menus, aucun terminal ; elle lance et arrête le serveur elle-même
    if bash "$APP_DIR/bureau/mac/construire.sh" --app "$APP" --dossier "$APP_DIR" --node "$NODE_BIN" --journal "$LUMEN_HOME/lumen.log" \
      >/dev/null 2>"$LUMEN_HOME/bureau.log"; then
      ok "Application de bureau : ~/Applications/Lumen.app (Spotlight : « Lumen » ; icône dans la barre des menus)"
      return 0
    fi
    warn "Application de bureau non construite ($(tail -1 "$LUMEN_HOME/bureau.log" 2>/dev/null)) : Lumen s'ouvrira dans le navigateur"
    # Repli : petite application « Lumen » qui lance la commande lumen (Launchpad, Spotlight, Dock)
    mkdir -p "$APP/Contents/MacOS"
    cat >"$APP/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleName</key><string>Lumen</string>
  <key>CFBundleIdentifier</key><string>local.lumen.app</string>
  <key>CFBundleExecutable</key><string>Lumen</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>1.0</string>
</dict></plist>
PLIST
    printf '#!/bin/bash\nexec "%s/bin/lumen"\n' "$LUMEN_HOME" >"$APP/Contents/MacOS/Lumen"
    chmod +x "$APP/Contents/MacOS/Lumen"
    ok "Application : ~/Applications/Lumen.app (Spotlight : « Lumen »)"
  else
    mkdir -p "$HOME/.local/share/applications"
    cat >"$HOME/.local/share/applications/lumen.desktop" <<DESKTOP
[Desktop Entry]
Type=Application
Name=Lumen
Comment=Interface pour vos modèles d'IA locaux
Exec=$LUMEN_HOME/bin/lumen
Terminal=false
Categories=Utility;Development;
DESKTOP
    ok "Raccourci ajouté au menu des applications"
  fi
}

# ── Déroulé ───────────────────────────────────────────────────────────────────
if [ "$MODE" = modele ]; then
  # « lumen modele » : seulement le moteur (vérifié, réparé si besoin), le choix du modèle et son téléchargement
  preparer_moteur
  if [ "$PLATEFORME" != mac ] && [ "$PLATEFORME" != linux ]; then
    printf '\n  Aucun modèle à télécharger tant que le moteur ne fonctionne pas sur ce système.\n\n'
    exit 0
  fi
  choisir_modele
  regler_memoire
  telecharger_modele
  printf '\n'
  exit 0
fi

installer_node
preparer_moteur
choisir_modele   # la seule question : posée tôt, pour que vous puissiez ensuite laisser l'installation se faire
regler_memoire
construire
telecharger_modele
verifier
raccourcis

# ── 10. Lancement ─────────────────────────────────────────────────────────────
if [ "$DRY" = 1 ]; then
  printf '\n%s  Fin de l'\''essai à blanc : rien n'\''a été modifié.%s\n\n' "$green$bold" "$reset"
  exit 0
fi
printf '\n%s  Lumen est installé.%s\n' "$green$bold" "$reset"
info "Lancer plus tard : « lumen » dans un nouveau terminal, ou l'application Lumen. Vérifier : « lumen doctor »."
if { [ "$PLATEFORME" = mac ] || [ "$PLATEFORME" = linux ]; } && [ "$A_TELECHARGER" != 1 ] && [ -z "$(modeles_prets)" ]; then
  info "Ajouter un modèle : « lumen modele » (le modèle conseillé pour cette machine), ou dans Lumen, page Modèles."
fi
if [ "${LUMEN_NO_LAUNCH:-}" != 1 ] && [ "${LUMEN_NO_SHORTCUTS:-}" != 1 ]; then
  exec "$LUMEN_HOME/bin/lumen"
fi
