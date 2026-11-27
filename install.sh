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
#           moteur/.venv ; Linux : Python et ggml, sur le processeur) → choix du modèle → dépendances et construction
#           → téléchargement du modèle (seulement si vous avez tapé « oui ») → vérification → commande « lumen » et
#           raccourcis → lancement.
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
#    LUMEN_MODELES_DIRS        dossiers des modèles, « : » entre deux (~/modeles-geants:~/modeles-ia) ;
#                              le premier reçoit les téléchargements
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

# Modèle conseillé : Qwen3.8-Flash-Next Q2_0, celui sur lequel le moteur est construit et mesuré. Dépôt et révision
# figés ; chaque morceau est vérifié (taille et SHA-256) avant d'être rangé. « chemin dans le dépôt, octets, SHA-256 ».
HF_DEPOT="SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF"
HF_REVISION="90a3350cd800ec1fe0d1660a38414ad9e985782f"
MODELE_NOM="Qwen3.8-Flash-Next"
MODELE_DOSSIER="flash-next-q2_0"
MODELE_FICHIERS=(
  "Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-Q2_0-00001-of-00002.gguf 38021379872 1620faf21c845524cbe38dcbbaf850b8d155c2299df05d8b7bfb43b642c4647e"
  "Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-Q2_0-00002-of-00002.gguf 28800138432 316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113"
)
MODELE_OCTETS=66821518304
MEMOIRE_MIN_GO=24 # en dessous, même le mode Économe du moteur ne laisse pas assez de mémoire au Mac
MEMOIRE_RAPIDE_GO=32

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

taille() { stat -c %s "$1" 2>/dev/null || stat -f %z "$1" 2>/dev/null || echo 0; }
en_go() { awk -v o="$1" 'BEGIN { printf "%.1f", o / 1e9 }' | tr . ,; }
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
  RAM_GB=$(($(awk '/MemTotal/ {print $2}' /proc/meminfo 2>/dev/null || echo 0) / 1048576))
  PUCE="$(awk -F': *' '/^model name/ { print $2; exit }' /proc/cpuinfo 2>/dev/null || true)"
  PUCE="${PUCE:-processeur $ARCH}"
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
ok "$OS_NAME · $PUCE · ${RAM_GB} Go de mémoire · ${LIBRE_GO} Go libres sur le disque"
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
if [ -n "$SCRIPT_DIR" ] && [ -f "$SCRIPT_DIR/package.json" ] && grep -q '"name": "lumen"' "$SCRIPT_DIR/package.json"; then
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
# Modèles déjà prêts pour le moteur (noms), d'après sa liste : en-têtes des fichiers seulement, sans MLX
modeles_prets() {
  local dirs=() d
  for d in "${MODELES_DIRS[@]}"; do [ -d "$d" ] && dirs+=("$d"); done
  [ ${#dirs[@]} -gt 0 ] && [ -x "$VENV/bin/python" ] || return 0
  (cd "$MOTEUR_DIR" && "$VENV/bin/python" -m lumen_moteur --lister "${dirs[@]}" 2>/dev/null) |
    "$VENV/bin/python" -c 'import json, sys
for m in json.load(sys.stdin)["modeles"]:
    if m.get("pris_en_charge"): print(m["nom"])' 2>/dev/null || true
}

deja_telecharge() { # octets du modèle conseillé déjà sur le disque (morceaux finis ou commencés)
  local n=0 ligne chemin f
  for ligne in "${MODELE_FICHIERS[@]}"; do
    chemin="${ligne%% *}"
    f="${MODELES_DIRS[0]}/$MODELE_DOSSIER/${chemin##*/}"
    if [ -f "$f" ]; then n=$((n + $(taille "$f"))); elif [ -f "$f.part" ]; then n=$((n + $(taille "$f.part"))); fi
  done
  echo "$n"
}

A_TELECHARGER=0
MODE_MEMOIRE=""
choisir_modele() {
  [ "$PLATEFORME" = mac ] || return 0
  step "Modèle d'IA"
  if [ "${LUMEN_NO_MODEL:-}" = 1 ]; then info "Aucun modèle proposé (LUMEN_NO_MODEL=1)."; return 0; fi
  local prets
  prets="$(modeles_prets)"
  if [ -n "$prets" ]; then
    ok "Le moteur a déjà $(printf '%s\n' "$prets" | wc -l | tr -d ' ') modèle(s) prêt(s) : $(printf '%s\n' "$prets" | sed 's/^/lumen\//' | paste -sd ',' - | sed 's/,/, /g')"
    return 0
  fi
  if [ "$RAM_GB" -lt "$MEMOIRE_MIN_GO" ]; then
    warn "Votre Mac a ${RAM_GB} Go de mémoire. Le modèle que lit le moteur aujourd'hui ($MODELE_NOM) en demande au moins $MEMOIRE_MIN_GO :"
    info "il n'est pas proposé, pour ne pas ralentir tout le Mac. Lumen s'installe quand même."
    return 0
  fi
  if [ "$RAM_GB" -ge "$MEMOIRE_RAPIDE_GO" ]; then MODE_MEMOIRE=rapide; else MODE_MEMOIRE=econome; fi
  local deja reste besoin
  deja="$(deja_telecharge)"
  reste=$((MODELE_OCTETS - deja))
  besoin=$(((reste + 999999999) / 1000000000 + 10))
  printf '\n  Conseillé pour votre Mac (%s Go de mémoire) : %s%s%s\n' "$RAM_GB" "$bold" "$MODELE_NOM" "$reset"
  info "Un modèle « mélange d'experts » de plus de 100 milliards de paramètres. Le moteur n'en garde qu'une partie en mémoire"
  if [ "$MODE_MEMOIRE" = rapide ]; then
    info "et lit le reste sur le disque : ≈ 20 Go de mémoire en mode Rapide, ≈ 15 mots par seconde (mesuré sur un Mac M5)."
  else
    info "et lit le reste sur le disque : mode Économe (≈ 11 à 14 Go de mémoire), ≈ 12 mots par seconde (mesuré sur un Mac M5)."
  fi
  info "Version « abliterated » (modifiée pour refuser moins de demandes) publiée par $HF_DEPOT sur Hugging Face."
  info "Taille : $(en_go "$MODELE_OCTETS") Go$( [ "$deja" -gt 0 ] && printf ' (déjà %s Go téléchargés : la suite reprend là)' "$(en_go "$deja")" ) ; de 20 minutes à quelques heures selon la connexion."
  if [ "$LIBRE_GO" -lt "$besoin" ]; then
    warn "Pas assez de place : il faut ${besoin} Go libres (le modèle et une marge), le disque en a ${LIBRE_GO}."
    info "Libérez de l'espace, puis tapez « lumen modele » pour le télécharger."
    return 0
  fi
  local reponse=0
  ask_oui "Télécharger $MODELE_NOM ($(en_go "$reste") Go) dans $(en_clair "${MODELES_DIRS[0]}/$MODELE_DOSSIER") ? Tapez « oui » pour confirmer :" || reponse=$?
  case "$reponse" in
    0) A_TELECHARGER=1; ok "D'accord : le téléchargement se fera après la préparation de Lumen." ;;
    2) info "Pas de terminal pour vous le demander : rien n'est téléchargé. Plus tard : « lumen modele »." ;;
    *) info "Rien n'est téléchargé. Pour le faire plus tard : « lumen modele »." ;;
  esac
}

# Mode Économe enregistré pour le moteur sur les Mac de 24 à 31 Go (si vous n'avez pas déjà choisi) ; Réglages le change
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
}

# ── 7. Téléchargement du modèle (seulement après un « oui ») ───────────────────
telecharger_modele() {
  [ "$A_TELECHARGER" = 1 ] || return 0
  step "Téléchargement de $MODELE_NOM"
  local dossier="${MODELES_DIRS[0]}/$MODELE_DOSSIER" ligne chemin octets sha nom dest part url essai code garder=""
  run mkdir -p "$dossier"
  [ "$OS" = darwin ] && has caffeinate && garder="caffeinate -i" # le Mac ne se met pas en veille pendant le téléchargement
  for ligne in "${MODELE_FICHIERS[@]}"; do
    read -r chemin octets sha <<<"$ligne"
    nom="${chemin##*/}"
    dest="$dossier/$nom"
    part="$dest.part"
    if [ -f "$dest" ] && [ "$(taille "$dest")" = "$octets" ]; then ok "$nom : déjà là"; continue; fi
    if [ "$DRY" = 1 ]; then would "téléchargerait $nom ($(en_go "$octets") Go), puis vérifierait sa taille et son empreinte SHA-256"; continue; fi
    url="https://huggingface.co/$HF_DEPOT/resolve/$HF_REVISION/$chemin"
    info "$nom ($(en_go "$octets") Go)"
    essai=0
    while [ "$(taille "$part")" != "$octets" ]; do
      essai=$((essai + 1))
      [ "$essai" -le 30 ] || die "La connexion a coupé trop souvent. Tapez « lumen modele » : le téléchargement reprendra là où il s'est arrêté."
      if [ "$essai" -gt 1 ]; then warn "Connexion coupée : reprise dans 10 s…"; sleep 10; fi
      [ "$(taille "$part")" -le "$octets" ] || rm -f "$part" # plus gros que prévu : on repart de zéro
      code=0
      $garder curl -fL -C - $PROGRESS --connect-timeout 30 --speed-limit 10000 --speed-time 120 "$url" -o "$part" || code=$?
      [ "$code" != 22 ] || die "Hugging Face refuse le fichier ($url). Réessayez plus tard avec « lumen modele »."
    done
    info "Vérification de l'empreinte (une à trois minutes)…"
    if [ "$(sha256_de "$part")" != "$sha" ]; then
      rm -f "$part"
      die "Empreinte de $nom incorrecte : le fichier est abîmé, il a été supprimé. Tapez « lumen modele » pour recommencer."
    fi
    mv "$part" "$dest"
    ok "$nom : téléchargé et vérifié"
  done
  [ "$DRY" = 1 ] || ok "$MODELE_NOM est prêt : dans Lumen, choisissez « lumen/lumen-qwen3.8-flash-next-gsq-rco-abliterated-q2_0 »."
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
    if [ "$OS" = darwin ]; then would "créerait l'application ~/Applications/Lumen.app"; else would "ajouterait Lumen au menu des applications"; fi
    return 0
  fi
  mkdir -p "$LUMEN_HOME/bin"
  local NODE_BIN
  NODE_BIN="$(dirname "$(command -v node)")"
  cat >"$LUMEN_HOME/bin/lumen" <<LAUNCHER
#!/usr/bin/env bash
# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
# Lance Lumen : le serveur local, puis le navigateur. Le moteur de Lumen démarre tout seul quand vous choisissez un modèle.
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
up() { curl -fsS --max-time 2 "\$1" >/dev/null 2>&1; }
openurl() { if [ "$OS" = darwin ]; then open "\$1"; else (xdg-open "\$1" >/dev/null 2>&1 &); fi; }
if up "\$URL"; then openurl "\$URL"; exit 0; fi # déjà lancé
node node_modules/vite/bin/vite.js preview --host 127.0.0.1 --port 4173 --strictPort >"$LUMEN_HOME/lumen.log" 2>&1 &
pid=\$!
# Ctrl-C ou fenêtre fermée : Lumen reçoit SIGINT et arrête aussi le moteur qu'il a démarré (sa mémoire est rendue)
trap 'kill -INT \$pid 2>/dev/null' INT TERM HUP EXIT
for _ in \$(seq 1 60); do up "\$URL" && break; sleep 0.5; done
openurl "\$URL"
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
    # Petite application « Lumen » dans ~/Applications (Launchpad, Spotlight, Dock)
    local APP="$HOME/Applications/Lumen.app"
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
  if [ "$PLATEFORME" = linux ]; then
    printf '\n  Choisissez et téléchargez vos modèles dans Lumen (page Modèles) : une fois téléchargés, le moteur les reconnaît tout seul.\n\n'
    exit 0
  fi
  if [ "$PLATEFORME" != mac ]; then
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
[ "$PLATEFORME" = mac ] && [ "$A_TELECHARGER" != 1 ] && [ -z "$(modeles_prets)" ] && info "Ajouter un modèle : « lumen modele »."
[ "$PLATEFORME" = linux ] && info "Ajouter un modèle : dans Lumen, page Modèles ; une fois téléchargé, le moteur le reconnaît tout seul."
if [ "${LUMEN_NO_LAUNCH:-}" != 1 ] && [ "${LUMEN_NO_SHORTCUTS:-}" != 1 ]; then
  exec "$LUMEN_HOME/bin/lumen"
fi
