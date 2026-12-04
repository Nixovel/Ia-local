#!/usr/bin/env bash
# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
#
# Construit l'application de bureau Lumen.app (bureau/mac/Lumen.swift) avec le compilateur Swift du Mac, sans rien
# télécharger : binaire, icône dessinée par le programme lui-même (iconutil), Info.plist, signature locale (ad hoc).
# Appelé par install.sh ; il faut les outils de développement d'Apple (xcode-select --install).
#
#   bash bureau/mac/construire.sh --app ~/Applications/Lumen.app --dossier <code de Lumen> --node <dossier de node>
#        [--journal ~/.lumen/lumen.log] [--adresse http://127.0.0.1:4173/]
#
# L'application déjà là est remplacée d'un coup (rien n'est touché si la construction échoue).
set -euo pipefail

ICI="$(cd "$(dirname "$0")" && pwd)"
APP="$HOME/Applications/Lumen.app"
DOSSIER=""
NODE_DIR=""
JOURNAL="$HOME/.lumen/lumen.log"
ADRESSE="http://127.0.0.1:4173/"
while [ $# -gt 0 ]; do
  case "$1" in
    --app) APP="$2"; shift 2 ;;
    --dossier) DOSSIER="$2"; shift 2 ;;
    --node) NODE_DIR="$2"; shift 2 ;;
    --journal) JOURNAL="$2"; shift 2 ;;
    --adresse) ADRESSE="$2"; shift 2 ;;
    *) echo "Option inconnue : $1" >&2; exit 2 ;;
  esac
done

if ! xcode-select -p >/dev/null 2>&1 || ! xcrun --find swiftc >/dev/null 2>&1; then
  echo "Outils de développement d'Apple absents (compilateur Swift) : xcode-select --install" >&2
  exit 3
fi

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
NOUVELLE="$TMP/Lumen.app"
mkdir -p "$NOUVELLE/Contents/MacOS" "$NOUVELLE/Contents/Resources"

# 1. Le programme (macOS 13 au moins : ouverture au démarrage par SMAppService)
xcrun swiftc -O -parse-as-library -target "$(uname -m)-apple-macos13.0" -o "$NOUVELLE/Contents/MacOS/Lumen" "$ICI/Lumen.swift" \
  -framework Cocoa -framework WebKit -framework UserNotifications -framework ServiceManagement

# 2. L'icône, dessinée par le programme
"$NOUVELLE/Contents/MacOS/Lumen" --ecrire-icone "$TMP/Lumen.iconset"
iconutil -c icns "$TMP/Lumen.iconset" -o "$NOUVELLE/Contents/Resources/Lumen.icns"

# 3. Info.plist : identité, icône, micro, et où trouver Lumen (lu par Lumen.swift)
echappe() { printf '%s' "$1" | sed -e 's/&/\&amp;/g' -e 's/</\&lt;/g' -e 's/>/\&gt;/g'; }
cat >"$NOUVELLE/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleName</key><string>Lumen</string>
  <key>CFBundleDisplayName</key><string>Lumen</string>
  <key>CFBundleIdentifier</key><string>fr.nixovel.lumen</string>
  <key>CFBundleExecutable</key><string>Lumen</string>
  <key>CFBundleIconFile</key><string>Lumen</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>2.0</string>
  <key>CFBundleVersion</key><string>2</string>
  <key>LSMinimumSystemVersion</key><string>13.0</string>
  <key>LSApplicationCategoryType</key><string>public.app-category.productivity</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>NSHumanReadableCopyright</key><string>© 2026 Nixovel. Tous droits réservés.</string>
  <key>NSMicrophoneUsageDescription</key><string>Lumen écoute votre voix pour la conversation vocale. Tout reste sur ce Mac.</string>
  <key>NSAppTransportSecurity</key><dict><key>NSAllowsLocalNetworking</key><true/></dict>
  <key>LumenAdresse</key><string>$(echappe "$ADRESSE")</string>
  <key>LumenDossierApp</key><string>$(echappe "$DOSSIER")</string>
  <key>LumenNode</key><string>$(echappe "$NODE_DIR")</string>
  <key>LumenJournal</key><string>$(echappe "$JOURNAL")</string>
</dict></plist>
PLIST
plutil -lint "$NOUVELLE/Contents/Info.plist" >/dev/null

# 4. Signature locale (ad hoc) : notifications et ouverture au démarrage la demandent
codesign --force --sign - "$NOUVELLE" >/dev/null 2>&1 || echo "Signature locale impossible : l'application marchera, sans notifications peut-être." >&2

# 5. Remplace l'ancienne d'un coup (application de bureau ou ancien lanceur en script)
mkdir -p "$(dirname "$APP")"
rm -rf "$APP.ancienne"
[ -e "$APP" ] && mv "$APP" "$APP.ancienne"
mv "$NOUVELLE" "$APP"
rm -rf "$APP.ancienne"
LSREGISTER=/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister
[ -x "$LSREGISTER" ] && "$LSREGISTER" -f "$APP" >/dev/null 2>&1 || true
echo "$APP"
