#!/bin/zsh
# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
# Construit le moteur de poche pour iOS : ggml (moteur/ggml) + Poche, en une bibliothèque statique par cible
# (simulateur arm64, iPhone arm64), réunies dans construit/PocheC.xcframework (utilisé par LumenPoche.podspec).
#   ./construire.sh            les deux cibles
#   ./construire.sh simulateur la cible du simulateur seulement
# CMake et Ninja : ceux du SDK Android s'ils ne sont pas dans le PATH (aucun téléchargement).
# iPhone : processeur ARMv8.2 avec produit scalaire (dotprod) et f16, soit puce A13 (iPhone 11) ou plus récente.
set -euo pipefail
ICI=${0:A:h}
CMAKE=${CMAKE:-$(command -v cmake || ls -d ~/Library/Android/sdk/cmake/*/bin/cmake | tail -1)}
NINJA=${NINJA:-$(command -v ninja || echo ${CMAKE:h}/ninja)}
SORTIE=$ICI/construit
if (( $# )); then CIBLES=("$@"); else CIBLES=(simulateur iphone); fi

construire() {
  local nom=$1 sysroot=$2
  local b=$SORTIE/build-$nom
  "$CMAKE" -S "$ICI" -B "$b" -G Ninja -DCMAKE_MAKE_PROGRAM="$NINJA" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_SYSTEM_NAME=iOS -DCMAKE_OSX_SYSROOT=$sysroot -DCMAKE_OSX_ARCHITECTURES=arm64 \
    -DCMAKE_OSX_DEPLOYMENT_TARGET=15.0 -DGGML_NATIVE=OFF -DGGML_METAL=OFF \
    -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16 > "$b.log" 2>&1 || { tail -20 "$b.log"; exit 1; }
  "$CMAKE" --build "$b" -j 8 >> "$b.log" 2>&1 || { tail -30 "$b.log"; exit 1; }
  mkdir -p "$SORTIE/$nom"
  libtool -static -o "$SORTIE/$nom/libPocheC.a" "$b/libpoche.a" "$b/ggml/src/libggml.a" \
    "$b/ggml/src/libggml-base.a" "$b/ggml/src/libggml-cpu.a" 2>/dev/null
  echo "$nom : $(du -h "$SORTIE/$nom/libPocheC.a" | cut -f1)"
}

mkdir -p "$SORTIE/entetes"
cp "$ICI/include/poche.h" "$SORTIE/entetes/"
cat > "$SORTIE/entetes/module.modulemap" <<'MODULE'
module PocheC {
    header "poche.h"
    export *
}
MODULE
for c in $CIBLES; do
  case $c in
    simulateur) construire simulateur iphonesimulator ;;
    iphone) construire iphone iphoneos ;;
  esac
done
rm -rf "$SORTIE/PocheC.xcframework"
args=()
for c in $CIBLES; do args+=(-library "$SORTIE/$c/libPocheC.a" -headers "$SORTIE/entetes"); done
xcodebuild -create-xcframework $args -output "$SORTIE/PocheC.xcframework" > /dev/null
echo "construit/PocheC.xcframework prêt"
