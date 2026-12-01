# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
# Moteur de poche pour Android : Poche et ggml (../CMakeLists.txt, comme pour l'iPhone) et le pont JNI
# (poche_jni.c), en une bibliothèque partagée libpoche_jni.so. Construite par Gradle (android/app/build.gradle,
# externalNativeBuild) avec le CMake et le NDK du SDK Android, sans téléchargement.
# Processeur : ARMv8.2 avec produit scalaire (dotprod) et f16 (Cortex-A55/A75 et plus récents : Galaxy A13, A53…).
cmake_minimum_required(VERSION 3.14)
project(poche_android C CXX)

add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/.. poche)
add_library(poche_jni SHARED poche_jni.c)
target_link_libraries(poche_jni poche log)
