/* Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
 *
 * Pont JNI du moteur de poche pour Android (côté Java : fr.nixovel.lumen.Poche, appelé par MoteurPlugin.java, même
 * contrat que MoteurPlugin.swift sur l'iPhone). Les textes du moteur (description JSON, erreurs) passent en octets
 * UTF-8 : Java les décode lui-même (NewStringUTF n'accepte pas tout l'UTF-8).
 */
#include <jni.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "poche.h"

static jbyteArray octets_de(JNIEnv *env, const char *s, size_t n) {
    jbyteArray b = (*env)->NewByteArray(env, (jsize)n);
    if (b && n) (*env)->SetByteArrayRegion(env, b, 0, (jsize)n, (const jbyte *)s);
    return b;
}

/* erreur : tableau Java byte[1][] où ranger le message (peut être null) */
static void poser_erreur(JNIEnv *env, jobjectArray erreur, const char *message) {
    if (!erreur || (*env)->GetArrayLength(env, erreur) < 1) return;
    jbyteArray b = octets_de(env, message, strlen(message));
    (*env)->SetObjectArrayElement(env, erreur, 0, b);
}

static poche_modele *modele(jlong m) { return (poche_modele *)(intptr_t)m; }

JNIEXPORT jlong JNICALL Java_fr_nixovel_lumen_Poche_ouvrir(JNIEnv *env, jclass classe, jstring chemin, jint contexte, jint fils,
                                                          jboolean econome, jlong experts, jobjectArray erreur) {
    (void)classe;
    const char *c = (*env)->GetStringUTFChars(env, chemin, NULL);
    if (!c) return 0;
    poche_options o = { contexte, fils, econome ? 1 : 0, experts, 0 };
    char e[512] = { 0 };
    poche_modele *m = poche_ouvrir(c, &o, e, sizeof e);
    (*env)->ReleaseStringUTFChars(env, chemin, c);
    if (!m) {
        poser_erreur(env, erreur, e[0] ? e : "Ouverture du modèle impossible");
        return 0;
    }
    return (jlong)(intptr_t)m;
}

JNIEXPORT jbyteArray JNICALL Java_fr_nixovel_lumen_Poche_infos(JNIEnv *env, jclass classe, jlong m) {
    (void)classe;
    const char *j = poche_infos(modele(m));
    return j ? octets_de(env, j, strlen(j)) : NULL;
}

/* BPE d'un morceau (octets UTF-8) ; null si trop long */
JNIEXPORT jintArray JNICALL Java_fr_nixovel_lumen_Poche_encoder(JNIEnv *env, jclass classe, jlong m, jbyteArray texte) {
    (void)classe;
    jsize n = (*env)->GetArrayLength(env, texte);
    jbyte *t = (*env)->GetByteArrayElements(env, texte, NULL);
    int max = 1 << 16;
    int32_t *ids = malloc(sizeof(int32_t) * (size_t)max);
    int k = ids && t ? poche_encoder(modele(m), (const char *)t, (size_t)n, ids, max) : -1;
    if (t) (*env)->ReleaseByteArrayElements(env, texte, t, JNI_ABORT);
    jintArray r = NULL;
    if (k >= 0) {
        r = (*env)->NewIntArray(env, k);
        if (r && k) (*env)->SetIntArrayRegion(env, r, 0, k, (const jint *)ids);
    }
    free(ids);
    return r;
}

JNIEXPORT jbyteArray JNICALL Java_fr_nixovel_lumen_Poche_octets(JNIEnv *env, jclass classe, jlong m, jint id) {
    (void)classe;
    char tampon[1024];
    int k = poche_octets(modele(m), id, tampon, (int)sizeof tampon);
    return octets_de(env, tampon, k > 0 ? (size_t)k : 0);
}

typedef struct {
    JNIEnv *env;
    jobject rappel;
    jmethodID jeton;
} flux_t;

/* Chaque jeton produit va à Rappel.jeton(id) ; vrai : arrêter */
static int recevoir(void *u, int32_t id) {
    flux_t *f = u;
    jboolean stop = (*f->env)->CallBooleanMethod(f->env, f->rappel, f->jeton, (jint)id);
    if ((*f->env)->ExceptionCheck(f->env)) {
        (*f->env)->ExceptionClear(f->env);
        return 1;
    }
    return stop ? 1 : 0;
}

/* Rend [produits, jetons_prompt, jetons_repris, s_prompt, s_production, experts_lus, experts_trouves, octets_lus,
 * s_lecture], ou null (erreur dans `erreur`). */
JNIEXPORT jdoubleArray JNICALL Java_fr_nixovel_lumen_Poche_generer(JNIEnv *env, jclass classe, jlong m, jintArray ids, jint stable,
                                                                  jintArray arrets, jfloat temperature, jfloat top_p, jint top_k,
                                                                  jfloat min_p, jlong graine, jint max, jobject rappel,
                                                                  jobjectArray erreur) {
    (void)classe;
    jclass c = (*env)->GetObjectClass(env, rappel);
    flux_t f = { env, rappel, (*env)->GetMethodID(env, c, "jeton", "(I)Z") };
    if (!f.jeton) {
        if ((*env)->ExceptionCheck(env)) (*env)->ExceptionClear(env);
        poser_erreur(env, erreur, "Rappel des jetons introuvable");
        return NULL;
    }
    jsize n = (*env)->GetArrayLength(env, ids);
    jsize na = arrets ? (*env)->GetArrayLength(env, arrets) : 0;
    jint *pi = (*env)->GetIntArrayElements(env, ids, NULL);
    jint *pa = na ? (*env)->GetIntArrayElements(env, arrets, NULL) : NULL;
    poche_echantillonnage e = { temperature, top_p, top_k, min_p, (uint64_t)graine, max };
    poche_stats s;
    memset(&s, 0, sizeof s);
    char message[512] = { 0 };
    int r = poche_generer(modele(m), (const int32_t *)pi, (int)n, stable, (const int32_t *)pa, (int)na, &e, recevoir, &f, &s, message,
                          sizeof message);
    (*env)->ReleaseIntArrayElements(env, ids, pi, JNI_ABORT);
    if (pa) (*env)->ReleaseIntArrayElements(env, arrets, pa, JNI_ABORT);
    if (r < 0) {
        poser_erreur(env, erreur, message[0] ? message : "Échec de la production");
        return NULL;
    }
    double v[9] = { r, s.jetons_prompt, s.jetons_repris, s.s_prompt, s.s_production, (double)s.experts_lus, (double)s.experts_trouves,
                    (double)s.octets_lus, s.s_lecture };
    jdoubleArray sortie = (*env)->NewDoubleArray(env, 9);
    if (sortie) (*env)->SetDoubleArrayRegion(env, sortie, 0, 9, v);
    return sortie;
}

JNIEXPORT void JNICALL Java_fr_nixovel_lumen_Poche_arreter(JNIEnv *env, jclass classe, jlong m) {
    (void)env;
    (void)classe;
    if (m) poche_arreter(modele(m));
}

JNIEXPORT void JNICALL Java_fr_nixovel_lumen_Poche_fermer(JNIEnv *env, jclass classe, jlong m) {
    (void)env;
    (void)classe;
    if (m) poche_fermer(modele(m));
}
