// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
package fr.nixovel.lumen;

/**
 * Le moteur de poche (mobile/poche, en C) vu de Java : pont JNI de mobile/poche/android/poche_jni.c, bibliothèque
 * libpoche_jni.so construite par Gradle. Un modèle ouvert est un pointeur (long) ; un seul fil l'utilise à la fois,
 * sauf arreter (depuis n'importe quel fil). Textes du moteur en octets UTF-8.
 */
final class Poche {
    static {
        System.loadLibrary("poche_jni");
    }

    private Poche() {}

    /** Reçoit chaque jeton produit (y compris le jeton d'arrêt) ; vrai : arrêter la production. */
    interface Rappel {
        boolean jeton(int id);
    }

    /** 0 en cas d'échec, la raison dans erreur[0] */
    static native long ouvrir(String chemin, int contexte, int fils, boolean econome, long octetsExperts, byte[][] erreur);

    static native byte[] infos(long modele);

    /** BPE d'un morceau de texte pré-découpé ; null s'il est trop long */
    static native int[] encoder(long modele, byte[] texte);

    static native byte[] octets(long modele, int id);

    /** [produits, jetons_prompt, jetons_repris, s_prompt, s_production, experts_lus, experts_trouves, octets_lus,
     *  s_lecture], ou null (raison dans erreur[0]) */
    static native double[] generer(long modele, int[] ids, int stable, int[] arrets, float temperature, float topP, int topK, float minP,
                                   long graine, int max, Rappel rappel, byte[][] erreur);

    static native void arreter(long modele);

    static native void fermer(long modele);
}
