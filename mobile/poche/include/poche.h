/* Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
 *
 * Poche : le moteur de Lumen pour le téléphone (iPhone et Android), en C, sur la même copie de ggml que le moteur du
 * Mac (moteur/ggml, v1.1.1, MIT). Même découpe que moteur/lumen_moteur :
 *   - ici (natif) : lecture du GGUF en mmap, tokeniseur BPE par octets (tokeniseurs/bpe_octets.py), architectures
 *     qwen35, qwen3 et qwen3moe (architectures/qwen35.py et qwen3.py, calculées comme calcul/ggml/calcul.py), cache
 *     d'experts lus sur la flash (cache_experts.py), générateur et échantillonnage, états et instantanés ;
 *   - dans l'appli (TypeScript, mobile/src/poche/) : le rôle de serveur.py et de Strata : gabarit de discussion,
 *     pré-découpage du texte, analyse de la sortie (réflexion, appels d'outils), même flux que /lumen/api/chat.
 *
 * Un seul fil appelle le modèle à la fois ; poche_arreter peut venir d'un autre fil.
 */
#ifndef POCHE_H
#define POCHE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct poche_modele poche_modele;

/* Réglages de chargement. Modes mémoire, comme le moteur du Mac :
 *   rapide  : cache KV en f16, 3 instantanés de conversation, poids préchargés (madvise WILLNEED) ;
 *   econome : cache KV en q8_0, 1 instantané, poids lus à la demande sur la flash (mmap seul).
 * Modèle à experts (qwen3moe) : si ses experts dépassent `octets_experts`, ils ne sont pas projetés en mémoire mais
 * lus sur la flash à la demande, dans un cache de cette taille (les plus récemment servis y restent), comme le moteur
 * du Mac (cache_experts.py). 0 : tout projeté (le système garde en mémoire ce qu'il peut). */
typedef struct {
    int contexte;            /* positions au plus (0 : 4096) */
    int fils;                /* fils de calcul (0 : 4) */
    int econome;             /* 0 : rapide, 1 : économe */
    int64_t octets_experts;  /* mémoire pour les experts (cache et zone tampon) ; 0 : tout projeté */
    int places_zone;         /* places de la zone tampon des longs prompts (0 : automatique ; réglage d'essai) */
} poche_options;

typedef struct {
    float temperature; /* 0 : glouton */
    float top_p;       /* 0 ou 1 : sans */
    int top_k;         /* 0 : sans */
    float min_p;       /* 0 : sans */
    uint64_t graine;
    int max_jetons;    /* 0 : jusqu'à la fin du contexte */
} poche_echantillonnage;

typedef struct {
    int jetons_prompt;     /* lus pour cette demande */
    int jetons_repris;     /* repris de l'état ou d'un instantané (non relus) */
    int jetons_produits;
    double s_prompt;       /* secondes de lecture du prompt */
    double s_production;   /* secondes de production */
    int64_t experts_lus;      /* experts sur la flash : lus pendant la demande */
    int64_t experts_trouves;  /* … déjà dans le cache */
    int64_t octets_lus;
    double s_lecture;         /* secondes passées à les lire */
} poche_stats;

/* Appelé pour chaque jeton produit (y compris le jeton d'arrêt) ; rendre une valeur non nulle arrête la production. */
typedef int (*poche_rappel)(void *utilisateur, int32_t jeton);

/* Ouvre un modèle GGUF. NULL en cas d'échec, avec la raison (en français) dans `erreur`. */
poche_modele *poche_ouvrir(const char *chemin, const poche_options *options, char *erreur, size_t taille_erreur);

/* Description du modèle en JSON (valable jusqu'à poche_fermer) : architecture, nom, contexte, vocabulaire, pre,
 * jetons spéciaux {"texte": id}, arrêts, taille des poids, mémoire estimée. */
const char *poche_infos(const poche_modele *m);

/* BPE d'UN morceau déjà pré-découpé (texte UTF-8, sans jeton spécial) : rend le nombre d'identifiants écrits, ou -1
 * si `max` est trop petit. */
int poche_encoder(const poche_modele *m, const char *texte, size_t n, int32_t *ids, int max);

/* Octets d'un jeton (un caractère UTF-8 peut être coupé entre deux jetons) : rend leur nombre, ou -1. */
int poche_octets(const poche_modele *m, int32_t id, char *tampon, int taille);

/* Lit `ids` (le prompt entier : ce qui est déjà dans l'état ou dans un instantané n'est pas relu) puis produit.
 * `stable` : longueur du début qui restera le même (consignes et outils) : un instantané y est pris.
 * Rend le nombre de jetons produits, ou -1 (erreur dans `erreur`). */
int poche_generer(poche_modele *m, const int32_t *ids, int n, int stable, const int32_t *arrets, int n_arrets,
                  const poche_echantillonnage *e, poche_rappel rappel, void *utilisateur, poche_stats *stats,
                  char *erreur, size_t taille_erreur);

/* Logits du dernier jeton lu (ceux qui ont donné le jeton que le rappel reçoit) : vocabulaire flottants (essais). */
const float *poche_logits(const poche_modele *m);

/* Demande l'arrêt de la production en cours (depuis n'importe quel fil). */
void poche_arreter(poche_modele *m);

void poche_fermer(poche_modele *m);

#ifdef __cplusplus
}
#endif

#endif
