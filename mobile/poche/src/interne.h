/* Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
 *
 * Poche, partie interne : ce que partagent poche.c (lecture du GGUF, tokeniseur, couches, générateur) et experts.c
 * (modèles à experts : routeur, cache d'experts en mémoire, experts lus sur la flash). Rien de ceci n'est public :
 * l'appli ne voit que include/poche.h.
 */
#ifndef POCHE_INTERNE_H
#define POCHE_INTERNE_H

#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/types.h>

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "gguf.h"
#include "poche.h"

#define MAX_COUCHES 160
#define MAX_INSTANTANES 3
#define MORCEAU 256            /* jetons par passe : borne la mémoire des activations sur le téléphone */
#define MORCEAU_FLASH 1024     /* experts sur la flash : chaque morceau du prompt relit presque tous les experts */
#define NOEUDS_MAX 16384
#define MAX_ZONES 8
#define MAX_LECTEURS 8

/* Architectures (general.architecture) */
enum { ARCH_QWEN35 = 0, ARCH_QWEN3 = 1, ARCH_GEMMA4 = 2 };

typedef struct {
    int arch;
    int couches, plongement, ff, tetes, tetes_kv, dim_tete, dim_valeur, dims_rope, sections[4], intervalle, noyau;
    int tetes_k, dim_k, tetes_v, dim_v, interieur, canaux, vocab, contexte;
    int experts, actifs, ff_expert; /* 0 expert : FFN dense */
    float base_rope, eps;
    float echelle_rope;       /* 1 / rope.scaling.factor (interpolation linéaire), 1 sans */
    float echelle_attention;  /* attention.scale, 1/√D sans */
    /* gemma4 : couches à fenêtre glissante (W jetons, leur propre RoPE), têtes plus petites ; logits adoucis */
    int fenetre, dims_rope_fen;
    float base_rope_fen, adoucir; /* adoucir : final_logit_softcapping (0 : sans) */
} dims_t;

enum { PORTE = 0, HAUT = 1, BAS = 2 }; /* les trois matrices d'un expert (gate, up, down) */

typedef struct {
    int gdn;
    struct ggml_tensor *attn_norm, *post_norm, *ffn_gate, *ffn_up, *ffn_down;
    struct ggml_tensor *attn_qkv, *attn_gate, *ssm_a, *ssm_alpha, *ssm_beta, *ssm_conv1d, *ssm_dt_bias, *ssm_norm,
        *ssm_out;
    struct ggml_tensor *attn_q, *attn_k, *attn_v, *attn_q_norm, *attn_k_norm, *attn_output;
    struct ggml_tensor *conv, *S, *K, *V; /* état */
    /* experts : routeur et tenseurs empilés [E, Fe, N] (porte, haut) et [Fe, E, N] (bas) */
    struct ggml_tensor *routeur, *exps[3];
    /* experts sur la flash : où lire chaque matrice d'un expert dans le fichier, et le cache de la couche */
    off_t dans_fichier[3];   /* début du tenseur empilé */
    size_t par_expert[3];    /* octets d'un expert (nb[2] du tenseur empilé) */
    struct ggml_tensor *place[3]; /* cache : [E, Fe, P], [E, Fe, P], [Fe, E, P] */
    int16_t *place_de;       /* [N] : place de l'expert dans le cache, -1 s'il n'y est pas */
    int16_t *expert_de;      /* [P] : expert rangé dans la place, -1 si libre */
    uint64_t *usage;         /* [P] : dernier emploi (le moins récent est remplacé) */
    int zone;                /* zone tampon de même format */
    /* gemma4 : forme de la couche (fenêtre glissante ou globale), normes autour de l'attention et du FFN, échelles */
    int fen, hkv, D, Dv;
    float echelle;           /* layer_output_scale (1 sans) */
    struct ggml_tensor *post_attn_norm, *post_ffw_norm, *post_ffw_norm_1, *post_ffw_norm_2, *pre_ffw_norm_2;
    struct ggml_tensor *gain_routeur, *echelles_experts; /* ffn_gate_inp.scale [E], ffn_down_exps.scale [N] */
    struct ggml_tensor *echelle_t;                       /* layer_output_scale (lu après la projection) */
} couche_t;

/* Zone tampon : places des experts qu'un long prompt demande en plus du cache, sans rien en évincer (comme les zones
 * de cache_experts.py). Une par format (types des trois matrices), partagée par les couches de ce format. */
typedef struct {
    enum ggml_type types[3];
    struct ggml_tensor *place[3];
} zone_t;

typedef struct {
    int fd;
    off_t debut;
    size_t n;
    void *dans;
} lecture_t;

/* Fils de lecture des experts (lectures parallèles, comme es/lecteur.py sur le Mac) */
typedef struct {
    pthread_t fils[MAX_LECTEURS];
    int n;
    pthread_mutex_t verrou;
    pthread_cond_t travail, fini;
    lecture_t *taches;
    int n_taches, prochaine, finies, erreurs, quitter;
} lecteurs_t;

typedef struct {
    int n;            /* longueur (0 : libre) */
    int32_t *ids;
    void *donnees;    /* états GDN, à la suite */
    uint64_t usage;
    int prioritaire;  /* pris à la frontière « stable » (consignes et outils) */
} instantane_t;

/* Table de hachage d'identifiants (adressage ouvert) : les clés sont des chaînes du GGUF, retrouvées par l'index */
typedef struct {
    int32_t *t;
    uint32_t masque;
} table_t;

/* Une projection en mémoire d'une partie du fichier (tenseurs consécutifs) */
typedef struct {
    void *adresse;
    size_t taille;
    ggml_backend_buffer_t buf;
} carte_t;

/* Entrées d'une passe de T jetons : positions [4T], lignes du cache [T], masque causal [n, T] (NULL si T = 1),
 * masque des couches à fenêtre [n − debut_fen, T] (gemma4, NULL si inutile) : les clés lues vont de debut_fen à n ;
 * cache circulaire (m->circ > 0) : [circ, T], toutes les places, chacune avec la position qu'elle tient. */
typedef struct {
    struct ggml_tensor *ids, *pos, *lignes, *masque, *masque_fen;
    struct ggml_tensor *lignes_fen; /* cache circulaire des couches à fenêtre : place = position mod circ */
    int debut_fen;
} entrees_t;

struct poche_modele {
    int fd;
    carte_t *cartes;
    int n_cartes;
    struct gguf_context *gguf;
    struct ggml_context *meta, *ctx_etat;
    ggml_backend_t cpu;
    ggml_threadpool_t pool;
    ggml_backend_buffer_t buf_etat;
    ggml_gallocr_t galloc;
    dims_t d;
    couche_t c[MAX_COUCHES];
    struct ggml_tensor *emb, *sortie, *norme_sortie, *rope_freqs;
    int capacite, fils, max_instantanes;
    /* gemma4 : les couches à fenêtre gardent leurs clés dans un cache circulaire de circ places (W + morceau − 1 :
       une requête n'en voit que W, une passe en écrit au plus un morceau) ; 0 : caches linéaires */
    int circ;
    /* instantanés : ce qu'il faut recopier (états GDN, fenêtre des caches circulaires), rangé dans un fichier
       temporaire (une place par instantané) plutôt qu'en mémoire ; fd_etat < 0 : en mémoire */
    size_t octets_instantane;
    int fd_etat;
    enum ggml_type type_kv;
    size_t octets_poids, octets_etat_gdn, octets_kv;
    /* experts */
    int flash;               /* 1 : experts lus sur la flash dans un cache en mémoire ; 0 : tout projeté (mmap) */
    int places, places_zone, n_zones;
    zone_t zones[MAX_ZONES];
    int fd_experts, lecteurs_prets;
    struct ggml_context *ctx_experts;
    ggml_backend_buffer_t buf_experts;
    size_t octets_experts, octets_cache;
    lecteurs_t lecteurs;
    uint64_t horloge_experts;
    uint8_t *tmp_utilise;    /* [N] */
    int16_t *tmp_rang;       /* [N] */
    int32_t *tmp_liste;      /* [N] */
    uint64_t experts_lus, experts_trouves, octets_lus;
    double s_lecture;
    /* séquence */
    int n;
    int32_t *ids;
    instantane_t inst[MAX_INSTANTANES];
    uint64_t horloge;
    float *logits;
    volatile int arret;
    /* tokeniseur : BPE par octets (gpt2), ou BPE à métaespace « ▁ » et repli <0xXX> (gemma4) */
    int tok_gemma4;
    int32_t octet_vers_id[256];
    int vocab;
    const char **jetons;
    uint32_t *lg_jetons;
    int32_t *types;
    int n_fusions;
    const char **fusions;
    uint32_t *lg_fusions;
    table_t t_vocab, t_fusions;
    char car_octet[256][3];
    int lg_car_octet[256];
    int16_t octet_de_car[0x200];
    char *infos;
};

/* poche.c */
void poche_dire(char *erreur, size_t taille, const char *format, ...);
double poche_maintenant(void);
struct ggml_tensor *poche_rms(struct ggml_context *ctx, struct ggml_tensor *x, struct ggml_tensor *gain, float eps);
/* Entrées d'une passe de T jetons à partir de m->n, créées dans ctx (sans données) puis remplies après allocation */
void poche_creer_entrees(poche_modele *m, struct ggml_context *ctx, int T, entrees_t *e);
void poche_remplir_entrees(poche_modele *m, int T, const entrees_t *e, const int32_t *ids);
/* Plongements des jetons (× √E chez gemma4) */
struct ggml_tensor *poche_plongements(poche_modele *m, struct ggml_context *ctx, const entrees_t *e);
/* x ← x + mélangeur de la couche l (GDN ou attention), sur rms_norm(x) · attn_norm */
struct ggml_tensor *poche_melangeur(poche_modele *m, struct ggml_context *ctx, struct ggml_cgraph *gf, int l,
                                    struct ggml_tensor *x, int T, int n, const entrees_t *e);
/* FFN à experts de la couche l, en deux temps autour des experts : debut rend l'entrée des experts (a), les logits du
 * routeur (rl) et ce qu'il faut garder pour finir (garde : partie dense de gemma4, NULL sinon) ; fin rend la sortie
 * de la couche à partir du résidu x et de la somme des experts (moe). */
void poche_ffn_debut(poche_modele *m, struct ggml_context *ctx, int l, struct ggml_tensor *x, struct ggml_tensor **a,
                     struct ggml_tensor **rl, struct ggml_tensor **garde);
struct ggml_tensor *poche_ffn_fin(poche_modele *m, struct ggml_context *ctx, int l, struct ggml_tensor *x,
                                  struct ggml_tensor *garde, struct ggml_tensor *moe);
/* Logits de la dernière ligne de x [E, T] (adoucis chez gemma4) */
struct ggml_tensor *poche_logits_graphe(poche_modele *m, struct ggml_context *ctx, struct ggml_tensor *x, int T);

/* experts.c */
/* Experts calculés dans le graphe (tout projeté) : routeur softmax sur rl [N, T], k plus grands, poids renormalisés
 * (× échelle de l'expert chez gemma4), SwiGLU (qwen3moe) ou GeGLU à porte et haut fusionnés (gemma4), sur a [E, T]. */
struct ggml_tensor *experts_graphe(poche_modele *m, struct ggml_context *ctx, couche_t *c, struct ggml_tensor *a,
                                   struct ggml_tensor *rl, int T);
/* Dit si le tenseur nommé est une matrice d'experts empilée (blk.N.ffn_{gate,up,down}_exps.weight) */
int experts_empiles(const char *nom);
/* Experts d'un modèle ouvert : tout projeté si `budget` = 0 ou s'il suffit, sinon lus sur la flash dans un cache
 * en mémoire de `budget` octets (zone tampon comprise). Rend 0 en cas d'échec. */
int experts_preparer(poche_modele *m, const char *chemin, size_t budget, int places_zone, char *erreur, size_t taille);
/* Une passe de T jetons, experts sur la flash (le routeur choisit, les experts manquants sont lus, puis calculés) */
int experts_passe(poche_modele *m, const int32_t *ids, int T, int logits, char *erreur, size_t taille);
void experts_fermer(poche_modele *m);

#endif
