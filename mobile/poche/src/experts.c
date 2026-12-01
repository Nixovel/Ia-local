/* Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
 *
 * Poche : modèles à experts (qwen3moe, gemma4), comme le moteur du Mac (architectures/qwen3.py et gemma4.py pour le
 * calcul, cache_experts.py pour la mémoire).
 *
 * Bloc d'experts d'une couche (T jetons ; ce qui l'entoure, normes et partie dense, est dans poche.c : poche_ffn_debut
 * et poche_ffn_fin) :
 *   p = softmax(logits du routeur) sur les N experts ; les k plus grands ; poids = p_e / Σ p (choisis), × l'échelle de
 *   l'expert chez gemma4 ; Σ poids · bas_e · act(porte_e · a, haut_e · a), act = SwiGLU (qwen3moe) ou GeGLU (gemma4,
 *   porte et haut fusionnés dans un seul tenseur : la porte d'abord)
 *
 * Deux façons de tenir les experts :
 *   - projetés : le fichier entier en mmap (comme les autres poids) ; routeur et experts dans le graphe d'une passe.
 *     Pour un modèle qui tient dans la mémoire qu'on lui donne : sur iPhone, ces pages ne comptent pas dans la limite
 *     de l'appli et le système garde ce qu'il peut.
 *   - sur la flash : les experts ne sont PAS projetés ; chaque couche a un cache de P places (un expert par place, ses
 *     trois matrices dans leur format du GGUF), le moins récemment servi est remplacé. Un graphe par couche : le
 *     routeur est calculé, les experts choisis absents du cache sont lus sur la flash (plusieurs fils, pread, hors du
 *     cache de fichiers du système sur Apple : F_NOCACHE, comme es/lecteur.py), puis calculés. Long prompt : les
 *     experts qui ne tiennent pas dans les places libres passent par une zone tampon de Z places, par groupes, sans
 *     rien évincer du cache (les experts « chauds » de la génération y restent, comme les zones de cache_experts.py).
 *     ggml_mul_mat_id saute les identifiants -1 : chaque groupe ne calcule que ses experts.
 * La mémoire de l'appli est alors bornée : cache + zone + poids partagés (projetés) + caches K, V.
 */
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "interne.h"

#define LECTEURS 4
#define NOEUDS_SEGMENT 2048

/* ================================================================================================= lecteurs */

static int lire_morceau(const lecture_t *t) {
    char *p = t->dans;
    off_t o = t->debut;
    size_t n = t->n;
    while (n) {
        ssize_t r = pread(t->fd, p, n > ((size_t)1 << 26) ? ((size_t)1 << 26) : n, o);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return 0;
        p += r, o += r, n -= (size_t)r;
    }
    return 1;
}

static void *lecteur(void *x) {
    lecteurs_t *L = x;
    pthread_mutex_lock(&L->verrou);
    for (;;) {
        while (!L->quitter && L->prochaine >= L->n_taches) pthread_cond_wait(&L->travail, &L->verrou);
        if (L->quitter) break;
        lecture_t t = L->taches[L->prochaine++];
        pthread_mutex_unlock(&L->verrou);
        int ok = lire_morceau(&t);
        pthread_mutex_lock(&L->verrou);
        if (!ok) L->erreurs++;
        if (++L->finies == L->n_taches) pthread_cond_signal(&L->fini);
    }
    pthread_mutex_unlock(&L->verrou);
    return NULL;
}

static int lecteurs_demarrer(lecteurs_t *L, int n) {
    memset(L, 0, sizeof *L);
    pthread_mutex_init(&L->verrou, NULL);
    pthread_cond_init(&L->travail, NULL);
    pthread_cond_init(&L->fini, NULL);
    for (int i = 0; i < n && i < MAX_LECTEURS; i++) {
        if (pthread_create(&L->fils[i], NULL, lecteur, L) != 0) break;
        L->n++;
    }
    return L->n > 0;
}

static void lecteurs_arreter(lecteurs_t *L) {
    pthread_mutex_lock(&L->verrou);
    L->quitter = 1;
    pthread_cond_broadcast(&L->travail);
    pthread_mutex_unlock(&L->verrou);
    for (int i = 0; i < L->n; i++) pthread_join(L->fils[i], NULL);
    pthread_mutex_destroy(&L->verrou);
    pthread_cond_destroy(&L->travail);
    pthread_cond_destroy(&L->fini);
    L->n = 0;
}

/* Lit toutes les tâches (en parallèle) et attend la fin ; rend 0 si une lecture a échoué. */
static int lire_tout(poche_modele *m, lecture_t *taches, int n) {
    if (!n) return 1;
    lecteurs_t *L = &m->lecteurs;
    double t0 = poche_maintenant();
    pthread_mutex_lock(&L->verrou);
    L->taches = taches, L->n_taches = n, L->prochaine = 0, L->finies = 0, L->erreurs = 0;
    pthread_cond_broadcast(&L->travail);
    while (L->finies < n) pthread_cond_wait(&L->fini, &L->verrou);
    int ok = !L->erreurs;
    L->n_taches = 0, L->prochaine = 0;
    pthread_mutex_unlock(&L->verrou);
    m->s_lecture += poche_maintenant() - t0;
    for (int i = 0; i < n; i++) m->octets_lus += taches[i].n;
    return ok;
}

/* ======================================================================================================== calcul */

int experts_empiles(const char *nom) {
    return strncmp(nom, "blk.", 4) == 0 && strstr(nom, "_exps.weight") != NULL;
}

/* Σ_j poids_j · bas(act(porte · a, haut · a)) pour les experts `ids` [k, T] (-1 : sauté), poids w [1, k, T] ;
 * as[HAUT] NULL : porte et haut fusionnés dans as[PORTE] ([E, 2·Fe, N], la porte d'abord). */
static struct ggml_tensor *chaine(struct ggml_context *ctx, struct ggml_tensor *const as[3], struct ggml_tensor *a,
                                  struct ggml_tensor *ids, struct ggml_tensor *w, int E, int k, int T, int gelu) {
    struct ggml_tensor *b = ggml_reshape_3d(ctx, a, E, 1, T), *f;
    if (as[HAUT]) {
        struct ggml_tensor *g = ggml_mul_mat_id(ctx, as[PORTE], b, ids); /* [Fe, k, T] */
        struct ggml_tensor *u = ggml_mul_mat_id(ctx, as[HAUT], b, ids);
        f = gelu ? ggml_geglu_split(ctx, g, u) : ggml_swiglu_split(ctx, g, u);
    } else {
        struct ggml_tensor *gu = ggml_mul_mat_id(ctx, as[PORTE], b, ids); /* [2·Fe, k, T] */
        f = gelu ? ggml_geglu(ctx, gu) : ggml_swiglu(ctx, gu);
    }
    struct ggml_tensor *y = ggml_mul_mat_id(ctx, as[BAS], f, ids); /* [E, k, T] */
    y = ggml_mul(ctx, y, w);
    struct ggml_tensor *s = ggml_view_2d(ctx, y, E, T, y->nb[2], 0);
    for (int j = 1; j < k; j++) s = ggml_add(ctx, s, ggml_view_2d(ctx, y, E, T, y->nb[2], (size_t)j * y->nb[1]));
    return k == 1 ? ggml_cont(ctx, s) : s;
}

struct ggml_tensor *experts_graphe(poche_modele *m, struct ggml_context *ctx, couche_t *c, struct ggml_tensor *a,
                                   struct ggml_tensor *rl, int T) {
    const int E = m->d.plongement, N = m->d.experts, k = m->d.actifs;
    struct ggml_tensor *p = ggml_soft_max(ctx, rl);                                /* [N, T] */
    struct ggml_tensor *choix = ggml_argsort_top_k(ctx, p, k);                     /* [k, T], du plus probable */
    struct ggml_tensor *w0 = ggml_get_rows(ctx, ggml_reshape_3d(ctx, p, 1, N, T), choix); /* [1, k, T] */
    struct ggml_tensor *w1 = c->echelles_experts
                                 ? ggml_get_rows(ctx, ggml_reshape_3d(ctx, ggml_mul(ctx, p, c->echelles_experts), 1, N, T), choix)
                                 : w0;
    struct ggml_tensor *w = ggml_div(ctx, ggml_reshape_2d(ctx, w1, k, T), ggml_sum_rows(ctx, ggml_reshape_2d(ctx, w0, k, T)));
    return chaine(ctx, c->exps, a, choix, ggml_reshape_3d(ctx, w, 1, k, T), E, k, T, m->d.arch == ARCH_GEMMA4);
}

/* Routeur (calculé dans le graphe, logits r [N, T]) : les k plus grands de chaque jeton, du plus probable (à égalité,
 * le plus petit numéro, comme un tri stable), poids p / Σ p des choisis, × echelles[e] si donné (gemma4). */
static void router(const float *r, int N, int k, int T, const float *echelles, int32_t *choix, float *poids) {
    for (int t = 0; t < T; t++) {
        const float *z = r + (size_t)t * N;
        int32_t *c = choix + (size_t)t * k;
        float *w = poids + (size_t)t * k;
        int nc = 0;
        float max = z[0];
        for (int i = 0; i < N; i++) {
            if (z[i] > max) max = z[i];
            if (nc < k || z[i] > z[c[nc - 1]]) {
                int j = nc < k ? nc++ : k - 1;
                while (j > 0 && z[c[j - 1]] < z[i]) c[j] = c[j - 1], j--;
                c[j] = i;
            }
        }
        double somme = 0;
        for (int i = 0; i < N; i++) somme += expf(z[i] - max);
        float choisis = 0;
        for (int j = 0; j < k; j++) choisis += (w[j] = (float)(expf(z[c[j]] - max) / somme));
        for (int j = 0; j < k; j++) w[j] = (echelles ? w[j] * echelles[c[j]] : w[j]) / choisis;
    }
}

/* ====================================================================================================== cache */

#define SANS GGML_TYPE_COUNT /* matrice absente (porte et haut fusionnés) */

static enum ggml_type type_de(const struct ggml_tensor *t) { return t ? t->type : SANS; }

static int meme_format(const zone_t *z, const couche_t *c) {
    for (int j = 0; j < 3; j++)
        if (z->types[j] != type_de(c->exps[j])) return 0;
    return 1;
}

int experts_preparer(poche_modele *m, const char *chemin, size_t budget, int places_zone, char *erreur,
                     size_t taille) {
    const dims_t *d = &m->d;
    const int N = d->experts, k = d->actifs, L = d->couches;
    const size_t debut = gguf_get_data_offset(m->gguf);
    size_t par_couche = 0; /* octets d'un expert de chaque couche, additionnés */
    m->octets_experts = 0;
    for (int l = 0; l < L; l++) {
        couche_t *c = &m->c[l];
        for (int j = 0; j < 3; j++) {
            c->par_expert[j] = 0;
            if (!c->exps[j]) continue;
            int64_t i = gguf_find_tensor(m->gguf, ggml_get_name(c->exps[j]));
            c->dans_fichier[j] = (off_t)(debut + gguf_get_tensor_offset(m->gguf, i));
            c->par_expert[j] = c->exps[j]->nb[2];
            m->octets_experts += ggml_nbytes(c->exps[j]);
            par_couche += c->par_expert[j];
        }
    }
    if (!budget || budget >= m->octets_experts) return 1; /* tout projeté */
    m->flash = 1;
    /* zones tampon : une par format */
    for (int l = 0; l < L; l++) {
        couche_t *c = &m->c[l];
        int z = 0;
        while (z < m->n_zones && !meme_format(&m->zones[z], c)) z++;
        if (z == m->n_zones) {
            if (m->n_zones == MAX_ZONES) {
                poche_dire(erreur, taille, "experts en plus de %d formats : pas encore pris en charge sur la flash",
                           MAX_ZONES);
                return 0;
            }
            for (int j = 0; j < 3; j++) m->zones[z].types[j] = type_de(c->exps[j]);
            m->n_zones++;
        }
        c->zone = z;
    }
    int Z = places_zone > 0 ? places_zone : (2 * k > 16 ? 2 * k : 16);
    if (Z > N) Z = N;
    size_t octets_zones = 0;
    for (int z = 0; z < m->n_zones; z++)
        for (int l = 0; l < L; l++)
            if (m->c[l].zone == z) {
                octets_zones += (size_t)Z * (m->c[l].par_expert[0] + m->c[l].par_expert[1] + m->c[l].par_expert[2]);
                break;
            }
    size_t minimum = octets_zones + (size_t)k * par_couche;
    if (budget < minimum) {
        poche_dire(erreur, taille, "mémoire pour les experts trop petite : au moins %zu Mo pour ce modèle",
                   (minimum >> 20) + 1);
        return 0;
    }
    size_t P = (budget - octets_zones) / par_couche;
    if (P >= (size_t)N) P = (size_t)N - 1;
    m->places = (int)P;
    m->places_zone = Z;
    /* cache et zones : un seul tampon (mémoire de l'appli, remplie au fur et à mesure des lectures) */
    struct ggml_init_params pc = {ggml_tensor_overhead() * (size_t)(3 * L + 3 * m->n_zones + 4), NULL, true};
    m->ctx_experts = ggml_init(pc);
    if (!m->ctx_experts) {
        poche_dire(erreur, taille, "mémoire insuffisante");
        return 0;
    }
    for (int l = 0; l < L; l++) {
        couche_t *c = &m->c[l];
        for (int j = 0; j < 3; j++)
            c->place[j] = c->exps[j] ? ggml_new_tensor_3d(m->ctx_experts, c->exps[j]->type, c->exps[j]->ne[0],
                                                          c->exps[j]->ne[1], m->places)
                                     : NULL;
    }
    for (int z = 0; z < m->n_zones; z++) {
        const couche_t *c = &m->c[0];
        for (int l = 0; l < L; l++)
            if (m->c[l].zone == z) { c = &m->c[l]; break; }
        for (int j = 0; j < 3; j++)
            m->zones[z].place[j] =
                c->exps[j] ? ggml_new_tensor_3d(m->ctx_experts, c->exps[j]->type, c->exps[j]->ne[0], c->exps[j]->ne[1], Z)
                           : NULL;
    }
    m->buf_experts = ggml_backend_alloc_ctx_tensors_from_buft(m->ctx_experts, ggml_backend_cpu_buffer_type());
    if (!m->buf_experts) {
        poche_dire(erreur, taille, "mémoire insuffisante pour le cache d'experts (%zu Mo)", budget >> 20);
        return 0;
    }
    m->octets_cache = ggml_backend_buffer_get_size(m->buf_experts);
    for (int l = 0; l < L; l++) {
        couche_t *c = &m->c[l];
        c->place_de = malloc(sizeof(int16_t) * (size_t)N);
        c->expert_de = malloc(sizeof(int16_t) * P);
        c->usage = calloc(P, sizeof(uint64_t));
        if (!c->place_de || !c->expert_de || !c->usage) {
            poche_dire(erreur, taille, "mémoire insuffisante");
            return 0;
        }
        for (int e = 0; e < N; e++) c->place_de[e] = -1;
        for (size_t p = 0; p < P; p++) c->expert_de[p] = -1;
    }
    m->tmp_utilise = calloc((size_t)N, 1);
    m->tmp_rang = malloc(sizeof(int16_t) * (size_t)N);
    m->tmp_liste = malloc(sizeof(int32_t) * (size_t)N);
    if (!m->tmp_utilise || !m->tmp_rang || !m->tmp_liste) {
        poche_dire(erreur, taille, "mémoire insuffisante");
        return 0;
    }
    for (int e = 0; e < N; e++) m->tmp_rang[e] = -1;
    m->fd_experts = open(chemin, O_RDONLY);
    if (m->fd_experts < 0) {
        poche_dire(erreur, taille, "fichier introuvable : %s", chemin);
        return 0;
    }
#ifdef __APPLE__
    fcntl(m->fd_experts, F_NOCACHE, 1); /* la mémoire sert au cache d'experts, pas à une seconde copie du fichier */
#endif
    if (!lecteurs_demarrer(&m->lecteurs, LECTEURS)) {
        poche_dire(erreur, taille, "fils de lecture impossibles à créer");
        return 0;
    }
    m->lecteurs_prets = 1;
    return 1;
}

void experts_fermer(poche_modele *m) {
    if (m->lecteurs_prets) lecteurs_arreter(&m->lecteurs);
    m->lecteurs_prets = 0;
    for (int l = 0; l < m->d.couches && l < MAX_COUCHES; l++) {
        free(m->c[l].place_de), free(m->c[l].expert_de), free(m->c[l].usage);
        m->c[l].place_de = m->c[l].expert_de = NULL, m->c[l].usage = NULL;
    }
    free(m->tmp_utilise), free(m->tmp_rang), free(m->tmp_liste);
    m->tmp_utilise = NULL, m->tmp_rang = NULL, m->tmp_liste = NULL;
    if (m->buf_experts) ggml_backend_buffer_free(m->buf_experts);
    if (m->ctx_experts) ggml_free(m->ctx_experts);
    m->buf_experts = NULL, m->ctx_experts = NULL;
    if (m->fd_experts >= 0) close(m->fd_experts);
    m->fd_experts = -1;
}

/* Une place pour un expert absent : une libre, sinon (protege non NULL) la moins récemment servie dont l'expert
 * n'est pas demandé maintenant ; -1 s'il n'y en a pas. */
static int place_pour(const couche_t *c, int P, const uint8_t *protege) {
    int vieux = -1;
    for (int p = 0; p < P; p++)
        if (c->expert_de[p] < 0) return p;
    if (!protege) return -1;
    for (int p = 0; p < P; p++)
        if (!protege[c->expert_de[p]] && (vieux < 0 || c->usage[p] < c->usage[vieux])) vieux = p;
    return vieux;
}

static void tache(lecture_t *t, int fd, const couche_t *c, int j, int e, struct ggml_tensor *dans, int place) {
    t->fd = fd;
    t->debut = c->dans_fichier[j] + (off_t)((size_t)e * c->par_expert[j]);
    t->n = c->par_expert[j];
    t->dans = (char *)dans->data + (size_t)place * dans->nb[2];
}

/* ====================================================================================================== passe */

typedef struct {
    struct ggml_context *ctx;
    struct ggml_cgraph *gf;
} graphe_t;

static int nouveau_graphe(graphe_t *g) {
    struct ggml_init_params p = {ggml_tensor_overhead() * NOEUDS_SEGMENT +
                                     ggml_graph_overhead_custom(NOEUDS_SEGMENT, false),
                                 NULL, true};
    g->ctx = ggml_init(p);
    if (!g->ctx) return 0;
    g->gf = ggml_new_graph_custom(g->ctx, NOEUDS_SEGMENT, false);
    return 1;
}

static int calculer(poche_modele *m, graphe_t *g, char *erreur, size_t taille) {
    if (!ggml_gallocr_alloc_graph(m->galloc, g->gf)) {
        poche_dire(erreur, taille, "mémoire insuffisante (activations)");
        return 0;
    }
    if (ggml_backend_graph_compute(m->cpu, g->gf) != GGML_STATUS_SUCCESS) {
        poche_dire(erreur, taille, "échec du calcul");
        return 0;
    }
    return 1;
}

int experts_passe(poche_modele *m, const int32_t *ids, int T, int logits, char *erreur, size_t taille) {
    const dims_t *d = &m->d;
    const int p0 = m->n, n = p0 + T, E = d->plongement, N = d->experts, k = d->actifs, L = d->couches;
    const int TK = T * k, P = m->places, Z = m->places_zone, generation = T <= 4, gelu = d->arch == ARCH_GEMMA4;
    int ok = 0;
    graphe_t g = {0};
    /* entrées de la passe, gardées d'un graphe à l'autre (tampon à part, hors de l'allocateur des activations) */
    struct ggml_init_params pi = {ggml_tensor_overhead() * 24, NULL, true};
    struct ggml_context *ce = ggml_init(pi);
    entrees_t e;
    poche_creer_entrees(m, ce, T, &e);
    struct ggml_tensor *t_xm[2], *t_a[2], *t_d[2], *t_lot[2];
    for (int i = 0; i < 2; i++) {
        t_xm[i] = ggml_new_tensor_2d(ce, GGML_TYPE_F32, E, T); /* résidu après le mélangeur de la couche */
        t_a[i] = ggml_new_tensor_2d(ce, GGML_TYPE_F32, E, T);  /* entrée des experts */
        t_d[i] = ggml_new_tensor_2d(ce, GGML_TYPE_F32, E, T);  /* gemma4 : partie dense du FFN, normée */
        t_lot[i] = ggml_new_tensor_2d(ce, GGML_TYPE_I32, k, T); /* 0 : places du cache ; 1 : de la zone */
    }
    struct ggml_tensor *t_acc = ggml_new_tensor_2d(ce, GGML_TYPE_F32, E, T);
    struct ggml_tensor *t_w = ggml_new_tensor_3d(ce, GGML_TYPE_F32, 1, k, T);
    struct ggml_tensor *t_r = ggml_new_tensor_2d(ce, GGML_TYPE_F32, N, T);
    ggml_backend_buffer_t be = ggml_backend_alloc_ctx_tensors(ce, m->cpu);
    int32_t *choix = malloc(sizeof(int32_t) * (size_t)TK), *lot_cache = malloc(sizeof(int32_t) * (size_t)TK);
    int32_t *lot_zone = malloc(sizeof(int32_t) * (size_t)TK), *dans_zone = malloc(sizeof(int32_t) * (size_t)N);
    float *poids = malloc(sizeof(float) * (size_t)TK), *r = malloc(sizeof(float) * (size_t)N * T);
    float *acc = malloc(sizeof(float) * (size_t)E * T), *part = malloc(sizeof(float) * (size_t)E * T);
    lecture_t *taches = malloc(sizeof(lecture_t) * 3 * (size_t)N);
    if (!ce || !be || !choix || !lot_cache || !lot_zone || !dans_zone || !poids || !r || !acc || !part || !taches) {
        poche_dire(erreur, taille, "mémoire insuffisante (passe à experts)");
        goto fin;
    }
    poche_remplir_entrees(m, T, &e, ids);
    const int dernier = logits ? L : L - 1; /* sans logits, les experts de la dernière couche ne servent à rien */
    for (int s = 0; s <= dernier; s++) {
        int avec_cache = 0, avec_zone = 0, avec_acc = 0;
        couche_t *c = s ? &m->c[s - 1] : NULL;
        if (s) {
            /* 1. routeur de la couche s − 1 */
            ggml_backend_tensor_get(t_r, r, 0, sizeof(float) * (size_t)N * T);
            router(r, N, k, T, c->echelles_experts ? (const float *)c->echelles_experts->data : NULL, choix, poids);
            ggml_backend_tensor_set(t_w, poids, 0, sizeof(float) * (size_t)TK);
            /* 2. experts demandés : dans le cache, à y lire (places libres ; en génération, le moins récent cède sa
                  place), ou dans la zone tampon */
            uint8_t *utilise = m->tmp_utilise;
            int32_t *liste = m->tmp_liste;
            int ns = 0, nz = 0, nt = 0;
            for (int i = 0; i < TK; i++)
                if (!utilise[choix[i]]) utilise[choix[i]] = 1, liste[ns++] = choix[i];
            const uint64_t h = ++m->horloge_experts;
            for (int i = 0; i < ns; i++) {
                const int ex = liste[i];
                int p = c->place_de[ex];
                if (p >= 0) {
                    c->usage[p] = h;
                    m->experts_trouves++;
                    continue;
                }
                p = place_pour(c, P, generation ? utilise : NULL);
                if (p < 0) {
                    dans_zone[nz++] = ex;
                    continue;
                }
                if (c->expert_de[p] >= 0) c->place_de[c->expert_de[p]] = -1;
                c->expert_de[p] = (int16_t)ex, c->place_de[ex] = (int16_t)p, c->usage[p] = h;
                m->experts_lus++;
                for (int j = 0; j < 3; j++)
                    if (c->place[j]) tache(&taches[nt++], m->fd_experts, c, j, ex, c->place[j], p);
            }
            for (int i = 0; i < ns; i++) utilise[liste[i]] = 0;
            if (!lire_tout(m, taches, nt)) {
                poche_dire(erreur, taille, "lecture des experts impossible sur la flash");
                goto fin;
            }
            for (int i = 0; i < TK; i++) avec_cache |= (lot_cache[i] = c->place_de[choix[i]]) >= 0;
            if (avec_cache) ggml_backend_tensor_set(t_lot[0], lot_cache, 0, sizeof(int32_t) * (size_t)TK);
            /* 3. zone tampon, par groupes de Z experts : tous les groupes sauf le dernier en graphes à part,
                  additionnés dans acc ; le dernier va avec la couche suivante */
            const int groupes = (nz + Z - 1) / Z;
            for (int gr = 0; gr < groupes; gr++) {
                const int a = gr * Z, b = a + Z < nz ? a + Z : nz;
                zone_t *z = &m->zones[c->zone];
                nt = 0;
                for (int i = a; i < b; i++) {
                    m->tmp_rang[dans_zone[i]] = (int16_t)(i - a);
                    for (int j = 0; j < 3; j++)
                        if (z->place[j]) tache(&taches[nt++], m->fd_experts, c, j, dans_zone[i], z->place[j], i - a);
                }
                m->experts_lus += (uint64_t)(b - a);
                for (int i = 0; i < TK; i++) lot_zone[i] = m->tmp_rang[choix[i]];
                for (int i = a; i < b; i++) m->tmp_rang[dans_zone[i]] = -1;
                if (!lire_tout(m, taches, nt)) {
                    poche_dire(erreur, taille, "lecture des experts impossible sur la flash");
                    goto fin;
                }
                ggml_backend_tensor_set(t_lot[1], lot_zone, 0, sizeof(int32_t) * (size_t)TK);
                if (gr == groupes - 1) {
                    avec_zone = 1;
                    break;
                }
                if (!nouveau_graphe(&g)) goto plein;
                struct ggml_tensor *y = chaine(g.ctx, z->place, t_a[(s - 1) & 1], t_lot[1], t_w, E, k, T, gelu);
                if (avec_cache) {
                    y = ggml_add(g.ctx, y, chaine(g.ctx, c->place, t_a[(s - 1) & 1], t_lot[0], t_w, E, k, T, gelu));
                    avec_cache = 0;
                }
                ggml_set_output(y);
                ggml_build_forward_expand(g.gf, y);
                if (!calculer(m, &g, erreur, taille)) goto fin;
                ggml_backend_tensor_get(y, part, 0, sizeof(float) * (size_t)E * T);
                for (size_t i = 0; i < (size_t)E * T; i++) acc[i] = avec_acc ? acc[i] + part[i] : part[i];
                avec_acc = 1;
                ggml_free(g.ctx), g.ctx = NULL;
            }
            if (avec_acc) ggml_backend_tensor_set(t_acc, acc, 0, sizeof(float) * (size_t)E * T);
        }
        /* 4. graphe du segment : fin du FFN de la couche s − 1 (experts compris), puis mélangeur de la couche s et
              début de son FFN, jusqu'au routeur */
        if (!nouveau_graphe(&g)) goto plein;
        struct ggml_context *ctx = g.ctx;
        struct ggml_tensor *x;
        if (!s) {
            x = poche_plongements(m, ctx, &e);
        } else {
            struct ggml_tensor *a = t_a[(s - 1) & 1], *y = NULL;
            if (avec_cache) y = chaine(ctx, c->place, a, t_lot[0], t_w, E, k, T, gelu);
            if (avec_zone) {
                struct ggml_tensor *yz = chaine(ctx, m->zones[c->zone].place, a, t_lot[1], t_w, E, k, T, gelu);
                y = y ? ggml_add(ctx, y, yz) : yz;
            }
            if (avec_acc) y = y ? ggml_add(ctx, y, t_acc) : t_acc;
            x = poche_ffn_fin(m, ctx, s - 1, t_xm[(s - 1) & 1], t_d[(s - 1) & 1], y);
        }
        struct ggml_tensor *t_logits = NULL;
        if (s < L) {
            struct ggml_tensor *a, *rl, *garde;
            x = poche_melangeur(m, ctx, g.gf, s, x, T, n, &e);
            poche_ffn_debut(m, ctx, s, x, &a, &rl, &garde);
            ggml_build_forward_expand(g.gf, ggml_cpy(ctx, x, t_xm[s & 1]));
            ggml_build_forward_expand(g.gf, ggml_cpy(ctx, a, t_a[s & 1]));
            if (garde) ggml_build_forward_expand(g.gf, ggml_cpy(ctx, garde, t_d[s & 1]));
            ggml_build_forward_expand(g.gf, ggml_cpy(ctx, rl, t_r));
        } else {
            t_logits = poche_logits_graphe(m, ctx, x, T);
            ggml_set_output(t_logits);
            ggml_build_forward_expand(g.gf, t_logits);
        }
        if (!calculer(m, &g, erreur, taille)) goto fin;
        if (t_logits) ggml_backend_tensor_get(t_logits, m->logits, 0, sizeof(float) * (size_t)d->vocab);
        ggml_free(g.ctx), g.ctx = NULL;
    }
    memcpy(m->ids + p0, ids, sizeof(int32_t) * (size_t)T);
    m->n = n;
    ok = 1;
    goto fin;
plein:
    poche_dire(erreur, taille, "mémoire insuffisante (graphe)");
fin:
    if (g.ctx) ggml_free(g.ctx);
    if (be) ggml_backend_buffer_free(be);
    if (ce) ggml_free(ce);
    free(choix), free(lot_cache), free(lot_zone), free(dans_zone), free(poids), free(r), free(acc), free(part);
    free(taches);
    return ok;
}
