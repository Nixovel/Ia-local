/* Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
 *
 * Poche : moteur du téléphone (voir include/poche.h et README.md). Portage en C, sur ggml, de ce que fait le moteur
 * du Mac (moteur/lumen_moteur, opérations comme calcul/ggml/calcul.py) pour :
 *
 *   qwen35            Qwen3.5 (architectures/qwen35.py) : x ← x + mélangeur(rms_norm(x) · attn_norm), puis le FFN ;
 *                     mélangeur = Gated DeltaNet (couches l où (l + 1) mod full_attention_interval ≠ 0) ou attention
 *                     complète à porte
 *   qwen3, qwen3moe   Qwen3 dense et à experts (architectures/qwen3.py) : attention à RMSNorm de chaque tête de q et k
 *                     avant la RoPE « neox », GQA ; FFN dense ou experts (experts.c)
 *   FFN               dense : ffn_down · swiglu(ffn_gate·h, ffn_up·h) ; experts : voir experts.c
 *   logits = (output ou token_embd) · rms_norm(x) · output_norm
 *
 * Poids : le fichier GGUF est projeté en mémoire (mmap) et les tenseurs pointent dedans, sans copie : sur iPhone, ces
 * pages ne comptent pas dans la limite mémoire de l'appli (docs/ia-sur-telephone.md, § 7.1). Modèle à experts plus
 * gros que la mémoire qu'on lui donne : les experts ne sont pas projetés, ils sont lus sur la flash à la demande dans
 * un cache en mémoire (experts.c, comme cache_experts.py sur le Mac).
 * États d'une séquence : par couche GDN, la convolution (K − 1 entrées brutes) et S (Hv × Dv × Dk, rangé comme ggml) ;
 * par couche d'attention, les caches K et V (f16 en mode rapide, q8_0 en économe). Un état récurrent ne se rembobine
 * pas : comme generateur.py, on repart d'un instantané (états GDN copiés + longueur ; les lignes de cache au-delà
 * sont réécrites avant d'être relues). Un instantané dont des lignes de cache sont réécrites par d'autres jetons
 * n'est plus valable : il est oublié à ce moment-là. Sans couche GDN (qwen3), revenir en arrière est gratuit.
 */
#include "poche.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "interne.h"

#define dire poche_dire
#define maintenant poche_maintenant
#define rms poche_rms

/* Types de jetons (tokenizer.ggml.token_type) */
enum { NORMAL = 1, INCONNU = 2, CONTROLE = 3, UTILISATEUR = 4, INUTILISE = 5, OCTET = 6 };

/* ======================================================================================================== outils */

void poche_dire(char *erreur, size_t taille, const char *format, ...) {
    if (!erreur || !taille) return;
    va_list a;
    va_start(a, format);
    vsnprintf(erreur, taille, format, a);
    va_end(a);
}

double poche_maintenant(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static uint64_t hacher(const char *s, size_t n) {
    uint64_t h = 1469598103934665603ULL; /* FNV-1a */
    for (size_t i = 0; i < n; i++) {
        h ^= (unsigned char)s[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static int table_creer(table_t *t, int n) {
    uint32_t taille = 1;
    while (taille < (uint32_t)n * 2u) taille <<= 1;
    t->t = malloc(sizeof(int32_t) * taille);
    if (!t->t) return 0;
    memset(t->t, 0xff, sizeof(int32_t) * taille); /* -1 : libre */
    t->masque = taille - 1;
    return 1;
}

/* Ajoute l'index i (clé cles[i]) ; si la clé existe déjà, la dernière gagne (comme llama.cpp pour le vocabulaire) */
static void table_ajouter(table_t *t, const char **cles, const uint32_t *lg, int32_t i) {
    uint32_t p = (uint32_t)hacher(cles[i], lg[i]) & t->masque;
    while (t->t[p] >= 0) {
        int32_t j = t->t[p];
        if (lg[j] == lg[i] && memcmp(cles[j], cles[i], lg[i]) == 0) {
            t->t[p] = i;
            return;
        }
        p = (p + 1) & t->masque;
    }
    t->t[p] = i;
}

static int32_t table_chercher(const table_t *t, const char **cles, const uint32_t *lg, const char *s, size_t n) {
    uint32_t p = (uint32_t)hacher(s, n) & t->masque;
    while (t->t[p] >= 0) {
        int32_t j = t->t[p];
        if (lg[j] == n && memcmp(cles[j], s, n) == 0) return j;
        p = (p + 1) & t->masque;
    }
    return -1;
}

/* ========================================================================================================= GGUF */

static int lire_entier(struct gguf_context *g, const char *cle, int64_t *v) {
    int64_t k = gguf_find_key(g, cle);
    if (k < 0) return 0;
    switch (gguf_get_kv_type(g, k)) {
    case GGUF_TYPE_UINT8: *v = gguf_get_val_u8(g, k); return 1;
    case GGUF_TYPE_INT8: *v = gguf_get_val_i8(g, k); return 1;
    case GGUF_TYPE_UINT16: *v = gguf_get_val_u16(g, k); return 1;
    case GGUF_TYPE_INT16: *v = gguf_get_val_i16(g, k); return 1;
    case GGUF_TYPE_UINT32: *v = gguf_get_val_u32(g, k); return 1;
    case GGUF_TYPE_INT32: *v = gguf_get_val_i32(g, k); return 1;
    case GGUF_TYPE_UINT64: *v = (int64_t)gguf_get_val_u64(g, k); return 1;
    case GGUF_TYPE_INT64: *v = gguf_get_val_i64(g, k); return 1;
    case GGUF_TYPE_BOOL: *v = gguf_get_val_bool(g, k); return 1;
    default: return 0;
    }
}

static int lire_flottant(struct gguf_context *g, const char *cle, float *v) {
    int64_t k = gguf_find_key(g, cle);
    if (k < 0) return 0;
    switch (gguf_get_kv_type(g, k)) {
    case GGUF_TYPE_FLOAT32: *v = gguf_get_val_f32(g, k); return 1;
    case GGUF_TYPE_FLOAT64: *v = (float)gguf_get_val_f64(g, k); return 1;
    default: {
        int64_t e;
        if (!lire_entier(g, cle, &e)) return 0;
        *v = (float)e;
        return 1;
    }
    }
}

static const char *lire_chaine(struct gguf_context *g, const char *cle) {
    int64_t k = gguf_find_key(g, cle);
    if (k < 0 || gguf_get_kv_type(g, k) != GGUF_TYPE_STRING) return NULL;
    return gguf_get_val_str(g, k);
}

static int dimension(struct gguf_context *g, const char *arch, const char *cle, int minimum, int *v, char *erreur,
                     size_t taille) {
    char nom[160];
    int64_t e;
    snprintf(nom, sizeof nom, "%s.%s", arch, cle);
    if (!lire_entier(g, nom, &e) || e < minimum) {
        dire(erreur, taille, "%s : clé %s absente ou invalide", arch, nom);
        return 0;
    }
    *v = (int)e;
    return 1;
}

static int lire_dimensions_qwen35(poche_modele *m, char *erreur, size_t taille) {
    struct gguf_context *g = m->gguf;
    const char *a = "qwen35";
    dims_t *d = &m->d;
    int total, mtp = 0;
    d->arch = ARCH_QWEN35;
    char nom[160];
    int64_t e;
    if (!dimension(g, a, "block_count", 1, &total, erreur, taille)) return 0;
    snprintf(nom, sizeof nom, "%s.nextn_predict_layers", a);
    if (lire_entier(g, nom, &e)) mtp = (int)e;
    d->couches = total - mtp;
    if (d->couches < 1 || d->couches > MAX_COUCHES) {
        dire(erreur, taille, "qwen35 : %d couches (au plus %d)", d->couches, MAX_COUCHES);
        return 0;
    }
    if (!dimension(g, a, "embedding_length", 1, &d->plongement, erreur, taille) ||
        !dimension(g, a, "feed_forward_length", 1, &d->ff, erreur, taille) ||
        !dimension(g, a, "attention.head_count", 1, &d->tetes, erreur, taille) ||
        !dimension(g, a, "attention.head_count_kv", 1, &d->tetes_kv, erreur, taille) ||
        !dimension(g, a, "attention.key_length", 1, &d->dim_tete, erreur, taille) ||
        !dimension(g, a, "full_attention_interval", 1, &d->intervalle, erreur, taille) ||
        !dimension(g, a, "ssm.conv_kernel", 2, &d->noyau, erreur, taille) ||
        !dimension(g, a, "ssm.group_count", 1, &d->tetes_k, erreur, taille) ||
        !dimension(g, a, "ssm.state_size", 1, &d->dim_k, erreur, taille) ||
        !dimension(g, a, "ssm.time_step_rank", 1, &d->tetes_v, erreur, taille) ||
        !dimension(g, a, "ssm.inner_size", 1, &d->interieur, erreur, taille) ||
        !dimension(g, a, "context_length", 1, &d->contexte, erreur, taille))
        return 0;
    d->dim_valeur = d->dim_tete;
    snprintf(nom, sizeof nom, "%s.attention.value_length", a);
    if (lire_entier(g, nom, &e)) d->dim_valeur = (int)e;
    d->dims_rope = d->dim_tete;
    snprintf(nom, sizeof nom, "%s.rope.dimension_count", a);
    if (lire_entier(g, nom, &e)) d->dims_rope = (int)e;
    d->base_rope = 10000.0f;
    snprintf(nom, sizeof nom, "%s.rope.freq_base", a);
    lire_flottant(g, nom, &d->base_rope);
    snprintf(nom, sizeof nom, "%s.attention.layer_norm_rms_epsilon", a);
    if (!lire_flottant(g, nom, &d->eps) || !(d->eps > 0 && d->eps < 1e-2f)) {
        dire(erreur, taille, "qwen35 : attention.layer_norm_rms_epsilon absent ou invalide");
        return 0;
    }
    memset(d->sections, 0, sizeof d->sections);
    snprintf(nom, sizeof nom, "%s.rope.dimension_sections", a);
    int64_t k = gguf_find_key(g, nom);
    if (k < 0 || gguf_get_kv_type(g, k) != GGUF_TYPE_ARRAY) {
        dire(erreur, taille, "qwen35 : rope.dimension_sections absent");
        return 0;
    }
    size_t ns = gguf_get_arr_n(g, k);
    enum gguf_type ts = gguf_get_arr_type(g, k);
    const void *ds = gguf_get_arr_data(g, k);
    for (size_t i = 0; i < ns && i < 4; i++)
        d->sections[i] = ts == GGUF_TYPE_INT32 ? ((const int32_t *)ds)[i] : (int)((const uint32_t *)ds)[i];
    if (d->tetes % d->tetes_kv || d->tetes_v % d->tetes_k || d->interieur % d->tetes_v || d->dim_valeur != d->dim_tete ||
        d->dims_rope % 2 || d->dims_rope > d->dim_tete) {
        dire(erreur, taille, "qwen35 : en-tête incohérent (têtes, dimensions ou RoPE)");
        return 0;
    }
    d->dim_v = d->interieur / d->tetes_v;
    d->canaux = 2 * d->tetes_k * d->dim_k + d->interieur;
    if (d->dim_k != d->dim_v) {
        /* calcul.py complète alors à P = max(Dk, Dv) : pas encore porté ici */
        dire(erreur, taille, "qwen35 : Dk = %d différent de Dv = %d, pas encore pris en charge sur le téléphone",
             d->dim_k, d->dim_v);
        return 0;
    }
    d->echelle_rope = 1.0f;
    d->echelle_attention = 1.0f / sqrtf((float)d->dim_tete);
    return 1;
}

/* qwen3 et qwen3moe (architectures/qwen3.py, lire_hyper) : mêmes refus, en français */
static int lire_dimensions_qwen3(poche_modele *m, const char *a, char *erreur, size_t taille) {
    struct gguf_context *g = m->gguf;
    dims_t *d = &m->d;
    char nom[160];
    int64_t e;
    memset(d, 0, sizeof *d);
    d->arch = ARCH_QWEN3;
    if (!dimension(g, a, "block_count", 1, &d->couches, erreur, taille) ||
        !dimension(g, a, "embedding_length", 1, &d->plongement, erreur, taille) ||
        !dimension(g, a, "attention.head_count", 1, &d->tetes, erreur, taille) ||
        !dimension(g, a, "context_length", 1, &d->contexte, erreur, taille))
        return 0;
    if (d->couches > MAX_COUCHES) {
        dire(erreur, taille, "%s : %d couches (au plus %d)", a, d->couches, MAX_COUCHES);
        return 0;
    }
    d->tetes_kv = d->tetes;
    snprintf(nom, sizeof nom, "%s.attention.head_count_kv", a);
    if (lire_entier(g, nom, &e)) d->tetes_kv = (int)e;
    snprintf(nom, sizeof nom, "%s.attention.key_length", a);
    if (lire_entier(g, nom, &e)) d->dim_tete = (int)e;
    else if (d->plongement % d->tetes == 0) d->dim_tete = d->plongement / d->tetes;
    d->dim_valeur = d->dim_tete;
    snprintf(nom, sizeof nom, "%s.attention.value_length", a);
    if (lire_entier(g, nom, &e)) d->dim_valeur = (int)e;
    if (d->tetes_kv < 1 || d->tetes % d->tetes_kv || d->dim_tete < 2 || d->dim_valeur < 1) {
        dire(erreur, taille, "%s : têtes ou dimensions incohérentes (%d têtes, %d têtes kv, D = %d)", a, d->tetes,
             d->tetes_kv, d->dim_tete);
        return 0;
    }
    snprintf(nom, sizeof nom, "%s.attention.layer_norm_rms_epsilon", a);
    if (!lire_flottant(g, nom, &d->eps) || !(d->eps > 0 && d->eps < 1e-2f)) {
        dire(erreur, taille, "%s : attention.layer_norm_rms_epsilon absent ou invalide", a);
        return 0;
    }
    d->dims_rope = d->dim_tete;
    snprintf(nom, sizeof nom, "%s.rope.dimension_count", a);
    if (lire_entier(g, nom, &e)) d->dims_rope = (int)e;
    if (d->dims_rope % 2 || d->dims_rope > d->dim_tete) {
        dire(erreur, taille, "%s : rope.dimension_count = %d (pair et au plus %d attendu)", a, d->dims_rope,
             d->dim_tete);
        return 0;
    }
    d->base_rope = 10000.0f;
    snprintf(nom, sizeof nom, "%s.rope.freq_base", a);
    lire_flottant(g, nom, &d->base_rope);
    d->echelle_rope = 1.0f;
    snprintf(nom, sizeof nom, "%s.rope.scaling.type", a);
    const char *type = lire_chaine(g, nom);
    if (type && strcmp(type, "none") != 0) {
        float f = 0;
        snprintf(nom, sizeof nom, "%s.rope.scaling.factor", a);
        if (strcmp(type, "linear") != 0 || !lire_flottant(g, nom, &f) || !(f > 0)) {
            dire(erreur, taille, "mise à l'échelle RoPE « %s » pas encore prise en charge (GGUF « long contexte » : "
                 "prendre la version d'origine)", type);
            return 0;
        }
        d->echelle_rope = 1.0f / f;
    }
    float ech = 0;
    snprintf(nom, sizeof nom, "%s.attention.scale", a);
    d->echelle_attention = lire_flottant(g, nom, &ech) && ech > 0 ? ech : 1.0f / sqrtf((float)d->dim_tete);
    snprintf(nom, sizeof nom, "%s.expert_count", a);
    if (lire_entier(g, nom, &e) && e > 0) d->experts = (int)e;
    if (!strcmp(a, "qwen3moe") != (d->experts > 0)) {
        dire(erreur, taille, d->experts ? "qwen3 à %d experts : variante inconnue (qwen3moe attendu)"
                                        : "qwen3moe sans experts (expert_count absent ou nul) : fichier incohérent",
             d->experts);
        return 0;
    }
    if (d->experts) {
        if (!dimension(g, a, "expert_used_count", 1, &d->actifs, erreur, taille)) return 0;
        if (d->actifs > d->experts || d->experts > 32000) {
            dire(erreur, taille, "%s : %d experts actifs pour %d", a, d->actifs, d->experts);
            return 0;
        }
    }
    return 1;
}

static struct ggml_tensor *tenseur(poche_modele *m, const char *nom, int obligatoire, char *erreur, size_t taille) {
    struct ggml_tensor *t = ggml_get_tensor(m->meta, nom);
    if (!t && obligatoire) dire(erreur, taille, "tenseur %s absent du fichier", nom);
    return t;
}

static int lire_couches_qwen35(poche_modele *m, char *erreur, size_t taille) {
    dims_t *d = &m->d;
    char nom[160];
#define T(champ, cle)                                                                                                  \
    do {                                                                                                               \
        snprintf(nom, sizeof nom, "blk.%d.%s", l, cle);                                                                \
        if (!(c->champ = tenseur(m, nom, 1, erreur, taille))) return 0;                                                \
    } while (0)
    for (int l = 0; l < d->couches; l++) {
        couche_t *c = &m->c[l];
        snprintf(nom, sizeof nom, "blk.%d.attn_qkv.weight", l);
        c->gdn = ggml_get_tensor(m->meta, nom) != NULL;
        if (c->gdn != ((l + 1) % d->intervalle != 0)) {
            dire(erreur, taille, "qwen35 : couche %d : type (GDN ou attention) contraire à full_attention_interval", l);
            return 0;
        }
        T(attn_norm, "attn_norm.weight");
        T(post_norm, "post_attention_norm.weight");
        T(ffn_gate, "ffn_gate.weight");
        T(ffn_up, "ffn_up.weight");
        T(ffn_down, "ffn_down.weight");
        if (c->gdn) {
            T(attn_qkv, "attn_qkv.weight");
            T(attn_gate, "attn_gate.weight");
            T(ssm_a, "ssm_a");
            T(ssm_alpha, "ssm_alpha.weight");
            T(ssm_beta, "ssm_beta.weight");
            T(ssm_conv1d, "ssm_conv1d.weight");
            T(ssm_dt_bias, "ssm_dt.bias");
            T(ssm_norm, "ssm_norm.weight");
            T(ssm_out, "ssm_out.weight");
            if (c->attn_qkv->ne[1] != d->canaux || c->ssm_conv1d->ne[0] != d->noyau ||
                c->ssm_conv1d->ne[1] != d->canaux) {
                dire(erreur, taille, "qwen35 : couche %d : formes du GDN inattendues", l);
                return 0;
            }
        } else {
            T(attn_q, "attn_q.weight");
            T(attn_k, "attn_k.weight");
            T(attn_v, "attn_v.weight");
            T(attn_q_norm, "attn_q_norm.weight");
            T(attn_k_norm, "attn_k_norm.weight");
            T(attn_output, "attn_output.weight");
            if (c->attn_q->ne[1] != 2 * d->tetes * d->dim_tete) {
                dire(erreur, taille, "qwen35 : couche %d : attn_q sans porte (forme inattendue)", l);
                return 0;
            }
        }
    }
#undef T
    if (!(m->emb = tenseur(m, "token_embd.weight", 1, erreur, taille))) return 0;
    if (!(m->norme_sortie = tenseur(m, "output_norm.weight", 1, erreur, taille))) return 0;
    m->sortie = ggml_get_tensor(m->meta, "output.weight");
    if (!m->sortie) m->sortie = m->emb; /* plongements liés */
    d->vocab = (int)m->emb->ne[1];
    return 1;
}

/* Forme attendue d'un tenseur (dimensions ggml : ne[0] = la plus rapide) ; ne3 < 0 : sans vérification */
static int forme(const struct ggml_tensor *t, int64_t a, int64_t b, int64_t c) {
    return t->ne[0] == a && (b < 0 || t->ne[1] == b) && (c < 0 || t->ne[2] == c) && t->ne[3] == 1;
}

static int lire_couches_qwen3(poche_modele *m, char *erreur, size_t taille) {
    dims_t *d = &m->d;
    const int E = d->plongement, H = d->tetes, Hkv = d->tetes_kv, D = d->dim_tete, Dv = d->dim_valeur, N = d->experts;
    char nom[160];
    int64_t attendus = 2;
    if (!(m->emb = tenseur(m, "token_embd.weight", 1, erreur, taille))) return 0;
    if (!(m->norme_sortie = tenseur(m, "output_norm.weight", 1, erreur, taille))) return 0;
    m->sortie = ggml_get_tensor(m->meta, "output.weight");
    if (m->sortie) attendus++;
    else m->sortie = m->emb; /* plongements liés (0,6B à 4B) */
    d->vocab = (int)m->emb->ne[1];
    if (!forme(m->emb, E, -1, 1) || !forme(m->sortie, E, d->vocab, 1) || !forme(m->norme_sortie, E, 1, 1)) {
        dire(erreur, taille, "qwen3 : plongements ou tête de sortie de forme inattendue");
        return 0;
    }
    if (N) {
        struct ggml_tensor *g0 = tenseur(m, "blk.0.ffn_gate_exps.weight", 1, erreur, taille);
        if (!g0) return 0;
        d->ff_expert = (int)g0->ne[1];
    } else {
        struct ggml_tensor *g0 = tenseur(m, "blk.0.ffn_gate.weight", 1, erreur, taille);
        if (!g0) return 0;
        d->ff = (int)g0->ne[1];
    }
    const int F = N ? d->ff_expert : d->ff;
#define T(champ, cle, a, b, c)                                                                                         \
    do {                                                                                                               \
        snprintf(nom, sizeof nom, "blk.%d.%s", l, cle);                                                                \
        if (!(c_->champ = tenseur(m, nom, 1, erreur, taille))) return 0;                                               \
        if (!forme(c_->champ, a, b, c)) {                                                                              \
            dire(erreur, taille, "tenseur %s de forme [%lld, %lld, %lld] inattendue d'après l'en-tête", nom,         \
                 (long long)c_->champ->ne[0], (long long)c_->champ->ne[1], (long long)c_->champ->ne[2]);           \
            return 0;                                                                                                  \
        }                                                                                                              \
        attendus++;                                                                                                    \
    } while (0)
    for (int l = 0; l < d->couches; l++) {
        couche_t *c_ = &m->c[l];
        c_->gdn = 0;
        T(attn_norm, "attn_norm.weight", E, 1, 1);
        T(attn_q, "attn_q.weight", E, (int64_t)H * D, 1);
        T(attn_k, "attn_k.weight", E, (int64_t)Hkv * D, 1);
        T(attn_v, "attn_v.weight", E, (int64_t)Hkv * Dv, 1);
        T(attn_output, "attn_output.weight", (int64_t)H * Dv, E, 1);
        T(attn_q_norm, "attn_q_norm.weight", D, 1, 1);
        T(attn_k_norm, "attn_k_norm.weight", D, 1, 1);
        T(post_norm, "ffn_norm.weight", E, 1, 1);
        if (N) {
            T(routeur, "ffn_gate_inp.weight", E, N, 1);
            T(exps[PORTE], "ffn_gate_exps.weight", E, F, N);
            T(exps[HAUT], "ffn_up_exps.weight", E, F, N);
            T(exps[BAS], "ffn_down_exps.weight", F, E, N);
        } else {
            T(ffn_gate, "ffn_gate.weight", E, F, 1);
            T(ffn_up, "ffn_up.weight", E, F, 1);
            T(ffn_down, "ffn_down.weight", F, E, 1);
        }
    }
#undef T
    if (gguf_get_n_tensors(m->gguf) != attendus) {
        /* un tenseur de plus changerait le calcul (biais de Qwen2, experts partagés…) : refusé, comme qwen3.py */
        int partages = 0;
        for (int64_t i = 0; i < gguf_get_n_tensors(m->gguf); i++) partages |= strstr(gguf_get_tensor_name(m->gguf, i),
                                                                                       "_shexp") != NULL;
        dire(erreur, taille, partages ? "experts partagés : variante de qwen3moe pas encore prise en charge"
                                      : "tenseurs inattendus (%lld au lieu de %lld), qui changeraient le calcul",
             (long long)gguf_get_n_tensors(m->gguf), (long long)attendus);
        return 0;
    }
    return 1;
}

/* Valeur par couche : tableau (entiers ou booléens) ou nombre seul répété ; 0 si la clé manque */
static int par_couche(struct gguf_context *g, const char *nom, int *v, int n) {
    int64_t k = gguf_find_key(g, nom);
    if (k < 0) return 0;
    if (gguf_get_kv_type(g, k) != GGUF_TYPE_ARRAY) {
        int64_t e;
        if (!lire_entier(g, nom, &e)) return 0;
        for (int i = 0; i < n; i++) v[i] = (int)e;
        return 1;
    }
    if ((int)gguf_get_arr_n(g, k) < n) return 0;
    const void *dd = gguf_get_arr_data(g, k);
    switch (gguf_get_arr_type(g, k)) {
    case GGUF_TYPE_INT32: for (int i = 0; i < n; i++) v[i] = ((const int32_t *)dd)[i]; return 1;
    case GGUF_TYPE_UINT32: for (int i = 0; i < n; i++) v[i] = (int)((const uint32_t *)dd)[i]; return 1;
    case GGUF_TYPE_BOOL:
    case GGUF_TYPE_INT8:
    case GGUF_TYPE_UINT8: for (int i = 0; i < n; i++) v[i] = ((const uint8_t *)dd)[i]; return 1;
    default: return 0;
    }
}

/* gemma4 (architectures/gemma4.py, lire_config) : mêmes refus, en français */
static int lire_dimensions_gemma4(poche_modele *m, char *erreur, size_t taille) {
    struct gguf_context *g = m->gguf;
    const char *a = "gemma4";
    dims_t *d = &m->d;
    char nom[160];
    int64_t e;
    int total, mtp = 0, Dg, Ds, Dvg, Dvs;
    memset(d, 0, sizeof *d);
    d->arch = ARCH_GEMMA4;
#define CLE(x) (snprintf(nom, sizeof nom, "%s.%s", a, x), nom)
    if (lire_entier(g, CLE("attention.shared_kv_layers"), &e) && e > 0) {
        dire(erreur, taille, "gemma4 : couches à clés partagées (Gemma 4 E2B/E4B) : pas encore prises en charge");
        return 0;
    }
    if (lire_entier(g, CLE("embedding_length_per_layer_input"), &e) && e > 0) {
        dire(erreur, taille, "gemma4 : plongements par couche (Gemma 4 E2B/E4B) : pas encore pris en charge");
        return 0;
    }
    if (!dimension(g, a, "block_count", 1, &total, erreur, taille) ||
        !dimension(g, a, "embedding_length", 1, &d->plongement, erreur, taille) ||
        !dimension(g, a, "attention.head_count", 1, &d->tetes, erreur, taille) ||
        !dimension(g, a, "feed_forward_length", 1, &d->ff, erreur, taille) ||
        !dimension(g, a, "context_length", 1, &d->contexte, erreur, taille) ||
        !dimension(g, a, "attention.key_length", 1, &Dg, erreur, taille))
        return 0;
    if (lire_entier(g, CLE("nextn_predict_layers"), &e)) mtp = (int)e;
    d->couches = total - mtp;
    if (d->couches < 1 || d->couches > MAX_COUCHES) {
        dire(erreur, taille, "gemma4 : %d couches (au plus %d)", d->couches, MAX_COUCHES);
        return 0;
    }
    Dvg = lire_entier(g, CLE("attention.value_length"), &e) ? (int)e : Dg;
    Ds = lire_entier(g, CLE("attention.key_length_swa"), &e) ? (int)e : Dg;
    Dvs = lire_entier(g, CLE("attention.value_length_swa"), &e) ? (int)e : Ds;
    d->dims_rope = lire_entier(g, CLE("rope.dimension_count"), &e) ? (int)e : Dg;
    d->dims_rope_fen = lire_entier(g, CLE("rope.dimension_count_swa"), &e) ? (int)e : Ds;
    if (!lire_flottant(g, CLE("rope.freq_base"), &d->base_rope)) {
        dire(erreur, taille, "gemma4 : rope.freq_base absent");
        return 0;
    }
    d->base_rope_fen = 10000.0f;
    lire_flottant(g, CLE("rope.freq_base_swa"), &d->base_rope_fen);
    d->eps = 1e-6f;
    lire_flottant(g, CLE("attention.layer_norm_rms_epsilon"), &d->eps);
    lire_flottant(g, CLE("final_logit_softcapping"), &d->adoucir);
    float att = 0;
    if (lire_flottant(g, CLE("attn_logit_softcapping"), &att) && att > 0) {
        dire(erreur, taille, "gemma4 : adoucissement des scores d'attention : pas encore pris en charge");
        return 0;
    }
    d->fenetre = lire_entier(g, CLE("attention.sliding_window"), &e) ? (int)e : 0;
    int hkv[MAX_COUCHES], fen[MAX_COUCHES];
    if (!par_couche(g, CLE("attention.head_count_kv"), hkv, d->couches)) {
        dire(erreur, taille, "gemma4 : attention.head_count_kv absent ou incomplet");
        return 0;
    }
    if (!par_couche(g, CLE("attention.sliding_window_pattern"), fen, d->couches)) {
        for (int l = 0; l < d->couches; l++) fen[l] = (l + 1) % 6 != 0; /* une couche globale toutes les 6 */
    } else {
        int64_t k = gguf_find_key(g, nom);
        if (gguf_get_kv_type(g, k) != GGUF_TYPE_ARRAY) /* un nombre : le motif */
            for (int l = 0; l < d->couches; l++) fen[l] = fen[0] > 1 && (l + 1) % fen[0] != 0;
    }
    for (int l = 0; l < d->couches; l++) {
        couche_t *c = &m->c[l];
        c->fen = fen[l] != 0, c->hkv = hkv[l];
        c->D = c->fen ? Ds : Dg, c->Dv = c->fen ? Dvs : Dvg;
        if (c->hkv <= 0 || d->tetes % c->hkv) {
            dire(erreur, taille, "gemma4 : %d têtes de requête pour %d têtes de clés (couche %d)", d->tetes, c->hkv, l);
            return 0;
        }
        if (c->fen && d->fenetre <= 0) {
            dire(erreur, taille, "gemma4 : fenêtre glissante de %d jetons", d->fenetre);
            return 0;
        }
    }
    if (d->dims_rope % 2 || d->dims_rope > Dg || d->dims_rope_fen % 2 || d->dims_rope_fen > Ds) {
        dire(erreur, taille, "gemma4 : dimensions de RoPE incohérentes");
        return 0;
    }
    d->dim_tete = Dg, d->dim_valeur = Dvg, d->tetes_kv = hkv[0];
    if (lire_entier(g, CLE("expert_count"), &e) && e > 0) {
        d->experts = (int)e;
        if (!dimension(g, a, "expert_used_count", 1, &d->actifs, erreur, taille) ||
            !dimension(g, a, "expert_feed_forward_length", 1, &d->ff_expert, erreur, taille))
            return 0;
        if (d->actifs > d->experts || d->experts > 32000) {
            dire(erreur, taille, "gemma4 : %d experts actifs pour %d", d->actifs, d->experts);
            return 0;
        }
    }
#undef CLE
    d->echelle_rope = 1.0f;
    d->echelle_attention = 1.0f; /* les normes de q et k en tiennent lieu */
    return 1;
}

/* Tenseurs laissés de côté : vision, audio, tête MTP (comptés, jamais chargés) */
static int ignore_gemma4(const char *nom, int couches) {
    if (!strncmp(nom, "v.", 2) || !strncmp(nom, "mm.", 3) || !strncmp(nom, "a.", 2) || !strncmp(nom, "mtp.", 4) ||
        strstr(nom, ".nextn."))
        return 1;
    return !strncmp(nom, "blk.", 4) && atoi(nom + 4) >= couches;
}

static int lire_couches_gemma4(poche_modele *m, char *erreur, size_t taille) {
    dims_t *d = &m->d;
    const int E = d->plongement, H = d->tetes, N = d->experts, Fe = d->ff_expert;
    char nom[160];
    int64_t attendus = 2, ignores = 0;
    if (!(m->emb = tenseur(m, "token_embd.weight", 1, erreur, taille))) return 0;
    if (!(m->norme_sortie = tenseur(m, "output_norm.weight", 1, erreur, taille))) return 0;
    d->vocab = (int)m->emb->ne[1];
    m->sortie = ggml_get_tensor(m->meta, "output.weight");
    if (m->sortie) attendus++;
    else m->sortie = m->emb; /* sortie liée aux plongements */
    if ((m->rope_freqs = ggml_get_tensor(m->meta, "rope_freqs.weight"))) attendus++;
    if (!forme(m->emb, E, -1, 1) || !forme(m->sortie, E, d->vocab, 1) || !forme(m->norme_sortie, E, 1, 1) ||
        (m->rope_freqs && (!forme(m->rope_freqs, d->dims_rope / 2, 1, 1) || m->rope_freqs->type != GGML_TYPE_F32))) {
        dire(erreur, taille, "gemma4 : plongements, sortie ou fréquences de RoPE de forme inattendue");
        return 0;
    }
#define T_(champ, cle, a, b, c, obligatoire)                                                                          \
    do {                                                                                                               \
        snprintf(nom, sizeof nom, "blk.%d.%s", l, cle);                                                                \
        c_->champ = tenseur(m, nom, obligatoire, erreur, taille);                                                      \
        if (!c_->champ) {                                                                                              \
            if (obligatoire) return 0;                                                                                 \
            break;                                                                                                     \
        }                                                                                                              \
        if (!forme(c_->champ, a, b, c)) {                                                                              \
            dire(erreur, taille, "tenseur %s de forme [%lld, %lld, %lld] inattendue d'après l'en-tête", nom,         \
                 (long long)c_->champ->ne[0], (long long)c_->champ->ne[1], (long long)c_->champ->ne[2]);           \
            return 0;                                                                                                  \
        }                                                                                                              \
        attendus++;                                                                                                    \
    } while (0)
    for (int l = 0; l < d->couches; l++) {
        couche_t *c_ = &m->c[l];
        const int Hkv = c_->hkv, D = c_->D, Dv = c_->Dv;
        c_->gdn = 0;
        T_(attn_norm, "attn_norm.weight", E, 1, 1, 1);
        T_(attn_q, "attn_q.weight", E, (int64_t)H * D, 1, 1);
        T_(attn_q_norm, "attn_q_norm.weight", D, 1, 1, 1);
        T_(attn_k, "attn_k.weight", E, (int64_t)Hkv * D, 1, 1);
        T_(attn_k_norm, "attn_k_norm.weight", D, 1, 1, 1);
        T_(attn_v, "attn_v.weight", E, (int64_t)Hkv * Dv, 1, Dv != D);
        T_(attn_output, "attn_output.weight", (int64_t)H * Dv, E, 1, 1);
        T_(post_attn_norm, "post_attention_norm.weight", E, 1, 1, 1);
        T_(post_norm, "ffn_norm.weight", E, 1, 1, 1);
        T_(ffn_gate, "ffn_gate.weight", E, d->ff, 1, 1);
        T_(ffn_up, "ffn_up.weight", E, d->ff, 1, 1);
        T_(ffn_down, "ffn_down.weight", d->ff, E, 1, 1);
        T_(post_ffw_norm, "post_ffw_norm.weight", E, 1, 1, 1);
        struct ggml_tensor *echelle = NULL;
        snprintf(nom, sizeof nom, "blk.%d.layer_output_scale.weight", l);
        if ((echelle = ggml_get_tensor(m->meta, nom))) {
            if (!forme(echelle, 1, 1, 1) || echelle->type != GGML_TYPE_F32) {
                dire(erreur, taille, "tenseur %s inattendu", nom);
                return 0;
            }
            attendus++;
        }
        c_->echelle_t = echelle;
        if (N) {
            T_(routeur, "ffn_gate_inp.weight", E, N, 1, 1);
            T_(gain_routeur, "ffn_gate_inp.scale", E, 1, 1, 0);
            T_(exps[BAS], "ffn_down_exps.weight", Fe, E, N, 1);
            T_(echelles_experts, "ffn_down_exps.scale", N, 1, 1, 0);
            T_(post_ffw_norm_1, "post_ffw_norm_1.weight", E, 1, 1, 1);
            T_(post_ffw_norm_2, "post_ffw_norm_2.weight", E, 1, 1, 1);
            T_(pre_ffw_norm_2, "pre_ffw_norm_2.weight", E, 1, 1, 1);
            snprintf(nom, sizeof nom, "blk.%d.ffn_gate_up_exps.weight", l);
            if (ggml_get_tensor(m->meta, nom)) {
                T_(exps[PORTE], "ffn_gate_up_exps.weight", E, 2 * (int64_t)Fe, N, 1);
                c_->exps[HAUT] = NULL;
            } else {
                T_(exps[PORTE], "ffn_gate_exps.weight", E, Fe, N, 1);
                T_(exps[HAUT], "ffn_up_exps.weight", E, Fe, N, 1);
            }
            if ((c_->gain_routeur && c_->gain_routeur->type != GGML_TYPE_F32) ||
                (c_->echelles_experts && c_->echelles_experts->type != GGML_TYPE_F32)) {
                dire(erreur, taille, "gemma4 : échelles des experts en un format inattendu");
                return 0;
            }
        }
    }
#undef T_
    for (int64_t i = 0; i < gguf_get_n_tensors(m->gguf); i++) ignores += ignore_gemma4(gguf_get_tensor_name(m->gguf, i), d->couches);
    if (gguf_get_n_tensors(m->gguf) - ignores != attendus) {
        dire(erreur, taille, "gemma4 : tenseurs inattendus (%lld au lieu de %lld), qui changeraient le calcul",
             (long long)(gguf_get_n_tensors(m->gguf) - ignores), (long long)attendus);
        return 0;
    }
    return 1;
}

/* ===================================================================================================== tokeniseur */

static int encoder_utf8(int cp, char *s) {
    if (cp < 0x80) { s[0] = (char)cp; return 1; }
    if (cp < 0x800) { s[0] = (char)(0xC0 | (cp >> 6)); s[1] = (char)(0x80 | (cp & 0x3F)); return 2; }
    s[0] = (char)(0xE0 | (cp >> 12)); s[1] = (char)(0x80 | ((cp >> 6) & 0x3F)); s[2] = (char)(0x80 | (cp & 0x3F));
    return 3;
}

/* Lit un point de code UTF-8 à s (n octets restants) ; rend sa longueur (1 pour un octet invalide). */
static int lire_utf8(const unsigned char *s, size_t n, int *cp) {
    unsigned char c = s[0];
    if (c < 0x80) { *cp = c; return 1; }
    if ((c >> 5) == 6 && n >= 2) { *cp = ((c & 0x1F) << 6) | (s[1] & 0x3F); return 2; }
    if ((c >> 4) == 14 && n >= 3) { *cp = ((c & 0x0F) << 12) | ((s[1] & 0x3F) << 6) | (s[2] & 0x3F); return 3; }
    if ((c >> 3) == 30 && n >= 4) {
        *cp = ((c & 0x07) << 18) | ((s[1] & 0x3F) << 12) | ((s[2] & 0x3F) << 6) | (s[3] & 0x3F);
        return 4;
    }
    *cp = c;
    return 1;
}

/* Table de GPT-2 (tokeniseur.py, _table_octets) : chaque octet reçoit un caractère imprimable */
static void table_octets(poche_modele *m) {
    int suivant = 0;
    for (int i = 0; i < 0x200; i++) m->octet_de_car[i] = -1;
    for (int o = 0; o < 256; o++) {
        int imprimable = (o >= '!' && o <= '~') || (o >= 0xA1 && o <= 0xAC) || (o >= 0xAE && o <= 0xFF);
        int cp = imprimable ? o : 256 + suivant++;
        m->lg_car_octet[o] = encoder_utf8(cp, m->car_octet[o]);
        m->octet_de_car[cp] = (int16_t)o;
    }
}

static int lire_tokeniseur(poche_modele *m, char *erreur, size_t taille) {
    struct gguf_context *g = m->gguf;
    const char *modele = lire_chaine(g, "tokenizer.ggml.model");
    if (!modele || (strcmp(modele, "gpt2") != 0 && strcmp(modele, "gemma4") != 0)) {
        dire(erreur, taille,
             "tokeniseur « %s » pas encore pris en charge sur le téléphone (BPE « gpt2 » et « gemma4 » seulement)",
             modele ? modele : "?");
        return 0;
    }
    m->tok_gemma4 = !strcmp(modele, "gemma4");
    int64_t kj = gguf_find_key(g, "tokenizer.ggml.tokens");
    int64_t kf = gguf_find_key(g, "tokenizer.ggml.merges");
    int64_t kt = gguf_find_key(g, "tokenizer.ggml.token_type");
    if (kj < 0 || kf < 0) {
        dire(erreur, taille, "tokeniseur : jetons ou fusions absents du fichier");
        return 0;
    }
    m->vocab = (int)gguf_get_arr_n(g, kj);
    m->n_fusions = (int)gguf_get_arr_n(g, kf);
    m->jetons = malloc(sizeof(char *) * m->vocab);
    m->lg_jetons = malloc(sizeof(uint32_t) * m->vocab);
    m->types = malloc(sizeof(int32_t) * m->vocab);
    m->fusions = malloc(sizeof(char *) * m->n_fusions);
    m->lg_fusions = malloc(sizeof(uint32_t) * m->n_fusions);
    if (!m->jetons || !m->lg_jetons || !m->types || !m->fusions || !m->lg_fusions ||
        !table_creer(&m->t_vocab, m->vocab) || !table_creer(&m->t_fusions, m->n_fusions)) {
        dire(erreur, taille, "mémoire insuffisante pour le tokeniseur");
        return 0;
    }
    const int32_t *types = kt >= 0 ? (const int32_t *)gguf_get_arr_data(g, kt) : NULL;
    for (int i = 0; i < m->vocab; i++) {
        m->jetons[i] = gguf_get_arr_str(g, kj, i);
        m->lg_jetons[i] = (uint32_t)strlen(m->jetons[i]);
        m->types[i] = types ? types[i] : NORMAL;
        table_ajouter(&m->t_vocab, m->jetons, m->lg_jetons, i);
    }
    for (int i = 0; i < m->n_fusions; i++) {
        m->fusions[i] = gguf_get_arr_str(g, kf, i);
        m->lg_fusions[i] = (uint32_t)strlen(m->fusions[i]);
        /* rang = index ; un doublon garde le premier rang (lire_fusions) */
        if (table_chercher(&m->t_fusions, m->fusions, m->lg_fusions, m->fusions[i], m->lg_fusions[i]) < 0)
            table_ajouter(&m->t_fusions, m->fusions, m->lg_fusions, i);
    }
    table_octets(m);
    /* gemma4 : jetons d'octets « <0xXX> » (repli d'un caractère absent du vocabulaire) */
    for (int o = 0; o < 256; o++) m->octet_vers_id[o] = -1;
    if (m->tok_gemma4)
        for (int i = 0; i < m->vocab; i++)
            if (m->types[i] == OCTET && m->lg_jetons[i] == 6 && !strncmp(m->jetons[i], "<0x", 3) && m->jetons[i][5] == '>')
                m->octet_vers_id[strtol(m->jetons[i] + 3, NULL, 16) & 0xFF] = i;
    return 1;
}

static int isole(int type) { return type == CONTROLE || type == UTILISATEUR || type == INCONNU; }

typedef struct {
    int debut, lg; /* dans le tampon des caractères d'octets */
} symbole_t;

/* gemma4 (tokeniseurs/gemma4.py, _bpe_mot) : le morceau arrive avec ses espaces déjà écrits « ▁ » ; une suite de
 * retours à la ligne qui est un jeton reste un jeton ; sinon fusions sur les caractères UTF-8, et un symbole final
 * absent du vocabulaire passe en jetons <0xXX>. */
static int encoder_gemma4(const poche_modele *m, const char *texte, size_t n, int32_t *ids, int max) {
    size_t r = 0;
    while (r < n && texte[r] == '\n') r++;
    if (r == n) {
        int32_t id = table_chercher(&m->t_vocab, m->jetons, m->lg_jetons, texte, n);
        if (id >= 0) {
            if (max < 1) return -1;
            ids[0] = id;
            return 1;
        }
    }
    symbole_t *sym = malloc(sizeof(symbole_t) * n);
    char *paire = malloc(2 * n + 2);
    if (!sym || !paire) {
        free(sym), free(paire);
        return -1;
    }
    int ns = 0;
    for (size_t i = 0; i < n;) {
        int cp, l = lire_utf8((const unsigned char *)texte + i, n - i, &cp);
        sym[ns].debut = (int)i, sym[ns].lg = l, ns++;
        i += (size_t)l;
    }
    while (ns > 1) {
        int meilleur = -1, ou = -1;
        for (int i = 0; i + 1 < ns; i++) {
            int la = sym[i].lg, lb = sym[i + 1].lg;
            memcpy(paire, texte + sym[i].debut, (size_t)la);
            paire[la] = ' ';
            memcpy(paire + la + 1, texte + sym[i + 1].debut, (size_t)lb);
            int32_t rg = table_chercher(&m->t_fusions, m->fusions, m->lg_fusions, paire, (size_t)(la + 1 + lb));
            if (rg >= 0 && (meilleur < 0 || rg < meilleur)) meilleur = rg, ou = i;
        }
        if (meilleur < 0) break;
        sym[ou].lg += sym[ou + 1].lg;
        memmove(sym + ou + 1, sym + ou + 2, sizeof(symbole_t) * (size_t)(ns - ou - 2));
        ns--;
    }
    int k = 0;
    for (int i = 0; i < ns; i++) {
        int32_t id = table_chercher(&m->t_vocab, m->jetons, m->lg_jetons, texte + sym[i].debut, (size_t)sym[i].lg);
        if (id >= 0) {
            if (k >= max) goto trop;
            ids[k++] = id;
            continue;
        }
        for (int j = 0; j < sym[i].lg; j++) {
            int32_t o = m->octet_vers_id[(unsigned char)texte[sym[i].debut + j]];
            if (o < 0) continue;
            if (k >= max) goto trop;
            ids[k++] = o;
        }
    }
    free(sym), free(paire);
    return k;
trop:
    free(sym), free(paire);
    return -1;
}

int poche_encoder(const poche_modele *m, const char *texte, size_t n, int32_t *ids, int max) {
    if (!n) return 0;
    if (m->tok_gemma4) return encoder_gemma4(m, texte, n, ids, max);
    /* 1. octets → caractères imprimables de GPT-2 */
    size_t cap = n * 3 + 1;
    char *s = malloc(cap);
    symbole_t *sym = malloc(sizeof(symbole_t) * n);
    char *paire = malloc(cap + 1);
    if (!s || !sym || !paire) {
        free(s), free(sym), free(paire);
        return -1;
    }
    int lg = 0, ns = 0;
    for (size_t i = 0; i < n; i++) {
        unsigned char o = (unsigned char)texte[i];
        sym[ns].debut = lg;
        sym[ns].lg = m->lg_car_octet[o];
        memcpy(s + lg, m->car_octet[o], (size_t)m->lg_car_octet[o]);
        lg += m->lg_car_octet[o];
        ns++;
    }
    /* 2. fusions : la mieux classée d'abord, la plus à gauche à rang égal (bpe_octets.py, llama.cpp) */
    while (ns > 1) {
        int meilleur = -1, ou = -1;
        for (int i = 0; i + 1 < ns; i++) {
            int la = sym[i].lg, lb = sym[i + 1].lg;
            memcpy(paire, s + sym[i].debut, (size_t)la);
            paire[la] = ' ';
            memcpy(paire + la + 1, s + sym[i + 1].debut, (size_t)lb);
            int32_t r = table_chercher(&m->t_fusions, m->fusions, m->lg_fusions, paire, (size_t)(la + 1 + lb));
            if (r >= 0 && (meilleur < 0 || r < meilleur)) meilleur = r, ou = i;
        }
        if (meilleur < 0) break;
        sym[ou].lg += sym[ou + 1].lg; /* les symboles voisins sont contigus dans s */
        memmove(sym + ou + 1, sym + ou + 2, sizeof(symbole_t) * (size_t)(ns - ou - 2));
        ns--;
    }
    /* 3. symboles → identifiants (symbole absent : un jeton par caractère) */
    int k = 0;
    for (int i = 0; i < ns; i++) {
        int32_t id = table_chercher(&m->t_vocab, m->jetons, m->lg_jetons, s + sym[i].debut, (size_t)sym[i].lg);
        if (id >= 0) {
            if (k >= max) goto trop;
            ids[k++] = id;
            continue;
        }
        for (int j = 0; j < sym[i].lg;) {
            int cp, l = lire_utf8((const unsigned char *)s + sym[i].debut + j, (size_t)(sym[i].lg - j), &cp);
            int32_t c = table_chercher(&m->t_vocab, m->jetons, m->lg_jetons, s + sym[i].debut + j, (size_t)l);
            if (c >= 0) {
                if (k >= max) goto trop;
                ids[k++] = c;
            }
            j += l;
        }
    }
    free(s), free(sym), free(paire);
    return k;
trop:
    free(s), free(sym), free(paire);
    return -1;
}

int poche_octets(const poche_modele *m, int32_t id, char *tampon, int taille) {
    if (id < 0 || id >= m->vocab) return -1;
    const char *j = m->jetons[id];
    int lg = (int)m->lg_jetons[id], t = m->types[id], k = 0;
    if (isole(t)) {
        if (lg > taille) return -1;
        memcpy(tampon, j, (size_t)lg);
        return lg;
    }
    if (m->tok_gemma4) {
        if (t == OCTET && lg == 6) {
            if (taille < 1) return -1;
            tampon[0] = (char)strtol(j + 3, NULL, 16);
            return 1;
        }
        if (t == INUTILISE) return 0;
        for (int i = 0; i < lg;) { /* « ▁ » (E2 96 81) → espace */
            if (i + 3 <= lg && (unsigned char)j[i] == 0xE2 && (unsigned char)j[i + 1] == 0x96 &&
                (unsigned char)j[i + 2] == 0x81) {
                if (k + 1 > taille) return -1;
                tampon[k++] = ' ';
                i += 3;
            } else {
                if (k + 1 > taille) return -1;
                tampon[k++] = j[i++];
            }
        }
        return k;
    }
    if (t == INUTILISE || t == OCTET) return 0; /* llama.cpp ne les affiche pas */
    for (int i = 0; i < lg;) {
        int cp, l = lire_utf8((const unsigned char *)j + i, (size_t)(lg - i), &cp);
        if (cp < 0x200 && m->octet_de_car[cp] >= 0) {
            if (k + 1 > taille) return -1;
            tampon[k++] = (char)m->octet_de_car[cp];
        } else {
            if (k + l > taille) return -1;
            memcpy(tampon + k, j + i, (size_t)l);
            k += l;
        }
        i += l;
    }
    return k;
}

/* ========================================================================================================= calcul */

struct ggml_tensor *poche_rms(struct ggml_context *ctx, struct ggml_tensor *x, struct ggml_tensor *gain, float eps) {
    return ggml_mul(ctx, ggml_rms_norm(ctx, x, eps), gain);
}

/* Couche Gated DeltaNet (qwen35.py, _gdn et gdn_generique ; calcul.py, conv1d_causale et delta_a_porte) */
static struct ggml_tensor *couche_gdn(poche_modele *m, struct ggml_context *ctx, struct ggml_cgraph *gf, couche_t *c,
                                      struct ggml_tensor *h, int T) {
    const dims_t *d = &m->d;
    const int K = d->noyau, C = d->canaux, Hk = d->tetes_k, Dk = d->dim_k, Hv = d->tetes_v, Dv = d->dim_v;
    struct ggml_tensor *qkv = ggml_mul_mat(ctx, c->attn_qkv, h);  /* [C, T] */
    struct ggml_tensor *z = ggml_mul_mat(ctx, c->attn_gate, h);   /* [Hv·Dv, T] */
    struct ggml_tensor *a = ggml_mul_mat(ctx, c->ssm_alpha, h);   /* [Hv, T] */
    struct ggml_tensor *b = ggml_mul_mat(ctx, c->ssm_beta, h);    /* [Hv, T] */
    /* convolution causale : l'état garde les K − 1 dernières entrées brutes */
    struct ggml_tensor *xc = ggml_concat(ctx, c->conv, qkv, 1); /* [C, K − 1 + T] */
    ggml_build_forward_expand(
        gf, ggml_cpy(ctx, ggml_view_2d(ctx, xc, C, K - 1, xc->nb[1], (size_t)T * xc->nb[1]), c->conv));
    struct ggml_tensor *sx = ggml_cont(ctx, ggml_transpose(ctx, xc));
    sx = ggml_reshape_3d(ctx, sx, K - 1 + T, C, 1);
    struct ggml_tensor *u = ggml_reshape_2d(ctx, ggml_ssm_conv(ctx, sx, c->ssm_conv1d), C, T);
    u = ggml_silu(ctx, u);
    const size_t f = sizeof(float), nk = (size_t)Hk * Dk;
    struct ggml_tensor *q = ggml_view_4d(ctx, u, Dk, Hk, T, 1, Dk * f, u->nb[1], u->nb[1] * T, 0);
    struct ggml_tensor *k = ggml_view_4d(ctx, u, Dk, Hk, T, 1, Dk * f, u->nb[1], u->nb[1] * T, nk * f);
    struct ggml_tensor *v = ggml_view_4d(ctx, u, Dv, Hv, T, 1, Dv * f, u->nb[1], u->nb[1] * T, 2 * nk * f);
    q = ggml_l2_norm(ctx, ggml_cont(ctx, q), 1e-6f);
    k = ggml_l2_norm(ctx, ggml_cont(ctx, k), 1e-6f);
    v = ggml_cont(ctx, v);
    /* log γ = ssm_a · softplus(a + dt_bias) ≤ 0 ; β = σ(b) */
    struct ggml_tensor *g = ggml_mul(ctx, ggml_softplus(ctx, ggml_add(ctx, a, c->ssm_dt_bias)), c->ssm_a);
    g = ggml_reshape_4d(ctx, g, 1, Hv, T, 1);
    struct ggml_tensor *beta = ggml_reshape_4d(ctx, ggml_sigmoid(ctx, b), 1, Hv, T, 1);
    /* Dk = Dv : l'échelle 1/√Dk de q est compensée par le 1/√P de ggml (calcul.py) */
    struct ggml_tensor *S = ggml_reshape_4d(ctx, c->S, Dv, Dv, Hv, 1);
    struct ggml_tensor *r = ggml_gated_delta_net_ext(ctx, q, k, v, g, beta, S, NULL, NULL, NULL, NULL, false);
    const size_t n_o = (size_t)Dv * Hv * T;
    ggml_build_forward_expand(gf, ggml_cpy(ctx, ggml_view_1d(ctx, r, (int64_t)Dv * Dv * Hv, n_o * f), c->S));
    struct ggml_tensor *o = ggml_reshape_3d(ctx, ggml_view_1d(ctx, r, (int64_t)n_o, 0), Dv, Hv, T);
    /* norme à porte : RMSNorm de chaque tête × ssm_norm × silu(z) */
    o = ggml_mul(ctx, ggml_rms_norm(ctx, o, d->eps), c->ssm_norm);
    o = ggml_mul(ctx, o, ggml_silu(ctx, ggml_reshape_3d(ctx, z, Dv, Hv, T)));
    return ggml_mul_mat(ctx, c->ssm_out, ggml_reshape_2d(ctx, o, (int64_t)Hv * Dv, T));
}

/* Couche d'attention complète à porte (qwen35.py, _attention ; calcul.py, rope et attention) */
static struct ggml_tensor *couche_attention(poche_modele *m, struct ggml_context *ctx, couche_t *c,
                                            struct ggml_tensor *h, int T, int n, struct ggml_tensor *pos,
                                            struct ggml_tensor *lignes, struct ggml_tensor *masque) {
    const dims_t *d = &m->d;
    const int H = d->tetes, Hkv = d->tetes_kv, D = d->dim_tete, Dv = d->dim_valeur;
    struct ggml_tensor *qg = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, c->attn_q, h), 2 * D, H, T);
    struct ggml_tensor *q = ggml_cont(ctx, ggml_view_3d(ctx, qg, D, H, T, qg->nb[1], qg->nb[2], 0));
    struct ggml_tensor *porte = ggml_cont(ctx, ggml_view_3d(ctx, qg, D, H, T, qg->nb[1], qg->nb[2], D * sizeof(float)));
    porte = ggml_reshape_2d(ctx, porte, (int64_t)H * D, T);
    q = rms(ctx, q, c->attn_q_norm, d->eps);
    struct ggml_tensor *k = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, c->attn_k, h), D, Hkv, T);
    k = rms(ctx, k, c->attn_k_norm, d->eps);
    struct ggml_tensor *v = ggml_mul_mat(ctx, c->attn_v, h); /* [Hkv·Dv, T] */
    int sections[4] = {d->sections[0], d->sections[1], d->sections[2], d->sections[3]};
    q = ggml_rope_multi(ctx, q, pos, NULL, d->dims_rope, sections, GGML_ROPE_TYPE_IMROPE, 0, d->base_rope, 1.0f, 0.0f,
                        1.0f, 0.0f, 0.0f);
    k = ggml_rope_multi(ctx, k, pos, NULL, d->dims_rope, sections, GGML_ROPE_TYPE_IMROPE, 0, d->base_rope, 1.0f, 0.0f,
                        1.0f, 0.0f, 0.0f);
    struct ggml_tensor *Kc = ggml_set_rows(ctx, c->K, ggml_reshape_2d(ctx, k, (int64_t)Hkv * D, T), lignes);
    struct ggml_tensor *Vc = ggml_set_rows(ctx, c->V, v, lignes);
    struct ggml_tensor *Kv = ggml_view_3d(ctx, Kc, D, Hkv, n, ggml_row_size(Kc->type, D), Kc->nb[1], 0);
    struct ggml_tensor *Vv = ggml_view_3d(ctx, Vc, Dv, Hkv, n, ggml_row_size(Vc->type, Dv), Vc->nb[1], 0);
    struct ggml_tensor *o = ggml_flash_attn_ext(ctx, ggml_permute(ctx, q, 0, 2, 1, 3), ggml_permute(ctx, Kv, 0, 2, 1, 3),
                                                ggml_permute(ctx, Vv, 0, 2, 1, 3), masque, 1.0f / sqrtf((float)D), 0.0f,
                                                0.0f); /* [Dv, H, T] */
    o = ggml_mul(ctx, ggml_reshape_2d(ctx, o, (int64_t)H * Dv, T), ggml_sigmoid(ctx, porte));
    return ggml_mul_mat(ctx, c->attn_output, o);
}

/* Couche d'attention de qwen3 (qwen3.py, _corps) : RMSNorm de chaque tête de q et k (gain partagé) AVANT la
 * rotation « neox », GQA, sans porte */
static struct ggml_tensor *couche_attention_qwen3(poche_modele *m, struct ggml_context *ctx, couche_t *c,
                                                  struct ggml_tensor *h, int T, int n, const entrees_t *e) {
    const dims_t *d = &m->d;
    const int H = d->tetes, Hkv = d->tetes_kv, D = d->dim_tete, Dv = d->dim_valeur;
    struct ggml_tensor *q = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, c->attn_q, h), D, H, T);
    struct ggml_tensor *k = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, c->attn_k, h), D, Hkv, T);
    struct ggml_tensor *v = ggml_mul_mat(ctx, c->attn_v, h); /* [Hkv·Dv, T] */
    q = rms(ctx, q, c->attn_q_norm, d->eps);
    k = rms(ctx, k, c->attn_k_norm, d->eps);
    struct ggml_tensor *p = ggml_view_1d(ctx, e->pos, T, 0); /* positions (les T premières de [4T]) */
    q = ggml_rope_ext(ctx, q, p, NULL, d->dims_rope, GGML_ROPE_TYPE_NEOX, 0, d->base_rope, d->echelle_rope, 0.0f, 1.0f,
                      0.0f, 0.0f);
    k = ggml_rope_ext(ctx, k, p, NULL, d->dims_rope, GGML_ROPE_TYPE_NEOX, 0, d->base_rope, d->echelle_rope, 0.0f, 1.0f,
                      0.0f, 0.0f);
    struct ggml_tensor *Kc = ggml_set_rows(ctx, c->K, ggml_reshape_2d(ctx, k, (int64_t)Hkv * D, T), e->lignes);
    struct ggml_tensor *Vc = ggml_set_rows(ctx, c->V, v, e->lignes);
    struct ggml_tensor *Kv = ggml_view_3d(ctx, Kc, D, Hkv, n, ggml_row_size(Kc->type, D), Kc->nb[1], 0);
    struct ggml_tensor *Vv = ggml_view_3d(ctx, Vc, Dv, Hkv, n, ggml_row_size(Vc->type, Dv), Vc->nb[1], 0);
    struct ggml_tensor *o = ggml_flash_attn_ext(ctx, ggml_permute(ctx, q, 0, 2, 1, 3), ggml_permute(ctx, Kv, 0, 2, 1, 3),
                                                ggml_permute(ctx, Vv, 0, 2, 1, 3), e->masque, d->echelle_attention,
                                                0.0f, 0.0f); /* [Dv, H, T] */
    return ggml_mul_mat(ctx, c->attn_output, ggml_reshape_2d(ctx, o, (int64_t)H * Dv, T));
}

/* Couche d'attention de gemma4 (gemma4.py, _couche) : q et k normés par tête puis tournés (couches globales : RoPE
 * proportionnelle, rope_freqs en facteurs ; couches à fenêtre : leur propre base et dimension) ; v normé SANS gain
 * (couches globales sans attn_v : v vient de la projection k, avant sa norme) ; échelle 1 ; couches à fenêtre : seules
 * les W dernières clés sont visibles ; sortie normée par post_attention_norm. */
static struct ggml_tensor *couche_attention_gemma4(poche_modele *m, struct ggml_context *ctx, couche_t *c,
                                                   struct ggml_tensor *h, int T, int n, const entrees_t *e) {
    const dims_t *d = &m->d;
    const int H = d->tetes, Hkv = c->hkv, D = c->D, Dv = c->Dv;
    struct ggml_tensor *q = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, c->attn_q, h), D, H, T);
    struct ggml_tensor *kb = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, c->attn_k, h), D, Hkv, T);
    struct ggml_tensor *v = c->attn_v ? ggml_reshape_3d(ctx, ggml_mul_mat(ctx, c->attn_v, h), Dv, Hkv, T) : kb;
    q = rms(ctx, q, c->attn_q_norm, d->eps);
    struct ggml_tensor *k = rms(ctx, kb, c->attn_k_norm, d->eps);
    v = ggml_rms_norm(ctx, v, d->eps);
    struct ggml_tensor *p = ggml_view_1d(ctx, e->pos, T, 0);
    const int dims = c->fen ? d->dims_rope_fen : d->dims_rope;
    const float base = c->fen ? d->base_rope_fen : d->base_rope;
    struct ggml_tensor *f = c->fen ? NULL : m->rope_freqs;
    q = ggml_rope_ext(ctx, q, p, f, dims, GGML_ROPE_TYPE_NEOX, 0, base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    k = ggml_rope_ext(ctx, k, p, f, dims, GGML_ROPE_TYPE_NEOX, 0, base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    const int circ = c->fen && m->circ; /* cache circulaire : toutes ses places, masquées d'après leurs positions */
    struct ggml_tensor *lignes = circ ? e->lignes_fen : e->lignes;
    struct ggml_tensor *Kc = ggml_set_rows(ctx, c->K, ggml_reshape_2d(ctx, k, (int64_t)Hkv * D, T), lignes);
    struct ggml_tensor *Vc = ggml_set_rows(ctx, c->V, ggml_reshape_2d(ctx, v, (int64_t)Hkv * Dv, T), lignes);
    const int debut = circ ? 0 : c->fen ? e->debut_fen : 0, nk = circ ? m->circ : n - debut;
    struct ggml_tensor *Kv = ggml_view_3d(ctx, Kc, D, Hkv, nk, ggml_row_size(Kc->type, D), Kc->nb[1], (size_t)debut * Kc->nb[1]);
    struct ggml_tensor *Vv = ggml_view_3d(ctx, Vc, Dv, Hkv, nk, ggml_row_size(Vc->type, Dv), Vc->nb[1], (size_t)debut * Vc->nb[1]);
    struct ggml_tensor *o = ggml_flash_attn_ext(ctx, ggml_permute(ctx, q, 0, 2, 1, 3), ggml_permute(ctx, Kv, 0, 2, 1, 3),
                                                ggml_permute(ctx, Vv, 0, 2, 1, 3), c->fen ? e->masque_fen : e->masque,
                                                1.0f, 0.0f, 0.0f); /* [Dv, H, T] */
    o = ggml_mul_mat(ctx, c->attn_output, ggml_reshape_2d(ctx, o, (int64_t)H * Dv, T));
    return rms(ctx, o, c->post_attn_norm, d->eps);
}

struct ggml_tensor *poche_melangeur(poche_modele *m, struct ggml_context *ctx, struct ggml_cgraph *gf, int l,
                                    struct ggml_tensor *x, int T, int n, const entrees_t *e) {
    couche_t *c = &m->c[l];
    struct ggml_tensor *h = rms(ctx, x, c->attn_norm, m->d.eps), *y;
    if (m->d.arch == ARCH_GEMMA4) y = couche_attention_gemma4(m, ctx, c, h, T, n, e);
    else if (m->d.arch == ARCH_QWEN3) y = couche_attention_qwen3(m, ctx, c, h, T, n, e);
    else y = c->gdn ? couche_gdn(m, ctx, gf, c, h, T) : couche_attention(m, ctx, c, h, T, n, e->pos, e->lignes, e->masque);
    return ggml_add(ctx, x, y);
}

void poche_creer_entrees(poche_modele *m, struct ggml_context *ctx, int T, entrees_t *e) {
    const int n = m->n + T;
    memset(e, 0, sizeof *e);
    e->ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T);
    e->pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4 * T);
    e->lignes = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T);
    if (T > 1) e->masque = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n, T);
    if (m->circ) {
        e->lignes_fen = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T);
        e->masque_fen = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, m->circ, T);
        ggml_set_input(e->lignes_fen);
    } else if (m->d.arch == ARCH_GEMMA4 && m->d.fenetre > 0) {
        /* la première requête (position m->n) voit les W dernières clés : rien avant m->n − W + 1 n'est lu */
        e->debut_fen = m->n - m->d.fenetre + 1 > 0 ? m->n - m->d.fenetre + 1 : 0;
        if (T > 1) e->masque_fen = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n - e->debut_fen, T);
    }
    ggml_set_input(e->ids), ggml_set_input(e->pos), ggml_set_input(e->lignes);
    if (e->masque) ggml_set_input(e->masque);
    if (e->masque_fen) ggml_set_input(e->masque_fen);
}

void poche_remplir_entrees(poche_modele *m, int T, const entrees_t *e, const int32_t *ids) {
    const int p0 = m->n, n = p0 + T, W = m->d.fenetre;
    /* positions (t, h, w, e) = (p, p, p, 0) pour la RoPE multiple de qwen35 ; les autres lisent les T premières */
    int32_t *tmp = malloc(sizeof(int32_t) * 4 * (size_t)T);
    for (int i = 0; i < T; i++) tmp[i] = tmp[T + i] = tmp[2 * T + i] = p0 + i, tmp[3 * T + i] = 0;
    ggml_backend_tensor_set(e->ids, ids, 0, sizeof(int32_t) * (size_t)T);
    ggml_backend_tensor_set(e->pos, tmp, 0, sizeof(int32_t) * 4 * (size_t)T);
    ggml_backend_tensor_set(e->lignes, tmp, 0, sizeof(int32_t) * (size_t)T);
    free(tmp);
    if (e->masque) {
        uint16_t *mq = malloc(sizeof(uint16_t) * (size_t)n * T);
        for (int i = 0; i < T; i++)
            for (int j = 0; j < n; j++) mq[(size_t)i * n + j] = j <= p0 + i ? 0x0000 : 0xFC00; /* 0 ou −inf (f16) */
        ggml_backend_tensor_set(e->masque, mq, 0, sizeof(uint16_t) * (size_t)n * T);
        free(mq);
    }
    if (m->circ) {
        /* place j : la dernière position p < n telle que p mod C = j (aucune si j ≥ n) ; visible de la requête q si
           p ≤ q et q − p < W */
        const int C = m->circ;
        int32_t *lg = malloc(sizeof(int32_t) * (size_t)T);
        for (int i = 0; i < T; i++) lg[i] = (p0 + i) % C;
        ggml_backend_tensor_set(e->lignes_fen, lg, 0, sizeof(int32_t) * (size_t)T);
        free(lg);
        uint16_t *mq = malloc(sizeof(uint16_t) * (size_t)C * T);
        for (int j = 0; j < C; j++) {
            const int pj = j <= n - 1 ? j + C * ((n - 1 - j) / C) : -1;
            for (int i = 0; i < T; i++) {
                const int q = p0 + i;
                mq[(size_t)i * C + j] = pj >= 0 && pj <= q && q - pj < W ? 0x0000 : 0xFC00;
            }
        }
        ggml_backend_tensor_set(e->masque_fen, mq, 0, sizeof(uint16_t) * (size_t)C * T);
        free(mq);
    } else if (e->masque_fen) {
        const int nk = n - e->debut_fen;
        uint16_t *mq = malloc(sizeof(uint16_t) * (size_t)nk * T);
        for (int i = 0; i < T; i++)
            for (int j = 0; j < nk; j++) {
                const int q = p0 + i, pk = e->debut_fen + j;
                mq[(size_t)i * nk + j] = pk <= q && q - pk < W ? 0x0000 : 0xFC00;
            }
        ggml_backend_tensor_set(e->masque_fen, mq, 0, sizeof(uint16_t) * (size_t)nk * T);
        free(mq);
    }
}

struct ggml_tensor *poche_plongements(poche_modele *m, struct ggml_context *ctx, const entrees_t *e) {
    struct ggml_tensor *x = ggml_get_rows(ctx, m->emb, e->ids); /* [E, T] */
    if (m->d.arch == ARCH_GEMMA4) x = ggml_scale(ctx, x, sqrtf((float)m->d.plongement));
    return x;
}

/* FFN dense de gemma4 : bas · geglu(porte · h, haut · h), h = rms(x) · ffn_norm (GELU « tanh ») */
static struct ggml_tensor *dense_gemma4(poche_modele *m, struct ggml_context *ctx, couche_t *c, struct ggml_tensor *x) {
    struct ggml_tensor *h = rms(ctx, x, c->post_norm, m->d.eps);
    return ggml_mul_mat(ctx, c->ffn_down,
                        ggml_geglu_split(ctx, ggml_mul_mat(ctx, c->ffn_gate, h), ggml_mul_mat(ctx, c->ffn_up, h)));
}

void poche_ffn_debut(poche_modele *m, struct ggml_context *ctx, int l, struct ggml_tensor *x, struct ggml_tensor **a,
                     struct ggml_tensor **rl, struct ggml_tensor **garde) {
    couche_t *c = &m->c[l];
    const float eps = m->d.eps;
    if (m->d.arch == ARCH_GEMMA4) {
        /* le FFN dense reste actif (il tient lieu d'expert partagé) ; routeur sur rms(x) ⊙ gain / √E ; experts sur
           rms(x) · pre_ffw_norm_2 */
        *garde = rms(ctx, dense_gemma4(m, ctx, c, x), c->post_ffw_norm_1, eps);
        *a = rms(ctx, x, c->pre_ffw_norm_2, eps);
        struct ggml_tensor *r = ggml_rms_norm(ctx, x, eps);
        if (c->gain_routeur) r = ggml_mul(ctx, r, c->gain_routeur);
        *rl = ggml_mul_mat(ctx, c->routeur, ggml_scale(ctx, r, 1.0f / sqrtf((float)m->d.plongement)));
        return;
    }
    *garde = NULL;
    *a = rms(ctx, x, c->post_norm, eps);
    *rl = ggml_mul_mat(ctx, c->routeur, *a);
}

struct ggml_tensor *poche_ffn_fin(poche_modele *m, struct ggml_context *ctx, int l, struct ggml_tensor *x,
                                  struct ggml_tensor *garde, struct ggml_tensor *moe) {
    couche_t *c = &m->c[l];
    if (m->d.arch == ARCH_GEMMA4) {
        struct ggml_tensor *y = ggml_add(ctx, garde, rms(ctx, moe, c->post_ffw_norm_2, m->d.eps));
        x = ggml_add(ctx, x, rms(ctx, y, c->post_ffw_norm, m->d.eps));
        return c->echelle != 1.0f ? ggml_scale(ctx, x, c->echelle) : x;
    }
    return ggml_add(ctx, x, moe);
}

/* FFN de la couche l dans le graphe d'une passe (experts compris, s'ils sont projetés) */
static struct ggml_tensor *ffn(poche_modele *m, struct ggml_context *ctx, int l, struct ggml_tensor *x, int T) {
    couche_t *c = &m->c[l];
    if (m->d.experts) {
        struct ggml_tensor *a, *rl, *garde;
        poche_ffn_debut(m, ctx, l, x, &a, &rl, &garde);
        return poche_ffn_fin(m, ctx, l, x, garde, experts_graphe(m, ctx, c, a, rl, T));
    }
    if (m->d.arch == ARCH_GEMMA4) {
        x = ggml_add(ctx, x, rms(ctx, dense_gemma4(m, ctx, c, x), c->post_ffw_norm, m->d.eps));
        return c->echelle != 1.0f ? ggml_scale(ctx, x, c->echelle) : x;
    }
    struct ggml_tensor *h = rms(ctx, x, c->post_norm, m->d.eps);
    struct ggml_tensor *f = ggml_swiglu_split(ctx, ggml_mul_mat(ctx, c->ffn_gate, h), ggml_mul_mat(ctx, c->ffn_up, h));
    return ggml_add(ctx, x, ggml_mul_mat(ctx, c->ffn_down, f));
}

struct ggml_tensor *poche_logits_graphe(poche_modele *m, struct ggml_context *ctx, struct ggml_tensor *x, int T) {
    struct ggml_tensor *xl = ggml_view_2d(ctx, x, m->d.plongement, 1, x->nb[1], (size_t)(T - 1) * x->nb[1]);
    struct ggml_tensor *l = ggml_mul_mat(ctx, m->sortie, rms(ctx, xl, m->norme_sortie, m->d.eps));
    if (m->d.adoucir > 0) /* s · tanh(logits / s) */
        l = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, l, 1.0f / m->d.adoucir)), m->d.adoucir);
    return l;
}

/* Les instantanés dont une ligne de cache entre p0 et p0 + T va être réécrite par un autre jeton ne sont plus
 * valables (leurs lignes K et V ne seraient plus les leurs) : oubliés. */
static void oublier_instantanes(poche_modele *m, const int32_t *ids, int T) {
    const int p0 = m->n;
    for (int i = 0; i < m->max_instantanes; i++) {
        instantane_t *s = &m->inst[i];
        if (s->n <= p0) continue;
        int fin = s->n < p0 + T ? s->n : p0 + T;
        if (memcmp(s->ids + p0, ids, sizeof(int32_t) * (size_t)(fin - p0)) != 0) s->n = 0, s->prioritaire = 0;
    }
}

/* Une passe de T jetons à travers toutes les couches ; les logits du dernier jeton si `logits`. */
static int passe(poche_modele *m, const int32_t *ids, int T, int logits, char *erreur, size_t taille) {
    const dims_t *d = &m->d;
    const int p0 = m->n, n = p0 + T;
    if (n > m->capacite) {
        dire(erreur, taille, "contexte plein (%d positions)", m->capacite);
        return 0;
    }
    oublier_instantanes(m, ids, T);
    if (m->flash) return experts_passe(m, ids, T, logits, erreur, taille);
    size_t octets = ggml_tensor_overhead() * NOEUDS_MAX + ggml_graph_overhead_custom(NOEUDS_MAX, false);
    struct ggml_init_params p = {octets, NULL, true};
    struct ggml_context *ctx = ggml_init(p);
    if (!ctx) {
        dire(erreur, taille, "mémoire insuffisante (graphe)");
        return 0;
    }
    struct ggml_cgraph *gf = ggml_new_graph_custom(ctx, NOEUDS_MAX, false);
    entrees_t e;
    poche_creer_entrees(m, ctx, T, &e);
    struct ggml_tensor *x = poche_plongements(m, ctx, &e);
    for (int l = 0; l < d->couches; l++) {
        x = poche_melangeur(m, ctx, gf, l, x, T, n, &e);
        x = ffn(m, ctx, l, x, T);
    }
    struct ggml_tensor *t_logits = NULL;
    if (logits) {
        t_logits = poche_logits_graphe(m, ctx, x, T);
        ggml_set_output(t_logits);
        ggml_build_forward_expand(gf, t_logits);
    } else {
        ggml_build_forward_expand(gf, x); /* les couches écrivent leurs états et caches */
    }
    if (!ggml_gallocr_alloc_graph(m->galloc, gf)) {
        ggml_free(ctx);
        dire(erreur, taille, "mémoire insuffisante (activations)");
        return 0;
    }
    poche_remplir_entrees(m, T, &e, ids);
    if (ggml_backend_graph_compute(m->cpu, gf) != GGML_STATUS_SUCCESS) {
        ggml_free(ctx);
        dire(erreur, taille, "échec du calcul");
        return 0;
    }
    if (t_logits) ggml_backend_tensor_get(t_logits, m->logits, 0, sizeof(float) * (size_t)d->vocab);
    ggml_free(ctx);
    memcpy(m->ids + p0, ids, sizeof(int32_t) * (size_t)T);
    m->n = n;
    return 1;
}

/* ===================================================================================================== instantanés */

static void etat_zero(poche_modele *m) {
    for (int l = 0; l < m->d.couches; l++)
        if (m->c[l].gdn) {
            ggml_backend_tensor_memset(m->c[l].conv, 0, 0, ggml_nbytes(m->c[l].conv));
            ggml_backend_tensor_memset(m->c[l].S, 0, 0, ggml_nbytes(m->c[l].S));
        }
    m->n = 0; /* caches circulaires : les places se lisent d'après les positions, rien d'ancien n'est visible */
}

/* Ce qu'un instantané pris à la longueur n doit garder, en morceaux de mémoire, toujours dans le même ordre : états
 * GDN (qwen35) ; fenêtre des caches circulaires (gemma4) : les clés et valeurs des W dernières positions avant n, que
 * la suite écrasera. Les caches linéaires n'ont rien à garder (leurs lignes restent, oublier_instantanes y veille). */
typedef void (*morceau_f)(void *adresse, size_t n, void *ctx);

static void morceaux_etat(poche_modele *m, int n, morceau_f f, void *ctx) {
    for (int l = 0; l < m->d.couches; l++)
        if (m->c[l].gdn) {
            f(m->c[l].conv->data, ggml_nbytes(m->c[l].conv), ctx);
            f(m->c[l].S->data, ggml_nbytes(m->c[l].S), ctx);
        }
    if (!m->circ) return;
    const int C = m->circ, debut = n - m->d.fenetre > 0 ? n - m->d.fenetre : 0;
    for (int l = 0; l < m->d.couches; l++) {
        couche_t *c = &m->c[l];
        if (!c->fen) continue;
        for (int t = debut; t < n;) { /* places t mod C, d'un seul tenant jusqu'au bout du cache */
            const int p = t % C, k = n - t < C - p ? n - t : C - p;
            f((char *)c->K->data + (size_t)p * c->K->nb[1], (size_t)k * c->K->nb[1], ctx);
            f((char *)c->V->data + (size_t)p * c->V->nb[1], (size_t)k * c->V->nb[1], ctx);
            t += k;
        }
    }
}

typedef struct {
    char *ram;  /* en mémoire, sinon dans le fichier fd à partir de off */
    int fd, lire, ok;
    off_t off;
} transfert_t;

static void transferer(void *adresse, size_t n, void *x) {
    transfert_t *t = x;
    if (!t->ok) return;
    if (t->ram) {
        if (t->lire) memcpy(adresse, t->ram, n);
        else memcpy(t->ram, adresse, n);
        t->ram += n;
        return;
    }
    char *p = adresse;
    while (n) {
        ssize_t r = t->lire ? pread(t->fd, p, n, t->off) : pwrite(t->fd, p, n, t->off);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) {
            t->ok = 0;
            return;
        }
        p += r, n -= (size_t)r, t->off += r;
    }
}

/* Copie l'état de l'instantané s (lire = 0 : vers lui ; 1 : depuis lui) ; rend 0 en cas d'échec */
static int copier_etat(poche_modele *m, instantane_t *s, int n, int lire) {
    if (!m->octets_instantane) return 1;
    transfert_t t = {s->donnees, m->fd_etat, lire, 1, (off_t)((size_t)(s - m->inst) * m->octets_instantane)};
    if (!t.ram && t.fd < 0) return 0;
    morceaux_etat(m, n, transferer, &t);
    return t.ok;
}

static void prendre_instantane(poche_modele *m, int prioritaire) {
    if (!m->n || (m->max_instantanes == 1 && !prioritaire)) return;
    instantane_t *s = NULL;
    for (int i = 0; i < m->max_instantanes; i++) /* déjà pris : rafraîchi */
        if (m->inst[i].n == m->n && !memcmp(m->inst[i].ids, m->ids, sizeof(int32_t) * (size_t)m->n)) {
            m->inst[i].usage = ++m->horloge;
            m->inst[i].prioritaire |= prioritaire;
            return;
        }
    for (int i = 0; i < m->max_instantanes; i++) /* place libre, sinon le plus ancien (les prioritaires en dernier) */
        if (!m->inst[i].n) { s = &m->inst[i]; break; }
    if (!s)
        for (int pass = 0; pass < 2 && !s; pass++)
            for (int i = 0; i < m->max_instantanes; i++)
                if ((pass || !m->inst[i].prioritaire) && (!s || m->inst[i].usage < s->usage)) s = &m->inst[i];
    free(s->ids);
    s->n = 0;
    s->ids = malloc(sizeof(int32_t) * (size_t)m->n);
    if (!s->donnees && m->octets_instantane && m->fd_etat < 0) s->donnees = malloc(m->octets_instantane);
    if (!s->ids || (m->octets_instantane && m->fd_etat < 0 && !s->donnees) || !copier_etat(m, s, m->n, 0)) return;
    memcpy(s->ids, m->ids, sizeof(int32_t) * (size_t)m->n);
    s->n = m->n;
    s->usage = ++m->horloge;
    s->prioritaire = prioritaire;
}

static int restaurer(poche_modele *m, instantane_t *s) {
    if (!copier_etat(m, s, s->n, 1)) {
        s->n = 0;
        return 0;
    }
    memcpy(m->ids, s->ids, sizeof(int32_t) * (size_t)s->n);
    m->n = s->n;
    s->usage = ++m->horloge;
    return 1;
}

/* L'état courant peut-il revenir à la longueur c sans instantané ? Pas d'état récurrent (GDN), et, cache circulaire,
 * les W − 1 positions avant c encore à leur place (aucune n'a été écrasée depuis). */
static int recul_possible(const poche_modele *m, int c) {
    if (m->octets_etat_gdn) return 0;
    if (!m->circ || m->n <= m->circ) return 1;
    const int besoin = c - m->d.fenetre + 1 > 0 ? c - m->d.fenetre + 1 : 0;
    return besoin >= m->n - m->circ;
}

/* ================================================================================================ échantillonnage */

static uint64_t alea(uint64_t *x) { /* xorshift64* */
    *x ^= *x >> 12, *x ^= *x << 25, *x ^= *x >> 27;
    return *x * 2685821657736338717ULL;
}

typedef struct {
    float p;
    int32_t id;
} candidat_t;

static int par_proba(const void *a, const void *b) {
    float x = ((const candidat_t *)a)->p, y = ((const candidat_t *)b)->p;
    return (x < y) - (x > y);
}

static int32_t echantillonner(poche_modele *m, const poche_echantillonnage *e, uint64_t *graine) {
    const float *l = m->logits;
    const int V = m->d.vocab;
    int meilleur = 0;
    for (int i = 1; i < V; i++)
        if (l[i] > l[meilleur]) meilleur = i;
    if (!e || e->temperature <= 0.0f) return meilleur;
    /* les k plus probables (k = top_k, 64 par défaut), triés */
    int k = e->top_k > 0 ? e->top_k : 64;
    if (k > V) k = V;
    candidat_t *c = malloc(sizeof(candidat_t) * (size_t)k);
    int nc = 0;
    for (int i = 0; i < V; i++) {
        if (nc < k) {
            c[nc].p = l[i], c[nc].id = i, nc++;
            if (nc == k) qsort(c, (size_t)nc, sizeof *c, par_proba);
        } else if (l[i] > c[k - 1].p) {
            int j = k - 1;
            while (j > 0 && c[j - 1].p < l[i]) c[j] = c[j - 1], j--;
            c[j].p = l[i], c[j].id = i;
        }
    }
    if (nc < k) qsort(c, (size_t)nc, sizeof *c, par_proba);
    /* softmax à la température, puis min_p et top_p */
    float max = c[0].p, somme = 0;
    for (int i = 0; i < nc; i++) somme += (c[i].p = expf((c[i].p - max) / e->temperature));
    for (int i = 0; i < nc; i++) c[i].p /= somme;
    int garde = nc;
    if (e->min_p > 0)
        for (int i = 1; i < garde; i++)
            if (c[i].p < e->min_p * c[0].p) { garde = i; break; }
    if (e->top_p > 0 && e->top_p < 1) {
        float cumul = 0;
        for (int i = 0; i < garde; i++)
            if ((cumul += c[i].p) >= e->top_p) { garde = i + 1; break; }
    }
    somme = 0;
    for (int i = 0; i < garde; i++) somme += c[i].p;
    float r = (float)((alea(graine) >> 11) * (1.0 / 9007199254740992.0)) * somme;
    int32_t choisi = c[garde - 1].id;
    for (int i = 0; i < garde; i++)
        if ((r -= c[i].p) <= 0) { choisi = c[i].id; break; }
    free(c);
    return choisi;
}

/* ===================================================================================================== génération */

int poche_generer(poche_modele *m, const int32_t *ids, int n, int stable, const int32_t *arrets, int n_arrets,
                  const poche_echantillonnage *e, poche_rappel rappel, void *u, poche_stats *stats, char *erreur,
                  size_t taille) {
    poche_stats st = {0};
    m->arret = 0;
    const uint64_t lus0 = m->experts_lus, trouves0 = m->experts_trouves, octets0 = m->octets_lus;
    const double lecture0 = m->s_lecture;
    if (n < 1 || n >= m->capacite) {
        dire(erreur, taille, "prompt de %d jetons pour un contexte de %d", n, m->capacite);
        return -1;
    }
    for (int i = 0; i < n; i++)
        if (ids[i] < 0 || ids[i] >= m->d.vocab) {
            dire(erreur, taille, "jeton %d hors du vocabulaire", ids[i]);
            return -1;
        }
    /* reprise : l'état courant s'il est un début du prompt (au plus n − 1 jetons : il faut relire le dernier pour
       avoir ses logits), sinon le plus long instantané qui en est un début, sinon depuis zéro */
    int commun = 0;
    while (commun < m->n && commun < n - 1 && m->ids[commun] == ids[commun]) commun++;
    if (commun < m->n) {
        instantane_t *s = NULL;
        for (int i = 0; i < m->max_instantanes; i++) {
            instantane_t *x = &m->inst[i];
            if (x->n && x->n <= n - 1 && (!s || x->n > s->n) && !memcmp(x->ids, ids, sizeof(int32_t) * (size_t)x->n))
                s = x;
        }
        if (recul_possible(m, commun) && (!s || s->n <= commun)) m->n = commun; /* caches K, V : on recule */
        else if (!s || !restaurer(m, s)) etat_zero(m);
    }
    st.jetons_repris = m->n;
    double t0 = maintenant();
    while (m->n < n) {
        const int morceau = m->flash ? MORCEAU_FLASH : MORCEAU;
        int fin = m->n + morceau < n ? m->n + morceau : n;
        if (stable > m->n && stable < fin) fin = stable;
        if (!passe(m, ids + m->n, fin - m->n, fin == n, erreur, taille)) return -1;
        if (m->n == stable && stable < n) prendre_instantane(m, 1);
        if (m->arret) return 0;
    }
    st.jetons_prompt = n - st.jetons_repris;
    st.s_prompt = maintenant() - t0;
    prendre_instantane(m, 0);
    uint64_t graine = e && e->graine ? e->graine : (uint64_t)time(NULL) * 2654435761ULL + 1;
    int produits = 0;
    double t1 = maintenant();
    for (;;) {
        int32_t id = echantillonner(m, e, &graine);
        produits++;
        int arreter = rappel ? rappel(u, id) : 0;
        int fin = 0;
        for (int i = 0; i < n_arrets; i++) fin |= arrets[i] == id;
        if (fin || arreter || m->arret) break;
        if (e && e->max_jetons > 0 && produits >= e->max_jetons) break;
        if (m->n + 1 >= m->capacite) break;
        if (!passe(m, &id, 1, 1, erreur, taille)) return -1;
    }
    st.jetons_produits = produits;
    st.s_production = maintenant() - t1;
    st.experts_lus = (int64_t)(m->experts_lus - lus0);
    st.experts_trouves = (int64_t)(m->experts_trouves - trouves0);
    st.octets_lus = (int64_t)(m->octets_lus - octets0);
    st.s_lecture = m->s_lecture - lecture0;
    if (stats) *stats = st;
    if (m->pool) ggml_threadpool_pause(m->pool); /* les fils de calcul dorment entre deux demandes */
    return produits;
}

void poche_arreter(poche_modele *m) {
    if (m) m->arret = 1;
}

/* ===================================================================================================== ouverture */

static void ajouter(char **s, size_t *lg, size_t *cap, const char *format, ...) {
    va_list a;
    for (;;) {
        va_start(a, format);
        int k = vsnprintf(*s + *lg, *cap - *lg, format, a);
        va_end(a);
        if (k < 0) return;
        if (*lg + (size_t)k < *cap) {
            *lg += (size_t)k;
            return;
        }
        *cap = (*cap + (size_t)k) * 2;
        *s = realloc(*s, *cap);
    }
}

static void ajouter_json(char **s, size_t *lg, size_t *cap, const char *t, size_t n) {
    ajouter(s, lg, cap, "\"");
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)t[i];
        if (c == '"' || c == '\\') ajouter(s, lg, cap, "\\%c", c);
        else if (c < 0x20) ajouter(s, lg, cap, "\\u%04x", c);
        else ajouter(s, lg, cap, "%c", c);
    }
    ajouter(s, lg, cap, "\"");
}

static void ecrire_infos(poche_modele *m) {
    size_t lg = 0, cap = 4096;
    char *s = malloc(cap);
    const char *nom = lire_chaine(m->gguf, "general.name");
    const char *pre = lire_chaine(m->gguf, "tokenizer.ggml.pre");
    const char *arch = lire_chaine(m->gguf, "general.architecture");
    int64_t eos = -1;
    lire_entier(m->gguf, "tokenizer.ggml.eos_token_id", &eos);
    ajouter(&s, &lg, &cap, "{\"architecture\":");
    ajouter_json(&s, &lg, &cap, arch ? arch : "", arch ? strlen(arch) : 0);
    ajouter(&s, &lg, &cap, ",\"nom\":");
    ajouter_json(&s, &lg, &cap, nom ? nom : "", nom ? strlen(nom) : 0);
    ajouter(&s, &lg, &cap, ",\"pre\":");
    ajouter_json(&s, &lg, &cap, pre ? pre : "", pre ? strlen(pre) : 0);
    ajouter(&s, &lg, &cap,
            ",\"contexte\":%d,\"contexte_max\":%d,\"vocabulaire\":%d,\"couches\":%d,\"fin_de_texte\":%lld,"
            "\"octets_poids\":%zu,\"octets_etat\":%zu,\"octets_kv\":%zu,\"cache_kv\":\"%s\",\"fenetre_circulaire\":%d,"
            "\"octets_instantane\":%zu,\"instantanes\":\"%s\",",
            m->capacite, m->d.contexte, m->d.vocab, m->d.couches, (long long)eos, m->octets_poids, m->octets_etat_gdn,
            m->octets_kv, ggml_type_name(m->type_kv), m->circ, m->octets_instantane,
            m->fd_etat >= 0 ? "flash" : "memoire");
    if (m->d.experts)
        ajouter(&s, &lg, &cap,
                "\"experts\":{\"nombre\":%d,\"actifs\":%d,\"mode\":\"%s\",\"octets\":%zu,\"places\":%d,"
                "\"places_zone\":%d,\"zones\":%d,\"octets_cache\":%zu},",
                m->d.experts, m->d.actifs, m->flash ? "flash" : "projetes", m->octets_experts, m->places,
                m->places_zone, m->n_zones, m->octets_cache);
    ajouter(&s, &lg, &cap, "\"speciaux\":{");
    int premier = 1;
    for (int i = 0; i < m->vocab; i++)
        if (isole(m->types[i])) {
            if (!premier) ajouter(&s, &lg, &cap, ",");
            premier = 0;
            ajouter_json(&s, &lg, &cap, m->jetons[i], m->lg_jetons[i]);
            ajouter(&s, &lg, &cap, ":%d", i);
        }
    ajouter(&s, &lg, &cap, "}}");
    m->infos = s;
}

typedef struct {
    int64_t i;
    size_t debut, fin; /* dans la partie données du fichier */
} place_tenseur_t;

static int par_debut(const void *a, const void *b) {
    size_t x = ((const place_tenseur_t *)a)->debut, y = ((const place_tenseur_t *)b)->debut;
    return (x > y) - (x < y);
}

/* Tenseur à ne pas projeter : experts empilés lus sur la flash, vision, audio et tête MTP de gemma4 (jamais lus) */
static int sauter(const poche_modele *m, int sans_experts, const char *nom) {
    return (sans_experts && experts_empiles(nom)) || (m->d.arch == ARCH_GEMMA4 && ignore_gemma4(nom, m->d.couches));
}

/* Projette les tenseurs (sauf les experts empilés si `sans_experts`) : une projection par suite de tenseurs voisins
 * dans le fichier, les tenseurs pointent dedans (sans copie). Les experts lus sur la flash ne sont jamais projetés :
 * l'espace d'adresses de l'appli reste celui des seuls poids partagés. */
static int projeter(poche_modele *m, int sans_experts, int precharger, char *erreur, size_t taille) {
    const int64_t nt = gguf_get_n_tensors(m->gguf);
    const size_t debut = gguf_get_data_offset(m->gguf);
    const size_t page = (size_t)sysconf(_SC_PAGESIZE);
    struct stat st;
    if (fstat(m->fd, &st) != 0) {
        dire(erreur, taille, "fichier illisible");
        return 0;
    }
    const size_t donnees = (size_t)st.st_size - debut;
    place_tenseur_t *t = malloc(sizeof *t * (size_t)(nt ? nt : 1));
    m->cartes = calloc((size_t)(nt ? nt : 1), sizeof(carte_t));
    if (!t || !m->cartes) {
        free(t);
        dire(erreur, taille, "mémoire insuffisante");
        return 0;
    }
    int k = 0;
    for (int64_t i = 0; i < nt; i++) {
        struct ggml_tensor *x = ggml_get_tensor(m->meta, gguf_get_tensor_name(m->gguf, i));
        size_t off = gguf_get_tensor_offset(m->gguf, i);
        if (!x || off + ggml_nbytes(x) > donnees) {
            free(t);
            dire(erreur, taille, "fichier tronqué (tenseur %s)", gguf_get_tensor_name(m->gguf, i));
            return 0;
        }
        t[k].i = i, t[k].debut = off, t[k].fin = off + ggml_nbytes(x);
        k++;
    }
    qsort(t, (size_t)k, sizeof *t, par_debut);
    m->octets_poids = 0;
    for (int a = 0; a < k;) {
        if (sauter(m, sans_experts, gguf_get_tensor_name(m->gguf, t[a].i))) {
            a++;
            continue;
        }
        int b = a;
        size_t fin = t[a].fin;
        while (b + 1 < k && !sauter(m, sans_experts, gguf_get_tensor_name(m->gguf, t[b + 1].i))) {
            b++;
            if (t[b].fin > fin) fin = t[b].fin;
        }
        size_t de = debut + t[a].debut, depart = de & ~(page - 1);
        size_t lg = debut + fin - depart;
        void *adr = mmap(NULL, lg, PROT_READ, MAP_SHARED, m->fd, (off_t)depart);
        if (adr == MAP_FAILED) {
            free(t);
            dire(erreur, taille, "projection en mémoire impossible (%zu Mo)", lg >> 20);
            return 0;
        }
        if (precharger) madvise(adr, lg, MADV_WILLNEED);
        carte_t *c = &m->cartes[m->n_cartes++];
        c->adresse = adr, c->taille = lg;
        char *base = (char *)adr + (de - depart);
        c->buf = ggml_backend_cpu_buffer_from_ptr(base, fin - t[a].debut);
        for (int j = a; j <= b; j++) {
            struct ggml_tensor *x = ggml_get_tensor(m->meta, gguf_get_tensor_name(m->gguf, t[j].i));
            ggml_backend_tensor_alloc(c->buf, x, base + (t[j].debut - t[a].debut));
        }
        m->octets_poids += fin - t[a].debut;
        a = b + 1;
    }
    free(t);
    return 1;
}

poche_modele *poche_ouvrir(const char *chemin, const poche_options *o, char *erreur, size_t taille) {
    poche_modele *m = calloc(1, sizeof *m);
    if (!m) return NULL;
    m->fd = -1;
    m->fd_experts = -1;
    m->fd_etat = -1;
    struct gguf_init_params ip = {true, &m->meta};
    m->gguf = gguf_init_from_file(chemin, ip);
    if (!m->gguf) {
        dire(erreur, taille, "fichier GGUF illisible : %s", chemin);
        goto echec;
    }
    const char *arch = lire_chaine(m->gguf, "general.architecture");
    if (arch && !strcmp(arch, "qwen35")) {
        if (!lire_dimensions_qwen35(m, erreur, taille) || !lire_couches_qwen35(m, erreur, taille)) goto echec;
    } else if (arch && (!strcmp(arch, "qwen3") || !strcmp(arch, "qwen3moe"))) {
        if (!lire_dimensions_qwen3(m, arch, erreur, taille) || !lire_couches_qwen3(m, erreur, taille)) goto echec;
    } else if (arch && !strcmp(arch, "gemma4")) {
        if (!lire_dimensions_gemma4(m, erreur, taille) || !lire_couches_gemma4(m, erreur, taille)) goto echec;
    } else {
        dire(erreur, taille,
             "architecture « %s » pas encore prise en charge sur le téléphone (qwen35, qwen3, qwen3moe et gemma4 "
             "seulement)",
             arch ? arch : "?");
        goto echec;
    }
    if (!lire_tokeniseur(m, erreur, taille)) goto echec;
    m->fd = open(chemin, O_RDONLY);
    if (m->fd < 0) {
        dire(erreur, taille, "fichier introuvable : %s", chemin);
        goto echec;
    }
    const int econome = o && o->econome;
    /* experts : tout projeté, ou lus sur la flash dans un cache en mémoire si le budget est plus petit qu'eux */
    if (m->d.experts &&
        !experts_preparer(m, chemin, o && o->octets_experts > 0 ? (size_t)o->octets_experts : 0,
                          o ? o->places_zone : 0, erreur, taille))
        goto echec;
    /* poids : le fichier projeté en mémoire, les tenseurs pointent dedans */
    if (!projeter(m, m->flash, !econome && !m->flash, erreur, taille)) goto echec;
    for (int l = 0; l < m->d.couches; l++) /* échelle de sortie des couches (gemma4) : un nombre, lu une fois */
        m->c[l].echelle = m->c[l].echelle_t ? *(const float *)m->c[l].echelle_t->data : 1.0f;
    /* calcul : un groupe de fils gardé d'une passe à l'autre (les experts sur la flash font un graphe par couche) */
    m->cpu = ggml_backend_cpu_init();
    if (!m->cpu) {
        dire(erreur, taille, "calcul ggml indisponible");
        goto echec;
    }
    m->fils = o && o->fils > 0 ? o->fils : 4;
    ggml_backend_cpu_set_n_threads(m->cpu, m->fils);
    struct ggml_threadpool_params tp = ggml_threadpool_params_default(m->fils);
    m->pool = ggml_threadpool_new(&tp);
    if (m->pool) ggml_backend_cpu_set_threadpool(m->cpu, m->pool);
    m->galloc = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
    /* états */
    const dims_t *d = &m->d;
    m->capacite = o && o->contexte > 0 ? o->contexte : 4096;
    if (m->capacite > d->contexte) m->capacite = d->contexte;
    m->type_kv = econome ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
    m->max_instantanes = econome ? 1 : MAX_INSTANTANES;
    if (d->arch == ARCH_GEMMA4 && d->fenetre > 0) { /* cache circulaire s'il est plus petit que le contexte */
        m->circ = d->fenetre + (m->flash ? MORCEAU_FLASH : MORCEAU) - 1;
        if (m->circ >= m->capacite || getenv("POCHE_SANS_CIRCULAIRE")) m->circ = 0; /* variable : essais seulement */
    }
    struct ggml_init_params pe = {ggml_tensor_overhead() * (size_t)(4 * d->couches + 4), NULL, true};
    m->ctx_etat = ggml_init(pe);
    for (int l = 0; l < d->couches; l++) {
        couche_t *c = &m->c[l];
        if (c->gdn) {
            c->conv = ggml_new_tensor_2d(m->ctx_etat, GGML_TYPE_F32, d->canaux, d->noyau - 1);
            c->S = ggml_new_tensor_3d(m->ctx_etat, GGML_TYPE_F32, d->dim_v, d->dim_v, d->tetes_v);
            m->octets_etat_gdn += ggml_nbytes(c->conv) + ggml_nbytes(c->S);
        } else {
            /* têtes et dimensions de la couche (gemma4 : elles changent d'une couche à l'autre) */
            const int64_t Hkv = d->arch == ARCH_GEMMA4 ? c->hkv : d->tetes_kv;
            const int64_t D = d->arch == ARCH_GEMMA4 ? c->D : d->dim_tete, Dv = d->arch == ARCH_GEMMA4 ? c->Dv : d->dim_valeur;
            const int64_t places = c->fen && m->circ ? m->circ : m->capacite;
            c->K = ggml_new_tensor_2d(m->ctx_etat, m->type_kv, Hkv * D, places);
            c->V = ggml_new_tensor_2d(m->ctx_etat, m->type_kv, Hkv * Dv, places);
            m->octets_kv += ggml_nbytes(c->K) + ggml_nbytes(c->V);
        }
    }
    m->buf_etat = ggml_backend_alloc_ctx_tensors(m->ctx_etat, m->cpu);
    m->ids = malloc(sizeof(int32_t) * (size_t)m->capacite);
    m->logits = malloc(sizeof(float) * (size_t)d->vocab);
    if (!m->buf_etat || !m->ids || !m->logits) {
        dire(erreur, taille, "mémoire insuffisante pour l'état (contexte de %d positions)", m->capacite);
        goto echec;
    }
    ggml_backend_buffer_clear(m->buf_etat, 0);
    /* instantanés : leur taille, et un fichier temporaire pour les ranger hors de la mémoire de l'appli */
    m->octets_instantane = m->octets_etat_gdn;
    if (m->circ)
        for (int l = 0; l < d->couches; l++)
            if (m->c[l].fen) m->octets_instantane += (size_t)d->fenetre * (m->c[l].K->nb[1] + m->c[l].V->nb[1]);
    m->fd_etat = -1;
    if (m->octets_instantane) {
        const char *tmp = getenv("TMPDIR");
        char nom_etat[1024];
        snprintf(nom_etat, sizeof nom_etat, "%s/poche-etat-XXXXXX", tmp && *tmp ? tmp : "/tmp");
        m->fd_etat = mkstemp(nom_etat);
        if (m->fd_etat >= 0) unlink(nom_etat); /* effacé à la fermeture, même après un arrêt brutal */
    }
    ecrire_infos(m);
    return m;
echec:
    poche_fermer(m);
    return NULL;
}

const char *poche_infos(const poche_modele *m) { return m ? m->infos : NULL; }

const float *poche_logits(const poche_modele *m) { return m ? m->logits : NULL; }

void poche_fermer(poche_modele *m) {
    if (!m) return;
    experts_fermer(m);
    for (int i = 0; i < MAX_INSTANTANES; i++) free(m->inst[i].ids), free(m->inst[i].donnees);
    if (m->fd_etat >= 0) close(m->fd_etat);
    if (m->galloc) ggml_gallocr_free(m->galloc);
    if (m->buf_etat) ggml_backend_buffer_free(m->buf_etat);
    if (m->ctx_etat) ggml_free(m->ctx_etat);
    if (m->cpu) ggml_backend_free(m->cpu);
    if (m->pool) ggml_threadpool_free(m->pool);
    for (int i = 0; i < m->n_cartes; i++) {
        if (m->cartes[i].buf) ggml_backend_buffer_free(m->cartes[i].buf);
        munmap(m->cartes[i].adresse, m->cartes[i].taille);
    }
    free(m->cartes);
    if (m->fd >= 0) close(m->fd);
    if (m->meta) ggml_free(m->meta);
    if (m->gguf) gguf_free(m->gguf);
    free(m->jetons), free(m->lg_jetons), free(m->types), free(m->fusions), free(m->lg_fusions);
    free(m->t_vocab.t), free(m->t_fusions.t), free(m->ids), free(m->logits), free(m->infos);
    free(m);
}
