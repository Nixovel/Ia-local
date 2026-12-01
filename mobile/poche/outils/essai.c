/* Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
 *
 * Outil d'essai du moteur de poche, sur le Mac (même code que sur le téléphone, processeur seulement) :
 *   poche-essai MODELE.gguf --ids 1,2,3 [--n 40] [--fils 4] [--econome] [--temperature 0] [--experts Mo] [--zone Z]
 *               [--suite 4,5,6]
 *       lit le prompt (identifiants), produit n jetons et écrit en JSON : identifiants, texte, vitesses ;
 *       --experts : mémoire des experts (Mo) d'un modèle à experts (lus sur la flash s'ils la dépassent), --zone : places
 *       de la zone tampon ; --suite : un second prompt (reprise d'état, instantanés), produit à la suite
 *   poche-essai MODELE.gguf --bpe FICHIER
 *       FICHIER : une ligne par morceau, « hex des octets<TAB>ids attendus séparés par des virgules » ; compare le BPE
 *   poche-essai MODELE.gguf --serveur [--experts Mo] [--econome] [--contexte N] [--fils N]
 *       le moteur derrière un banc (même rôle que le module natif de l'appli), une commande par ligne sur l'entrée :
 *         E <hex>                                    → I <ids>          BPE d'un morceau pré-découpé
 *         G <stable> <t> <top_p> <top_k> <graine> <max> <arrets> <ids>
 *                                                    → J <id> <hex>…    un par jeton produit, puis F <stats JSON>
 *       au démarrage : P <infos JSON>
 * Les identifiants de référence viennent du moteur du Mac (outils de mobile/poche/outils/reference.py).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "poche.h"

typedef struct {
    int32_t ids[8192];
    int n;
    poche_modele *m;
    int haut;  /* --logits : les 5 premiers logits de chaque pas, sur stderr */
    int vocab;
} sortie_t;

static int rappel(void *u, int32_t id) {
    sortie_t *s = u;
    if (s->haut && s->m) {
        const float *l = poche_logits(s->m);
        int meilleurs[5] = {-1, -1, -1, -1, -1};
        for (int i = 0; i < s->vocab && l; i++)
            for (int j = 0; j < 5; j++)
                if (meilleurs[j] < 0 || l[i] > l[meilleurs[j]]) {
                    for (int q = 4; q > j; q--) meilleurs[q] = meilleurs[q - 1];
                    meilleurs[j] = i;
                    break;
                }
        fprintf(stderr, "pas %d :", s->n);
        for (int j = 0; j < 5; j++) fprintf(stderr, " %d=%.4f", meilleurs[j], l[meilleurs[j]]);
        fprintf(stderr, "\n");
    }
    if (s->n < 8192) s->ids[s->n++] = id;
    return 0;
}

static int lire_ids(const char *t, int32_t *ids, int max) {
    int n = 0;
    while (*t && n < max) {
        char *fin;
        long v = strtol(t, &fin, 10);
        if (fin == t) break; /* plus de nombre (fin de ligne) */
        ids[n++] = (int32_t)v;
        t = fin;
        while (*t == ',' || *t == ' ') t++;
    }
    return n;
}

static int rappel_serveur(void *u, int32_t id) {
    char b[512];
    int k = poche_octets((poche_modele *)u, id, b, sizeof b);
    printf("J %d ", id);
    for (int i = 0; i < k; i++) printf("%02x", (unsigned char)b[i]);
    printf("\n");
    fflush(stdout);
    return 0;
}

static int serveur(poche_modele *m) {
    static char ligne[1 << 22];
    static int32_t ids[65536], arrets[64];
    char erreur[512];
    printf("P %s\n", poche_infos(m));
    fflush(stdout);
    while (fgets(ligne, sizeof ligne, stdin)) {
        if (ligne[0] == 'E' && ligne[1] == ' ') {
            char *h = ligne + 2;
            size_t n = strcspn(h, "\r\n") / 2;
            char *octets = malloc(n + 1);
            for (size_t i = 0; i < n; i++) sscanf(h + 2 * i, "%2hhx", (unsigned char *)&octets[i]);
            int k = poche_encoder(m, octets, n, ids, 65536);
            free(octets);
            printf("I ");
            for (int i = 0; i < k; i++) printf("%s%d", i ? "," : "", ids[i]);
            printf("\n");
        } else if (ligne[0] == 'G' && ligne[1] == ' ') {
            poche_echantillonnage e = {0};
            int stable = 0, lu = 0;
            unsigned long long graine = 0;
            if (sscanf(ligne + 2, "%d %f %f %d %llu %d %n", &stable, &e.temperature, &e.top_p, &e.top_k, &graine,
                       &e.max_jetons, &lu) < 6) {
                printf("F {\"erreur\":\"commande G illisible\"}\n");
                fflush(stdout);
                continue;
            }
            e.graine = graine;
            char *reste = ligne + 2 + lu, *espace = strchr(reste, ' ');
            if (!espace) continue;
            *espace = 0;
            int na = lire_ids(reste, arrets, 64), n = lire_ids(espace + 1, ids, 65536);
            poche_stats st;
            int r = poche_generer(m, ids, n, stable, arrets, na, &e, rappel_serveur, m, &st, erreur, sizeof erreur);
            if (r < 0) printf("F {\"erreur\":\"%s\"}\n", erreur);
            else
                printf("F {\"produits\":%d,\"jetons_prompt\":%d,\"jetons_repris\":%d,\"s_prompt\":%.4f,"
                       "\"s_production\":%.4f,\"experts_lus\":%lld,\"experts_trouves\":%lld,\"octets_lus\":%lld,"
                       "\"s_lecture\":%.4f}\n",
                       r, st.jetons_prompt, st.jetons_repris, st.s_prompt, st.s_production, (long long)st.experts_lus,
                       (long long)st.experts_trouves, (long long)st.octets_lus, st.s_lecture);
        }
        fflush(stdout);
    }
    return 0;
}

static int essai_bpe(poche_modele *m, const char *fichier) {
    FILE *f = fopen(fichier, "r");
    if (!f) return fprintf(stderr, "fichier %s introuvable\n", fichier), 1;
    static char ligne[1 << 20];
    int total = 0, faux = 0;
    while (fgets(ligne, sizeof ligne, f)) {
        char *tab = strchr(ligne, '\t');
        if (!tab) continue;
        *tab = 0;
        size_t n = strlen(ligne) / 2;
        char *octets = malloc(n + 1);
        for (size_t i = 0; i < n; i++) sscanf(ligne + 2 * i, "%2hhx", (unsigned char *)&octets[i]);
        int32_t attendus[4096], obtenus[4096];
        int na = lire_ids(tab + 1, attendus, 4096);
        int no = poche_encoder(m, octets, n, obtenus, 4096);
        total++;
        if (no != na || memcmp(attendus, obtenus, sizeof(int32_t) * (size_t)na)) {
            if (faux++ < 5) {
                fprintf(stderr, "écart sur « %.*s » : attendu", (int)n, octets);
                for (int i = 0; i < na; i++) fprintf(stderr, " %d", attendus[i]);
                fprintf(stderr, ", obtenu");
                for (int i = 0; i < no; i++) fprintf(stderr, " %d", obtenus[i]);
                fprintf(stderr, "\n");
            }
        }
        free(octets);
    }
    fclose(f);
    printf("{\"bpe\":{\"morceaux\":%d,\"ecarts\":%d}}\n", total, faux);
    return faux != 0;
}

int main(int argc, char **argv) {
    if (argc < 3) return fprintf(stderr, "usage : poche-essai MODELE.gguf --ids 1,2,3 | --bpe FICHIER\n"), 2;
    poche_options o = {0, 4, 0, 0, 0};
    poche_echantillonnage e = {0, 0.95f, 20, 0, 7, 40};
    const char *ids_txt = NULL, *bpe = NULL, *suite_txt = NULL;
    int haut = 0, en_serveur = 0;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--ids") && i + 1 < argc) ids_txt = argv[++i];
        else if (!strcmp(argv[i], "--bpe") && i + 1 < argc) bpe = argv[++i];
        else if (!strcmp(argv[i], "--n") && i + 1 < argc) e.max_jetons = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--fils") && i + 1 < argc) o.fils = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--contexte") && i + 1 < argc) o.contexte = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--temperature") && i + 1 < argc) e.temperature = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--econome")) o.econome = 1;
        else if (!strcmp(argv[i], "--experts") && i + 1 < argc) o.octets_experts = (int64_t)atoll(argv[++i]) << 20;
        else if (!strcmp(argv[i], "--zone") && i + 1 < argc) o.places_zone = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--suite") && i + 1 < argc) suite_txt = argv[++i];
        else if (!strcmp(argv[i], "--logits")) haut = 1;
        else if (!strcmp(argv[i], "--serveur")) en_serveur = 1;
    }
    char erreur[512] = "";
    poche_modele *m = poche_ouvrir(argv[1], &o, erreur, sizeof erreur);
    if (!m) return fprintf(stderr, "ouverture impossible : %s\n", erreur), 1;
    if (en_serveur) {
        int r = serveur(m);
        poche_fermer(m);
        return r;
    }
    fprintf(stderr, "%s\n", poche_infos(m));
    if (bpe) {
        int r = essai_bpe(m, bpe);
        poche_fermer(m);
        return r;
    }
    static int32_t ids[65536];
    int n = ids_txt ? lire_ids(ids_txt, ids, 65536) : 0;
    if (!n) return fprintf(stderr, "aucun identifiant\n"), 2;
    static sortie_t s;
    s.m = m, s.haut = haut;
    const char *v = strstr(poche_infos(m), "\"vocabulaire\":");
    s.vocab = v ? atoi(v + 14) : 0;
    poche_stats st;
    int32_t arrets[] = {-1};
    for (int tour = 0; tour < (suite_txt ? 2 : 1); tour++) {
        if (tour) {
            n = lire_ids(suite_txt, ids, 65536);
            s.n = 0;
        }
        int r = poche_generer(m, ids, n, 0, arrets, 0, &e, rappel, &s, &st, erreur, sizeof erreur);
        if (r < 0) return fprintf(stderr, "erreur : %s\n", erreur), 1;
        printf("{\"ids\":[");
        for (int i = 0; i < s.n; i++) printf("%s%d", i ? "," : "", s.ids[i]);
        printf("],\"texte\":\"");
        for (int i = 0; i < s.n; i++) {
            char b[256];
            int k = poche_octets(m, s.ids[i], b, sizeof b);
            for (int j = 0; j < k; j++) {
                unsigned char c = (unsigned char)b[j];
                if (c == '"' || c == '\\') printf("\\%c", c);
                else if (c == '\n') printf("\\n");
                else if (c < 0x20) printf("\\u%04x", c);
                else putchar(c);
            }
        }
        printf("\",\"prompt\":%d,\"repris\":%d,\"prompt_s\":%.3f,\"produits\":%d,\"production_s\":%.3f,"
               "\"jetons_par_s\":%.1f,\"experts_lus\":%lld,\"experts_trouves\":%lld,\"mo_lus\":%.0f,"
               "\"lecture_s\":%.3f}\n",
               st.jetons_prompt, st.jetons_repris, st.s_prompt, st.jetons_produits, st.s_production,
               st.s_production > 0 ? st.jetons_produits / st.s_production : 0.0, (long long)st.experts_lus,
               (long long)st.experts_trouves, st.octets_lus / 1048576.0, st.s_lecture);
        fflush(stdout);
    }
    poche_fermer(m);
    return 0;
}
