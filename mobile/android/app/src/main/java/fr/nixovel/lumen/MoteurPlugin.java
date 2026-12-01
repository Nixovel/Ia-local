// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
package fr.nixovel.lumen;

import android.app.ActivityManager;
import android.content.Context;
import android.content.Intent;
import android.database.Cursor;
import android.net.Uri;
import android.provider.OpenableColumns;
import android.system.Os;
import android.system.OsConstants;

import androidx.activity.result.ActivityResult;

import com.getcapacitor.JSArray;
import com.getcapacitor.JSObject;
import com.getcapacitor.Plugin;
import com.getcapacitor.PluginCall;
import com.getcapacitor.PluginMethod;
import com.getcapacitor.annotation.ActivityCallback;
import com.getcapacitor.annotation.CapacitorPlugin;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

import javax.net.ssl.HttpsURLConnection;

/**
 * Module natif « Moteur » de Lumen mobile sur Android (côté JavaScript : src/poche/moteur.ts), même contrat que
 * MoteurPlugin.swift sur l'iPhone : le moteur de poche (Poche.java → mobile/poche) dans le téléphone, sans réseau.
 *  - modeles : les fichiers GGUF du dossier des modèles de l'appli (mémoire interne : on y met un modèle par
 *    « importer » ou « recevoir », ci-dessous) ;
 *  - charger / decharger : un modèle à la fois ; experts : mémoire donnée aux experts d'un modèle à experts ;
 *  - encoder, generer (évènement « jeton » {id, texte}, texte UTF-8 complet seulement), arreter, memoire ;
 *  - importer : choisir un fichier GGUF du téléphone (Téléchargements, carte SD…), copié dans le dossier des modèles ;
 *    recevoir : télécharger un modèle de l'ordinateur jumelé (HTTPS, certificat épinglé, reprise après coupure,
 *    SHA-256 vérifié) ; annulerCopie ; évènement « copie » {nom, octets, total} pendant l'un ou l'autre ;
 *    supprimer : retirer un modèle du téléphone.
 * Le calcul passe sur un fil à part, les copies sur un autre : l'interface ne se fige jamais.
 */
@CapacitorPlugin(name = "Moteur")
public class MoteurPlugin extends Plugin {
    private final ExecutorService calcul = Executors.newSingleThreadExecutor();
    private final ExecutorService copies = Executors.newSingleThreadExecutor();
    private volatile long modele = 0;
    private volatile String chemin = null;
    private volatile boolean copieAnnulee = false;

    /** Dossier des modèles : la mémoire interne de l'appli (ext4). Pas Android/data : ce stockage passe par FUSE, et
     *  un modèle lu en mmap à travers FUSE est des dizaines de fois plus lent. */
    static File dossier(Context c) {
        File d = new File(c.getFilesDir(), "modeles");
        if (!d.isDirectory()) d.mkdirs();
        return d;
    }

    private static String texte(byte[] b) {
        return b == null ? "" : new String(b, StandardCharsets.UTF_8);
    }

    private static String raison(byte[][] erreur, String sinon) {
        return erreur[0] != null && erreur[0].length > 0 ? texte(erreur[0]) : sinon;
    }

    /** Mémoire de l'appli (résidente) et du téléphone (disponible, totale), en octets */
    private JSObject memoire() {
        ActivityManager am = (ActivityManager) getContext().getSystemService(Context.ACTIVITY_SERVICE);
        ActivityManager.MemoryInfo mi = new ActivityManager.MemoryInfo();
        am.getMemoryInfo(mi);
        double occupee = 0;
        try {
            String[] statm = new String(Files.readAllBytes(new File("/proc/self/statm").toPath()), StandardCharsets.US_ASCII).trim().split("\\s+");
            occupee = Double.parseDouble(statm[1]) * Os.sysconf(OsConstants._SC_PAGESIZE);
        } catch (Exception e) {
            // illisible : 0
        }
        JSObject o = new JSObject();
        o.put("occupee", occupee);
        o.put("disponible", (double) mi.availMem);
        o.put("totale", (double) mi.totalMem);
        return o;
    }

    @PluginMethod
    public void memoire(PluginCall call) {
        call.resolve(memoire());
    }

    @PluginMethod
    public void modeles(PluginCall call) {
        File d = dossier(getContext());
        File[] fichiers = d.listFiles((x) -> x.isFile() && x.getName().toLowerCase(Locale.ROOT).endsWith(".gguf"));
        if (fichiers == null) fichiers = new File[0];
        Arrays.sort(fichiers, (a, b) -> a.getName().compareToIgnoreCase(b.getName()));
        JSArray liste = new JSArray();
        for (File f : fichiers) {
            JSObject m = new JSObject();
            m.put("nom", f.getName().replaceAll("(?i)\\.gguf$", ""));
            m.put("chemin", f.getAbsolutePath());
            m.put("octets", (double) f.length());
            liste.put(m);
        }
        JSObject r = memoire();
        r.put("modeles", liste);
        r.put("dossier", d.getAbsolutePath());
        r.put("charge", chemin);
        r.put("libre", (double) d.getUsableSpace());
        call.resolve(r);
    }

    @PluginMethod
    public void charger(PluginCall call) {
        String voulu = call.getString("chemin");
        File d = dossier(getContext());
        File f = voulu == null ? null : new File(voulu);
        try {
            if (f == null || !f.getCanonicalPath().startsWith(d.getCanonicalPath() + File.separator) || !f.isFile()) {
                call.reject("Modèle introuvable dans le dossier des modèles du téléphone");
                return;
            }
        } catch (Exception e) {
            call.reject("Modèle introuvable dans le dossier des modèles du téléphone");
            return;
        }
        int contexte = call.getInt("contexte", 4096);
        boolean econome = Boolean.TRUE.equals(call.getBoolean("econome", false));
        // jamais plus de fils que de cœurs (les fils de ggml attendent en tournant : à 2 sur 1 cœur, tout s'effondre) ;
        // sur 8 cœurs, 6 (les 2 autres pour l'interface et le système)
        int coeurs = Runtime.getRuntime().availableProcessors();
        int fils = call.getInt("fils", Math.max(1, Math.min(6, coeurs > 4 ? coeurs - 2 : coeurs)));
        long experts = (long) Math.max(0, call.getDouble("experts", 0.0));
        calcul.execute(() -> {
            if (modele != 0) {
                Poche.fermer(modele);
                modele = 0;
                chemin = null;
            }
            byte[][] erreur = new byte[1][];
            long debut = System.nanoTime();
            long m = Poche.ouvrir(f.getAbsolutePath(), contexte, fils, econome, experts, erreur);
            if (m == 0) {
                call.reject(raison(erreur, "Ouverture du modèle impossible"));
                return;
            }
            modele = m;
            chemin = f.getAbsolutePath();
            JSObject r;
            try {
                r = new JSObject(texte(Poche.infos(m)));
            } catch (Exception e) {
                r = new JSObject();
            }
            r.put("chargement_s", (System.nanoTime() - debut) / 1e9);
            r.put("memoire", memoire());
            call.resolve(r);
        });
    }

    @PluginMethod
    public void decharger(PluginCall call) {
        calcul.execute(() -> {
            if (modele != 0) Poche.fermer(modele);
            modele = 0;
            chemin = null;
            call.resolve();
        });
    }

    @PluginMethod
    public void encoder(PluginCall call) {
        JSArray morceaux = call.getArray("morceaux", new JSArray());
        calcul.execute(() -> {
            long m = modele;
            if (m == 0) {
                call.reject("Aucun modèle chargé");
                return;
            }
            List<Integer> ids = new ArrayList<>();
            try {
                for (int i = 0; i < morceaux.length(); i++) {
                    Object x = morceaux.get(i);
                    if (x instanceof String) {
                        int[] k = Poche.encoder(m, ((String) x).getBytes(StandardCharsets.UTF_8));
                        if (k == null) {
                            call.reject("Morceau trop long pour le tokeniseur");
                            return;
                        }
                        for (int v : k) ids.add(v);
                    } else if (x instanceof Number) {
                        ids.add(((Number) x).intValue());
                    }
                }
            } catch (Exception e) {
                call.reject("Morceaux illisibles");
                return;
            }
            JSObject r = new JSObject();
            r.put("ids", new JSArray(ids));
            call.resolve(r);
        });
    }

    private static int[] entiers(JSArray a) {
        if (a == null) return new int[0];
        int[] v = new int[a.length()];
        for (int i = 0; i < v.length; i++) v[i] = a.optInt(i);
        return v;
    }

    /** Octets reçus du moteur, envoyés à l'interface par caractères UTF-8 entiers (un caractère peut être coupé entre
     *  deux jetons : sa fin attend le jeton suivant). */
    private final class Flux implements Poche.Rappel {
        final long m;
        final ByteArrayOutputStream attente = new ByteArrayOutputStream();

        Flux(long m) {
            this.m = m;
        }

        @Override
        public boolean jeton(int id) {
            byte[] b = Poche.octets(m, id);
            if (b != null) attente.write(b, 0, b.length);
            byte[] tout = attente.toByteArray();
            int complet = tout.length;
            int i = tout.length - 1;
            int suite = 0;
            while (i >= 0 && suite < 3 && (tout[i] & 0xC0) == 0x80) {
                i--;
                suite++;
            }
            if (i >= 0) {
                int o = tout[i] & 0xFF;
                int attendu = o >= 0xF0 ? 4 : o >= 0xE0 ? 3 : o >= 0xC0 ? 2 : 1;
                if (attendu > 1 && tout.length - i < attendu) complet = i;
            }
            String t = new String(tout, 0, complet, StandardCharsets.UTF_8);
            attente.reset();
            attente.write(tout, complet, tout.length - complet);
            JSObject e = new JSObject();
            e.put("id", id);
            e.put("texte", t);
            notifyListeners("jeton", e);
            return false;
        }
    }

    @PluginMethod
    public void generer(PluginCall call) {
        int[] ids = entiers(call.getArray("ids"));
        int[] arrets = entiers(call.getArray("arrets"));
        int stable = call.getInt("stable", 0);
        float temperature = call.getFloat("temperature", 0.7f);
        float topP = call.getFloat("top_p", 0.8f);
        int topK = call.getInt("top_k", 20);
        float minP = call.getFloat("min_p", 0f);
        long graine = call.getData().optLong("graine", 0);
        int max = call.getInt("max", 1024);
        calcul.execute(() -> {
            long m = modele;
            if (m == 0) {
                call.reject("Aucun modèle chargé");
                return;
            }
            byte[][] erreur = new byte[1][];
            double[] s = Poche.generer(m, ids, stable, arrets, temperature, topP, topK, minP, graine, max, new Flux(m), erreur);
            if (s == null) {
                call.reject(raison(erreur, "Échec de la production"));
                return;
            }
            JSObject r = new JSObject();
            r.put("produits", (int) s[0]);
            r.put("jetons_prompt", (int) s[1]);
            r.put("jetons_repris", (int) s[2]);
            r.put("s_prompt", s[3]);
            r.put("s_production", s[4]);
            r.put("experts_lus", (long) s[5]);
            r.put("experts_trouves", (long) s[6]);
            r.put("octets_lus", s[7]);
            r.put("s_lecture", s[8]);
            r.put("memoire", memoire());
            call.resolve(r);
        });
    }

    @PluginMethod
    public void arreter(PluginCall call) {
        long m = modele;
        if (m != 0) Poche.arreter(m);
        call.resolve();
    }

    // ---------- mettre un modèle dans le téléphone

    /** Nom de fichier sûr (pas de chemin), qui finit par .gguf */
    private static String nomSur(String nom) {
        String n = nom == null ? "" : nom.replaceAll("[\\\\/:*?\"<>|\\x00-\\x1f]", "_").trim();
        if (n.startsWith(".")) n = "_" + n.substring(1);
        return n.toLowerCase(Locale.ROOT).endsWith(".gguf") && n.length() > 5 ? n : "";
    }

    private void progression(String nom, long octets, long total) {
        JSObject e = new JSObject();
        e.put("nom", nom);
        e.put("octets", (double) octets);
        e.put("total", (double) total);
        notifyListeners("copie", e);
    }

    private static String hex(byte[] b) {
        StringBuilder s = new StringBuilder();
        for (byte x : b) s.append(String.format(Locale.ROOT, "%02x", x));
        return s.toString();
    }

    @PluginMethod
    public void annulerCopie(PluginCall call) {
        copieAnnulee = true;
        call.resolve();
    }

    /** Choisir un fichier GGUF dans le téléphone (sélecteur de fichiers d'Android) ; il est copié dans le dossier des
     *  modèles. Rend {nom, chemin, octets}, ou {annule: true}. */
    @PluginMethod
    public void importer(PluginCall call) {
        Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        i.addCategory(Intent.CATEGORY_OPENABLE);
        i.setType("*/*");
        startActivityForResult(call, i, "apresChoix");
    }

    @ActivityCallback
    private void apresChoix(PluginCall call, ActivityResult resultat) {
        if (call == null) return;
        Uri uri = resultat.getData() != null ? resultat.getData().getData() : null;
        if (uri == null) {
            JSObject r = new JSObject();
            r.put("annule", true);
            call.resolve(r);
            return;
        }
        String nom = "";
        long total = -1;
        try (Cursor c = getContext().getContentResolver().query(uri, null, null, null, null)) {
            if (c != null && c.moveToFirst()) {
                int in = c.getColumnIndex(OpenableColumns.DISPLAY_NAME);
                int it = c.getColumnIndex(OpenableColumns.SIZE);
                if (in >= 0) nom = c.getString(in);
                if (it >= 0 && !c.isNull(it)) total = c.getLong(it);
            }
        } catch (Exception e) {
            // nom inconnu : refusé plus bas
        }
        String sur = nomSur(nom);
        if (sur.isEmpty()) {
            call.reject("Choisissez un fichier de modèle GGUF (son nom finit par .gguf).");
            return;
        }
        File d = dossier(getContext());
        if (total > 0 && d.getUsableSpace() < total + (200L << 20)) {
            call.reject("Pas assez de place dans le téléphone pour ce modèle.");
            return;
        }
        final long attendu = total;
        copieAnnulee = false;
        copies.execute(() -> {
            File part = new File(d, sur + ".part");
            File fin = new File(d, sur);
            long n = 0;
            long dernier = 0;
            try (InputStream in = getContext().getContentResolver().openInputStream(uri); OutputStream out = new FileOutputStream(part)) {
                if (in == null) throw new IllegalStateException("Fichier illisible");
                byte[] tampon = new byte[1 << 20];
                int k;
                while ((k = in.read(tampon)) > 0) {
                    if (copieAnnulee) throw new InterruptedException("annule");
                    out.write(tampon, 0, k);
                    n += k;
                    long t = System.currentTimeMillis();
                    if (t - dernier > 250) {
                        dernier = t;
                        progression(sur, n, attendu);
                    }
                }
            } catch (Exception e) {
                part.delete();
                boolean annule = e instanceof InterruptedException;
                call.reject(annule ? "Copie annulée." : "Copie impossible : " + e.getMessage(), annule ? "annule" : "copie");
                return;
            }
            if (fin.exists()) fin.delete();
            if (!part.renameTo(fin)) {
                part.delete();
                call.reject("Copie impossible : le fichier n'a pas pu être rangé.");
                return;
            }
            progression(sur, n, n);
            JSObject r = new JSObject();
            r.put("nom", sur.replaceAll("(?i)\\.gguf$", ""));
            r.put("chemin", fin.getAbsolutePath());
            r.put("octets", (double) n);
            call.resolve(r);
        });
    }

    /** Télécharger un modèle : de l'ordinateur jumelé {url, empreinte (certificat épinglé), jeton}, ou du catalogue de
     *  l'appli {url sur huggingface.co, sans empreinte} ; nom (fichier .gguf), octets (taille attendue), sha256.
     *  Reprend un téléchargement coupé (« .part ») ; l'écran reste allumé pendant le téléchargement. */
    @PluginMethod
    public void recevoir(PluginCall call) {
        String url = call.getString("url");
        String empreinte = call.getString("empreinte");
        String jeton = call.getString("jeton");
        String sur = nomSur(call.getString("nom"));
        long total = (long) Math.max(0, call.getDouble("octets", 0.0));
        String sha = call.getString("sha256", "");
        boolean catalogue = empreinte == null && url != null && url.startsWith("https://huggingface.co/");
        if (url == null || sur.isEmpty() || (!catalogue && (empreinte == null || jeton == null))) {
            call.reject("Demande de téléchargement invalide");
            return;
        }
        File d = dossier(getContext());
        File part = new File(d, sur + ".part");
        File fin = new File(d, sur);
        long deja = part.isFile() ? part.length() : 0;
        if (total > 0 && d.getUsableSpace() < total - deja + (200L << 20)) {
            call.reject("Pas assez de place dans le téléphone pour ce modèle.");
            return;
        }
        copieAnnulee = false;
        ecranAllume(true);
        copies.execute(() -> {
            HttpsURLConnection c = null;
            long n = deja;
            try {
                MessageDigest h = MessageDigest.getInstance("SHA-256");
                // reprise : le début déjà reçu entre dans l'empreinte
                if (n > 0) {
                    try (InputStream in = new FileInputStream(part)) {
                        byte[] t = new byte[1 << 20];
                        int k;
                        while ((k = in.read(t)) > 0) h.update(t, 0, k);
                    }
                }
                if (catalogue) {
                    c = (HttpsURLConnection) new java.net.URL(url).openConnection();
                    c.setConnectTimeout(15_000);
                    c.setReadTimeout(60_000);
                    c.setInstanceFollowRedirects(true);
                } else {
                    c = LienPlugin.connexionEpinglee(url, empreinte, 60);
                    c.setRequestProperty("Authorization", "Bearer " + jeton);
                }
                if (n > 0) c.setRequestProperty("Range", "bytes=" + n + "-");
                int statut = c.getResponseCode();
                if (statut == 200 && n > 0) {
                    // l'ordinateur renvoie tout : on repart de zéro
                    n = 0;
                    h.reset();
                } else if (statut != 200 && statut != 206) {
                    throw new IllegalStateException(catalogue ? "erreur " + statut + " de Hugging Face (connexion Internet ?)." : statut == 401 ? "ce téléphone n'est plus autorisé par l'ordinateur." : statut == 404 ? "modèle introuvable sur l'ordinateur." : "erreur " + statut + " de l'ordinateur.");
                }
                long dernier = 0;
                try (InputStream in = c.getInputStream(); OutputStream out = new FileOutputStream(part, n > 0)) {
                    byte[] tampon = new byte[1 << 20];
                    int k;
                    while ((k = in.read(tampon)) > 0) {
                        if (copieAnnulee) throw new InterruptedException("annule");
                        out.write(tampon, 0, k);
                        h.update(tampon, 0, k);
                        n += k;
                        long t = System.currentTimeMillis();
                        if (t - dernier > 250) {
                            dernier = t;
                            progression(sur, n, total);
                        }
                    }
                }
                if (total > 0 && n != total) throw new IllegalStateException("transfert incomplet : relancez-le, il reprendra où il s'est arrêté.");
                if (!sha.isEmpty() && !sha.equalsIgnoreCase(hex(h.digest()))) {
                    part.delete();
                    throw new IllegalStateException("fichier abîmé pendant le transfert (empreinte SHA-256 différente) : relancez-le.");
                }
                if (fin.exists()) fin.delete();
                if (!part.renameTo(fin)) throw new IllegalStateException("le fichier n'a pas pu être rangé.");
                progression(sur, n, n);
                JSObject r = new JSObject();
                r.put("nom", sur.replaceAll("(?i)\\.gguf$", ""));
                r.put("chemin", fin.getAbsolutePath());
                r.put("octets", (double) n);
                call.resolve(r);
            } catch (InterruptedException e) {
                call.reject("Téléchargement mis en pause : relancez-le pour reprendre.", "annule");
            } catch (Exception e) {
                call.reject("Téléchargement impossible : " + e.getMessage(), "reseau");
            } finally {
                if (c != null) c.disconnect();
                ecranAllume(false);
            }
        });
    }

    private void ecranAllume(boolean oui) {
        if (getActivity() == null) return;
        getActivity().runOnUiThread(() -> {
            if (oui) getActivity().getWindow().addFlags(android.view.WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
            else getActivity().getWindow().clearFlags(android.view.WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        });
    }

    /** Retire un modèle du téléphone (fichier du dossier des modèles seulement ; pas celui qui est chargé). */
    @PluginMethod
    public void supprimer(PluginCall call) {
        String voulu = call.getString("chemin");
        File d = dossier(getContext());
        try {
            File f = new File(voulu == null ? "" : voulu);
            if (!f.getCanonicalPath().startsWith(d.getCanonicalPath() + File.separator) || !f.isFile()) {
                call.reject("Modèle introuvable");
                return;
            }
            if (f.getAbsolutePath().equals(chemin)) {
                call.reject("Ce modèle est chargé : choisissez-en un autre avant de le retirer.");
                return;
            }
            if (!f.delete()) {
                call.reject("Impossible de retirer ce fichier");
                return;
            }
            call.resolve();
        } catch (Exception e) {
            call.reject("Modèle introuvable");
        }
    }
}
