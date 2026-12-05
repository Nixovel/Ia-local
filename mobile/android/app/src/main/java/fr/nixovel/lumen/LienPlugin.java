// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
package fr.nixovel.lumen;

import android.Manifest;
import android.content.ActivityNotFoundException;
import android.content.Context;
import android.content.Intent;
import android.content.SharedPreferences;
import android.content.pm.PackageManager;
import android.content.pm.ResolveInfo;
import android.net.ConnectivityManager;
import android.net.Network;
import android.net.Uri;
import android.os.Build;
import android.provider.CalendarContract;
import android.speech.tts.TextToSpeech;
import android.speech.tts.UtteranceProgressListener;
import android.view.HapticFeedbackConstants;
import android.security.keystore.KeyGenParameterSpec;
import android.security.keystore.KeyProperties;
import android.util.Base64;

import com.getcapacitor.JSObject;
import com.getcapacitor.Plugin;
import com.getcapacitor.PluginCall;
import com.getcapacitor.PermissionState;
import com.getcapacitor.PluginMethod;
import com.getcapacitor.annotation.CapacitorPlugin;
import com.getcapacitor.annotation.Permission;
import com.getcapacitor.annotation.PermissionCallback;

import java.io.ByteArrayOutputStream;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.SocketTimeoutException;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.security.KeyStore;
import java.security.MessageDigest;
import java.security.cert.CertificateException;
import java.security.cert.X509Certificate;
import java.text.Normalizer;
import java.util.Iterator;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

import javax.crypto.Cipher;
import javax.crypto.KeyGenerator;
import javax.crypto.SecretKey;
import javax.crypto.spec.GCMParameterSpec;
import javax.net.ssl.HttpsURLConnection;
import javax.net.ssl.SSLContext;
import javax.net.ssl.TrustManager;
import javax.net.ssl.X509TrustManager;

/**
 * Module natif « Lien » de Lumen mobile (côté JavaScript : src/lien.ts), même contrat que LienPlugin.swift :
 *  - demander / annuler : requête HTTPS vers l'ordinateur ; le certificat doit avoir EXACTEMENT l'empreinte SHA-256
 *    du QR code (épinglage), sinon la connexion est refusée. Réponse remontée par lignes entières (événement « lien ») ;
 *  - secretLire / secretEcrire / secretEffacer : chiffrés par une clé AES du Keystore d'Android (jamais extractible) ;
 *  - lienDeDemarrage + événement « lienRecu » : lien lumen://jumeler?… qui a ouvert l'appli (QR code scanné) ;
 *  - parler / taire + événement « parole » : lecture à voix haute par la synthèse vocale d'Android (hors ligne) ;
 *    vibrer : retour haptique ; partager : feuille de partage du système ;
 *  - outils de l'assistant (src/outils.ts) : ouvrir (liens, itinéraires, appel composé sans être passé, SMS et e-mail
 *    rédigés), chercherAppli / lancerAppli (applis installées, par leur nom), programmerRappel / annulerRappel
 *    (Rappels.java), agenda (évènement prérempli dans l'appli d'agenda : l'utilisateur enregistre) ;
 *  - événement « reseau » : le réseau du téléphone a changé (Wi-Fi quitté pour la 4G, ou l'inverse) ; l'appli cherche
 *    aussitôt l'ordinateur sur toutes ses adresses ;
 *  - adresse .onion de l'ordinateur : la requête passe par le Tor intégré (Tor.java), épinglage compris.
 */
@CapacitorPlugin(name = "Lien", permissions = { @Permission(strings = { Manifest.permission.POST_NOTIFICATIONS }, alias = "notifications") })
public class LienPlugin extends Plugin {
    private static final String ALIAS = "lumen_secrets";
    private final ExecutorService fils = Executors.newCachedThreadPool();
    private final Map<String, Requete> requetes = new ConcurrentHashMap<>();
    private TextToSpeech voix;
    private volatile boolean voixPrete = false;
    private ConnectivityManager.NetworkCallback suiviReseau;

    @Override
    public void load() {
        suivreReseau();
        voix = new TextToSpeech(getContext(), statut -> {
            if (statut != TextToSpeech.SUCCESS) return;
            voix.setLanguage(Locale.FRANCE);
            voix.setOnUtteranceProgressListener(new UtteranceProgressListener() {
                @Override public void onStart(String id) {}
                @Override public void onDone(String id) { finParole(); }
                @Override public void onError(String id) { finParole(); }
                @Override public void onStop(String id, boolean interrompu) { finParole(); }
            });
            voixPrete = true;
        });
    }

    @Override
    protected void handleOnDestroy() {
        if (voix != null) voix.shutdown();
        Tor.arreter();
        if (suiviReseau != null) {
            try {
                ((ConnectivityManager) getContext().getSystemService(Context.CONNECTIVITY_SERVICE)).unregisterNetworkCallback(suiviReseau);
            } catch (RuntimeException ignore) { /* déjà retiré */ }
        }
        super.handleOnDestroy();
    }

    /** Réseau par défaut du téléphone : un autre (Wi-Fi ↔ 4G) ou perdu → événement « reseau ». Le premier connu au
     *  démarrage n'est pas un changement. */
    private void suivreReseau() {
        ConnectivityManager cm = (ConnectivityManager) getContext().getSystemService(Context.CONNECTIVITY_SERVICE);
        if (cm == null) return;
        suiviReseau = new ConnectivityManager.NetworkCallback() {
            // dernier réseau connu, gardé même perdu : Wi-Fi perdu puis 4G disponible, c'est bien un changement
            private Network dernier;
            @Override public void onAvailable(Network n) {
                if (dernier != null && !n.equals(dernier)) notifyListeners("reseau", new JSObject());
                dernier = n;
            }
        };
        try {
            cm.registerDefaultNetworkCallback(suiviReseau);
        } catch (RuntimeException e) {
            suiviReseau = null; // sans suivi : l'appli retrouve l'ordinateur au premier échec
        }
    }

    // ---------- voix, vibrations, partage

    private void finParole() {
        JSObject d = new JSObject();
        d.put("etat", "fin");
        notifyListeners("parole", d);
    }

    @PluginMethod
    public void parler(PluginCall call) {
        if (!voixPrete) {
            call.reject("Synthèse vocale indisponible sur ce téléphone");
            return;
        }
        voix.speak(call.getString("texte", ""), TextToSpeech.QUEUE_FLUSH, null, "lumen");
        call.resolve();
    }

    @PluginMethod
    public void taire(PluginCall call) {
        if (voix != null) voix.stop();
        finParole();
        call.resolve();
    }

    @PluginMethod
    public void vibrer(PluginCall call) {
        boolean succes = "succes".equals(call.getString("force", "leger"));
        getActivity().runOnUiThread(() -> {
            int effet = succes && Build.VERSION.SDK_INT >= 30 ? HapticFeedbackConstants.CONFIRM : HapticFeedbackConstants.KEYBOARD_TAP;
            getBridge().getWebView().performHapticFeedback(effet);
            call.resolve();
        });
    }

    @PluginMethod
    public void partager(PluginCall call) {
        Intent envoi = new Intent(Intent.ACTION_SEND);
        envoi.setType("text/plain");
        envoi.putExtra(Intent.EXTRA_TEXT, call.getString("texte", ""));
        getActivity().startActivity(Intent.createChooser(envoi, "Partager la réponse"));
        call.resolve();
    }

    // ---------- outils de l'assistant

    /** Le lien en intention Android : appel composé (pas passé), SMS et e-mail rédigés, le reste ouvert tel quel. */
    private static Intent intentionDe(String url) {
        Uri u = Uri.parse(url);
        String s = u.getScheme() == null ? "" : u.getScheme().toLowerCase(Locale.ROOT);
        if (s.isEmpty() || s.equals("javascript") || s.equals("file") || s.equals("data") || s.equals("content") || s.equals("intent")) return null;
        Intent i;
        if (s.equals("tel")) i = new Intent(Intent.ACTION_DIAL, u);
        else if (s.equals("sms")) {
            // sms:0612345678?body=… → appli de SMS, message prérempli, envoyé par l'utilisateur
            String reste = u.getSchemeSpecificPart();
            int q = reste.indexOf('?');
            String numero = q < 0 ? reste : reste.substring(0, q);
            i = new Intent(Intent.ACTION_SENDTO, Uri.parse("smsto:" + Uri.encode(numero)));
            Uri requete = Uri.parse("x://y" + (q < 0 ? "" : reste.substring(q)));
            String corps = requete.getQueryParameter("body");
            if (corps != null) i.putExtra("sms_body", corps);
        } else if (s.equals("mailto")) i = new Intent(Intent.ACTION_SENDTO, u);
        else {
            i = new Intent(Intent.ACTION_VIEW, u);
            if (s.equals("http") || s.equals("https")) i.addCategory(Intent.CATEGORY_BROWSABLE);
        }
        return i.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
    }

    private boolean lancer(Intent i) {
        if (i == null) return false;
        try {
            getContext().startActivity(i);
            return true;
        } catch (ActivityNotFoundException | SecurityException e) {
            return false;
        }
    }

    /** Nombre envoyé par JavaScript (une heure en millisecondes arrive en Long : getDouble ne la lit pas). */
    private static Double nombre(PluginCall call, String nom) {
        Object v = call.getData().opt(nom);
        return v instanceof Number ? ((Number) v).doubleValue() : null;
    }

    private void resoudreOk(PluginCall call, boolean ok) {
        JSObject r = new JSObject();
        r.put("ok", ok);
        call.resolve(r);
    }

    @PluginMethod
    public void ouvrir(PluginCall call) {
        resoudreOk(call, lancer(intentionDe(call.getString("url", ""))));
    }

    @PluginMethod
    public void peutOuvrir(PluginCall call) {
        Intent i = intentionDe(call.getString("url", ""));
        resoudreOk(call, i != null && i.resolveActivity(getContext().getPackageManager()) != null);
    }

    private static String plier(String t) {
        return Normalizer.normalize(t, Normalizer.Form.NFD).replaceAll("\\p{M}", "").toLowerCase(Locale.ROOT).trim();
    }

    /** L'appli installée (lançable) dont le paquet est donné, sinon celle dont le nom ressemble le plus à « nom ». */
    @PluginMethod
    public void chercherAppli(PluginCall call) {
        PackageManager pm = getContext().getPackageManager();
        String nom = plier(call.getString("nom", ""));
        String paquet = call.getString("paquet");
        JSObject r = new JSObject();
        if (paquet != null && pm.getLaunchIntentForPackage(paquet) != null) {
            try {
                r.put("nom", pm.getApplicationLabel(pm.getApplicationInfo(paquet, 0)).toString());
                r.put("paquet", paquet);
                call.resolve(r);
                return;
            } catch (PackageManager.NameNotFoundException ignore) {
                // désinstallée entre-temps : on cherche par le nom
            }
        }
        Intent lanceur = new Intent(Intent.ACTION_MAIN).addCategory(Intent.CATEGORY_LAUNCHER);
        ResolveInfo meilleure = null;
        int score = 0;
        for (ResolveInfo ri : pm.queryIntentActivities(lanceur, 0)) {
            if (getContext().getPackageName().equals(ri.activityInfo.packageName)) continue;
            String l = plier(ri.loadLabel(pm).toString());
            int s = l.equals(nom) ? 3 : !nom.isEmpty() && l.startsWith(nom) ? 2 : nom.length() > 2 && (l.contains(nom) || nom.contains(l)) ? 1 : 0;
            if (s > score) {
                score = s;
                meilleure = ri;
            }
        }
        if (meilleure != null) {
            r.put("nom", meilleure.loadLabel(pm).toString());
            r.put("paquet", meilleure.activityInfo.packageName);
        }
        call.resolve(r);
    }

    @PluginMethod
    public void lancerAppli(PluginCall call) {
        String cible = call.getString("cible", "");
        if (cible.contains(":")) {
            resoudreOk(call, lancer(intentionDe(cible)));
            return;
        }
        Intent i = getContext().getPackageManager().getLaunchIntentForPackage(cible);
        resoudreOk(call, i != null && lancer(i.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)));
    }

    @PluginMethod
    public void programmerRappel(PluginCall call) {
        // Android 13 et plus : autorisation des notifications demandée au premier rappel
        if (Build.VERSION.SDK_INT >= 33 && getPermissionState("notifications") != PermissionState.GRANTED) {
            requestPermissionForAlias("notifications", call, "apresPermission");
            return;
        }
        programmerMaintenant(call);
    }

    @PermissionCallback
    private void apresPermission(PluginCall call) {
        if (getPermissionState("notifications") != PermissionState.GRANTED) {
            JSObject r = new JSObject();
            r.put("ok", false);
            r.put("message", "Notifications refusées : autorisez-les dans Paramètres → Applis → Lumen → Notifications.");
            call.resolve(r);
            return;
        }
        programmerMaintenant(call);
    }

    private void programmerMaintenant(PluginCall call) {
        String id = call.getString("id", "");
        Double quand = nombre(call, "quand");
        if (id.isEmpty() || quand == null) {
            call.reject("Rappel invalide");
            return;
        }
        JSObject r = new JSObject();
        try {
            Rappels.programmer(getContext(), id, call.getString("titre", "Rappel"), call.getString("texte", ""), quand.longValue());
            r.put("ok", true);
            if (!Rappels.permises(getContext())) {
                r.put("ok", false);
                r.put("message", "Notifications désactivées pour Lumen dans les paramètres d'Android.");
            }
        } catch (Exception e) {
            r.put("ok", false);
            r.put("message", e.getMessage());
        }
        call.resolve(r);
    }

    @PluginMethod
    public void annulerRappel(PluginCall call) {
        Rappels.annuler(getContext(), call.getString("id", ""));
        call.resolve();
    }

    @PluginMethod
    public void agenda(PluginCall call) {
        Double debut = nombre(call, "debut");
        Double fin = nombre(call, "fin");
        if (debut == null || fin == null) {
            call.reject("Évènement invalide");
            return;
        }
        Intent i = new Intent(Intent.ACTION_INSERT)
            .setData(CalendarContract.Events.CONTENT_URI)
            .putExtra(CalendarContract.Events.TITLE, call.getString("titre", ""))
            .putExtra(CalendarContract.EXTRA_EVENT_BEGIN_TIME, debut.longValue())
            .putExtra(CalendarContract.EXTRA_EVENT_END_TIME, fin.longValue())
            .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
        String lieu = call.getString("lieu");
        if (lieu != null && !lieu.isEmpty()) i.putExtra(CalendarContract.Events.EVENT_LOCATION, lieu);
        JSObject r = new JSObject();
        r.put("ok", lancer(i));
        if (!r.getBool("ok")) r.put("message", "Aucune appli d'agenda sur ce téléphone.");
        call.resolve(r);
    }

    // ---------- lien de jumelage

    private static String lienLumen(Intent intent) {
        if (intent == null) return null;
        Uri u = intent.getData();
        return u != null && "lumen".equals(u.getScheme()) ? u.toString() : null;
    }

    @Override
    protected void handleOnNewIntent(Intent intent) {
        super.handleOnNewIntent(intent);
        String url = lienLumen(intent);
        if (url == null) return;
        JSObject d = new JSObject();
        d.put("url", url);
        notifyListeners("lienRecu", d, true);
    }

    @PluginMethod
    public void lienDeDemarrage(PluginCall call) {
        JSObject r = new JSObject();
        String url = lienLumen(getActivity().getIntent());
        r.put("url", url == null ? JSObject.NULL : url);
        call.resolve(r);
    }

    /** Un fichier fait par l'appli (PDF, texte) : rangé dans le cache, puis proposé pour l'ouvrir (lecteur de PDF…)
     *  ou le partager (Fichiers, Drive, messagerie, impression). */
    @PluginMethod
    public void partagerFichier(PluginCall call) {
        String nom = call.getString("nom", "document");
        String type = call.getString("type", "application/octet-stream");
        String base64 = call.getString("base64", "");
        try {
            String sur = nom.replaceAll("[\\\\/:*?\"<>|\\x00-\\x1f]", "_");
            java.io.File dossier = new java.io.File(getContext().getCacheDir(), "partage");
            dossier.mkdirs();
            java.io.File f = new java.io.File(dossier, sur);
            try (OutputStream o = new java.io.FileOutputStream(f)) { o.write(Base64.decode(base64, Base64.DEFAULT)); }
            Uri uri = androidx.core.content.FileProvider.getUriForFile(getContext(), getContext().getPackageName() + ".fileprovider", f);
            String mime = type.split(";")[0];
            Intent voir = new Intent(Intent.ACTION_VIEW).setDataAndType(uri, mime).addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
            Intent envoyer = new Intent(Intent.ACTION_SEND).setType(mime).putExtra(Intent.EXTRA_STREAM, uri).addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
            Intent choix = Intent.createChooser(envoyer, sur);
            choix.putExtra(Intent.EXTRA_INITIAL_INTENTS, new Intent[] { voir });
            choix.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
            getActivity().startActivity(choix);
            resoudreOk(call, true);
        } catch (Exception e) {
            JSObject r = new JSObject();
            r.put("ok", false);
            r.put("message", "Impossible d'ouvrir ce fichier : " + e.getMessage());
            call.resolve(r);
        }
    }

    // ---------- requêtes

    @PluginMethod
    public void demander(PluginCall call) {
        String id = call.getString("id");
        String url = call.getString("url");
        String empreinte = call.getString("empreinte");
        if (id == null || url == null || !url.startsWith("https://") || empreinte == null || empreinte.length() != 43) {
            call.reject("Requête invalide");
            return;
        }
        // corps64 : corps compressé par l'appli (gzip, en base64) ; sinon le texte
        String corps64 = call.getString("corps64");
        String texte = call.getString("corps");
        byte[] corps = corps64 != null ? Base64.decode(corps64, Base64.DEFAULT) : texte != null ? texte.getBytes(StandardCharsets.UTF_8) : null;
        Requete q = new Requete(id, url, call.getString("methode", "GET"), call.getObject("entetes", new JSObject()), corps, empreinte, Math.max(1, call.getInt("delai", 20)));
        requetes.put(id, q);
        call.resolve();
        fils.execute(q);
    }

    @PluginMethod
    public void annuler(PluginCall call) {
        Requete q = requetes.get(call.getString("id", ""));
        if (q != null) q.annuler();
        call.resolve();
    }

    private void envoyer(String id, JSObject d) {
        d.put("id", id);
        notifyListeners("lien", d);
    }

    /** SHA-256 du certificat (DER), en base64url sans remplissage : comme l'empreinte du QR code. */
    private static String empreinteDe(X509Certificate c) throws Exception {
        byte[] h = MessageDigest.getInstance("SHA-256").digest(c.getEncoded());
        return Base64.encodeToString(h, Base64.URL_SAFE | Base64.NO_WRAP | Base64.NO_PADDING);
    }

    /** N'accepte que le certificat dont l'empreinte a été lue dans le QR code. */
    private static final class Epingle implements X509TrustManager {
        final String attendue;
        boolean refuse = false;
        Epingle(String attendue) { this.attendue = attendue; }
        @Override
        public void checkClientTrusted(X509Certificate[] chaine, String type) throws CertificateException {
            throw new CertificateException("Pas de certificat client");
        }
        @Override
        public void checkServerTrusted(X509Certificate[] chaine, String type) throws CertificateException {
            try {
                if (chaine != null && chaine.length > 0 && attendue.equals(empreinteDe(chaine[0]))) return;
            } catch (Exception e) {
                // empreinte illisible : refus
            }
            refuse = true;
            throw new CertificateException("Certificat inattendu : ce n'est pas votre ordinateur");
        }
        @Override
        public X509Certificate[] getAcceptedIssuers() { return new X509Certificate[0]; }
    }

    // Une fabrique de connexions TLS et un vérificateur par certificat épinglé, gardés : le pool de connexions d'Android
    // ne réutilise une connexion (et ne reprend une session TLS) que pour la même fabrique. Avant, une fabrique neuve par
    // requête : chaque message refaisait TCP + TLS (2 à 3 allers-retours, 150 à 400 ms loin de la maison, en 4G).
    private static final Map<String, javax.net.ssl.SSLSocketFactory> FABRIQUES = new ConcurrentHashMap<>();
    private static final Map<String, javax.net.ssl.HostnameVerifier> VERIFICATEURS = new ConcurrentHashMap<>();

    private static javax.net.ssl.SSLSocketFactory fabrique(String empreinte) throws Exception {
        javax.net.ssl.SSLSocketFactory f = FABRIQUES.get(empreinte);
        if (f != null) return f;
        SSLContext tls = SSLContext.getInstance("TLS");
        tls.init(null, new TrustManager[] { new Epingle(empreinte) }, null);
        f = tls.getSocketFactory();
        FABRIQUES.put(empreinte, f);
        return f;
    }

    private static javax.net.ssl.HostnameVerifier verificateur(String empreinte) {
        // Le certificat est épinglé : le nom d'hôte (adresse IP, nom .local) n'a pas à y figurer. On revérifie quand même
        // que la session porte bien ce certificat-là.
        return VERIFICATEURS.computeIfAbsent(empreinte, (e) -> (hote, session) -> {
            try {
                return e.equals(empreinteDe((X509Certificate) session.getPeerCertificates()[0]));
            } catch (Exception x) {
                return false;
            }
        });
    }

    /** Le refus vient-il de l'épinglage (ce n'est pas l'ordinateur jumelé) ? */
    private static boolean refusEpinglage(Throwable t) {
        for (int k = 0; t != null && k < 8; k++, t = t.getCause())
            if (t instanceof CertificateException && String.valueOf(t.getMessage()).startsWith("Certificat inattendu")) return true;
        return false;
    }

    /** Connexion HTTPS vers l'ordinateur jumelé, certificat épinglé (même règle que les requêtes) : pour les longs
     *  téléchargements faits en natif (modèles reçus de l'ordinateur, MoteurPlugin.java). */
    static HttpsURLConnection connexionEpinglee(String url, String empreinte, int delai) throws Exception {
        if (url == null || !url.startsWith("https://") || empreinte == null || empreinte.length() != 43) throw new IllegalArgumentException("Adresse invalide");
        HttpsURLConnection c = (HttpsURLConnection) new URL(url).openConnection();
        c.setSSLSocketFactory(fabrique(empreinte));
        c.setHostnameVerifier(verificateur(empreinte));
        c.setConnectTimeout(Math.min(delai, 8) * 1000);
        c.setReadTimeout(delai * 1000);
        c.setUseCaches(false);
        return c;
    }

    private final class Requete implements Runnable {
        final String id, url, methode, empreinte;
        final byte[] corps;
        final JSObject entetes;
        final int delai;
        volatile boolean annulee = false;
        volatile HttpsURLConnection connexion;

        Requete(String id, String url, String methode, JSObject entetes, byte[] corps, String empreinte, int delai) {
            this.id = id; this.url = url; this.methode = methode; this.entetes = entetes; this.corps = corps; this.empreinte = empreinte; this.delai = delai;
        }

        void annuler() {
            annulee = true;
            HttpsURLConnection c = connexion;
            if (c != null) c.disconnect();
        }

        @Override
        public void run() {
            try {
                // Adresse .onion de l'ordinateur : par le Tor intégré (Tor.java), démarré au besoin ; le reste en direct
                HttpsURLConnection c = (HttpsURLConnection) (Tor.estOnion(url)
                    ? new URL(url).openConnection(Tor.proxy(getContext(), delai * 1000L, () -> annulee))
                    : new URL(url).openConnection());
                connexion = c;
                c.setSSLSocketFactory(fabrique(empreinte));
                c.setHostnameVerifier(verificateur(empreinte));
                c.setConnectTimeout(Math.min(delai, 8) * 1000);
                c.setReadTimeout(delai * 1000);
                c.setUseCaches(false);
                c.setRequestMethod(methode);
                Iterator<String> cles = entetes.keys();
                while (cles.hasNext()) {
                    String k = cles.next();
                    c.setRequestProperty(k, entetes.getString(k));
                }
                if (corps != null) {
                    c.setDoOutput(true);
                    c.setFixedLengthStreamingMode(corps.length);
                    try (OutputStream o = c.getOutputStream()) { o.write(corps); }
                }
                int statut = c.getResponseCode();
                JSObject e = new JSObject();
                e.put("type", "entetes");
                e.put("statut", statut);
                envoyer(id, e);
                InputStream in = statut >= 400 ? c.getErrorStream() : c.getInputStream();
                if (in != null) {
                    try (InputStream flux = in) {
                        ByteArrayOutputStream tampon = new ByteArrayOutputStream();
                        byte[] morceau = new byte[16 * 1024];
                        int n;
                        while ((n = flux.read(morceau)) > 0) {
                            tampon.write(morceau, 0, n);
                            byte[] tout = tampon.toByteArray();
                            int fin = -1;
                            for (int i = tout.length - 1; i >= 0; i--) if (tout[i] == '\n') { fin = i; break; }
                            if (fin < 0) continue;
                            // Lignes entières seulement : jamais un caractère UTF-8 coupé en deux
                            donnees(new String(tout, 0, fin + 1, StandardCharsets.UTF_8));
                            tampon.reset();
                            tampon.write(tout, fin + 1, tout.length - fin - 1);
                        }
                        if (tampon.size() > 0) donnees(tampon.toString("UTF-8"));
                    }
                }
                JSObject f = new JSObject();
                f.put("type", "fin");
                envoyer(id, f);
            } catch (Exception ex) {
                JSObject f = new JSObject();
                f.put("type", "erreur");
                f.put("code", annulee ? "annule" : refusEpinglage(ex) ? "empreinte" : ex instanceof SocketTimeoutException ? "delai" : "reseau");
                f.put("message", String.valueOf(ex.getMessage()));
                envoyer(id, f);
            } finally {
                HttpsURLConnection c = connexion;
                if (c != null) c.disconnect();
                requetes.remove(id);
            }
        }

        private void donnees(String texte) {
            JSObject d = new JSObject();
            d.put("type", "donnees");
            d.put("texte", texte);
            envoyer(id, d);
        }
    }

    // ---------- secrets (Keystore d'Android)

    private SecretKey cle() throws Exception {
        KeyStore ks = KeyStore.getInstance("AndroidKeyStore");
        ks.load(null);
        if (ks.containsAlias(ALIAS)) return ((KeyStore.SecretKeyEntry) ks.getEntry(ALIAS, null)).getSecretKey();
        KeyGenerator g = KeyGenerator.getInstance(KeyProperties.KEY_ALGORITHM_AES, "AndroidKeyStore");
        g.init(new KeyGenParameterSpec.Builder(ALIAS, KeyProperties.PURPOSE_ENCRYPT | KeyProperties.PURPOSE_DECRYPT)
            .setBlockModes(KeyProperties.BLOCK_MODE_GCM)
            .setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE)
            .setKeySize(256)
            .build());
        return g.generateKey();
    }

    private SharedPreferences preferences() {
        return getContext().getSharedPreferences("lumen_secrets", Context.MODE_PRIVATE);
    }

    @PluginMethod
    public void secretLire(PluginCall call) {
        JSObject r = new JSObject();
        try {
            String v = preferences().getString(call.getString("cle", ""), null);
            if (v == null) {
                r.put("valeur", JSObject.NULL);
            } else {
                String[] p = v.split(":", 2);
                Cipher c = Cipher.getInstance("AES/GCM/NoPadding");
                c.init(Cipher.DECRYPT_MODE, cle(), new GCMParameterSpec(128, Base64.decode(p[0], Base64.NO_WRAP)));
                r.put("valeur", new String(c.doFinal(Base64.decode(p[1], Base64.NO_WRAP)), StandardCharsets.UTF_8));
            }
        } catch (Exception e) {
            r.put("valeur", JSObject.NULL); // illisible (clé changée) : comme absent
        }
        call.resolve(r);
    }

    @PluginMethod
    public void secretEcrire(PluginCall call) {
        try {
            Cipher c = Cipher.getInstance("AES/GCM/NoPadding");
            c.init(Cipher.ENCRYPT_MODE, cle());
            byte[] chiffre = c.doFinal(call.getString("valeur", "").getBytes(StandardCharsets.UTF_8));
            String v = Base64.encodeToString(c.getIV(), Base64.NO_WRAP) + ":" + Base64.encodeToString(chiffre, Base64.NO_WRAP);
            preferences().edit().putString(call.getString("cle", ""), v).apply();
            call.resolve();
        } catch (Exception e) {
            call.reject("Keystore : " + e.getMessage());
        }
    }

    @PluginMethod
    public void secretEffacer(PluginCall call) {
        preferences().edit().remove(call.getString("cle", "")).apply();
        call.resolve();
    }
}
