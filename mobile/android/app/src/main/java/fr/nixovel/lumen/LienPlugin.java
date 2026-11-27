// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
package fr.nixovel.lumen;

import android.content.Context;
import android.content.Intent;
import android.content.SharedPreferences;
import android.net.Uri;
import android.os.Build;
import android.speech.tts.TextToSpeech;
import android.speech.tts.UtteranceProgressListener;
import android.view.HapticFeedbackConstants;
import android.security.keystore.KeyGenParameterSpec;
import android.security.keystore.KeyProperties;
import android.util.Base64;

import com.getcapacitor.JSObject;
import com.getcapacitor.Plugin;
import com.getcapacitor.PluginCall;
import com.getcapacitor.PluginMethod;
import com.getcapacitor.annotation.CapacitorPlugin;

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
 *    vibrer : retour haptique ; partager : feuille de partage du système.
 */
@CapacitorPlugin(name = "Lien")
public class LienPlugin extends Plugin {
    private static final String ALIAS = "lumen_secrets";
    private final ExecutorService fils = Executors.newCachedThreadPool();
    private final Map<String, Requete> requetes = new ConcurrentHashMap<>();
    private TextToSpeech voix;
    private volatile boolean voixPrete = false;

    @Override
    public void load() {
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
        super.handleOnDestroy();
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
        Requete q = new Requete(id, url, call.getString("methode", "GET"), call.getObject("entetes", new JSObject()), call.getString("corps"), empreinte, Math.max(1, call.getInt("delai", 20)));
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

    private final class Requete implements Runnable {
        final String id, url, methode, corps, empreinte;
        final JSObject entetes;
        final int delai;
        volatile boolean annulee = false;
        volatile HttpsURLConnection connexion;

        Requete(String id, String url, String methode, JSObject entetes, String corps, String empreinte, int delai) {
            this.id = id; this.url = url; this.methode = methode; this.entetes = entetes; this.corps = corps; this.empreinte = empreinte; this.delai = delai;
        }

        void annuler() {
            annulee = true;
            HttpsURLConnection c = connexion;
            if (c != null) c.disconnect();
        }

        @Override
        public void run() {
            Epingle epingle = new Epingle(empreinte);
            try {
                SSLContext tls = SSLContext.getInstance("TLS");
                tls.init(null, new TrustManager[] { epingle }, null);
                HttpsURLConnection c = (HttpsURLConnection) new URL(url).openConnection();
                connexion = c;
                c.setSSLSocketFactory(tls.getSocketFactory());
                // Le certificat est épinglé : le nom d'hôte (adresse IP, nom .local) n'a pas à y figurer. On revérifie
                // quand même que la session porte bien ce certificat-là.
                c.setHostnameVerifier((hote, session) -> {
                    try {
                        return empreinte.equals(empreinteDe((X509Certificate) session.getPeerCertificates()[0]));
                    } catch (Exception e) {
                        return false;
                    }
                });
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
                    byte[] b = corps.getBytes(StandardCharsets.UTF_8);
                    c.setDoOutput(true);
                    c.setFixedLengthStreamingMode(b.length);
                    try (OutputStream o = c.getOutputStream()) { o.write(b); }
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
                f.put("code", annulee ? "annule" : epingle.refuse ? "empreinte" : ex instanceof SocketTimeoutException ? "delai" : "reseau");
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
