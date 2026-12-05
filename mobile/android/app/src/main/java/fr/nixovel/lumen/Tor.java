// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
package fr.nixovel.lumen;

import android.content.ComponentName;
import android.content.Context;
import android.content.Intent;
import android.content.ServiceConnection;
import android.os.IBinder;

import java.io.IOException;
import java.lang.reflect.Method;
import java.net.InetSocketAddress;
import java.net.Proxy;
import java.net.SocketTimeoutException;
import java.net.URL;
import java.util.Locale;
import java.util.function.BooleanSupplier;

/**
 * Tor intégré à l'appli (bibliothèque tor-android du Guardian Project) : joindre l'ordinateur par son adresse .onion
 * loin de la maison, sans rien ouvrir dans la box et sans autre appli. Démarré à la première requête vers une adresse
 * .onion (lié au service TorService), il ouvre un tunnel HTTP (CONNECT) sur 127.0.0.1 : les requêtes .onion passent par
 * lui, le nom .onion est résolu par Tor (jamais par le DNS du téléphone) et le certificat de l'ordinateur reste épinglé
 * de bout en bout (LienPlugin). Les autres adresses (Wi-Fi, Internet en direct) ne passent jamais par Tor. Il s'arrête
 * avec l'appli (arreter, depuis LienPlugin.handleOnDestroy).
 *
 * TorService est atteint par son nom (réflexion) : les versions récentes de tor-android sont compilées pour Java 24,
 * que le javac du projet (Java 21, imposé par le plugin Android : jlink de Java 24 et plus refuse la bibliothèque
 * système d'Android) ne sait pas lire. D8 les convertit sans peine ; seul notre code ne doit pas les référencer.
 */
final class Tor {
    private static final String SERVICE = "org.torproject.jni.TorService";
    private static final Object VERROU = new Object();
    private static volatile Object service;
    private static volatile Method portTunnel, controle, info;
    private static ServiceConnection liaison;
    private static Context contexte;

    private Tor() {}

    /** L'adresse de la requête est-elle un service .onion ? */
    static boolean estOnion(String url) {
        try {
            String hote = new URL(url).getHost();
            return hote != null && hote.toLowerCase(Locale.ROOT).endsWith(".onion");
        } catch (Exception e) {
            return false;
        }
    }

    private static void lier(Context ctx) {
        synchronized (VERROU) {
            if (liaison != null) return;
            contexte = ctx.getApplicationContext();
            liaison = new ServiceConnection() {
                @Override public void onServiceConnected(ComponentName nom, IBinder lien) {
                    try {
                        // TorService.LocalBinder.getService()
                        Object s = lien.getClass().getMethod("getService").invoke(lien);
                        Class<?> c = s.getClass();
                        portTunnel = c.getMethod("getHttpTunnelPort");
                        controle = c.getMethod("getTorControlConnection");
                        info = c.getMethod("getInfo", String.class);
                        service = s;
                    } catch (ReflectiveOperationException | RuntimeException e) {
                        service = null;
                    }
                }
                @Override public void onServiceDisconnected(ComponentName nom) {
                    service = null;
                }
            };
            if (!contexte.bindService(new Intent().setClassName(contexte, SERVICE), liaison, Context.BIND_AUTO_CREATE)) {
                liaison = null;
            }
        }
    }

    /** Port du tunnel HTTP de Tor quand un circuit est établi, sinon 0. */
    private static int pret() {
        Object s = service;
        if (s == null) return 0;
        try {
            if (controle.invoke(s) == null) return 0;
            int port = (Integer) portTunnel.invoke(s);
            return port > 0 && "1".equals(info.invoke(s, "status/circuit-established")) ? port : 0;
        } catch (ReflectiveOperationException | RuntimeException e) {
            return 0;
        }
    }

    /**
     * Le proxy (tunnel HTTP de Tor) par lequel joindre une adresse .onion, dès que Tor a établi un circuit. Démarre Tor
     * s'il ne tourne pas. Attend au plus attenteMs ; `annulee` interrompt l'attente (requête annulée par l'appli).
     */
    static Proxy proxy(Context ctx, long attenteMs, BooleanSupplier annulee) throws IOException {
        lier(ctx);
        if (liaison == null) throw new IOException("Tor intégré indisponible sur ce téléphone");
        long fin = System.currentTimeMillis() + attenteMs;
        while (System.currentTimeMillis() < fin) {
            if (annulee.getAsBoolean()) throw new IOException("Annulé");
            int port = pret();
            if (port > 0) return new Proxy(Proxy.Type.HTTP, new InetSocketAddress("127.0.0.1", port));
            try {
                Thread.sleep(250);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw new IOException("Attente de Tor interrompue");
            }
        }
        throw new SocketTimeoutException("Tor ne s'est pas connecté à temps");
    }

    /** Arrête Tor (fin de l'appli) : délié, le service s'arrête de lui-même. */
    static void arreter() {
        synchronized (VERROU) {
            if (liaison == null) return;
            try {
                contexte.unbindService(liaison);
            } catch (RuntimeException ignore) {
                // déjà délié
            }
            liaison = null;
            service = null;
        }
    }
}
