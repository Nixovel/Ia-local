// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
package fr.nixovel.lumen;

import android.app.AlarmManager;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.content.BroadcastReceiver;
import android.content.Context;
import android.content.Intent;
import android.content.SharedPreferences;
import android.net.Uri;
import android.os.Build;

import androidx.core.app.NotificationCompat;
import androidx.core.app.NotificationManagerCompat;

import org.json.JSONObject;

import java.util.Map;

/**
 * Rappels et minuteurs de l'assistant (src/outils.ts) : notifications locales programmées avec AlarmManager (à la
 * seconde près quand Android le permet), gardées dans les préférences de l'appli et reprogrammées après un
 * redémarrage du téléphone. Rien ne sort du téléphone.
 */
public class Rappels extends BroadcastReceiver {
    private static final String ACTION = "fr.nixovel.lumen.RAPPEL";
    private static final String CANAL = "rappels";
    private static final String PREFS = "lumen_rappels";

    private static SharedPreferences prefs(Context c) {
        return c.getSharedPreferences(PREFS, Context.MODE_PRIVATE);
    }

    private static PendingIntent intention(Context c, String id) {
        Intent i = new Intent(c, Rappels.class).setAction(ACTION).setData(Uri.parse("lumen-rappel://" + Uri.encode(id)));
        return PendingIntent.getBroadcast(c, id.hashCode(), i, PendingIntent.FLAG_IMMUTABLE | PendingIntent.FLAG_UPDATE_CURRENT);
    }

    private static void planifier(Context c, String id, long quand) {
        AlarmManager am = (AlarmManager) c.getSystemService(Context.ALARM_SERVICE);
        PendingIntent pi = intention(c, id);
        if (Build.VERSION.SDK_INT >= 31 && !am.canScheduleExactAlarms()) am.setAndAllowWhileIdle(AlarmManager.RTC_WAKEUP, quand, pi);
        else am.setExactAndAllowWhileIdle(AlarmManager.RTC_WAKEUP, quand, pi);
    }

    static void programmer(Context c, String id, String titre, String texte, long quand) throws Exception {
        JSONObject j = new JSONObject();
        j.put("titre", titre);
        j.put("texte", texte);
        j.put("quand", quand);
        prefs(c).edit().putString(id, j.toString()).apply();
        planifier(c, id, Math.max(quand, System.currentTimeMillis() + 1000));
    }

    static void annuler(Context c, String id) {
        ((AlarmManager) c.getSystemService(Context.ALARM_SERVICE)).cancel(intention(c, id));
        prefs(c).edit().remove(id).apply();
        NotificationManagerCompat.from(c).cancel(id.hashCode());
    }

    /** Notifications permises (Android 13 et plus : autorisation demandée au premier rappel). */
    static boolean permises(Context c) {
        return NotificationManagerCompat.from(c).areNotificationsEnabled();
    }

    private static void canal(Context c) {
        if (Build.VERSION.SDK_INT < 26) return;
        NotificationChannel ch = new NotificationChannel(CANAL, "Rappels et minuteurs", NotificationManager.IMPORTANCE_HIGH);
        ch.setDescription("Rappels et minuteurs demandés à l'assistant de Lumen");
        c.getSystemService(NotificationManager.class).createNotificationChannel(ch);
    }

    @Override
    public void onReceive(Context c, Intent intent) {
        String action = intent.getAction();
        if (Intent.ACTION_BOOT_COMPLETED.equals(action) || Intent.ACTION_MY_PACKAGE_REPLACED.equals(action)) {
            // Les alarmes ne survivent pas à un redémarrage : on reprogramme celles qui restent (les passées sonnent tout de suite)
            for (Map.Entry<String, ?> e : prefs(c).getAll().entrySet()) {
                try {
                    planifier(c, e.getKey(), Math.max(new JSONObject(String.valueOf(e.getValue())).getLong("quand"), System.currentTimeMillis() + 5000));
                } catch (Exception ignore) {
                    prefs(c).edit().remove(e.getKey()).apply();
                }
            }
            return;
        }
        if (!ACTION.equals(action) || intent.getData() == null) return;
        String id = Uri.decode(intent.getData().getSchemeSpecificPart().replaceFirst("^//", ""));
        String brut = prefs(c).getString(id, null);
        if (brut == null) return; // annulé entre-temps
        prefs(c).edit().remove(id).apply();
        try {
            JSONObject j = new JSONObject(brut);
            canal(c);
            Intent ouvrir = c.getPackageManager().getLaunchIntentForPackage(c.getPackageName());
            PendingIntent pi = ouvrir == null ? null : PendingIntent.getActivity(c, 0, ouvrir, PendingIntent.FLAG_IMMUTABLE | PendingIntent.FLAG_UPDATE_CURRENT);
            NotificationCompat.Builder n = new NotificationCompat.Builder(c, CANAL)
                .setSmallIcon(R.drawable.ic_rappel)
                .setContentTitle(j.optString("titre", "Rappel"))
                .setContentText(j.optString("texte", ""))
                .setStyle(new NotificationCompat.BigTextStyle().bigText(j.optString("texte", "")))
                .setPriority(NotificationCompat.PRIORITY_HIGH)
                .setCategory(NotificationCompat.CATEGORY_REMINDER)
                .setDefaults(NotificationCompat.DEFAULT_ALL)
                .setAutoCancel(true);
            if (pi != null) n.setContentIntent(pi);
            if (permises(c)) NotificationManagerCompat.from(c).notify(id.hashCode(), n.build());
        } catch (SecurityException | org.json.JSONException ignore) {
            // notifications refusées entre-temps, ou rappel illisible
        }
    }
}
