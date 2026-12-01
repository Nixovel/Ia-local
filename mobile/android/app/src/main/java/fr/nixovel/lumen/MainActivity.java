// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
package fr.nixovel.lumen;

import android.os.Bundle;
import com.getcapacitor.BridgeActivity;

/** Activité de Lumen mobile : celle de Capacitor, plus les modules natifs « Lien » (LienPlugin.java) et « Moteur »
 *  (MoteurPlugin.java : l'IA dans le téléphone). */
public class MainActivity extends BridgeActivity {
    @Override
    public void onCreate(Bundle savedInstanceState) {
        registerPlugin(LienPlugin.class);
        registerPlugin(MoteurPlugin.class);
        super.onCreate(savedInstanceState);
    }
}
