// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
package fr.nixovel.lumen;

import android.os.Bundle;
import com.getcapacitor.BridgeActivity;

/** Activité de Lumen mobile : celle de Capacitor, plus le module natif « Lien » (LienPlugin.java). */
public class MainActivity extends BridgeActivity {
    @Override
    public void onCreate(Bundle savedInstanceState) {
        registerPlugin(LienPlugin.class);
        super.onCreate(savedInstanceState);
    }
}
