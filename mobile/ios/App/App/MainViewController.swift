// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
import UIKit
import Capacitor

/// Vue principale de Lumen mobile : celle de Capacitor, plus le module natif « Lien » (LienPlugin.swift).
class MainViewController: CAPBridgeViewController {
    override open func capacitorDidLoad() {
        bridge?.registerPluginInstance(LienPlugin())
    }
}
