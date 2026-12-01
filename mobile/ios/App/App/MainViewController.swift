// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
import UIKit
import Capacitor
import LumenPoche

/// Vue principale de Lumen mobile : celle de Capacitor, plus les modules natifs « Lien » (LienPlugin.swift) et
/// « Moteur » (le moteur de poche, mobile/poche/ios/MoteurPlugin.swift).
class MainViewController: CAPBridgeViewController {
    override open func capacitorDidLoad() {
        bridge?.registerPluginInstance(LienPlugin())
        bridge?.registerPluginInstance(MoteurPlugin())
    }
}
