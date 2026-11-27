// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
//
// Module natif « Lien » de Lumen mobile (côté JavaScript : src/lien.ts).
//  - demander / annuler : requête HTTPS vers l'ordinateur. Le certificat du serveur doit avoir EXACTEMENT l'empreinte
//    SHA-256 lue dans le QR code de jumelage (épinglage) : aucune autorité, aucun autre serveur n'est accepté.
//    La réponse remonte au fil de l'eau par l'événement « lien », par lignes entières (discussion en flux NDJSON).
//  - secretLire / secretEcrire / secretEffacer : trousseau de l'iPhone, sur cet appareil seulement (pas de sauvegarde
//    iCloud), lisible après le premier déverrouillage.
//  - lienDeDemarrage + événement « lienRecu » : lien lumen://jumeler?… qui a ouvert l'appli (QR code scanné).
//  - parler / taire + événement « parole » : lecture à voix haute par la synthèse vocale de l'iPhone (hors ligne) ;
//    vibrer : retour haptique ; partager : feuille de partage du système.

import Foundation
import AVFoundation
import Capacitor
import CryptoKit
import Security
import UIKit

@objc(LienPlugin)
public class LienPlugin: CAPPlugin, CAPBridgedPlugin, AVSpeechSynthesizerDelegate {
    public let identifier = "LienPlugin"
    public let jsName = "Lien"
    public let pluginMethods: [CAPPluginMethod] = [
        CAPPluginMethod(name: "demander", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "annuler", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "secretLire", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "secretEcrire", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "secretEffacer", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "lienDeDemarrage", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "parler", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "taire", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "vibrer", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "partager", returnType: CAPPluginReturnPromise),
    ]

    private var requetes: [String: Requete] = [:]
    private let verrou = NSLock()
    private let voix = AVSpeechSynthesizer()

    override public func load() {
        NotificationCenter.default.addObserver(self, selector: #selector(lienOuvert(_:)), name: .capacitorOpenURL, object: nil)
        voix.delegate = self
    }

    // MARK: lien de jumelage

    @objc private func lienOuvert(_ n: Notification) {
        guard let d = n.object as? [String: Any], let url = d["url"] as? URL, url.scheme == "lumen" else { return }
        // Gardé jusqu'à ce que l'interface écoute (démarrage à froid par le QR code)
        notifyListeners("lienRecu", data: ["url": url.absoluteString], retainUntilConsumed: true)
    }

    @objc func lienDeDemarrage(_ call: CAPPluginCall) {
        if let u = SceneDelegateProxy.shared.lastURL ?? ApplicationDelegateProxy.shared.lastURL, u.scheme == "lumen" {
            call.resolve(["url": u.absoluteString])
        } else {
            call.resolve(["url": NSNull()])
        }
    }

    // MARK: requêtes

    @objc func demander(_ call: CAPPluginCall) {
        guard let id = call.getString("id"),
              let texte = call.getString("url"), let url = URL(string: texte), url.scheme == "https",
              let empreinte = call.getString("empreinte"), empreinte.count == 43 else {
            call.reject("Requête invalide")
            return
        }
        var r = URLRequest(url: url)
        r.httpMethod = call.getString("methode") ?? "GET"
        for (k, v) in call.getObject("entetes") ?? [:] {
            if let v = v as? String { r.setValue(v, forHTTPHeaderField: k) }
        }
        if let corps = call.getString("corps") { r.httpBody = Data(corps.utf8) }
        let delai = TimeInterval(max(1, call.getInt("delai") ?? 20))
        r.timeoutInterval = delai

        let config = URLSessionConfiguration.ephemeral
        config.timeoutIntervalForRequest = delai // sans rien recevoir
        config.timeoutIntervalForResource = 24 * 3600
        config.waitsForConnectivity = false
        config.urlCache = nil
        config.httpCookieStorage = nil
        config.requestCachePolicy = .reloadIgnoringLocalCacheData

        let q = Requete(id: id, empreinte: empreinte, plugin: self)
        let session = URLSession(configuration: config, delegate: q, delegateQueue: nil)
        q.tache = session.dataTask(with: r)
        verrou.lock()
        requetes[id] = q
        verrou.unlock()
        q.tache?.resume()
        call.resolve()
    }

    @objc func annuler(_ call: CAPPluginCall) {
        verrou.lock()
        let q = requetes[call.getString("id") ?? ""]
        verrou.unlock()
        q?.annuler()
        call.resolve()
    }

    fileprivate func terminee(_ id: String) {
        verrou.lock()
        requetes[id] = nil
        verrou.unlock()
    }

    fileprivate func envoyer(_ donnees: [String: Any]) {
        DispatchQueue.main.async { self.notifyListeners("lien", data: donnees) }
    }

    // MARK: voix, vibrations, partage

    @objc func parler(_ call: CAPPluginCall) {
        let texte = call.getString("texte") ?? ""
        let langue = call.getString("langue") ?? "fr-FR"
        DispatchQueue.main.async {
            // Lecture audible même téléphone en silencieux (comme une vidéo), le reste du son baisse pendant ce temps
            try? AVAudioSession.sharedInstance().setCategory(.playback, mode: .spokenAudio, options: [.duckOthers])
            try? AVAudioSession.sharedInstance().setActive(true)
            self.voix.stopSpeaking(at: .immediate)
            let u = AVSpeechUtterance(string: texte)
            u.voice = AVSpeechSynthesisVoice(language: langue)
            self.voix.speak(u)
            call.resolve()
        }
    }

    @objc func taire(_ call: CAPPluginCall) {
        DispatchQueue.main.async {
            self.voix.stopSpeaking(at: .immediate)
            call.resolve()
        }
    }

    public func speechSynthesizer(_ s: AVSpeechSynthesizer, didFinish u: AVSpeechUtterance) { finParole() }
    public func speechSynthesizer(_ s: AVSpeechSynthesizer, didCancel u: AVSpeechUtterance) { finParole() }

    private func finParole() {
        try? AVAudioSession.sharedInstance().setActive(false, options: [.notifyOthersOnDeactivation])
        notifyListeners("parole", data: ["etat": "fin"])
    }

    @objc func vibrer(_ call: CAPPluginCall) {
        let force = call.getString("force") ?? "leger"
        DispatchQueue.main.async {
            if force == "succes" { UINotificationFeedbackGenerator().notificationOccurred(.success) }
            else { UIImpactFeedbackGenerator(style: .light).impactOccurred() }
            call.resolve()
        }
    }

    @objc func partager(_ call: CAPPluginCall) {
        let texte = call.getString("texte") ?? ""
        DispatchQueue.main.async {
            guard let vc = self.bridge?.viewController else { return call.reject("Partage indisponible") }
            let feuille = UIActivityViewController(activityItems: [texte], applicationActivities: nil)
            feuille.popoverPresentationController?.sourceView = vc.view
            vc.present(feuille, animated: true)
            call.resolve()
        }
    }

    // MARK: trousseau

    private func cleTrousseau(_ cle: String) -> [String: Any] {
        [kSecClass as String: kSecClassGenericPassword, kSecAttrService as String: "fr.nixovel.lumen", kSecAttrAccount as String: cle]
    }

    @objc func secretLire(_ call: CAPPluginCall) {
        var q = cleTrousseau(call.getString("cle") ?? "")
        q[kSecReturnData as String] = true
        q[kSecMatchLimit as String] = kSecMatchLimitOne
        var resultat: AnyObject?
        if SecItemCopyMatching(q as CFDictionary, &resultat) == errSecSuccess, let d = resultat as? Data, let v = String(data: d, encoding: .utf8) {
            call.resolve(["valeur": v])
        } else {
            call.resolve(["valeur": NSNull()])
        }
    }

    @objc func secretEcrire(_ call: CAPPluginCall) {
        guard let cle = call.getString("cle"), let valeur = call.getString("valeur") else { return call.reject("Secret invalide") }
        let q = cleTrousseau(cle)
        SecItemDelete(q as CFDictionary)
        var a = q
        a[kSecValueData as String] = Data(valeur.utf8)
        a[kSecAttrAccessible as String] = kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly
        let s = SecItemAdd(a as CFDictionary, nil)
        s == errSecSuccess ? call.resolve() : call.reject("Trousseau : erreur \(s)")
    }

    @objc func secretEffacer(_ call: CAPPluginCall) {
        SecItemDelete(cleTrousseau(call.getString("cle") ?? "") as CFDictionary)
        call.resolve()
    }
}

/// Une requête en cours : épinglage du certificat, réponse transmise par lignes entières.
private final class Requete: NSObject, URLSessionDataDelegate {
    let id: String
    let empreinte: String
    weak var plugin: LienPlugin?
    var tache: URLSessionDataTask?
    private var tampon = Data()
    private var refusEmpreinte = false
    private var annulee = false

    init(id: String, empreinte: String, plugin: LienPlugin) {
        self.id = id
        self.empreinte = empreinte
        self.plugin = plugin
    }

    func annuler() {
        annulee = true
        tache?.cancel()
    }

    private func envoyer(_ d: [String: Any]) {
        var x = d
        x["id"] = id
        plugin?.envoyer(x)
    }

    /// Épinglage : SHA-256 du certificat présenté (DER), en base64url, comparé à celui du QR code.
    func urlSession(_ session: URLSession, didReceive challenge: URLAuthenticationChallenge,
                    completionHandler: @escaping (URLSession.AuthChallengeDisposition, URLCredential?) -> Void) {
        guard challenge.protectionSpace.authenticationMethod == NSURLAuthenticationMethodServerTrust,
              let confiance = challenge.protectionSpace.serverTrust,
              let chaine = SecTrustCopyCertificateChain(confiance) as? [SecCertificate],
              let feuille = chaine.first else {
            completionHandler(.cancelAuthenticationChallenge, nil)
            return
        }
        let vue = Data(SHA256.hash(data: SecCertificateCopyData(feuille) as Data)).base64EncodedString()
            .replacingOccurrences(of: "+", with: "-").replacingOccurrences(of: "/", with: "_").replacingOccurrences(of: "=", with: "")
        if vue == empreinte {
            completionHandler(.useCredential, URLCredential(trust: confiance))
        } else {
            refusEmpreinte = true
            completionHandler(.cancelAuthenticationChallenge, nil)
        }
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive response: URLResponse,
                    completionHandler: @escaping (URLSession.ResponseDisposition) -> Void) {
        envoyer(["type": "entetes", "statut": (response as? HTTPURLResponse)?.statusCode ?? 0])
        completionHandler(.allow)
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
        tampon.append(data)
        // Jusqu'au dernier saut de ligne : des lignes entières, jamais un caractère UTF-8 coupé en deux
        guard let fin = tampon.lastIndex(of: 0x0A) else { return }
        let lignes = tampon[tampon.startIndex...fin]
        envoyer(["type": "donnees", "texte": String(decoding: lignes, as: UTF8.self)])
        tampon = Data(tampon[tampon.index(after: fin)...])
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        if !tampon.isEmpty {
            envoyer(["type": "donnees", "texte": String(decoding: tampon, as: UTF8.self)])
            tampon.removeAll()
        }
        if let e = error as NSError? {
            let code = annulee ? "annule" : refusEmpreinte ? "empreinte" : e.code == NSURLErrorTimedOut ? "delai" : "reseau"
            envoyer(["type": "erreur", "code": code, "message": e.localizedDescription])
        } else {
            envoyer(["type": "fin"])
        }
        session.finishTasksAndInvalidate()
        plugin?.terminee(id)
    }
}
