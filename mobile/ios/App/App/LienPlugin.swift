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
//  - outils de l'assistant (src/outils.ts) : ouvrir / peutOuvrir / lancerAppli (liens, itinéraires, appels, applis par
//    leur schéma d'URL, déclaré dans Info.plist), programmerRappel / annulerRappel (notifications locales : rappels et
//    minuteurs, même appli fermée), agenda (éditeur d'évènement du système, prérempli : l'utilisateur enregistre).

import Foundation
import AVFoundation
import Capacitor
import Vision
import CryptoKit
import EventKit
import EventKitUI
import Security
import UIKit
import UserNotifications

@objc(LienPlugin)
public class LienPlugin: CAPPlugin, CAPBridgedPlugin, AVSpeechSynthesizerDelegate, NotificationHandlerProtocol, EKEventEditViewDelegate {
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
        CAPPluginMethod(name: "ouvrir", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "peutOuvrir", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "chercherAppli", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "lancerAppli", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "programmerRappel", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "annulerRappel", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "agenda", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "partagerFichier", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "lireTexteImage", returnType: CAPPluginReturnPromise),
    ]

    private var requetes: [String: Requete] = [:]

    private var aiguilleurs: [String: Aiguilleur] = [:]
    private let verrou = NSLock()
    private let voix = AVSpeechSynthesizer()
    private var magasin: EKEventStore?

    override public func load() {
        NotificationCenter.default.addObserver(self, selector: #selector(lienOuvert(_:)), name: .capacitorOpenURL, object: nil)
        voix.delegate = self
        // Rappels et minuteurs : affichés aussi quand l'appli est ouverte
        bridge?.notificationRouter.localNotificationHandler = self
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
        // corps64 : corps compressé par l'appli (gzip, en base64) ; sinon le texte
        if let b64 = call.getString("corps64"), let d = Data(base64Encoded: b64) { r.httpBody = d }
        else if let corps = call.getString("corps") { r.httpBody = Data(corps.utf8) }
        let delai = TimeInterval(max(1, call.getInt("delai") ?? 20))
        r.timeoutInterval = delai

        // Une session gardée par certificat épinglé : ses connexions vers l'ordinateur sont réutilisées (et les sessions TLS
        // reprises) d'une requête à l'autre. Avant, une session neuve par requête : chaque message refaisait TCP + TLS
        // (2 à 3 allers-retours, 150 à 400 ms loin de la maison, en 4G).
        let q = Requete(id: id, plugin: self)
        verrou.lock()
        let a = aiguilleurs[empreinte] ?? Aiguilleur(empreinte: empreinte)
        aiguilleurs[empreinte] = a
        requetes[id] = q
        verrou.unlock()
        let tache = a.session.dataTask(with: r)
        q.tache = tache
        a.ajouter(q, tache: tache)
        tache.resume()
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

    /// Un fichier fait par l'appli (PDF, texte) : feuille du système pour l'ouvrir, l'enregistrer dans Fichiers, l'imprimer
    /// ou le partager.
    @objc func partagerFichier(_ call: CAPPluginCall) {
        let nom = (call.getString("nom") ?? "document").replacingOccurrences(of: "/", with: "-")
        guard let donnees = Data(base64Encoded: call.getString("base64") ?? "") else { return call.resolve(["ok": false, "message": "Fichier illisible"]) }
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(nom)
        do { try donnees.write(to: url, options: .atomic) } catch { return call.resolve(["ok": false, "message": "Impossible d'écrire le fichier"]) }
        DispatchQueue.main.async {
            guard let vc = self.bridge?.viewController else { return call.resolve(["ok": false, "message": "Partage indisponible"]) }
            let feuille = UIActivityViewController(activityItems: [url], applicationActivities: nil)
            feuille.popoverPresentationController?.sourceView = vc.view
            vc.present(feuille, animated: true)
            call.resolve(["ok": true])
        }
    }

    /// Texte écrit sur une image (Vision, sur l'iPhone, sans réseau) : une entrée par ligne lue, avec sa place en fraction
    /// de l'image (x, y du coin haut-gauche, largeur, hauteur). Pour les modèles du téléphone, qui ne voient pas.
    @objc func lireTexteImage(_ call: CAPPluginCall) {
        let b64 = (call.getString("base64") ?? "").replacingOccurrences(of: #"^data:[^,]*,"#, with: "", options: .regularExpression)
        guard let donnees = Data(base64Encoded: b64), let image = UIImage(data: donnees), let cg = image.cgImage else { return call.resolve(["lignes": []]) }
        DispatchQueue.global(qos: .userInitiated).async {
            let r = VNRecognizeTextRequest()
            r.recognitionLevel = .accurate
            r.recognitionLanguages = ["fr-FR", "en-US"]
            r.usesLanguageCorrection = true
            let sens: CGImagePropertyOrientation
            switch image.imageOrientation {
            case .down: sens = .down
            case .left: sens = .left
            case .right: sens = .right
            case .upMirrored: sens = .upMirrored
            case .downMirrored: sens = .downMirrored
            case .leftMirrored: sens = .leftMirrored
            case .rightMirrored: sens = .rightMirrored
            default: sens = .up
            }
            try? VNImageRequestHandler(cgImage: cg, orientation: sens).perform([r])
            let lignes: [[String: Any]] = (r.results ?? []).compactMap { o in
                guard let t = o.topCandidates(1).first else { return nil }
                let b = o.boundingBox
                return ["texte": t.string, "x": Double(b.minX), "y": Double(1 - b.maxY), "w": Double(b.width), "h": Double(b.height)]
            }
            call.resolve(["lignes": lignes])
        }
    }

    // MARK: outils de l'assistant

    /// Liens permis : web, itinéraire, appel, SMS, e-mail, applis (schéma). Jamais javascript:, file:, data:.
    private func urlPermise(_ texte: String?) -> URL? {
        guard let t = texte, let u = URL(string: t), let s = u.scheme?.lowercased(), !["javascript", "file", "data", "about", "blob"].contains(s) else { return nil }
        return u
    }

    @objc func ouvrir(_ call: CAPPluginCall) {
        guard let u = urlPermise(call.getString("url")) else { return call.resolve(["ok": false]) }
        DispatchQueue.main.async {
            UIApplication.shared.open(u, options: [:]) { ok in call.resolve(["ok": ok]) }
        }
    }

    @objc func peutOuvrir(_ call: CAPPluginCall) {
        guard let u = urlPermise(call.getString("url")) else { return call.resolve(["ok": false]) }
        DispatchQueue.main.async { call.resolve(["ok": UIApplication.shared.canOpenURL(u)]) }
    }

    /// iPhone : iOS ne donne pas la liste des applis installées ; on passe par les schémas connus (src/outils.ts).
    @objc func chercherAppli(_ call: CAPPluginCall) {
        call.resolve([:])
    }

    @objc func lancerAppli(_ call: CAPPluginCall) {
        guard let u = urlPermise(call.getString("cible")) else { return call.resolve(["ok": false]) }
        DispatchQueue.main.async {
            UIApplication.shared.open(u, options: [:]) { ok in call.resolve(["ok": ok]) }
        }
    }

    @objc func programmerRappel(_ call: CAPPluginCall) {
        guard let id = call.getString("id"), !id.isEmpty, let quand = call.getDouble("quand") else { return call.reject("Rappel invalide") }
        let titre = call.getString("titre") ?? "Rappel"
        let texte = call.getString("texte") ?? ""
        let centre = UNUserNotificationCenter.current()
        centre.requestAuthorization(options: [.alert, .sound, .badge]) { autorise, _ in
            guard autorise else {
                return call.resolve(["ok": false, "message": "Notifications refusées : autorisez-les dans Réglages → Notifications → Lumen."])
            }
            let contenu = UNMutableNotificationContent()
            contenu.title = titre
            contenu.body = texte
            contenu.sound = .default
            // Heure absolue (date du calendrier) : juste même si l'heure du téléphone change entre-temps
            let date = Date(timeIntervalSince1970: max(quand / 1000, Date().timeIntervalSince1970 + 1))
            let composantes = Calendar.current.dateComponents([.year, .month, .day, .hour, .minute, .second], from: date)
            let declencheur = UNCalendarNotificationTrigger(dateMatching: composantes, repeats: false)
            centre.add(UNNotificationRequest(identifier: id, content: contenu, trigger: declencheur)) { e in
                if let e = e { call.resolve(["ok": false, "message": e.localizedDescription]) } else { call.resolve(["ok": true]) }
            }
        }
    }

    @objc func annulerRappel(_ call: CAPPluginCall) {
        let id = call.getString("id") ?? ""
        UNUserNotificationCenter.current().removePendingNotificationRequests(withIdentifiers: [id])
        UNUserNotificationCenter.current().removeDeliveredNotifications(withIdentifiers: [id])
        call.resolve()
    }

    public func willPresent(notification: UNNotification) -> UNNotificationPresentationOptions {
        [.banner, .list, .sound]
    }

    public func didReceive(response: UNNotificationResponse) {}

    /// Éditeur d'évènement du système (iOS 17 et plus : sans autorisation d'accès à l'agenda) ; l'utilisateur enregistre.
    @objc func agenda(_ call: CAPPluginCall) {
        guard let titre = call.getString("titre"), let debut = call.getDouble("debut"), let fin = call.getDouble("fin") else { return call.reject("Évènement invalide") }
        let lieu = call.getString("lieu")
        DispatchQueue.main.async {
            guard let vc = self.bridge?.viewController else { return call.resolve(["ok": false, "message": "Agenda indisponible"]) }
            let magasin = EKEventStore()
            let evenement = EKEvent(eventStore: magasin)
            evenement.title = titre
            evenement.startDate = Date(timeIntervalSince1970: debut / 1000)
            evenement.endDate = Date(timeIntervalSince1970: fin / 1000)
            if let lieu = lieu, !lieu.isEmpty { evenement.location = lieu }
            let editeur = EKEventEditViewController()
            editeur.eventStore = magasin
            editeur.event = evenement
            editeur.editViewDelegate = self
            self.magasin = magasin
            vc.present(editeur, animated: true)
            call.resolve(["ok": true])
        }
    }

    public func eventEditViewController(_ controller: EKEventEditViewController, didCompleteWith action: EKEventEditViewAction) {
        controller.dismiss(animated: true)
        magasin = nil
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

/// Les requêtes vers un même ordinateur (un même certificat épinglé) : une session gardée, dont les connexions sont
/// réutilisées ; chaque évènement de la session va à sa requête.
private final class Aiguilleur: NSObject, URLSessionDataDelegate {
    let empreinte: String
    private var requetes: [Int: Requete] = [:]
    private let verrou = NSLock()
    lazy var session: URLSession = {
        let config = URLSessionConfiguration.ephemeral
        config.timeoutIntervalForRequest = 900 // borne haute ; chaque requête a la sienne (URLRequest.timeoutInterval)
        config.timeoutIntervalForResource = 24 * 3600
        config.waitsForConnectivity = false
        config.urlCache = nil
        config.httpCookieStorage = nil
        config.requestCachePolicy = .reloadIgnoringLocalCacheData
        config.httpMaximumConnectionsPerHost = 4
        return URLSession(configuration: config, delegate: self, delegateQueue: nil)
    }()

    init(empreinte: String) {
        self.empreinte = empreinte
    }

    func ajouter(_ q: Requete, tache: URLSessionTask) {
        verrou.lock()
        requetes[tache.taskIdentifier] = q
        verrou.unlock()
    }

    private func requete(_ t: URLSessionTask) -> Requete? {
        verrou.lock()
        defer { verrou.unlock() }
        return requetes[t.taskIdentifier]
    }

    /// Épinglage : SHA-256 du certificat présenté (DER), en base64url, comparé à celui du QR code.
    func urlSession(_ session: URLSession, task: URLSessionTask, didReceive challenge: URLAuthenticationChallenge,
                    completionHandler: @escaping (URLSession.AuthChallengeDisposition, URLCredential?) -> Void) {
        guard challenge.protectionSpace.authenticationMethod == NSURLAuthenticationMethodServerTrust,
              let confiance = challenge.protectionSpace.serverTrust,
              let chaine = SecTrustCopyCertificateChain(confiance) as? [SecCertificate],
              let feuille = chaine.first else {
            completionHandler(.performDefaultHandling, nil)
            return
        }
        let vue = Data(SHA256.hash(data: SecCertificateCopyData(feuille) as Data)).base64EncodedString()
            .replacingOccurrences(of: "+", with: "-").replacingOccurrences(of: "/", with: "_").replacingOccurrences(of: "=", with: "")
        if vue == empreinte {
            completionHandler(.useCredential, URLCredential(trust: confiance))
        } else {
            requete(task)?.refusEmpreinte = true
            completionHandler(.cancelAuthenticationChallenge, nil)
        }
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive response: URLResponse,
                    completionHandler: @escaping (URLSession.ResponseDisposition) -> Void) {
        requete(dataTask)?.entetes(response)
        completionHandler(.allow)
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
        requete(dataTask)?.donnees(data)
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        let q = requete(task)
        verrou.lock()
        requetes[task.taskIdentifier] = nil
        verrou.unlock()
        q?.fin(error)
    }
}

/// Une requête en cours : réponse transmise par lignes entières.
private final class Requete {
    let id: String
    weak var plugin: LienPlugin?
    var tache: URLSessionDataTask?
    private var tampon = Data()
    var refusEmpreinte = false
    private var annulee = false

    init(id: String, plugin: LienPlugin) {
        self.id = id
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

    func entetes(_ response: URLResponse) {
        envoyer(["type": "entetes", "statut": (response as? HTTPURLResponse)?.statusCode ?? 0])
    }

    func donnees(_ data: Data) {
        tampon.append(data)
        // Jusqu'au dernier saut de ligne : des lignes entières, jamais un caractère UTF-8 coupé en deux
        guard let fin = tampon.lastIndex(of: 0x0A) else { return }
        let lignes = tampon[tampon.startIndex...fin]
        envoyer(["type": "donnees", "texte": String(decoding: lignes, as: UTF8.self)])
        tampon = Data(tampon[tampon.index(after: fin)...])
    }

    func fin(_ error: Error?) {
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
        plugin?.terminee(id)
    }
}
