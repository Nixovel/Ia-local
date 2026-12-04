// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
//
// Lumen pour Mac, l'application de bureau : une fenêtre à elle (WebKit) au lieu d'un onglet du navigateur, une icône
// dans la barre des menus, et aucun terminal. Elle lance elle-même le serveur de Lumen (vite preview, 127.0.0.1:4173)
// s'il ne tourne pas déjà, et l'arrête en quittant : le moteur s'arrête avec lui et rend sa mémoire.
//  - fermer la fenêtre : Lumen reste dans la barre des menus, la réponse en cours continue ; « Quitter Lumen » arrête tout ;
//  - notifications : l'interface appelle l'API Notification (src/lib/notifications.ts). Ici, un équivalent injecté dans
//    la page la relaie au Centre de notifications ; un clic ramène la fenêtre sur la conversation ;
//  - « Ouvrir au démarrage du Mac » (SMAppService) : ouverte avec la session, l'application reste dans la barre des menus,
//    sans fenêtre, serveur prêt ;
//  - ouvrir Lumen (lancement, Dock, barre des menus) : la page prépare le modèle choisi (évènement « lumen:ouverture ») ;
//  - fichiers joints (sélecteur du Mac), micro (conversation vocale), téléchargements (dossier Téléchargements), liens
//    vers d'autres sites (navigateur par défaut), zoom, menus Édition standard.
// Réglages lus dans Info.plist (écrits par bureau/mac/construire.sh) : LumenAdresse, LumenDossierApp, LumenNode,
// LumenJournal. « Lumen --ecrire-icone <dossier.iconset> » dessine l'icône (utilisé à la construction).

import Cocoa
import ServiceManagement
import UserNotifications
import WebKit

// MARK: - Réglages

struct Reglages {
    let adresse: URL
    let dossierApp: String?
    let node: String?
    let journal: String

    static func lire() -> Reglages {
        let info = Bundle.main.infoDictionary ?? [:]
        func texte(_ cle: String) -> String? {
            guard let v = info[cle] as? String, !v.isEmpty else { return nil }
            return v
        }
        let defaut = URL(string: "http://127.0.0.1:4173/")!
        return Reglages(
            adresse: texte("LumenAdresse").flatMap { URL(string: $0) } ?? defaut,
            dossierApp: texte("LumenDossierApp"),
            node: texte("LumenNode"),
            journal: texte("LumenJournal") ?? (NSHomeDirectory() + "/.lumen/lumen.log")
        )
    }
}

// MARK: - Serveur de Lumen

@MainActor
final class Serveur {
    let reglages: Reglages
    /// Lancé par cette application (sinon : déjà là, lancé par « lumen » dans un terminal, on n'y touche pas).
    private(set) var processus: Process?

    init(_ reglages: Reglages) {
        self.reglages = reglages
    }

    nonisolated static func repond(_ url: URL) async -> Bool {
        var requete = URLRequest(url: url)
        requete.timeoutInterval = 1.5
        do {
            let (_, reponse) = try await URLSession.shared.data(for: requete)
            return ((reponse as? HTTPURLResponse)?.statusCode ?? 500) < 500
        } catch {
            return false
        }
    }

    /// Démarre `vite preview` s'il ne répond pas déjà. Rend nil quand Lumen répond, sinon le message à montrer.
    func demarrer() async -> String? {
        if await Serveur.repond(reglages.adresse) { return nil }
        if let p = processus, p.isRunning {
            // déjà lancé (nouvel essai) : on attend seulement
        } else {
            guard let dossier = reglages.dossierApp, let node = reglages.node else {
                return "Lumen ne répond pas sur \(reglages.adresse.absoluteString), et cette application ne sait pas où il est installé. Lancez « lumen » dans un terminal, ou réinstallez Lumen."
            }
            let vite = dossier + "/node_modules/vite/bin/vite.js"
            guard FileManager.default.fileExists(atPath: vite) else {
                return "Lumen est introuvable dans \(dossier). Réinstallez-le, ou lancez « lumen update »."
            }
            let p = Process()
            p.executableURL = URL(fileURLWithPath: node + "/node")
            p.arguments = [vite, "preview", "--host", "127.0.0.1", "--port", String(reglages.adresse.port ?? 4173), "--strictPort"]
            p.currentDirectoryURL = URL(fileURLWithPath: dossier)
            var env = ProcessInfo.processInfo.environment
            env["PATH"] = node + ":" + (env["PATH"] ?? "/usr/bin:/bin:/usr/sbin:/sbin")
            p.environment = env
            FileManager.default.createFile(atPath: reglages.journal, contents: nil) // journal de ce lancement, comme « lumen »
            if let h = FileHandle(forWritingAtPath: reglages.journal) {
                p.standardOutput = h
                p.standardError = h
            }
            p.standardInput = FileHandle.nullDevice
            do {
                try p.run()
            } catch {
                return "Impossible de lancer le serveur de Lumen : \(error.localizedDescription)"
            }
            processus = p
        }
        for _ in 0..<120 {
            if let p = processus, !p.isRunning {
                return "Le serveur de Lumen s'est arrêté au démarrage. Le journal dit pourquoi : \(reglages.journal)"
            }
            if await Serveur.repond(reglages.adresse) { return nil }
            try? await Task.sleep(nanoseconds: 500_000_000)
        }
        return "Lumen ne répond toujours pas après une minute. Journal : \(reglages.journal)"
    }

    /// Arrête le serveur lancé ici : Ctrl-C (il arrête aussi le moteur qu'il a démarré), puis plus fort après 5 s.
    func arreter() {
        guard let p = processus, p.isRunning else { return }
        p.interrupt()
        let limite = Date().addingTimeInterval(5)
        while p.isRunning && Date() < limite { usleep(100_000) }
        if p.isRunning { p.terminate() }
        processus = nil
    }
}

// MARK: - Pages de l'application (attente, erreur) et passerelle injectée dans la page de Lumen

enum Pages {
    static let logo = ##"<svg viewBox="0 0 32 32" width="72" height="72"><defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#FFCC80"/><stop offset="1" stop-color="#FF7340"/></linearGradient></defs><rect width="32" height="32" rx="9" fill="url(#g)"/><path fill="#0B0B0D" d="M14.6 20.3a1.6 1.6 0 0 0-1.1-1.1l-4.9-1.3a.4.4 0 0 1 0-.8l4.9-1.3a1.6 1.6 0 0 0 1.1-1.1l1.3-4.9a.4.4 0 0 1 .8 0l1.3 4.9a1.6 1.6 0 0 0 1.1 1.1l4.9 1.3a.4.4 0 0 1 0 .8l-4.9 1.3a1.6 1.6 0 0 0-1.1 1.1l-1.3 4.9a.4.4 0 0 1-.8 0z" transform="translate(-0.3 -1)"/></svg>"##

    static let style = #"""
    html,body{margin:0;height:100%;background:#0B0B0D;color:#D4D4DC;font:15px -apple-system,BlinkMacSystemFont,sans-serif;-webkit-user-select:none;cursor:default}
    .c{height:100%;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:16px;padding:0 48px;text-align:center}
    .l{filter:drop-shadow(0 0 28px rgba(255,115,64,.45))}
    .anime{animation:p 1.8s ease-in-out infinite}
    @keyframes p{50%{transform:scale(.93);opacity:.7}}
    h1{font:italic 44px Georgia,serif;margin:0;color:#FFB070}
    p{margin:0;color:#8C8C96;max-width:620px;line-height:1.5;-webkit-user-select:text}
    button{font:inherit;color:#0B0B0D;background:#FF9A5C;border:0;border-radius:10px;padding:9px 18px;margin:6px 4px 0}
    button.s{background:#1E1E24;color:#D4D4DC}
    """#

    static let attente = "<!doctype html><html lang=\"fr\"><meta charset=\"utf-8\"><style>\(style)</style><div class=\"c\"><div class=\"l anime\">\(logo)</div><h1>Lumen</h1><p>Lumen démarre…</p></div></html>"

    static func erreur(_ message: String) -> String {
        let m = message.replacingOccurrences(of: "&", with: "&amp;").replacingOccurrences(of: "<", with: "&lt;").replacingOccurrences(of: ">", with: "&gt;")
        return "<!doctype html><html lang=\"fr\"><meta charset=\"utf-8\"><style>\(style)</style><div class=\"c\"><div class=\"l\">\(logo)</div><h1>Lumen</h1><p>\(m)</p><div><button onclick=\"webkit.messageHandlers.lumen.postMessage({type:'reessayer'})\">Réessayer</button><button class=\"s\" onclick=\"webkit.messageHandlers.lumen.postMessage({type:'journal'})\">Ouvrir le journal</button></div></div></html>"
    }

    /// API Notification de la page, relayée au Centre de notifications (WebKit n'en a pas dans une application).
    static let passerelle = #"""
    (() => {
      const envoyer = (m) => window.webkit.messageHandlers.lumen.postMessage(m)
      const ouvertes = new Map()
      let suivant = 0
      class Notification extends EventTarget {
        static get permission() { return 'granted' }
        static requestPermission(rappel) { if (rappel) rappel('granted'); return Promise.resolve('granted') }
        constructor(titre, options) {
          super()
          const o = options || {}
          this.title = String(titre)
          this.body = String(o.body || '')
          this.tag = String(o.tag || '')
          this.onclick = null
          this.id = ++suivant
          ouvertes.set(this.id, this)
          envoyer({ type: 'notification', id: this.id, titre: this.title, corps: this.body, tag: this.tag })
        }
        close() {
          ouvertes.delete(this.id)
          envoyer({ type: 'fermer', id: this.id, tag: this.tag })
        }
      }
      window.Notification = Notification
      window.__lumenNotificationClic = (id) => {
        const n = ouvertes.get(id)
        if (!n) return
        const e = new Event('click')
        n.dispatchEvent(e)
        if (typeof n.onclick === 'function') n.onclick(e)
      }
      window.__lumenBureau = 'mac'
    })()
    """#
}

// MARK: - Icône (dessinée ici : aucune image dans le dépôt)

enum Icone {
    /// L'étoile de public/logo.svg, dans son carré de 32 (y vers le bas) ; arcs remplacés par des courbes équivalentes.
    static let etoile: [(CGFloat, CGFloat, CGFloat?, CGFloat?)] = [
        // (x, y, contrôle x, contrôle y) : courbe jusqu'au point si un contrôle est donné, sinon segment
        (14.3, 19.3, nil, nil), (13.2, 18.2, 14.3, 18.2), (8.3, 16.9, nil, nil), (8.3, 16.1, 7.9, 16.5),
        (13.2, 14.8, nil, nil), (14.3, 13.7, 14.3, 14.8), (15.6, 8.8, nil, nil), (16.4, 8.8, 16.0, 8.4),
        (17.7, 13.7, nil, nil), (18.8, 14.8, 17.7, 14.8), (23.7, 16.1, nil, nil), (23.7, 16.9, 24.1, 16.5),
        (18.8, 18.2, nil, nil), (17.7, 19.3, 17.7, 18.2), (16.4, 24.2, nil, nil), (15.6, 24.2, 16.0, 24.6),
    ]

    static func dessiner(_ px: Int) -> NSBitmapImageRep? {
        guard let rep = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: px, pixelsHigh: px, bitsPerSample: 8, samplesPerPixel: 4,
                                         hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0),
              let ctx = NSGraphicsContext(bitmapImageRep: rep) else { return nil }
        NSGraphicsContext.saveGraphicsState()
        NSGraphicsContext.current = ctx
        let s = CGFloat(px)
        let marge = s * 0.1
        let cote = s - 2 * marge
        let carre = NSRect(x: marge, y: marge, width: cote, height: cote)
        let forme = NSBezierPath(roundedRect: carre, xRadius: cote * 0.2, yRadius: cote * 0.2)
        if px >= 64 {
            let ombre = NSShadow()
            ombre.shadowColor = NSColor.black.withAlphaComponent(0.35)
            ombre.shadowBlurRadius = s * 0.025
            ombre.shadowOffset = NSSize(width: 0, height: -s * 0.012)
            NSGraphicsContext.saveGraphicsState()
            ombre.set()
            NSColor(srgbRed: 1, green: 0.55, blue: 0.3, alpha: 1).setFill()
            forme.fill()
            NSGraphicsContext.restoreGraphicsState()
        }
        let degrade = NSGradient(starting: NSColor(srgbRed: 1, green: 0.8, blue: 0.5, alpha: 1),
                                 ending: NSColor(srgbRed: 1, green: 0.451, blue: 0.251, alpha: 1))
        degrade?.draw(in: forme, angle: -45)
        let point = { (x: CGFloat, y: CGFloat) in NSPoint(x: carre.minX + x / 32 * cote, y: carre.maxY - y / 32 * cote) }
        let chemin = NSBezierPath()
        for (i, e) in etoile.enumerated() {
            let p = point(e.0, e.1)
            if i == 0 {
                chemin.move(to: p)
            } else if let cx = e.2, let cy = e.3 {
                // courbe quadratique exprimée en cubique
                let depart = chemin.currentPoint
                let c = point(cx, cy)
                chemin.curve(to: p,
                             controlPoint1: NSPoint(x: depart.x + 2 / 3 * (c.x - depart.x), y: depart.y + 2 / 3 * (c.y - depart.y)),
                             controlPoint2: NSPoint(x: p.x + 2 / 3 * (c.x - p.x), y: p.y + 2 / 3 * (c.y - p.y)))
            } else {
                chemin.line(to: p)
            }
        }
        chemin.close()
        NSColor(srgbRed: 0.043, green: 0.043, blue: 0.051, alpha: 1).setFill()
        chemin.fill()
        NSGraphicsContext.restoreGraphicsState()
        return rep
    }

    /// Écrit les tailles d'un dossier .iconset (iconutil en fait Lumen.icns).
    static func ecrire(dans dossier: String) -> Bool {
        try? FileManager.default.createDirectory(atPath: dossier, withIntermediateDirectories: true)
        for base in [16, 32, 128, 256, 512] {
            for echelle in [1, 2] {
                let nom = "icon_\(base)x\(base)\(echelle == 2 ? "@2x" : "").png"
                guard let png = dessiner(base * echelle)?.representation(using: .png, properties: [:]) else { return false }
                do { try png.write(to: URL(fileURLWithPath: dossier + "/" + nom)) } catch { return false }
            }
        }
        return true
    }
}

// MARK: - Application

@MainActor
final class Appli: NSObject, NSApplicationDelegate, NSWindowDelegate, NSMenuDelegate, WKNavigationDelegate, WKUIDelegate,
    WKScriptMessageHandler, WKDownloadDelegate, UNUserNotificationCenterDelegate {
    let reglages = Reglages.lire()
    lazy var serveur = Serveur(reglages)
    var fenetre: NSWindow!
    var vue: WKWebView!
    var barre: NSStatusItem!
    var ligneEtat: NSMenuItem!
    var ligneDemarrage: NSMenuItem!
    var pret = false
    var ouvertAvecLaSession = false

    // MARK: Démarrage

    func applicationWillFinishLaunching(_ notification: Notification) {
        // Ouverte avec la session (élément d'ouverture) : barre des menus seulement, pas de fenêtre
        if let ev = NSAppleEventManager.shared().currentAppleEvent, ev.eventID == AEEventID(kAEOpenApplication) {
            ouvertAvecLaSession = ev.paramDescriptor(forKeyword: AEKeyword(keyAEPropData))?.enumCodeValue == OSType(keyAELaunchedAsLogInItem)
        }
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        construireMenus()
        construireBarre()
        construireFenetre()
        let centre = UNUserNotificationCenter.current()
        centre.delegate = self
        centre.requestAuthorization(options: [.alert, .sound]) { _, _ in }
        if ouvertAvecLaSession {
            NSApp.setActivationPolicy(.accessory)
        } else {
            montrer()
        }
        Task { await lancer() }
    }

    func lancer() async {
        pret = false
        ligneEtat.title = "Lumen démarre…"
        vue.loadHTMLString(Pages.attente, baseURL: nil)
        if let erreur = await serveur.demarrer() {
            ligneEtat.title = "Lumen ne répond pas"
            vue.loadHTMLString(Pages.erreur(erreur), baseURL: nil)
            return
        }
        pret = true
        ligneEtat.title = "Lumen est prêt"
        vue.load(URLRequest(url: reglages.adresse))
    }

    func montrer() {
        NSApp.setActivationPolicy(.regular)
        fenetre.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
        // La page prépare le modèle choisi si rien n'est en mémoire (src/App.tsx, réglage « dès l'ouverture »)
        if pret { vue.evaluateJavaScript("window.dispatchEvent(new Event('lumen:ouverture'))", completionHandler: nil) }
    }

    // MARK: Fenêtre

    func construireFenetre() {
        let conf = WKWebViewConfiguration()
        let contenu = WKUserContentController()
        contenu.addUserScript(WKUserScript(source: Pages.passerelle, injectionTime: .atDocumentStart, forMainFrameOnly: true))
        contenu.add(self, name: "lumen")
        conf.userContentController = contenu
        conf.websiteDataStore = .default()
        conf.mediaTypesRequiringUserActionForPlayback = [] // la voix de Lumen parle sans clic de plus
        vue = WKWebView(frame: .zero, configuration: conf)
        vue.navigationDelegate = self
        vue.uiDelegate = self
        vue.allowsBackForwardNavigationGestures = false
        vue.underPageBackgroundColor = NSColor(srgbRed: 0.043, green: 0.043, blue: 0.051, alpha: 1)
        if #available(macOS 13.3, *) { vue.isInspectable = true }

        fenetre = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 1280, height: 820),
                           styleMask: [.titled, .closable, .miniaturizable, .resizable], backing: .buffered, defer: false)
        fenetre.title = "Lumen"
        fenetre.titlebarAppearsTransparent = true
        fenetre.appearance = NSAppearance(named: .darkAqua)
        fenetre.backgroundColor = NSColor(srgbRed: 0.043, green: 0.043, blue: 0.051, alpha: 1)
        fenetre.minSize = NSSize(width: 760, height: 520)
        fenetre.isReleasedWhenClosed = false
        fenetre.tabbingMode = .disallowed
        fenetre.contentView = vue
        fenetre.delegate = self
        fenetre.center()
        fenetre.setFrameAutosaveName("Lumen")
    }

    /// Fermer la fenêtre la cache : Lumen continue dans la barre des menus (réponse en cours, modèles chargés).
    func windowShouldClose(_ sender: NSWindow) -> Bool {
        fenetre.orderOut(nil)
        NSApp.setActivationPolicy(.accessory)
        return false
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        montrer()
        return true
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { false }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        serveur.arreter()
        return .terminateNow
    }

    // MARK: Barre des menus

    func construireBarre() {
        barre = NSStatusBar.system.statusItem(withLength: NSStatusItem.squareLength)
        let image = NSImage(systemSymbolName: "sparkle", accessibilityDescription: "Lumen")
        image?.isTemplate = true
        barre.button?.image = image
        barre.button?.toolTip = "Lumen"
        let menu = NSMenu()
        menu.delegate = self
        ligneEtat = NSMenuItem(title: "Lumen démarre…", action: nil, keyEquivalent: "")
        ligneEtat.isEnabled = false
        menu.addItem(ligneEtat)
        menu.addItem(.separator())
        menu.addItem(element("Ouvrir Lumen", #selector(ouvrir)))
        menu.addItem(element("Ouvrir dans le navigateur", #selector(ouvrirNavigateur)))
        menu.addItem(.separator())
        ligneDemarrage = element("Ouvrir au démarrage du Mac", #selector(basculerDemarrage))
        menu.addItem(ligneDemarrage)
        menu.addItem(.separator())
        menu.addItem(element("Quitter Lumen", #selector(quitter), "q"))
        barre.menu = menu
    }

    func menuWillOpen(_ menu: NSMenu) {
        ligneDemarrage?.state = SMAppService.mainApp.status == .enabled ? .on : .off
    }

    func element(_ titre: String, _ action: Selector, _ touche: String = "") -> NSMenuItem {
        let e = NSMenuItem(title: titre, action: action, keyEquivalent: touche)
        e.target = self
        return e
    }

    @objc func ouvrir() { montrer() }

    @objc func ouvrirNavigateur() { NSWorkspace.shared.open(reglages.adresse) }

    @objc func basculerDemarrage() {
        let service = SMAppService.mainApp
        do {
            if service.status == .enabled {
                try service.unregister()
            } else {
                try service.register()
                if service.status == .requiresApproval { SMAppService.openSystemSettingsLoginItems() }
            }
        } catch {
            alerte("Ouverture au démarrage impossible", "macOS a refusé : \(error.localizedDescription). Vous pouvez l'ajouter dans Réglages Système → Général → Ouverture.")
        }
    }

    @objc func quitter() { NSApp.terminate(nil) }

    // MARK: Menus de l'application (raccourcis Copier, Coller… indispensables dans une page WebKit)

    func construireMenus() {
        let principal = NSMenu()
        func sousMenu(_ titre: String, _ elements: [NSMenuItem]) {
            let m = NSMenu(title: titre)
            for e in elements { m.addItem(e) }
            let porteur = NSMenuItem(title: titre, action: nil, keyEquivalent: "")
            porteur.submenu = m
            principal.addItem(porteur)
        }
        func std(_ titre: String, _ action: Selector?, _ touche: String, _ modif: NSEvent.ModifierFlags = .command) -> NSMenuItem {
            let e = NSMenuItem(title: titre, action: action, keyEquivalent: touche)
            e.keyEquivalentModifierMask = modif
            return e
        }
        sousMenu("Lumen", [
            std("À propos de Lumen", #selector(NSApplication.orderFrontStandardAboutPanel(_:)), ""),
            .separator(),
            element("Ouvrir dans le navigateur", #selector(ouvrirNavigateur)),
            .separator(),
            std("Masquer Lumen", #selector(NSApplication.hide(_:)), "h"),
            std("Masquer les autres", #selector(NSApplication.hideOtherApplications(_:)), "h", [.command, .option]),
            .separator(),
            element("Quitter Lumen", #selector(quitter), "q"),
        ])
        sousMenu("Édition", [
            std("Annuler", Selector(("undo:")), "z"),
            std("Rétablir", Selector(("redo:")), "z", [.command, .shift]),
            .separator(),
            std("Couper", #selector(NSText.cut(_:)), "x"),
            std("Copier", #selector(NSText.copy(_:)), "c"),
            std("Coller", #selector(NSText.paste(_:)), "v"),
            std("Tout sélectionner", #selector(NSText.selectAll(_:)), "a"),
        ])
        sousMenu("Présentation", [
            element("Recharger", #selector(recharger), "r"),
            .separator(),
            element("Taille réelle", #selector(zoomReel), "0"),
            element("Agrandir", #selector(zoomPlus), "+"),
            element("Réduire", #selector(zoomMoins), "-"),
            .separator(),
            std("Plein écran", #selector(NSWindow.toggleFullScreen(_:)), "f", [.command, .control]),
        ])
        sousMenu("Fenêtre", [
            std("Placer dans le Dock", #selector(NSWindow.performMiniaturize(_:)), "m"),
            std("Fermer", #selector(NSWindow.performClose(_:)), "w"),
        ])
        NSApp.mainMenu = principal
    }

    @objc func recharger() {
        if pret { vue.reload() } else { Task { await lancer() } }
    }

    @objc func zoomReel() { vue.pageZoom = 1 }
    @objc func zoomPlus() { vue.pageZoom = min(vue.pageZoom + 0.1, 2) }
    @objc func zoomMoins() { vue.pageZoom = max(vue.pageZoom - 0.1, 0.5) }

    // MARK: Messages de la page (notifications, pages d'attente)

    func userContentController(_ userContentController: WKUserContentController, didReceive message: WKScriptMessage) {
        guard let d = message.body as? [String: Any], let type = d["type"] as? String else { return }
        let centre = UNUserNotificationCenter.current()
        switch type {
        case "notification":
            let id = (d["id"] as? NSNumber)?.intValue ?? 0
            let contenu = UNMutableNotificationContent()
            contenu.title = (d["titre"] as? String) ?? "Lumen"
            contenu.body = (d["corps"] as? String) ?? ""
            contenu.sound = .default
            contenu.userInfo = ["id": id]
            let tag = (d["tag"] as? String) ?? ""
            centre.add(UNNotificationRequest(identifier: tag.isEmpty ? "lumen-\(id)" : tag, content: contenu, trigger: nil))
        case "fermer":
            if let tag = d["tag"] as? String, !tag.isEmpty { centre.removeDeliveredNotifications(withIdentifiers: [tag]) }
        case "reessayer":
            Task { await lancer() }
        case "journal":
            NSWorkspace.shared.open(URL(fileURLWithPath: reglages.journal))
        default:
            break
        }
    }

    nonisolated func userNotificationCenter(_ center: UNUserNotificationCenter, willPresent notification: UNNotification,
                                            withCompletionHandler completionHandler: @escaping (UNNotificationPresentationOptions) -> Void) {
        completionHandler([.banner, .sound])
    }

    nonisolated func userNotificationCenter(_ center: UNUserNotificationCenter, didReceive response: UNNotificationResponse,
                                            withCompletionHandler completionHandler: @escaping () -> Void) {
        let id = (response.notification.request.content.userInfo["id"] as? NSNumber)?.intValue ?? 0
        Task { @MainActor in
            self.montrer()
            self.vue.evaluateJavaScript("window.__lumenNotificationClic && window.__lumenNotificationClic(\(id))", completionHandler: nil)
        }
        completionHandler()
    }

    // MARK: Navigation : Lumen dans la fenêtre, les autres sites dans le navigateur

    func estLumen(_ url: URL) -> Bool {
        guard let hote = url.host else { return false }
        return ["127.0.0.1", "localhost"].contains(hote) && (url.port ?? 80) == (reglages.adresse.port ?? 80)
    }

    func webView(_ webView: WKWebView, decidePolicyFor navigationAction: WKNavigationAction) async -> WKNavigationActionPolicy {
        if navigationAction.shouldPerformDownload { return .download }
        guard let url = navigationAction.request.url else { return .cancel }
        // cadres intérieurs (aperçus de pages créées) et pages internes : laissés tels quels
        if navigationAction.targetFrame?.isMainFrame == false { return .allow }
        if ["about", "blob", "data"].contains(url.scheme ?? "") || estLumen(url) { return .allow }
        if ["http", "https", "mailto"].contains(url.scheme ?? "") { NSWorkspace.shared.open(url) }
        return .cancel
    }

    func webView(_ webView: WKWebView, decidePolicyFor navigationResponse: WKNavigationResponse) async -> WKNavigationResponsePolicy {
        navigationResponse.canShowMIMEType ? .allow : .download
    }

    func webView(_ webView: WKWebView, navigationAction: WKNavigationAction, didBecome download: WKDownload) {
        download.delegate = self
    }

    func webView(_ webView: WKWebView, navigationResponse: WKNavigationResponse, didBecome download: WKDownload) {
        download.delegate = self
    }

    /// Le serveur s'est arrêté pendant l'usage (mise à jour, plantage) : page d'erreur avec « Réessayer ».
    func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error) {
        guard pret else { return }
        pret = false
        ligneEtat.title = "Lumen ne répond pas"
        vue.loadHTMLString(Pages.erreur("Lumen ne répond plus (\(error.localizedDescription))."), baseURL: nil)
    }

    // MARK: Téléchargements : dans le dossier Téléchargements

    func download(_ download: WKDownload, decideDestinationUsing response: URLResponse, suggestedFilename: String) async -> URL? {
        let dossier = FileManager.default.urls(for: .downloadsDirectory, in: .userDomainMask).first
            ?? URL(fileURLWithPath: NSHomeDirectory() + "/Downloads")
        let nom = suggestedFilename.isEmpty ? "fichier" : suggestedFilename
        var cible = dossier.appendingPathComponent(nom)
        let base = cible.deletingPathExtension().lastPathComponent
        let ext = cible.pathExtension
        var n = 2
        while FileManager.default.fileExists(atPath: cible.path) {
            cible = dossier.appendingPathComponent(ext.isEmpty ? "\(base) \(n)" : "\(base) \(n).\(ext)")
            n += 1
        }
        return cible
    }

    func downloadDidFinish(_ download: WKDownload) {
        // la pile Téléchargements du Dock rebondit, comme après un téléchargement de Safari
        DistributedNotificationCenter.default().post(name: Notification.Name("com.apple.DownloadFileFinished"),
                                                     object: FileManager.default.urls(for: .downloadsDirectory, in: .userDomainMask).first?.path)
    }

    // MARK: Fenêtres de la page : fichiers joints, alertes, nouvelles fenêtres, micro

    func webView(_ webView: WKWebView, runOpenPanelWith parameters: WKOpenPanelParameters, initiatedByFrame frame: WKFrameInfo) async -> [URL]? {
        let panneau = NSOpenPanel()
        panneau.allowsMultipleSelection = parameters.allowsMultipleSelection
        panneau.canChooseDirectories = parameters.allowsDirectories
        panneau.canChooseFiles = true
        panneau.prompt = "Joindre"
        let reponse = await panneau.beginSheetModal(for: fenetre)
        return reponse == .OK ? panneau.urls : nil
    }

    func webView(_ webView: WKWebView, createWebViewWith configuration: WKWebViewConfiguration, for navigationAction: WKNavigationAction,
                 windowFeatures: WKWindowFeatures) -> WKWebView? {
        // target="_blank", window.open : les sites dans le navigateur ; une page de Lumen dans cette fenêtre
        if let url = navigationAction.request.url {
            if estLumen(url) { vue.load(navigationAction.request) } else if ["http", "https"].contains(url.scheme ?? "") { NSWorkspace.shared.open(url) }
        }
        return nil
    }

    func webView(_ webView: WKWebView, runJavaScriptAlertPanelWithMessage message: String, initiatedByFrame frame: WKFrameInfo) async {
        let a = NSAlert()
        a.messageText = message
        a.addButton(withTitle: "OK")
        _ = await a.beginSheetModal(for: fenetre)
    }

    func webView(_ webView: WKWebView, runJavaScriptConfirmPanelWithMessage message: String, initiatedByFrame frame: WKFrameInfo) async -> Bool {
        let a = NSAlert()
        a.messageText = message
        a.addButton(withTitle: "OK")
        a.addButton(withTitle: "Annuler")
        return await a.beginSheetModal(for: fenetre) == .alertFirstButtonReturn
    }

    func webView(_ webView: WKWebView, runJavaScriptTextInputPanelWithPrompt prompt: String, defaultText: String?,
                 initiatedByFrame frame: WKFrameInfo) async -> String? {
        let a = NSAlert()
        a.messageText = prompt
        let champ = NSTextField(frame: NSRect(x: 0, y: 0, width: 280, height: 24))
        champ.stringValue = defaultText ?? ""
        a.accessoryView = champ
        a.addButton(withTitle: "OK")
        a.addButton(withTitle: "Annuler")
        return await a.beginSheetModal(for: fenetre) == .alertFirstButtonReturn ? champ.stringValue : nil
    }

    /// Micro (conversation vocale) : permis pour la page de Lumen ; macOS demande l'accord la première fois.
    func webView(_ webView: WKWebView, decideMediaCapturePermissionsFor origin: WKSecurityOrigin, initiatedBy frame: WKFrameInfo,
                 type: WKMediaCaptureType) async -> WKPermissionDecision {
        ["127.0.0.1", "localhost"].contains(origin.host) ? .grant : .prompt
    }

    // MARK: Divers

    func alerte(_ titre: String, _ texte: String) {
        let a = NSAlert()
        a.messageText = titre
        a.informativeText = texte
        a.runModal()
    }
}

// MARK: - Point d'entrée

@main
enum Principal {
    @MainActor
    static func main() {
        if let i = CommandLine.arguments.firstIndex(of: "--ecrire-icone"), i + 1 < CommandLine.arguments.count {
            exit(Icone.ecrire(dans: CommandLine.arguments[i + 1]) ? 0 : 1)
        }
        let application = NSApplication.shared
        let appli = Appli()
        application.delegate = appli // référence faible : appli est gardée en vie pendant run()
        withExtendedLifetime(appli) { application.run() }
    }
}
