// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
//
// Module natif « Moteur » de Lumen mobile (côté JavaScript : src/poche/moteur.ts) : le moteur de poche (PocheC,
// mobile/poche/src/poche.c) dans l'iPhone, sans réseau.
//  - modeles : les fichiers GGUF de Documents/modeles (visibles dans l'app Fichiers : « Sur mon iPhone › Lumen »)
//  - charger / decharger : un modèle à la fois ; infos (JSON du moteur) ; experts : mémoire donnée aux experts d'un
//    modèle à experts (octets) : s'il est plus gros, ses experts restent sur la flash, lus à la demande dans ce cache
//  - encoder : BPE des morceaux pré-découpés par l'appli (les nombres passent tels quels : jetons spéciaux)
//  - generer : production en flux, un évènement « jeton » {id, texte} par jeton (texte UTF-8 complet seulement :
//    un caractère coupé entre deux jetons attend le suivant), puis les statistiques ; arreter l'interrompt
//  - memoire : mémoire occupée par l'appli (phys_footprint, ce que compte iOS) et encore disponible
// Tout le calcul passe sur une file à part : l'interface ne se fige jamais.

import Capacitor
import Foundation
import PocheC

@objc(MoteurPlugin)
public class MoteurPlugin: CAPPlugin, CAPBridgedPlugin {
    public let identifier = "MoteurPlugin"
    public let jsName = "Moteur"
    public let pluginMethods: [CAPPluginMethod] = [
        CAPPluginMethod(name: "modeles", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "charger", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "decharger", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "encoder", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "generer", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "arreter", returnType: CAPPluginReturnPromise),
        CAPPluginMethod(name: "memoire", returnType: CAPPluginReturnPromise),
    ]

    private var modele: OpaquePointer?
    private var chemin: String?
    private let file = DispatchQueue(label: "fr.nixovel.lumen.moteur", qos: .userInitiated)

    static func dossier() -> URL {
        let d = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0].appendingPathComponent("modeles")
        try? FileManager.default.createDirectory(at: d, withIntermediateDirectories: true)
        return d
    }

    private static func memoire() -> [String: Any] {
        var info = task_vm_info_data_t()
        var n = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let r = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(n)) { task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &n) }
        }
        return [
            "occupee": r == KERN_SUCCESS ? Double(info.phys_footprint) : 0,
            "disponible": Double(os_proc_available_memory()),
            "totale": Double(ProcessInfo.processInfo.physicalMemory),
        ]
    }

    @objc func memoire(_ call: CAPPluginCall) {
        call.resolve(MoteurPlugin.memoire())
    }

    @objc func modeles(_ call: CAPPluginCall) {
        let d = MoteurPlugin.dossier()
        let fichiers = (try? FileManager.default.contentsOfDirectory(at: d, includingPropertiesForKeys: [.fileSizeKey])) ?? []
        let liste: [[String: Any]] = fichiers.filter { $0.pathExtension.lowercased() == "gguf" }.sorted { $0.path < $1.path }.map {
            ["nom": $0.deletingPathExtension().lastPathComponent, "chemin": $0.path,
             "octets": Double((try? $0.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0)]
        }
        var r = MoteurPlugin.memoire()
        r["modeles"] = liste
        r["dossier"] = d.path
        r["charge"] = chemin ?? NSNull()
        call.resolve(r)
    }

    @objc func charger(_ call: CAPPluginCall) {
        guard let chemin = call.getString("chemin"), chemin.hasPrefix(MoteurPlugin.dossier().path) else {
            return call.reject("Modèle introuvable dans le dossier des modèles du téléphone")
        }
        let contexte = Int32(call.getInt("contexte") ?? 4096)
        let econome: Int32 = call.getBool("econome") ?? false ? 1 : 0
        let fils = Int32(call.getInt("fils") ?? max(2, min(6, ProcessInfo.processInfo.activeProcessorCount - 2)))
        let experts = Int64(max(0, call.getDouble("experts") ?? 0))
        file.async {
            if let m = self.modele {
                poche_fermer(m)
                self.modele = nil
                self.chemin = nil
            }
            var o = poche_options(contexte: contexte, fils: fils, econome: econome, octets_experts: experts, places_zone: 0)
            var erreur = [CChar](repeating: 0, count: 512)
            let debut = Date()
            guard let m = poche_ouvrir(chemin, &o, &erreur, erreur.count) else {
                return call.reject(String(cString: erreur))
            }
            self.modele = m
            self.chemin = chemin
            var r: [String: Any] = [:]
            if let infos = poche_infos(m), let d = String(cString: infos).data(using: .utf8),
               let o = try? JSONSerialization.jsonObject(with: d) as? [String: Any] {
                r = o
            }
            r["chargement_s"] = Date().timeIntervalSince(debut)
            r["memoire"] = MoteurPlugin.memoire()
            call.resolve(JSTypes.coerceDictionaryToJSObject(r) ?? [:])
        }
    }

    @objc func decharger(_ call: CAPPluginCall) {
        file.async {
            if let m = self.modele { poche_fermer(m) }
            self.modele = nil
            self.chemin = nil
            call.resolve()
        }
    }

    @objc func encoder(_ call: CAPPluginCall) {
        let morceaux = call.getArray("morceaux") ?? []
        file.async {
            guard let m = self.modele else { return call.reject("Aucun modèle chargé") }
            var ids: [Int] = []
            var tampon = [Int32](repeating: 0, count: 1 << 16)
            for x in morceaux {
                if let s = x as? String {
                    let octets = Array(s.utf8)
                    let k = octets.withUnsafeBufferPointer { b in
                        b.baseAddress!.withMemoryRebound(to: CChar.self, capacity: b.count) {
                            poche_encoder(m, $0, b.count, &tampon, Int32(tampon.count))
                        }
                    }
                    if k < 0 { return call.reject("Morceau trop long pour le tokeniseur") }
                    ids.append(contentsOf: tampon[0..<Int(k)].map { Int($0) })
                } else if let n = x as? NSNumber {
                    ids.append(n.intValue)
                }
            }
            call.resolve(["ids": ids])
        }
    }

    /// Le flux d'une production : octets en attente (caractère UTF-8 incomplet) et envoi des jetons à l'interface.
    private final class Flux {
        weak var plugin: MoteurPlugin?
        let modele: OpaquePointer
        var attente: [UInt8] = []
        var tampon = [CChar](repeating: 0, count: 1024)
        init(plugin: MoteurPlugin, modele: OpaquePointer) {
            self.plugin = plugin
            self.modele = modele
        }

        func recevoir(_ id: Int32) {
            let k = poche_octets(modele, id, &tampon, Int32(tampon.count))
            if k > 0 { attente.append(contentsOf: tampon[0..<Int(k)].map { UInt8(bitPattern: $0) }) }
            // garder pour plus tard une séquence UTF-8 commencée en fin de tampon
            var complet = attente.count
            var i = attente.count - 1
            var suite = 0
            while i >= 0 && suite < 3 && attente[i] & 0xC0 == 0x80 { i -= 1; suite += 1 }
            if i >= 0 {
                let o = attente[i]
                let attendu = o >= 0xF0 ? 4 : o >= 0xE0 ? 3 : o >= 0xC0 ? 2 : 1
                if attendu > 1 && attente.count - i < attendu { complet = i }
            }
            let texte = String(decoding: attente[0..<complet], as: UTF8.self)
            attente.removeFirst(complet)
            plugin?.notifyListeners("jeton", data: ["id": Int(id), "texte": texte])
        }
    }

    @objc func generer(_ call: CAPPluginCall) {
        let ids = (call.getArray("ids") ?? []).compactMap { ($0 as? NSNumber)?.int32Value }
        let arrets = (call.getArray("arrets") ?? []).compactMap { ($0 as? NSNumber)?.int32Value }
        let stable = Int32(call.getInt("stable") ?? 0)
        var e = poche_echantillonnage(
            temperature: Float(call.getDouble("temperature") ?? 0.7), top_p: Float(call.getDouble("top_p") ?? 0.8),
            top_k: Int32(call.getInt("top_k") ?? 20), min_p: Float(call.getDouble("min_p") ?? 0),
            graine: UInt64(call.getInt("graine") ?? 0), max_jetons: Int32(call.getInt("max") ?? 1024))
        file.async {
            guard let m = self.modele else { return call.reject("Aucun modèle chargé") }
            let flux = Flux(plugin: self, modele: m)
            let u = Unmanaged.passUnretained(flux).toOpaque()
            var stats = poche_stats()
            var erreur = [CChar](repeating: 0, count: 512)
            let r = ids.withUnsafeBufferPointer { pi in
                arrets.withUnsafeBufferPointer { pa in
                    poche_generer(m, pi.baseAddress, Int32(pi.count), stable, pa.baseAddress, Int32(pa.count), &e,
                                  { u, id in
                                      Unmanaged<Flux>.fromOpaque(u!).takeUnretainedValue().recevoir(id)
                                      return 0
                                  }, u, &stats, &erreur, erreur.count)
                }
            }
            withExtendedLifetime(flux) {}
            if r < 0 { return call.reject(String(cString: erreur)) }
            var sortie: [String: Any] = [
                "produits": Int(r), "jetons_prompt": Int(stats.jetons_prompt), "jetons_repris": Int(stats.jetons_repris),
                "s_prompt": stats.s_prompt, "s_production": stats.s_production,
                "experts_lus": Int(stats.experts_lus), "experts_trouves": Int(stats.experts_trouves),
                "octets_lus": Double(stats.octets_lus), "s_lecture": stats.s_lecture,
            ]
            sortie["memoire"] = MoteurPlugin.memoire()
            call.resolve(JSTypes.coerceDictionaryToJSObject(sortie) ?? [:])
        }
    }

    @objc func arreter(_ call: CAPPluginCall) {
        if let m = modele { poche_arreter(m) }
        call.resolve()
    }
}
