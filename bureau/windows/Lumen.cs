// Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
// Lumen pour Windows, en application de bureau : une icône près de l'horloge, le serveur local de Lumen lancé sans
// console, et Lumen dans sa propre fenêtre (Microsoft Edge en mode application, avec un profil à part ; sinon Chrome de
// la même façon, sinon le navigateur par défaut).
//
// Compilé par install.ps1 avec le compilateur C# du .NET Framework 4 livré avec Windows 10 et 11, sans rien télécharger.
// Ce compilateur ne connaît que C# 5 : ni $"…", ni ?., ni nameof, ni membres à corps d'expression, ni « using static »,
// ni initialiseurs de propriétés automatiques, ni « out var ».
//   csc.exe /nologo /target:winexe /codepage:65001 /out:Lumen.exe /reference:System.Windows.Forms.dll
//           /reference:System.Drawing.dll Lumen.cs
//
//   Lumen.exe                        ouvre Lumen (démarre d'abord le serveur s'il ne répond pas)
//   Lumen.exe --arriere-plan         démarre seulement le serveur, sans fenêtre (« Démarrer avec Windows »)
//   Lumen.exe --ecrire-icone <.ico>  écrit l'icône de Lumen (16 à 256 px) pour les raccourcis, puis s'arrête
//
// Serveur relancé : s'il s'arrête de lui-même (sans « Quitter Lumen ») alors que l'accès distant est activé (Réglages →
// Accès depuis le téléphone, « "actif": true » dans ~\.lumen\distant\etat.json), il est relancé 10 s plus tard, 5 fois
// en 15 min au plus. Le serveur reçoit LUMEN_BUREAU (chemin de Lumen.exe) : la page Réglages sait qu'il est suivi, et
// le raccourci « Démarrer Lumen avec Windows » (agent/demarrage.ts) vise ce programme.
//
// Fichiers, dans le dossier de Lumen.exe (%LOCALAPPDATA%\Lumen) :
//   Lumen.ini    écrit par install.ps1 : app=<dossier de l'application>, node=<dossier de node.exe> (sans lui : app\ et
//                node\ à côté de Lumen.exe, sinon le node.exe du PATH) ; port=<port du serveur> facultatif (4173 par
//                défaut ; un autre port : une instance à part, pour un second Lumen ou des essais)
//   lumen.log    journal du serveur : sa sortie, refaite à chaque lancement (comme lumen.log d'install.sh)
//   serveur.pid  le serveur lancé par l'application (numéro et heure de départ du processus) : relancée après un arrêt
//                brutal, l'application le reconnaît et peut encore l'arrêter
//   fenetre\     profil de la fenêtre de Lumen dans Edge (fenetre-chrome\ si c'est Chrome)

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Drawing.Imaging;
using System.Globalization;
using System.IO;
using System.Net;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;
using System.Windows.Forms;
using Microsoft.Win32;

// Propriétés du fichier : nom affiché par le Gestionnaire des tâches, les notifications et l'Explorateur
// (System.Reflection écrit en entier : son « using » rendrait MethodInvoker ambigu sur les .NET récents)
[assembly: System.Reflection.AssemblyTitle("Lumen")]
[assembly: System.Reflection.AssemblyDescription("Lumen — interface pour vos modèles d'IA locaux")]
[assembly: System.Reflection.AssemblyCompany("Nixovel")]
[assembly: System.Reflection.AssemblyProduct("Lumen")]
[assembly: System.Reflection.AssemblyCopyright("© 2026 Nixovel. Tous droits réservés. https://github.com/Nixovel/Ia-local")]
[assembly: System.Reflection.AssemblyVersion("1.0.0.0")]
[assembly: System.Reflection.AssemblyFileVersion("1.0.0.0")]

namespace Lumen.Bureau
{
    static class Programme
    {
        // Noms propres à la session Windows : une instance par utilisateur connecté
        const string NomVerrou = @"Local\Lumen.Bureau";
        const string NomOuvrir = @"Local\Lumen.Bureau.Ouvrir";

        [STAThread]
        static int Main(string[] args)
        {
            if (args.Length > 0 && args[0] == "--ecrire-icone")
            {
                if (args.Length < 2) return 2;
                return EcrireIcone(args[1]);
            }
            bool arrierePlan = false;
            foreach (string a in args)
                if (a == "--arriere-plan" || a == "--arrière-plan") arrierePlan = true;

            try
            {
                // Une instance par port : celle du port par défaut garde les noms d'avant
                int port = Reglages.Lire(Path.GetDirectoryName(Application.ExecutablePath)).Port;
                string suffixe = port == Reglages.PortDefaut ? "" : "." + port.ToString(CultureInfo.InvariantCulture);
                // L'événement d'abord, le verrou ensuite : une deuxième instance trouve toujours l'événement de la première
                using (EventWaitHandle ouvrir = new EventWaitHandle(false, EventResetMode.AutoReset, NomOuvrir + suffixe))
                {
                    bool premiere;
                    using (Mutex verrou = new Mutex(true, NomVerrou + suffixe, out premiere))
                    {
                        if (!premiere)
                        {
                            // Lumen tourne déjà : c'est lui qui rouvre sa fenêtre. Ce processus-ci vient d'être lancé par
                            // l'utilisateur (raccourci) : il peut céder le premier plan à l'autre. Au démarrage de
                            // Windows (--arriere-plan), rien à faire.
                            if (!arrierePlan)
                            {
                                Natif.AllowSetForegroundWindow(Natif.ASFW_ANY);
                                ouvrir.Set();
                            }
                            return 0;
                        }
                        try { Natif.SetProcessDPIAware(); }
                        catch (Exception) { } // icône nette près de l'horloge quand l'affichage est agrandi
                        Application.EnableVisualStyles();
                        Application.SetCompatibleTextRenderingDefault(false);
                        Application.SetUnhandledExceptionMode(UnhandledExceptionMode.CatchException);
                        Application.ThreadException += delegate(object s, ThreadExceptionEventArgs e)
                        {
                            MessageBox.Show("Erreur inattendue dans Lumen : " + e.Exception.Message, "Lumen", MessageBoxButtons.OK, MessageBoxIcon.Error);
                        };
                        Application.Run(new Appli(ouvrir, arrierePlan, port));
                        verrou.ReleaseMutex();
                    }
                }
            }
            catch (Exception e)
            {
                MessageBox.Show("Lumen ne peut pas démarrer : " + e.Message, "Lumen", MessageBoxButtons.OK, MessageBoxIcon.Error);
                return 1;
            }
            return 0;
        }

        static int EcrireIcone(string chemin)
        {
            try
            {
                string complet = Path.GetFullPath(chemin);
                string dossier = Path.GetDirectoryName(complet);
                if (!string.IsNullOrEmpty(dossier)) Directory.CreateDirectory(dossier);
                File.WriteAllBytes(complet, Icone.Fichier(Icone.TaillesFichier));
                return 0;
            }
            catch (Exception)
            {
                return 1;
            }
        }
    }

    // L'icône près de l'horloge, son menu, le serveur et la fenêtre
    sealed class Appli : ApplicationContext
    {
        const string TitreFenetre = "Lumen"; // <title> d'index.html : le titre de la fenêtre en mode application
        const int AttenteMs = 30000; // le serveur a 30 s pour répondre
        const string CleDemarrage = @"Software\Microsoft\Windows\CurrentVersion\Run";
        const string ValeurDemarrage = "Lumen";
        // Même raccourci que « Démarrer Lumen avec Windows » des Réglages (agent/demarrage.ts) : une seule option
        const string RaccourciDemarrage = "Lumen.lnk";
        // Relance du serveur arrêté de lui-même pendant l'accès distant : 10 s après, 5 fois en 15 min au plus
        const int RelanceMs = 10000;
        const int RelancesMax = 5;
        static readonly TimeSpan RelancesFenetre = TimeSpan.FromMinutes(15);

        readonly string adresse; // http://127.0.0.1:4173 (port= de Lumen.ini)
        readonly int port;
        readonly string dossierLumen; // dossier de Lumen.exe : %LOCALAPPDATA%\Lumen
        readonly string journal;
        readonly string fichierPid;
        readonly EventWaitHandle ouvrir;
        readonly Control ui; // fil de l'interface : les autres fils y renvoient leur travail (BeginInvoke)
        readonly Icon iconeLumen;
        readonly NotifyIcon icone;
        readonly ToolStripMenuItem itemDemarrage;

        // « serveur » et « quitte » sont lus par le fil de démarrage : toujours sous ce verrou
        readonly object verrou = new object();
        Process serveur; // serveur lancé par cette application (cmd.exe, puis node.exe et le moteur), sinon null
        bool quitte; // « Quitter Lumen » choisi : plus rien ne démarre
        bool garderJournal; // relance automatique : le journal continue (il dit pourquoi le serveur s'est arrêté)

        // Fil de l'interface seulement
        bool enDemarrage;
        MethodInvoker apresDemarrage; // à faire dès que le serveur répond : ouvrir la fenêtre, ou le navigateur
        Process fenetre; // navigateur en mode application lancé par cette application
        DateTime derniereOuverture = DateTime.MinValue;
        readonly List<DateTime> relances = new List<DateTime>(); // relances automatiques récentes
        System.Windows.Forms.Timer minuterieRelance;
        bool relanceEnCours; // le démarrage en cours est une relance automatique : une bulle plutôt qu'un message bloquant

        public Appli(EventWaitHandle ouvrir, bool arrierePlan, int port)
        {
            this.ouvrir = ouvrir;
            this.port = port;
            adresse = "http://127.0.0.1:" + port.ToString(CultureInfo.InvariantCulture);
            dossierLumen = Path.GetDirectoryName(Application.ExecutablePath);
            journal = Path.Combine(dossierLumen, "lumen.log");
            fichierPid = Path.Combine(dossierLumen, "serveur.pid");

            ui = new Control();
            IntPtr poignee = ui.Handle; // crée la fenêtre invisible qui reçoit les BeginInvoke des autres fils
            GC.KeepAlive(poignee);

            iconeLumen = Icone.PourEcran();

            ContextMenuStrip menu = new ContextMenuStrip();
            ToolStripMenuItem itemOuvrir = new ToolStripMenuItem("Ouvrir Lumen");
            itemOuvrir.Font = new Font(itemOuvrir.Font, FontStyle.Bold); // action du double-clic
            itemOuvrir.Click += delegate { OuvrirFenetre(); };
            ToolStripMenuItem itemNavigateur = new ToolStripMenuItem("Ouvrir dans le navigateur");
            itemNavigateur.Click += delegate { OuvrirNavigateur(); };
            itemDemarrage = new ToolStripMenuItem("Démarrer avec Windows");
            itemDemarrage.Click += delegate { BasculerDemarrage(); };
            ToolStripMenuItem itemQuitter = new ToolStripMenuItem("Quitter Lumen");
            itemQuitter.Click += delegate { Quitter(); };
            menu.Items.Add(itemOuvrir);
            menu.Items.Add(itemNavigateur);
            menu.Items.Add(itemDemarrage);
            menu.Items.Add(new ToolStripSeparator());
            menu.Items.Add(itemQuitter);
            menu.Opening += delegate { itemDemarrage.Checked = DemarrageActif(); };

            icone = new NotifyIcon();
            icone.Icon = iconeLumen;
            icone.Text = "Lumen";
            icone.ContextMenuStrip = menu;
            icone.MouseDoubleClick += delegate(object s, MouseEventArgs e)
            {
                if (e.Button == MouseButtons.Left) OuvrirFenetre();
            };
            icone.Visible = true;

            // Serveur laissé par une instance précédente arrêtée brutalement : il reste le nôtre
            serveur = ServeurDejaLance();

            // Relance de Lumen.exe (raccourci) pendant qu'il tourne : l'autre instance le signale ici
            Thread veille = new Thread(Veiller);
            veille.IsBackground = true;
            veille.Name = "Lumen : relance";
            veille.Start();

            if (arrierePlan) Demarrer(null);
            else Demarrer(LancerFenetre);
        }

        // ── Fils et interface ────────────────────────────────────────────────────

        void SurUi(MethodInvoker action)
        {
            try { ui.BeginInvoke(action); }
            catch (InvalidOperationException) { } // fermeture en cours : la fenêtre invisible n'existe plus
        }

        void Veiller()
        {
            while (true)
            {
                try { ouvrir.WaitOne(); }
                catch (ObjectDisposedException) { return; }
                SurUi(OuvrirFenetre);
            }
        }

        // Message toujours visible : son propriétaire, invisible, est au premier plan
        DialogResult Avertir(string texte, MessageBoxButtons boutons, MessageBoxIcon genre)
        {
            using (Form proprietaire = new Form())
            {
                proprietaire.Text = "Lumen";
                proprietaire.Icon = iconeLumen;
                proprietaire.ShowInTaskbar = false;
                proprietaire.FormBorderStyle = FormBorderStyle.None;
                proprietaire.StartPosition = FormStartPosition.CenterScreen;
                proprietaire.Size = new Size(1, 1);
                proprietaire.Opacity = 0;
                proprietaire.TopMost = true;
                proprietaire.Show();
                proprietaire.Activate();
                return MessageBox.Show(proprietaire, texte, "Lumen", boutons, genre);
            }
        }

        // ── Démarrage du serveur ─────────────────────────────────────────────────

        void OuvrirFenetre()
        {
            Demarrer(LancerFenetre);
        }

        void OuvrirNavigateur()
        {
            Demarrer(OuvrirAdresse);
        }

        // Le serveur répond-il ? Sinon il est lancé (caché), puis attendu. « ensuite » : ce qu'il faut faire dès qu'il
        // répond (null : rien, c'est le démarrage avec Windows).
        void Demarrer(MethodInvoker ensuite)
        {
            if (quitte) return;
            if (ensuite != null) apresDemarrage = ensuite;
            if (enDemarrage) return; // déjà en cours : la nouvelle demande sera faite à la fin
            enDemarrage = true;
            Thread fil = new Thread(Preparer);
            fil.IsBackground = true;
            fil.Name = "Lumen : démarrage du serveur";
            fil.Start();
        }

        // Fil à part (les requêtes HTTP ne bloquent pas le menu)
        void Preparer()
        {
            bool pret = false;
            string erreur = null;
            bool voirJournal = false;
            try
            {
                pret = Repond(2000);
                if (!pret)
                {
                    SurUi(delegate { if (!quitte) icone.Text = "Lumen démarre…"; });
                    erreur = LancerServeurSiBesoin();
                    if (erreur == null)
                    {
                        voirJournal = true;
                        Stopwatch chrono = Stopwatch.StartNew();
                        bool bulle = false;
                        while (chrono.ElapsedMilliseconds < AttenteMs)
                        {
                            Thread.Sleep(500);
                            if (Repond(2000))
                            {
                                pret = true;
                                break;
                            }
                            Process p;
                            lock (verrou) p = serveur;
                            if (p == null || Termine(p))
                            {
                                pret = Repond(2000); // un autre serveur a peut-être pris la place entre-temps
                                if (!pret) erreur = "Le serveur de Lumen s'est arrêté pendant son démarrage.";
                                break;
                            }
                            if (!bulle && chrono.ElapsedMilliseconds > 2500)
                            {
                                bulle = true; // démarrage lent : on le dit une fois
                                SurUi(BulleDemarrage);
                            }
                        }
                        if (!pret && erreur == null) erreur = "Le serveur de Lumen ne répond pas après " + (AttenteMs / 1000) + " secondes.";
                    }
                }
            }
            catch (Exception e)
            {
                erreur = "Erreur au démarrage du serveur de Lumen : " + e.Message;
            }
            bool ok = pret;
            string message = erreur;
            bool journalUtile = voirJournal;
            SurUi(delegate { FinDemarrage(ok, message, journalUtile); });
        }

        void BulleDemarrage()
        {
            if (quitte || !enDemarrage || apresDemarrage == null) return;
            icone.ShowBalloonTip(5000, "Lumen démarre…", "Lumen s'ouvrira dès que son serveur sera prêt.", ToolTipIcon.Info);
        }

        void FinDemarrage(bool pret, string erreur, bool voirJournal)
        {
            enDemarrage = false;
            MethodInvoker ensuite = apresDemarrage;
            apresDemarrage = null;
            bool relance = relanceEnCours;
            relanceEnCours = false;
            lock (verrou) garderJournal = false;
            if (quitte) return;
            if (pret)
            {
                icone.Text = "Lumen";
                if (ensuite != null) ensuite();
                return;
            }
            icone.Text = "Lumen : le serveur ne répond pas";
            if (erreur == null) erreur = "Le serveur de Lumen ne répond pas.";
            // Relance automatique (personne devant l'écran, peut-être) : pas de message à fermer, un nouvel essai plus tard
            // dans la même limite (5 en 15 min), puis une bulle
            if (relance && ensuite == null)
            {
                PlanifierRelance("relance impossible (" + Regex.Replace(erreur, @"\s+", " ").Trim().TrimEnd('.') + ")");
                return;
            }
            if (!voirJournal)
            {
                Avertir(erreur, MessageBoxButtons.OK, MessageBoxIcon.Warning);
                return;
            }
            string texte = erreur + "\n\nLe journal du serveur en dit plus :\n" + journal + "\n\nOuvrir le journal ?";
            if (Avertir(texte, MessageBoxButtons.YesNo, MessageBoxIcon.Warning) == DialogResult.Yes) OuvrirJournal();
        }

        // Lance le serveur s'il n'est pas déjà en train de démarrer ; rend un message d'erreur, ou null (fil de démarrage)
        string LancerServeurSiBesoin()
        {
            Reglages r = Reglages.Lire(dossierLumen);
            string probleme = r.Probleme();
            if (probleme != null) return probleme;
            lock (verrou)
            {
                if (quitte) return "Lumen se ferme.";
                if (serveur != null && !Termine(serveur)) return null; // lancé par nous, il démarre encore
                if (serveur != null)
                {
                    serveur.Dispose();
                    serveur = null;
                }
                // Journal refait à chaque lancement (sauf une relance automatique : la fin du précédent dit pourquoi le
                // serveur s'est arrêté) ; UTF-8 avec BOM, pour que le Bloc-notes lise en UTF-8 la sortie de node
                string quand = DateTime.Now.ToString("yyyy-MM-dd HH:mm:ss", CultureInfo.InvariantCulture);
                try
                {
                    if (garderJournal) File.AppendAllText(journal, Environment.NewLine + "Lumen.exe : relance automatique du serveur de Lumen, le " + quand + Environment.NewLine, new UTF8Encoding(false));
                    else File.WriteAllText(journal, "Lumen.exe : démarrage du serveur de Lumen, le " + quand + Environment.NewLine, new UTF8Encoding(true));
                }
                catch (Exception) { } // journal pris : le serveur s'y ajoutera quand même

                // La commande de lumen.ps1 (même node.exe, en tête du PATH ; même dossier) ; cmd.exe envoie sa sortie au
                // journal. Aucune console : CreateNoWindow, dont héritent node.exe et le moteur qu'il lance.
                ProcessStartInfo psi = new ProcessStartInfo(Path.Combine(Environment.SystemDirectory, "cmd.exe"));
                psi.Arguments = "/d /s /c \"\"" + Path.Combine(r.Node, "node.exe") +
                    "\" node_modules/vite/bin/vite.js preview --host 127.0.0.1 --port " + port.ToString(CultureInfo.InvariantCulture) +
                    " --strictPort >> \"" + journal + "\" 2>&1\"";
                psi.WorkingDirectory = r.App;
                psi.UseShellExecute = false;
                psi.CreateNoWindow = true;
                psi.WindowStyle = ProcessWindowStyle.Hidden;
                string chemin = psi.EnvironmentVariables["PATH"];
                psi.EnvironmentVariables["PATH"] = r.Node + ";" + (chemin ?? "");
                psi.EnvironmentVariables["NO_COLOR"] = "1"; // vite colore toujours sous Windows : journal sans codes ANSI
                // Le serveur sait qu'il est suivi par cette application (relancé s'il s'arrête), et où elle est
                psi.EnvironmentVariables["LUMEN_BUREAU"] = Application.ExecutablePath;
                try
                {
                    serveur = Process.Start(psi);
                }
                catch (Exception e)
                {
                    return "Le serveur de Lumen n'a pas pu être lancé : " + e.Message;
                }
                Surveiller(serveur);
                try
                {
                    File.WriteAllText(fichierPid, serveur.Id.ToString(CultureInfo.InvariantCulture) + " " +
                        serveur.StartTime.ToUniversalTime().Ticks.ToString(CultureInfo.InvariantCulture), Encoding.ASCII);
                }
                catch (Exception) { }
            }
            return null;
        }

        void Surveiller(Process p)
        {
            try
            {
                p.EnableRaisingEvents = true;
                p.Exited += delegate
                {
                    SurUi(delegate { ServeurArrete(p); });
                };
            }
            catch (Exception) { }
        }

        // Le serveur s'est arrêté sans « Quitter Lumen » (plantage, processus tué) : relancé si l'accès distant est activé,
        // pour que le téléphone ou le Mac le retrouvent sans personne devant l'écran (fil de l'interface)
        void ServeurArrete(Process p)
        {
            if (quitte) return;
            lock (verrou)
                if (serveur != p) return; // déjà remplacé
            if (enDemarrage) return; // pendant un démarrage : Preparer le voit, FinDemarrage décide
            PlanifierRelance("le serveur s'est arrêté de lui-même (code " + CodeDeSortie(p) + ")");
        }

        // Relance dans 10 s si l'accès distant est activé, 5 fois en 15 min au plus (une relance qui échoue compte aussi) ;
        // chaque décision est notée dans le journal (fil de l'interface)
        void PlanifierRelance(string raison)
        {
            if (quitte) return;
            string quand = DateTime.Now.ToString("yyyy-MM-dd HH:mm:ss", CultureInfo.InvariantCulture);
            if (!AccesDistantActif())
            {
                icone.Text = "Lumen : serveur arrêté";
                Journaliser("Lumen.exe : " + raison + ", le " + quand + " ; accès distant désactivé : pas de relance.");
                return;
            }
            DateTime maintenant = DateTime.UtcNow;
            relances.RemoveAll(delegate(DateTime t) { return maintenant - t > RelancesFenetre; });
            if (relances.Count >= RelancesMax)
            {
                icone.Text = "Lumen : serveur arrêté";
                Journaliser("Lumen.exe : " + raison + ", le " + quand + " ; " + RelancesMax + " relances en " +
                    RelancesFenetre.TotalMinutes + " min : plus de relance automatique.");
                icone.ShowBalloonTip(15000, "Lumen : serveur arrêté",
                    Court("Le serveur de Lumen s'arrête sans cesse : il n'est plus relancé. Journal : " + journal), ToolTipIcon.Warning);
                return;
            }
            relances.Add(maintenant);
            icone.Text = "Lumen : relance du serveur…";
            Journaliser("Lumen.exe : " + raison + ", le " + quand + " ; accès distant activé : relance dans " + (RelanceMs / 1000) + " s.");
            if (minuterieRelance == null)
            {
                minuterieRelance = new System.Windows.Forms.Timer();
                minuterieRelance.Interval = RelanceMs;
                minuterieRelance.Tick += delegate
                {
                    minuterieRelance.Stop();
                    if (quitte) return;
                    relanceEnCours = true;
                    lock (verrou) garderJournal = true;
                    Demarrer(null); // rien si un autre serveur répond déjà (« lumen » dans un terminal, par exemple)
                };
            }
            minuterieRelance.Stop();
            minuterieRelance.Start();
        }

        static string CodeDeSortie(Process p)
        {
            try { return p.ExitCode.ToString(CultureInfo.InvariantCulture); }
            catch (Exception) { return "?"; } // serveur repris d'une instance précédente : code inconnu
        }

        // Accès distant activé dans les Réglages : « "actif": true » dans <LUMEN_ETAT_DIR, sinon ~\.lumen>\distant\etat.json
        // (écrit par agent/distant.ts)
        static bool AccesDistantActif()
        {
            try
            {
                string profil = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
                string dossier = Environment.GetEnvironmentVariable("LUMEN_ETAT_DIR");
                if (string.IsNullOrEmpty(dossier)) dossier = Path.Combine(profil, ".lumen");
                else if (dossier == "~" || dossier.StartsWith("~/") || dossier.StartsWith(@"~\")) dossier = profil + dossier.Substring(1);
                string texte = File.ReadAllText(Path.Combine(Path.Combine(dossier, "distant"), "etat.json"), Encoding.UTF8);
                return Regex.IsMatch(texte, "\"actif\"\\s*:\\s*true");
            }
            catch (Exception)
            {
                return false; // pas d'état : l'accès n'a jamais été activé
            }
        }

        void Journaliser(string ligne)
        {
            try { File.AppendAllText(journal, ligne + Environment.NewLine, new UTF8Encoding(false)); }
            catch (Exception) { }
        }

        // Texte d'une bulle : Windows en coupe la fin au-delà de 255 caractères
        static string Court(string texte)
        {
            return texte.Length <= 250 ? texte : texte.Substring(0, 249) + "…";
        }

        // serveur.pid : le serveur lancé par une instance précédente, s'il tourne encore (même numéro, même heure de
        // départ : jamais un autre processus qui aurait repris son numéro)
        Process ServeurDejaLance()
        {
            Process p = null;
            try
            {
                if (!File.Exists(fichierPid)) return null;
                string[] champs = File.ReadAllText(fichierPid).Trim().Split(' ');
                int pid;
                long depart;
                if (champs.Length == 2
                    && int.TryParse(champs[0], NumberStyles.Integer, CultureInfo.InvariantCulture, out pid)
                    && long.TryParse(champs[1], NumberStyles.Integer, CultureInfo.InvariantCulture, out depart))
                {
                    p = Process.GetProcessById(pid);
                    if (!p.HasExited && Math.Abs(p.StartTime.ToUniversalTime().Ticks - depart) < TimeSpan.TicksPerSecond)
                    {
                        Surveiller(p);
                        return p;
                    }
                }
            }
            catch (Exception) { } // processus disparu, ou fichier illisible
            if (p != null) p.Dispose();
            Supprimer(fichierPid);
            return null;
        }

        // Réponse HTTP correcte de http://127.0.0.1:4173 (comme la fonction Up de lumen.ps1)
        bool Repond(int ms)
        {
            try
            {
                HttpWebRequest requete = (HttpWebRequest)WebRequest.Create(adresse + "/");
                requete.Proxy = null; // jamais de proxy pour 127.0.0.1 (ni sa détection, qui peut prendre des secondes)
                requete.Timeout = ms;
                requete.ReadWriteTimeout = ms;
                requete.AllowAutoRedirect = false;
                requete.KeepAlive = false;
                using (WebResponse reponse = requete.GetResponse()) return true;
            }
            catch (Exception)
            {
                return false; // refusé, délai dépassé, ou erreur HTTP
            }
        }

        // ── Fenêtre ──────────────────────────────────────────────────────────────

        // Fenêtres de Lumen déjà ouvertes : celles du navigateur lancé par cette application et, au cas où il aurait
        // confié la fenêtre à un autre processus (profil déjà ouvert, Edge qui quitte les droits d'administrateur), les
        // fenêtres d'Edge ou de Chrome en mode application titrées « Lumen » (une fenêtre ordinaire finit par « - Microsoft
        // Edge » ou « - Google Chrome »)
        List<IntPtr> FenetresLumen()
        {
            int pid = fenetre != null && !Termine(fenetre) ? fenetre.Id : 0;
            return Natif.Fenetres(pid, TitreFenetre);
        }

        void LancerFenetre()
        {
            if (quitte) return;
            // Déjà ouverte : ramenée au premier plan plutôt qu'une deuxième fenêtre
            List<IntPtr> fenetres = FenetresLumen();
            if (fenetres.Count > 0)
            {
                Natif.AuPremierPlan(fenetres[0]);
                return;
            }
            // Double-clic répété : Edge met une à deux secondes à montrer la fenêtre qu'il vient d'ouvrir
            if (DateTime.UtcNow - derniereOuverture < TimeSpan.FromSeconds(3)) return;
            string profil;
            string navigateur = NavigateurApplication(out profil);
            if (navigateur == null)
            {
                OuvrirAdresse(); // ni Edge ni Chrome : un onglet du navigateur par défaut
                return;
            }
            try
            {
                ProcessStartInfo psi = new ProcessStartInfo(navigateur,
                    "--app=" + adresse + " --user-data-dir=\"" + profil + "\" --no-first-run --no-default-browser-check");
                psi.UseShellExecute = false;
                psi.WorkingDirectory = Path.GetDirectoryName(navigateur);
                Natif.AllowSetForegroundWindow(Natif.ASFW_ANY); // la nouvelle fenêtre peut passer devant
                Process p = Process.Start(psi);
                derniereOuverture = DateTime.UtcNow;
                // Profil déjà ouvert : le nouveau processus confie la fenêtre au premier et s'arrête ; on garde le premier
                if (fenetre == null || Termine(fenetre))
                {
                    if (fenetre != null) fenetre.Dispose();
                    fenetre = p;
                }
                else if (p != null)
                {
                    p.Dispose();
                }
            }
            catch (Exception)
            {
                OuvrirAdresse();
            }
        }

        // Edge, sinon Chrome, chacun avec son profil (jamais le même : leurs profils ne se mélangent pas)
        string NavigateurApplication(out string profil)
        {
            string edge = CheminApplication("msedge.exe", @"Microsoft\Edge\Application\msedge.exe");
            if (edge != null)
            {
                profil = Path.Combine(dossierLumen, "fenetre");
                return edge;
            }
            profil = Path.Combine(dossierLumen, "fenetre-chrome");
            return CheminApplication("chrome.exe", @"Google\Chrome\Application\chrome.exe");
        }

        // Registre (App Paths, de la machine puis de l'utilisateur, vues 64 et 32 bits), puis les dossiers d'installation
        static string CheminApplication(string exe, string relatif)
        {
            string cle = @"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\" + exe;
            foreach (RegistryHive ruche in new RegistryHive[] { RegistryHive.LocalMachine, RegistryHive.CurrentUser })
                foreach (RegistryView vue in new RegistryView[] { RegistryView.Registry64, RegistryView.Registry32 })
                {
                    string chemin = LireCheminRegistre(ruche, vue, cle);
                    if (chemin != null) return chemin;
                }
            string[] racines =
            {
                Environment.GetEnvironmentVariable("ProgramFiles(x86)"),
                Environment.GetEnvironmentVariable("ProgramFiles"),
                Environment.GetEnvironmentVariable("ProgramW6432"),
                Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
            };
            foreach (string racine in racines)
            {
                if (string.IsNullOrEmpty(racine)) continue;
                string chemin = Path.Combine(racine, relatif);
                if (File.Exists(chemin)) return chemin;
            }
            return null;
        }

        static string LireCheminRegistre(RegistryHive ruche, RegistryView vue, string cle)
        {
            try
            {
                using (RegistryKey racine = RegistryKey.OpenBaseKey(ruche, vue))
                using (RegistryKey k = racine.OpenSubKey(cle))
                {
                    if (k == null) return null;
                    string valeur = k.GetValue(null) as string; // valeur par défaut : le chemin du programme
                    if (string.IsNullOrEmpty(valeur)) return null;
                    valeur = Environment.ExpandEnvironmentVariables(valeur.Trim().Trim('"'));
                    return File.Exists(valeur) ? valeur : null;
                }
            }
            catch (Exception)
            {
                return null;
            }
        }

        void OuvrirAdresse()
        {
            if (quitte) return;
            try
            {
                Natif.AllowSetForegroundWindow(Natif.ASFW_ANY);
                ProcessStartInfo psi = new ProcessStartInfo(adresse);
                psi.UseShellExecute = true; // navigateur par défaut
                using (Process.Start(psi)) { }
            }
            catch (Exception e)
            {
                Avertir("Impossible d'ouvrir le navigateur : " + e.Message + "\n\nAdresse de Lumen : " + adresse,
                    MessageBoxButtons.OK, MessageBoxIcon.Warning);
            }
        }

        void OuvrirJournal()
        {
            try
            {
                using (Process.Start(Path.Combine(Environment.SystemDirectory, "notepad.exe"), "\"" + journal + "\"")) { }
            }
            catch (Exception) { }
        }

        // ── Démarrer avec Windows ────────────────────────────────────────────────

        // Coché si Lumen démarre avec Windows d'une façon ou de l'autre : valeur Run posée ici, ou raccourci du dossier
        // Démarrage posé par les Réglages (« Démarrer Lumen avec Windows », agent/demarrage.ts)
        static bool DemarrageActif()
        {
            return RegistreDemarrage() || File.Exists(CheminRaccourciDemarrage());
        }

        static bool RegistreDemarrage()
        {
            try
            {
                using (RegistryKey k = Registry.CurrentUser.OpenSubKey(CleDemarrage))
                    return k != null && k.GetValue(ValeurDemarrage) != null;
            }
            catch (Exception)
            {
                return false;
            }
        }

        static string CheminRaccourciDemarrage()
        {
            try { return Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.Startup), RaccourciDemarrage); }
            catch (Exception) { return ""; }
        }

        // HKCU\…\Run, valeur « Lumen » : serveur seulement à l'ouverture de session (--arriere-plan), sans fenêtre. Décocher
        // retire aussi le raccourci des Réglages : c'est la même option
        void BasculerDemarrage()
        {
            try
            {
                bool actif = DemarrageActif();
                using (RegistryKey k = Registry.CurrentUser.CreateSubKey(CleDemarrage))
                {
                    if (actif) k.DeleteValue(ValeurDemarrage, false);
                    else k.SetValue(ValeurDemarrage, "\"" + Application.ExecutablePath + "\" --arriere-plan", RegistryValueKind.String);
                }
                if (actif)
                {
                    string raccourci = CheminRaccourciDemarrage();
                    if (raccourci.Length > 0 && File.Exists(raccourci)) File.Delete(raccourci);
                }
            }
            catch (Exception e)
            {
                Avertir("Impossible de modifier le démarrage avec Windows : " + e.Message, MessageBoxButtons.OK, MessageBoxIcon.Warning);
            }
            itemDemarrage.Checked = DemarrageActif();
        }

        // ── Quitter ──────────────────────────────────────────────────────────────

        void Quitter()
        {
            if (quitte) return;
            Process p;
            lock (verrou)
            {
                quitte = true;
                p = serveur;
                serveur = null;
            }
            if (minuterieRelance != null) minuterieRelance.Stop();
            icone.Visible = false;
            if (p != null && !Termine(p))
            {
                FermerFenetre(); // sa page ne servirait plus à rien
                Cursor.Current = Cursors.WaitCursor;
                ArreterArbre(p);
                Supprimer(fichierPid);
            }
            else
            {
                if (p != null) Supprimer(fichierPid);
                if (Repond(1500))
                    Avertir("Le serveur de Lumen n'a pas été lancé par cette application (par exemple par la commande « lumen » " +
                        "dans un terminal) : il continue de tourner.\n\nPour l'arrêter, fermez la fenêtre dans laquelle il tourne.",
                        MessageBoxButtons.OK, MessageBoxIcon.Information);
            }
            if (p != null) p.Dispose();
            if (fenetre != null) fenetre.Dispose();
            icone.Dispose();
            ExitThread();
        }

        void FermerFenetre()
        {
            foreach (IntPtr f in FenetresLumen()) Natif.Fermer(f);
        }

        // « taskkill /T » : tout l'arbre (cmd.exe, node.exe, le moteur Python qu'il a lancé). D'abord sans /F, puis avec /F
        // s'il vit encore quelques secondes plus tard (un serveur sans fenêtre n'obéit qu'au second).
        static void ArreterArbre(Process p)
        {
            Taskkill(p.Id, false);
            if (Attendre(p, 3000)) return;
            Taskkill(p.Id, true);
            Attendre(p, 5000);
        }

        static void Taskkill(int pid, bool forcer)
        {
            try
            {
                ProcessStartInfo psi = new ProcessStartInfo(Path.Combine(Environment.SystemDirectory, "taskkill.exe"),
                    "/PID " + pid.ToString(CultureInfo.InvariantCulture) + " /T" + (forcer ? " /F" : ""));
                psi.UseShellExecute = false;
                psi.CreateNoWindow = true;
                using (Process t = Process.Start(psi)) t.WaitForExit(15000);
            }
            catch (Exception) { }
        }

        static bool Termine(Process p)
        {
            try { return p.HasExited; }
            catch (Exception) { return true; }
        }

        static bool Attendre(Process p, int ms)
        {
            try { return p.WaitForExit(ms); }
            catch (Exception) { return true; }
        }

        static void Supprimer(string fichier)
        {
            try { File.Delete(fichier); }
            catch (Exception) { }
        }
    }

    // Où sont l'application et node.exe : Lumen.ini (écrit par install.ps1), sinon à côté de Lumen.exe, sinon le PATH
    sealed class Reglages
    {
        public const int PortDefaut = 4173;
        public string App; // dossier de l'application (package.json, node_modules, dist)
        public string Node; // dossier de node.exe, ou null s'il est introuvable
        public int Port; // port du serveur de Lumen (port=, 4173 par défaut)

        public static Reglages Lire(string dossierLumen)
        {
            string app = null, node = null;
            int port = PortDefaut;
            string ini = Path.Combine(dossierLumen, "Lumen.ini");
            try
            {
                if (File.Exists(ini))
                    foreach (string brute in File.ReadAllLines(ini, Encoding.UTF8))
                    {
                        string ligne = brute.Trim();
                        if (ligne.Length == 0 || ligne[0] == '#' || ligne[0] == ';') continue;
                        int egal = ligne.IndexOf('=');
                        if (egal <= 0) continue;
                        string cle = ligne.Substring(0, egal).Trim().ToLowerInvariant();
                        string valeur = ligne.Substring(egal + 1).Trim();
                        if (cle == "app") app = valeur;
                        else if (cle == "node") node = valeur;
                        else if (cle == "port")
                        {
                            int p;
                            if (int.TryParse(valeur, NumberStyles.None, CultureInfo.InvariantCulture, out p) && p > 1023 && p < 65536) port = p;
                        }
                    }
            }
            catch (Exception) { } // illisible : valeurs par défaut
            Reglages r = new Reglages();
            r.App = string.IsNullOrEmpty(app) ? Path.Combine(dossierLumen, "app") : app;
            r.Node = TrouverNode(node, dossierLumen);
            r.Port = port;
            return r;
        }

        static string TrouverNode(string prefere, string dossierLumen)
        {
            List<string> dossiers = new List<string>();
            if (!string.IsNullOrEmpty(prefere)) dossiers.Add(prefere);
            dossiers.Add(Path.Combine(dossierLumen, "node"));
            string path = Environment.GetEnvironmentVariable("PATH");
            if (path != null)
                foreach (string d in path.Split(';'))
                {
                    string dossier = d.Trim().Trim('"');
                    if (dossier.Length > 0) dossiers.Add(dossier);
                }
            foreach (string dossier in dossiers)
            {
                try
                {
                    if (File.Exists(Path.Combine(dossier, "node.exe"))) return dossier;
                }
                catch (ArgumentException) { } // caractère interdit dans un dossier du PATH
            }
            return null;
        }

        // Ce qui empêche de lancer le serveur, ou null
        public string Probleme()
        {
            const string relancer = "\n\nRelancez l'installation de Lumen (« lumen update » dans un terminal).";
            if (Node == null) return "Node.js est introuvable (ni dans Lumen.ini, ni à côté de Lumen.exe, ni dans le PATH)." + relancer;
            string vite = Path.Combine(App, @"node_modules\vite\bin\vite.js");
            if (!File.Exists(vite)) return "Lumen est introuvable ou incomplet : " + vite + " n'existe pas." + relancer;
            string page = Path.Combine(App, @"dist\index.html");
            if (!File.Exists(page)) return "Lumen n'est pas construit : " + page + " n'existe pas." + relancer;
            return null;
        }
    }

    // L'icône de Lumen (public/logo.svg) : carré aux coins arrondis en dégradé #FFCC80 → #FF7340, étoile à 4 branches
    // #0B0B0D. Dessinée à chaque taille (plus nette qu'une seule image réduite).
    static class Icone
    {
        public static readonly int[] TaillesFichier = { 16, 20, 24, 32, 40, 48, 64, 128, 256 };
        static readonly int[] TaillesEcran = { 16, 20, 24, 32, 40, 48, 64 };

        // Icône près de l'horloge : Windows y prend la petite taille de l'affichage (16 px à 100 %, 24 px à 150 %…)
        public static Icon PourEcran()
        {
            using (MemoryStream flux = new MemoryStream(Fichier(TaillesEcran)))
                return new Icon(flux, SystemInformation.SmallIconSize);
        }

        public static Bitmap Dessiner(int taille)
        {
            Bitmap image = new Bitmap(taille, taille, PixelFormat.Format32bppArgb);
            using (Graphics g = Graphics.FromImage(image))
            {
                g.Clear(Color.Transparent);
                g.SmoothingMode = SmoothingMode.AntiAlias;
                g.PixelOffsetMode = PixelOffsetMode.HighQuality;
                g.CompositingQuality = CompositingQuality.HighQuality;
                float echelle = taille / 32f; // le SVG mesure 32 × 32
                g.ScaleTransform(echelle, echelle);
                using (GraphicsPath carre = CarreArrondi(32f, 9f))
                using (LinearGradientBrush degrade = new LinearGradientBrush(new PointF(0f, 0f), new PointF(32f, 32f),
                    Color.FromArgb(0xFF, 0xCC, 0x80), Color.FromArgb(0xFF, 0x73, 0x40)))
                {
                    degrade.WrapMode = WrapMode.TileFlipX; // bords lissés : la couleur la plus proche, jamais l'autre bout
                    g.FillPath(degrade, carre);
                }
                using (GraphicsPath etoile = Etoile())
                using (SolidBrush noir = new SolidBrush(Color.FromArgb(0x0B, 0x0B, 0x0D)))
                    g.FillPath(noir, etoile);
            }
            return image;
        }

        static GraphicsPath CarreArrondi(float cote, float rayon)
        {
            float d = rayon * 2f;
            GraphicsPath p = new GraphicsPath();
            p.AddArc(0f, 0f, d, d, 180f, 90f);
            p.AddArc(cote - d, 0f, d, d, 270f, 90f);
            p.AddArc(cote - d, cote - d, d, d, 0f, 90f);
            p.AddArc(0f, cote - d, d, d, 90f, 90f);
            p.CloseFigure();
            return p;
        }

        // Le tracé de logo.svg, commande par commande (coordonnées relatives, décalage translate(-0.3 -1) compris)
        static GraphicsPath Etoile()
        {
            GraphicsPath p = new GraphicsPath();
            Traceur t = new Traceur(p, 14.6f - 0.3f, 20.3f - 1f);
            t.Arc(1.6f, false, false, -1.1f, -1.1f);
            t.Ligne(-4.9f, -1.3f);
            t.Arc(0.4f, false, true, 0f, -0.8f);
            t.Ligne(4.9f, -1.3f);
            t.Arc(1.6f, false, false, 1.1f, -1.1f);
            t.Ligne(1.3f, -4.9f);
            t.Arc(0.4f, false, true, 0.8f, 0f);
            t.Ligne(1.3f, 4.9f);
            t.Arc(1.6f, false, false, 1.1f, 1.1f);
            t.Ligne(4.9f, 1.3f);
            t.Arc(0.4f, false, true, 0f, 0.8f);
            t.Ligne(-4.9f, 1.3f);
            t.Arc(1.6f, false, false, -1.1f, 1.1f);
            t.Ligne(-1.3f, 4.9f);
            t.Arc(0.4f, false, true, -0.8f, 0f);
            p.CloseFigure();
            return p;
        }

        // Commandes « l » et « a » de SVG (arcs de cercle sans rotation) ajoutées à un GraphicsPath
        sealed class Traceur
        {
            readonly GraphicsPath chemin;
            PointF point;

            public Traceur(GraphicsPath chemin, float x, float y)
            {
                this.chemin = chemin;
                point = new PointF(x, y);
            }

            public void Ligne(float dx, float dy)
            {
                PointF arrivee = new PointF(point.X + dx, point.Y + dy);
                chemin.AddLine(point, arrivee);
                point = arrivee;
            }

            // « a r r 0 grand sens dx dy » : centre retrouvé comme dans la norme SVG (annexe F.6.5), puis AddArc. Les
            // angles de GDI+ et de SVG tournent dans le même sens (y vers le bas).
            public void Arc(float r, bool grand, bool sens, float dx, float dy)
            {
                PointF arrivee = new PointF(point.X + dx, point.Y + dy);
                double mx = (point.X + arrivee.X) / 2.0, my = (point.Y + arrivee.Y) / 2.0;
                double hx = (arrivee.X - point.X) / 2.0, hy = (arrivee.Y - point.Y) / 2.0;
                double demiCorde = Math.Sqrt(hx * hx + hy * hy);
                if (demiCorde < 1e-9)
                {
                    point = arrivee;
                    return;
                }
                double rayon = Math.Max(r, demiCorde);
                double recul = Math.Sqrt(Math.Max(0.0, rayon * rayon - demiCorde * demiCorde));
                double signe = grand != sens ? 1.0 : -1.0;
                double cx = mx + signe * recul * (-hy / demiCorde);
                double cy = my + signe * recul * (hx / demiCorde);
                double debut = Math.Atan2(point.Y - cy, point.X - cx) * 180.0 / Math.PI;
                double fin = Math.Atan2(arrivee.Y - cy, arrivee.X - cx) * 180.0 / Math.PI;
                double balayage = fin - debut;
                if (sens && balayage < 0) balayage += 360.0;
                if (!sens && balayage > 0) balayage -= 360.0;
                chemin.AddArc((float)(cx - rayon), (float)(cy - rayon), (float)(2 * rayon), (float)(2 * rayon), (float)debut, (float)balayage);
                point = arrivee;
            }
        }

        // Fichier .ico : une image 32 bits (BGRA, avec transparence) par taille, au format BMP qu'acceptent l'Explorateur
        // et la classe Icon du .NET Framework
        public static byte[] Fichier(int[] tailles)
        {
            List<byte[]> images = new List<byte[]>();
            foreach (int taille in tailles) images.Add(ImageIco(taille));
            using (MemoryStream flux = new MemoryStream())
            using (BinaryWriter w = new BinaryWriter(flux))
            {
                w.Write((ushort)0); // réservé
                w.Write((ushort)1); // type : icône
                w.Write((ushort)tailles.Length);
                int position = 6 + 16 * tailles.Length;
                for (int i = 0; i < tailles.Length; i++)
                {
                    int t = tailles[i];
                    w.Write((byte)(t >= 256 ? 0 : t)); // largeur (0 : 256)
                    w.Write((byte)(t >= 256 ? 0 : t)); // hauteur
                    w.Write((byte)0); // pas de palette
                    w.Write((byte)0); // réservé
                    w.Write((ushort)1); // plans
                    w.Write((ushort)32); // bits par pixel
                    w.Write(images[i].Length);
                    w.Write(position);
                    position += images[i].Length;
                }
                foreach (byte[] image in images) w.Write(image);
                w.Flush();
                return flux.ToArray();
            }
        }

        static byte[] ImageIco(int taille)
        {
            byte[] pixels = new byte[taille * taille * 4];
            using (Bitmap image = Dessiner(taille))
            {
                BitmapData donnees = image.LockBits(new Rectangle(0, 0, taille, taille), ImageLockMode.ReadOnly, PixelFormat.Format32bppArgb);
                try
                {
                    for (int y = 0; y < taille; y++)
                        Marshal.Copy(new IntPtr(donnees.Scan0.ToInt64() + (long)y * donnees.Stride), pixels, y * taille * 4, taille * 4);
                }
                finally
                {
                    image.UnlockBits(donnees);
                }
            }
            int ligneMasque = ((taille + 31) / 32) * 4; // lignes du masque alignées sur 4 octets
            using (MemoryStream flux = new MemoryStream())
            using (BinaryWriter w = new BinaryWriter(flux))
            {
                // BITMAPINFOHEADER ; hauteur doublée : l'image en couleurs, puis le masque de transparence
                w.Write(40);
                w.Write(taille);
                w.Write(taille * 2);
                w.Write((ushort)1);
                w.Write((ushort)32);
                w.Write(0); // BI_RGB
                w.Write(taille * taille * 4 + ligneMasque * taille);
                w.Write(0);
                w.Write(0);
                w.Write(0);
                w.Write(0);
                for (int y = taille - 1; y >= 0; y--) w.Write(pixels, y * taille * 4, taille * 4); // de bas en haut
                for (int y = taille - 1; y >= 0; y--)
                {
                    byte[] ligne = new byte[ligneMasque]; // 1 bit par pixel ; 1 : transparent
                    for (int x = 0; x < taille; x++)
                        if (pixels[(y * taille + x) * 4 + 3] == 0) ligne[x / 8] |= (byte)(0x80 >> (x % 8));
                    w.Write(ligne);
                }
                w.Flush();
                return flux.ToArray();
            }
        }
    }

    // Fonctions de Windows (user32.dll) : fenêtres d'un processus, premier plan, fermeture
    static class Natif
    {
        public const int ASFW_ANY = -1;
        const int SW_SHOW = 5;
        const int SW_RESTORE = 9;
        const uint GW_OWNER = 4;
        const int GWL_EXSTYLE = -20;
        const int WS_EX_TOOLWINDOW = 0x80;
        const uint WM_CLOSE = 0x0010;

        delegate bool RappelFenetre(IntPtr fenetre, IntPtr parametre);

        [DllImport("user32.dll")]
        static extern bool EnumWindows(RappelFenetre rappel, IntPtr parametre);

        [DllImport("user32.dll")]
        static extern uint GetWindowThreadProcessId(IntPtr fenetre, out uint pid);

        [DllImport("user32.dll")]
        static extern bool IsWindowVisible(IntPtr fenetre);

        [DllImport("user32.dll")]
        static extern bool IsIconic(IntPtr fenetre);

        [DllImport("user32.dll")]
        static extern IntPtr GetWindow(IntPtr fenetre, uint relation);

        [DllImport("user32.dll", CharSet = CharSet.Unicode)]
        static extern int GetWindowLong(IntPtr fenetre, int index);

        [DllImport("user32.dll", CharSet = CharSet.Unicode)]
        static extern int GetWindowTextLength(IntPtr fenetre);

        [DllImport("user32.dll", CharSet = CharSet.Unicode)]
        static extern int GetWindowText(IntPtr fenetre, StringBuilder texte, int taille);

        [DllImport("user32.dll")]
        static extern bool ShowWindow(IntPtr fenetre, int commande);

        [DllImport("user32.dll")]
        static extern bool SetForegroundWindow(IntPtr fenetre);

        [DllImport("user32.dll", CharSet = CharSet.Unicode)]
        static extern bool PostMessage(IntPtr fenetre, uint message, IntPtr w, IntPtr l);

        [DllImport("user32.dll")]
        public static extern bool AllowSetForegroundWindow(int pid);

        [DllImport("user32.dll")]
        public static extern bool SetProcessDPIAware();

        // Fenêtres principales visibles (ni bulles, ni fenêtres outils), de la plus en avant à la plus en arrière : celles du
        // processus « pid » (0 : aucun), et celles d'Edge ou de Chrome dont le titre est exactement « titre »
        public static List<IntPtr> Fenetres(int pid, string titre)
        {
            List<IntPtr> trouvees = new List<IntPtr>();
            Dictionary<uint, bool> navigateurs = new Dictionary<uint, bool>();
            RappelFenetre rappel = delegate(IntPtr f, IntPtr parametre)
            {
                if (!IsWindowVisible(f) || GetWindow(f, GW_OWNER) != IntPtr.Zero || (GetWindowLong(f, GWL_EXSTYLE) & WS_EX_TOOLWINDOW) != 0)
                    return true;
                int longueur = GetWindowTextLength(f);
                if (longueur == 0) return true;
                uint proprietaire;
                GetWindowThreadProcessId(f, out proprietaire);
                if (pid != 0 && proprietaire == (uint)pid)
                {
                    trouvees.Add(f);
                    return true;
                }
                if (titre == null || longueur != titre.Length) return true;
                StringBuilder texte = new StringBuilder(longueur + 1);
                GetWindowText(f, texte, texte.Capacity);
                if (texte.ToString() == titre && EstNavigateur(proprietaire, navigateurs)) trouvees.Add(f);
                return true;
            };
            EnumWindows(rappel, IntPtr.Zero);
            GC.KeepAlive(rappel);
            return trouvees;
        }

        static bool EstNavigateur(uint pid, Dictionary<uint, bool> connus)
        {
            bool oui;
            if (connus.TryGetValue(pid, out oui)) return oui;
            oui = false;
            try
            {
                using (Process p = Process.GetProcessById((int)pid))
                {
                    string nom = p.ProcessName.ToLowerInvariant();
                    oui = nom == "msedge" || nom == "chrome";
                }
            }
            catch (Exception) { } // processus déjà terminé
            connus[pid] = oui;
            return oui;
        }

        public static void AuPremierPlan(IntPtr fenetre)
        {
            ShowWindow(fenetre, IsIconic(fenetre) ? SW_RESTORE : SW_SHOW);
            SetForegroundWindow(fenetre);
        }

        public static void Fermer(IntPtr fenetre)
        {
            PostMessage(fenetre, WM_CLOSE, IntPtr.Zero, IntPtr.Zero);
        }
    }
}
