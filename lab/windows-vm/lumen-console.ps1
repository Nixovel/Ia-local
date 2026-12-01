# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
# Console de l'IA sur le bureau de Windows (session de l'utilisateur, visible dans « Écran du labo »).
# Lumen y dépose les commandes de l'IA (C:\lumen\console\<id>.req) : elles s'affichent et s'exécutent ici, en direct,
# et les programmes qu'elles ouvrent apparaissent sur ce bureau, au premier plan. Après chaque commande, l'état de
# l'écran (fenêtres visibles, celle au premier plan, celles que la commande a ouvertes) est renvoyé à l'IA : elle
# voit ce que voit l'utilisateur. Démarrée par Lumen (tâche planifiée « LumenConsole ») ; voir agent/winvm.ts.
$ErrorActionPreference = 'Continue'
$Q = 'C:\lumen\console'
New-Item -ItemType Directory -Force -Path $Q | Out-Null
$mutex = [Threading.Mutex]::new($false, 'Local\LumenConsole')
if (-not $mutex.WaitOne(0)) { exit } # déjà ouverte
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
$Host.UI.RawUI.WindowTitle = "Lumen · console de l'IA"

Add-Type -AssemblyName System.Windows.Forms
Add-Type -TypeDefinition @'
using System; using System.Collections.Generic; using System.Runtime.InteropServices; using System.Text;
public static class LumenEcran {
  delegate bool EnumProc(IntPtr h, IntPtr p);
  [DllImport("user32.dll")] static extern bool EnumWindows(EnumProc f, IntPtr p);
  [DllImport("user32.dll")] static extern bool IsWindowVisible(IntPtr h);
  [DllImport("user32.dll")] static extern int GetWindowTextLength(IntPtr h);
  [DllImport("user32.dll", CharSet = CharSet.Unicode)] static extern int GetWindowText(IntPtr h, StringBuilder s, int n);
  [DllImport("user32.dll")] static extern IntPtr GetWindow(IntPtr h, uint cmd);
  [DllImport("user32.dll")] static extern int GetWindowLong(IntPtr h, int i);
  [DllImport("user32.dll")] static extern uint GetWindowThreadProcessId(IntPtr h, out uint pid);
  [DllImport("dwmapi.dll")] static extern int DwmGetWindowAttribute(IntPtr h, int a, out int v, int s);
  [DllImport("user32.dll")] static extern bool IsIconic(IntPtr h);
  [DllImport("user32.dll")] static extern bool ShowWindow(IntPtr h, int c);
  [DllImport("user32.dll")] static extern bool BringWindowToTop(IntPtr h);
  [DllImport("user32.dll")] static extern bool SetForegroundWindow(IntPtr h);
  [DllImport("user32.dll")] static extern void mouse_event(uint f, int dx, int dy, uint d, UIntPtr e);
  [DllImport("user32.dll")] static extern void keybd_event(byte k, byte s, uint f, UIntPtr e);
  [DllImport("user32.dll")] public static extern IntPtr GetForegroundWindow();
  [DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr h, out RECT r);
  [DllImport("user32.dll")] public static extern bool SetWindowPos(IntPtr h, IntPtr after, int x, int y, int cx, int cy, uint f);
  [DllImport("kernel32.dll")] public static extern IntPtr GetConsoleWindow();
  [StructLayout(LayoutKind.Sequential)] public struct RECT { public int Left, Top, Right, Bottom; }

  /// Fenêtres principales visibles (comme Alt+Tab), de la plus en avant à la plus en arrière.
  public static List<IntPtr> Visibles() {
    var l = new List<IntPtr>();
    EnumWindows((h, p) => {
      if (!IsWindowVisible(h) || GetWindowTextLength(h) == 0) return true;
      if (GetWindow(h, 4) != IntPtr.Zero) return true;              // GW_OWNER : boîte ou fenêtre secondaire
      if ((GetWindowLong(h, -20) & 0x80) != 0) return true;          // WS_EX_TOOLWINDOW
      int cloaked;
      if (DwmGetWindowAttribute(h, 14, out cloaked, 4) == 0 && cloaked != 0) return true; // DWMWA_CLOAKED : appli cachée
      l.Add(h);
      return true;
    }, IntPtr.Zero);
    return l;
  }
  public static string Titre(IntPtr h) { var s = new StringBuilder(512); GetWindowText(h, s, 512); return s.ToString(); }
  public static uint Pid(IntPtr h) { uint p; GetWindowThreadProcessId(h, out p); return p; }
  public static bool Reduite(IntPtr h) { return IsIconic(h); }

  /// Premier plan malgré le verrou de Windows (un programme lancé en arrière-plan ne fait que clignoter dans la barre
  /// des tâches) : une entrée factice fait de ce programme « le dernier à avoir reçu une entrée », ce qui l'autorise.
  public static bool Devant(IntPtr h) {
    if (IsIconic(h)) ShowWindow(h, 9);
    if (SetForegroundWindow(h) && GetForegroundWindow() == h) return true;
    mouse_event(1, 0, 0, 0, UIntPtr.Zero);
    SetForegroundWindow(h);
    if (GetForegroundWindow() == h) return true;
    keybd_event(0x12, 0, 1, UIntPtr.Zero); keybd_event(0x12, 0, 3, UIntPtr.Zero); // Alt
    BringWindowToTop(h); SetForegroundWindow(h);
    return GetForegroundWindow() == h;
  }
}
'@

$moi = [LumenEcran]::GetConsoleWindow()
$session = (Get-Process -Id $PID).SessionId
$hote = (Get-Process -Id $PID).Path # pwsh.exe (ou powershell.exe) : même hôte pour les commandes
[IO.File]::WriteAllText("$Q\vide.txt", '')

# Fenêtre en bas de l'écran, sur toute la largeur : les programmes ouverts passent par-dessus
function Placer {
  try {
    $wa = [Windows.Forms.Screen]::PrimaryScreen.WorkingArea
    $ui = $Host.UI.RawUI
    $cols = [Math]::Max(60, [Math]::Min(110, [Console]::LargestWindowWidth - 3))
    $rows = [Math]::Max(10, [Math]::Floor([Console]::LargestWindowHeight * 0.42))
    $ui.BufferSize = [Management.Automation.Host.Size]::new($cols, 3000)
    $ui.WindowSize = [Management.Automation.Host.Size]::new($cols, $rows)
    $r = [LumenEcran+RECT]::new()
    [void][LumenEcran]::GetWindowRect($moi, [ref]$r)
    $hgt = $r.Bottom - $r.Top
    [void][LumenEcran]::SetWindowPos($moi, [IntPtr]::Zero, $wa.Left, $wa.Bottom - $hgt, 0, 0, 0x0001 -bor 0x0004) # SWP_NOSIZE | SWP_NOZORDER
  } catch {}
}

# n : fenêtre ouverte, changée (titre : autre fichier, nouvel onglet) ou passée au premier plan pendant la commande
# (« notepad a.txt » quand a.txt est déjà ouvert dans un onglet : même titre, mais la fenêtre revient devant).
function Etat([hashtable]$avant, [IntPtr]$fgAvant) {
  $front = [LumenEcran]::GetForegroundWindow()
  @([LumenEcran]::Visibles() | Where-Object { $_ -ne $moi } | ForEach-Object {
      $t = [LumenEcran]::Titre($_)
      $p = try { (Get-Process -Id ([LumenEcran]::Pid($_)) -ErrorAction Stop).ProcessName } catch { '?' }
      $n = ($avant[[int64]$_] -ne $t) -or ($_ -eq $front -and $_ -ne $fgAvant)
      [ordered]@{ t = $t; p = $p; n = $n; f = ($_ -eq $front); r = [LumenEcran]::Reduite($_) }
    })
}
function Touchees([hashtable]$avant, [IntPtr]$fgAvant) {
  $fg = [LumenEcran]::GetForegroundWindow()
  @([LumenEcran]::Visibles() | Where-Object { $_ -ne $moi -and ($avant[[int64]$_] -ne [LumenEcran]::Titre($_) -or ($_ -eq $fg -and $_ -ne $fgAvant)) })
}
function Instantane {
  $m = @{}
  foreach ($h in [LumenEcran]::Visibles()) { $m[[int64]$h] = [LumenEcran]::Titre($h) }
  $m
}

function Afficher-Commande([string]$dossier, [string]$cmd) {
  Write-Host ''
  Write-Host 'PS ' -NoNewline -ForegroundColor DarkGray
  Write-Host $dossier -NoNewline -ForegroundColor Cyan
  Write-Host '> ' -NoNewline -ForegroundColor DarkGray
  $lignes = $cmd.TrimEnd() -split "`r?`n"
  $tape = 0
  for ($i = 0; $i -lt $lignes.Count; $i++) {
    if ($i -ge 30) { Write-Host "   … ($($lignes.Count - 30) lignes de plus)" -ForegroundColor DarkGray; break }
    if ($i -gt 0) { Write-Host '>> ' -NoNewline -ForegroundColor DarkGray }
    foreach ($c in $lignes[$i].ToCharArray()) {
      # Effet « tapé en direct » sur le début de la commande, le reste s'affiche d'un coup
      if ($tape -lt 160) { $tape++; [Console]::Write($c); Start-Sleep -Milliseconds 10 } else { [Console]::Write($c) }
    }
    [Console]::WriteLine()
  }
}

Placer
Clear-Host
Write-Host "Lumen · console de l'IA" -ForegroundColor Yellow
Write-Host "Les commandes de l'IA s'exécutent ici, en direct ; les programmes qu'elle ouvre apparaissent sur ce bureau." -ForegroundColor DarkGray
Get-ChildItem -LiteralPath $Q -File | Where-Object { $_.Name -notin 'console.run', 'vide.txt' -and $_.LastWriteTime -lt (Get-Date).AddHours(-1) } | Remove-Item -Force -ErrorAction SilentlyContinue
$version = try { (Get-Content -LiteralPath 'C:\lumen\bin\lumen-console.version' -Raw).Trim() } catch { '?' }
[IO.File]::WriteAllText("$Q\console.run", "$PID $version")

while ($true) {
  $req = Get-ChildItem -LiteralPath $Q -File -Filter '*.req' -ErrorAction SilentlyContinue | Sort-Object Name | Select-Object -First 1
  if (-not $req) { Start-Sleep -Milliseconds 120; continue }
  $id = $req.BaseName
  $d = try { Get-Content -LiteralPath $req.FullName -Raw -Encoding utf8 | ConvertFrom-Json } catch { $null }
  Remove-Item -LiteralPath $req.FullName -Force -ErrorAction SilentlyContinue
  if (-not $d) { continue }
  if ($d.kind -eq 'note') { Write-Host "· $($d.text)" -ForegroundColor DarkGray; continue }

  # ----- Commande de l'IA -----
  $cmd = try { [IO.File]::ReadAllText("$Q\$id.ps1") } catch { '' }
  $dossier = try { (Get-Content -LiteralPath "$Q\$id.json" -Raw -Encoding utf8 | ConvertFrom-Json).cwd } catch { 'C:\labo' }
  [void][LumenEcran]::Devant($moi) # l'utilisateur voit la commande arriver
  Afficher-Commande $dossier $cmd
  $avant = Instantane
  $fgAvant = [LumenEcran]::GetForegroundWindow() # en principe la console (passée devant juste avant)
  $procs =@(Get-Process | Where-Object SessionId -EQ $session | ForEach-Object Id)
  $code = 1
  try {
    $p = Start-Process -FilePath $hote -NoNewWindow -PassThru -RedirectStandardInput "$Q\vide.txt" `
      -ArgumentList '-NoLogo', '-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass', '-File', 'C:\lumen\bin\lumen-job.ps1', $id
    $null = $p.Handle # sinon ExitCode reste vide
    [IO.File]::WriteAllText("$Q\$id.pid", "$($p.Id)")
    $p.WaitForExit()
    $code = $p.ExitCode
  } catch {
    Write-Host "Lancement impossible : $($_.Exception.Message)" -ForegroundColor Red
    [IO.File]::AppendAllText("$Q\$id.log", "Lancement impossible : $($_.Exception.Message)`n")
  }

  # Fenêtres ouvertes (ou changées : nouvel onglet, autre fichier) par la commande : on attend qu'elles s'affichent
  # si elle a laissé des programmes tourner, puis la plus récente passe au premier plan.
  $nouveaux = @(Get-Process | Where-Object { $_.SessionId -eq $session -and $procs -notcontains $_.Id })
  $limite = (Get-Date).AddMilliseconds($(if ($nouveaux.Count) { 3500 } else { 400 }))
  $touchees = @()
  do {
    $touchees = Touchees $avant $fgAvant
    if ($touchees.Count) { Start-Sleep -Milliseconds 500; break } # le temps qu'elle se dessine
    Start-Sleep -Milliseconds 150
  } while ((Get-Date) -lt $limite)
  $touchees = Touchees $avant $fgAvant
  if ($touchees.Count) { [void][LumenEcran]::Devant($touchees[0]); Start-Sleep -Milliseconds 300 }
  if ($code -ne 0) { Write-Host "(code de sortie : $code)" -ForegroundColor Yellow }

  $etat = Etat $avant $fgAvant
  [IO.File]::WriteAllText("$Q\$id.ecran.json", (ConvertTo-Json -InputObject $etat -Compress -Depth 3))
  [IO.File]::WriteAllText("$Q\$id.exit", "$code") # en dernier : Lumen attend ce fichier
}
