# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
# ──────────────────────────────────────────────────────────────────────────────
#  Installateur de Lumen — Windows 10 / 11 (macOS et Linux : install.sh)
#
#  Une commande dans PowerShell installe tout :
#    irm https://raw.githubusercontent.com/Nixovel/Ia-local/main/install.ps1 | iex
#  ou, depuis le dossier du dépôt :  powershell -ExecutionPolicy Bypass -File install.ps1
#
#  Étapes : machine → Lumen → Node.js (portable, sans droits admin) → moteur de Lumen (Python portable et ggml, sur le
#           processeur) → modèle conseillé pour ce PC (la seule question : tapez « oui ») → dépendances et construction
#           → téléchargement du modèle → vérification → application de bureau et raccourcis → lancement.
#  Le modèle conseillé dépend de la mémoire et de la place sur le disque : le plus capable qui reste fluide sur le
#  processeur, dans une famille que le moteur lit sous Windows (catalogue de Lumen : src\lib\catalogue-moteur.json,
#  conseil : scripts\conseil-modele.mjs, comme install.sh). « liste » ou un numéro en choisit un autre. Il est téléchargé
#  par le moteur (python -m lumen_moteur.telechargement : empreinte SHA-256 vérifiée, reprise après coupure, rangé dans
#  %USERPROFILE%\.lumen\modeles, préparé tout seul) : il est prêt dans Lumen sans rien régler.
#  Relançable à volonté : ce qui est déjà en place est gardé. Aucun droit administrateur n'est demandé.
#
#  Options :
#    --dry-run   à blanc : montre ce qui serait fait, sans rien installer ni écrire ($env:LUMEN_DRY_RUN = '1' avec irm | iex)
#    --modele    seulement le moteur, le choix et le téléchargement du modèle (c'est ce que fait « lumen modele »)
#  Variables d'environnement (ex. $env:LUMEN_NO_LAUNCH = '1') :
#    LUMEN_REPO, LUMEN_BRANCH, LUMEN_HOME, LUMEN_NO_LAUNCH, LUMEN_NO_SHORTCUTS, LUMEN_DRY_RUN
#    LUMEN_NO_MODEL = '1'   ne pas proposer de modèle
#    LUMEN_PYTHON   python.exe 3.12 à 3.15 à utiliser pour le moteur (sinon Python portable, installé tout seul)
#    À blanc seulement (essais) : LUMEN_SIMULER_MEMOIRE_GO, LUMEN_SIMULER_LIBRE_GO : le conseil comme sur ce PC-là
# ──────────────────────────────────────────────────────────────────────────────
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue' # les barres de progression ralentissent beaucoup les téléchargements
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
try { [Console]::OutputEncoding = [Text.Encoding]::UTF8 } catch { }

function Opt($name, $default) { $v = [Environment]::GetEnvironmentVariable($name); if ($v) { $v } else { $default } }
$Repo = Opt 'LUMEN_REPO' 'Nixovel/Ia-local'
$Branch = Opt 'LUMEN_BRANCH' 'main'
$LumenHome = Opt 'LUMEN_HOME' (Join-Path $env:LOCALAPPDATA 'Lumen')
$DryRun = ($env:LUMEN_DRY_RUN -eq '1') -or (@($args) -contains '--dry-run') -or (@($args) -contains '-DryRun')
$ModeModele = (@($args) -contains '--modele') -or (@($args) -contains '--modèle') -or (@($args) -contains '-Modele')

function Step($t) { Write-Host "`n> $t" -ForegroundColor Yellow }
function Ok($t) { Write-Host "  [OK] $t" -ForegroundColor Green }
function Info($t) { Write-Host "  $t" -ForegroundColor DarkGray }
function Warn($t) { Write-Host "  [!] $t" -ForegroundColor Yellow }
function Would($t) { Write-Host "  [à blanc] $t" -ForegroundColor DarkGray }
function Die($t) { Write-Host "`n  [X] $t`n" -ForegroundColor Red; throw $t }
function Has($cmd) { [bool](Get-Command $cmd -ErrorAction SilentlyContinue) }

Write-Host "`n  Lumen - installation de votre interface IA locale" -ForegroundColor Yellow
Write-Host '  par Nixovel - https://github.com/Nixovel/Ia-local - (c) 2026, tous droits réservés' -ForegroundColor DarkGray
if ($DryRun) { Write-Host "`n  Mode à blanc : rien ne sera installé, écrit ni téléchargé." -ForegroundColor Yellow }
else { New-Item -ItemType Directory -Force -Path $LumenHome | Out-Null }

# ── 1. Machine ────────────────────────────────────────────────────────────────
Step 'Votre ordinateur'
$arch = switch ($env:PROCESSOR_ARCHITECTURE) { 'ARM64' { 'arm64' } 'AMD64' { 'x64' } default { Die "Processeur non pris en charge : $env:PROCESSOR_ARCHITECTURE" } }
$osName = (Get-CimInstance Win32_OperatingSystem).Caption
$ramGB = [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB)
try { $freeGB = [math]::Round((Get-PSDrive -Name $env:SystemDrive.Substring(0, 1)).Free / 1GB) } catch { $freeGB = '?' }
# À blanc seulement : le conseil de modèle comme sur un autre PC (LUMEN_SIMULER_MEMOIRE_GO, LUMEN_SIMULER_LIBRE_GO)
$LibreSimule = $null
$Simulation = @()
if ($DryRun) {
  if ($env:LUMEN_SIMULER_MEMOIRE_GO) {
    if ($env:LUMEN_SIMULER_MEMOIRE_GO -notmatch '^\d+$') { Die 'LUMEN_SIMULER_MEMOIRE_GO : un nombre entier de Go.' }
    $ramGB = [int]$env:LUMEN_SIMULER_MEMOIRE_GO; $Simulation += "$ramGB Go de mémoire"
  }
  if ($env:LUMEN_SIMULER_LIBRE_GO) {
    if ($env:LUMEN_SIMULER_LIBRE_GO -notmatch '^\d+$') { Die 'LUMEN_SIMULER_LIBRE_GO : un nombre entier de Go.' }
    $LibreSimule = [int]$env:LUMEN_SIMULER_LIBRE_GO; $freeGB = $LibreSimule; $Simulation += "$LibreSimule Go libres"
  }
}
Ok "$osName - processeur $arch - $ramGB Go de mémoire - $freeGB Go libres sur le disque"
if ($Simulation.Count) { Warn "Simulation à blanc : $($Simulation -join ', ') (rien n'est installé)." }
# Processeur réel, pour le moteur : ce PowerShell peut tourner en émulation x64 sur un PC ARM64 (Snapdragon)
$archMoteur = $arch
try {
  $sysArch = (Get-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control\Session Manager\Environment' -ErrorAction Stop).PROCESSOR_ARCHITECTURE
  if ($sysArch -eq 'ARM64') { $archMoteur = 'arm64' } elseif ($sysArch -eq 'AMD64') { $archMoteur = 'x64' }
} catch { }
Ok 'Le moteur de Lumen fonctionne sous Windows, sur le processeur (cartes graphiques bientôt)'

# ── 2. Lumen ──────────────────────────────────────────────────────────────────
Step 'Lumen'
$here = $PSScriptRoot
# « lumen update » lance l'install.ps1 de l'appli installée elle-même ($LumenHome\app) : c'est une mise à jour (git pull
# plus bas), pas un dossier de développement, sinon la mise à jour serait sautée. Sans git, rien ne change sur place.
$estAppInstallee = $false
$AppInstallee = Join-Path $LumenHome 'app'
if ($here -and -not $ModeModele -and (Has git) -and (Test-Path (Join-Path $AppInstallee '.git'))) {
  try { $estAppInstallee = [IO.Path]::GetFullPath($here).TrimEnd('\', '/') -ieq [IO.Path]::GetFullPath($AppInstallee).TrimEnd('\', '/') } catch { }
}
if (-not $estAppInstallee -and $here -and (Test-Path (Join-Path $here 'package.json')) -and (Select-String -Path (Join-Path $here 'package.json') -Pattern '"name": "lumen"' -Quiet)) {
  $AppDir = $here
  Ok "Dossier du dépôt : $AppDir"
} elseif ($ModeModele) {
  # « lumen modele » : Lumen doit déjà être installé ; il n'est pas mis à jour ici
  $AppDir = Join-Path $LumenHome 'app'
  if (-not (Test-Path (Join-Path $AppDir 'package.json'))) { Die "Lumen n'est pas encore installé : lancez d'abord l'installation complète." }
  Ok "Lumen : $AppDir"
} else {
  $AppDir = Join-Path $LumenHome 'app'
  if ($DryRun) {
    if (Test-Path (Join-Path $AppDir '.git')) { Would "mettrait à jour $AppDir (git pull)" } else { Would "téléchargerait Lumen ($Repo) dans $AppDir" }
  } elseif ((Has git) -and (Test-Path (Join-Path $AppDir '.git'))) {
    git -C $AppDir pull --ff-only --quiet
    if ($LASTEXITCODE -eq 0) { Ok "Mis à jour : $AppDir" } else { Warn 'Mise à jour impossible (modifications locales ?) : la version déjà installée est gardée.' }
  } elseif (Has git) {
    git clone --quiet --depth 1 --branch $Branch "https://github.com/$Repo.git" $AppDir; Ok "Téléchargé dans $AppDir"
  } else {
    $zip = Join-Path $env:TEMP 'lumen.zip'; $tmp = Join-Path $env:TEMP ('lumen-' + [guid]::NewGuid())
    Invoke-WebRequest "https://codeload.github.com/$Repo/zip/refs/heads/$Branch" -OutFile $zip -UseBasicParsing
    Expand-Archive $zip -DestinationPath $tmp -Force
    if (Test-Path $AppDir) { Remove-Item $AppDir -Recurse -Force }
    Move-Item (Get-ChildItem $tmp | Select-Object -First 1).FullName $AppDir
    Remove-Item $zip, $tmp -Recurse -Force -ErrorAction SilentlyContinue
    Ok "Téléchargé dans $AppDir"
  }
}

# ── 3. Node.js ────────────────────────────────────────────────────────────────
Step "Node.js (fait tourner l'interface)"
# Pas de guillemet double dans le code passé à node : Windows PowerShell 5.1 ne les échappe pas pour un programme, et
# node recevait un code cassé (essai P1 : Node réinstallé à chaque relance, puis échec car node.exe était en service).
function NodeOk($exe) {
  try { & $exe -e 'const [a,b]=process.versions.node.split(''.'').map(Number);process.exit(a>22||(a===22&&b>=12)||(a===20&&b>=19)?0:1)' 2>$null; $LASTEXITCODE -eq 0 } catch { $false }
}
$NodeDir = Join-Path $LumenHome 'node'
if ((Has node) -and (NodeOk 'node')) {
  Ok "Node.js $(node -v) déjà installé"
} elseif ((Test-Path (Join-Path $NodeDir 'node.exe')) -and (Test-Path (Join-Path $NodeDir 'node_modules\npm\bin\npm-cli.js')) -and (NodeOk (Join-Path $NodeDir 'node.exe'))) {
  $env:Path = "$NodeDir;$env:Path"; Ok "Node.js $(node -v) (portable, $NodeDir)"
} elseif ($DryRun) {
  Would "installerait Node.js 24 (portable, empreinte SHA-256 vérifiée) dans $NodeDir"
} else {
  Info "Installation de Node.js 24 (portable, dans $NodeDir, sans droits administrateur)..."
  $base = 'https://nodejs.org/dist/latest-v24.x'
  $sums = (Invoke-WebRequest "$base/SHASUMS256.txt" -UseBasicParsing).Content -split "`n"
  $line = $sums | Where-Object { $_ -match "\s(node-v[\d.]+-win-$arch\.zip)$" } | Select-Object -First 1
  if (-not $line) { Die "Aucune version de Node.js pour Windows $arch." }
  $expected, $file = ($line.Trim() -split '\s+')
  $zip = Join-Path $env:TEMP $file
  Invoke-WebRequest "$base/$file" -OutFile $zip -UseBasicParsing
  if ((Get-FileHash $zip -Algorithm SHA256).Hash.ToLower() -ne $expected.ToLower()) { Die 'Empreinte SHA-256 de Node.js incorrecte : téléchargement corrompu.' }
  if (Test-Path $NodeDir) {
    try { Remove-Item $NodeDir -Recurse -Force -ErrorAction Stop }
    catch { Die "Impossible de remplacer Node.js dans $NodeDir (Lumen est-il ouvert ? fermez-le, puis relancez)." }
  }
  Expand-Archive $zip -DestinationPath $LumenHome -Force
  Rename-Item (Join-Path $LumenHome ($file -replace '\.zip$', '')) 'node'
  Remove-Item $zip -Force
  $env:Path = "$NodeDir;$env:Path"
  Ok "Node.js $(node -v) installé (empreinte vérifiée)"
}

# ── 4. Moteur de Lumen ────────────────────────────────────────────────────────
# Windows 10/11, x64 ou ARM64 : le moteur calcule sur le processeur, avec ggml (cartes graphiques : lots P2 et P3 de
# moteur/docs/multiplateforme.md). Comme moteur_linux dans install.sh :
#  - Python 3.13 portable (python-build-standalone, la même version que sur Mac et Linux ; empreinte SHA-256 relevée dans
#    le fichier SHA256SUMS officiel de la publication) dans $LumenHome\python, sauf si LUMEN_PYTHON convient ;
#  - moteur\.venv avec NumPy, regex, Jinja2 et Pillow (requirements-windows.txt, roues précompilées seulement), refait
#    s'il est abîmé ; rien n'est réinstallé si tout est déjà à la bonne version ;
#  - les bibliothèques de calcul ggml déjà compilées de moteur\ggml\build-windows-<arch>\, vérifiées par SHA-256 puis
#    chargées sur le processeur : ggml y retient la variante adaptée au processeur (moteur\outils\controle_installation.py) ;
#  - le contrôle « python -m lumen_moteur --lister » sur un dossier vide ;
#  - le dossier %USERPROFILE%\.lumen\modeles : Lumen y télécharge les modèles (agent/bibliotheque.ts), le moteur les y
#    reconnaît tout seul.
$PyPublication = '20261110'
$PyVersion = '3.13.18'
$PyPortables = @{
  'x64'   = @{ Cible = 'x86_64-pc-windows-msvc'; Sha256 = '7e93813bd362c6413f30788b248590e2f169df2d17dcac81aafbcc7a6eeb542c'; Machine = 'AMD64' } # 48 466 149 octets
  'arm64' = @{ Cible = 'aarch64-pc-windows-msvc'; Sha256 = 'f050f4df570616e75aac723a5d05319c0d69ea65243506071bcff162774050ca'; Machine = 'ARM64' } # 45 874 327 octets
}
$MoteurDir = Join-Path $AppDir 'moteur'
$Venv = Join-Path $MoteurDir '.venv'
$VenvPy = Join-Path $Venv 'Scripts\python.exe'
$Exigences = Join-Path $MoteurDir 'requirements-windows.txt'
$Controle = Join-Path $MoteurDir 'outils\controle_installation.py'
$PyPortable = Join-Path $LumenHome 'python\python.exe'
$JournalMoteur = Join-Path $LumenHome 'moteur-installation.log'
$Bibliotheque = Join-Path ([Environment]::GetFolderPath('UserProfile')) '.lumen\modeles'
# Hôtes d'où viennent les modèles (Hugging Face et ses serveurs de fichiers) : voir « Certificats » plus bas
$HotesModeles = @('https://huggingface.co/', 'https://cas-bridge.xethub.hf.co/', 'https://cdn-lfs.hf.co/', 'https://cdn-lfs-us-1.hf.co/')

# Lance un programme et rend son code de sortie ; ce qu'il écrit (sortie normale et d'erreur) s'ajoute au journal.
# Sous Windows PowerShell 5.1, la sortie d'erreur d'un programme redirigée avec $ErrorActionPreference = 'Stop'
# arrêterait le script : « Continue » le temps de l'appel.
function Invoke-Journal([string]$exe, [string[]]$arguments, [string]$journal) {
  $avant = $ErrorActionPreference
  $ErrorActionPreference = 'Continue'
  try {
    & $exe @arguments 2>&1 | ForEach-Object { "$_" } | Out-File -FilePath $journal -Append -Encoding UTF8
    return $LASTEXITCODE
  } catch {
    "$_" | Out-File -FilePath $journal -Append -Encoding UTF8
    return -1
  } finally { $ErrorActionPreference = $avant }
}

# Sortie normale d'un programme (texte) et son code de sortie ; sa sortie d'erreur est ignorée.
function Invoke-Sortie([string]$exe, [string[]]$arguments) {
  $avant = $ErrorActionPreference
  $ErrorActionPreference = 'Continue'
  try {
    $lignes = & $exe @arguments 2>$null
    return [pscustomobject]@{ Code = $LASTEXITCODE; Texte = ((@($lignes) | ForEach-Object { "$_" }) -join "`n").Trim() }
  } catch {
    return [pscustomobject]@{ Code = -1; Texte = '' }
  } finally { $ErrorActionPreference = $avant }
}

# Python 3.12 à 3.15, pour ce processeur (platform.machine() : AMD64 ou ARM64)
function Test-Python([string]$exe, [string]$machine) {
  if (-not $exe -or -not (Test-Path -LiteralPath $exe)) { return $false }
  $r = Invoke-Sortie $exe @('-c', "import platform, sys; sys.exit(0 if (3, 12) <= sys.version_info[:2] <= (3, 15) and platform.machine() == '$machine' else 1)")
  return ($r.Code -eq 0)
}

function Get-VersionPython([string]$exe) { (Invoke-Sortie $exe @('-c', 'import platform; print(platform.python_version())')).Texte }

function Install-PythonPortable($portable) {
  $dest = Split-Path $PyPortable
  $fichier = "cpython-$PyVersion+$PyPublication-$($portable.Cible)-install_only.tar.gz"
  $url = "https://github.com/astral-sh/python-build-standalone/releases/download/$PyPublication/cpython-$PyVersion%2B$PyPublication-$($portable.Cible)-install_only.tar.gz"
  $tar = Join-Path $env:SystemRoot 'System32\tar.exe' # livré avec Windows 10 (1803) et Windows 11
  if (-not (Test-Path -LiteralPath $tar)) { Die 'tar.exe est introuvable : mettez Windows à jour (Windows 10 version 1803 ou plus récente), puis relancez.' }
  Info "Installation de Python $PyVersion (portable, dans $dest, sans droits administrateur)..."
  $tmp = Join-Path $env:TEMP ('lumen-python-' + [guid]::NewGuid())
  New-Item -ItemType Directory -Force -Path $tmp | Out-Null
  try {
    $archive = Join-Path $tmp $fichier
    try { Invoke-WebRequest $url -OutFile $archive -UseBasicParsing } catch { Die 'Téléchargement de Python impossible : vérifiez la connexion, puis relancez.' }
    if ((Get-FileHash $archive -Algorithm SHA256).Hash.ToLower() -ne $portable.Sha256) { Die 'Empreinte SHA-256 de Python incorrecte : téléchargement corrompu.' }
    $code = Invoke-Journal $tar @('-xzf', $archive, '-C', $tmp) $JournalMoteur
    if ($code -ne 0 -or -not (Test-Path -LiteralPath (Join-Path $tmp 'python\python.exe'))) { Die "Impossible de décompresser Python : voir $JournalMoteur" }
    if (Test-Path -LiteralPath $dest) { Remove-Item -LiteralPath $dest -Recurse -Force }
    Move-Item -LiteralPath (Join-Path $tmp 'python') -Destination $dest
  } finally {
    Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue
  }
  if (-not (Test-Python $PyPortable $portable.Machine)) { Die 'Le Python portable ne démarre pas sur ce PC.' }
  Ok "Python $(Get-VersionPython $PyPortable) installé (empreinte vérifiée)"
}

# Paquets aux versions figées ? (lu par importlib.metadata, sans rien charger) ; Get-VersionsMoteur : « Python x, NumPy y »
function Test-VenvAJour {
  if (-not (Test-Path -LiteralPath $VenvPy) -or -not (Test-Path -LiteralPath $Exigences) -or -not (Test-Path -LiteralPath $Controle)) { return $false }
  return ((Invoke-Sortie $VenvPy @($Controle, '--exigences', $Exigences)).Code -eq 0)
}
function Get-VersionsMoteur { (Invoke-Sortie $VenvPy @($Controle, '--exigences', $Exigences)).Texte }

# Crée moteur\.venv avec ce Python ; -Vider le refait de zéro (environnement abîmé, d'une autre machine, trop ancien)
function New-Venv([string]$py, [switch]$Vider) {
  $arguments = @('-m', 'venv')
  if ($Vider) { $arguments += '--clear' }
  $arguments += $Venv
  if ($DryRun) { Would "$py $($arguments -join ' ')"; return }
  if ((Invoke-Journal $py $arguments $JournalMoteur) -ne 0) {
    Die "Impossible de créer l'environnement du moteur (Lumen est-il ouvert ? fermez-le, puis relancez) : voir $JournalMoteur"
  }
}

function Install-Paquets {
  $code = Invoke-Journal $VenvPy @('-m', 'pip', 'install', '--disable-pip-version-check', '--no-input', '--only-binary=:all:', '-r', $Exigences) $JournalMoteur
  return ($code -eq 0)
}

function Install-MoteurWindows {
  Step "Moteur de Lumen (fait tourner les modèles d'IA)"
  $env:PYTHONUTF8 = '1' # Python écrit en UTF-8 (les accents de ses messages), lu tel quel grâce à [Console]::OutputEncoding
  $portable = $PyPortables[$archMoteur]
  if (-not (Test-Path -LiteralPath $Exigences)) {
    if ($DryRun -and -not (Test-Path -LiteralPath $MoteurDir)) {
      Would "préparerait le moteur dans $Venv (Python $PyVersion portable, NumPy, regex, Jinja2, Pillow, bibliothèques ggml)"
      return
    }
    Die "Fichier introuvable : $Exigences (Lumen incomplet ? relancez l'installation)."
  }

  # 1. Python et moteur\.venv
  $aJour = Test-VenvAJour
  if ($aJour) {
    Ok "Moteur prêt : $Venv ($(Get-VersionsMoteur))"
  } else {
    if (-not $DryRun) {
      New-Item -ItemType Directory -Force -Path $LumenHome | Out-Null
      Set-Content -Path $JournalMoteur -Value '' -Encoding UTF8
    }
    $py = $null
    foreach ($c in @($env:LUMEN_PYTHON, $PyPortable)) { if ($c -and (Test-Python $c $portable.Machine)) { $py = $c; break } }
    if ($py) {
      Ok "Python $(Get-VersionPython $py) trouvé : $py"
    } elseif ($DryRun) {
      Would "installerait Python $PyVersion portable (python-build-standalone, empreinte SHA-256 vérifiée) dans $(Split-Path $PyPortable)"
      $py = $PyPortable
    } else {
      Install-PythonPortable $portable
      $py = $PyPortable
    }
    if ((Test-Path -LiteralPath $VenvPy) -and (Test-Python $VenvPy $portable.Machine)) {
      Info 'Environnement du moteur déjà là : mise à niveau des paquets.'
    } elseif (Test-Path -LiteralPath $Venv) {
      New-Venv $py -Vider # il se recrée en quelques secondes : rien d'autre n'y vit
    } else {
      New-Venv $py
    }
    if ($DryRun) {
      Would "installerait dans $Venv : $((Get-Content -LiteralPath $Exigences | Where-Object { $_ -and $_ -notmatch '^\s*#' }) -join ' ')"
    } else {
      Info 'Installation de NumPy, regex, Jinja2 et Pillow (quelques minutes la première fois)...'
      if (-not (Install-Paquets)) {
        Warn "L'installation n'a pas abouti : l'environnement du moteur est refait de zéro, puis elle reprend."
        New-Venv $py -Vider
        if (-not (Install-Paquets)) { Die "L'installation des paquets du moteur a échoué : voir $JournalMoteur" }
      }
      if (-not (Test-VenvAJour)) { Die "Les paquets du moteur ne sont pas aux versions attendues : voir $JournalMoteur" }
      $aJour = $true
      Ok "Moteur installé : $Venv ($(Get-VersionsMoteur))"
    }
  }

  # 2. Bibliothèques de calcul ggml, déjà compilées et livrées avec Lumen : empreintes, chargement sur le processeur et
  #    variante retenue pour ce processeur. Rien n'est copié ailleurs : le moteur les prend là.
  if ($aJour) {
    Push-Location $MoteurDir
    try { $r = Invoke-Sortie $VenvPy @($Controle, '--ggml') } finally { Pop-Location }
    if ($r.Code -eq 0) {
      Ok $r.Texte
    } elseif ($r.Code -eq 2) {
      Warn $r.Texte
      Info "« lumen update » apportera de quoi faire tourner vos modèles."
    } else {
      if ($r.Texte) { Warn $r.Texte } else { Warn 'Les bibliothèques de calcul (ggml) ne se chargent pas sur ce PC.' }
      Info "Relancez l'installation ; si le problème reste, « lumen doctor » donnera le détail."
    }
  } else {
    Would "vérifierait les empreintes SHA-256 de moteur\ggml\build-windows-$archMoteur, puis y choisirait la variante adaptée au processeur"
  }

  # 3. Le moteur répond-il ? Sa liste de modèles sur un dossier vide (sans aucun calcul)
  if ($aJour) {
    $vide = Join-Path $env:TEMP ('lumen-vide-' + [guid]::NewGuid())
    New-Item -ItemType Directory -Force -Path $vide | Out-Null
    Push-Location $MoteurDir
    try { $r = Invoke-Sortie $VenvPy @('-m', 'lumen_moteur', '--lister', $vide) } finally {
      Pop-Location
      Remove-Item -LiteralPath $vide -Recurse -Force -ErrorAction SilentlyContinue
    }
    if ($r.Code -eq 0 -and $r.Texte -match '"modeles"') { Ok 'Le moteur se lance correctement' }
    else { Warn "Le moteur ne se lance pas encore : « lumen doctor » donnera le détail." }
  }

  # 4. Où Lumen range les modèles qu'il télécharge pour le moteur
  if (Test-Path -LiteralPath $Bibliotheque) { Ok "Dossier des modèles : $Bibliotheque" }
  elseif ($DryRun) { Would "créerait le dossier des modèles $Bibliotheque" }
  else { New-Item -ItemType Directory -Force -Path $Bibliotheque | Out-Null; Ok "Dossier des modèles créé : $Bibliotheque" }

  # Certificats : le Python du moteur lit le magasin de certificats de Windows, mais un Windows neuf ne le remplit qu'à
  # la demande, quand Windows lui-même vérifie un site (essai P1 : « CERTIFICATE_VERIFY_FAILED » vers Hugging Face).
  # Une requête HEAD faite par Windows vers chaque hôte des téléchargements de modèles y installe leurs racines (rien
  # n'est téléchargé ; sans réseau, sans effet).
  if ($DryRun) {
    Would 'ferait vérifier par Windows les certificats de huggingface.co et de ses serveurs de fichiers'
  } else {
    foreach ($hote in $HotesModeles) {
      try { Invoke-WebRequest -Uri $hote -Method Head -UseBasicParsing -TimeoutSec 15 -MaximumRedirection 0 | Out-Null } catch { }
    }
  }

  # 5. Emplacement des cartes graphiques (lots P2 : Vulkan, P3 : CUDA). Pour l'instant, le moteur ne calcule que sur le
  #    processeur. Plus tard, build-windows-<arch>\ contiendra aussi ggml-vulkan.dll (toujours installé : léger, toutes
  #    marques) et ggml-cuda.dll (proposé si une carte NVIDIA est là) : vérifiés avec le reste (SHA256SUMS), ils seront
  #    choisis ici selon la carte repérée.
  $carte = $null
  try {
    $carte = Get-CimInstance Win32_VideoController -ErrorAction Stop | ForEach-Object { $_.Name } |
      Where-Object { $_ -and $_ -notmatch 'Basic|Remote|Virtual|Hyper-V|Parsec|Citrix' } | Select-Object -First 1
  } catch { }
  Info "Le moteur calcule sur le processeur pour l'instant ; les cartes graphiques (Vulkan, puis CUDA pour NVIDIA) arrivent bientôt."
  if ($carte) { Info "Carte graphique repérée : $carte. Elle servira dès que ce sera prêt (« lumen update »)." }
}
Install-MoteurWindows

# ── 5. Modèle d'IA ────────────────────────────────────────────────────────────
# Le modèle conseillé pour ce PC (scripts\conseil-modele.mjs, le même conseil qu'install.sh) : mémoire, place sur le
# disque, et familles que le moteur lit sous Windows (ARCHITECTURES_GGML de moteur\lumen_moteur\catalogue.py ; le
# moteur calcule sur le processeur). Téléchargé seulement après un « oui » tapé ; « liste » ou un numéro en choisit un
# autre. Jamais un modèle géant (Mac à puce Apple seulement).
$script:ATelecharger = $false
$script:ModeleChoisi = $null

# Modèles déjà prêts pour le moteur : noms (« lumen-… ») et empreintes de leurs fichiers (fiche lumen.json), pour
# reconnaître aussi un modèle repris d'Ollama sous un autre nom (comme catalogueInstalle dans Lumen)
function Get-ModelesPrets {
  $prets = [pscustomobject]@{ Noms = @(); Empreintes = @() }
  if (-not (Test-Path -LiteralPath $VenvPy)) { return $prets }
  Push-Location $MoteurDir
  try { $r = Invoke-Sortie $VenvPy @('-m', 'lumen_moteur', '--lister') } finally { Pop-Location }
  if ($r.Code -ne 0 -or -not $r.Texte) { return $prets }
  try { $liste = @(($r.Texte | ConvertFrom-Json).modeles) } catch { return $prets }
  foreach ($m in $liste) {
    if (-not $m.pris_en_charge -or $m.embeddings) { continue }
    $prets.Noms += [string]$m.nom
    if (-not $m.fiche) { continue }
    try {
      $fiche = Get-Content -LiteralPath $m.fiche -Raw -Encoding UTF8 | ConvertFrom-Json
      if ($fiche.sha256) { foreach ($p in $fiche.sha256.PSObject.Properties) { $prets.Empreintes += ([string]$p.Value).ToLowerInvariant() } }
    } catch { }
  }
  return $prets
}

function Test-Pret($e, $prets) { ($prets.Noms -contains $e.nom) -or ($prets.Empreintes -contains ([string]$e.sha256).ToLowerInvariant()) }

# Réponse tapée, en minuscules ; $null s'il n'y a personne pour répondre (pas de console)
function Read-Reponse([string]$question) {
  try {
    if ([Console]::IsInputRedirected -or -not [Environment]::UserInteractive) { return $null }
    $r = Read-Host "  $question"
  } catch { return $null }
  if ($null -eq $r) { return $null }
  return $r.Trim().ToLowerInvariant()
}

function Show-ListeModeles($liste, $prets) {
  Write-Host ''
  foreach ($e in $liste) {
    $marque = ''
    if (Test-Pret $e $prets) { $marque += ' - déjà prêt' }
    if (-not $e.place) { $marque += " - il faut $($e.placeNecessaire) libres" }
    Write-Host ('  {0,2}. ' -f $e.numero) -NoNewline
    Write-Host $e.titre -NoNewline -ForegroundColor White
    Write-Host " ($($e.taille)) - $($e.usage)$marque" -NoNewline
    Write-Host " - $($e.desc)" -ForegroundColor DarkGray
  }
  Info 'Tous les modèles du catalogue : dans Lumen, page Modèles.'
}

# Retient ce modèle (une entrée de la liste) pour le téléchargement, fait après la préparation de Lumen
function Select-Retenu($e, $prets) {
  if (Test-Pret $e $prets) { Ok "$($e.titre) est déjà prêt : rien à télécharger."; return }
  if (-not $e.place) {
    Warn "Pas assez de place pour $($e.titre) : il faut $($e.placeNecessaire) libres sur le disque (le modèle et une marge)."
    Info 'Libérez de l''espace, puis tapez « lumen modele ».'
    return
  }
  $script:ATelecharger = $true
  $script:ModeleChoisi = $e
  if ($ModeModele) { Ok "D'accord : le téléchargement commence." } else { Ok "D'accord : le téléchargement se fera après la préparation de Lumen." }
}

# Un autre modèle : la liste, un numéro, puis « oui ». $choix : numéro déjà tapé (ou vide).
function Select-DansListe($liste, $prets, [string]$choix) {
  Show-ListeModeles $liste $prets
  if (-not $choix) { $choix = Read-Reponse "Numéro du modèle (Entrée : aucun) [1-$($liste.Count)]" }
  if (-not $choix -or $choix -notmatch '^\d+$') { Info 'Rien n''est téléchargé. Plus tard : « lumen modele ».'; return }
  $n = [int]$choix
  if ($n -lt 1 -or $n -gt $liste.Count) { Warn "Pas de modèle n° $n : rien n'est téléchargé. Plus tard : « lumen modele »."; return }
  $e = $liste[$n - 1]
  if ((Test-Pret $e $prets) -or -not $e.place) { Select-Retenu $e $prets; return }
  $r = Read-Reponse "Télécharger $($e.titre) ($($e.resteTexte)) ? Tapez « oui » pour confirmer [oui/Non]"
  if ($r -in @('o', 'oui', 'y', 'yes')) { Select-Retenu $e $prets } else { Info 'Rien n''est téléchargé. Plus tard : « lumen modele ».' }
}

function Select-Modele {
  Step "Modèle d'IA"
  if ($env:LUMEN_NO_MODEL -eq '1') { Info 'Aucun modèle proposé (LUMEN_NO_MODEL=1).'; return }
  $prets = Get-ModelesPrets
  if ($prets.Noms.Count) {
    Ok "Le moteur a déjà $($prets.Noms.Count) modèle(s) prêt(s) : $(($prets.Noms | ForEach-Object { "lumen/$_" }) -join ', ')"
    if (-not $ModeModele) { Info 'Pour en ajouter un : « lumen modele ».'; return }
  }
  $outil = Join-Path $AppDir 'scripts\conseil-modele.mjs'
  if (-not (Test-Path -LiteralPath $outil) -or -not (Has node)) {
    if ($DryRun) { Would "proposerait le modèle conseillé pour $ramGB Go de mémoire (catalogue de Lumen, lu une fois Lumen et Node.js en place)" }
    else {
      Warn 'Conseil de modèle impossible (scripts\conseil-modele.mjs ou Node.js introuvable) : Lumen s''installe sans modèle.'
      Info 'Plus tard : « lumen modele », ou dans Lumen, page Modèles.'
    }
    return
  }
  $arguments = @($outil, '--systeme', 'windows', '--memoire', "$ramGB", '--format', 'json')
  if ($null -ne $LibreSimule) { $arguments += @('--libre', "$LibreSimule") }
  $r = Invoke-Sortie 'node' $arguments
  $c = $null
  if ($r.Code -eq 0) { try { $c = $r.Texte | ConvertFrom-Json } catch { $c = $null } }
  if (-not $c) {
    Warn 'Conseil de modèle impossible (catalogue de Lumen illisible ?) : Lumen s''installe sans modèle.'
    Info 'Plus tard : « lumen modele », ou dans Lumen, page Modèles.'
    return
  }
  # messages : des paires [niveau, texte] (une boucle simple : un tube déroulerait chaque paire)
  foreach ($m in @($c.messages)) {
    if ($null -eq $m) { continue }
    if ($m[0] -eq 'avertissement') { Warn $m[1] } else { Info $m[1] }
  }
  $liste = @($c.liste | Where-Object { $null -ne $_ })
  if (-not $liste.Count) { Info 'Lumen s''installe quand même. Plus tard : « lumen modele ».'; return }
  $conseil = $c.conseil
  if (-not $conseil) { Show-ListeModeles $liste $prets; return } # rien ne tient sur le disque : combien libérer
  Write-Host "`n  Conseillé pour votre PC ($ramGB Go de mémoire) : " -NoNewline
  Write-Host "$($conseil.titre) ($($conseil.taille))" -ForegroundColor White
  Info $conseil.desc
  $pret = Test-Pret $conseil $prets
  if ($pret) {
    Ok 'Il est déjà prêt dans Lumen.'
  } else {
    Info "Fluide sur ce PC ; téléchargé depuis Hugging Face, vérifié (SHA-256), rangé dans $($conseil.dossier)"
    Info 'et préparé tout seul : prêt dans Lumen sans rien régler.'
    if ($conseil.resteTexte -ne $conseil.taille) { Info "Déjà en partie téléchargé : il reste $($conseil.resteTexte), la suite reprend là où elle s'était arrêtée." }
  }
  if ($DryRun) { Would 'proposerait aussi, avec « liste » :'; Show-ListeModeles $liste $prets }
  if ($pret) {
    if (-not $ModeModele) { return }
    $rep = Read-Reponse 'Tapez « liste » pour télécharger un autre modèle, ou Entrée pour terminer [liste/Entrée]'
  } else {
    $rep = Read-Reponse "Télécharger $($conseil.titre) ($($conseil.resteTexte)) ? Tapez « oui » pour confirmer, ou « liste » pour en choisir un autre [oui/Non/liste]"
  }
  if ($null -eq $rep) { Info 'Pas de console pour vous le demander : rien n''est téléchargé. Plus tard : « lumen modele ».'; return }
  if ($rep -in @('o', 'oui', 'y', 'yes')) { if ($pret) { Info 'Rien à télécharger.' } else { Select-Retenu $conseil $prets } }
  elseif ($rep -in @('l', 'liste', 'a', 'autre', 'autres')) { Select-DansListe $liste $prets '' }
  elseif ($rep -match '^\d+$') { Select-DansListe $liste $prets $rep }
  else { Info 'Rien n''est téléchargé. Plus tard : « lumen modele ».' }
}

# Le téléchargement, par le moteur lui-même comme la page Modèles de Lumen (moteur\lumen_moteur\telechargement.py) :
# place vérifiée avant de commencer, empreintes SHA-256 du catalogue comparées à Hugging Face puis au fichier reçu,
# reprise après une coupure (relancer « lumen modele » reprend là où il s'est arrêté), rangé dans
# %USERPROFILE%\.lumen\modeles\<modèle>\ et préparé (fiche lumen.json) : prêt dans Lumen sans rien régler.
function Invoke-TelechargementModele {
  if (-not $script:ATelecharger) { return }
  $m = $script:ModeleChoisi
  Step "Téléchargement de $($m.titre) ($($m.resteTexte))"
  $tele = @('-m', 'lumen_moteur.telechargement') + @($m.arguments) + @('--lisible')
  if ($DryRun) {
    Would "python -m lumen_moteur.telechargement $(@($m.arguments)[0]) ... --lisible (dans $MoteurDir)"
    Would "  place vérifiée, empreintes SHA-256 du catalogue, reprise après coupure, rangé dans $($m.dossier), préparé pour Lumen"
    return
  }
  if (-not (Test-Path -LiteralPath $VenvPy)) {
    Warn 'Le moteur n''est pas installé : rien n''est téléchargé. Relancez l''installation, puis tapez « lumen modele ».'
    return
  }
  Info 'De quelques minutes à quelques heures selon la taille et la connexion ; Ctrl+C l''arrête, « lumen modele » le reprend.'
  $env:PYTHONUTF8 = '1'
  $avant = $ErrorActionPreference
  $ErrorActionPreference = 'Continue'
  Push-Location $MoteurDir
  try { & $VenvPy @tele; $code = $LASTEXITCODE } catch { $code = -1 } finally { Pop-Location; $ErrorActionPreference = $avant }
  if ($code -eq 0) { Ok "$($m.titre) est prêt : dans Lumen, choisissez « $($m.titre) »." }
  elseif ($code -eq 130) { Warn 'Téléchargement interrompu : « lumen modele » le reprendra là où il s''est arrêté.' }
  else { Warn 'Le téléchargement n''a pas abouti (raison ci-dessus) : « lumen modele » le reprendra là où il s''est arrêté.' }
}

Select-Modele   # la seule question : posée tôt, pour que vous puissiez ensuite laisser l'installation se faire
if ($ModeModele) {
  # « lumen modele » : le moteur (vérifié, réparé si besoin), le choix du modèle et son téléchargement, rien d'autre
  Invoke-TelechargementModele
  Write-Host ''
  return
}

# ── 6. Dépendances et construction ────────────────────────────────────────────
Step 'Dépendances de Lumen'
$buildLog = Join-Path $LumenHome 'build.log'
if ($DryRun) {
  Would "npm ci (dépendances de l'interface) puis npm run build (construction), dans $AppDir"
  Would 'noterait les repères de la mise à jour au lancement (scripts\reconstruction.mjs : dépendances, moteur, ggml)'
} else {
  Set-Location $AppDir
  Info 'npm ci (quelques minutes la première fois)...'
  # npm.cmd (et non npm.ps1) : fonctionne même quand Windows bloque les scripts PowerShell
  npm.cmd ci --no-audit --no-fund --loglevel=error
  if ($LASTEXITCODE -ne 0) { Die 'npm ci a échoué.' }
  Ok 'Dépendances installées'
  Info "Construction de l'application..."
  cmd /c "npm.cmd run build > `"$buildLog`" 2>&1"
  if ($LASTEXITCODE -ne 0) { Die "La construction a échoué : voir $buildLog" }
  Ok 'Application construite'
  # Mise à jour au lancement (scripts\reconstruction.mjs) : après un simple « git pull », Lumen refait tout seul, avant
  # de servir, ce qui ne correspond plus (npm ci, construction, paquets du moteur). dist\ vient d'être marqué par la
  # construction ; ici, les dépendances, le moteur et les bibliothèques ggml sont notés comme vérifiés, pour que le
  # premier lancement n'ait rien à refaire. Sans effet sur l'installation si cela échoue.
  if (Test-Path (Join-Path $AppDir 'scripts\reconstruction.mjs')) { $null = Invoke-Sortie 'node' @('scripts/reconstruction.mjs', '--sans-attente') }
}

# ── 7. Téléchargement du modèle (seulement après un « oui ») ───────────────────
Invoke-TelechargementModele

# ── 8. Vérification ───────────────────────────────────────────────────────────
Step 'Vérification'
$doctor = Join-Path $AppDir 'scripts\doctor.mjs'
if ((Test-Path $doctor) -and (Has node)) {
  Push-Location $AppDir
  node scripts/doctor.mjs --quiet
  if ($LASTEXITCODE -ne 0) { Warn 'Certaines vérifications ont échoué (détails ci-dessus).' }
  Pop-Location
} elseif ($DryRun) {
  Would 'node scripts/doctor.mjs --quiet (tout vérifier)'
}

# ── 9. Commande « lumen », application de bureau et raccourcis ─────────────────
$launcher = Join-Path $LumenHome 'lumen.ps1'
# Application de bureau (bureau\windows\Lumen.cs) : Lumen dans sa propre fenêtre (Edge en mode application), une icône
# près de l'horloge, le serveur sans console. Compilée ici par le compilateur C# du .NET Framework 4 livré avec Windows
# 10 et 11 (rien n'est téléchargé) en $LumenHome\Lumen.exe, avec son icône Lumen.ico et Lumen.ini (où sont Lumen et
# Node.js). Sans ce compilateur, les raccourcis gardent l'ancien lanceur (lumen.ps1). La commande « lumen » ne change pas.
$Bureau = Join-Path $LumenHome 'Lumen.exe'
$IconeBureau = Join-Path $LumenHome 'Lumen.ico'
$SourceBureau = Join-Path $AppDir 'bureau\windows\Lumen.cs'
$Csc = @('Framework64', 'Framework') | ForEach-Object { Join-Path $env:SystemRoot "Microsoft.NET\$_\v4.0.30319\csc.exe" } |
  Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
$AppliBureau = $false

# Compile Lumen.cs vers $sortie, avec l'icône $ico si elle est donnée ; vrai si la compilation a réussi
function Build-Bureau([string]$sortie, [string]$ico, [string]$journal) {
  $arguments = @('/nologo', '/target:winexe', '/optimize+', '/codepage:65001', '/utf8output', "/out:$sortie",
    '/reference:System.Windows.Forms.dll', '/reference:System.Drawing.dll')
  if ($ico) { $arguments += "/win32icon:$ico" }
  $arguments += $SourceBureau
  Remove-Item -LiteralPath $sortie -Force -ErrorAction SilentlyContinue
  return (((Invoke-Journal $Csc $arguments $journal) -eq 0) -and (Test-Path -LiteralPath $sortie))
}

# Lance un programme et attend sa fin (un programme à fenêtres n'est pas attendu par PowerShell) ; son code de sortie
function Invoke-Attente([string]$exe, [string]$arguments) {
  try {
    $psi = New-Object Diagnostics.ProcessStartInfo($exe, $arguments)
    $psi.UseShellExecute = $false
    $p = [Diagnostics.Process]::Start($psi)
    if (-not $p.WaitForExit(60000)) { return -1 }
    return $p.ExitCode
  } catch { return -1 }
}

# Vrai si Lumen.exe est prêt (compilé maintenant, ou celui d'une installation précédente si la compilation échoue)
function Install-Bureau {
  if (-not (Test-Path -LiteralPath $SourceBureau)) {
    Warn "Application de bureau introuvable ($SourceBureau) : Lumen garde l'ancien lanceur."
    return $false
  }
  if (-not $Csc) {
    Warn "Compilateur C# du .NET Framework 4 introuvable : Lumen garde l'ancien lanceur (une fenêtre PowerShell et le navigateur)."
    return $false
  }
  $journal = Join-Path $LumenHome 'bureau-compilation.log'
  Set-Content -LiteralPath $journal -Value '' -Encoding UTF8
  $nouveau = "$Bureau.nouveau"
  $avecIcone = "$Bureau.icone"
  if (-not (Build-Bureau $nouveau '' $journal)) {
    Remove-Item -LiteralPath $nouveau -Force -ErrorAction SilentlyContinue
    if (Test-Path -LiteralPath $Bureau) { Warn "La compilation de l'application de bureau a échoué (voir $journal) : la précédente est gardée."; return $true }
    Warn "La compilation de l'application de bureau a échoué (voir $journal) : Lumen garde l'ancien lanceur."
    return $false
  }
  # L'icône est dessinée par Lumen.exe lui-même (--ecrire-icone), puis intégrée au programme (deuxième compilation)
  $code = Invoke-Attente $nouveau "--ecrire-icone `"$IconeBureau`""
  if ($code -eq 0 -and (Test-Path -LiteralPath $IconeBureau)) {
    if (Build-Bureau $avecIcone $IconeBureau $journal) {
      try { Move-Item -LiteralPath $avecIcone -Destination $nouveau -Force -ErrorAction Stop } catch { } # sinon : sans icône intégrée
    }
    Remove-Item -LiteralPath $avecIcone -Force -ErrorAction SilentlyContinue
  } else {
    Warn "L'icône de Lumen n'a pas pu être écrite ($IconeBureau) : les raccourcis prennent celle du programme."
  }
  # Lumen.exe déjà en marche : Windows refuse de l'effacer mais permet de le renommer ; il finit sa course, le nouveau
  # sert dès le prochain lancement. Les anciens renommés partent à l'installation suivante.
  Get-ChildItem -LiteralPath $LumenHome -Filter 'Lumen.exe.ancien-*' -ErrorAction SilentlyContinue |
    Remove-Item -Force -ErrorAction SilentlyContinue
  try {
    if (Test-Path -LiteralPath $Bureau) {
      try { Remove-Item -LiteralPath $Bureau -Force -ErrorAction Stop }
      catch { Rename-Item -LiteralPath $Bureau -NewName ('Lumen.exe.ancien-' + [guid]::NewGuid().ToString('N').Substring(0, 8)) -ErrorAction Stop }
    }
    Move-Item -LiteralPath $nouveau -Destination $Bureau -ErrorAction Stop
  } catch {
    Remove-Item -LiteralPath $nouveau -Force -ErrorAction SilentlyContinue
    Warn "Lumen.exe ne peut pas être remplacé : fermez Lumen (icône près de l'horloge, « Quitter Lumen »), puis relancez l'installation."
    return (Test-Path -LiteralPath $Bureau)
  }
  Ok "Application de bureau : $Bureau (sa fenêtre, une icône près de l'horloge, le serveur sans console)"
  return $true
}

if ($env:LUMEN_NO_SHORTCUTS -ne '1') {
  Step 'Application de bureau et raccourcis'
  if ($DryRun) {
    Would "écrirait la commande $LumenHome\lumen.cmd (lancer, « lumen modele », « lumen doctor », « lumen update »)"
    Would "ajouterait $LumenHome au PATH de votre compte (une seule fois)"
    if ($Csc) {
      Would "compilerait l'application de bureau (bureau\windows\Lumen.cs) en $Bureau avec $Csc, puis écrirait son icône $IconeBureau et $LumenHome\Lumen.ini"
      Would 'créerait les raccourcis « Lumen » du Menu Démarrer et du Bureau, vers Lumen.exe'
    } else {
      Would "garderait l'ancien lanceur : compilateur C# du .NET Framework 4 introuvable"
      Would 'créerait les raccourcis « Lumen » du Menu Démarrer et du Bureau'
    }
  } else {
    $nodeBin = Split-Path (Get-Command node).Source
    # Modèle sans expansion (@' '@) : les variables du lanceur restent intactes, seuls les __CHAMPS__ sont remplacés
    $tpl = @'
# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
# Lance Lumen : le serveur local, puis le navigateur. Après un simple « git pull », Lumen se remet d'abord à jour.
#   lumen          lancer                 lumen modele   choisir et télécharger un modèle
#   lumen doctor   tout vérifier          lumen update   mettre à jour
$env:Path = '__NODE_BIN__;' + $env:Path
Set-Location '__APP_DIR__'
if ($args[0] -eq 'update') { & powershell -NoProfile -ExecutionPolicy Bypass -File '__APP_DIR__\install.ps1'; exit }
if ($args[0] -eq 'doctor') { node scripts/doctor.mjs; exit }
if ($args[0] -eq 'modele') { & powershell -NoProfile -ExecutionPolicy Bypass -File '__APP_DIR__\install.ps1' --modele; exit }
function Up($u) { try { Invoke-WebRequest $u -UseBasicParsing -TimeoutSec 2 | Out-Null; $true } catch { $false } }
$url = 'http://127.0.0.1:4173'
if (Up $url) { Start-Process $url; exit }
# Ouvre le navigateur dès que le serveur répond (petit processus en arrière-plan)
Start-Process powershell -WindowStyle Hidden -ArgumentList '-NoProfile', '-Command', "for (`$i = 0; `$i -lt 60; `$i++) { try { Invoke-WebRequest '$url' -UseBasicParsing -TimeoutSec 1 | Out-Null; Start-Process '$url'; break } catch { Start-Sleep -Milliseconds 500 } }"
Write-Host "Lumen tourne sur $url - fermez cette fenêtre pour l'arrêter." -ForegroundColor Yellow
# Après un « git pull » : dépendances (npm ci), interface (vite build) et paquets du moteur remis à jour AVANT de servir,
# avec une page « Lumen se met à jour » sur le port pendant ce temps (scripts\reconstruction.mjs ; journal : build.log)
if (Test-Path 'scripts\reconstruction.mjs') { node scripts/reconstruction.mjs --port 4173 }
node node_modules/vite/bin/vite.js preview --host 127.0.0.1 --port 4173 --strictPort
'@
    function Q($s) { $s.Replace("'", "''") } # apostrophes dans les chemins (ex. C:\Users\O'Brien)
    $tpl.Replace('__NODE_BIN__', (Q $nodeBin)).Replace('__APP_DIR__', (Q $AppDir)) |
      Set-Content -Path $launcher -Encoding UTF8
    "@powershell -NoProfile -ExecutionPolicy Bypass -File `"%~dp0lumen.ps1`" %*" | Set-Content -Path (Join-Path $LumenHome 'lumen.cmd') -Encoding ASCII
    Ok "Commande : $LumenHome\lumen.cmd"

    # « lumen » dans tous les terminaux (PATH de l'utilisateur, sans droits admin)
    $userPath = [Environment]::GetEnvironmentVariable('Path', 'User')
    if (-not ($userPath -split ';' | Where-Object { $_ -eq $LumenHome })) {
      [Environment]::SetEnvironmentVariable('Path', ($userPath.TrimEnd(';') + ";$LumenHome"), 'User')
    }

    # Application de bureau : où sont Lumen et Node.js (les mêmes que lumen.ps1), puis le programme et son icône
    @('# Lumen.exe (application de bureau) : où sont Lumen et Node.js. Écrit par install.ps1.', "app=$AppDir", "node=$nodeBin") |
      Set-Content -LiteralPath (Join-Path $LumenHome 'Lumen.ini') -Encoding UTF8
    $AppliBureau = Install-Bureau

    # Raccourcis Menu Démarrer et Bureau : l'application de bureau, sinon l'ancien lanceur
    $shell = New-Object -ComObject WScript.Shell
    foreach ($dir in @([Environment]::GetFolderPath('Programs'), [Environment]::GetFolderPath('Desktop'))) {
      $lnk = $shell.CreateShortcut((Join-Path $dir 'Lumen.lnk'))
      if ($AppliBureau) {
        $lnk.TargetPath = $Bureau
        $lnk.Arguments = ''
        $lnk.WorkingDirectory = $LumenHome
        $lnk.WindowStyle = 1 # normale (Lumen.exe n'a pas de fenêtre à lui : celle de Lumen est dans Edge)
        if (Test-Path -LiteralPath $IconeBureau) { $lnk.IconLocation = "$IconeBureau,0" } else { $lnk.IconLocation = "$Bureau,0" }
      } else {
        $lnk.TargetPath = 'powershell.exe'
        $lnk.Arguments = "-NoProfile -ExecutionPolicy Bypass -File `"$launcher`""
        $lnk.WorkingDirectory = $AppDir
        $lnk.WindowStyle = 7 # réduite
      }
      $lnk.Description = "Lumen - interface pour vos modèles d'IA locaux"
      $lnk.Save()
    }
    if ($AppliBureau) { Ok 'Raccourcis : Menu Démarrer et Bureau (application de bureau)' } else { Ok 'Raccourcis : Menu Démarrer et Bureau' }
  }
}

# ── 10. Lancement ─────────────────────────────────────────────────────────────
if ($DryRun) {
  Write-Host "`n  Fin de l'essai à blanc : rien n'a été modifié.`n" -ForegroundColor Green
} else {
  Write-Host "`n  Lumen est installé." -ForegroundColor Green
  Info 'Lancer plus tard : raccourci « Lumen », ou « lumen » dans un nouveau terminal. Vérifier : « lumen doctor ».'
  if (-not $script:ATelecharger -and -not (Get-ModelesPrets).Noms.Count) {
    Info 'Ajouter un modèle : « lumen modele » (le modèle conseillé pour ce PC), ou dans Lumen, page Modèles.'
  }
  if ($env:LUMEN_NO_LAUNCH -ne '1' -and $env:LUMEN_NO_SHORTCUTS -ne '1') {
    # Application de bureau : sa fenêtre s'ouvre dès que le serveur répond, et ce terminal peut être fermé
    if ($AppliBureau) { Start-Process -FilePath $Bureau }
    else { & powershell -NoProfile -ExecutionPolicy Bypass -File $launcher }
  }
}
