# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
# Exécute UNE commande de l'IA dans la console visible (lancé par lumen-console.ps1, dans la session de l'utilisateur :
# ce qu'elle ouvre s'affiche sur le bureau). Sortie à l'écran ET dans C:\lumen\console\<id>.log (renvoyée à l'IA).
# Code de sortie : celui du dernier programme, sinon 1 si une erreur PowerShell non traitée s'est affichée (les
# erreurs captées par try/catch ou -ErrorAction SilentlyContinue, et le stderr des programmes, ne comptent pas).
param([Parameter(Mandatory = $true)][string]$__lumenId)
$ErrorActionPreference = 'Continue'
$ProgressPreference = 'SilentlyContinue'
if ($PSStyle) { $PSStyle.OutputRendering = 'PlainText' }
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
[Console]::InputEncoding = [Text.UTF8Encoding]::new($false)
$OutputEncoding = [Text.UTF8Encoding]::new($false)
$env:Path = [Environment]::GetEnvironmentVariable('Path', 'Machine') + ';' + [Environment]::GetEnvironmentVariable('Path', 'User')

$__lumenQ = 'C:\lumen\console'
$__lumenLog = [IO.StreamWriter]::new("$__lumenQ\$__lumenId.log", $true, [Text.UTF8Encoding]::new($false))
$__lumenLog.AutoFlush = $true
function global:__LumenLigne([string]$t, [string]$couleur) {
  $__lumenLog.WriteLine($t)
  if ($couleur) { Write-Host $t -ForegroundColor $couleur } else { Write-Host $t }
}

$__lumenReq = Get-Content -LiteralPath "$__lumenQ\$__lumenId.json" -Raw -Encoding utf8 | ConvertFrom-Json
try { Set-Location -LiteralPath $__lumenReq.cwd -ErrorAction Stop }
catch { __LumenLigne "Dossier introuvable dans la machine : $($__lumenReq.cwd)" Red; exit 1 }
$__lumenScript = [IO.File]::ReadAllText("$__lumenQ\$__lumenId.ps1")

# Un programme à fenêtre appelé par son nom (« notepad a.txt », « .\app.exe », « explorer . ») s'ouvre sur le bureau
# sans bloquer la commande, comme dans un PowerShell ordinaire (ici la sortie est capturée : PowerShell attendrait
# sinon qu'on ferme la fenêtre).
function global:__LumenEstGraphique([string]$p) {
  try {
    $f = [IO.File]::OpenRead($p)
    try {
      $b = [IO.BinaryReader]::new($f)
      $f.Position = 0x3C
      $f.Position = $b.ReadInt32() + 0x5C # sous-système PE : 2 = fenêtres, 3 = console
      return $b.ReadUInt16() -eq 2
    } finally { $f.Dispose() }
  } catch { return $false }
}
function global:__LumenOuvrir([string]$exe) {
  $a = @($args | ForEach-Object { if ("$_" -match '\s') { '"' + $_ + '"' } else { "$_" } })
  # Start-Process cherche lui aussi le programme : sans ce verrou, il retomberait sur ce détour
  $global:__lumenOuvre = $true
  try { if ($a.Count) { Start-Process -FilePath $exe -ArgumentList $a } else { Start-Process -FilePath $exe } }
  finally { $global:__lumenOuvre = $false }
  "Ouvert sur le bureau : $(Split-Path -Leaf $exe)$(if ($a.Count) { ' ' + ($a -join ' ') })"
}
$global:__lumenOuvre = $false
$ExecutionContext.InvokeCommand.PostCommandLookupAction = {
  param([string]$nom, [Management.Automation.CommandLookupEventArgs]$e)
  if ($global:__lumenOuvre) { return }
  $c = $e.Command
  if ($c -isnot [Management.Automation.ApplicationInfo] -or -not (__LumenEstGraphique $c.Path)) { return }
  $e.CommandScriptBlock = [scriptblock]::Create("__LumenOuvrir '$($c.Path -replace "'", "''")' @args")
}

$global:__e = 0
$global:LASTEXITCODE = 0
try {
  . ([scriptblock]::Create($__lumenScript)) *>&1 | ForEach-Object {
    if ($_ -is [Management.Automation.ErrorRecord]) {
      if ($_.FullyQualifiedErrorId -like 'NativeCommandError*') { "$_" } # stderr d'un programme : texte ordinaire
      else {
        # Message court : commande, erreur, et la ligne de la commande de l'IA (pas celle de ce script)
        $global:__e++
        $w = $_.InvocationInfo
        $qui = if ($w -and $w.MyCommand) { "$($w.MyCommand.Name) : " } else { '' }
        $ou = if ($w -and -not $w.ScriptName -and $w.ScriptLineNumber) { " (ligne $($w.ScriptLineNumber) : $($w.Line.Trim()))" } else { '' }
        __LumenLigne "$qui$($_.Exception.Message)$ou" 'Red'
      }
    } elseif ($_ -is [Management.Automation.WarningRecord]) { __LumenLigne ('AVERTISSEMENT : ' + $_.Message) 'Yellow' }
    else { $_ }
  } | Out-String -Stream -Width 150 | ForEach-Object { $__lumenLog.WriteLine($_); $_ } | Out-Host
} catch {
  __LumenLigne (($_ | Out-String).TrimEnd()) 'Red'
  $__lumenLog.Close()
  exit 1
}
$__lumenLog.Close()
if ($global:LASTEXITCODE) { exit $global:LASTEXITCODE }
if ($global:__e) { exit 1 }
exit 0
