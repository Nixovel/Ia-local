# Lumen — © 2026 Nixovel. Tous droits réservés. Licence : voir LICENSE (https://github.com/Nixovel/Ia-local)
<#
Compilation de ggml pour une carte NVIDIA sous Windows x64 (lot P3) : MSVC + nvcc, TOUT le jeu (ggml-base, ggml,
ggml-cpu-<variante>, ggml-cuda) dans un dossier à part, moteur\ggml\build-windows-x64-cuda\. On ne mélange jamais une
ggml-base de zig (mingw, celle de build-windows-x64) avec un ggml-cuda de MSVC : deux bibliothèques C++ différentes.
Le moteur prend ce dossier quand LUMEN_CALCUL=ggml-cuda (calcul/ggml/_lib.py), ou par LUMEN_GGML_LIB.

Il faut :
  - Visual Studio Build Tools 2022 (MSVC, vcvars64.bat ; CMake et Ninja livrés avec) ;
  - la boîte à outils CUDA 12.8 ou plus (sm_120 : RTX 50xx), par exemple les zips « redist » officiels de NVIDIA
    (cuda_nvcc, cuda_cudart, cuda_cccl, cuda_nvml_dev, libcublas) décompressés dans un même dossier, sans installeur
    (ggml-cuda.cu inclut nvml.h).
Rien n'est téléchargé ici. cudart64_12.dll, cublas64_12.dll et cublasLt64_12.dll (redistribuables selon le contrat de
NVIDIA) sont copiées à côté de ggml-cuda.dll : le dossier se suffit (le pilote de la carte fournit nvcuda.dll).

Variante processeur « zen4 » (AVX-512 avec BF16 : Ryzen 7000 à 9000, EPYC 9004…) : ggml ne la met pas dans
GGML_CPU_ALL_VARIANTS sous MSVC (« pas d'intrinsèques BF16 sans /arch:AVX10.1 », src/CMakeLists.txt) ; MSVC 19.44 les a
pourtant avec /arch:AVX512 (vdpbf16ps vérifié au désassembleur). Une deuxième configuration de CMake, processeur seul,
la compile sans toucher au code de ggml : ggml-cpu.dll aux options de zen4 (avec le score de cpu-feats.cpp, que
GGML_BACKEND_DL ajoute), copiée en ggml-cpu-zen4.dll. Son score dépasse celui d'icelake (bit AVX512_BF16) : _lib.py la
prend sur un processeur qui a AVX512_BF16, et l'ignore (score 0) ailleurs.

Usage
  powershell -ExecutionPolicy Bypass -File moteur\outils\compiler_ggml_cuda.ps1 `
      -Cuda "$env:LOCALAPPDATA\Lumen\outils\cuda\12.9.1" [-Architectures 120] [-Taches 8]
  … -SeulementZen4 [-Sortie <dossier>]    ajoute (ou refait) ggml-cpu-zen4.dll dans un jeu déjà compilé, sans
                                           recompiler CUDA (quelques minutes) ; SHA256SUMS et compilation.json mis à jour
Architectures : 120 (RTX 50xx), 89 (RTX 40xx), 86 (RTX 30xx)… ; plusieurs : "86;89;120".
#>
param(
    [string]$Cuda = (Join-Path $env:LOCALAPPDATA 'Lumen\outils\cuda\12.9.1'),
    [string]$Architectures = '120',
    [int]$Taches = 8,
    [string]$VisualStudio = 'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools',
    [string]$Sortie = '',
    [switch]$SeulementZen4
)
$ErrorActionPreference = 'Stop'
$moteur = Split-Path -Parent $PSScriptRoot
$ggml = Join-Path $moteur 'ggml'
$travail = Join-Path $ggml 'travail\windows-x64-cuda'
$travailZen4 = Join-Path $ggml 'travail\windows-x64-cuda-zen4'
$sortie = if ($Sortie) { $Sortie } else { Join-Path $ggml 'build-windows-x64-cuda' }
$vcvars = Join-Path $VisualStudio 'VC\Auxiliary\Build\vcvars64.bat'
$cmake = Join-Path $VisualStudio 'Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe'
$ninja = Join-Path $VisualStudio 'Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe'
$nvcc = Join-Path $Cuda 'bin\nvcc.exe'
$requis = @($vcvars, $cmake, $ninja) + $(if ($SeulementZen4) { @() } else { @($nvcc) })
foreach ($f in $requis) {
    if (-not (Test-Path $f)) { throw "introuvable : $f" }
}
if ($SeulementZen4 -and -not (Test-Path (Join-Path $sortie 'ggml-base.dll'))) {
    throw "-SeulementZen4 : pas de jeu compilé dans $sortie (ggml-base.dll absent)"
}

# Environnement de MSVC (vcvars64.bat), repris dans ce processus
cmd /c "`"$vcvars`" >nul && set" | ForEach-Object {
    if ($_ -match '^([^=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($matches[1], $matches[2], 'Process') }
}
$env:CUDA_PATH = $Cuda
$env:PATH = "$(Join-Path $Cuda 'bin');$env:PATH"

$communes = @(
    '-G', 'Ninja', "-DCMAKE_MAKE_PROGRAM=$ninja",
    '-DCMAKE_BUILD_TYPE=Release', '-DBUILD_SHARED_LIBS=ON',
    '-DCMAKE_C_COMPILER=cl', '-DCMAKE_CXX_COMPILER=cl',
    # mêmes options communes que outils/compiler_ggml.py (rien ne se télécharge)
    '-DGGML_BACKEND_DL=ON', '-DGGML_NATIVE=OFF', '-DGGML_BUILD_TESTS=OFF', '-DGGML_BUILD_EXAMPLES=OFF',
    '-DGGML_CCACHE=OFF', '-DGGML_OPENMP=OFF', '-DGGML_OPENMP_FETCH=OFF', '-DGGML_CPU_KLEIDIAI=OFF',
    '-DGGML_BLAS=OFF', '-DGGML_RPC=OFF', '-DFETCHCONTENT_FULLY_DISCONNECTED=ON',
    '-DGGML_METAL=OFF', '-DGGML_VULKAN=OFF', '-DGGML_HIP=OFF', '-DGGML_SYCL=OFF', '-DGGML_MUSA=OFF',
    '-DGGML_CANN=OFF', '-DGGML_OPENCL=OFF', '-DGGML_WEBGPU=OFF', '-DGGML_ZDNN=OFF', '-DGGML_ZENDNN=OFF',
    '-DGGML_HEXAGON=OFF', '-DGGML_VIRTGPU=OFF', '-DGGML_OPENVINO=OFF'
)
$options = $communes + @(
    # processeur : toutes les variantes, comme build-windows-x64 ; carte : CUDA
    '-DGGML_CPU=ON', '-DGGML_CPU_ALL_VARIANTS=ON',
    '-DGGML_CUDA=ON', "-DCMAKE_CUDA_ARCHITECTURES=$Architectures",
    # CUDA graphs : un graphe rejoué (F.rejouable) à adresses stables est capturé une fois puis relancé d'un bloc
    # (désactivés par défaut dans ggml seul ; llama.cpp les active)
    '-DGGML_CUDA_GRAPHS=ON',
    "-DCMAKE_CUDA_COMPILER=$($nvcc -replace '\\','/')", "-DCUDAToolkit_ROOT=$($Cuda -replace '\\','/')"
)
# zen4 : mêmes jeux d'instructions que ggml_add_cpu_backend_variant(zen4 …) de src/CMakeLists.txt, tout le reste éteint
$optionsZen4 = $communes + @(
    '-DGGML_CPU=ON', '-DGGML_CPU_ALL_VARIANTS=OFF', '-DGGML_CUDA=OFF',
    '-DGGML_SSE42=ON', '-DGGML_AVX=ON', '-DGGML_F16C=ON', '-DGGML_FMA=ON', '-DGGML_AVX2=ON', '-DGGML_BMI2=ON',
    '-DGGML_AVX512=ON', '-DGGML_AVX512_VBMI=ON', '-DGGML_AVX512_VNNI=ON', '-DGGML_AVX512_BF16=ON',
    '-DGGML_AVX_VNNI=OFF', '-DGGML_AMX_TILE=OFF', '-DGGML_AMX_INT8=OFF', '-DGGML_AMX_BF16=OFF'
)
$debut = Get-Date
if (-not $SeulementZen4) {
    & $cmake -S $ggml -B $travail @options
    if ($LASTEXITCODE) { throw "cmake (configuration) : code $LASTEXITCODE" }
    & $cmake --build $travail --config Release -j $Taches
    if ($LASTEXITCODE) { throw "cmake (compilation) : code $LASTEXITCODE" }
}
& $cmake -S $ggml -B $travailZen4 @optionsZen4
if ($LASTEXITCODE) { throw "cmake (configuration zen4) : code $LASTEXITCODE" }
& $cmake --build $travailZen4 --config Release -j $Taches --target ggml-cpu
if ($LASTEXITCODE) { throw "cmake (compilation zen4) : code $LASTEXITCODE" }

New-Item -ItemType Directory -Force $sortie | Out-Null
if (-not $SeulementZen4) {
    Get-ChildItem $sortie -File | Remove-Item -Force
    Get-ChildItem (Join-Path $travail 'bin') -Filter '*.dll' | Copy-Item -Destination $sortie
    foreach ($dll in 'cudart64_12.dll', 'cublas64_12.dll', 'cublasLt64_12.dll') {
        Copy-Item (Join-Path $Cuda "bin\$dll") $sortie
    }
}
Copy-Item (Join-Path $travailZen4 'bin\ggml-cpu.dll') (Join-Path $sortie 'ggml-cpu-zen4.dll') -Force
$fichiers = Get-ChildItem $sortie -Filter '*.dll' | Sort-Object Name
$fichiers | ForEach-Object { "{0}  {1}" -f (Get-FileHash $_.FullName -Algorithm SHA256).Hash.ToLower(), $_.Name } |
    Set-Content -Encoding ascii (Join-Path $sortie 'SHA256SUMS')
$cl = (cmd /c "cl 2>&1" | Select-Object -First 1) -as [string]      # cl écrit sa version sur stderr
$fiche = Join-Path $sortie 'compilation.json'
if ($SeulementZen4 -and (Test-Path $fiche)) {
    $info = Get-Content -Raw -Encoding utf8 $fiche | ConvertFrom-Json
    $info.fichiers = @($fichiers | ForEach-Object Name)
    $info | Add-Member -Force -NotePropertyName zen4 -NotePropertyValue ([ordered]@{
        compilateur = $cl.Trim(); options = $optionsZen4
        duree_s = [int]((Get-Date) - $debut).TotalSeconds
        date = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ') })
    $info | ConvertTo-Json -Depth 4 | Set-Content -Encoding utf8 $fiche
} else {
    [ordered]@{
        systeme      = 'windows-x64'
        compilateur  = $cl.Trim()
        cuda         = ((& $nvcc --version | Select-Object -Last 1) -as [string]).Trim()
        architectures = $Architectures
        options      = $options
        options_zen4 = $optionsZen4
        fichiers     = @($fichiers | ForEach-Object Name)
        duree_s      = [int]((Get-Date) - $debut).TotalSeconds
        date         = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
    } | ConvertTo-Json -Depth 3 | Set-Content -Encoding utf8 $fiche
}
Write-Output "fini : $sortie"
$fichiers | ForEach-Object { "{0,-28} {1,8:N1} Mo" -f $_.Name, ($_.Length / 1MB) }
