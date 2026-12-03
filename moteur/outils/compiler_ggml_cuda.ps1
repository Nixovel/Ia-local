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

Usage
  powershell -ExecutionPolicy Bypass -File moteur\outils\compiler_ggml_cuda.ps1 `
      -Cuda "$env:LOCALAPPDATA\Lumen\outils\cuda\12.9.1" [-Architectures 120] [-Taches 8]
Architectures : 120 (RTX 50xx), 89 (RTX 40xx), 86 (RTX 30xx)… ; plusieurs : "86;89;120".
#>
param(
    [string]$Cuda = (Join-Path $env:LOCALAPPDATA 'Lumen\outils\cuda\12.9.1'),
    [string]$Architectures = '120',
    [int]$Taches = 8,
    [string]$VisualStudio = 'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools'
)
$ErrorActionPreference = 'Stop'
$moteur = Split-Path -Parent $PSScriptRoot
$ggml = Join-Path $moteur 'ggml'
$travail = Join-Path $ggml 'travail\windows-x64-cuda'
$sortie = Join-Path $ggml 'build-windows-x64-cuda'
$vcvars = Join-Path $VisualStudio 'VC\Auxiliary\Build\vcvars64.bat'
$cmake = Join-Path $VisualStudio 'Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe'
$ninja = Join-Path $VisualStudio 'Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe'
$nvcc = Join-Path $Cuda 'bin\nvcc.exe'
foreach ($f in $vcvars, $cmake, $ninja, $nvcc) {
    if (-not (Test-Path $f)) { throw "introuvable : $f" }
}

# Environnement de MSVC (vcvars64.bat), repris dans ce processus
cmd /c "`"$vcvars`" >nul && set" | ForEach-Object {
    if ($_ -match '^([^=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($matches[1], $matches[2], 'Process') }
}
$env:CUDA_PATH = $Cuda
$env:PATH = "$(Join-Path $Cuda 'bin');$env:PATH"

$options = @(
    '-G', 'Ninja', "-DCMAKE_MAKE_PROGRAM=$ninja",
    '-DCMAKE_BUILD_TYPE=Release', '-DBUILD_SHARED_LIBS=ON',
    '-DCMAKE_C_COMPILER=cl', '-DCMAKE_CXX_COMPILER=cl',
    # mêmes options communes que outils/compiler_ggml.py (rien ne se télécharge)
    '-DGGML_BACKEND_DL=ON', '-DGGML_NATIVE=OFF', '-DGGML_BUILD_TESTS=OFF', '-DGGML_BUILD_EXAMPLES=OFF',
    '-DGGML_CCACHE=OFF', '-DGGML_OPENMP=OFF', '-DGGML_OPENMP_FETCH=OFF', '-DGGML_CPU_KLEIDIAI=OFF',
    '-DGGML_BLAS=OFF', '-DGGML_RPC=OFF', '-DFETCHCONTENT_FULLY_DISCONNECTED=ON',
    '-DGGML_METAL=OFF', '-DGGML_VULKAN=OFF', '-DGGML_HIP=OFF', '-DGGML_SYCL=OFF', '-DGGML_MUSA=OFF',
    '-DGGML_CANN=OFF', '-DGGML_OPENCL=OFF', '-DGGML_WEBGPU=OFF', '-DGGML_ZDNN=OFF', '-DGGML_ZENDNN=OFF',
    '-DGGML_HEXAGON=OFF', '-DGGML_VIRTGPU=OFF', '-DGGML_OPENVINO=OFF',
    # processeur : toutes les variantes, comme build-windows-x64 ; carte : CUDA
    '-DGGML_CPU=ON', '-DGGML_CPU_ALL_VARIANTS=ON',
    '-DGGML_CUDA=ON', "-DCMAKE_CUDA_ARCHITECTURES=$Architectures",
    # CUDA graphs : un graphe rejoué (F.rejouable) à adresses stables est capturé une fois puis relancé d'un bloc
    # (désactivés par défaut dans ggml seul ; llama.cpp les active)
    '-DGGML_CUDA_GRAPHS=ON',
    "-DCMAKE_CUDA_COMPILER=$($nvcc -replace '\\','/')", "-DCUDAToolkit_ROOT=$($Cuda -replace '\\','/')"
)
$debut = Get-Date
& $cmake -S $ggml -B $travail @options
if ($LASTEXITCODE) { throw "cmake (configuration) : code $LASTEXITCODE" }
& $cmake --build $travail --config Release -j $Taches
if ($LASTEXITCODE) { throw "cmake (compilation) : code $LASTEXITCODE" }

New-Item -ItemType Directory -Force $sortie | Out-Null
Get-ChildItem $sortie -File | Remove-Item -Force
Get-ChildItem (Join-Path $travail 'bin') -Filter '*.dll' | Copy-Item -Destination $sortie
foreach ($dll in 'cudart64_12.dll', 'cublas64_12.dll', 'cublasLt64_12.dll') {
    Copy-Item (Join-Path $Cuda "bin\$dll") $sortie
}
$fichiers = Get-ChildItem $sortie -Filter '*.dll' | Sort-Object Name
$fichiers | ForEach-Object { "{0}  {1}" -f (Get-FileHash $_.FullName -Algorithm SHA256).Hash.ToLower(), $_.Name } |
    Set-Content -Encoding ascii (Join-Path $sortie 'SHA256SUMS')
$cl = (cmd /c "cl 2>&1" | Select-Object -First 1) -as [string]      # cl écrit sa version sur stderr
[ordered]@{
    systeme      = 'windows-x64'
    compilateur  = $cl.Trim()
    cuda         = ((& $nvcc --version | Select-Object -Last 1) -as [string]).Trim()
    architectures = $Architectures
    options      = $options
    fichiers     = @($fichiers | ForEach-Object Name)
    duree_s      = [int]((Get-Date) - $debut).TotalSeconds
    date         = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
} | ConvertTo-Json -Depth 3 | Set-Content -Encoding utf8 (Join-Path $sortie 'compilation.json')
Write-Output "fini : $sortie"
$fichiers | ForEach-Object { "{0,-28} {1,8:N1} Mo" -f $_.Name, ($_.Length / 1MB) }
