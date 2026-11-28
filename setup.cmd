@echo off
rem Coral reborn : installe l'environnement de travail a partir de rien, une seule fois.
rem Prerequis : Python 3.12 lance par "py -3.12", git, LLVM avec clang dans "C:\Program Files\LLVM\bin".
rem Chaque etape est sautee si son resultat existe deja : le script peut etre relance.
setlocal
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" goto tinycoral
echo [1/6] creation de l'environnement virtuel Python 3.12
py -3.12 -m venv .venv || exit /b 1

:tinycoral
call ".venv\Scripts\activate.bat"
if exist "tinycoral\.git" goto tinygrad
echo [2/6] clonage de tinycoral, puis application du portage Windows
git clone https://github.com/FrederikRogalski/tinycoral tinycoral || exit /b 1
git -C tinycoral apply --whitespace=nowarn "..\patches\tinycoral-windows.patch" || exit /b 1

:tinygrad
if exist "tinycoral\tinygrad-src\tinygrad\__init__.py" goto refs
echo [3/6] recuperation de tinygrad au commit exact voulu par tinycoral
git init -q tinycoral\tinygrad-src || exit /b 1
git -C tinycoral\tinygrad-src remote add origin https://github.com/tinygrad/tinygrad || exit /b 1
git -C tinycoral\tinygrad-src fetch -q --depth 1 origin d2892164e20e9c53350abaa7e7a8cc7b7376f8d4 || exit /b 1
git -C tinycoral\tinygrad-src checkout -q FETCH_HEAD || exit /b 1

:refs
if exist "tinycoral\ref\libedgetpu\.git" goto packages
echo [4/6] clonage des references : firmware et modeles compiles par Google
git clone -q --depth 1 https://github.com/google-coral/libedgetpu tinycoral\ref\libedgetpu || exit /b 1
git clone -q --depth 1 https://github.com/google-coral/edgetpu tinycoral\ref\edgetpu || exit /b 1

:packages
echo [5/6] installation des paquets Python
python -m pip install -q -e tinycoral\tinygrad-src -e "tinycoral[tools]" pillow ai-edge-litert || exit /b 1

echo [6/6] greffon CORAL dans tinygrad
pushd tinycoral
python -m coral.install || goto echec
popd

echo.
echo Termine. Ouvre une console avec env.cmd, puis tape les commandes du README.
exit /b 0

:echec
popd
exit /b 1
