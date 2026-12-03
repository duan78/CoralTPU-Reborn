@echo off
rem Coral reborn : installe l'environnement de travail a partir de rien, une seule fois.
rem Prerequis : Python 3.12 lance par "py -3.12", git, LLVM avec clang dans "C:\Program Files\LLVM\bin".
rem Chaque etape est sautee si son resultat existe deja : le script peut etre relance.
setlocal
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" goto tinycoral
echo [1/7] creation de l'environnement virtuel Python 3.12
py -3.12 -m venv .venv || exit /b 1

:tinycoral
call ".venv\Scripts\activate.bat"
if exist "tinycoral\coral\usbwin.py" goto tinygrad
echo [2/7] clonage de tinycoral au commit exact, puis application du portage Windows
if not exist "tinycoral\.git" git -c core.autocrlf=false clone https://github.com/FrederikRogalski/tinycoral tinycoral || exit /b 1
git -C tinycoral -c core.autocrlf=false checkout -q 60794943cca3ddc63a4438cfff91b520b12bcfef || exit /b 1
if exist "tinycoral\coral\usbwin.py" goto patch_deja_la
git -C tinycoral -c core.autocrlf=false apply --whitespace=nowarn "..\patches\tinycoral-windows.patch" || goto patch_refuse
:patch_deja_la

:tinygrad
if exist "tinycoral\tinygrad-src\tinygrad\__init__.py" goto refs
echo [3/7] recuperation de tinygrad au commit exact voulu par tinycoral
if not exist "tinycoral\tinygrad-src\.git" git init -q tinycoral\tinygrad-src || exit /b 1
git -C tinycoral\tinygrad-src remote set-url origin https://github.com/tinygrad/tinygrad 2>nul || git -C tinycoral\tinygrad-src remote add origin https://github.com/tinygrad/tinygrad || exit /b 1
git -C tinycoral\tinygrad-src fetch -q --depth 1 origin d2892164e20e9c53350abaa7e7a8cc7b7376f8d4 || exit /b 1
git -C tinycoral\tinygrad-src checkout -q FETCH_HEAD || exit /b 1

:refs
if exist "tinycoral\ref\libedgetpu\.git" if exist "tinycoral\ref\edgetpu\.git" goto packages
echo [4/7] clonage des references : firmware et modeles compiles par Google
if not exist "tinycoral\ref\libedgetpu\.git" git clone -q --depth 1 https://github.com/google-coral/libedgetpu tinycoral\ref\libedgetpu || exit /b 1
if not exist "tinycoral\ref\edgetpu\.git" git clone -q --depth 1 https://github.com/google-coral/edgetpu tinycoral\ref\edgetpu || exit /b 1

:packages
echo [5/7] installation des paquets Python
python -m pip install -q -e tinycoral\tinygrad-src -e "tinycoral[tools]" pillow ai-edge-litert tokenizers || exit /b 1
python -m pip install -q torch --index-url https://download.pytorch.org/whl/cpu || python -m pip install -q torch || exit /b 1

echo [6/7] greffon CORAL dans tinygrad
pushd tinycoral
python -m coral.install || goto echec
popd

echo [7/7] modele de langage TinyStories-15M et son vocabulaire, pour la cle
python get_models.py
if errorlevel 1 echo    Ils n'ont pas pu etre recuperes : la detection et la classification n'en ont pas besoin. Relance setup.cmd avec Internet pour le modele de langage.

echo.
echo Termine. Ouvre une console avec env.cmd, puis tape les commandes du README.
exit /b 0

:echec
popd
exit /b 1

:patch_refuse
echo    Le portage Windows ne s'applique pas sur cette version de tinycoral : il a change de forme depuis son ecriture.
echo    Voir patches\tinycoral-windows.patch et https://github.com/FrederikRogalski/tinycoral/pull/2 .
exit /b 1
