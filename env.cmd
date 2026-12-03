@echo off
rem Coral reborn : environnement de travail.
rem A lancer dans une console (env.cmd), puis taper les commandes du README :
rem   python boot_coral.py                               demarrer la cle
rem   python test\test_hw_fc.py                         (depuis tinycoral\) matrices sur la cle
rem   python examples\stories_chip.py --steps 200       (depuis tinycoral\) transformeur entier sur la puce
rem   python examples\web.py                            la page dans le navigateur
rem Sans la cle : ajouter MOCKCORAL=1 (la puce est remplacee par son modele numpy).
rem La console reste a la racine du depot (la ou le README suppose qu'on est) ; le dossier tinycoral\ a son propre env.cmd
rem (tinycoral\env.cmd) pour ses commandes.
if not exist "%~dp0.venv\Scripts\activate.bat" (
  echo .venv absent : lancez setup.cmd d'abord.
  exit /b 1
)
call "%~dp0.venv\Scripts\activate.bat"
set "PATH=%ProgramFiles%\LLVM\bin;%PATH%"
set "CC=clang"
set "DEV=CORAL"
cd /d "%~dp0"
