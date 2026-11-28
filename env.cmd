@echo off
rem Coral reborn : environnement de travail.
rem A lancer dans une console (env.cmd), puis taper les commandes du README :
rem   python test\test_hw_fc.py                         matrices sur la cle
rem   python bench\ours.py max ref\edgetpu\test_data\mobilenet_v1_1.0_224_quant_edgetpu.tflite
rem   python examples\stories_chip.py --steps 200       transformeur entier sur la puce
rem Sans la cle : ajouter MOCKCORAL=1 (la puce est remplacee par son modele numpy).
call "%~dp0.venv\Scripts\activate.bat"
set "PATH=C:\Program Files\LLVM\bin;%PATH%"
set "CC=clang"
set "DEV=CORAL"
cd /d "%~dp0tinycoral"
