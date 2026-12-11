@echo off
cd /d "%~dp0"
echo Instalando dependencias...
pip install -r requirements_app.txt pyinstaller
echo Gerando o executavel (pode levar alguns minutos)...
pyinstaller --onefile --windowed --name ContadorDeCelulas app_contador.py
echo.
echo Pronto! O arquivo esta em: dist\ContadorDeCelulas.exe
pause
