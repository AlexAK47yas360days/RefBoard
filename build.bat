@echo off
rem Builds RefBoard\RefBoard.exe (no console window) with your icon.
rem Put refboard.py and refboard.ico (see make_icon.py) in this folder, then double-click this file.
python -m pip install --upgrade pyinstaller PySide6 pillow opencv-python
python -m PyInstaller --noconfirm --clean --noconsole --onedir --name RefBoard ^
  --icon refboard.ico --add-data "refboard.ico;." refboard.py
echo.
echo Done: dist\RefBoard\RefBoard.exe
echo Open the program, press Ctrl+U ^> General ^> "Open .rboard files with RefBoard".
pause
