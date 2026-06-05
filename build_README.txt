pyinstaller --onedir --console --name EQWizard --collect-data static_ffmpeg --collect-data librosa --hidden-import librosa --hidden-import librosa.core --hidden-import librosa.effects --hidden-import numpy --hidden-import questionary --hidden-import rich --manifest utf8.manifest --icon EQWiz.ico eq_wizard.py

Then right click [installer.nsi] and choose [Compile NSIS Script]