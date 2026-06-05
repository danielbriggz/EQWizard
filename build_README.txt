[OLD ONE]

pyinstaller --onedir --console --name EQWizard --collect-data static_ffmpeg --collect-data librosa --hidden-import librosa --hidden-import librosa.core --hidden-import librosa.effects --hidden-import numpy --hidden-import questionary --hidden-import rich --exclude-module librosa.beat --exclude-module librosa.onset --exclude-module librosa.decompose --exclude-module librosa.segment --exclude-module librosa.sequence --exclude-module librosa.display --exclude-module matplotlib --exclude-module matplotlib.pyplot --exclude-module sklearn --exclude-module scipy.optimize --exclude-module scipy.integrate --exclude-module scipy.signal --manifest utf8.manifest --icon EQWiz.ico eq_wizard.py

[USE THIS INSTEAD]
pyinstaller --onedir --console --name EQWizard --collect-data static_ffmpeg --collect-data soundfile --hidden-import soundfile --hidden-import numpy --hidden-import questionary --hidden-import rich --manifest utf8.manifest --icon EQWiz.ico eq_wizard.py


Then right click [installer.nsi] and choose [Compile NSIS Script]