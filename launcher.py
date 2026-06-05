# # launcher.py
# import os
# import sys
# import tempfile
# from pathlib import Path

# # --- FIX 2: Force PyInstaller _internal temp extraction into Windows Temp dir ---
# if getattr(sys, 'frozen', False):
#     win_temp = Path(tempfile.gettempdir())
#     os.environ['TEMP'] = str(win_temp)
#     os.environ['TMP'] = str(win_temp)

# # --- FIX 3: Force EQ Wizard workspace into user's Documents folder ---
# documents_dir = Path.home() / "Documents"
# os.environ['EQ_WIZARD_BASE'] = str(documents_dir / "EQ Wizard")

# # --- Hand off to main app ---
# from eq_wizard import app
# app()

# launcher.py
import os
import sys
from pathlib import Path

# Force workspace into Documents
documents_base = Path.home() / "Documents" / "EQ Wizard"
os.environ['EQ_WIZARD_BASE'] = str(documents_base)

# Hand off to main app
from eq_wizard import app
app()