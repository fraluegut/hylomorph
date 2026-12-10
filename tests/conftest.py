import os
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
# QSettings written by the app under test (view toggles, last folders…)
# go to a throwaway folder, not the user's ~/.config.
os.environ["XDG_CONFIG_HOME"] = tempfile.mkdtemp(prefix="hylomorph_test_config_")
os.environ["APPDATA"] = os.environ["XDG_CONFIG_HOME"]  # the same on Windows

# No test imports photos to have them aligned behind its back (the quick
# look after import); the tests of that turn it on themselves.
from PySide6.QtCore import QSettings

QSettings("Hylomorph", "Hylomorph Studio").setValue("workflow/quick_look_after_import", False)
# No window that waits for an answer while tests run: the memory warning
# (the test machine may well be short of memory) and the tour offer.
QSettings("Hylomorph", "Hylomorph Studio").setValue("memory/warn", False)
QSettings("Hylomorph", "Hylomorph Studio").setValue("help/tour_offered", True)
QSettings("Hylomorph", "Hylomorph Studio").setValue("project/ask_unsaved", False)
