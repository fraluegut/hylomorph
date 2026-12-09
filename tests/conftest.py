import os
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
# QSettings written by the app under test (view toggles, last folders…)
# go to a throwaway folder, not the user's ~/.config.
os.environ["XDG_CONFIG_HOME"] = tempfile.mkdtemp(prefix="hylomorph_test_config_")
os.environ["APPDATA"] = os.environ["XDG_CONFIG_HOME"]  # the same on Windows
