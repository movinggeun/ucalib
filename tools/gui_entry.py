"""Entry point for a packaged GUI executable (PyInstaller). Build on the target OS, e.g. on Windows:

    pip install pyinstaller
    pyinstaller --onefile --name ucalib-gui --collect-all ucalib --collect-all flask tools/gui_entry.py

The executable starts the same local web server as `python -m ucalib.gui` and opens http://127.0.0.1:8765 in the browser.
"""
from ucalib.gui.__main__ import main

if __name__ == "__main__":
    main()
