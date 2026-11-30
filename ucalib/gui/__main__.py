"""Start the ucalib GUI: python -m ucalib.gui [--port 8765] [--host 127.0.0.1] [--no-browser]"""
import argparse

from .server import serve


def main(argv=None):
    ap = argparse.ArgumentParser(description="ucalib GUI: uncertainty-aware camera calibration in the browser")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true", help="do not open the browser automatically")
    a = ap.parse_args(argv)
    print(f"ucalib GUI at http://{a.host}:{a.port}  (Ctrl+C to stop)")
    serve(a.host, a.port, open_browser=not a.no_browser)


if __name__ == "__main__":
    main()
