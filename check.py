"""Setup check. Run it once after installing:

    python check.py

It tells you exactly what is missing and how to fix it.
"""
import importlib
import os
import sys

os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"  # stop pygame printing its own banner

ok = True

v = sys.version_info
if v < (3, 10):
    print(f"[X] Python {v.major}.{v.minor} is too old. Install Python 3.10 or newer from python.org")
    ok = False
else:
    print(f"[ok] Python {v.major}.{v.minor}.{v.micro}")

LIBRARIES = ["numpy", "scipy", "matplotlib", "pandas", "pygame", "gymnasium"]
missing = []
for name in LIBRARIES:
    try:
        module = importlib.import_module(name)
        print(f"[ok] {name} {getattr(module, '__version__', '')}")
    except Exception:
        print(f"[X] {name} is not installed")
        missing.append(name)
        ok = False

if missing:
    print()
    print("Fix: run this from the llm_grand_prix folder, then run check.py again:")
    print("    python -m pip install -r requirements.txt")
    print("(On Mac use python3, on Windows use py, if python doesn't work.)")

print()
print("All good! You're ready to race. Next: cd week1" if ok else "Not ready yet. Fix the [X] lines above.")
