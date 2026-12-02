import re
import subprocess
import sys

from packaging.version import Version

MIN = Version("2025.10.22")   # version minimale exigée par transformers


def lancer(args):
    return subprocess.run([sys.executable] + args, capture_output=True, text=True)


r = lancer(["-m", "pip", "index", "versions", "regex"])
m = re.search(r"Available versions:\s*(.+)", r.stdout)
if not m:
    raise SystemExit("Impossible de lister les versions de regex :\n" + r.stdout + r.stderr)

versions = sorted(Version(v.strip()) for v in m.group(1).split(","))
candidates = [v for v in versions if v >= MIN]
print("Versions à essayer :", [str(v) for v in candidates])

for v in candidates:
    print(f"\nEssai de regex=={v} ...")
    inst = lancer(["-m", "pip", "install", "--force-reinstall", "--no-cache-dir", f"regex=={v}"])
    if inst.returncode != 0:
        print("  installation impossible :", inst.stderr.strip()[-200:])
        continue
    test = lancer(["-c", "import regex; print('ok')"])
    if "ok" in test.stdout:
        print(f"\n>>> OK : regex=={v} fonctionne et convient à transformers.")
        print(f">>> Ajoutez la ligne  regex=={v}  dans requirements.txt")
        break
    print("  bloquée par Windows")
else:
    print("\nAucune version >= 2025.10.22 n'est acceptée par Windows.")