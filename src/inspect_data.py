from pathlib import Path
from collections import Counter

DATA_DIR = Path("data/raw")

files = [path for path in DATA_DIR.rglob("*") if path.is_file()]

print(f"Total files: {len(files)}")

extensions = Counter(path.suffix.lower() for path in files)

print("\nFile types:")
for extension, count in extensions.items():
    print(f"{extension}: {count}")

print("\nFirst 20 files:")
for path in files[:20]:
    print(path)