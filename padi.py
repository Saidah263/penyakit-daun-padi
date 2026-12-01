from pathlib import Path

root = Path(__file__).parent
for kelas in sorted(p for p in root.rglob("*") if p.is_dir()):
    n = sum(1 for f in kelas.iterdir() if f.suffix.lower() == ".jpg")
    if n:
        print(f"{kelas.name}: {n} foto")
