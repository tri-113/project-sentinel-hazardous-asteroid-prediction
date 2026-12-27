"""Restore the original pretrained model from the checked-in archive parts."""
import gzip
import hashlib
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PARTS = ROOT / "model" / "parts"
OUTPUT = ROOT / "hazardous_asteroid_model.pkl"
EXPECTED_SHA256 = "120cf10375ab88289eb8844dc6a7784700f30f1d80b8099f0bbe94baefe89e4b"


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    if OUTPUT.exists():
        if sha256_file(OUTPUT) == EXPECTED_SHA256:
            print(f"Model already restored: {OUTPUT.name}")
            return
        raise SystemExit(f"{OUTPUT.name} already exists with different contents. Move it aside first.")
    paths = [PARTS / f"model.pkl.gz.part{i:02d}" for i in range(1, 13)]
    for path in paths:
        if not path.is_file():
            raise SystemExit(f"Missing archive part: {path.name}")
    with tempfile.TemporaryDirectory(dir=ROOT) as directory:
        archive = Path(directory) / "model.pkl.gz"
        restored = Path(directory) / "model.pkl"
        with archive.open("wb") as combined:
            for path in paths:
                with path.open("rb") as part:
                    shutil.copyfileobj(part, combined)
        with gzip.open(archive, "rb") as source, restored.open("wb") as target:
            shutil.copyfileobj(source, target)
        if sha256_file(restored) != EXPECTED_SHA256:
            raise SystemExit("Model checksum did not match. The restored file was not installed.")
        restored.replace(OUTPUT)
    print(f"Restored {OUTPUT.name}; SHA-256 verified.")


if __name__ == "__main__":
    main()
