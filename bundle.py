"""Build a deterministic zip from the published allowlist and its checksums."""
import hashlib
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parent


def pack(destination):
    manifest = ROOT / "SHA256SUMS"
    entries = {}
    for line in manifest.read_text().splitlines():
        checksum, name = line.split("  ", 1)
        path = ROOT / name
        if (name in entries or not path.resolve().is_relative_to(ROOT)
                or path.resolve() != path or Path(name).is_absolute()
                or ".." in Path(name).parts):
            raise ValueError(f"Invalid entry {name}")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != checksum:
            raise ValueError(f"Changed file {name}")
        entries[name] = data
    entries[manifest.name] = manifest.read_bytes()
    with zipfile.ZipFile(destination, "x") as archive:
        for name, data in sorted(entries.items()):
            item = zipfile.ZipInfo(f"AgentSEM/{name}", (2026, 12, 17, 0, 0, 0))
            item.external_attr = 0o100644 << 16
            archive.writestr(item, data)
    print(f"Packed {len(entries)} files into {destination}")


if __name__ == "__main__":
    pack(sys.argv[1])
