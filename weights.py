"""Download only the official, pinned evaluation weights and verify their bytes."""
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
HF = "https://huggingface.co/alibabasglab/MossFormerGAN_SE_16K/resolve/dcb1b20e1e44d435090072ab9b223c792ea1f624/"
FILES = {
    "vendor_mpsenet/best_ckpt/g_best_dns": (
        "https://raw.githubusercontent.com/yxlu-0102/MP-SENet/89932cfe90d1dacb8e170e4a331d762462c21792/best_ckpt/g_best_dns",
        "97a77ba67c5c484c65363bb703ea85962f773ca0819e22ce81b4ec33db5e7206"),
    "checkpoints/MossFormerGAN_SE_16K/last_best_checkpoint": (
        HF + "last_best_checkpoint", "315744c841441f8831cb2f896e06102b4d864776bf272febaa30c639c903e1c0"),
    "checkpoints/MossFormerGAN_SE_16K/last_best_checkpoint.pt": (
        HF + "last_best_checkpoint.pt", "04bf00db575389e1ea8b1fcca48d9efcf073e50ad170e6dd5230df3bac98be27"),
}

def digest(p):
    with p.open("rb") as f:
        return sha256(f.read()).hexdigest()

def check_weights():
    for relative, (_, checksum) in FILES.items():
        path = ROOT / relative
        if not path.is_file() or digest(path) != checksum:
            raise RuntimeError(f"{relative} is missing or invalid; run python weights.py")

VENDOR_ARCHIVE_SHA = "3993e591adee30cc10ed82a457cdcac00151f92fc22ffeb91a986faa3a09728a"

def unpack_vendor():
    archive = ROOT / "vendor_mpsenet.zip"
    if digest(archive) != VENDOR_ARCHIVE_SHA:
        raise RuntimeError("Vendor source archive SHA256 mismatch")
    expected = {
        "vendor_mpsenet/LICENSE", "vendor_mpsenet/env.py", "vendor_mpsenet/utils.py",
        "vendor_mpsenet/transforms.py", "vendor_mpsenet/models/model.py",
        "vendor_mpsenet/models/transformer.py", "vendor_mpsenet/best_ckpt/config.json",
        "vendor_mpsenet/best_ckpt/SHA256.txt",
    }
    with ZipFile(archive) as z:
        if set(z.namelist()) != expected:
            raise RuntimeError("Unexpected files in vendor source archive")
        for name in sorted(expected):
            dest = ROOT / name
            payload = z.read(name)
            if not dest.is_file() or dest.read_bytes() != payload:
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(payload)

def main():
    unpack_vendor()
    for relative, (url, checksum) in FILES.items():
        p = ROOT / relative
        if p.is_file() and digest(p) == checksum:
            continue
        p.parent.mkdir(parents=True, exist_ok=True)
        output = NamedTemporaryFile(dir=p.parent, delete=False)
        tmp = Path(output.name)
        try:
            with output, urlopen(url, timeout=120) as response:
                copyfileobj(response, output)
            if digest(tmp) != checksum:
                raise ValueError(f"SHA256 mismatch: {relative}")
            tmp.replace(p)
        finally:
            tmp.unlink(missing_ok=True)
    check_weights()
    print("Verified official weights.")

if __name__ == "__main__":
    main()
