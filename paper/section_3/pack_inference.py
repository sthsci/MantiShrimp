"""Build and verify the portable inference bundle next to the source folder."""

import hashlib
from pathlib import Path
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parent / "inference"
FILES = ("LICENSE", "README.md", "requirements.txt", "inference.py", "prepare_counts.py", "infer_models.py",
         "plot_maps.py", "run_job.sh", "submit_inference.sh", "submit_inference.py", "test_inference_sweep.py",
         "pytensor-clang++", "section2_grid.json", "sampler_settings.json", "synthetic_data_inference.ipynb",
         "sweep_inference.ipynb", "migration_infer_diagnostics.ipynb")


def pack():
    target = ROOT.parent/"inference-hpc.tar.gz"
    hashes = {name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in FILES}
    with tempfile.TemporaryDirectory(dir=ROOT.parent) as tmp:
        inventory = Path(tmp)/"SHA256SUMS"
        inventory.write_text("".join(f"{h}  {n}\n" for n,h in hashes.items()), encoding="ascii")
        bundle = Path(tmp)/target.name
        with tarfile.open(bundle,"w:gz",format=tarfile.USTAR_FORMAT) as archive:
            for p in [*(ROOT/n for n in FILES), inventory]:
                archive.add(p, arcname=f"inference/{p.name}", recursive=False)
        with tarfile.open(bundle) as archive:
            for name, digest in {**hashes,"SHA256SUMS":hashlib.sha256(inventory.read_bytes()).hexdigest()}.items():
                member = archive.getmember(f"inference/{name}")
                if not member.isfile() or member.pax_headers or hashlib.sha256(archive.extractfile(member).read()).hexdigest()!=digest:
                    raise ValueError(f"Archive verification failed: {name}")
        inventory.replace(ROOT/inventory.name)
        bundle.replace(target)
    print(f"{target} ({target.stat().st_size:,} bytes)")


if __name__=="__main__":
    pack()
