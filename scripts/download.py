"""Fetch CPython 3.13.0's standard library source (PSF licence) into data/.

The .py files under Lib/ are the corpus. They are split by file into
train and test sets in train.py, so no file is in both.
"""

import io
import pathlib
import tarfile
import urllib.request

URL = "https://github.com/python/cpython/archive/refs/tags/v3.13.0.tar.gz"
OUT = pathlib.Path(__file__).resolve().parent.parent / "data" / "cpython-lib"


def main() -> None:
    if OUT.exists():
        print(f"already have {OUT}")
        return
    print(f"downloading {URL}")
    with urllib.request.urlopen(URL) as response:
        archive = tarfile.open(fileobj=io.BytesIO(response.read()), mode="r:gz")
    # Unpack beside OUT and rename, so half a corpus is never taken for the whole.
    part = OUT.with_name(OUT.name + ".part")
    part.mkdir(parents=True, exist_ok=True)
    count = 0
    for member in archive.getmembers():
        parts = pathlib.PurePosixPath(member.name).parts
        if member.isfile() and len(parts) > 2 and parts[1] == "Lib" and member.name.endswith(".py"):
            # Keep only plain .py files under Lib/, flattened by path.
            dest = part / "__".join(parts[2:])
            dest.write_bytes(archive.extractfile(member).read())
            count += 1
    part.rename(OUT)
    print(f"saved {count} files to {OUT}")


if __name__ == "__main__":
    main()
