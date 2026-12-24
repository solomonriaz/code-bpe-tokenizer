"""A half-unpacked corpus must not be taken for the finished data on the next run."""

import io
import tarfile

import pytest

from scripts import download


def archive(names):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for name in names:
            tar.addfile(tarfile.TarInfo(name), io.BytesIO())
    buffer.seek(0)
    return buffer


def test_interrupted_unpacking_is_not_kept(tmp_path, monkeypatch):
    out = tmp_path / "data" / "cpython-lib"
    monkeypatch.setattr(download, "OUT", out)
    monkeypatch.setattr(download.urllib.request, "urlopen",
                        lambda url: archive(["cpython/Lib/a.py", "cpython/Lib/b.py"]))
    extract = tarfile.TarFile.extractfile

    def breaks_off(tar, member):
        if member.name.endswith("b.py"):
            raise KeyboardInterrupt
        return extract(tar, member)

    with monkeypatch.context() as m:
        m.setattr(tarfile.TarFile, "extractfile", breaks_off)
        with pytest.raises(KeyboardInterrupt):
            download.main()
    assert not out.exists()

    download.main()
    assert sorted(p.name for p in out.iterdir()) == ["a.py", "b.py"]
