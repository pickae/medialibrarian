"""The files of a disc image's ISO 9660 file system, listed and copied out."""

import struct

from medialib.lib import isofiles

SECTOR = 2048


def _record(name: bytes, sector: int, size: int, directory=False,
            more=False) -> bytes:
    flags = (0x02 if directory else 0) | (0x80 if more else 0)
    body = (struct.pack("<I", sector) + struct.pack(">I", sector)
            + struct.pack("<I", size) + struct.pack(">I", size)
            + b"\0" * 7 + bytes([flags, 0, 0]) + b"\x01\x00\x00\x01"
            + bytes([len(name)]) + name)
    if len(name) % 2 == 0:
        body += b"\0"
    return bytes([len(body) + 2]) + b"\0" + body


def image(path, files: dict, multi=False):
    """An ISO 9660 image of ``files`` - {"AUDIO_TS/ATS_01_1.AOB": bytes} -
    one folder deep; with ``multi`` the first file is kept in two runs."""
    folders: dict = {}
    for name, data in files.items():
        folder, _slash, base = name.rpartition("/")
        folders.setdefault(folder, []).append((base, data))
    sectors = {}
    next_sector = 18 + 1 + len(folders)
    contents = []
    for folder, items in folders.items():
        for base, data in items:
            sectors[(folder, base)] = next_sector
            contents.append((next_sector, data))
            next_sector += max(1, -(-len(data) // SECTOR))
    root = _record(b"\x00", 18, SECTOR, True) + _record(b"\x01", 18, SECTOR,
                                                        True)
    folder_sectors = {}
    for number, folder in enumerate(folders):
        folder_sectors[folder] = 19 + number
        root += _record(folder.encode(), 19 + number, SECTOR, True)
    blob = bytearray(next_sector * SECTOR)
    pvd = bytearray(SECTOR)
    pvd[0], pvd[1:6], pvd[6] = 1, b"CD001", 1
    pvd[156:156 + 34] = _record(b"\x00", 18, SECTOR, True)
    blob[16 * SECTOR:17 * SECTOR] = pvd
    blob[17 * SECTOR:17 * SECTOR + 6] = b"\xffCD001"
    blob[18 * SECTOR:18 * SECTOR + len(root)] = root
    for folder, items in folders.items():
        own = folder_sectors[folder]
        listing = _record(b"\x00", own, SECTOR, True) \
            + _record(b"\x01", 18, SECTOR, True)
        for index, (base, data) in enumerate(items):
            start = sectors[(folder, base)]
            name = (base + ";1").encode()
            if multi and index == 0 and len(data) > SECTOR:
                listing += _record(name, start, SECTOR, more=True)
                listing += _record(name, start + 1, len(data) - SECTOR)
            else:
                listing += _record(name, start, len(data))
        blob[own * SECTOR:own * SECTOR + len(listing)] = listing
    for sector, data in contents:
        blob[sector * SECTOR:sector * SECTOR + len(data)] = data
    path.write_bytes(bytes(blob))
    return path


class TestListing:
    def test_the_files_are_listed_by_path(self, tmp_path):
        made = image(tmp_path / "disc.iso", {
            "AUDIO_TS/AUDIO_TS.IFO": b"DVDAUDIO-AMG",
            "AUDIO_TS/ATS_01_1.AOB": b"\x00\x00\x01\xba" * 100})
        found = isofiles.entries(str(made))
        assert sorted(entry.path for entry in found) == [
            "AUDIO_TS/ATS_01_1.AOB", "AUDIO_TS/AUDIO_TS.IFO"]

    def test_an_image_without_iso_9660_has_none(self, tmp_path):
        made = tmp_path / "bluray.iso"
        made.write_bytes(b"\0" * 40 * SECTOR)
        assert isofiles.entries(str(made)) is None

    def test_a_missing_image_has_none(self, tmp_path):
        assert isofiles.entries(str(tmp_path / "missing.iso")) is None


class TestCopyingOut:
    def test_a_file_comes_out_whole(self, tmp_path):
        data = bytes(range(256)) * 20
        made = image(tmp_path / "disc.iso", {"AUDIO_TS/ATS_01_1.AOB": data})
        entry = isofiles.entries(str(made))[0]
        target = tmp_path / "out.aob"
        assert isofiles.copy_out(str(made), entry, str(target))
        assert target.read_bytes() == data

    def test_a_file_in_two_runs_is_joined(self, tmp_path):
        data = bytes(range(256)) * 20
        made = image(tmp_path / "disc.iso", {"AUDIO_TS/ATS_01_1.AOB": data},
                     multi=True)
        found = isofiles.entries(str(made))
        assert len(found) == 1 and len(found[0].extents) == 2
        target = tmp_path / "out.aob"
        assert isofiles.copy_out(str(made), found[0], str(target))
        assert target.read_bytes() == data
