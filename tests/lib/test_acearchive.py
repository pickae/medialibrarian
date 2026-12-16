"""Tests for reading what an ACE archive holds - medialib.lib.acearchive."""

from __future__ import annotations

import struct
import zlib

import pytest

from medialib.lib import acearchive


def _block(body):
    checksum = (zlib.crc32(body) ^ 0xFFFFFFFF) & 0xFFFF
    return struct.pack("<HH", checksum, len(body)) + body


def ace_archive(names, flags=1, main_flags=0x0100, attributes=0x20):
    """An ACE 2.0 archive of one-byte stored members."""
    packed = _block(b"\0" + struct.pack("<H", main_flags) + b"**ACE**"
                    + bytes([20, 20, 2, 0]) + b"\0" * 12)
    for name in names:
        raw = name.encode()
        packed += _block(
            b"\1" + struct.pack("<HIIIIIBBHHH", flags, 1, 1, 0, attributes,
                                zlib.crc32(b"x") ^ 0xFFFFFFFF, 0, 0, 0, 0,
                                len(raw)) + raw) + b"x"
    return packed


def _members(tmp_path, content):
    path = tmp_path / "book.ace"
    path.write_bytes(content)
    return acearchive.members(str(path))


def test_members_are_named_in_full_with_forward_slashes(tmp_path):
    long = "L" * 90 + "\\" + "M" * 120 + "\\..\\..\\..\\x.jpg"
    assert _members(tmp_path, ace_archive(["Book\\1.jpg", long])) == [
        ("Book/1.jpg", "file"), (long.replace("\\", "/"), "file")]


def test_a_folder_is_one(tmp_path):
    assert _members(tmp_path, ace_archive(["Book"], attributes=0x10)) == [
        ("Book", "dir")]


@pytest.mark.parametrize("content, why", [
    (ace_archive(["1.jpg"], flags=0x4001), "password"),
    (ace_archive(["1.jpg"], flags=0x2001), "split"),
    (ace_archive(["1.jpg"], main_flags=0x0900), "split"),
    (ace_archive(["a\0\\..\\1.jpg"]), "control"),
    (ace_archive(["1.jpg"])[:-1], "cut short"),
    (ace_archive(["1.jpg"]).replace(b"1.jpg", b"2.jpg"), "damaged"),
    (ace_archive([]) + _block(b"\x09\0\0"), "unknown type"),
    (ace_archive([]) + _block(b"\1\1\0"), "cut short"),
    (b"garbage", "cut short"),
])
def test_what_cannot_be_read_safely_is_refused(tmp_path, content, why):
    with pytest.raises(acearchive.AceError, match=why):
        _members(tmp_path, content)
