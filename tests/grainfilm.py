"""A film of four scenes for the tests, the first two with little noise and the
other two with much."""

from __future__ import annotations

import subprocess

SIZE = (640, 360)
SCENES = (("testsrc2", "0x505050", 3), ("smptehdbars", "0xa0a0a0", 3),
          ("testsrc2", "0x505050", 20), ("smptehdbars", "0xa0a0a0", 20))
SECONDS = 12


def build(path) -> str:
    """The film at ``path``, 23.976 frames a second, its first frame at 0."""
    argv = ["ffmpeg", "-hide_banner", "-v", "error", "-y"]
    for picture, _grey, _noise in SCENES:
        argv += ["-f", "lavfi", "-i", "%s=s=%dx%d:r=24000/1001:d=%d"
                 % (picture, *SIZE, SECONDS)]
    # A flat area over most of it, or the pattern itself is what is measured.
    chain = "".join(
        "[%d]drawbox=y=80:h=240:c=%s:t=fill,noise=alls=%d:allf=t[v%d];"
        % (at, grey, noise, at) for at, (_picture, grey, noise) in enumerate(SCENES))
    subprocess.run(
        [*argv, "-filter_complex", chain + "".join(
            "[v%d]" % at for at in range(len(SCENES)))
         + "concat=n=%d,format=yuv420p" % len(SCENES),
         "-c:v", "libx264", "-preset", "ultrafast", "-qp", "8", str(path)],
        check=True, capture_output=True, stdin=subprocess.DEVNULL)
    return str(path)
