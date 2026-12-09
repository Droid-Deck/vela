#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-only
"""Stage only the official QAIRT x86-64 build tools in a disposable CI runner."""
from functools import lru_cache
import io
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from zipfile import ZipFile

VERSION = "2.48.0.260626"
SIZE = 2261832373
BLOCK = 8 * 1024 * 1024
PREFIX = f"qairt/{VERSION}/"
URL = (
    "https://apigwx-aws.qualcomm.com/qsc/public/v1/api/download/software/sdks/"
    f"Qualcomm_AI_Runtime_Community/All/{VERSION}/v{VERSION}.zip"
)


class RangedArchive(io.RawIOBase):
    def __init__(self):
        self.pos = 0

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        result = offset + {0: 0, 1: self.pos, 2: SIZE}[whence]
        if result < 0:
            raise ValueError("negative archive position")
        self.pos = result
        return self.pos

    def tell(self):
        return self.pos

    @lru_cache(maxsize=6)
    def block(self, index):
        first, stop = index*BLOCK, min((index+1)*BLOCK, SIZE)
        end = stop - 1
        headers = {"Range": f"bytes={first}-{end}", "Accept-Encoding": "identity"}
        for attempt in range(3):
            try:
                with urlopen(Request(URL, headers=headers), timeout=45) as response:
                    expected = f"bytes {first}-{end}/{SIZE}"
                    if response.status != 206 or response.headers["Content-Range"] != expected:
                        raise ValueError("unexpected response for pinned QAIRT archive range")
                    data = response.read(stop-first+1)
                if len(data) != stop-first:
                    raise ValueError("incomplete QAIRT archive range")
                return data
            except (HTTPError, URLError, TimeoutError) as error:
                if attempt == 2 or isinstance(error, HTTPError) and error.code not in (429, 500, 502, 503, 504):
                    raise
                time.sleep(2**attempt)

    def read(self, size=-1):
        want = max(0, min(size if size >= 0 else SIZE, SIZE-self.pos))
        out = bytearray()
        while want:
            index, start = divmod(self.pos, BLOCK)
            got = self.block(index)[start:start+want]
            out.extend(got)
            self.pos += len(got)
            want -= len(got)
        return bytes(out)


def selected(relative):
    return relative == "LICENSE.pdf" or relative.startswith((
        "bin/x86_64-linux-clang/", "lib/x86_64-linux-clang/", "lib/python/", "include/QNN/",
    ))


if __name__ == "__main__":
    destination = Path(sys.argv[1]).resolve()
    destination.mkdir(parents=True, exist_ok=False)
    with ZipFile(RangedArchive()) as archive:
        files = [entry for entry in archive.infolist() if entry.filename.startswith(PREFIX)
                 and not entry.is_dir() and selected(entry.filename[len(PREFIX):])]
        if not files or sum(entry.file_size for entry in files) > 2 * 1024**3:
            raise RuntimeError("unexpected QAIRT SDK layout")
        for entry in sorted(files, key=lambda item: item.header_offset):
            rel = PurePosixPath(entry.filename[len(PREFIX):])
            if rel.is_absolute() or ".." in rel.parts:
                raise RuntimeError("unsafe path in QAIRT archive")
            out = destination.joinpath(*rel.parts)
            out.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(entry) as incoming, out.open("xb") as written:
                shutil.copyfileobj(incoming, written)
            if rel.parts[0] == "bin":
                os.chmod(out, 0o755)
        print(f"Staged {len(files)} entries from official QAIRT {VERSION}", flush=True)
