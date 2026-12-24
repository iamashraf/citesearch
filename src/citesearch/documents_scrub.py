"""Vector bytes after a purge. Chroma 1.5.9 writes data_level0.bin at full capacity from memory it does not clear, so the slots past the element count can hold bytes of a vector this process freed. The scrub zeroes those slots. The scan looks for given bytes in every file."""

import mmap
import struct
from collections.abc import Iterable
from pathlib import Path

HEADER = struct.Struct("<iQQQQ")  # hnswlib header.bin: version, level-0 offset, max elements, element count, bytes per element
CHUNK = 1 << 20


def _unused(segment: Path) -> tuple[Path, int, int]:
    """The data file and its byte range past the last live element. A size the header does not explain is refused: the live slots could be elsewhere."""
    raw = (segment / "header.bin").read_bytes()
    if len(raw) < HEADER.size:
        raise OSError(f"{segment.name}: header.bin is too short")
    _, offset, most, count, size = HEADER.unpack_from(raw)
    data = segment / "data_level0.bin"
    if data.stat().st_size != offset + most * size or count > most:
        raise OSError(f"{data.parent.name}: data_level0.bin does not match its header")
    return data, offset + count * size, offset + most * size


def scrub(index_dir: Path) -> None:
    """Zeroes the unused slots of every vector segment. A live element is never touched: they all sit before the element count."""
    for header in Path(index_dir).glob("*/header.bin"):
        data, start, end = _unused(header.parent)
        with open(data, "r+b") as out:
            for at in range(start, end, CHUNK):
                out.seek(at)
                if any(out.read(min(CHUNK, end - at))):
                    out.seek(at)
                    out.write(bytes(min(CHUNK, end - at)))
            out.flush()


def found(index_dir: Path, needles: Iterable[bytes], skip: Iterable[Path] = ()) -> list[Path]:
    """The files under INDEX_DIR, outside skip, that hold any of the needles."""
    needles, skip = [n for n in needles if n], [Path(s) for s in skip]
    hits = []
    for path in sorted(Path(index_dir).rglob("*")):
        if not path.is_file() or path.stat().st_size == 0 or any(path == s or s in path.parents for s in skip):
            continue
        with open(path, "rb") as source, mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ) as view:
            if any(view.find(needle) != -1 for needle in needles):
                hits.append(path)
    return hits
