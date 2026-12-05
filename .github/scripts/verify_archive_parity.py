#!/usr/bin/env python3
"""Check that every file in a release ZIP exists in a repository and matches."""

import argparse
from pathlib import Path, PurePosixPath
import tempfile
import zipfile


def verify_archive(archive: Path, root: Path) -> int:
    root = root.resolve()
    seen = set()
    with zipfile.ZipFile(archive) as zf:
        corrupt = zf.testzip()
        if corrupt is not None:
            raise ValueError(f"Corrupt ZIP member: {corrupt}")
        for member in zf.infolist():
            if member.is_dir():
                continue
            name = member.filename
            relative = PurePosixPath(name)
            if not name or relative.is_absolute() or ".." in relative.parts or "\\" in name:
                raise ValueError(f"Unsafe ZIP member: {name}")
            if name in seen:
                raise ValueError(f"Duplicate ZIP member: {name}")
            seen.add(name)
            target = root.joinpath(*relative.parts)
            try:
                target.resolve().relative_to(root)
            except ValueError as exc:
                raise ValueError(f"ZIP member escapes repository: {name}") from exc
            if not target.is_file():
                raise FileNotFoundError(f"Missing repository file: {name}")
            if target.read_bytes() != zf.read(member):
                raise ValueError(f"Archive and repository differ: {name}")
    if not seen:
        raise ValueError("Archive contains no files")
    return len(seen)


def self_test() -> None:
    with tempfile.TemporaryDirectory(prefix="archive-parity-") as tmp:
        base = Path(tmp)
        root = base / "repo"
        (root / "anc").mkdir(parents=True)
        archive = base / "test.zip"
        with zipfile.ZipFile(archive, "w") as zf:
            zf.writestr("paper.tex", "paper")
            zf.writestr("anc/check.py", "check")
        (root / "anc" / "check.py").write_text("check", encoding="utf-8")

        try:
            verify_archive(archive, root)
        except FileNotFoundError as exc:
            if "paper.tex" not in str(exc):
                raise
        else:
            raise AssertionError("A missing paper.tex must fail parity")

        (root / "paper.tex").write_text("wrong", encoding="utf-8")
        try:
            verify_archive(archive, root)
        except ValueError as exc:
            if "differ: paper.tex" not in str(exc):
                raise
        else:
            raise AssertionError("Changed paper.tex bytes must fail parity")

        (root / "paper.tex").write_text("paper", encoding="utf-8")
        if verify_archive(archive, root) != 2:
            raise AssertionError("A matching two-file archive must pass")
    print("Archive parity controls passed: missing, changed, and matching files.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path)
    parser.add_argument("root", nargs="?", type=Path, default=Path("."))
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        if args.archive is not None:
            parser.error("--self-test does not accept an archive")
        self_test()
    elif args.archive is None:
        parser.error("an archive path is required")
    else:
        count = verify_archive(args.archive, args.root)
        print(f"Archive CRC and repository parity verified for {count} files.")


if __name__ == "__main__":
    main()
