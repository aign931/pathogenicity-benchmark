"""Check the files listed in a package's SHA256SUMS.csv using standard Python."""

import argparse
import csv
import hashlib
from pathlib import Path, PurePosixPath
import re
import sys


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(root, manifest):
    errors = []
    seen = set()
    checked = 0
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        if len(fields) != len(set(fields)):
            raise ValueError("Duplicate manifest columns")
        if not {"path", "sha256"}.issubset(fields):
            raise ValueError("Manifest requires path and sha256 columns")
        size_fields = [field for field in ("size_bytes", "bytes") if field in fields]
        if len(size_fields) != 1:
            raise ValueError("Manifest requires exactly one size_bytes or bytes column")
        size_field = size_fields[0]
        for number, row in enumerate(reader, start=2):
            relative = row.get("path") or ""
            try:
                if None in row or any(value is None for value in row.values()):
                    raise ValueError("Malformed CSV row")
                path = PurePosixPath(relative)
                if (not relative or path.is_absolute() or "\\" in relative
                        or ":" in relative or ".." in path.parts
                        or path.as_posix() != relative or relative == "."):
                    raise ValueError("Path must be a relative, forward-slash file path")
                if relative in seen:
                    raise ValueError("Duplicate file entry")
                seen.add(relative)
                expected = row["sha256"]
                if not re.fullmatch(r"[0-9a-fA-F]{64}", expected):
                    raise ValueError("Invalid SHA256 value")
                if not re.fullmatch(r"[0-9]+", row[size_field]):
                    raise ValueError("Invalid byte count")
                target = (root / relative).resolve()
                try:
                    target.relative_to(root)
                except ValueError:
                    raise ValueError("File resolves outside the package directory")
                if target == manifest.resolve():
                    raise ValueError("A manifest cannot include itself")
                if not target.is_file():
                    raise ValueError("File missing or not a regular file")
                if target.stat().st_size != int(row[size_field]):
                    raise ValueError("File size differs")
                if file_digest(target) != expected.lower():
                    raise ValueError("SHA256 differs")
                checked += 1
            except (OSError, ValueError, RuntimeError) as error:
                errors.append("Row {} ({}): {}".format(number, relative, error))
    if not seen and not errors:
        errors.append("Manifest contains no file entries")
    return checked, errors


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent,
                        help="Package directory (default: this script's directory)")
    parser.add_argument("--manifest", type=Path,
                        help="Manifest path, absolute or relative to --root (default: SHA256SUMS.csv)")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    manifest = args.manifest or Path("SHA256SUMS.csv")
    if not manifest.is_absolute():
        manifest = root / manifest
    try:
        checked, errors = verify(root, manifest)
    except (OSError, ValueError, UnicodeError, csv.Error, RuntimeError) as error:
        print("Cannot verify package: {}".format(error), file=sys.stderr)
        return 2
    if errors:
        for error in errors[:20]:
            print(error, file=sys.stderr)
        if len(errors) > 20:
            print("{} additional errors".format(len(errors) - 20), file=sys.stderr)
        print("Verification failed: {} file(s) passed; {} error(s).".format(
            checked, len(errors)), file=sys.stderr)
        return 1
    print("Verified {} files: sizes and SHA256 values match.".format(checked))
    return 0


if __name__ == "__main__":
    sys.exit(main())
