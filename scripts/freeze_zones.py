"""Extract deterministic observations from the official wheel without importing tzdata.

The TZif files are opened explicitly. The operating system's zoneinfo and any
installed copy of tzdata are irrelevant. No network required after download.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
from zipfile import ZipFile
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "experiments/witness"


def longitude_seconds(coordinates: str) -> int:
    match = re.fullmatch(r"[+-][0-9]{4}(?:[0-9]{2})?([+-])([0-9]{3})([0-9]{2})([0-9]{2})?", coordinates)
    if not match:
        raise ValueError(f"Bad coordinates: {coordinates}")
    sign, degrees, minutes, seconds = match.groups()
    value = 3600 * int(degrees) + 60 * int(minutes) + int(seconds or 0)
    if value > 180 * 3600 or int(minutes) >= 60 or int(seconds or 0) >= 60:
        raise ValueError("Bad longitude")
    return -value if sign == "-" else value


def extract(wheel: Path, spec: dict) -> dict:
    packed = wheel.read_bytes()
    if hashlib.sha256(packed).hexdigest() != spec["sha256"]:
        raise ValueError("Not the pinned tzdata release")
    instants = [datetime(y, m, 15, 12, tzinfo=timezone.utc)
                for y in spec["years"] for m in spec["months"]]
    names = []
    with ZipFile(BytesIO(packed)) as z:
        root = "tzdata/zoneinfo/"
        if z.read(root + "tzdata.zi").splitlines()[0].decode() != "# version " + spec["iana"]:
            raise ValueError("Unexpected IANA data version")
        for line in z.read(root + "zone1970.tab").decode().splitlines():
            if not line or line.startswith("#"):
                continue
            _, coordinates, name, *_ = line.split("\t")
            zone = ZoneInfo.from_file(BytesIO(z.read(root + name)), key=name)
            rows = []
            for instant in instants:
                when = instant.astimezone(zone)
                rows.append([when.tzname(), int(when.utcoffset().total_seconds())])
            names.append([name, longitude_seconds(coordinates), rows])
    if len({r[0] for r in names}) != len(names) or not names:
        raise ValueError("Missing or duplicate timezone")
    return {
        "iana": spec["iana"],
        "utc": [d.strftime("%Y-%m-%dT%H:%M:%SZ") for d in instants],
        "columns": ["zone", "longitude_arcseconds", "per_instant_[abbreviation,offset_seconds]"],
        "records": sorted(names),
    }


def encode(data):
    metadata = {k: v for k, v in data.items() if k != "records"}
    rows = ",\n".join(json.dumps(r, separators=(",", ":")) for r in data["records"])
    return (json.dumps(metadata, indent=2)[:-2] + ',\n  "records": [\n' + rows + '\n  ]\n}\n').encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    parser.add_argument("--output", type=Path, help="Write a new file instead of comparing the bundled data")
    args = parser.parse_args()
    spec = json.loads((FOLDER / "protocol.json").read_text())["zones"]
    data = extract(args.wheel, spec)
    payload = encode(data)
    if args.output:
        with args.output.open("xb") as f:
            f.write(payload)
    elif payload != (FOLDER / "zones.json").read_bytes():
        parser.error("Bundled zone observations differ")
    print(f'{len(data["records"])} zones × {len(data["utc"])} instants; SHA-256 {hashlib.sha256(payload).hexdigest()}')


if __name__ == "__main__":
    main()
