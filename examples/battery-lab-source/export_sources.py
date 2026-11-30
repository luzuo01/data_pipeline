"""Extract the submitted instrument models from an authorized upstream Git checkout."""
import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import subprocess
import tarfile
from xml.etree import ElementTree

REVISION = "5e78313990d96a51dfb51b79bd70224e90088526"
ASSETS = "src/battery_lab/assets/"
ENTRIES = ["cleaner_demo.xml", "instruments/balance.xml", "instruments/pipette_demo.xml"]
NOTICES = ["NOTICE.md", ASSETS + "instruments/PIPETTE_ATTRIBUTION.md",
           ASSETS + "instruments/PIPETTE_DIMENSIONS.md", ASSETS + "contrainer/meshes/LICENSE",
           ASSETS + "contrainer/meshes/OPENTRONS_CAD_ATTRIBUTION.md"]

def pack(checkout, output):
    def read(path):
        return subprocess.check_output(["git", "-C", str(checkout), "show", f"{REVISION}:{path}"])
    paths = {}
    def include(path):
        if path in paths:
            return
        data = read(path)
        paths[path] = data
        if path.endswith(".xml"):
            for node in ElementTree.fromstring(data).iter():
                if "file" in node.attrib:
                    include(str(PurePosixPath(path).parent / node.attrib["file"]))
    for name in ENTRIES:
        include(ASSETS + name)
    for name in NOTICES:
        include(name)
    manifest = {"repository": "https://github.com/SeolforFiver/battery-lab-mujoco.git",
                "revision": REVISION, "entries": [ASSETS + n for n in ENTRIES],
                "sha256": {p: hashlib.sha256(data).hexdigest() for p, data in sorted(paths.items())}}
    paths["source-manifest.json"] = json.dumps(manifest, indent=2).encode()
    with tarfile.open(output, "w:gz") as tar:
        for path, data in sorted(paths.items()):
            item = tarfile.TarInfo(path)
            item.size = len(data)
            tar.addfile(item, io.BytesIO(data))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    pack(args.checkout, args.output)
