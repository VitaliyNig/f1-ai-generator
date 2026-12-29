"""F1 25 installation, build identity and original handling resources."""
import hashlib
from importlib.util import find_spec
from pathlib import Path
import xml.etree.ElementTree as ET

from ...api import GameBuild

STEAM_127 = "46009bd31f49d93a92d73cbd0b66131d2b37964a92da7293168d3c3a872d9389"
CLASSES = ("f1_2025", "f1_2026", "f2_2025")
AUXILIARY = ("f1_2025_world", "f2_2024", "f2_2026")


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def handling(root, package):
    """Use the first exact team/handling match in the declared ERP search order."""
    from . import dynamics as vd
    from .formats import read_erp_selected

    prefix = f"eaid://{package}/teams/"
    seen = set()
    for erp in vd.team_vtf_erps(root, package):
        records = read_erp_selected(erp, lambda rid, kind: kind == "VTF" and rid.startswith(prefix))
        for rid, record in records.items():
            team = rid[len(prefix):].split("/")[0]
            if rid == prefix + team + "/handling/" + team + ".vtf" and team not in seen:
                seen.add(team)
                yield team, rid, record["data"][0]


class F125:
    game = "f1_25"
    version = "0.11.1"
    project_format = "Swofty/1"

    def detect(self, directory):
        root = Path(directory)
        if root.name.casefold() == "2025_asset_groups":
            root = root.parent
        digest = sha(root / "F1_25.exe")
        known = digest == STEAM_127
        assets = root / "2025_asset_groups"
        classes = tuple(c for c in CLASSES if (assets / (c+"_vehicle_package") / "teams").is_dir())
        capabilities = ["inspect"]
        if known and classes:
            capabilities.extend(("vtf", "profiles", "braking", "native_brakes", "native_vp"))
            if (root/"game_package/gamedatabases/gamedatabases.2025.bin").is_file():
                capabilities.extend(("measured", "trn", "native_pit_limits", "strategy"))
                if set(CLASSES) == set(classes):
                    capabilities.extend(("export", "trajectory", "native_reference"))
            if find_spec("embreex") is not None:
                capabilities.append("pit_clearance")
        return GameBuild(self.game, "1.27" if known else "unknown", digest, self.version,
                         tuple(capabilities), classes if known else (), "ERP3/BXML",
                         "vp-1.27.1" if known else "none", "qss3d-1", "season-pack-1",
                         telemetry="recorded-qualifying/1" if known else None, project_format=self.project_format)

    def fleet(self, directory, classes):
        from . import dynamics as vd
        from .formats import parse_bxml
        build = self.detect(directory)
        build.require("vtf")
        if not classes or not set(classes) <= set(build.classes).union(AUXILIARY):
            raise ValueError("Unavailable vehicle configuration")
        root = vd.game_asset_root(directory)
        result = {}
        for group in classes:
            package = group + "_vehicle_package"
            cars = {}
            for team, rid, raw in handling(root, package):
                xml = ET.tostring(parse_bxml(raw), encoding="unicode")
                car = vd.CarAeroChassisProfile.from_vtf_xml(xml, package=package, car=team)
                car.vtf_source = rid
                car.asset_root = root.resolve()
                car.vtf_binary_sha256 = hashlib.sha256(raw).hexdigest()
                cars[team] = car
            if not cars:
                raise ValueError(f"No native handling resources found for {group}")
            result[package] = [cars[k] for k in sorted(cars)]
        return result
