"""Merge the owned fuel fields of an existing local Swofty track."""

from collections import defaultdict
import copy
import re

from .strategy import ALL_STRATEGY_DATASETS

DOCUMENT = "fuel_database.ops.json"
GENERAL = {"TrackGeneralData_0.number_of_laps", "TrackGeneralData_0.fuel_burn_per_lap"}
SHAPE = {
    "_TrackGeneralData_instancecount_",
    "_TrackFuelSettings_instancecount_",
    "TrackGeneralData_0._metadata_",
    "TrackFuelSettings_0._metadata_",
    "TrackFuelSettings_0._RaceFuelSettings_instancecount_",
}
FUEL = re.compile(
    r"TrackFuelSettings_0\.(?:Qualifying\.(?:full|short|one_shot)|"
    r"RaceFuelSettings_[01]\.(?:laps_\d+|percent_\d+|_metadata_))"
)


def _selector(code, dataset):
    return f"track_data.game_setup.TrackDataSet[_metadata_={dataset}].TrackData[_metadata_={code}]"


def _sync_overrides(activation, values):
    """Split only rules which set one of our fuel fields on multiple datasets."""
    result = []
    count = 0
    for old in activation.get("overrides", []):
        path = old["path"]
        if path in {"TrackGeneralData_*.number_of_laps", "TrackGeneralData_*.fuel_burn_per_lap"}:
            match = path.replace("*", "0")
        else:
            match = path
        if not (match in GENERAL or FUEL.fullmatch(match)):
            if path.startswith(("TrackGeneralData", "TrackFuelSettings")) and any(c in path for c in "*?["):
                raise ValueError("Unresolved wildcard in a fuel override")
            result.append(old)
            continue
        selected = old.get("datasets")
        if not selected or not isinstance(selected, list) or len(set(selected)) != len(selected):
            raise ValueError("Expected explicit fuel override datasets")
        grouped = defaultdict(list)
        for dataset in selected:
            update = values.get((dataset, match), old["value"])
            grouped[update].append(dataset)
        if len(grouped) == 1 and old["value"] in grouped:
            result.append(old)
            continue
        for value, group in grouped.items():
            result.append(dict(old, datasets=group, value=value))
        count += 1
    if count:
        activation["overrides"] = result
    return count


def donor_distance(manifest, database, plan):
    """Report a review threshold. The package owns wear and box tuning."""
    activation = manifest["activation"]
    donor = activation.get("copy_from_track") or activation.get("copy_slot")
    field = "TrackGeneralData_0.number_of_laps"
    desired = {op["select"]: op["value"] for op in plan["operations"] if op["field"] == field}
    result = []
    for ds in ALL_STRATEGY_DATASETS:

        def count(text):
            slots = str(text).replace(" ", "").split(",")
            return int(slots[-1 if ds.startswith(("f1_", "sprint_f1_")) else 1])

        races = count(desired[_selector(manifest["track_code"], ds)])
        source = database.resolve(ds, donor, field) if donor else None
        original = count(source["value"]) if source and source["value"] else None
        result.append(
            dict(
                dataset=ds,
                race_laps=races,
                donor_laps=original,
                review=not original or abs(races / original - 1) > 0.15,
            )
        )
    return dict(
        donor=donor,
        review_threshold=0.15,
        datasets=result,
        wear_scale_recalibrated=False,
        pit_spline_recalibrated=False,
    )


def merge(manifest, descriptor, documents, plan):
    """Return only changed JSON objects. Keep unrelated fields and operation order."""
    if not plan["database_generated"]:
        raise ValueError("A verified full fuel plan is required")
    code = manifest["track_code"]
    track_selector = f"tracks.Track[_metadata_={code}]"
    scopes = {_selector(code, ds): ds for ds in ALL_STRATEGY_DATASETS}
    desired, values = {}, {}
    for op in plan["operations"]:
        scope, field = op["select"], op["field"]
        key = scope, field
        if key in desired or op["op"] != "set":
            raise ValueError("Ambiguous generated fuel operation")
        if scope == track_selector and field == "fuel_burn_per_lap":
            desired[key] = op
        elif scope in scopes:
            if field in GENERAL or field in SHAPE or FUEL.fullmatch(field):
                desired[key] = op
                values[scopes[scope], field] = op["value"]
            # The full creation plan also proposes calendar and presentation
            # defaults. Existing tracks own those settings.
        else:
            raise ValueError("Unrelated selector in the generated fuel plan")
    if (track_selector, "fuel_burn_per_lap") not in desired or any(
        (_selector(code, ds), field) not in desired for ds in ALL_STRATEGY_DATASETS for field in GENERAL
    ):
        raise ValueError("Incomplete fleet fuel plan")
    updated = copy.deepcopy(manifest)
    fuel_value = desired[track_selector, "fuel_burn_per_lap"]["value"]
    act = updated["activation"]
    entries = act.setdefault("track_overrides", [])
    matches = [v for v in entries if v["path"] == "fuel_burn_per_lap"]
    if len(matches) > 1:
        raise ValueError("Duplicate track fuel overrides")
    if matches:
        matches[0]["value"] = fuel_value
    else:
        entries.append(dict(path="fuel_burn_per_lap", value=fuel_value))
    overrides = _sync_overrides(act, values)
    existing = {}
    files = copy.deepcopy(documents)
    for name, doc in files.items():
        for row in doc["ops"]:
            key = row.get("select"), row.get("field")
            if key not in desired:
                continue
            if (
                name != DOCUMENT
                or key in existing
                or row.get("op") != "set"
                or "value_from" in row
                or "value" not in row
                or ("type" in row and row["type"] != desired[key].get("type"))
            ):
                raise ValueError("A conflicting database operation already owns a fuel setting")
            existing[key] = row
    changes = {}
    if DOCUMENT not in files:
        files[DOCUMENT] = dict(schema_version=1, strict=True, ops=[])
        desc = copy.deepcopy(descriptor)
        desc["operations"].setdefault("database", []).append(DOCUMENT)
        changes["swofty.json"] = desc
    target = files[DOCUMENT]
    version = target.get("schema_version")
    if type(version) is not int or version != 1 or target.get("strict") is not True:
        raise ValueError("Expected strict schema 1 fuel database operations")
    additions = replacements = 0
    for key, op in desired.items():
        if key in existing:
            previous = existing[key]
            if previous["value"] != op["value"]:
                if key[1] in SHAPE or key[1].endswith("._metadata_"):
                    raise ValueError("Cannot replace the shape of an existing fuel dataset")
                previous["value"] = op["value"]
                replacements += 1
        else:
            target["ops"].append(op)
            additions += 1
    if updated != manifest:
        changes["manifest.json"] = updated
    if target != documents.get(DOCUMENT):
        changes[DOCUMENT] = target
    return changes, dict(
        fuel_fields=len(desired), additions=additions, replacements=replacements, activation_rules_updated=overrides
    )
