"""Admit only measured, internally consistent changes to F1 25 track resources."""

from collections import Counter
import json

from . import bxml, dynamics, layout_guards, native, pkg, zones, strategy
from .conditions import CONTROL
from .formats import read_erp_selected
from .erp_writer import Replacement
from .strategy_job import TYPES
from ...jobs import checkpoint

CONTROLLERS = dict(CONTROL, AIBraking=("brpd", "AIBR"), AICruising=("crpd", "AICR"), AIThrottle=("thpd", "AITH"))
ALLOWED = frozenset({"AISplineData", "TM"} | native.SUFFIX.keys() | TYPES.keys() | CONTROLLERS.keys())


def add(edits, item, parts):
    original = tuple(item["data"])
    updated = tuple(parts)
    if item["type"] not in ALLOWED or item["id"] in edits:
        raise ValueError("Duplicate or unsupported ERP edit")
    if original != updated:
        edits[item["id"]] = Replacement(item["type"], original, updated)


def _variation(item, kind, team):
    (raw,) = item["data"]
    doc = pkg.read_bytes(raw)
    value = doc.get(CONTROLLERS[kind][1])
    if (
        item["type"] != kind
        or not value
        or value.get("vehicle") != "stri " + team
        or value.get("PkgObjectVersion") != 1
        or not value.get("sampleSetList")
    ):
        raise ValueError(f"Unverified {team} {kind} controller")
    return value["variation"]


def _path(track, key, suffix):
    return f"eaid://environment_package/tracks/{track}/ai/{key}/{key.split('/')[1]}.{suffix}"


def _entry_reserve(job, review, progress):
    """Preserve measured pre-transfer PIT demand on the very same entry bend.

    A new main approach speed changes block 1 even though the PIT path stays
    fixed. Only re-evaluate the vehicles that witnessed a now-mild unmarked
    entry. Keep the two VP populations separate. Never import an old clock.
    """
    if not job.original_main:
        return []
    requests = {}
    for warning in review["warnings"]:
        witness = warning.get("braking_witness") or {}
        key = witness.get("source")
        if (
            warning["kind"] == "pit bend without corner annotation"
            and warning.get("route") == "pit"
            and warning.get("phase") == "before_910"
            and warning.get("needs_braking") is False
            and warning.get("covered_by_zone") is False
            and warning.get("braking_kmh") is not None
            and key in job.inputs
            and "VPTimes" in job.inputs[key]
        ):
            requests.setdefault(key, {})[warning["gate"]] = warning
    if not requests:
        return []
    source = native.original_approach(job)
    found = {}
    for key, bends in sorted(requests.items()):
        if progress:
            progress(0, 0, "Checking the original pit approach")
        files, _ = source.solve(key, include_strategy=False)
        profile = zones.Profiles()
        profile.add(key, files["vp_times"])
        audit = profile.check(source.package)
        for previous in audit["problems"]:
            current = bends.get(previous.get("gate"))
            if (
                not current
                or previous.get("kind") != "pit apex without corner zone"
                or previous.get("route") != "pit"
                or previous.get("phase") != "before_910"
                or previous.get("braking_kmh") is None
                or not previous.get("needs_braking")
                or previous.get("covered_by_zone") is not False
                or previous["braking_witness"]["source"] != key
                or previous["station_m"] != current["station_m"]
            ):
                continue
            evidence = dict(
                vehicle=key,
                before_kmh=previous["braking_kmh"],
                after_kmh=current["braking_kmh"],
                original_witness=previous["braking_witness"],
                applied_witness=current["braking_witness"],
                original_vp_sha256=native.digest(files["vp_times"]),
                applied_vp_sha256=job.report["vehicles"][key]["vp"],
            )
            found[previous["gate"]] = dict(previous, approach_evidence=evidence)
    return list(found.values())


class Edits:
    """Bind the final controller matrix, layout and calculated resources by full ID."""

    def __init__(self, job):
        self.job = job
        self.profiles = zones.Profiles(guidance=bool(job.settings.get("driver_guidance")))
        self.resources = {}
        self.controller_digest = {}
        self.aligned = 0
        self.checked = 0
        self.track = job.package.manifest["track_code"]
        for kind in {row["resource"] for row in job.report["layout"]["changes"]}:
            (source,) = (r for r in job.package.records.values() if r["type"] == kind)
            parts = bxml.checked_fragments(job.package.roots[kind], source["data"])
            add(self.resources, source, parts)

    def controllers(self, member, game, align):
        """Check all five controller families before admitting a package.

        A class must use its own car and the configured wing. Rebinding
        requires an explicit option and an authoritative local installation.
        """
        local = dynamics.game_asset_root(game)
        wing = self.job.conditions.wing
        reference = dynamics.CANONICAL_REFERENCE_TRACKS_BY_LEVEL[wing]
        # A handling-only car variant does not imply a native AI resource.
        # Check the game's actual per-track AI roster for each racing class.
        folders = local / "environment_package" / "tracks" / reference / "ai"
        groups = [name + "_vehicle_package" for name in (*native.CLASSES, *native.AUXILIARY)]
        for group in [*groups, native.SC]:
            expected = {group + "/" + p.stem for p in (folders / group).glob("*/*.erp") if p.stem == p.parent.name}
            actual = {key for key in self.job.inputs if key.startswith(group + "/")}
            if not expected or expected != actual:
                raise ValueError("Missing or unexpected native AI vehicle for " + group)
        incoming = read_erp_selected(member, lambda _, kind: kind in CONTROLLERS)
        if len(incoming) != len(CONTROLLERS) * len(self.job.inputs):
            raise ValueError("Expected five controller resources per vehicle")
        for key in sorted(self.job.inputs):
            team = key.split("/")[1]
            stock = None
            self.controller_digest[key] = {}
            for kind, (suffix, _) in CONTROLLERS.items():
                source_id = _path(self.track, key, suffix)
                original = incoming.get(source_id)
                if original is None:
                    raise ValueError("Missing controller for " + key)
                final = original
                if _variation(original, kind, team) != "stri " + wing:
                    if not align:
                        raise ValueError(
                            f"{key} has a different wing. Use --align-controllers with the installed game."
                        )
                    if stock is None:
                        path = local / "environment_package" / "tracks" / reference / "ai" / key / (team + ".erp")
                        stock = read_erp_selected(path, lambda _, k: k in CONTROLLERS)
                    final = stock.get(_path(reference, key, suffix))
                    if final is None or _variation(final, kind, team) != "stri " + wing:
                        raise ValueError("Cannot establish a complete same-team controller set for " + key)
                    add(self.resources, original, final["data"])
                    self.aligned += 1
                self.checked += 1
                self.controller_digest[key][kind] = native.digest(final["data"][0])
        self.job.settings["align_controllers"] = bool(align)
        self.job.settings["controller_matrix_sha256"] = native.digest(
            json.dumps(self.controller_digest, sort_keys=True).encode("ascii")
        )

    def collect(self, key, files, row):
        if "vp_times" in files:
            self.profiles.add(key, files["vp_times"])
        for kind, value in row.get("controllers", {}).items():
            if self.controller_digest[key][kind] != value["sha256"]:
                raise ValueError("A controller changed between preflight and calculation")
        inputs = self.job.inputs[key]
        for kind in native.SUFFIX.keys() | TYPES.keys():
            if kind not in inputs:
                continue
            suffix = native.SUFFIX[kind] if kind in native.SUFFIX else TYPES[kind][0]
            blobs = [files[suffix]]
            if kind == "AIBrakeSettings" and suffix + ".tsmd" in files:
                blobs.append(files[suffix + ".tsmd"])
            add(self.resources, inputs[kind], blobs)

    def solve(self, repair_zones, progress):
        job = self.job
        job.settings["repair_zones"] = bool(repair_zones)
        report = native.solve_all(job, collect=self.collect, progress=progress)
        checkpoint(progress, "corners")
        review = self.profiles.check(job.package)
        new_line = "optimized_line" in job.settings
        reserve = _entry_reserve(job, review, progress) if new_line and repair_zones else []
        if repair_zones and (not review["passed"] or reserve):
            first = {k: v.get("vp") for k, v in report["vehicles"].items()}
            if progress:
                progress(0, len(job.inputs), "Rechecking braking zones and recalculating the fleet")
            edits = self.profiles.repair(job.package, review, new_line=new_line, reserve=reserve)
            report["layout"]["changes"].extend(edits)
            report["timing_s"]["first_solve"] = report["timing_s"]["solve"]
            # Controllers, route coordinates, clocks and all existing brake
            # IDs stay fixed. Recompute the native basins and ch0 addresses.
            job.added_ids = frozenset(edit["brake_id"] for edit in edits if "brake_id" in edit)
            job.geometry = native.layout(job.package)
            job.strategy.markers = strategy._side_markers(job.geometry[0])
            self.profiles = zones.Profiles(guidance=bool(job.settings.get("driver_guidance")))
            self.resources = {r: c for r, c in self.resources.items() if c.kind in CONTROLLERS or c.kind == "TM"}
            (source,) = (r for r in job.package.records.values() if r["type"] == "AISplineData")
            add(self.resources, source, bxml.checked_fragments(job.geometry[0], source["data"]))
            report = native.solve_all(job, collect=self.collect, progress=progress)
            checkpoint(progress, "corners")
            if first != {k: v.get("vp") for k, v in report["vehicles"].items()}:
                raise ValueError("A zone-only correction changed VP clocks")
            review = self.profiles.check(job.package)
        if not review["passed"] and not repair_zones:
            raise ValueError(
                "Unresolved braking coverage. "
                + str(review["problems"][0])[:166]
                + ". Use --repair-zones to try a bounded corner correction."
            )
        report["corner_coverage"] = self.profiles.summary(review)
        if self.profiles.dry is not None:
            self.guidance(progress)
        if new_line and review["warnings"]:
            report["corner_coverage"]["findings"] = review["warnings"]
            report["warnings"].append("Review the remaining corner annotations in corner_coverage.findings.")
        return report

    def guidance(self, progress):
        """Use only the last successful fleet solve, including any re-paired brakes."""
        import time

        from . import guidance

        if progress:
            progress(0, 0, "Updating DRL and suggested gears")
        start = time.perf_counter()
        job = self.job
        saved, item, parts, evidence = guidance.generate(job.package, self.profiles.dry)
        # Replacing a prior pit-yield repair is safe only with the updated TM.
        job.package.roots["TM"] = saved
        self.resources.pop(item["id"], None)
        add(self.resources, item, parts)
        report = job.report
        report["guidance"] = evidence
        if job.plot_data:
            from .guidance_plan import overlay

            report["plot"]["guidance"] = overlay(
                job.package.roots["AISplineData"], job.package.roots["TrackSpace"], evidence
            )
        report["timing_s"]["guidance"] = time.perf_counter()-start
        if evidence["changed"]:
            report["layout"]["changes"].append(dict(resource="TM", operation="driver_guidance"))
        if not evidence["layer"]["present"]:
            report["warnings"].append("DRL markup updated. Could not confirm the World reference and DRL instance.")

    def finish(self):
        report = self.job.report
        cap = min(r["pit_limit_mps"] for r in report["vehicles"].values()) * 3.6
        check = layout_guards.validate(self.job.package, pit_kph=cap)
        report["layout"].update({k: v for k, v in check.items() if k != "changes"})
        if not report["fuel_plan"]["database_generated"]:
            raise ValueError("The fleet lacks a verified fuel budget")
        report["resource_changes"] = {
            rid: dict(
                type=edit.kind,
                fragments=[
                    dict(index=i, before=native.digest(a), after=native.digest(b))
                    for i, (a, b) in enumerate(zip(edit.original, edit.updated, strict=True))
                    if a != b
                ],
            )
            for rid, edit in sorted(self.resources.items())
        }
        return dict(
            controllers_checked=self.checked,
            controllers_aligned=self.aligned,
            resource_types=dict(sorted(Counter(r.kind for r in self.resources.values()).items())),
        )
