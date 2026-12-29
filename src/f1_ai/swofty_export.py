"""Local-only Swofty export. Never load native libraries or execute package actions."""

from contextlib import nullcontext
import io
import hashlib
import json
import os
from pathlib import Path
import time
import zipfile

from .files import fresh_path, new_file as _new_output
from .swofty import track_header, _check_archive, _members, _json, documents as _documents
from .games.f1_25 import ers_plan, erp_writer, export_plan, fuel_merge, native


def _sha(stream):
    stream.seek(0)
    return hashlib.file_digest(stream, "sha256").hexdigest()


def _bytes(document):
    raw = (json.dumps(document, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
    if len(raw) > 2 << 20:
        raise ValueError("Generated metadata exceeds the Swofty reader limit")
    return raw


def _metadata(archive, manifest):
    header = track_header(archive)
    if _json(archive, "manifest.json") != manifest:
        raise ValueError("Package identity changed")
    if not isinstance(header["kind"], list) or not {"database", "erp"} <= set(header["kind"]):
        raise ValueError("Export requires a track with database and ERP support")
    actions = header["operations"]
    assets = dict(_documents(archive, actions, "assets"))
    tracks = [r for doc in assets.values() for r in doc["ops"] if r.get("op") == "track.add"]
    if any(r.get("op") not in {"lang.set", "track.add"} for doc in assets.values() for r in doc["ops"]):
        raise ValueError("Only a track addition and localized names may accompany an AI export")
    if len([n for n in archive.namelist() if n.lower().endswith(".erp")]) != 1:
        raise ValueError("Expected one declared track ERP")
    if len(tracks) != 1 or tracks[0].get("source") != ".":
        raise ValueError("Expected one track.add for the package root")
    documents = dict(_documents(archive, actions, "database"))
    if fuel_merge.DOCUMENT not in documents and any(
        name.casefold() == fuel_merge.DOCUMENT for name in archive.namelist()
    ):
        raise ValueError("A dormant fuel document already exists")
    if any(n in {"swofty.json", "manifest.json", manifest["erp"]} or n in assets for n in documents):
        raise ValueError("Overlapping package operation roles")
    return header, documents


def _member(item):
    info = zipfile.ZipInfo(item.filename, item.date_time)
    info.compress_type = item.compress_type
    info.external_attr = item.external_attr
    info.internal_attr = item.internal_attr
    info.create_system = item.create_system
    info.comment = item.comment
    info.file_size = item.file_size
    return info


def _copy(source, output):
    signature = hashlib.sha256()
    while data := source.read(1 << 20):
        signature.update(data)
        output.write(data)
    return signature.digest()


def _write(source, path, erp, edits, metadata):
    signatures = {}
    additions = set(metadata) - set(source.namelist())
    if not additions <= {fuel_merge.DOCUMENT}:
        raise ValueError("Attempt to create an unapproved package member")
    with zipfile.ZipFile(path, "x", allowZip64=True) as out:
        for item in source.infolist():
            name = item.filename
            info = _member(item)
            if name in metadata:
                out.writestr(info, _bytes(metadata[name]))
                continue
            with source.open(item) as orig, out.open(info, "w", force_zip64=item.file_size >= 1 << 30) as target:
                if name == erp:
                    erp_writer.write(orig, target, edits)
                else:
                    signatures[name] = _copy(orig, target)
        for name in sorted(additions):
            out.writestr(zipfile.ZipInfo(name), _bytes(metadata[name]))
    return signatures


class _Preview(io.BytesIO):
    """Bound the optional all-in-memory verification before growing the buffer."""

    limit = 2 << 30

    def write(self, data):
        if self.tell() + len(data) > self.limit:
            raise ValueError("The verification ZIP exceeds 2 GiB. Choose a new destination file.")
        return super().write(data)


def _verify(source, path, erp, edits, metadata, signatures, *, track_policy=False):
    with nullcontext(path) if isinstance(path, _Preview) else path.open("rb") as stream:
        _check_archive(stream)
        with zipfile.ZipFile(stream) as output:
            _members(output)
            names = source.namelist()
            if output.namelist() != names + sorted(set(metadata) - set(names)):
                raise ValueError("ZIP inventory or order changed")
            for name, signature in signatures.items():
                with output.open(name) as member:
                    if hashlib.file_digest(member, "sha256").digest() != signature:
                        raise ValueError("An unrelated ZIP member changed")
            for name, doc in metadata.items():
                if output.read(name) != _bytes(doc) or _json(output, name) != doc:
                    raise ValueError("Package metadata readback mismatch")
            _metadata(output, metadata.get("manifest.json", _json(source, "manifest.json")))
            with source.open(erp) as original, output.open(erp) as candidate:
                result = erp_writer.verify(original, candidate, edits)
            if track_policy:
                with output.open(erp) as candidate:
                    result["erp_policy"] = erp_writer.track_policy(candidate)
        result["sha256"] = _sha(stream)
        result["size_bytes"] = stream.seek(0, 2)
    result.update(
        unchanged_members=len(signatures), metadata=sorted(metadata), source_unchanged=True, runtime_verified=False
    )
    return result


def export(
    path,
    game,
    destination,
    *,
    repair_pit=False,
    align_controllers=False,
    repair_zones=False,
    require_pit_clearance=False,
    optimize_line=False,
    fit_pit=False,
    driver_guidance=False,
    expected_source=None,
    progress=None,
    plot_data=False,
):
    """Compute and verify a new package. Pass None for a bounded, in-memory verification only."""
    if driver_guidance and not optimize_line:
        raise ValueError("Driver guidance requires the complete guided calculation")
    if fit_pit and not optimize_line:
        raise ValueError("Pit fitting requires the complete guided calculation")
    path = Path(path)
    if destination is None:
        if path.stat().st_size > _Preview.limit:
            raise ValueError("In-memory verification supports inputs up to 2 GiB. Choose a new destination file.")
        target = _Preview()
    else:
        dest = fresh_path(destination, game=game)
        if dest.suffix.lower() != ".zip":
            raise ValueError("Choose a ZIP filename")
        if path.resolve() == dest:
            raise FileExistsError("The destination must be a new file")
        target = _new_output(dest)
    if progress:
        progress(0, 0, "Reading package and vehicle data")
    started = time.perf_counter()
    from .games.f1_25 import line_application
    from .jobs import checkpoint

    try:
        job = native.prepare(
            path,
            game,
            mode="measured",
            strategy=True,
            complete_roster=True,
            for_export=True,
            repair_pit=repair_pit,
            plot_data=plot_data,
            optimize_line=optimize_line,
            expected_source=expected_source,
            progress=progress,
        )
    except line_application.Rejected as refusal:
        return dict(
            status="Rejected",
            export_supported=False,
            export_blocked=str(refusal),
            warnings=[str(refusal)],
            trajectory=refusal.report,
        )
    from .games.f1_25.pit_audit import check_export

    checkpoint(progress, 'pit', report=job.report)
    if not check_export(job, game, required=require_pit_clearance, progress=progress, fit=fit_pit):
        return job.report
    if progress:
        progress(0, 0, "Checking the source archive and controller matrix")
    if driver_guidance:
        from .games.f1_25.guidance import SCHEMA

        job.settings["driver_guidance"] = SCHEMA
    plan = export_plan.Edits(job)
    manifest = job.package.manifest
    erp = manifest["erp"]
    with path.open("rb") as stream, target as pending:
        if _sha(stream) != job.package.input_sha256:
            raise ValueError("Source package changed before export")
        _check_archive(stream)
        with zipfile.ZipFile(stream) as archive:
            _members(archive)
            header, documents = _metadata(archive, manifest)
            with archive.open(erp) as member:
                job.report["input_erp_policy"] = erp_writer.track_policy(member)
            if job.report["input_erp_policy"]["unverified_crowd_versions"]:
                job.report["warnings"].append(
                    "A CrowdPlacement version differs from the reference set. The resource was preserved. "
                    "Check compatibility separately before use."
                )
            with archive.open(erp) as member:
                plan.controllers(member, game, align_controllers)
            if progress:
                progress(0, len(job.inputs), "Preparing controllers and energy settings")
            settings = ers_plan.bind(job, game)
            report = plan.solve(repair_zones, progress)
            checkpoint(progress, 'resources')
            details = plan.finish()
            if optimize_line:
                details["trajectory_fragments"] = line_application.verify_payload(
                    plan.resources, report["trajectory"]
                )
            checkpoint(progress, "strategy")
            metadata, fuel = fuel_merge.merge(manifest, header, documents, report["fuel_plan"])
            report["race_distance"] = fuel_merge.donor_distance(
                manifest, job.conditions.database, report["fuel_plan"]
            )
            if any(row["review"] for row in report["race_distance"]["datasets"]):
                report["warnings"].append(
                    "Review tyre wear scales and pit spline settings in game. "
                    "Donor lap count is missing or differs by more than 15%. These settings are preserved."
                )
            if report["ers_plan"]["generated"]:
                metadata.setdefault("manifest.json", dict(manifest))["ers"] = settings
                report["warnings"].append(
                    "Missing track ERS settings derived from a first VP pass. Verify in game."
                )
            report["timing_s"]["preparation_and_solve"] = time.perf_counter() - started
            if progress:
                progress(len(job.inputs), len(job.inputs), "Writing verified changes")
            then = time.perf_counter()
            signatures = _write(archive, pending, erp, plan.resources, metadata)
            report["timing_s"]["write"] = time.perf_counter() - then
            if progress:
                progress(len(job.inputs), len(job.inputs), "Checking output and original")
            then = time.perf_counter()
            details.update(
                _verify(archive, pending, erp, plan.resources, metadata, signatures, track_policy=True), fuel=fuel
            )
            if details["erp_policy"]["codecs"] != report["input_erp_policy"]["codecs"]:
                raise ValueError("ERP compression inventory changed")
        if _sha(stream) != job.package.input_sha256 or not os.path.samestat(os.fstat(stream.fileno()), path.stat()):
            raise ValueError("Original package changed during export")
        report["timing_s"]["verify"] = time.perf_counter() - then
        details.update(verification_only=destination is None)
        report.update(export=details, status="Passed")
        if optimize_line:
            report["trajectory"].update(applied=destination is not None, archive_readback=True)
            if report.get("pit_correction", {}).get("accepted"):
                report["pit_correction"].update(applied=destination is not None, archive_readback=True)
            if driver_guidance:
                report["guidance"].update(applied=destination is not None, archive_readback=True)
        if "pit_plot" in report:
            report["plot"].update(report.pop("pit_plot"))
        report["warnings"].append(
            "Existing embedded native modules are preserved as inert bytes. Review before installing."
        )
        if plan.aligned:
            report["warnings"].append(
                "Uses matching controller data from the local installation. Keep this copy private."
            )
        json.dumps(report, allow_nan=False)
        if progress:
            label = "Publishing verified package" if destination is not None else "Verification complete"
            progress(len(job.inputs), len(job.inputs), label)
    return report
