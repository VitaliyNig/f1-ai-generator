"""Select the VTF track entry used by a Swofty track.add operation."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True, eq=False)
class TrackERS(Mapping):
    """Carry the clone source inside the solver, outside the serialized overrides."""

    target: str
    source: str
    fields: Mapping

    def __getitem__(self, field):
        return self.fields[field]

    def __iter__(self):
        return iter(self.fields)

    def __len__(self):
        return len(self.fields)

    def entry(self, code, entries):
        if code != self.target:
            raise ValueError(f'ERS for {self.target} cannot be applied to {code}')
        return code if code in entries else self.source


def for_manifest(manifest):
    """Swofty edits cars only when at least one ERS field is delivered.

    A vehicle that already has the destination uses its own record. Otherwise
    the loader clones that vehicle's copy_from_track entry, including curves.
    The menu slot is independent. A plain mapping retains the standalone
    solver's explicit, target-only meaning.
    """
    fields = manifest.get('ers')
    target = manifest.get('track_code')
    source = (manifest.get('activation') or {}).get('copy_from_track')
    if not fields or not target or not source or source == target:
        return fields
    return TrackERS(target, source, dict(fields))


def progress_value(root, manifest, field):
    """Match the entry Swofty changes, including target-first selection and Common defaults."""
    records = {}
    for entry in root.findall('EnergyRecoverySystem/TrackSettings'):
        key = entry.find('Track')
        code = key.get('value') if key is not None else None
        if not code or code in records:
            raise ValueError('Ambiguous ERS setting for track ' + str(code))
        records[code] = entry
    target = manifest['track_code']
    binding = TrackERS(target, manifest['activation']['copy_from_track'], {})
    base = binding.entry(target, records)
    if base not in records:
        raise ValueError('Missing ERS settings in the source VTF for track ' + base)
    items = records[base].findall(field) or root.findall('EnergyRecoverySystem/Common/' + field)
    if len(items) != 1 or items[0].get('value') is None:
        raise ValueError('Missing overtake point ' + field + ' in the track VTF for ' + base)
    return base, float(items[0].get('value'))
