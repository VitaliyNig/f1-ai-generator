"""One effective speed for VP Pit and the two AIBrakeSettings 910 rows."""
from __future__ import annotations

import copy
import fnmatch
import json
import re

import numpy as np


PIT_SPEED_FIELD = 'TrackPitData_0.pitSpeedLimit'
_SPECIAL = {'f1_2025_world_vehicle_package': 'unresolved_world_dataset',
            'f1_2024_story_vehicle_package': 'unresolved_story_dataset',
            'f1_2025_story_vehicle_package': 'unresolved_story_dataset'}
_TARGET = re.compile(r'track_data\.game_setup\.TrackDataSet\[_metadata_=([^\]]+)\]\.TrackData\[_metadata_=([^\]]+)\]')


def _valid_speed(value):
    speed = float(value)
    if not np.isfinite(speed) or not 0. < speed <= np.finfo(np.float32).max or np.float32(speed) <= 0.:
        raise ValueError('Invalid native PIT speed')
    return float(np.float32(speed))


def uses_incoming_limit(package):
    """World and Story have no proven database dataset mapping."""
    return package in _SPECIAL


def incoming_limit(root):
    """Retain the row attributes for editors that replace only the chosen speed."""
    tyres = []
    for group in root:
        if not group.tag.startswith('brake_line_tyre_sets'):
            continue
        lines = [line for line in group if line.get('id') == '910']
        if len(lines) != 1 or lines[0].get('curvature_gate') != 'false':
            raise ValueError('Target PIT line 910 is not a non-curvature speed cap')
        line = lines[0]
        cap = _valid_speed(line.get('max_speed', 'nan'))
        tyres.append(dict(tag=group.tag, tyre_attributes=dict(group.attrib),
                          line_attributes=dict(line.attrib), cap_mps=cap))
    if sorted(r['tag'] for r in tyres) != ['brake_line_tyre_sets_slicks', 'brake_line_tyre_sets_wets']:
        raise ValueError('Missing or duplicated PIT caps for slicks/wets')
    if tyres[0]['cap_mps'] != tyres[1]['cap_mps']:
        raise ValueError('Inconsistent or missing native target PIT caps across tyre sets')
    cap = tyres[0]['cap_mps']
    return dict(tyre_sets=tyres, cap_mps=cap, cap_kph=cap*3.6)


def _scoped_operations(ops, code):
    if isinstance(ops, (str, bytes)):
        ops = json.loads(ops)
    if not isinstance(ops, dict) or not isinstance(ops.get('ops'), list):
        raise ValueError('Invalid native preset database operations')
    scoped = {}
    for operation in ops['ops']:
        if operation.get('field') != PIT_SPEED_FIELD:
            continue
        match = _TARGET.fullmatch(operation.get('select', ''))
        if not match or operation.get('op') != 'set' or operation.get('type', 1) != 1:
            raise ValueError('Unsupported typed PIT speed database operation')
        if match[2] == code:
            scoped[match[1]] = operation
    return scoped


def pit_cap_authority(db, manifest, ops, package, *, database_sha256):
    """Resolve the closest applicable dataset, including clone, activation and operations."""
    dataset = package.removesuffix('_vehicle_package')
    if uses_incoming_limit(package):
        return dict(status=_SPECIAL[package], database_sha256=database_sha256,
                    requested_dataset=dataset, source='incoming native910 output preserved; no invented F1 alias')
    sets = db.datasets()
    if not re.fullmatch(r'(f1_202[56]|f2_202[456])', dataset) or dataset not in sets:
        raise ValueError('Unproven native PIT speed dataset mapping')
    companion = ('sprint_'+dataset) if dataset.startswith('f1_') else dataset+'_sprint'
    requested = [dataset]+([companion] if companion in sets else [])
    from .planned_trackdata import PlannedTrackData
    if isinstance(db, PlannedTrackData):
        db.check(manifest, ops)
        rows = [dict(db.selection(ds, PIT_SPEED_FIELD), requested_dataset=ds) for ds in requested]
        for row in rows:
            if row['native_origin'] is None or row['witness'] is None:
                raise ValueError('Missing typed native target PIT speed')
            row['cap_kph'] = float(row['witness']['value'])
            _valid_speed(row['cap_kph']/3.6)
        return _authority(dataset, rows, database_sha256)
    code = manifest['track_code']
    activation = manifest['activation']
    donor = activation['copy_from_track']
    scoped = _scoped_operations(ops, code)
    rows = []
    for asked in requested:
        ancestry = []
        ds = asked
        while ds:
            if ds in ancestry or ds not in sets:
                raise ValueError('Invalid PIT speed dataset ancestry')
            ancestry.append(ds)
            ds = db.get(sets[ds]+'.parent_data_set')
        native = db.resolve(asked, code, PIT_SPEED_FIELD)
        origin = 'native target database'
        if native is None:
            native = db.resolve(asked, donor, PIT_SPEED_FIELD)
            origin = 'cloned donor database'
        if native is None or native['tag'] != 1:
            raise ValueError('Missing typed native target PIT speed')
        for ds in ancestry:
            if ds in scoped:
                op = scoped[ds]
                selected = dict(source='scoped target database operation', dataset=ds,
                                path=op['select']+'.'+PIT_SPEED_FIELD, tag=1, value=op['value'])
                break
            overrides = [v for v in activation.get('overrides', [])
                         if fnmatch.fnmatchcase(PIT_SPEED_FIELD, v['path'])
                         and (not v.get('datasets') or ds in v['datasets'])]
            if overrides:
                if len({str(v['value']) for v in overrides}) != 1:
                    raise ValueError('Conflicting target PIT speed activation overrides')
                selected = dict(source='target activation override', dataset=ds,
                                path=PIT_SPEED_FIELD, tag=1, value=overrides[-1]['value'])
                break
            if ds == native['dataset']:
                selected = dict(native, source=origin)
                break
        else:
            raise ValueError('Unresolved native PIT speed precedence')
        kmh = float(selected['value'])
        _valid_speed(kmh/3.6)
        rows.append(dict(requested_dataset=asked, ancestry=ancestry, witness=selected,
                         native_origin=native, cap_kph=kmh))
    return _authority(dataset, rows, database_sha256)


def _authority(dataset, rows, database_sha256):
    if len({r['cap_kph'] for r in rows}) != 1:
        raise ValueError('Race and sprint PIT limits differ for the same AI profile')
    return dict(status='resolved_native_database', field=PIT_SPEED_FIELD, native_db_tag=1,
                units='kilometres per hour', database_sha256=database_sha256, requested_dataset=dataset,
                cap_kph=rows[0]['cap_kph'], rows=rows)


def effective_mps(authority, incoming):
    if authority['status'] == 'resolved_native_database':
        return _valid_speed(authority['cap_kph']/3.6)
    if authority['status'] in _SPECIAL.values():
        _valid_speed(incoming)
        return incoming
    raise ValueError('Unproven PIT speed authority')


def choose_pit_cap(incoming, authority):
    result = copy.deepcopy(incoming)
    result.update(authority=authority, incoming_cap_mps=incoming['cap_mps'], incoming_cap_kph=incoming['cap_kph'])
    result['cap_mps'] = effective_mps(authority, incoming['cap_mps'])
    resolved = authority['status'] == 'resolved_native_database'
    if resolved:
        result['cap_kph'] = authority['cap_kph']
    result['native_cap_kph'] = result['cap_mps']*3.6
    for row in result['tyre_sets']:
        attrs = dict(row['line_attributes'])
        if resolved:
            attrs['max_speed'] = format(result['cap_mps'], '.9g')
        row['chosen_line_attributes'] = attrs
    return result
