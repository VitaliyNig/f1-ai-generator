"""Predict only the physical TrackData fields on a pending Swofty track.add.

The installed database and the package are immutable inputs. A built overlay
already includes its clone and must use ordinary Database.resolve instead.
"""
import copy
import fnmatch
import json
import re


PIT = 'TrackPitData_0.pitSpeedLimit'
TYPES = {PIT: 1, **{'TyreData_0.compound_' + name: 4 for name in ('harder', 'medium', 'softer')}}
_SELECT = re.compile(r'track_data\.game_setup\.TrackDataSet\[_metadata_=([\w-]+)\]\.TrackData\[(?:_metadata_|track)=([\w-]+)\]')


def _operations(document, code):
    if isinstance(document, (str, bytes)):
        document = json.loads(document)
    rows = document.get('ops') if isinstance(document, dict) else document
    if not isinstance(rows, (list, tuple)):
        raise ValueError('Неверные операции базы для TrackData.')
    result = {}
    for op in rows:
        field = op.get('field')
        if field not in TYPES:
            continue
        match = _SELECT.fullmatch(op.get('select') or '')
        if not match:
            raise ValueError('Неоднозначная область операции TrackData для ' + field)
        if match[2] != code:
            continue
        label = match[1], field
        tag = op.get('type', TYPES[field])
        if (op.get('op') != 'set' or 'value_from' in op or type(tag) is not int or tag != TYPES[field]
                or type(op.get('value')) not in (int, float, str) or label in result
                or tag == 4 and not isinstance(op['value'], str)):
            raise ValueError('Не подтверждено единственное типизированное значение TrackData: ' + '/'.join(label))
        result[label] = copy.deepcopy(op)
    return result


def _same(field, a, b):
    return float(a) == float(b) if field == PIT else str(a) == str(b)


class PlannedTrackData:
    """Resolve the closest dataset after track.add and registered database operations."""

    def __init__(self, database, manifest, ops, *, synchronize=False):
        self.database = database
        self.manifest = copy.deepcopy(manifest)
        self.code = manifest['track_code']
        self.activation = self.manifest['activation']
        self.donor = self.activation.get('copy_from_track') or self.activation.get('copy_slot')
        if not self.code or not self.donor:
            raise ValueError('Для переноса TrackData нужны код и источник трассы.')
        self._datasets = database.datasets()
        self._direct = {}
        self.operations = _operations(ops, self.code)
        self.mirrors = []
        for (ds, field), op in self.operations.items():
            if ds not in self._datasets:
                raise ValueError('Неизвестный набор TrackData: ' + ds)
            old = self._raw(ds, self.code, field)
            if old is not None and _same(field, old['value'], op['value']):
                self._return_to_stock(ds, field, op, synchronize)

    def datasets(self):
        return self._datasets.copy()

    # Tyre pressures and suspension indices come from unchanged car_setup
    # tables. Keep their typed reader, without exposing raw TrackData.resolve.
    def find(self, container, name, label):
        return self.database.find(container, name, label)

    def rows(self, container, name):
        return self.database.rows(container, name)

    def get(self, path, default=None):
        return self.database.get(path, default)

    def tagged(self, path):
        return self.database.tagged(path)

    def check(self, manifest, ops=None):
        activation = manifest.get('activation') or {}
        if (self.code != manifest.get('track_code')
                or any(self.activation.get(k) != activation.get(k) for k in ('copy_from_track', 'copy_slot', 'overrides'))
                or ops is not None and self.operations != _operations(ops, self.code)):
            raise ValueError('План переноса TrackData не соответствует настройкам трассы.')

    def _raw(self, ds, track, field):
        key = ds, track, field
        if key not in self._direct:
            row = self.database.resolve(ds, track, field)
            # Parent fallback belongs *after* examining both direct rows.
            if row is not None and row['dataset'] == ds:
                if row.get('tag') != TYPES[field]:
                    raise ValueError('Неверный тип TrackData: ' + ds + '/' + field)
                self._direct[key] = dict(row, track=track)
            else:
                self._direct[key] = None
        return self._direct[key]

    def _overrides(self, ds, field):
        matching = [r for r in self.activation.get('overrides', [])
                    if (not r.get('datasets') or ds in r['datasets']) and fnmatch.fnmatchcase(field, r['path'])]
        if len({str(r['value']) for r in matching}) > 1:
            raise ValueError(f'Конфликт activation.overrides в {ds}/{field}.')
        return matching

    def _return_to_stock(self, ds, field, op, synchronize):
        """Swofty omits a typed edit identical to the pre-clone target value."""
        donor = self._raw(ds, self.donor, field)
        matches = self._overrides(ds, field)
        before = matches[-1] if matches else donor
        if before is None or _same(field, before['value'], op['value']):
            return
        if not synchronize or any(r['path'] != field for r in matches):
            raise ValueError(f'{ds}/{field}: Swofty пропустит возврат к исходному значению. '
                             'Укажите его явно только для этого набора в activation.overrides.')
        kept = []
        for rule in self.activation.get('overrides', []):
            if rule not in matches:
                kept.append(rule)
                continue
            remaining = [name for name in rule.get('datasets') or self._datasets if name != ds]
            if remaining:
                kept.append(dict(rule, datasets=remaining))
        mirror = dict(path=field, datasets=[ds], value=str(op['value']))
        self.activation['overrides'] = kept + [mirror]
        self.mirrors.append(mirror)

    def selection(self, dataset, field):
        """Resolve typed set, activation and the underlying row at each level, in that order."""
        ancestry = []
        ds = dataset
        while ds:
            if ds in ancestry or ds not in self._datasets:
                raise ValueError('Недопустимая цепочка наследования TrackData: ' + dataset)
            ancestry.append(ds)
            ds = self.database.get(self._datasets[ds] + '.parent_data_set')
        native = selected = None
        for ds in ancestry:
            # Swofty copies a donor row even for an existing code. A missing
            # donor row leaves that dataset's own row intact (e.g. F2 2024).
            donor = self._raw(ds, self.donor, field)
            base = donor if donor is not None else self._raw(ds, self.code, field)
            if base is not None:
                native = dict(base, source=('native target database' if base['track'] == self.code
                                            else 'cloned donor database'))
            if selected is None:
                op = self.operations.get((ds, field))
                # activation.overrides rewrites existing fields, including
                # blank ones. Only a typed operation can create a child field.
                overrides = self._overrides(ds, field) if base is not None else []
                if op is not None:
                    selected = dict(dataset=ds, value=op['value'], tag=TYPES[field],
                                    path=op['select']+'.'+field, source='scoped target database operation')
                elif overrides:
                    selected = dict(dataset=ds, value=overrides[-1]['value'], tag=TYPES[field],
                                    path=field, source='target activation override')
                else:
                    selected = native
            if native is not None:
                break
        return dict(ancestry=ancestry, native_origin=native, witness=selected)


def planned_trackdata(database, manifest, ops=(), *, synchronize=False):
    """Plan a stock-to-target copy. Callers enabling synchronization must emit plan.manifest."""
    if isinstance(database, PlannedTrackData):
        raise ValueError('Нельзя повторно клонировать уже запланированную TrackData.')
    return PlannedTrackData(database, manifest, ops, synchronize=synchronize)
