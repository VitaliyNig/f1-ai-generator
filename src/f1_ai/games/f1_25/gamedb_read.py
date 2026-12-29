"""Read-only GVDB reader. Format: https://launcher.swofty.net/reference/gamedb/format.html.

Reads the game file as data; no executable inspection, database authoring or
installation. Missing keys remain missing, including inherited dataset fields.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
import struct

from .planned_trackdata import PlannedTrackData, planned_trackdata

MASK=b'tG5MYmBZEZZnrH7yg2qTC4qj42Jcq9'


class _ReadScope:
    def __init__(self):
        self.active = True
        self.entry = None


_read_scope = ContextVar('ai_gamedb_read_scope', default=None)


@contextmanager
def cached_reads():
    """Reuse one decoded GVDB during a job, re-reading the file on every lookup."""
    scope = _read_scope.get()
    if scope is not None and scope.active:
        # Nested helpers share the job's single slot.
        yield
        return
    scope = _ReadScope()
    token = _read_scope.set(scope)
    try:
        yield
    finally:
        # Also invalidate any context copied while this job was running.
        scope.active = False
        scope.entry = None
        _read_scope.reset(token)


def _unmask(raw):
    """(byte - MASK[(10 + i) % len(MASK)]) & 255 for every byte i of the value stream."""
    try:
        import numpy as np
    except ImportError:
        return bytes((v-MASK[(10+i)%len(MASK)])&255 for i,v in enumerate(raw))
    values=np.frombuffer(raw,np.uint8)
    keys=np.frombuffer(MASK,np.uint8)[(10+np.arange(len(values)))%len(MASK)]
    return (values-keys).tobytes()


def key(path):
    result=0xcbf29ce484222325
    for value in path.encode('utf-8'):
        result=((result^value)*0x100000001b3)&0xffffffffffffffff
    return result


class Database:
    def __init__(self,data):
        if len(data)<4:raise ValueError('Truncated GVDB header')
        count,=struct.unpack_from('<I',data)
        if count>(len(data)-4)//14:raise ValueError('Impossible GVDB record count')
        self.records={};position=4;stream=0;previous=-1;spans=[]
        for _ in range(count):
            if position+14>len(data):raise ValueError('Truncated GVDB record')
            lo,hi,tag,size=struct.unpack_from('<IIBI',data,position)
            position+=13;end=position+size
            if end>=len(data) or data[end]!=0:raise ValueError('Missing GVDB terminator')
            record_key=lo|(hi<<32)
            if hi<previous or record_key in self.records:raise ValueError('Unsorted/duplicate GVDB key')
            previous=hi
            self.records[record_key]=None;spans.append((record_key,tag,position,end,stream))
            position=end+1;stream+=size
        if position!=len(data):raise ValueError('Trailing GVDB bytes')
        # Values are masked by one running keystream over their concatenated bytes.
        plain=_unmask(b''.join(data[a:b] for _,_,a,b,_ in spans))
        for record_key,tag,a,b,offset in spans:
            self.records[record_key]=(tag,plain[offset:offset+b-a].decode('utf-8'))

    @classmethod
    def read(cls,path):
        raw = Path(path).read_bytes()
        scope = _read_scope.get()
        if scope is None or not scope.active or cls is not Database:
            return cls(raw)
        entry = scope.entry
        if entry is not None and entry[0] == raw:
            # The only state is a mapping of int keys to immutable (int, str)
            # tuples. Every caller, including the first one, owns its dict.
            result = cls.__new__(cls)
            result.records = entry[1].copy()
            return result
        scope.entry = None
        del entry
        result = cls(raw)
        if scope.active:
            scope.entry = (raw, result.records.copy())
        return result

    def get(self,path,default=None):
        record=self.records.get(key(path))
        return default if record is None else record[1]

    def tagged(self,path):return self.records.get(key(path))

    def rows(self,container,name):
        path=f'{container}._{name}_instancecount_'
        record=self.tagged(path)
        if record is None:return []
        if record[0]!=0:raise ValueError('Noninteger row count '+path)
        count=int(record[1])
        if not 0<=count<=100000:raise ValueError('Invalid row count '+path)
        result=[f'{container}.{name}_{i}' for i in range(count)]
        labels=[self.get(p+'._metadata_') for p in result]
        if None in labels or len(set(labels))!=len(labels):raise ValueError('Missing/duplicate row label '+path)
        return result

    def find(self,container,name,label):
        return next((p for p in self.rows(container,name) if self.get(p+'._metadata_')==label),None)

    def datasets(self):
        return {self.get(p+'._metadata_'):p for p in self.rows('track_data.game_setup','TrackDataSet')}

    def resolve(self,dataset,track,suffix):
        """Resolve a field literally through parent_data_set, preserving its origin."""
        datasets=self.datasets();seen=set()
        while dataset:
            if dataset in seen:raise ValueError('Dataset inheritance cycle')
            seen.add(dataset)
            if dataset not in datasets:raise ValueError('Unknown dataset '+dataset)
            prefix=datasets[dataset]
            row=self.find(prefix,'TrackData',track)
            if row is not None:
                path=row+'.'+suffix
                value=self.tagged(path)
                if value is not None:return dict(dataset=dataset,path=path,tag=value[0],value=value[1])
            dataset=self.get(prefix+'.parent_data_set')
        return None


def tyre_allocation(database, manifest, package, relative, *, required=True):
    """Resolve the target compound, respecting per-dataset ancestry and activation overrides."""
    import fnmatch
    if relative not in ('Harder', 'Medium', 'Softer'):
        return dict(value=relative, source='native weather category')
    dataset = package.removesuffix('_vehicle_package')
    field = 'TyreData_0.compound_' + relative.lower()
    if isinstance(database, PlannedTrackData):
        database.check(manifest)
        row = database.selection(dataset, field)['witness']
        if row is not None:
            return row
        if not required:
            return dict(value=None, source='missing allocation')
        raise ValueError('Missing physical tyre allocation: ' + dataset + '/' + relative)
    activation = manifest.get('activation') or {}
    parents = []
    sets = database.datasets()
    ds = dataset
    while ds:
        if ds in parents or ds not in sets:
            raise ValueError('Invalid tyre allocation dataset ancestry')
        parents.append(ds)
        ds = database.get(sets[ds] + '.parent_data_set')
    result = database.resolve(dataset, manifest['track_code'], field)
    donor = None
    if result is None:
        donor = activation.get('copy_from_track') or activation.get('copy_slot')
        if donor:
            result = database.resolve(dataset, donor, field)
    for ds in parents:
        matching = [v for v in activation.get('overrides', [])
                    if fnmatch.fnmatchcase(field, v['path'])
                    and (not v.get('datasets') or ds in v['datasets'])]
        if matching:
            if len({v['value'] for v in matching}) != 1:
                raise ValueError('Conflicting physical tyre allocation overrides')
            return dict(value=matching[-1]['value'], source='target activation override', dataset=ds, path=field)
        if result and ds == result['dataset']:
            if donor:
                return dict(result, source='inherited allocation', track=donor)
            return dict(result, source='target native database')
    if not required:
        return dict(value=None, source='missing allocation')
    raise ValueError('Missing physical tyre allocation: ' + dataset + '/' + relative)
