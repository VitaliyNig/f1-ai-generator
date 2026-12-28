"""Read the subset of packed telemetry needed for offline qualifying analysis.

The tuples specify byte offset, little-endian scalar or record, and optional count.
Unselected fields (including names) remain opaque. Sizes are for version 1 packets.
See the source specifications linked in docs/TELEMETRY.md.
"""

from functools import lru_cache
import struct

import numpy as np


HEADER = struct.Struct("<HBBBBBQfIIBB")
FIELD_MAP_HASHES = frozenset(
    {
        "798878918053da8c2993363b620e36e1386366d9a441307f97b739477c620b63",
        "a6edc689be7a7c5f80db897fca1cb04fa367cf08d205a38b904906e5b7be7fd4",
        "4d851bad6d7bd4ae6f9e5e6db5559bb6f1588c807f8ca9432d42506ad04c6ec8",
        "dc912066385f063a91b8bef2454802af06f6f94a3cc30d486de9a10c5744de07",
    }
)
PACKETS = {
    0: 'PacketMotionData',
    1: 'PacketSessionData',
    2: 'PacketLapData',
    4: 'PacketParticipantsData',
    5: 'PacketCarSetupData',
    6: 'PacketCarTelemetryData',
    7: 'PacketCarStatusData',
    10: 'PacketCarDamageData',
}
_COMMON = {
    'CarSetupData': (
        50,
        {
            'frontWing': (0, 'B'),
            'controls': (1, 'B', 3),
            'alignment': (4, 'f', 4),
            'suspension': (20, 'B', 9),
            'pressure': (29, 'f', 4),
            'ballast': (45, 'B'),
            'fuel': (46, 'f'),
        },
    ),
    'PacketHeader': (
        29,
        {'sessionTime': (15, 'f'), 'frameIdentifier': (19, 'I'), 'overallFrameIdentifier': (23, 'I')},
    ),
    'MarshalZone': (5, {'zoneFlag': (4, 'b')}),
    'LapData': (
        57,
        {
            'lastLapTimeInMS': (0, 'I'),
            'currentLapTimeInMS': (4, 'I'),
            'lapDistance': (20, 'f'),
            'currentLapNum': (33, 'B'),
            'pitStatus': (34, 'B'),
            'currentLapInvalid': (37, 'B'),
            'penalties': (38, 'B'),
            'cornerCuttingWarnings': (40, 'B'),
            'driverStatus': (44, 'B'),
            'resultStatus': (45, 'B'),
            'pitLaneTimerActive': (46, 'B'),
        },
    ),
    'CarDamageData': (
        46,
        {
            'tyresWear': (0, 'f', 4),
            'tyresDamage': (16, 'B', 4),
            'frontLeftWingDamage': (28, 'B'),
            'frontRightWingDamage': (29, 'B'),
            'rearWingDamage': (30, 'B'),
            'floorDamage': (31, 'B'),
            'diffuserDamage': (32, 'B'),
            'sidepodDamage': (33, 'B'),
            'drsFault': (34, 'B'),
            'ersFault': (35, 'B'),
            'gearBoxDamage': (36, 'B'),
            'engineDamage': (37, 'B'),
            'engineBlown': (44, 'B'),
            'engineSeized': (45, 'B'),
        },
    ),
}
_LAYOUTS = {
    2025: {
        **_COMMON,
        **{
            'CarMotionData': (
                60,
                {'worldPositionX': (0, 'f'), 'worldPositionY': (4, 'f'), 'worldPositionZ': (8, 'f')},
            ),
            'PacketSessionData': (
                753,
                {
                    'header': (0, 'PacketHeader'),
                    'weather': (29, 'B'),
                    'trackTemperature': (30, 'b'),
                    'airTemperature': (31, 'b'),
                    'trackLength': (33, 'H'),
                    'sessionType': (35, 'B'),
                    'trackId': (36, 'b'),
                    'formula': (37, 'B'),
                    'sessionDuration': (40, 'H'),
                    'gamePaused': (43, 'B'),
                    'numMarshalZones': (47, 'B'),
                    'marshalZones': (48, 'MarshalZone', 21),
                    'safetyCarStatus': (153, 'B'),
                    'networkGame': (154, 'B'),
                    'aiDifficulty': (669, 'B'),
                    'gameMode': (694, 'B'),
                    'ruleSet': (695, 'B'),
                    'numRedFlagPeriods': (707, 'B'),
                    'equalCarPerformance': (708, 'B'),
                    'surfaceType': (711, 'B'),
                    'tyreTemperature': (714, 'B'),
                    'carDamage': (716, 'B'),
                    'collisions': (718, 'B'),
                    'cornerCuttingStringency': (722, 'B'),
                    'sector2LapDistanceStart': (745, 'f'),
                    'sector3LapDistanceStart': (749, 'f'),
                },
            ),
            'ParticipantData': (
                57,
                {'aiControlled': (0, 'B'), 'driverId': (1, 'B'), 'teamId': (3, 'B'), 'raceNumber': (5, 'B')},
            ),
            'CarTelemetryData': (60, {'speed': (0, 'H'), 'throttle': (2, 'f'), 'brake': (10, 'f')}),
            'CarStatusData': (
                55,
                {
                    'pitLimiterStatus': (4, 'B'),
                    'fuelInTank': (5, 'f'),
                    'actualTyreCompound': (25, 'B'),
                    'tyresAgeLaps': (27, 'B'),
                    'vehicleFIAFlags': (28, 'b'),
                    'networkPaused': (54, 'B'),
                },
            ),
            'PacketParticipantsData': (
                1284,
                {
                    'header': (0, 'PacketHeader'),
                    'numActiveCars': (29, 'B'),
                    'participants': (30, 'ParticipantData', 22),
                },
            ),
            'PacketMotionData': (1349, {'header': (0, 'PacketHeader'), 'carMotionData': (29, 'CarMotionData', 22)}),
            'PacketLapData': (1285, {'header': (0, 'PacketHeader'), 'lapData': (29, 'LapData', 22)}),
            'PacketCarSetupData': (1133, {'header': (0, 'PacketHeader'), 'carSetupData': (29, 'CarSetupData', 22)}),
            'PacketCarTelemetryData': (
                1352,
                {'header': (0, 'PacketHeader'), 'carTelemetryData': (29, 'CarTelemetryData', 22)},
            ),
            'PacketCarStatusData': (
                1239,
                {'header': (0, 'PacketHeader'), 'carStatusData': (29, 'CarStatusData', 22)},
            ),
            'PacketCarDamageData': (
                1041,
                {'header': (0, 'PacketHeader'), 'carDamageData': (29, 'CarDamageData', 22)},
            ),
        },
    },
    2026: {
        **_COMMON,
        **{
            'CarMotionData': (
                54,
                {'worldPositionX': (0, 'f'), 'worldPositionY': (4, 'f'), 'worldPositionZ': (8, 'f')},
            ),
            'PacketSessionData': (
                926,
                {
                    'header': (0, 'PacketHeader'),
                    'weather': (29, 'B'),
                    'trackTemperature': (30, 'b'),
                    'airTemperature': (31, 'b'),
                    'trackLength': (33, 'H'),
                    'sessionType': (35, 'B'),
                    'trackId': (36, 'b'),
                    'formula': (37, 'B'),
                    'sessionDuration': (40, 'H'),
                    'gamePaused': (43, 'B'),
                    'numMarshalZones': (47, 'B'),
                    'marshalZones': (48, 'MarshalZone', 21),
                    'safetyCarStatus': (153, 'B'),
                    'networkGame': (154, 'B'),
                    'aiDifficulty': (669, 'B'),
                    'gameMode': (694, 'B'),
                    'ruleSet': (695, 'B'),
                    'numRedFlagPeriods': (707, 'B'),
                    'equalCarPerformance': (708, 'B'),
                    'surfaceType': (711, 'B'),
                    'tyreTemperature': (714, 'B'),
                    'carDamage': (716, 'B'),
                    'collisions': (718, 'B'),
                    'cornerCuttingStringency': (722, 'B'),
                    'sector2LapDistanceStart': (745, 'f'),
                    'sector3LapDistanceStart': (749, 'f'),
                },
            ),
            'ParticipantData': (
                60,
                {'aiControlled': (0, 'B'), 'driverId': (1, 'H'), 'teamId': (5, 'H'), 'raceNumber': (8, 'B')},
            ),
            'CarTelemetryData': (59, {'speed': (0, 'H'), 'throttle': (2, 'f'), 'brake': (10, 'f')}),
            'CarStatusData': (
                59,
                {
                    'pitLimiterStatus': (4, 'B'),
                    'fuelInTank': (5, 'f'),
                    'actualTyreCompound': (25, 'B'),
                    'tyresAgeLaps': (27, 'B'),
                    'vehicleFIAFlags': (28, 'b'),
                    'networkPaused': (58, 'B'),
                },
            ),
            'PacketParticipantsData': (
                1470,
                {
                    'header': (0, 'PacketHeader'),
                    'numActiveCars': (29, 'B'),
                    'participants': (30, 'ParticipantData', 24),
                },
            ),
            'PacketMotionData': (1325, {'header': (0, 'PacketHeader'), 'carMotionData': (29, 'CarMotionData', 24)}),
            'PacketLapData': (1399, {'header': (0, 'PacketHeader'), 'lapData': (29, 'LapData', 24)}),
            'PacketCarSetupData': (1233, {'header': (0, 'PacketHeader'), 'carSetupData': (29, 'CarSetupData', 24)}),
            'PacketCarTelemetryData': (
                1448,
                {'header': (0, 'PacketHeader'), 'carTelemetryData': (29, 'CarTelemetryData', 24)},
            ),
            'PacketCarStatusData': (
                1445,
                {'header': (0, 'PacketHeader'), 'carStatusData': (29, 'CarStatusData', 24)},
            ),
            'PacketCarDamageData': (
                1133,
                {'header': (0, 'PacketHeader'), 'carDamageData': (29, 'CarDamageData', 24)},
            ),
        },
    },
}


@lru_cache(maxsize=48)
def dtype(year, name):
    """Use strides of the complete record, including omitted fields."""
    size, fields = _LAYOUTS[year][name]
    # NumPy copies structured arrays field by field. Anonymous padding can
    # disappear on copy, including the format, version and UID in a header.
    # Preserve unselected regions as opaque bytes without interpreting them.
    layout = []
    cursor = 0
    for key, (offset, tag, *count) in sorted(fields.items(), key=lambda item: item[1][0]):
        if offset < cursor:
            raise ValueError(f"Overlapping fields in {name}")
        if offset > cursor:
            layout.append((f"_opaque_{cursor}", f"V{offset - cursor}"))
        value = dtype(year, tag) if tag in _LAYOUTS[year] else np.dtype("<" + tag)
        if count:
            value = np.dtype((value, (count[0],)))
        layout.append((key, value))
        cursor = offset + value.itemsize
    if cursor > size:
        raise ValueError(f"Unexpected size of {name}")
    if cursor < size:
        layout.append((f"_opaque_{cursor}", f"V{size - cursor}"))
    return np.dtype(layout, align=False)


def supported(year):
    return year in _LAYOUTS


def layout_matches(value):
    return isinstance(value, str) and value in FIELD_MAP_HASHES
