"""Readable rows for the Checks tab. Keep the report and status codes unchanged."""

import re

from . import review
from .driver_report import pit_causes


def _pit_checks(pit, t):
    if not t.ru:
        yield from review._pit_rows(pit)
        return
    if pit["status"] == "Inconclusive":
        yield "Review", "Проверка пит-лейна", t.notice(pit["reason"])
        return
    axis = pit["axis"]
    body = axis["body"]
    options = pit["settings"]
    tier = options["tier"]
    faults = axis["axis_faults"]
    yield (pit["status"], "Проверка пит-лейна",
           f"Замечания в {faults['count']} из {axis['samples']} точек. Внутри пит-лейна — {faults['central']}.")
    yield ("Info", "Условия", t.number(
        f"Машин — {pit['vehicles']}. Рулевое управление — {t(options['steering']).lower()}. "
        f"Обочина — {t(options['shoulder']).lower()}. Запас ±{tier['total_lateral_m']:.2f} м и ±{tier['total_yaw_deg']:.0f}°."
    ))
    for title, count in (("Стены", body["wall_bad"]), ("Днище", body["floor_bad"]),
                         ("Опора колёс", body["wheel_bad"]), ("Границы движения", axis["trackspace_bad"]),
                         ("Центр машины", axis["pit_centre_bad"])):
        yield "Rejected" if count else "Passed", title, f"Точек с замечаниями — {count}"
    radius = pit["curvature"]
    actual = radius["minimum_radius_m"]
    value = f"{actual:.3f} м" if actual is not None else "Прямая"
    yield ("Passed" if pit["checks"]["steering"] else "Rejected", "Радиус поворота",
           t.number(f"{value}   /   Минимум по модели {radius['required_radius_m']:.3f} м"))
    for name in ("wheel", "body"):
        count = axis["zero_pose"][name]["central"]
        label = "Колёса" if name == "wheel" else "Кузов"
        yield ("Rejected" if count else "Passed", label,
               f"Нарушений внутри пит-лейна без смещения и поворота машины — {count}")
    if previous := pit.get("junction_comparison"):
        yield ("Info", "Стыки",
               f"Точек с замечаниями до и после переноса    {previous['original_bad']} → {faults['count']}")
    if not pit.get("locations", {}).get("sections"):
        for start, end in faults["groups"]:
            yield "Review", "Пит-лейн", str(start) if start == end else f"Сегменты {start}–{end}"


def _specific(data, t):
    pit = data.get("pit_clearance", {})
    correction = data.get("pit_correction", {})
    if correction:
        old = correction["baseline"]["axis"]["axis_faults"]["count"]
        now = pit["axis"]["axis_faults"]["count"]
        moved = len(correction.get("proof", {}).get("gates", []))
        note = t.choose(f"Смещено ворот — {moved}. Проблемных точек    {old} → {now}",
                        f"Moved {moved} gates. Failing samples    {old} → {now}")
        yield ("Passed" if pit["status"] == "Passed" else "Review", t("Pit adjustment"), note)
    if pit:
        yield from _pit_checks(pit, t)
        for part in pit.get("locations", {}).get("sections", ()):
            if "start_m" in part:
                start, end = round(part["start_m"]), round(part["end_m"])
                x = t.choose(f"Примерно {start}–{end} м от начала пит-лейна",
                             f"About {start}–{end} m from pit entry")
            else:
                lo, hi = part["segments"]
                x = t.choose(f"Сегменты {lo}–{hi}", f"Segments {lo}–{hi}")
            label = pit_causes(part, t.choose)
            if label:
                x += "   ·   " + label
            yield "Review", t("Pit segment"), x + t.choose(f". Точек — {part['count']}", f". Samples   {part['count']}")
    if aid := data.get("guidance"):
        drl, gear = aid["after"]["main_drl"], aid["after"]["gear"]
        verified = aid["archive_readback"] and aid["layer"]["present"]
        yield ("Passed" if verified else "Review", t("Driver aids"),
               t.choose(f"Участков DRL на круге — {drl}. Подсказок передачи — {gear}.",
                        f"Main DRL intervals   {drl}. Gear prompts   {gear}."))
        for row in aid["gears"]:
            gear = row["gear"] or t("Automatic")
            speed, modifier = row["apex_kph"], row["modifier"]
            meters = round(row["apex_m"])
            yield ("Info", t("Gear prompts"), t.number(t.choose(
                f"{meters} м   /   Передача — {gear}   /   {speed:.0f} км/ч   /   Радиус ×{modifier}",
                f"{meters} m   /   Gear   {gear}   /   {speed:.0f} km/h   /   Radius ×{modifier}")))


def _description(section, detail, t):
    if section == "Notice":
        return t.notice(detail)
    if section == "Capabilities":
        return t.capabilities(detail)
    if section == "Vehicle classes":
        return t(detail).upper().replace("_", " ")
    if section == "Game":
        return detail.replace("adapter ", "адаптер ").replace("f1_25 ", "F1 25  ")
    if section in ("Resources", "SHA-256", "Resource"):
        return detail
    if t(detail) != detail:
        return t(detail)
    if t.quantity(detail) != detail:
        return t.quantity(detail)
    match = re.fullmatch(r"(\d+) changed resources, (\d+) untouched fragments", detail)
    if match:
        return f"Изменено ресурсов — {match[1]}. Сохранено без изменений фрагментов — {match[2]}."
    terms = (
        ("Absolute speed error", "Абсолютная ошибка скорости"), ("Excess force", "Избыток силы"),
        ("Time difference", "Разница во времени"), ("Independent speed error", "Ошибка скорости"),
        ("Independent physical check differs by", "Независимая проверка расходится на"),
        ("Demand exceeds available lateral force by up to", "Превышение боковой силы до"),
        ("stations", "точек"), ("residual", "невязка"), ("iterations", "итераций"),
        ("sessions", "сессий"), ("laps", "кругов"), ("bins", "участков"),
        ("Diagnostic only, never applied", "Только для диагностики, поправка не применена"),
        ("missing 3D surface observations. Separate partial panel.", "пробелов в 3D-покрытии. Учтены отдельно."),
        ("pit samples", "точек пит-лейна"), ("Compared shared prefix.", "Сравнены совпадающие участки."),
        ("original table", "исходная таблица"), ("intervals above the assumed cap", "интервалов выше заданного лимита"),
        ("partial zone", "часть зоны"), ("slicks MAE", "Слики MAE"), ("wets MAE", "Дождевые MAE"),
        (" m/s", " м/с"), (" km/h", " км/ч"), (" m vs ", " м и "), (" to ", " → "),
    )
    text = detail
    for old, new in terms:
        text = text.replace(old, new)
    text = re.sub(r"(?<=\d) ([sNm])\b", lambda m: " " + t(m[1]), text)
    return t.number(text) if text != detail else t.detail(detail)


def translated_rows(data, words):
    yield from _specific(data, words)
    # The structured pit fields above carry their own coordinates and units.
    base = {k: v for k, v in data.items() if k != "pit_clearance"}
    for status, section, desc in review.review_rows(base):
        if not words.ru:
            yield status, section, desc
        else:
            title = words(section).replace("Validation ", "Проверка ")
            yield status, title, _description(section, str(desc), words)
