"""Short bilingual summaries of measured pit and driver-aid reports."""

from .home_view import pit_summary


def pit_causes(row, tr):
    """Labels for the same range in the map, the checks and the guided report."""
    causes = row.get("causes", {})
    labels = []
    if causes.get("wall"):
        labels.append(tr("ограждение", "barrier"))
    if causes.get("floor"):
        labels.append(tr("опора под кузовом", "floor support"))
    if causes.get("unresolved"):
        labels.append(tr("не найдено покрытие под шиной", "missing tyre surface"))
    if causes.get("wheel", 0) > causes.get("unresolved", 0):
        labels.append(tr("опора колёс", "tyre support"))
    if row.get("physical") and not labels:
        labels.append(tr("кузов или колёса", "body or tyres"))
    if row.get("trackspace"):
        labels.append(tr("габариты за границей трассы", "footprint outside track"))
    if row.get("pit_centre"):
        labels.append(tr("центр машины вне пит-лейна", "centre outside pit lane"))
    return ", ".join(labels)


def pit_rows(data, tr):
    pit = data.get("pit_clearance", {})
    correction = data.get("pit_correction", {})
    if not pit:
        return
    yield "title", tr("Пит-лейн", "Pit lane")
    if pit.get("status") not in ("Passed", "Rejected"):
        yield "warning", tr("Статическая проверка недоступна. Для неё нужны объёмы TS, данные покрытия и модуль Embree.",
                            "Static clearance is unavailable. It requires TS volumes, terrain and the Embree module.")
        return
    tag = "warning" if pit["status"] == "Rejected" else "normal"
    summary = pit_summary(data, tr)
    axis = pit["axis"]
    before = correction.get("baseline", {})
    prior = before.get("axis", {})
    now = f"{axis['axis_faults']['count']} / {axis['samples']}"
    if prior:
        old = f"{prior['axis_faults']['count']} / {prior['samples']}"
        yield tag, summary
        yield "muted", tr(f"Точки с замечаниями / все замеры    {old}  →  {now}.",
                          f"Failing samples / all samples    {old}  →  {now}.")
    else:
        yield tag, tr(f"Точек с замечаниями    {now}. Подбор линии выключен.",
                      f"Failing samples    {now}. Pit fitting is off.")
    if correction.get("accepted"):
        proof = correction["proof"]
        count = len(proof["gates"])
        shift = f"{proof['max_shift_m']:.2f}"
        yield "normal", tr(
            f"Смещено ворот пит-лейна — {count}. Максимальный сдвиг {shift.replace('.', ',')} м. "
            "Положение границ на плане сохранено. Изменённые участки проверены повторно.",
            f"Adjusted {count} pit gates by up to {shift} m. Ground-plane boundaries stayed in place. "
            "All changed sections passed a second check.")
    elif correction.get("status") == "Unchanged":
        yield tag, tr("Допустимый сдвиг подтвердить не удалось. Генератор оставил линию на месте.",
                      "No shift passed all required checks. The pit line was retained.")
    radius = pit["curvature"]
    required = f"{radius['required_radius_m']:.2f}"
    actual = radius.get("minimum_radius_m")
    previous = before.get("curvature", {}).get("minimum_radius_m")
    if actual is not None:
        value = f"{actual:.2f}"
        if previous is not None and f"{previous:.2f}" != value:
            value = f"{previous:.2f} → {value}"
        yield "normal" if pit["checks"]["steering"] else "warning", tr(
            f"Минимальный радиус линии {value.replace('.', ',')} м. Для поворота с запасом нужно от {required.replace('.', ',')} м.",
            f"Tightest radius {value} m. The steering model with its reserve requires at least {required} m.")
    locations = pit.get("locations", {})
    if (station := locations.get("tightest", {}).get("at_m")) is not None:
        yield "warning", tr(f"Самый резкий поворот примерно в {station:.0f} м от начала пит-лейна.",
                            f"The tightest point is about {station:.0f} m from the start of the pit lane.")
    if pit["status"] == "Rejected":
        body = axis["body"]
        counts = [
            (body.get("wall_bad"), tr("До стены или ограждения не хватает места", "Wall or barrier clearance")),
            (body.get("floor_bad"), tr("Недостаточная опора под машиной", "Insufficient floor support")),
            (body.get("wheel_bad"), tr("Колёса не полностью опираются на покрытие", "Insufficient tyre support")),
            (axis.get("trackspace_bad"), tr("Габариты выходят за разрешённую область", "Footprint outside TrackSpace")),
            (axis.get("pit_centre_bad"), tr("Центр машины выходит за область пит-лейна", "Car centre outside pit volume")),
        ]
        for count, label in counts:
            if count:
                yield "warning", f"•  {label}   ·   {count}"
        if locations.get("sections"):
            yield "normal", tr("Участки с замечаниями. Расстояния примерные, от начала пит-лейна.",
                               "Affected sections. Distances are approximate, from pit entry.")
            for row in locations["sections"][:32]:
                if "start_m" in row:
                    lo, hi = round(row["start_m"]), round(row["end_m"])
                    location = (f"{lo}–{hi}" if lo != hi else str(lo)) + tr(" м", " m")
                else:
                    lo, hi = row["segments"]
                    location = tr("Сегменты ", "Segments ") + f"{lo}–{hi}"
                yield "normal", f"{location}   ·   " + pit_causes(row, tr)
        yield "normal", tr(
            "Откройте «Инструменты» → «Трасса» и нажмите «К замечанию», чтобы приблизить проблемные места. "
            "Проверьте границы, покрытие и ограждения в редакторе. Генератор не переносит стены и боксы.",
            "Open Advanced tools → Track and choose Next issue to zoom in. Check lane limits, surface and barriers "
            "in the editor. The generator leaves walls and pit boxes in place.")
    tier = pit.get("settings", {}).get("tier", {})
    margin = f"{tier.get('total_lateral_m', 0.)*100:.0f}"
    yaw = f"{tier.get('total_yaw_deg', 0.):g}"
    yield "muted", tr(
        f"Статическая проверка моделирует боковое смещение до {margin} см и поворот машины до {yaw}°. "
        "Одна точка может нарушать несколько условий. Число столкновений в игре неизвестно.",
        f"The static check models up to {margin} cm of lateral drift and {yaw}° of yaw. A sample may fail "
        "several checks. In-game collisions have not been measured.")


def guidance_rows(data, tr):
    note = data.get("guidance")
    yield "title", tr("Линия-помощник и передачи", "Racing aid and gear prompts")
    if not note:
        yield "normal", tr("Сохранена авторская разметка DRL и подсказок передач.",
                           "Authored DRL and gear markup was kept.")
        return
    old, new = note["before"], note["after"]
    zones = f"{old['main_drl']} → {new['main_drl']}"
    prompts = f"{old['gear']} → {new['gear']}"
    yield "normal", tr(
        f"Режим «Только повороты». Участков DRL на круге    {zones}. Подсказок передачи    {prompts}. "
        "Соседние повороты могут делить один участок показа.",
        f"Corners only. Main DRL intervals    {zones}. Gear prompts    {prompts}. Nearby turns can share a display interval.")
    yield "normal", tr("На пит-лейне сохранён авторский участок показа линии.",
                        "The original pit DRL interval was retained.") if note["pit_preserved"] else tr(
        "Для пит-лейна создан отдельный участок DRL.", "Added a separate DRL interval on the pit lane.")
    auto, forced = new["automatic"], new["forced"]
    yield "normal", tr(
        f"Передачу выбирает игра в {auto} случаях. Сохранено явных указаний автора — {forced}. "
        "Подсказки привязаны к итоговым поворотам, торможению и профилям скорости на сухой трассе.",
        f"Game-selected gears    {auto}. Preserved forced gears    {forced}. "
        "Prompts use final turns, braking references and dry speed profiles.")
    if not note["layer"]["present"]:
        yield "warning", tr("Не удалось подтвердить подключение слоя DRL. Отображение линии в игре под вопросом.",
                            "Could not confirm the DRL layer. In-game display remains uncertain.")
