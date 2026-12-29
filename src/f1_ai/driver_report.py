"""Short bilingual summaries of measured pit and driver-aid reports."""


def pit_breakdown(pit, tr):
    """Explain disjoint sample counts and keep the steering test separate."""
    detail = pit.get("diagnosis")
    if not detail:
        return ""
    n, m, d = (detail[k] for k in ("on_line", "reserve_only", "tracking_only"))
    cm = round(100 * pit["settings"]["body_reserve_m"])
    return tr(f"На линии — {n}. Только с запасом {cm} см — {m}. Только при отклонении — {d}.",
              f"On line   {n}    ·    {cm} cm reserve only   {m}    ·    Drift or yaw only   {d}")


def pit_projection(pit, tr):
    n = pit.get("diagnosis", {}).get("on_line_causes", {}).get("projection_only", 0)
    if not n:
        return ""
    return tr(f"Точек с замечанием только к полной проекции шин — {n}. Под центрами всех колёс "
              "найдено твёрдое покрытие. Проверьте края, стыки и перепады высот.",
              f"At {n} on-line samples only the full tyre projection raised a concern. "
              "All wheel centres had hard support. Check edges, seams and height changes.")


def pit_radius(pit, tr):
    steering = pit.get("diagnosis", {}).get("steering")
    if steering not in ("model", "reserve"):
        return ""
    radius = pit["curvature"]
    values = [f"{radius[k]:.2f}" for k in ("minimum_radius_m", "authored_radius_m", "required_radius_m")]
    a, b, c = values
    en = f"Turn radius {a} m. Model minimum {b} m, planning target {c} m."
    a, b, c = (v.replace(".", ",") for v in values)
    ru = f"Радиус {a} м. Минимум по модели {b} м, с запасом {c} м."
    if steering == "reserve":
        return tr(ru + " Не хватает только запаса.", en + " Only the margin is missing.")
    return tr(ru + " Ниже минимума модели.", en + " Below the model minimum.")


def pit_summary(data, tr):
    pit = data.get("pit_clearance", {})
    info = data.get("pit_correction", {})
    if pit.get("status") == "Passed":
        if info.get("accepted"):
            count = info["baseline"]["axis"]["axis_faults"]["count"]
            if count:
                return tr(f"Проблемных точек осталось 0 из {count}", f"All {count} failing samples cleared")
            return tr("Исправлена кривизна линии", "Steering check passed after correction")
        return tr("Проверка пройдена", "Clearance passed")
    if pit.get("status") != "Rejected":
        return tr("Недостаточно данных для проверки", "Insufficient clearance data")
    count = pit["axis"]["axis_faults"]["count"]
    d = pit.get("diagnosis", {})
    if d.get("priority") == "margin":
        return tr("Замечания только к запасу", "Planning margins only")
    if d.get("priority") == "review":
        if d["steering"] == "model":
            return tr("Проверьте радиус поворота", "Check the turn radius")
        return tr(f"Пит-лейн. Точек на проверку — {d['on_line']}", f"Pit line samples to review   {d['on_line']}")
    if info.get("accepted"):
        old = info["baseline"]["axis"]["axis_faults"]["count"]
        if old > count:
            return tr(f"Проблемных точек осталось {count} из {old}", f"{count} of {old} failing samples remain")
        return tr("Линия исправлена частично", "Part of the lane was corrected")
    if not count:
        return tr("Слишком резкий поворот", "Turn too tight")
    return tr(f"Проблемных точек — {count}", f"{count} failing samples")


def map_summary(data, words):
    """Show absolute counts and steering separately, even on a refused export."""
    tr = words.choose
    pit = data.get("pit_clearance", {})
    correction = data.get("pit_correction", {})
    d = pit.get("diagnosis", {})
    count = pit.get("axis", {}).get("axis_faults", {}).get("count")
    prior = correction.get("baseline", {}).get("axis", {}).get("axis_faults", {}).get("count")
    if d:
        count = d["on_line"]
        prior = correction.get("baseline", {}).get("diagnosis", {}).get("on_line")
    samples = "—" if count is None else str(count)
    if prior is not None and prior != count:
        samples = f"{prior} → {count}"
    checks = pit.get("checks", {})
    radius = pit.get("curvature", {}).get("minimum_radius_m")
    value = words.number(f"{radius:.2f}") + words.choose(" м", " m") if radius is not None else "—"
    aid = data.get("guidance", {}).get("after", {})
    return (
        (tr("На линии", "On-line findings") if d else tr("Проблемные точки", "Failing pit samples"),
         samples, count == 0 if d else checks.get("axis")),
        (tr("Мин. радиус", "Min. pit radius"), value, checks.get("steering")),
        (tr("Участки DRL", "DRL sections"), str(aid.get("main_drl", "—")), None),
        (tr("Подсказки передач", "Gear prompts"), str(aid.get("gear", "—")), None),
    )


def pit_location(row, tr):
    """Use one rounded distance for an isolated sample, including the entry."""
    if "at_m" in row:
        return str(round(row["at_m"])) + tr(" м", " m")
    if "start_m" in row:
        a, b = round(row["start_m"]), round(row["end_m"])
        return (str(a) if a == b else f"{a}–{b}") + tr(" м", " m")
    a, b = row["segments"]
    return tr(f"Сегмент {a}", f"Segment {a}") if a == b else tr(f"Сегменты {a}–{b}", f"Segments {a}–{b}")


def _centred_causes(row, tr):
    """The first strict failure may hide a different finding under a centred wheel."""
    line = row["on_line_causes"]
    split = row["breakdown"]
    labels = [tr(f"на линии — {split['on_line']}", f"on line {split['on_line']}")]
    for key, ru, en in (("wall", "пересечение габаритов с препятствием", "body box overlaps obstacle"),
                        ("floor", "опора под кузовом", "floor support"),
                        ("wheel", "проекция шин", "tyre projection"),
                        ("trackspace", "габариты за границей трассы", "footprint outside track"),
                        ("pit_centre", "центр вне пит-лейна", "centre outside pit lane")):
        if n := line.get(key):
            labels.append(f"{tr(ru, en)} ×{n}")
    extra = split["reserve_only"] + split["tracking_only"]
    if extra:
        labels.append(tr(f"только запас или отклонение — {extra}", f"margin or offset only {extra}"))
    if row.get("causes", {}).get("wall") and not line.get("wall"):
        labels.append(tr("у препятствия не хватает только запаса", "obstacle only within the safety margin"))
    return ", ".join(labels)


def pit_causes(row, tr):
    """Labels for the same range in the map, the checks and the guided report."""
    if row.get("on_line_causes") and row["breakdown"]["on_line"]:
        return _centred_causes(row, tr)
    causes = row.get("causes", {})
    labels = []
    split = row.get("breakdown", {})
    if split:
        if split["on_line"]:
            n = split["on_line"]
            labels.append(tr(f"на линии — {n}", f"on line {n}"))
            if split["reserve_only"] or split["tracking_only"]:
                extra = split["reserve_only"] + split["tracking_only"]
                labels.append(tr(f"только запас — {extra}", f"margin only {extra}"))
        elif split["reserve_only"]:
            if split["tracking_only"]:
                labels.append(tr("только с запасом или отклонением", "margin or offset only"))
            else:
                labels.append(tr("только с запасом", "clearance margin only"))
        else:
            labels.append(tr("только при отклонении", "drift or yaw only"))
    if causes.get("wall"):
        labels.append(tr("мало места у ограждения", "insufficient barrier clearance"))
    if causes.get("floor"):
        labels.append(tr("нет опоры под днищем", "insufficient floor support"))
    if causes.get("unresolved"):
        labels.append(tr("не подтверждено покрытие под шиной", "tyre surface unconfirmed"))
    if causes.get("wheel", 0) > causes.get("unresolved", 0):
        labels.append(tr("недостаточная опора колёс", "insufficient tyre support"))
    if row.get("physical") and not any(causes.values()):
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
    if pit.get("diagnosis"):
        yield "normal", pit_breakdown(pit, tr)
        if projection := pit_projection(pit, tr):
            yield "normal", projection
        yield "muted", tr(
            "На линии проверяются габариты без добавочного запаса, полные проекции шин и объёмы трассы. "
            "Дополнительные проверки учитывают запас и возможные отклонения машины.",
            "The on-line check uses the unpadded body, full tyre projections and track volumes. "
            "Additional checks allow for a safety margin and vehicle movement.")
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
    if note := pit_radius(pit, tr):
        yield "warning", note
    elif actual is not None:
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
        yield "muted", tr("Во всех положениях, с запасом. Для кузова и шин указана первая причина в каждой точке.",
                          "All poses with the reserve. Body and tyre counts use the first failing check per sample.")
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
                yield "normal", pit_location(row, tr) + "   ·   " + pit_causes(row, tr)
        yield "normal", tr(
            "Откройте «Инструменты» и выберите участок в списке «Пит-лейн», чтобы увидеть его на карте. "
            "Проверьте границы, покрытие и ограждения в редакторе. Генератор не переносит стены и боксы.",
            "Open Advanced tools and choose a section under Pit lane to zoom in. Check lane limits, surface and barriers "
            "in the editor. The generator leaves walls and pit boxes in place.")
    if pit.get("centred_banked_grids", 0):
        yield "muted", tr(
            "Поперечный уклон под шинами подтверждён замерами под кузовом. "
            "Резкие перепады высот проверены отдельно.",
            "Floor measurements confirmed the banking under the tyres. Sharp height changes were checked separately.")
    if pit.get("centred_paving_samples", 0):
        yield "muted", tr(
            "При проверке шин на линии учтены участки твёрдой обочины, соединённые с дорогой. "
            "Проверки ступенек и препятствий сохранены.",
            "Tyre checks on the line include paved runoff connected to the road. "
            "Steps and raised obstacles are still checked.")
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
        f"Автоматический выбор передачи — {auto}. Сохранено указаний автора — {forced}. "
        "Подсказки привязаны к итоговым поворотам, торможению и профилям скорости на сухой трассе.",
        f"Game-selected gears    {auto}. Preserved forced gears    {forced}. "
        "Prompts use final turns, braking references and dry speed profiles.")
    if not note["layer"]["present"]:
        yield "warning", tr("Не удалось подтвердить подключение слоя DRL. Отображение линии в игре под вопросом.",
                            "Could not confirm the DRL layer. In-game display remains uncertain.")
