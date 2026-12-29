"""Structured local run summaries for creators. Keep private details out of diagnostics."""

from .files import new_file
from .driver_report import pit_breakdown, pit_causes, pit_location, pit_projection, pit_radius
from .ui_text import Words


# Internal identifiers are independent of the display language. The numbers match
# the guided screen. Other operations need not visit all five steps.
STAGES = {
    "setup": (0, "Inputs and options", "Входные данные"),
    "game": (0, "Game installation", "Установка игры"),
    "paths": (0, "Output location", "Папка сохранения"),
    "package": (0, "Track package", "Архив трассы"),
    "layout": (0, "Routes and markers", "Маршруты и маркеры"),
    "ocp": (1, "Racing line (OCP)", "Траектория (OCP)"),
    "transfer": (1, "Racing line transfer", "Перенос траектории"),
    "surface": (2, "Track surface and grids", "Покрытие и сетки"),
    "pit": (2, "Pit clearance", "Габариты пит-лейна"),
    "pit_fit": (2, "Pit line adjustment", "Коррекция пит-лейна"),
    "controls": (3, "Vehicle controllers", "Контроллеры машин"),
    "ers": (3, "Energy settings", "Настройки ERS"),
    "fleet": (3, "Vehicle data", "Данные машин"),
    "brakes": (3, "Braking", "Торможение"),
    "vp": (3, "Speed profiles (VP)", "Профили скорости (VP)"),
    "strategy": (3, "Fuel, tyres and ERS", "Топливо, шины и ERS"),
    "corners": (3, "Braking zone coverage", "Покрытие зон торможения"),
    "guidance": (4, "DRL and gear hints", "DRL и подсказки передач"),
    "resources": (5, "Final resource checks", "Итоговая проверка ресурсов"),
    "write": (5, "Write output", "Запись результата"),
    "verify": (5, "Verify output", "Проверка результата"),
    "publish": (5, "Publish checked files", "Сохранение проверенных файлов"),
    "report": (0, "Save report", "Сохранение отчёта"),
    "analysis": (0, "Analysis", "Анализ"),
    "worker": (0, "Calculation process", "Процесс расчёта"),
}

# Existing progress callbacks still receive their original three arguments.
LABELS = {
    "Checking package contents": "package",
    "Reading package and vehicle data": "package",
    "Reading vehicle data": "fleet",
    "Checking game and native routes": "game",
    "Reading collision, vehicle data and aero zones": "surface",
    "Solving the measured trajectory": "ocp",
    "Reviewing track limits and lap estimates": "transfer",
    "Preparing measured OCP": "ocp",
    "Optimizing racing line and transferring gates": "ocp",
    "Verifying transferred line": "transfer",
    "Building grids from the verified line": "surface",
    "Reading PIT volumes, collision and VTF witnesses": "pit",
    "Body and wheel support": "pit",
    "Checking TS bands and the zero-offset pose": "pit",
    "Comparing the original PIT junctions": "pit",
    "PIT clearance checked": "pit",
    "Checking PIT correction": "pit_fit",
    "Searching PIT cross sections": "pit_fit",
    "Verifying PIT on the complete native axis": "pit_fit",
    "Checking the source archive and controller matrix": "controls",
    "Preparing controllers and energy settings": "ers",
    "Checking the original pit approach": "corners",
    "Rechecking braking zones and recalculating the fleet": "corners",
    "Updating DRL and suggested gears": "guidance",
    "Writing verified changes": "write",
    "Checking output and original": "verify",
    "Publishing verified fragments": "publish",
    "Publishing verified package": "publish",
}

DEFAULTS = {
    "detect": "game", "discover": "game", "inspect": "package", "validate": "package",
    "optimize": "ocp", "trajectory": "ocp", "pit-audit": "pit", "apply": "package",
    "export": "package", "generate": "package", "strategy": "package", "profiles": "package",
}

LEVELS = {"critical": ("Critical", "Критические"), "warning": ("Warnings", "Предупреждения"),
          "info": ("Information", "Информация")}

OUTPUT = {
    "none": ("No track ZIP requested", "Сохранение ZIP трассы не запрашивалось"),
    "blocked": ("No new track ZIP saved", "Новый ZIP трассы не сохранён"),
    "check": ("Check the output folder before retrying", "Перед повтором проверьте папку сохранения"),
    "verified": ("New ZIP saved and verified offline", "Новый ZIP сохранён и проверен без запуска игры"),
    "memory": ("Verified in memory only", "Проверено только в памяти"),
    "pending": ("Calculation in progress", "Идёт расчёт"),
}

# Only these codes and stage identifiers can appear in the redacted summary.
ACTIONS = {
    "INPUT": ("Check the required fields and the selected files.", "Проверьте обязательные поля и выбранные файлы."),
    "GAME": ("Select a supported installation containing the executable and vehicle files.",
             "Выберите поддерживаемую установку с исполняемым файлом и данными машин."),
    "PACKAGE": ("Open one Swofty track ZIP. Check manifest.json, swofty.json and the declared ERP.",
                "Откройте ZIP одной трассы Swofty. Проверьте manifest.json, swofty.json и указанный ERP."),
    "FILE_MISSING": ("Locate the missing file and check the selected folder.", "Найдите отсутствующий файл и проверьте выбранную папку."),
    "MISSING": ("Restore the listed resources in the track ERP and validate the package again.",
                "Восстановите перечисленные ресурсы в ERP трассы и повторите проверку."),
    "SOURCE_CHANGED": ("Reopen the original ZIP and check the map before running again.",
                       "Заново откройте исходный ZIP и проверьте карту перед расчётом."),
    "PATH": ("Choose an unused filename in a writable folder outside the game.",
             "Выберите новое имя в доступной для записи папке вне игры."),
    "SPACE": ("Free space on the output and temporary drives or choose another output folder.",
              "Освободите место для результата и временных файлов или выберите другую папку."),
    "ACCESS": ("Check permissions and close programs using the file.",
               "Проверьте права доступа и закройте программы, занявшие файл."),
    "ROUTES": ("Check main and pit connections, speed limit markers and route channels.",
               "Проверьте стыки основного маршрута и пит-лейна, маркеры лимитера и каналы."),
    "SOLVER": ("Use the complete Windows folder with CasADi and IPOPT.",
               "Используйте полную папку программы с CasADi и IPOPT."),
    "LINE": ("Review the line in Advanced tools. Check limits, gate normals and surface contact.",
             "Проверьте исходные границы, нормали ворот и контакт с покрытием в «Инструментах»."),
    "SURFACE": ("Check the TRN surface and route alignment in the indicated section.",
                "Проверьте покрытие TRN и положение маршрута на указанном участке."),
    "PIT_CLEARANCE": ("Inspect the marked sections in Pit clearance. Check tyre support, wall gaps and turn radius.",
                      "Откройте проверку пит-лейна. Проверьте опору шин, зазоры у стен и радиус поворотов."),
    "PIT_MARGIN": ("Review the planning margin on the map. Strict clearance still requires it.",
                   "Проверьте запас на карте. В строгом режиме он обязателен."),
    "PIT_UNCHECKED": ("Check that TS volumes and the Embree runtime are available, then run Pit clearance.",
                      "Проверьте наличие объёмов TS и модуля Embree, затем запустите проверку пит-лейна."),
    "PIT_BLOCKED": ("Resolve the pit findings before saving with strict clearance enabled.",
                    "Исправьте замечания к пит-лейну перед сохранением в строгом режиме."),
    "VEHICLE": ("Check the selected car, class, handling data and matching controllers.",
                "Проверьте машину, класс, физику и соответствующие контроллеры."),
    "BRAKES": ("Check corner bounds, brake marker IDs and dry and wet brake tables.",
               "Проверьте границы поворотов, номера маркеров и таблицы сухого и дождевого торможения."),
    "VP": ("Check VP row widths, the main and pit_1 sampling grids and the pit speed limit.",
           "Проверьте длину строк VP, сетки main и pit_1 и ограничение скорости на пит-лейне."),
    "STRATEGY": ("Check fuel, tyre and ERS data against the track length and race settings.",
                 "Сверьте топливо, шины и ERS с длиной трассы и настройками гонки."),
    "TYRE_SCALE": ("Review the donor wear scale and pit spline settings for this race distance.",
                   "Сверьте масштаб износа шин и настройки пит-лейна донора с дистанцией гонки."),
    "GUIDANCE": ("Check DRL and suggested_gear against the final corners. Settings can retain the original hints.",
                 "Сверьте DRL и suggested_gear с поворотами. В параметрах можно оставить авторские подсказки."),
    "VERIFY": ("Check the named resources and the original ZIP before retrying. Do not install an unverified copy.",
               "Проверьте указанные ресурсы и исходный ZIP. Не устанавливайте непроверенную копию."),
    "REPORT": ("Check the report location. A track ZIP may already exist.",
               "Проверьте папку отчёта. ZIP трассы уже мог сохраниться."),
    "WORKER": ("Check the last recorded stage, available memory and free space. Save the diagnostic ZIP.",
               "Проверьте последний этап, доступную память и место на диске. Сохраните ZIP диагностики."),
    "CHECK": ("Review the failed checks and their input data.", "Проверьте исходные данные для указанных проверок."),
    "SAFETY_CAR": ("Check the safety car's braking points and pit entry in a private test.",
                   "Проверьте торможение и въезд машины безопасности на пит-лейн."),
    "SOURCE_LIMIT": ("Check the original pit limit for each class without a matching model.",
                     "Проверьте исходный лимит пит-лейна для классов без соответствующей модели."),
    "CONTROLLER_SOURCE": ("Keep the copy with local game data private.",
                          "Не распространяйте копию с локальными данными игры."),
    "CROWD": ("Check spectator placement on this track.", "Проверьте расстановку зрителей на трассе."),
    "SOURCE_MODULES": ("Only install a track if you trust its original modules.",
                       "Устанавливайте трассу, только если доверяете её исходным модулям."),
    "NOTICE": ("", ""),
    "CANCELLED": ("", ""),
}

CODES = {
    "setup": "INPUT", "paths": "PATH", "package": "PACKAGE", "game": "GAME",
    "layout": "ROUTES", "surface": "SURFACE", "ocp": "LINE", "transfer": "LINE",
    "pit": "PIT_CLEARANCE", "pit_fit": "PIT_CLEARANCE", "controls": "VEHICLE",
    "fleet": "VEHICLE", "brakes": "BRAKES", "corners": "BRAKES", "vp": "VP",
    "strategy": "STRATEGY", "ers": "STRATEGY", "guidance": "GUIDANCE",
    "write": "VERIFY", "resources": "VERIFY", "verify": "VERIFY", "publish": "VERIFY",
    "report": "REPORT", "worker": "WORKER",
}

# Existing text warnings remain part of the public report. These associations
# provide context for known messages. An unknown warning never blocks a save.
WARNINGS = (
    ("PIT clearance unavailable", "pit", "PIT_UNCHECKED"),
    ("PIT clearance", "pit", "PIT_CLEARANCE"),
    ("Review tyre wear", "strategy", "TYRE_SCALE"),
    ("Missing track ERS", "ers", "STRATEGY"),
    ("DRL markup", "guidance", "GUIDANCE"),
    ("Review the remaining corner", "corners", "BRAKES"),
    ("Whole-lap targets", "ocp", "LINE"),
    ("Unchanged sections", "surface", "SURFACE"),
    ("Safety-car brake", "brakes", "SAFETY_CAR"),
    ("Unmapped World", "brakes", "SOURCE_LIMIT"),
    ("Uses matching controller", "controls", "CONTROLLER_SOURCE"),
    ("A CrowdPlacement", "package", "CROWD"),
    ("Existing embedded", "package", "SOURCE_MODULES"),
    ("Some stock vehicles", "fleet", "VEHICLE"),
    ("IPOPT was unavailable", "ocp", "SOLVER"),
    ("Candidate rejected by ", "ocp", "LINE"),
    ("At least one original or changed segment", "surface", "SURFACE"),
    ("The final gate geometry", "transfer", "LINE"),
    ("Wing setting unavailable", "fleet", "VEHICLE"),
    ("Pressure unavailable", "fleet", "VEHICLE"),
    ("Pit speed inputs", "vp", "VP"),
    ("Offline export only.", "setup", "NOTICE"),
    ("Separate native fragments only.", "setup", "NOTICE"),
)


def _problem(data, stage, message):
    error = data.get("error_type")
    if error == "WorkerError":
        return stage, "WORKER"
    if error == "UsageError":
        return "setup", "INPUT"
    if error == "ChangedSource" or message.startswith(("Source package changed", "Original package changed")):
        return stage, "SOURCE_CHANGED"
    if data.get("errno") == 28 or data.get("winerror") in (39, 112):
        return stage, "SPACE"
    if error == "FileNotFoundError":
        return stage, "FILE_MISSING"
    if error == "PermissionError":
        return stage, "ACCESS"
    if error == "FileExistsError":
        return stage, "PATH"
    if data.get("missing") and (not error or error == "KeyError"):
        return "package", "MISSING"
    if message.startswith("PIT repair lost"):
        return "pit_fit", "PIT_CLEARANCE"
    if "--require-pit-clearance" in message:
        return "pit", "PIT_BLOCKED"
    if message.startswith("PIT clearance unavailable"):
        return "pit", "PIT_UNCHECKED"
    if "CasADi" in message and ("unavailable" in message or "requires" in message):
        return stage, "SOLVER"
    if "--keep-guidance" in message:
        return "guidance", "GUIDANCE"
    return stage, CODES.get(stage, "CHECK")


def applied(report):
    """Check all requested save receipts before presenting a published ZIP."""
    settings = report.get("settings", {})
    export = report.get("export", {})
    if (report.get("status") != "Passed" or not export.get("source_unchanged")
            or export.get("verification_only", True)):
        return False

    def written(part):
        return bool(part.get("applied") and part.get("archive_readback"))

    if not written(report.get("trajectory", {})):
        return False
    if settings.get("driver_guidance") or "guidance" in report:
        if not written(report.get("guidance", {})):
            return False
    repair = report.get("pit_correction", {})
    if repair.get("accepted") and not written(repair):
        return False
    return not settings.get("require_pit_clearance") or report.get("pit_clearance", {}).get("status") == "Passed"


def _output(data):
    if data.get("status") == "Running":
        return "pending"
    if data.get("operation") not in ("apply", "export"):
        return "none"
    if data.get("output_uncertain"):
        return "check"
    export = data.get("export") or {}
    if export.get("verification_only"):
        return "memory"
    if export.get("source_unchanged") and export.get("verification_only") is False:
        if data.get("operation") == "apply" and not (data.get("zip_verified") or applied(data)):
            return "check"
        return "verified"
    return "check" if data.get("publication_started") else "blocked"


def _detail(data):
    if data.get("error") or data.get("export_blocked"):
        return data.get("error") or data["export_blocked"]
    if data.get("missing"):
        return ", ".join(map(str, data["missing"]))
    if data.get("reason"):
        return str(data["reason"])
    if data.get("operation") == "pit-audit":
        return next((w for w in data.get("warnings", []) if w.startswith("PIT clearance")), "")
    checks = data.get("checks")
    if isinstance(checks, dict):
        return ", ".join(str(k) for k, v in checks.items() if v is False or k == "Failed" and v)
    return ""


def _clean(value):
    # A filename or a malformed resource may itself contain a fake log line.
    return " ".join(str(value).split())[:1000]


def attach(data, *, stage=None):
    """Attach the same stage, severity and recovery hints to GUI and CLI results."""
    operation = data.get("operation")
    status = data.get("status", "Passed")
    events = data.get("events", [])
    last = next((e for e in reversed(events) if e.get("label") != "Complete"), {})
    stage = stage or last.get("stage") or DEFAULTS.get(operation, "analysis")
    if stage not in STAGES:
        stage = "analysis"
    elapsed = round(data.get("elapsed_s", last.get("elapsed_s", 0)), 3)
    vehicle = last.get("vehicle") if stage == last.get("stage") else None
    issues = []

    def issue(level, where, code, detail, car=None):
        row = dict(level=level, stage=where, code=code, detail=_clean(detail), action=ACTIONS[code][0])
        if car:
            row["vehicle"] = _clean(car)
        issues.append(row)

    primary = _detail(data)
    pit = data.get("pit_clearance", {})
    diagnosis = pit.get("diagnosis", {})
    margin = diagnosis.get("priority") == "margin"
    # A read-only audit can return exit 3 after a successful measurement.
    # An actual export refusal remains critical even for margin-only results.
    if operation == "pit-audit" and status == "Rejected" and diagnosis:
        status = "Margin only" if margin else "Review"
    failed = status in ("Failed", "Rejected")
    if failed:
        stage, code = _problem(data, stage, primary)
        issue("critical", stage, code, primary or status, vehicle)
    if status == "Cancelled":
        issue("info", stage, "CANCELLED", "Cancelled", vehicle)
    if data.get("missing") and (not failed or not any(i["code"] == "MISSING" for i in issues)):
        issue("warning", "package", "MISSING", ", ".join(map(str, data["missing"])))
    for warning in data.get("warnings", []):
        text = str(warning)
        if failed and primary == text:
            continue
        where, code = next(((s, c) for prefix, s, c in WARNINGS if text.startswith(prefix)),
                           ("analysis", "NOTICE"))
        if code == "PIT_CLEARANCE" and margin:
            code = "PIT_MARGIN"
        info = code == "PIT_MARGIN" or text.startswith(("Offline export only.", "Separate native fragments only.",
            "Sampled static PIT axis", "In-memory connector and marker proposal only.",
            "Conditional steering-only view."))
        issue("info" if info else "warning", where, code, text)
    if status in ("Inconclusive", "Review") and operation != "discover" and not any(i["level"] == "warning" for i in issues):
        issue("warning", stage, "CHECK", primary or status)
    if operation == "detect" and data.get("version") == "unknown":
        issue("warning", "game", "GAME", "Unknown build")
    if operation == "discover" and not failed and not any(i.get("compatible") for i in data.get("installations", [])):
        issue("warning", "game", "GAME", "No compatible installation")
    # Keep compact measurements so a creator can locate the problem without a full JSON dump.
    for item in issues:
        if item["code"] in ("PIT_CLEARANCE", "PIT_MARGIN"):
            locations = pit.get("locations", {})
            axis = pit.get("axis", {})
            count = axis.get("axis_faults", {}).get("count")
            if diagnosis:
                item["summary"] = tuple("  ".join(filter(None, (pit_breakdown(pit, t.choose),
                    pit_radius(pit, t.choose), pit_projection(pit, t.choose)))) for t in (Words(), Words("ru")))
            elif count is not None and axis.get("samples"):
                total = axis["samples"]
                item["summary"] = (
                    f"{count} of {total} samples failed the clearance check.",
                    f"Проверку габаритов не прошли {count} из {total} точек.",
                )
                if pit.get("checks", {}).get("steering") is False:
                    en, ru = item["summary"]
                    item["summary"] = (en + " The steering radius check also failed.",
                                       ru + " Радиус поворота не прошёл проверку.")
            notes = []
            sections = sorted(locations.get("sections", []),
                              key=lambda row: -row.get("breakdown", {}).get("on_line", 0))
            limit = 6 if diagnosis else 20
            for section in sections[:limit]:
                if "at_m" in section or ("start_m" in section and "end_m" in section) or "segments" in section:
                    notes.append(tuple(pit_location(section, t.choose) + "  ·  " + pit_causes(section, t.choose)
                                       for t in (Words(), Words("ru"))))
            if len(sections) > limit:
                n = len(sections) - limit
                notes.append((f"{n} more sections in the full report.", f"Остальные участки в полном отчёте — {n}."))
            tight = locations.get("tightest", {})
            if "at_m" in tight:
                notes.append((f"Tightest turn at {tight['at_m']:.0f} m", f"Самый резкий поворот на {tight['at_m']:.0f} м"))
            if notes:
                item["locations"] = notes
        if item["code"] == "TYRE_SCALE":
            laps = dict.fromkeys((r["race_laps"], r["donor_laps"])
                                 for r in data.get("race_distance", {}).get("datasets", [])
                                 if r.get("review") and r.get("race_laps") and r.get("donor_laps"))
            if laps:
                item["locations"] = [(f"{a} laps  ·  donor {b}", f"Кругов {a}  ·  у донора {b}") for a, b in laps]
    timeline = []
    for e in events:
        s = e.get("stage")
        if s not in STAGES or e.get("label") == "Complete":
            continue
        car = e.get("vehicle")
        # Group a car's checks in the overview. Exact substages remain in events
        # and a failed substage is always named on the critical row.
        group = "fleet" if car else s
        if not timeline or (timeline[-1]["stage"], timeline[-1].get("vehicle")) != (group, car):
            entry = dict(stage=group, elapsed_s=round(e.get("elapsed_s", 0), 3))
            if car:
                entry["vehicle"] = _clean(car)
            timeline.append(entry)
    issues.sort(key=lambda i: tuple(LEVELS).index(i["level"]))
    counts = {level: sum(i["level"] == level for i in issues) for level in LEVELS}
    counts["info"] += len(timeline)
    data["run_log"] = dict(schema="run-log/1", stage=stage, elapsed_s=elapsed, status=status,
                           output=_output(data), counts=counts, issues=issues, timeline=timeline)
    return data


def redacted(log):
    """Never forward arbitrary strings from a log, including translated messages."""
    if not isinstance(log, dict) or log.get("schema") != "run-log/1":
        return {}
    result = {}
    for key, options in (("stage", STAGES), ("output", OUTPUT)):
        value = log.get(key)
        if isinstance(value, str) and value in options:
            result[key] = value
    rows = log.get("issues")
    if isinstance(rows, list):
        result["issues"] = [
            {k: row[k] for k in ("level", "stage", "code")} for row in rows[:80]
            if isinstance(row, dict) and all(isinstance(row.get(k), str) and row[k] in options
                for k, options in (("level", LEVELS), ("stage", STAGES), ("code", ACTIONS)))
        ]
    return result


def stage_name(stage, ru=False):
    return STAGES[stage][2 if ru else 1]


def lines(data, *, ru=False, include="all"):
    """Readable local text. The summary precedes the chronological checkpoints."""
    log = data["run_log"]
    t = Words("ru" if ru else "en")
    counts = log["counts"]
    current = stage_name(log["stage"], ru)
    number = STAGES[log["stage"]][0]
    if number and data.get("operation") == "apply":
        current = t.choose(f"Шаг {number}/5", f"Step {number}/5") + "  ·  " + current
    yield "title", f"{t.status(log['status'])}    /    {current}    /    {log['elapsed_s']:.2f} s"
    if log["output"] != "none":
        yield "output", OUTPUT[log["output"]][ru]
    yield "counts", "     ".join(f"{names[ru]}  {counts[key]}" for key, names in LEVELS.items())
    for item in log["issues"]:
        level = item["level"]
        if include not in ("all", level):
            continue
        code = item["code"]
        where = stage_name(item["stage"], ru)
        label = {"critical": ("CRITICAL", "ОШИБКА"), "warning": ("WARNING", "ВНИМАНИЕ"),
                 "info": ("INFO", "ИНФО")}[level][ru]
        yield level, f"[{label}]  {where}    /    {code}"
        if level == "critical" and data.get("error_type"):
            yield "detail", _clean(data["error_type"])
        if item.get("vehicle"):
            yield "detail", item["vehicle"]
        detail = item["detail"]
        if item.get("summary"):
            detail = item["summary"][ru]
        elif code == "PIT_BLOCKED":
            detail = t.choose("Включена строгая проверка. Остались замечания к пит-лейну.",
                              "Strict clearance is enabled and pit lane issues remain.")
        elif ru:
            localized = t.notice(detail)
            # A local technical detail must not be hidden by a generic translation.
            if localized != detail and level == "critical":
                yield "detail", localized
            else:
                detail = localized
        if detail:
            yield "detail", detail
        for note in item.get("locations", ()):
            yield "detail", note[ru]
        if action := ACTIONS[code][ru]:
            yield "hint", ("Что делать    " if ru else "Next step    ") + action
    if include != "all" and not counts[include]:
        yield "detail", "Нет записей этого уровня." if ru else "No entries at this level."
    if log["timeline"] and include in ("all", "info"):
        yield "title", "Ход расчёта" if ru else "Stage history"
        for row in log["timeline"]:
            vehicle = row.get("vehicle", "")
            yield "event", f"+{row['elapsed_s']:8.2f} s    {stage_name(row['stage'], ru)}    {vehicle}".rstrip()


def write_log(path, data, *, ru=False):
    header = "F1 AI Generator    " + _clean(data.get("generator", "")) + "    /    " + _clean(data.get("operation", ""))
    context = "    ".join(_clean(data[k]) for k in ("recorded_at", "track", "error_type") if data.get(k))
    text = [header, context, *(v for _, v in lines(data, ru=ru))]
    raw = [item["detail"] for item in data["run_log"]["issues"] if item.get("summary") or item["code"] == "PIT_BLOCKED"]
    if raw:
        text.extend(["", "Технические данные" if ru else "Technical details", *raw])
    with new_file(path) as pending:
        with pending.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write("\n".join(text) + "\n")
