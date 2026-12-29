"""Short local explanations for guided runs. Full fidelity stays in the CLI JSON."""

import tkinter as tk
from . import run_log
from .driver_report import guidance_rows, pit_rows
from .ui_text import Words
from .home_view import ACCENT, BG, CARD, FIELD, GOLD, INK, MUTED, SOFT


def explanation(tr, issue, data):
    kind, detail = issue or ("", "")
    raw = detail or data.get("export_blocked") or data.get("error", "")
    lower = raw.casefold()
    if kind == "cancel":
        return tr("Расчёт отменён пользователем.", "Calculation cancelled by the user.")
    if "--keep-guidance" in lower or any(word in lower for word in ("drl", "driver guidance", "gear prompt")):
        return tr(
            "Не удалось безопасно обновить разметку подсказок. Откройте «Параметры», отключите обновление линии-помощника и передач, чтобы сохранить авторскую разметку, и повторите расчёт.",
            "Could not safely update the driver cues. To keep authored markup, turn off the racing aid and gear update in Settings and try again.",
        )
    if "--require-pit-clearance" in lower:
        return tr("Строгая проверка пит-лейна остановила сохранение. Новый ZIP не создан.",
                  "Strict pit clearance blocked the export. No new ZIP was created.")
    if "space left" in lower or "disk full" in lower or "места на диске" in lower:
        return tr(
            "Освободите место для ещё одной копии трассы или выберите другой диск.",
            "Free space for another track copy or choose another drive.",
        )
    if kind == "path" or "new output" in lower or "fileexists" in lower:
        return tr(
            "Выберите свободное имя ZIP в доступной папке за пределами игры.",
            "Choose an unused ZIP name in a writable folder outside the game.",
        )
    if kind == "changed":
        return tr(
            "После проверки содержимое файла изменилось. Выберите ZIP ещё раз и проверьте карту трассы.",
            "The source file changed after validation. Reopen the ZIP and review the track map.",
        )
    if kind == "missing":
        return tr(
            "Архив удалён, перемещён или изменился. Проверьте папку сохранения перед повторным запуском.",
            "The archive is missing or changed. Check the output directory before running again.",
        )
    if kind == "invalid":
        missing = data.get("missing")
        if missing:
            return (
                tr("В архиве отсутствуют данные для полного расчёта. Нужны ", "Full calculation also needs ")
                + ", ".join(missing)
                + "."
            )
        return tr(
            "Выберите исходный ZIP одной трассы Swofty для F1 25. В корне нужны manifest.json и swofty.json.",
            "Choose a single-layout Swofty track ZIP for F1 25 with manifest.json and swofty.json at its root.",
        )
    if "casadi" in lower or "ipopt" in lower and "available" in lower:
        return tr(
            "Для расчёта траектории нужен решатель. Используйте полную папку программы с CasADi и IPOPT.",
            "Use a complete program folder with CasADi and IPOPT to optimize a racing line.",
        )
    if "trajectory" in data and data["trajectory"].get("status") == "Rejected":
        return tr(
            "Новая линия не прошла все проверки. Откройте «Инструменты» для анализа или выберите «Экспорт пакета», чтобы пересчитать ИИ на исходной линии.",
            "The new line failed a required check. Use Advanced tools for diagnosis or Package export to rebuild AI on the original line.",
        )
    if "corner" in lower or "brak" in lower or "marker" in lower:
        return tr(
            "Проверьте границы поворотов и точки торможения в исходной трассе. Автоматически согласовать их не удалось.",
            "Review corner bounds and braking markers. Automatic adjustment could not resolve them.",
        )
    if "pit" in lower:
        return tr(
            "Проверьте въезд, выезд и ограничитель скорости в разделе «Проверка пит-лейна».",
            "Check entry, exit and the limiter using Pit clearance.",
        )
    if "build" in lower or "executable" in lower:
        return tr(
            "Укажите поддерживаемую установку игры и проверьте наличие файлов машин.",
            "Select a supported installation and check the vehicle data.",
        )
    if data.get("publication_started"):
        return tr(
            "Проверьте наличие файла в папке назначения перед повторным запуском.",
            "Check the destination before trying again.",
        )
    return tr(
        "Проверьте исходные файлы и техническое сообщение ниже. Дополнительные проверки доступны в «Инструментах».",
        "Check the input files and the technical message below. Additional checks are available under Advanced tools.",
    )


def sections(app):
    tr = app.tr
    data = app.report or {}
    words = Words(app.lang)
    if app.issue:
        log = data.get("run_log", {})
        if log.get("counts", {}).get("critical"):
            yield "title", tr("Критическая ошибка    /    ", "Critical error    /    ") + run_log.stage_name(
                log["stage"], words.ru)
        yield ("warning", explanation(tr, app.issue, data))
        if app.issue[1] and app.issue[1] != "Package blocked by --require-pit-clearance. No archive was created.":
            detail = words.detail(app.issue[1])
            if detail:
                yield ("muted", detail)
    if not app.saved:
        yield from pit_rows(data, tr)
        return
    line = data["trajectory"]
    laps = line["laps"]
    stats = line["gate_validation"]
    export = data["export"]
    yield ("title", tr("Новая копия", "New copy"))
    yield ("normal", str(app.output))
    yield (
        "normal",
        tr(
            "Исходный ZIP проверен и не изменился. Игра не запускалась.",
            "The source ZIP is byte-identical to the input. The game was not started.",
        ),
    )
    yield ("title", tr("Что пересчитано", "Calculated results"))
    moved = stats["gates_shifted"]
    total = stats["main_route_gates"]
    yield (
        "normal",
        tr(
            f"Траектория OCP применена на {moved} из {total} ворот. Все изменённые участки проверены повторно.",
            f"OCP applied to {moved} of {total} gates. All changed sections were checked again.",
        ),
    )
    times = f"{laps['before_s']:.3f}  →  {laps['after_s']:.3f}"
    yield (
        "normal",
        tr(
            "Модельное время круга    " + times.replace(".", ",") + " с. Это оценка до испытаний в игре.",
            "Model lap time    " + times + " s. In-game performance is unverified.",
        ),
    )
    cars = len(data["vehicles"])
    clocks = data["corner_coverage"]["routes"]["track"]["vehicles"]
    yield (
        "normal",
        tr(
            f"Торможение для {cars} машин. Скорости на трассе и пит-лейне для {clocks} гоночных машин. Пересчитаны топливо, шины и доступные режимы ERS.",
            f"Braking for {cars} vehicles. Main and pit clocks for {clocks} racing cars. Fuel, tyres and applicable ERS settings recalculated.",
        ),
    )
    if export["controllers_aligned"]:
        count = export["controllers_aligned"]
        yield (
            "normal",
            tr(
                f"Обновлено контроллеров из установленной игры — {count}. Сохраните копию для личного использования.",
                f"{count} controllers aligned with the installed game. Keep this archive private.",
            ),
        )
    yield from guidance_rows(data, tr)
    yield from pit_rows(data, tr)
    extra = [row for row in data["layout"]["changes"]
             if row.get("operation") not in {"ocp", "driver_guidance", "pit_fit"}]
    if extra:
        yield ("title", tr("Правки разметки", "Layout adjustments"))
        for raw in extra:
            if "bounds" in raw:
                for value in raw["bounds"]:
                    name = tr("Начало", "Start") if "start" in value["channel"] else tr("Конец", "End")
                    yield (
                        "normal",
                        name
                        + tr(" поворота ", " of corner ")
                        + f"{value['marker']}    ·    {value['before']} → {value['after']}",
                    )
            elif raw.get("operation") == "main_brake":
                yield (
                    "normal",
                    tr("Маркер торможения ", "Brake marker ")
                    + f"{raw['marker']}    ·    {raw['before']} → {raw['after']}",
                )
            elif raw.get("zone") == "pit_ai_yield":
                yield (
                    "normal",
                    tr(
                        "Восстановлена зона уступки у въезда на пит-лейн." if raw.get("relocated") else
                        "Добавлена зона уступки у въезда на пит-лейн.",
                        "Restored the pit entry yield zone." if raw.get("relocated") else
                        "Added the pit entry yield zone.",
                    ),
                )
            elif raw.get("junction"):
                yield (
                    "normal",
                    tr("Исправлено соединение пит-лейна с трассой.", "Reconnected the pit lane to the main route."),
                )
            elif "brake_id" in raw:
                marker = raw["brake_id"]
                yield (
                    "normal",
                    tr(f"На пит-лейне добавлен маркер торможения {marker}.", f"Added pit brake marker {marker}."),
                )
                if approach := raw.get("approach_evidence"):
                    v0, v1 = approach["before_kmh"], approach["after_kmh"]
                    yield (
                        "normal",
                        tr(
                            f"На входе в боксы снижение скорости по модели составило {v0} км/ч до оптимизации и {v1} км/ч после неё. Зона учитывает оба варианта.",
                            f"Pit entry speed dropped by {v0} km/h on the original line and {v1} km/h on the new line. The zone covers both approaches.",
                        ),
                    )
    yield ("title", tr("На что обратить внимание", "Review before use"))
    if not line["contact"]["all_supported"]:
        yield (
            "warning",
            tr(
                "На неизменённых участках исходной линии остались вопросы к опоре колёс или границам дорожного полотна.",
                "Unchanged sections retain surface or track-boundary warnings.",
            ),
        )
    flags = line["after"]["checks"]
    if not flags["buildgraph_smooth"] or not flags["straight_discipline"]:
        yield (
            "warning",
            tr(
                "Целевые показатели плавности выполнены не по всему кругу. Это ограничение было и в исходной трассе.",
                "Both input and output miss one or more full-lap smoothness targets.",
            ),
        )
    if count := data.get("corner_coverage", {}).get("warnings"):
        yield (
            "warning",
            tr(
                f"Замечаний к разметке поворотов — {count}. Подробности в отчёте JSON.",
                f"Corner annotation warnings — {count}. See the JSON report for details.",
            ),
        )
    if any(d.get("review") for d in data.get("race_distance", {}).get("datasets", ())):
        yield (
            "warning",
            tr(
                "Число кругов исходной трассы-донора отличается или неизвестно. Проверьте масштаб износа шин и настройки пит-лейна перед гонкой.",
                "The donor race length differs or is unknown. Review tyre wear scaling and pit lane settings before racing.",
            ),
        )
    if data["ers_plan"]["generated"]:
        yield (
            "warning",
            tr(
                "Отсутствующие настройки ERS восстановлены по расчёту скорости и схемам штатных трасс.",
                "Missing ERS settings were estimated from speed profiles and installed tracks.",
            ),
        )
    if data["input_erp_policy"]["unverified_crowd_versions"]:
        yield (
            "warning",
            tr(
                "В архиве сохранена непроверенная версия данных зрителей.",
                "An unverified crowd data version is preserved.",
            ),
        )
    yield ("title", tr("Технические сведения", "Technical information"))
    yield ("muted", "SHA-256    " + export["sha256"])
    for item in data.get("warnings", []):
        if not item.startswith("PIT clearance "):
            yield ("muted", words.notice(item))


def show(app):
    tr = app.tr
    dialog = tk.Toplevel(app.root, bg=BG)
    title = tr("Отчёт о расчёте", "Calculation report") if app.saved else tr("Подробности", "Details")
    dialog.title(title + "   ·   F1 AI Generator")
    dialog.geometry(f"{min(770, app.root.winfo_width() - 48)}x{min(685, app.root.winfo_height() - 35)}")
    dialog.minsize(510, 360)
    dialog.transient(app.root)
    dialog.bind("<Escape>", lambda _: dialog.destroy())
    def open_log():
        dialog.destroy()
        app.show_log()

    heading = tk.Frame(dialog, bg=BG)
    heading.pack(fill="x", padx=24, pady=(20, 15))
    tk.Label(heading, text=title, bg=BG, fg=INK, font=("Segoe UI Semibold", 16)).pack(side="left")
    tk.Button(heading, text=tr("Журнал", "Run log"), bg=FIELD, fg=INK, relief="flat",
              padx=12, command=open_log, cursor="hand2", font=("Segoe UI Semibold", 10)).pack(side="right")
    bar = tk.Frame(dialog, bg=BG)
    bar.pack(side="bottom", fill="x", padx=24, pady=18)

    def tools():
        dialog.destroy()
        app.open_tools()

    buttons = [
        (tr("Закрыть", "Close"), dialog.destroy, "right"),
        (tr("Инструменты", "Advanced tools"), tools, "left"),
    ]
    if app.report:
        buttons.append((tr("Сохранить JSON", "Save JSON"), app.save, "left"))
    for label, method, side in buttons:
        tk.Button(
            bar,
            text=label,
            command=method,
            bg=FIELD,
            fg=INK,
            activebackground=ACCENT,
            activeforeground=BG,
            font=("Segoe UI Semibold", 10),
            relief="flat",
            bd=0,
            padx=15,
            pady=8,
            cursor="hand2",
        ).pack(side=side, padx=(0, 8))
    page = tk.Frame(dialog, bg=CARD)
    page.pack(expand=True, fill="both", padx=24)
    scroll = tk.Scrollbar(page)
    scroll.pack(side="right", fill="y")
    text = tk.Text(
        page,
        wrap="word",
        relief="flat",
        padx=18,
        pady=10,
        yscrollcommand=scroll.set,
        bg=CARD,
        fg=SOFT,
        font=("Segoe UI", 11),
        cursor="xterm",
        bd=0,
        highlightthickness=0,
        spacing1=5,
        spacing3=5,
    )
    text.pack(expand=True, fill="both")
    scroll.configure(command=text.yview)
    text.tag_configure("title", foreground=INK, font=("Segoe UI Semibold", 12), spacing1=13)
    text.tag_configure("muted", foreground=MUTED, font=("Segoe UI", 10))
    text.tag_configure("warning", foreground=GOLD)
    for tag, value in sections(app):
        text.insert("end", value + "\n", tag)
    text.configure(state="disabled")
    dialog.grab_set()
    return dialog
