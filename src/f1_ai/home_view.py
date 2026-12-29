"""Responsive desktop start screen. All track coordinates come from the local CLI."""

from __future__ import annotations

import math
import time
import tkinter as tk
from tkinter import font as tkfont

from . import __version__, run_log
from .catalog import GAMES
from .driver_report import pit_summary

BG = "#0b111a"
CARD = "#131e2b"
FIELD = "#172434"
GRID = "#223142"
LINE = "#2a394b"
INK = "#f2f6fc"
SOFT = "#c8d6e5"
MUTED = "#9cafc3"
ACCENT = "#56e4bf"
DIM = "#133733"
BLUE = "#8fc7ff"
GOLD = "#ffbf78"
RED = "#ff9797"
NIGHT = "#081c1b"


def short(text, measure, width, *, middle=True):
    """Fit a real, measured label. Keep the extension and the beginning of paths."""
    if measure(text) <= width:
        return text
    left, right = 0, len(text)

    def clipped(n):
        k = max(1, n // 3) if middle else n
        return text[:k] + "…" + (text[k - n :] if n > k else "")

    while left < right:
        m = (left + right + 1) // 2
        if measure(clipped(m)) <= width:
            left = m
        else:
            right = m - 1
    return clipped(left)


class Dashboard:
    def __init__(self, home):
        self.home = home
        self.tr = home.tr
        r = home.root
        w, h = r.winfo_screenwidth(), r.winfo_screenheight()
        scale = min(max(1.0, r.winfo_fpixels("1i") / 96.0), (w - 50) / 1100, (h - 100) / 720)
        r.geometry(f"{int(scale * 1100)}x{int(scale * 720)}")
        r.minsize(min(880, w - 30), min(576, h - 80))
        r.configure(bg=BG)
        self.canvas = tk.Canvas(r, background=BG, highlightthickness=0, bd=0, takefocus=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda _: self.draw())
        self.canvas.bind("<Button-1>", self._choose_at)
        self.canvas.bind("<Motion>", self._cursor_at)
        self.buttons = {}
        self.fonts = {}
        self.s = 1
        self.x0 = self.y0 = 0
        self.signature = None
        self.frame = 0

    def _font(self, size, bold=False):
        key = (round(self.s * size), bold)
        if key not in self.fonts:
            self.fonts[key] = tkfont.Font(
                root=self.home.root, family="Segoe UI Semibold" if bold else "Segoe UI", size=-key[0]
            )
        return self.fonts[key]

    def _xy(self, x, y):
        return round(self.x0 + x * self.s), round(self.y0 + y * self.s)

    def _line(self, points, color, width=1, **kw):
        self.canvas.create_line(
            [self._xy(x, y) for x, y in points],
            fill=color,
            width=max(1, width * self.s),
            joinstyle="round",
            capstyle="round",
            **kw,
        )

    def _box(self, x, y, w, h, fill, outline="", radius=12, **kw):
        r = min(w / 2, h / 2, radius)
        coords = [
            (x + r, y),
            (x + w - r, y),
            (x + w, y),
            (x + w, y + r),
            (x + w, y + h - r),
            (x + w, y + h),
            (x + w - r, y + h),
            (x + r, y + h),
            (x, y + h),
            (x, y + h - r),
            (x, y + r),
            (x, y),
        ]
        return self.canvas.create_polygon(
            [self._xy(*p) for p in coords], fill=fill, outline=outline, width=1, smooth=True, splinesteps=16, **kw
        )

    def _dot(self, x, y, r, fill, outline="", width=1, **kw):
        return self.canvas.create_oval(
            *self._xy(x - r, y - r),
            *self._xy(x + r, y + r),
            fill=fill,
            outline=outline,
            width=max(1, self.s * width),
            **kw,
        )

    def _text(self, x, y, text, size=15, color=INK, bold=False, anchor="w", limit=None, **kw):
        font = self._font(size, bold)
        if limit:
            text = short(str(text), font.measure, limit * self.s)
        return self.canvas.create_text(*self._xy(x, y), text=text, fill=color, anchor=anchor, font=font, **kw)

    def _button(
        self, key, x, y, w, h, text, fn, *, primary=False, disabled=False, flat=FIELD, fg=INK, size=15, stroke=""
    ):
        if primary:
            bg, color, hover = (ACCENT, NIGHT, "#7cefd2") if not disabled else ("#203944", "#91afba", "#203944")
        else:
            bg, color, hover = flat, (MUTED if disabled else fg), "#24374a"
        if key not in self.buttons:
            btn = tk.Button(
                self.canvas,
                bd=0,
                relief="flat",
                padx=0,
                pady=0,
                highlightthickness=0,
                cursor="hand2",
                overrelief="flat",
                takefocus=True,
            )
            btn.configure(command=fn)
            btn.bind("<Return>", lambda ev: ev.widget.invoke())
            btn.bind(
                "<FocusIn>",
                lambda ev: ev.widget.configure(highlightthickness=2, highlightbackground=BLUE, highlightcolor=BLUE),
            )
            btn.bind("<FocusOut>", lambda ev: ev.widget.configure(highlightthickness=0))
            self.buttons[key] = btn
        btn = self.buttons[key]
        btn.configure(
            text=text,
            font=self._font(size, True),
            bg=bg,
            fg=color,
            activebackground=hover,
            activeforeground=color,
            disabledforeground=color,
            state="disabled" if disabled else "normal",
            cursor="arrow" if disabled else "hand2",
            takefocus=not disabled,
        )
        self._box(x, y, w, h, bg, outline=stroke, radius=9)
        btn.place(
            x=self._xy(x + 4, 0)[0],
            y=self._xy(0, y + 3)[1],
            width=round((w - 8) * self.s),
            height=round((h - 6) * self.s),
        )
        self.visible.add(key)

    def _check(self, x, y, color=ACCENT):
        self._line([(x - 5, y), (x - 1.5, y + 3.5), (x + 5, y - 4)], color, 2)

    def _icon(self, x, y, shape, color):
        def line(pts):
            self._line([(x + a, y + b) for a, b in pts], color, 1.8)

        if shape == "folder":
            line([(-11, 7), (-11, -8), (-4, -8), (-1, -5), (9, -5), (9, -2)])
            line([(-11, 7), (-8, -2), (12, -2), (9, 7), (-11, 7)])
        elif shape == "game":
            line(
                [
                    (-11, 5),
                    (-9, -5),
                    (-6, -8),
                    (6, -8),
                    (9, -5),
                    (11, 5),
                    (10, 8),
                    (7, 8),
                    (3, 4),
                    (-3, 4),
                    (-7, 8),
                    (-10, 8),
                    (-11, 5),
                ]
            )
            line([(-7, -2), (-2, -2)])
            line([(-4.5, -4.5), (-4.5, 0.5)])
            for a, b in [(4, -1), (7, -4)]:
                self._dot(x + a, y + b, 1.3, color)
        elif shape == "upload":
            line([(-11, 4), (-11, 10), (11, 10), (11, 4)])
            line([(0, 4), (0, -10)])
            line([(-6, -4), (0, -10), (6, -4)])
        elif shape == "zip":
            line([(-8, 10), (-8, -11), (3, -11), (9, -5), (9, 10), (-8, 10)])
            line([(3, -11), (3, -5), (9, -5)])
            for i in range(5):
                line([(-3 + i % 2 * 2, i * 3 - 10), (-2 + i % 2 * 2, i * 3 - 10)])
            self._box(x - 4, y + 3, 5, 4, color, radius=1)

    def _header(self):
        app = self.home
        self._line([(0, 73), (1100, 73)], "#1f2c3c")
        for i, col in enumerate((ACCENT, "#35b9aa", "#29768a")):
            x, y = 44 + i * 4, 25 + i * 8
            self.canvas.create_polygon(
                [
                    self._xy(px, py)
                    for px, py in [(x, y), (x + 29 - i * 5, y), (x + 24 - i * 5, y + 5), (x - 5, y + 5)]
                ],
                fill=col,
            )
        self._text(85, 36, "F1 AI Generator", 21, INK, True)
        self._text(262, 38, "v" + __version__, 13, MUTED)
        current = app.history.items[0]["data"] if app.history.items else {}
        counts = current.get("run_log", {}).get("counts", {})
        issues = counts.get("critical", 0) + counts.get("warning", 0)
        shade = RED if counts.get("critical") else GOLD if issues else SOFT
        self._button("log", 517, 17, 150, 38, self.tr("Журнал", "Run log") + (f"  ·  {issues}" if issues else ""),
                     app.show_log, flat=BG, fg=shade, size=14, stroke=LINE)
        if not app.saved:
            self._button(
                "settings", 679, 17, 142, 38, self.tr("Параметры", "Settings")
                + ("  •" if not (app.fit_pit and app.guidance) or app.strict_pit else ""),
                app.settings, flat=BG, fg=SOFT, size=14, stroke=LINE, disabled=bool(app.job)
            )
        self._button(
            "language",
            833,
            17,
            56,
            38,
            "EN" if app.lang == "ru" else "RU",
            app.change_language,
            flat=BG,
            fg=SOFT,
            size=14,
            stroke=LINE,
        )
        self._button(
            "tools",
            901,
            17,
            155,
            38,
            self.tr("Инструменты  ↗", "Advanced tools  ↗"),
            app.open_tools,
            flat=CARD,
            fg=SOFT,
            disabled=bool(app.job),
            stroke=LINE,
            size=14,
        )

    def _over_input(self, event):
        if self.home.job or self.home.saved:
            return False
        x, y = (event.x - self.x0) / self.s, (event.y - self.y0) / self.s
        return 44 <= x <= 562 and 186 <= y <= 339

    def _choose_at(self, event):
        if self._over_input(event):
            self.home.select_package()

    def _cursor_at(self, event):
        cursor = "hand2" if self._over_input(event) else ""
        if self.canvas.cget("cursor") != cursor:
            self.canvas.configure(cursor=cursor)

    def _drop_zone(self):
        app = self.home
        tr = self.tr
        choose = tr("Выбрать ZIP", "Choose ZIP")
        loaded = app.package is not None
        enabled = not app.job
        color = ACCENT if app.preview else RED if app.issue and app.issue[0] in ("invalid", "input") else BLUE
        self._box(
            44,
            186,
            518,
            153,
            "#101f2a",
            outline=("#31515d" if loaded else "#3f7780"),
            radius=16,
            dash=() if loaded else (6, 5),
        )
        if loaded:
            self._dot(83, 229, 22, "#1b3440")
            self._icon(83, 229, "zip", color)
            self._text(119, 217, app.package.name, 18, INK, True, limit=412)
            self._text(119, 242, str(app.package.parent), 14, MUTED, limit=418)
            status = (
                tr("Проверяем архив…", "Checking package…")
                if app.running == "validate"
                else (
                    tr("Трасса загружена", "Track loaded")
                    if app.preview
                    else tr("Проверьте архив", "Check package")
                )
            )
            if app.preview:
                self._dot(77, 294, 10, DIM)
                self._check(77, 294)
            self._text(96 if app.preview else 68, 294, status, 15, color, True)
            if enabled:
                self._button(
                    "file",
                    391,
                    274,
                    149,
                    40,
                    tr("Заменить ZIP", "Change ZIP"),
                    app.select_package,
                    size=14,
                    flat="#1e3343",
                    fg=INK,
                )
        else:
            self._dot(303, 218, 20, "#193a40")
            self._icon(303, 218, "upload", ACCENT)
            caption = (
                tr("Перетащите ZIP трассы сюда", "Drop your track ZIP here")
                if app.drops
                else tr("Откройте ZIP трассы", "Open your track ZIP")
            )
            self._text(303, 258, caption, 17, INK, True, "center")
            self._button("file", 218, 281, 170, 40, choose, app.select_package, primary=True)

    def _inputs(self):
        app = self.home
        tr = self.tr
        busy = app.running == "apply"
        self._text(44, 116, tr("Расчёт ИИ трассы", "Track AI setup"), 32, INK, True)
        self._text(
            44,
            154,
            tr("Расчёт может занять несколько минут.", "Calculation may take several minutes.")
            if busy
            else tr("Проверьте, где сохранится новый ZIP.", "Check where your new ZIP will be saved.")
            if app.preview
            else tr("Выберите архив трассы Swofty для F1 25.", "Select a Swofty track package for F1 25."),
            16,
            MUTED,
        )
        self._drop_zone()
        for y, key, title in [(363, "game", tr("Игра", "Game")), (454, "folder", tr("Новый ZIP", "New ZIP"))]:
            self._icon(61, y + 37, key, SOFT)
            self._text(91, y + 6, title, 13, MUTED, True)
            if key == "game":
                if app.pending_scan:
                    value, sub, color = (
                        tr("Ищем игру…", "Looking for the game…"),
                        tr("Проверяем библиотеки Steam", "Checking Steam libraries"),
                        MUTED,
                    )
                elif app.game:
                    value = GAMES[app.game_id]["title"] + "   ·   " + app.game.build.version
                    sub = str(app.game.root)
                    color = INK
                elif len(app.games) > 1:
                    value = tr("Выберите установку", "Choose the installation")
                    sub = tr("Найдено несколько копий", "Several compatible copies found")
                    color = GOLD
                else:
                    value = (
                        tr("Проверьте папку игры", "Check the game folder")
                        if app.game_error
                        else tr("Игра не найдена", "Game not found")
                    )
                    sub = (
                        tr("Нужна полная версия Steam 1.27", "Full Steam version 1.27 required")
                        if app.game_error == "unsupported"
                        else tr("Укажите папку с F1_25.exe", "Choose the folder with F1_25.exe")
                    )
                    color = GOLD
                if app.game:
                    self._dot(217, y + 32, 9, DIM)
                    self._check(217, y + 32)
                if not busy:
                    self._button(
                        "game",
                        433,
                        y + 13,
                        129,
                        39,
                        tr("Изменить", "Change") if app.game else tr("Выбрать", "Choose"),
                        app.select_game,
                        size=14,
                        flat=CARD,
                        fg=SOFT,
                        stroke=LINE,
                    )
            else:
                if not app.output and app.preview:
                    value = tr("Задайте имя нового архива", "Choose a new ZIP name")
                else:
                    value = (
                        app.output.name if app.output else tr("Рядом с архивом трассы", "Next to the original ZIP")
                    )
                sub = (
                    str(app.output.parent)
                    if app.output
                    else tr("Нажмите «Изменить», чтобы выбрать путь", "Click Change to choose a location")
                    if app.preview
                    else tr("Имя файла подберём автоматически", "The file name is suggested automatically")
                )
                color = INK
                if not busy:
                    self._button(
                        "path",
                        433,
                        y + 13,
                        129,
                        39,
                        tr("Изменить", "Change"),
                        app.choose_output,
                        disabled=not app.preview or bool(app.job),
                        size=14,
                        flat=CARD,
                        fg=SOFT,
                        stroke=LINE,
                    )
            self._text(91, y + 32, value, 17, color, True, limit=455 if busy else 328)
            self._text(91, y + 57, sub, 14, MUTED, limit=465)
        self._line([(44, 437), (562, 437)], GRID)

    def _status(self):
        app = self.home
        tr = self.tr
        if app.issue:
            issue = app.issue[0]
            text = {
                "input": tr("Выберите один ZIP трассы Swofty.", "Choose one Swofty track ZIP."),
                "path": tr("Выберите новое имя вне папки игры.", "Choose a new file outside the game."),
                "changed": tr("Файл изменился. Откройте ZIP заново.", "ZIP changed. Open the package again."),
                "invalid": tr("Архив не прошёл проверку.", "Package validation failed."),
                "start": tr("Не удалось запустить расчёт.", "Could not start the calculation."),
                "cancel": tr("Расчёт остановлен. ZIP не создан.", "Cancelled. No ZIP was created."),
                "blocked": tr("Проверки не пройдены. ZIP не создан.", "Checks failed. No ZIP was created."),
                "missing": tr("Не удалось найти готовый архив.", "Output archive could not be found."),
                "failed": tr("Не удалось завершить расчёт.", "Could not complete the calculation."),
            }[issue]
            self._text(44, 558, text, 15, GOLD if issue == "cancel" else RED, True, limit=381)
            if issue in ("input", "cancel"):
                self._button("issue_log", 440, 541, 122, 34, tr("Журнал", "Run log"), app.show_log, flat=BG, fg=BLUE, size=14)
            else:
                self._button(
                    "details", 440, 541, 122, 34, tr("Подробнее", "Details"), app.details, flat=BG, fg=BLUE, size=14
                )
        elif app.job:
            self._current()
        elif app.preview:
            if app.game:
                self._dot(50, 558, 4, ACCENT)
                self._text(64, 558, tr("Всё готово к расчёту", "Ready to calculate"), 15, ACCENT, True)
            elif not app.pending_scan:
                self._text(
                    44, 558, tr("Для расчёта выберите папку игры.", "Choose a game folder to continue."), 15, GOLD
                )
        if app.job:
            closing = app.job.pending or app.closing
            text = (
                tr("Останавливаем…", "Stopping…")
                if closing
                else tr("Завершаем запись…", "Finishing…")
                if app.job.publishing
                else tr("Отменить", "Cancel")
            )
            self._button(
                "stop",
                44,
                591,
                518,
                56,
                text,
                app.cancel,
                disabled=closing or app.job.publishing,
                flat=FIELD,
                fg=INK,
                stroke=LINE,
                size=17,
            )
        else:
            self._button(
                "start",
                44,
                591,
                518,
                56,
                tr("Рассчитать и применить всё", "Calculate and apply all"),
                app.start,
                primary=True,
                disabled=not app.ready,
                size=18,
            )
        self._text(
            303,
            671,
            tr(
                "Исходный ZIP и файлы игры останутся без изменений.",
                "The original ZIP and game files stay unchanged.",
            ),
            14,
            MUTED,
            False,
            "center",
        )

    def _current(self):
        app = self.home
        tr = self.tr
        elapsed = int(time.monotonic() - app.started)
        label = app.event.get("label", "")
        total = app.event.get("total", 0)
        done = app.event.get("done", 0)
        if app.job.pending:
            text = tr("Ждём окончания текущего этапа…", "Stopping at the next safe checkpoint…")
        elif app.running == "validate":
            text = tr("Проверяем трассу…", "Checking track…")
        elif app.step == 0:
            text = (
                tr("Проверяем траекторию…", "Checking the racing line…")
                if label.startswith("Verifying")
                else tr("Оптимизируем траекторию…", "Optimizing the racing line…")
            )
        elif app.step == 1:
            if label.startswith(("Searching PIT", "Checking PIT")):
                text = tr("Подбираем линию пит-лейна…", "Adjusting the pit line…")
            elif label.startswith("Verifying PIT"):
                text = tr("Проверяем исправленную линию…", "Rechecking the fitted pit line…")
            else:
                text = tr("Проверяем покрытие и пит-лейн…", "Checking surface and pit lane…")
        elif app.step == 2:
            text = tr("Проверяем данные машин…", "Checking vehicle data…")
            if "/" in label:
                name = label.split("/")[-1].replace("_", " ").title()
                text = (
                    tr("Повторный расчёт", "Second pass") if app.passes > 1 else tr("Расчёт ИИ", "Calculating AI")
                ) + f"   ·   {done + 1}/{total}   {name}"
            elif label.startswith("Checking the original pit approach"):
                text = tr("Сравниваем торможение на въезде в боксы…", "Comparing pit entry braking…")
            elif label.startswith("Rechecking"):
                text = tr("Проверяем зоны торможения…", "Checking braking zones…")
        elif app.step == 3:
            text = tr("Обновляем DRL и подсказки передач…", "Updating DRL and gear prompts…")
        else:
            text = (
                tr("Записываем новый ZIP…", "Writing the new ZIP…")
                if label.startswith("Writing")
                else tr("Сверяем ZIP и исходные файлы…", "Verifying ZIP and source files…")
            )
        self._text(44, 549, text, 15, SOFT, True, limit=421, tags="progress")
        self._text(562, 549, f"{elapsed // 60:02}:{elapsed % 60:02}", 15, ACCENT, True, "e", tags="progress")
        self._box(44, 570, 518, 4, LINE, radius=2, tags="progress")
        if total and not app.job.pending:
            self._box(44, 570, max(4, 518 * done / total), 4, ACCENT, radius=2, tags="progress")
        else:
            self._box(44 + 203 * (1 + math.sin(self.frame * 0.13)), 570, 112, 4, ACCENT, radius=2, tags="progress")

    def _illustration(self):
        # A decorative section through a bend. It is not a sample track.
        control = [(645, 305), (785, 305), (709, 178), (856, 193), (957, 203), (953, 277), (1016, 200)]
        base = [control[0]]
        for k in (0, 3):
            p = control[k : k + 4]
            for i in range(1, 81):
                t = i / 80
                factors = ((1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t * t * (1 - t), t**3)
                base.append(tuple(sum(a[j] * v for a, v in zip(p, factors)) for j in (0, 1)))

        def lane(d):
            result = []
            for i, (x, y) in enumerate(base):
                a = base[max(0, i - 1)]
                b = base[min(i + 1, len(base) - 1)]
                dx, dy = b[0] - a[0], b[1] - a[1]
                width = d(i) / math.hypot(dx, dy)
                result.append((x - dy * width, y + dx * width))
            return result

        self._line(base, "#122533", 55)
        self._line(base, "#416073", 48)
        self._line(base, "#1b3140", 46)
        for side in (-1, 1):
            kerb = lane(lambda _: side * 19)
            self._line(kerb, "#42667a", 1)
            for i in range(2, 157, 6):
                if (side == 1 and 54 < i < 96) or (side == -1 and (19 < i < 40 or 110 < i < 151)):
                    self._line(kerb[i : i + 3], "#82a7b5", 2.5)
        route = lane(lambda i: 14 * math.cos((i - 24) * math.pi / 52))
        self._line(route, "#1e605d", 7)
        self._line(route, ACCENT, 2.4)
        for i in (27, 79, 132):
            self._dot(*route[i], 5, CARD, ACCENT, 2)
        for i in (0, -1):
            self._dot(*route[i], 3, ACCENT)

    def _map(self, points):
        coords = [(p[0], p[2]) for p in points]
        xs, ys = zip(*coords)
        cx, cy = (max(xs) + min(xs)) * 0.5, (max(ys) + min(ys)) * 0.5
        scale = min(359 / max(1e-6, max(xs) - min(xs)), 147 / max(1e-6, max(ys) - min(ys)))

        def pos(p):
            x, y = p
            return (828 + (x - cx) * scale, 233 - (y - cy) * scale)

        course = [pos(p) for p in coords]
        course.append(course[0])
        self._line(course, "#0a1420", 10)
        self._line(course, "#18564f", 6)
        self._line(course, ACCENT, 3.2)
        x, y = course[0]
        self._dot(x, y, 5, INK, "#101a23", 2)
        if self.home.saved:
            pit = self.home.report["plot"].get("pit_points_m") or ()
            if len(pit) > 1:
                line = [pos((p[0], p[2])) for p in pit]
                self._line(line, BLUE, 2.4)
                drawn = set()
                plot = self.home.report["plot"]
                primary = set(plot.get("pit_on_line", ()))
                for index in sorted(plot.get("pit_faults", ()), key=lambda i: i not in primary):
                    x, y = line[index]
                    if (round(x), round(y)) not in drawn:
                        self._dot(x, y, 2.3, RED if index in primary else GOLD)
                        drawn.add((round(x), round(y)))

    def _side(self):
        app = self.home
        tr = self.tr
        self._box(601, 108, 455, 567, CARD, LINE, 18)
        for i in range(10):
            x = 632 + 44 * i
            self._line([(x, 159), (x, 310)], "#1b2b3b")
        for i in range(4):
            y = 169 + i * 44
            self._line([(621, y), (1037, y)], "#1b2b3b")
            for j in (0, 3, 6, 9):
                x = 632 + j * 44
                self._line([(x - 2, y), (x + 2, y)], "#365062")
                self._line([(x, y - 2), (x, y + 2)], "#365062")
        if app.preview:
            label = app.preview["track"].replace("_", " ").title()
            self._text(628, 136, label, 18, INK, True, limit=278)
            route = app.report["plot"] if app.saved else app.preview["plot"]
            value = f"{route.get('length_m', app.preview['length_m']) / 1000:.3f}"
            self._text(
                1029,
                136,
                (value.replace(".", ",") + " км" if app.lang == "ru" else value + " km"),
                15,
                SOFT,
                True,
                "e",
            )
            points = route["points_m"]
            self._map(points)
            text = (
                tr("Новая траектория   /   Пит-лейн", "New racing line   /   Pit lane")
                if app.saved
                else tr("Исходная траектория", "Original racing line")
            )
            if app.saved and route.get("pit_faults"):
                text = tr("Красный — на линии, жёлтый — запас", "Red for on-line checks, amber for margins")
            self._text(828, 331, text, 13, MUTED, False, "center")
        else:
            self._text(628, 136, tr("Траектория", "Racing line"), 17, SOFT, True)
            self._illustration()
        self._line([(625, 356), (1032, 356)], LINE)
        self._text(628, 389, tr("Этапы расчёта", "Calculation steps"), 19, INK, True)
        pit_note = tr("Покрытие и подбор безопасной линии", "Surface checks and pit line adjustment")
        if not app.fit_pit:
            pit_note = tr("Проверка без подбора новой линии", "Check the authored pit line")
        if app.strict_pit:
            pit_note = tr("Сохранять только после полной проверки", "Save only after full clearance")
        assist = tr("Линия-помощник DRL и передачи", "Racing aid and gear hints")
        assist_note = (tr("Привязка подсказок к поворотам", "Match prompts to the final turns")
                       if app.guidance else tr("Сохранить авторскую разметку", "Keep authored markup"))
        if app.saved:
            pit_note = pit_summary(app.report, tr)
            if info := app.report.get("guidance"):
                drl = info["after"]["main_drl"]
                gears = info["after"]["gear"]
                assist_note = tr(f"Зон DRL на круге — {drl}   ·   Подсказок — {gears}",
                                 f"DRL zones on lap   {drl}   ·   Gear prompts   {gears}")
        rows = [
            (tr("Оптимизация траектории", "Racing line optimization"),
             tr("Расчёт OCP и перенос на трассу", "OCP solve and native gate transfer")),
            (tr("Трасса и пит-лейн", "Track and pit lane"), pit_note),
            (tr("Пересчёт ИИ для всех машин", "Full fleet AI"),
             tr("Торможение, скорости, топливо, шины и ERS", "Braking, speed, fuel, tyres and ERS")),
            (assist, assist_note),
            (tr("Сохранение ZIP", "Save the ZIP"),
             tr("Запись и проверка новой копии", "Write and verify a new copy")),
        ]
        log = (app.report or {}).get("run_log", {})
        failure = log.get("stage") if app.issue and log.get("counts", {}).get("critical") else None
        stopped = run_log.STAGES.get(failure, (0,))[0]
        for i, (name, desc) in enumerate(rows):
            y = 428 + i * 51
            failed = stopped == i + 1
            if failed:
                desc = tr("Остановлено · ", "Stopped · ") + run_log.stage_name(failure, app.lang == "ru")
            active = app.running == "apply" and i == app.step
            done = app.saved or (app.running == "apply" and i < app.step)
            warn = app.saved and (
                (i == 1 and app.report.get("pit_clearance", {}).get("status") != "Passed")
                or (i == 3 and not app.report.get("guidance", {}).get("layer", {}).get("present", True))
            )
            if i < 4:
                self._line([(645, y + 15), (645, y + 36)], "#317267" if done else LINE, 1.5)
            if done and not warn:
                self._dot(645, y, 14, DIM, "#276956")
                self._check(645, y)
            else:
                self._dot(
                    645,
                    y,
                    14,
                    "#46252e" if failed else "#432e24" if warn else DIM if active else FIELD,
                    RED if failed else GOLD if warn else ACCENT if active else "#384b60",
                    1.3,
                )
                self._text(
                    645,
                    y,
                    "!" if failed or warn else str(i + 1),
                    14,
                    RED if failed else GOLD if warn else ACCENT if active else SOFT,
                    True,
                    "center",
                )
            self._text(675, y - 9, name, 16, RED if failed else ACCENT if active else INK, True)
            self._text(675, y + 13, desc, 14, RED if failed else GOLD if warn else MUTED, limit=360)
        if app.running == "apply":
            self._text(1028, 390, f"{app.step + 1} / 5", 14, ACCENT, True, "e")

    def _result(self):
        app = self.home
        tr = self.tr
        data = app.report
        line = data["trajectory"]
        delta = line["laps"]["delta_s"]
        self._text(
            44,
            119,
            tr("ZIP сохранён", "ZIP saved"),
            32,
            INK,
            True,
        )
        self._text(
            44,
            156,
            tr("Траектория, ИИ и подсказки обновлены.", "Racing line, AI and driver aids updated.")
            if data.get("guidance") else tr("Траектория и ИИ обновлены.", "Racing line and AI updated."),
            16,
            MUTED,
        )
        self._box(44, 187, 518, 90, "#10272b", outline="#28534e")
        self._icon(80, 230, "zip", ACCENT)
        self._text(114, 218, app.output.name, 18, INK, True, limit=421)
        self._text(114, 246, str(app.output.parent), 14, SOFT, limit=423)
        stats = [
            (tr("Машин", "Vehicles"), str(len(data["vehicles"]))),
            (tr("Смещено точек круга", "Lap gates shifted"), str(line["gate_validation"]["gates_shifted"])),
            (
                tr("Δ круга по модели", "Model lap change"),
                f"{delta:+.3f}".replace(".", tr(",", ".")) + tr(" с", " s"),
            ),
        ]
        for x, (name, value) in zip((44, 181, 372), stats):
            self._text(x, 317, value, 24, ACCENT if x == 372 else INK, True)
            self._text(x, 348, name, 15, MUTED)
        review = has_warnings(data)
        margin = data.get("pit_clearance", {}).get("diagnosis", {}).get("priority") == "margin"
        heading = tr("Проверка ZIP пройдена", "ZIP verified")
        if review:
            heading = (tr("Проверьте отчёт", "Review the report") if margin
                       else tr("Есть замечания к трассе", "Track warnings"))
        self._box(44, 385, 518, 91, "#242323" if review else CARD, outline="#504235" if review else LINE)
        self._text(
            63,
            411,
            heading,
            17,
            GOLD if review else ACCENT,
            True,
        )
        warning = tr(
            "Проверьте замечания в отчёте перед использованием.", "Review the report before using the package."
        )
        pit = data.get("pit_clearance", {})
        if pit.get("status") == "Rejected":
            locations = pit.get("locations", {})
            if data.get("plot", {}).get("pit_points_m") and (locations.get("sections") or locations.get("tightest")):
                self._button("pit_map", 402, 393, 144, 34, tr("На карте", "Show on map"), app.pit_details,
                             flat="#342b23", fg=GOLD, size=14, stroke="#6b5034")
            if pit.get("diagnosis"):
                warning = pit_summary(data, tr)
            elif not pit["checks"]["steering"]:
                now = f"{pit['curvature']['minimum_radius_m']:.2f}"
                need = f"{pit['curvature']['required_radius_m']:.2f}"
                warning = tr(f"На пит-лейне радиус {now.replace('.', ',')} м при минимуме {need.replace('.', ',')} м.",
                             f"Pit turn radius {now} m. Required minimum {need} m.")
            elif pit["axis"]["body"].get("wall_bad"):
                warning = tr("Проверьте зазор до ограждений пит-лейна.",
                             "Check clearance to pit barriers. See the report.")
            else:
                warning = tr("Проверьте опору колёс и границы пит-лейна.",
                             "Check tyre support and pit lane limits.")
        elif pit.get("status") == "Inconclusive":
            warning = tr("Недостаточно данных для проверки пит-лейна.", "Pit clearance could not be verified.")
        if "pit_map" not in self.visible and data.get("plot", {}).get("guidance"):
            self._button("cue_map", 372, 393, 174, 34, tr("DRL и передачи", "DRL and gears"), app.open_tools,
                         flat="#10272b", fg=ACCENT, size=14, stroke="#28534e")
        self._text(
            63, 444, warning if review else tr("В игре не проверялось.", "No in-game test."), 15, SOFT, limit=476
        )
        self._button("details", 44, 504, 245, 48, tr("Отчёт о расчёте", "View report"), app.details, stroke=LINE)
        self._button("new", 302, 504, 260, 48, tr("Новый расчёт", "Start over"), app.reset, stroke=LINE)
        self._button(
            "reveal",
            44,
            591,
            518,
            56,
            tr("Показать ZIP в папке", "Show ZIP in folder"),
            app.reveal,
            primary=True,
            size=18,
        )
        self._text(
            303,
            671,
            tr("Архив не установлен в игру.", "The ZIP has not been installed."),
            14,
            MUTED,
            False,
            "center",
        )

    def tick(self):
        app = self.home
        state = (app.step, bool(app.job and app.job.publishing), bool(app.job and app.job.pending))
        if state != self.signature:
            self.draw()
        elif app.job and not app.issue:
            self.frame += 1
            self.canvas.delete("progress")
            self._current()

    def draw(self):
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        if w < 100 or h < 100:
            return
        app = self.home
        self.signature = (app.step, bool(app.job and app.job.publishing), bool(app.job and app.job.pending))
        self.s = min(w / 1100, h / 720)
        self.x0 = (w - 1100 * self.s) / 2
        self.y0 = (h - 720 * self.s) / 2
        self.canvas.delete("all")
        self.canvas.configure(cursor="")
        self.visible = set()
        self._header()
        if app.saved:
            self._result()
        else:
            self._inputs()
            self._status()
        self._side()
        for key, btn in self.buttons.items():
            if key not in self.visible:
                btn.place_forget()


def has_warnings(data):
    line = data.get("trajectory", {})
    return (
        data.get("pit_clearance", {}).get("status") != "Passed"
        or not data.get("guidance", {}).get("layer", {}).get("present", True)
        or not line.get("contact", {}).get("all_supported")
        or not all(line.get("after", {}).get("checks", {}).values())
        or bool(data.get("corner_coverage", {}).get("warnings"))
        or bool(data.get("ers_plan", {}).get("generated"))
        or any(d.get("review") for d in data.get("race_distance", {}).get("datasets", ()))
        or bool(data.get("input_erp_policy", {}).get("unverified_crowd_versions"))
    )
