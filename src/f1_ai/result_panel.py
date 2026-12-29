"""Read the last guided calculation without starting a second job."""

import tkinter as tk
from tkinter import ttk

from .charts import ACCENT, BLUE, BOLD, BORDER, FIELD, MUTED, ORANGE, PANEL, SMALL, TITLE
from .driver_report import pit_breakdown, pit_causes, pit_location, pit_summary


class ResultPanel:
    """Pick a measured area or a verified prompt and show its location on the map."""

    def __init__(self, app):
        self.app = app
        self.tr = app.t.choose
        self.form = app.form
        self.rows = []
        self.tabs = []
        self.selected = {}
        self.gears = bool(app.track.guidance and app.track.guidance.get("prompts")
                          and len(app.track.guidance["prompts"]) == len(app.track.gears))
        self.pit = bool(app.report.get("pit_clearance"))
        self.mode = "pit" if app.track.issues or not self.gears else "gears"
        if self.pit and self.gears:
            strip = tk.Frame(self.form, bg=PANEL)
            strip.pack(fill="x", pady=(2, 8))
            for mode, name in (("pit", self.tr("Пит-лейн", "Pit lane")),
                               ("gears", self.tr("DRL и передачи", "DRL and gears"))):
                button = ttk.Button(strip, text=name, command=lambda key=mode: self.render(key))
                button.pack(side="left", fill="x", expand=True, padx=2)
                self.tabs.append((mode, button))
        self.body = tk.Frame(self.form, bg=PANEL)
        self.body.pack(fill="x")
        self.render(self.mode)

    def label(self, text, color=MUTED, *, bold=False):
        tk.Label(self.body, text=text, wraplength=258, anchor="w", justify="left", bg=PANEL,
                 font=BOLD if bold else SMALL, fg=color).pack(fill="x", pady=(3, 5))

    def render(self, mode):
        self.mode = mode
        for key, button in self.tabs:
            button.configure(style="Run.TButton" if key == mode else "TButton")
        for item in self.body.winfo_children():
            item.destroy()
        self.rows.clear()
        if mode == "gears":
            self._prompts()
        elif self.pit:
            self._issues()
        else:
            self.label(self.tr("Подробности на вкладке «Проверки».", "See the Checks tab for details."))
        for item in self.body.winfo_children():
            item.bind("<MouseWheel>", self.app._scroll)
        self.highlight(mode, self.selected.get(mode))
        self.app.form_canvas.yview_moveto(0)

    def row(self, title, action):
        index = len(self.rows)
        item = tk.Button(self.body, text=title, command=lambda: action(index), anchor="w", justify="left",
                         font=BOLD, bg=FIELD, fg=TITLE, activebackground=BORDER, activeforeground=TITLE,
                         relief="flat", borderwidth=0, highlightthickness=1, highlightbackground=PANEL,
                         highlightcolor=BLUE, wraplength=235, padx=10, pady=7, cursor="hand2")
        item.pack(fill="x", pady=2)
        item.bind("<FocusIn>", self.app._ensure_visible)
        item.bind("<Return>", lambda _: item.invoke())
        self.rows.append(item)

    def highlight(self, mode, index):
        self.selected[mode] = index
        if mode != self.mode:
            return
        for i, button in enumerate(self.rows):
            active = i == index
            button.configure(bg=BORDER if active else FIELD, fg=ACCENT if active else TITLE,
                             highlightbackground=ACCENT if active else PANEL)

    def _issues(self):
        data = self.app.report
        pit = data["pit_clearance"]
        good = pit.get("status") == "Passed"
        self.label(pit_summary(data, self.tr), ACCENT if good else ORANGE, bold=True)
        if not good and pit.get("diagnosis"):
            self.label(pit_breakdown(pit, self.tr))
        repair = data.get("pit_correction", {})
        if repair.get("accepted"):
            count = len(repair["proof"]["gates"])
            moved = self.app.t.number(f"{repair['proof']['max_shift_m']:.2f}")
            self.label(self.tr(f"Смещено ворот — {count}. Максимальный сдвиг {moved} м.",
                               f"Adjusted {count} pit gates by up to {moved} m."))
        if self.app.track.issues:
            self.label(self.tr("Расстояние от въезда. Выберите участок, чтобы приблизить его на карте.",
                               "Distances from pit entry. Select a section to zoom in."))
        for item in self.app.track.issues:
            text = pit_location(item, self.tr)
            if "actual" in item:
                radius = self.app.t.number(f"{item['actual']:.2f}")
                text += self.tr(f"   ·   Радиус {radius} м", f"   ·   Radius {radius} m")
                if item.get("margin"):
                    text += self.tr("   ·   только запас", "   ·   margin only")
            else:
                count = item["count"]
                text += self.tr(f"   ·   Точек — {count}", f"   ·   Samples   {count}")
                if causes := pit_causes(item, self.tr):
                    text += "\n" + causes[0].upper() + causes[1:]
            self.row(text, self.app.focus_pit)
        if not good:
            self.label(self.tr("Красный — замечание на линии. Оранжевый — только запас или отклонение. "
                               "Это оценка по модели. Столкновения в игре не проверялись.",
                               "Red marks on-line findings. Amber marks clearance margins or drift only. "
                               "These are model estimates. In-game collisions have not been tested."))

    def _prompts(self):
        aid = self.app.report["guidance"]
        count = aid["after"]["main_drl"]
        prompts = aid["after"]["gear"]
        self.label(self.tr(f"Участков DRL — {count}. Подсказок — {prompts}.",
                           f"DRL sections   {count}. Gear prompts   {prompts}."), ACCENT, bold=True)
        self.label(self.tr("Выберите подсказку. Указаны расстояние от старта и расчётная скорость в повороте. "
                           "В режиме «Авто» передачу выбирает игра.",
                           "Pick a prompt. Distances are from the start. Speeds are estimates for the turn. "
                           "In Auto the game selects the gear."))
        for marker in self.app.track.guidance["prompts"]:
            gear = marker["gear"] or self.tr("Авто", "Auto")
            start = round(marker["start_m"])
            speed = round(marker["apex_kph"])
            self.row(self.tr(f"{start} м    ·    {gear}    ·    {speed} км/ч",
                             f"{start} m    ·    {gear}    ·    {speed} km/h"), self.app.focus_prompt)
