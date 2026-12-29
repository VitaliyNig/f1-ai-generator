"""Desktop review and calculation client. The CLI owns every calculation."""

from pathlib import Path
import queue
import tkinter as tk
from tkinter import filedialog, ttk

from . import __version__, desktop, review
from .catalog import GAMES
from .core.models import DEFAULT_LATERAL, LATERAL_IDS
from .charts import (
    ACCENT,
    BG,
    BLUE,
    BOLD,
    BORDER,
    FIELD,
    FONT,
    MONO,
    MUTED,
    ORANGE,
    PANEL,
    RED,
    SMALL,
    TEXT,
    TITLE,
    CircuitMap,
    Graph,
)
from .cli import load
from .files import fresh_path
from .jobs import diagnostic, write_report
from .history import History
from .ui_text import Words
from .ui_review import translated_rows
from .result_panel import ResultPanel
from .driver_report import map_summary

RESULT_TITLE = "Calculation result"

TITLE_FONT = ("Segoe UI Semibold", 14)
LABEL_FONT = ("Segoe UI Semibold", 9)
PATHS = {
    "package": ("Track ZIP", "zip"),
    "game": ("Game folder", None),
    "csv": ("Telemetry", "csv"),
    "report": ("Profile JSON", "json"),
    "before": ("Baseline", "json"),
    "after": ("Candidate", "json"),
}


def style(root):
    root.configure(background=BG)
    s = ttk.Style(root)
    s.theme_use("clam")
    root.option_add("*TCombobox*Listbox.background", FIELD)
    root.option_add("*TCombobox*Listbox.foreground", TEXT)
    root.option_add("*TCombobox*Listbox.selectBackground", ACCENT)
    root.option_add("*TCombobox*Listbox.selectForeground", BG)
    root.option_add("*TCombobox*Listbox.font", FONT)
    s.configure(
        ".",
        background=PANEL,
        foreground=TEXT,
        font=FONT,
        borderwidth=0,
        bordercolor=BORDER,
        focuscolor=BLUE,
        lightcolor=BORDER,
        darkcolor=BORDER,
        troughcolor=BG,
    )
    for name in ("TEntry", "TCombobox"):
        s.configure(
            name,
            fieldbackground=FIELD,
            foreground=TITLE,
            insertcolor=TITLE,
            background=FIELD,
            padding=(8, 6),
            arrowcolor=TEXT,
            arrowsize=13,
            selectbackground="#355476",
            selectforeground=TITLE,
            borderwidth=1,
        )
        s.map(
            name,
            fieldbackground=[("disabled", PANEL), ("readonly", FIELD)],
            foreground=[("disabled", MUTED), ("readonly", TITLE)],
            bordercolor=[("focus", BLUE)],
            arrowcolor=[("disabled", MUTED), ("active", ACCENT)],
            background=[("active", BORDER)],
        )
    s.configure("TButton", background=FIELD, foreground=TITLE, font=BOLD, padding=(12, 6), anchor="center")
    s.map(
        "TButton",
        background=[("disabled", PANEL), ("pressed", "#344d66"), ("active", "#2c4057")],
        foreground=[("disabled", "#748396")],
    )
    s.configure("Run.TButton", background=ACCENT, foreground=BG, padding=(13, 9))
    s.map(
        "Run.TButton",
        background=[("disabled", FIELD), ("active", "#90f4d7")],
        foreground=[("disabled", MUTED), ("!disabled", BG)],
    )
    s.configure(
        "TCheckbutton",
        font=FONT,
        background=PANEL,
        foreground=TEXT,
        indicatorbackground=FIELD,
        indicatorforeground=BG,
        indicatormargin=(1, 2, 7, 2),
    )
    s.map(
        "TCheckbutton",
        background=[("active", PANEL)],
        foreground=[("disabled", MUTED), ("active", TITLE)],
        indicatorbackground=[("selected", ACCENT), ("!selected", FIELD)],
    )
    s.configure("TNotebook", background=PANEL, borderwidth=0, tabmargins=0)
    s.configure(
        "TNotebook.Tab",
        background=PANEL,
        foreground=MUTED,
        font=BOLD,
        padding=(16, 8),
        borderwidth=0,
        bordercolor=PANEL,
        lightcolor=PANEL,
        darkcolor=PANEL,
    )
    s.map(
        "TNotebook.Tab",
        padding=[("selected", (16, 8)), ("!selected", (16, 8))],
        expand=[("selected", (0, 0, 0, 0))],
    )
    s.map(
        "TNotebook.Tab",
        background=[("selected", FIELD), ("active", FIELD)],
        foreground=[("selected", ACCENT), ("active", TITLE)],
    )
    s.configure(
        "Treeview", background=BG, foreground=TEXT, fieldbackground=BG, rowheight=31, font=FONT, borderwidth=0
    )
    s.configure("Treeview.Heading", foreground=MUTED, background=FIELD, font=LABEL_FONT, padding=7)
    s.map("Treeview", background=[("selected", "#26455c")], foreground=[("selected", TITLE)])
    s.configure(
        "Horizontal.TProgressbar",
        background=ACCENT,
        troughcolor=FIELD,
        bordercolor=FIELD,
        lightcolor=ACCENT,
        darkcolor=ACCENT,
        thickness=4,
    )
    for orient in ("Vertical", "Horizontal"):
        s.configure(orient + ".TScrollbar", background=BORDER, bordercolor=PANEL, troughcolor=PANEL, arrowsize=12)
        s.map(orient + ".TScrollbar", background=[("active", "#425369")])


def label(parent, title, *, fg=TEXT, font=FONT, **options):
    return tk.Label(
        parent, text=title, font=font, bg=parent.cget("bg"), fg=fg, anchor="w", justify="left", bd=0, **options
    )


def box(parent, bg=PANEL, **options):
    return tk.Frame(parent, bg=bg, borderwidth=0, **options)


def combo(parent, variable, values, *, words=None, **options):
    """Keep the CLI value separate from the localized readonly choices."""
    values = tuple(values)
    display = tuple(map(words, values)) if words else values
    if display == values:
        return ttk.Combobox(parent, textvariable=variable, values=values, font=FONT, state="readonly", **options)
    if len(set(display)) != len(display):
        raise ValueError("Duplicate translated choices")
    translated = tk.StringVar(parent, words(variable.get()))
    widget = ttk.Combobox(parent, textvariable=translated, values=display, font=FONT, state="readonly", **options)
    mapping = dict(zip(display, values))

    def show(*_):
        value = words(variable.get())
        if translated.get() != value:
            translated.set(value)

    def commit(*_):
        value = mapping.get(translated.get())
        if value is not None and variable.get() != value:
            variable.set(value)

    trace = variable.trace_add("write", show)
    local = translated.trace_add("write", commit)

    def detach(_):
        variable.trace_remove("write", trace)
        translated.trace_remove("write", local)

    widget.bind("<Destroy>", detach)
    return widget


def vehicle_names(keys, words):
    """Readable vehicle choices, reversibly mapped to solver identities."""
    result = {}
    teams = {
        "redbull": "Red Bull", "toro_rosso": "Racing Bulls", "haas": "Haas",
        "fom_car": "FOM", "f2_car": "F2", "world_car": "World", "mclaren": "McLaren",
    }
    for key in keys:
        left, _, native = key.rpartition(" / ")
        group, _, team = native.replace("_vehicle_package/", "/").partition("/")
        if not team:
            label = key
        else:
            title = teams.get(team, team.replace("_", " ").title())
            if team.startswith("myteam_"):
                title = words.choose("Моя команда", "My Team") + " " + team[7:].title()
            if team.startswith("safety_car"):
                title = words.choose("Пейс-кар", "Safety Car") + " " + team[-1]
            name = group.removesuffix("_package").upper().replace("_", " ").replace("SAFETYCAR", "SC")
            label = name if team == "f2_car" else f"{name} · {title}"
            if left:
                label = left.replace("_", " ").title() + "  /  " + label
        if label in result:
            return {k: k for k in keys}
        result[label] = key
    return result


class Window:
    def __init__(self, root, *, lang="en", guided=None, history=None):
        self.history = history or History()
        self.active_log = None
        self.guided = guided
        self.guided_game = None
        self.panel = None
        self.t = Words(lang)
        self.root = root
        self.job = self.report = None
        self.closing = False
        self.controls = {}
        self.options = {name: {} for name in desktop.ACTIONS}
        self.inputs = {name: tk.StringVar(root) for name in PATHS}
        self.game_id = tk.StringVar(root, next(iter(GAMES)))
        self.mode = tk.StringVar(root, desktop.ACTIONS["inspect"].title)
        self.car = tk.StringVar(root)
        self.vehicle_title = tk.StringVar(root)
        self.vehicle_ids = {}
        self.series = tk.StringVar(root)
        self.status = tk.StringVar(root, self.t("Choose a track ZIP or run the offline benchmark."))
        self.views = {}
        self.build = None
        self.latest_game = None
        self.view_game = None
        style(root)
        root.title(self.t("F1 AI Generator   •   Research preview"))
        root.geometry(f"{min(1320, root.winfo_screenwidth() - 60)}x{min(870, root.winfo_screenheight() - 95)}")
        root.minsize(1000, 665)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(2, weight=1)
        self._header()
        self._paths()
        main = box(root, BG)
        main.grid(row=2, column=0, padx=16, pady=(0, 10), sticky="nsew")
        main.rowconfigure(0, weight=1)
        main.columnconfigure(1, weight=1)
        self._sidebar(main)
        self._workspace(main)
        self.tabs.bind("<<NotebookTabChanged>>", self._indicators)
        self._footer()
        self.inputs["game"].trace_add("write", self._forget_game)
        self.inputs["report"].trace_add("write", self._telemetry_choices)
        self.change_mode()
        root.bind("<Control-l>", lambda _: self.show_log())
        root.bind("<Control-o>", lambda e: self.open_track())
        root.bind("<Control-Return>", lambda e: self.start())
        root.bind("<Escape>", lambda e: self.cancel())
        root.bind("<Control-s>", lambda e: self.save())

    @property
    def operation(self):
        if self.guided and self.mode.get() == RESULT_TITLE:
            return "result"
        return next(key for key, action in desktop.ACTIONS.items() if action.title == self.mode.get())

    def _label(self, parent, title, **options):
        return label(parent, self.t(title), **options)

    def _header(self):
        header = box(self.root, BG)
        header.grid(row=0, column=0, sticky="ew", padx=19, pady=(12, 11))
        brand = tk.Canvas(header, bg=BG, width=36, height=28, highlightthickness=0)
        brand.pack(side="left", padx=(0, 9))
        for i, color in enumerate((ACCENT, "#2a927e", "#26655f")):
            brand.create_line(3, 5 + i * 8, 13 + i * 6, 5 + i * 8, 17 + i * 6, 1 + i * 8, fill=color, width=4)
        self._label(header, "F1 AI Generator", fg=TITLE, font=("Segoe UI Semibold", 16)).pack(side="left")
        self._label(header, f"v{__version__}    /    " + self.t("PREVIEW"), font=LABEL_FONT, fg=MUTED).pack(side="left", padx=15)
        self.detect = ttk.Button(header, text=self.t("Detect game"), command=lambda: self.start("detect"))
        self.detect.pack(side="right")
        self.install = self._label(header, "Game not checked", fg=MUTED)
        self.install.pack(side="right", padx=(10, 14))
        self.game = combo(header, self.game_id, GAMES.keys(), words=lambda k: GAMES[k]["title"], width=9)
        self.game.pack(side="right")
        self.game.bind("<<ComboboxSelected>>", self._forget_game)

    def _paths(self):
        self.paths = box(self.root, PANEL, padx=15, pady=8)
        self.paths.grid(row=1, column=0, padx=16, pady=(0, 10), sticky="ew")
        self.paths.columnconfigure(1, weight=1)
        self.path_widgets = {}
        for key, (title, _) in PATHS.items():
            entry = ttk.Entry(self.paths, textvariable=self.inputs[key], font=FONT)
            browse = ttk.Button(self.paths, text=self.t("Browse"), command=lambda name=key: self.choose(name))
            self.path_widgets[key] = (self._label(self.paths, title, font=BOLD, fg=TEXT), entry, browse)

    def _sidebar(self, parent):
        frame = box(parent, width=316)
        frame.grid(row=0, column=0, sticky="ns", padx=(0, 10))
        frame.grid_propagate(False)
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(1, weight=1)
        top = box(frame, padx=16, pady=13)
        top.grid(row=0, column=0, sticky="ew")
        self._label(top, "CALCULATION", fg=MUTED, font=LABEL_FONT).pack(fill="x", pady=(0, 6))
        actions = [action.title for action in desktop.ACTIONS.values()]
        if self.guided:
            actions.insert(0, RESULT_TITLE)
        self.operation_menu = combo(top, self.mode, actions, words=self.t, width=20)
        self.operation_menu.pack(fill="x")
        self.operation_menu.bind("<<ComboboxSelected>>", self.change_mode)
        self.help = self._label(top, "", fg=MUTED, font=SMALL, wraplength=276)
        self.help.pack(fill="x", pady=(8, 0))
        scroll = box(frame)
        scroll.grid(row=1, column=0, sticky="nsew")
        self.form_canvas = tk.Canvas(scroll, bg=PANEL, highlightthickness=0, width=250, height=110)
        self.form_bar = ttk.Scrollbar(scroll, command=self.form_canvas.yview)

        def display_scroll(first, last):
            self.form_bar.set(first, last)
            if float(first) <= 0.0 and float(last) >= 1.0:
                self.form_bar.pack_forget()
            elif not self.form_bar.winfo_manager():
                self.form_bar.pack(side="right", fill="y")

        self.form_canvas.configure(yscrollcommand=display_scroll)
        self.form_canvas.pack(side="left", fill="both", expand=True)
        self.form_bar.pack(side="right", fill="y")
        self.form = box(self.form_canvas, padx=16)
        win = self.form_canvas.create_window(0, 0, window=self.form, anchor="nw")
        self.form.bind(
            "<Configure>", lambda _: self.form_canvas.configure(scrollregion=self.form_canvas.bbox("all"))
        )
        self.form_canvas.bind("<Configure>", lambda e: self.form_canvas.itemconfigure(win, width=e.width))
        self.form_canvas.bind("<MouseWheel>", self._scroll)
        self.form_canvas.configure(yscrollincrement=18)
        buttons = box(frame, padx=13, pady=12)
        buttons.grid(row=2, column=0, sticky="ew")
        self.cancel_button = ttk.Button(buttons, text=self.t("Cancel"), command=self.cancel, state="disabled")
        self.cancel_button.pack(side="right", padx=(8, 0))
        self.run = ttk.Button(buttons, command=self.start, style="Run.TButton")
        self.run.pack(side="left", fill="x", expand=True)

    def _workspace(self, parent):
        frame = box(parent, BG)
        frame.grid(row=0, column=1, sticky="nsew")
        frame.rowconfigure(1, weight=1)
        frame.columnconfigure(0, weight=1)
        self.cards = []
        cards = box(frame, BG)
        cards.grid(row=0, column=0, sticky="ew", pady=(0, 9))
        for i, caption in enumerate(("Track", "Vehicles", "Checks", "Runtime")):
            cards.columnconfigure(i, weight=1, uniform="metric")
            item = box(cards, PANEL, padx=14, pady=9)
            item.grid(row=0, column=i, sticky="ew", padx=(0, 8 if i < 3 else 0))
            heading = self._label(item, caption, fg=MUTED, font=SMALL)
            heading.pack(fill="x")
            number = self._label(item, "—", fg=ACCENT if not i else TITLE, font=TITLE_FONT)
            number.pack(fill="x")
            self.cards.append((heading, number))
        body = box(frame, PANEL, padx=12, pady=9)
        body.grid(row=1, column=0, sticky="nsew")
        body.columnconfigure(0, weight=1)
        body.rowconfigure(1, weight=1)
        controls = box(body)
        controls.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        controls.columnconfigure(1, weight=1)
        self.result_label = self._label(controls, "Results", font=BOLD, fg=TITLE)
        self.result_label.grid(row=0, column=0, padx=(0, 10))
        self.vehicles = combo(controls, self.vehicle_title, (), width=17)
        self.vehicles.grid(row=0, column=1, sticky="ew", padx=(0, 9))
        self.vehicles.grid_remove()
        self.vehicles.bind("<<ComboboxSelected>>", self.show_vehicle)
        self.report_button = ttk.Button(controls, text=self.t("Save JSON"), command=self.save, state="disabled")
        self.report_button.grid(row=0, column=2, padx=(0, 6))
        self.zip_button = ttk.Button(
            controls, text=self.t("Diagnostic ZIP"), command=lambda: self.save(True), state="disabled"
        )
        self.zip_button.grid(row=0, column=3)
        self.tabs = ttk.Notebook(body)
        self.tabs.grid(row=1, column=0, sticky="nsew")
        self.pages = {}
        for page in ("Track", "Graphs", "Checks", "Details"):
            panel = box(self.tabs, BG)
            self.pages[page] = panel
            self.tabs.add(panel, text=self.t(page))
        track = self.pages["Track"]
        map_controls = box(track, BG, padx=9, pady=6)
        map_controls.pack(side="bottom", fill="x")
        self.show_marks = tk.BooleanVar(self.root, True)
        self.marker_toggle = ttk.Checkbutton(
            map_controls, text=self.t("Brake markers"), variable=self.show_marks, command=self._markers
        )
        self.marker_toggle.pack(side="left")
        self.show_cues = tk.BooleanVar(self.root, True)
        self.cue_toggle = ttk.Checkbutton(map_controls, text=self.t.choose("DRL и передачи", "DRL and gears"),
                                         variable=self.show_cues, command=self._markers)
        self.focus_button = ttk.Button(map_controls, text=self.t.choose("К замечанию", "Next issue"),
                                       command=self.focus_pit)
        self.map_message = self._label(track, "", fg=MUTED, font=SMALL, wraplength=560)
        self.map_message.pack(side="bottom", padx=10, anchor="w")
        track.bind("<Configure>", lambda e: self.map_message.configure(wraplength=max(200, e.width-28)))
        ttk.Button(map_controls, text=self.t("Fit"), width=8, command=lambda: self.track.fit()).pack(side="right")
        self.track = CircuitMap(track, words=self.t)
        self.track.pack(fill="both", expand=True)
        graph = self.pages["Graphs"]
        toolbar = box(graph, BG, padx=12, pady=9)
        toolbar.pack(fill="x")
        self._label(toolbar, "Signal", font=BOLD).pack(side="left", padx=(0, 12))
        self.curves = combo(toolbar, self.series, (), width=22)
        self.curves.pack(side="left")
        self.curves.bind("<<ComboboxSelected>>", self._plot)
        self._label(toolbar, "Hover over a line to read values", fg=MUTED, font=SMALL,
                    wraplength=155).pack(side="right")
        self.graph = Graph(graph, words=self.t)
        self.graph.pack(fill="both", expand=True)
        checks = self.pages["Checks"]
        checks.rowconfigure(0, weight=1)
        checks.columnconfigure(0, weight=1)
        self.table = ttk.Treeview(
            checks, columns=("status", "name", "summary"), show="headings", height=5, selectmode="browse"
        )
        for key, title, size in (("status", "Result", 119), ("name", "Section", 159), ("summary", "Evidence", 340)):
            self.table.heading(key, text=self.t(title), anchor="w")
            self.table.column(key, width=size, anchor="w", minwidth=60, stretch=key == "summary")
        for key, color in (
            ("Passed", ACCENT),
            ("Review", ORANGE),
            ("Failed", RED),
            ("Missing", RED),
            ("Unknown", ORANGE),
            ("Rejected", RED),
            ("Inconclusive", ORANGE),
        ):
            self.table.tag_configure(key, foreground=color)
        self.table.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(checks, command=self.table.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.table.configure(yscrollcommand=scroll.set)
        self.full_note = self._label(checks, "", fg=TITLE, wraplength=560, padx=12, pady=10)
        self.full_note.grid(row=1, column=0, sticky="ew")
        checks.bind("<Configure>", lambda e: self.full_note.configure(wraplength=max(200, e.width - 50)))
        self.table.bind("<<TreeviewSelect>>", self._note)
        details = self.pages["Details"]
        self.details = tk.Text(
            details,
            font=MONO,
            fg=TEXT,
            bg=BG,
            insertbackground=TITLE,
            padx=12,
            pady=12,
            relief="flat",
            height=8,
            width=20,
            wrap="word",
            highlightthickness=0,
            state="disabled",
        )
        bar = ttk.Scrollbar(details, command=self.details.yview)
        bar.pack(side="right", fill="y")
        self.details.configure(yscrollcommand=bar.set)
        self.details.pack(fill="both", expand=True)
        self.welcome = box(body, BG)
        welcome = box(self.welcome, BG)
        welcome.place(relx=0.5, rely=0.48, anchor="center")
        self._label(welcome, "LOCAL WORKSPACE", fg=ACCENT, font=LABEL_FONT).pack(anchor="center")
        self._label(welcome, "Inspect a track or test the solver", fg=TITLE, font=("Segoe UI Semibold", 18)).pack(
            pady=(9, 8)
        )
        note = self._label(
            welcome,
            "Start with a Swofty ZIP. The built-in benchmark works without a game.",
            fg=MUTED,
            wraplength=440,
        )
        note.configure(justify="center")
        note.pack()
        links = box(welcome, BG)
        links.pack(pady=(21, 0))
        ttk.Button(links, text=self.t("Open track"), command=self.open_track, style="Run.TButton").pack(side="left", padx=5)
        ttk.Button(links, text=self.t("Run benchmark"), command=lambda: self.start("benchmark")).pack(side="left", padx=5)
        self.welcome.grid(row=1, column=0, sticky="nsew")

    def show_log(self):
        return self.history.show(self.root, self.t.ru)

    def _footer(self):
        footer = box(self.root, PANEL, padx=17, pady=8)
        footer.grid(row=4, column=0, sticky="ew")
        self.log_button = ttk.Button(footer, text=self.t.choose("Журнал", "Run log"), command=self.show_log)
        self.log_button.pack(side="right", padx=(8, 0))
        self.badge = self._label(footer, "READY", fg=ACCENT, font=LABEL_FONT)
        self.badge.pack(side="left", padx=(0, 14))
        self.message = self._label(footer, "", textvariable=self.status, fg=TEXT)
        self.message.pack(side="left", fill="x", expand=True)
        footer.bind("<Configure>", lambda e: self.message.configure(wraplength=max(340, e.width - 310)))
        self.progress = ttk.Progressbar(self.root, mode="determinate", maximum=100, value=0)
        self.progress.grid(row=3, column=0, sticky="ew")

    def _forget_game(self, *_):
        self.build = None
        self.install.configure(text=self.t("Game not checked"), fg=MUTED)

    def choose(self, name):
        title, suffix = PATHS[name]
        if suffix is None:
            selection = filedialog.askdirectory(parent=self.root, title=self.t("Choose the local game folder"))
        else:
            selection = filedialog.askopenfilename(
                parent=self.root, title=self.t.choose("Выберите файл • ", "Choose ") + self.t(title),
                filetypes=[(self.t(title), "*." + suffix), (self.t("All files"), "*.*")]
            )
        if selection:
            self.inputs[name].set(selection)
            self.path_widgets[name][1].xview_moveto(1)
        return bool(selection)

    def open_track(self):
        if self.job:
            return
        if self.choose("package"):
            self.mode.set(desktop.ACTIONS["inspect"].title)
            self.change_mode()
            self.start()

    def _scroll(self, event):
        if self.form.winfo_reqheight() > self.form_canvas.winfo_height():
            self.form_canvas.yview_scroll(-2 if event.delta > 0 else 2, "units")
        return "break"

    def _ensure_visible(self, event):
        page = self.form_canvas.winfo_height()
        extent = self.form.winfo_reqheight()
        if page < extent:
            top = event.widget.winfo_rooty() - self.form.winfo_rooty()
            end = top + event.widget.winfo_height()
            y = self.form_canvas.canvasy(0)
            if top < y:
                self.form_canvas.yview_moveto(max(0, top - 10) / extent)
            elif end > y + page:
                self.form_canvas.yview_moveto((end - page + 10) / extent)

    def show_guided(self):
        self.guided_game = self.latest_game
        self.mode.set(RESULT_TITLE)
        self.change_mode()

    def change_mode(self, _event=None):
        op = self.operation
        self.panel = None
        if op == "result":
            self.paths.grid_remove()
            self.help.configure(text=self.t.choose(
                "Для нового расчёта выберите другую операцию в меню выше.",
                "Choose a different operation above to run a new calculation.",
            ))
            self.detect.state(["disabled"])
            self.game.state(["disabled"])
            self.cancel_button.pack_forget()
            self.run.configure(command=self.close, text=self.t.choose("Назад", "Back"))
            self.finish(self.guided)
            if self.track.model:
                self.tabs.select(self.pages["Track"])
            self._options()
            return
        self.detect.state(["!disabled"])
        self.game.state(["!disabled"])
        if not self.cancel_button.winfo_manager():
            self.cancel_button.pack(side="right", padx=(8, 0), before=self.run)
        self.run.configure(command=self.start)
        action = desktop.ACTIONS[op]
        self.help.configure(text=self.t(action.help))
        for group in self.path_widgets.values():
            for widget in group:
                widget.grid_remove()
        if action.inputs:
            self.paths.grid()
        else:
            self.paths.grid_remove()
        for row, name in enumerate(action.inputs):
            for col, widget in enumerate(self.path_widgets[name]):
                widget.grid(row=row, column=col, sticky="ew", padx=(0, 12 if col < 2 else 0), pady=3)
        self._options()
        self.form_canvas.yview_moveto(0)

    def variable(self, key, initial=""):
        store = self.options[self.operation]
        if key not in store:
            var = tk.BooleanVar if type(initial) is bool else tk.StringVar
            store[key] = var(self.root, initial)
        return store[key]

    def _option(self, key, title, initial="", choices=None, redraw=False):
        row = box(self.form)
        row.pack(fill="x", pady=3)
        self._label(row, title, font=SMALL).pack(side="left")
        var = self.variable(key, initial)
        if choices:
            ctrl = combo(row, var, choices, words=self.t, width=13)
            if redraw:
                ctrl.bind("<<ComboboxSelected>>", self._options)
        else:
            ctrl = ttk.Entry(row, font=FONT, textvariable=var, width=14)
        ctrl.pack(side="right")
        self.controls[key] = ctrl

    def _heading(self, title):
        self._label(self.form, self.t(title).upper(), fg=MUTED, font=LABEL_FONT, wraplength=263).pack(fill="x", pady=(10, 4))

    def _check(self, key, title, redraw=False):
        ctrl = ttk.Checkbutton(
            self.form, text=self.t(title), variable=self.variable(key, False), command=self._options if redraw else None
        )
        ctrl.pack(fill="x", pady=3)
        self.controls[key] = ctrl

    def _output(self, key, title, *, open_csv=False):
        self._heading(title)
        row = box(self.form)
        row.pack(fill="x", pady=3)
        var = self.variable(key)
        entry = ttk.Entry(row, textvariable=var, font=FONT)

        def choose():
            package = key == "destination"
            path = (
                filedialog.askopenfilename(parent=self.root, title=self.t(title), filetypes=[(self.t("Recorded AI"), "*.csv")])
                if open_csv
                else filedialog.asksaveasfilename(
                    parent=self.root,
                    confirmoverwrite=False,
                    title=self.t("Choose a new ZIP filename" if package else "Name a new folder for the fragments"),
                    defaultextension=".zip" if package else "",
                    filetypes=[(self.t("Track ZIP"), "*.zip")] if package else [(self.t("New folder"), "*")],
                )
            )
            if path:
                var.set(path)
                entry.xview_moveto(1)

        ttk.Button(row, text="…", width=2, command=choose).pack(side="right", padx=(4, 0))
        entry.pack(side="left", fill="x", expand=True)
        self.controls[key] = entry

    def _options(self, _event=None):
        for widget in self.form.winfo_children():
            widget.destroy()
        self.controls.clear()
        op = self.operation
        if op == "result":
            self.panel = ResultPanel(self)
            return
        self.run.configure(text=self.t(desktop.ACTIONS[op].caption))
        if op in ("generate", "profiles", "strategy"):
            game = GAMES[self.game_id.get()]
            if op == "generate":
                self._option("mode", "Data", "measured", ("measured", "geometry"), True)
            geometry = op == "generate" and self.variable("mode").get() == "geometry"
            if geometry:
                self._option("pit_limit_mps", "Pit limit (m/s)")
            self._heading("Vehicles")
            if op != "profiles" and not geometry:
                self._check("complete_roster", "Full roster and safety cars", True)
            if "complete_roster" not in self.controls or not self.variable("complete_roster").get():
                for group in game["classes"]:
                    ctrl = ttk.Checkbutton(
                        self.form, text=group.upper().replace("_", " "), variable=self.variable(group, True)
                    )
                    ctrl.pack(fill="x", pady=1)
                    self.controls[group] = ctrl
                self._option("team", "Team ID (optional)")
            self._heading("Model")
            levels = (
                ("Configured", "auto")
                if op != "profiles" and not geometry
                else ("Configured",)
                if not geometry
                else ("medium",)
            )
            if self.variable("wing", levels[0]).get() not in levels + game["wing_options"]:
                self.variable("wing").set(levels[0])
            self._option("wing", "Wing", levels[0], dict.fromkeys(levels + game["wing_options"]))
            if op == "profiles":
                self._option("fuel", "Fuel (kg)", "0")
                self._option("grip", "Grip scale", "1")
                self._option("model", "Lateral force", DEFAULT_LATERAL, LATERAL_IDS, True)
                if self.variable("model").get() == DEFAULT_LATERAL:
                    self._check("qualifying", "Qualifying ERS")
                else:
                    self._label(
                        self.form,
                        "Experimental main profile. Qualifying and pit analysis use the reference model only.",
                        fg=ORANGE,
                        wraplength=265,
                        font=SMALL,
                    ).pack(fill="x", pady=6)
            self._check("advanced", "Advanced settings", True)
            if self.variable("advanced").get():
                self._option("pressure", "Pressure ratio")
                if op == "profiles" and self.variable("model").get() == DEFAULT_LATERAL:
                    self._heading("Pit sensitivity in m/s")
                    for key, title in (("pit_cap", "Limit"), ("pit_entry", "Entry"), ("pit_exit", "Exit")):
                        self._option(key, title)
            if op in ("generate", "strategy"):
                self._check("write_fragments", "Save native fragments", True)
                if self.variable("write_fragments").get():
                    self._output("directory", "New folder")
        elif op == "trajectory":
            self._option("backend", "Solver", "auto", ("auto", "casadi", "fallback"))
            self._option("fuel", "Fuel (kg)", "40")
            self._check("transfer", "Test native gate transfer")
            self._check("refine_wing", "Re-evaluate downforce")
            self._heading("Optional limits")
            self._option("mesh", "Mesh intervals")
            self._option("ipopt_seconds", "IPOPT time (s)")
        elif op == "pit-audit":
            self._heading("Tracking envelope")
            self._check("fit_pit", "Preview automatic pit adjustment", True)
            if self.variable("fit_pit").get():
                note = self.t.choose(
                    "Проверка как на главном экране. Включены исправление стыков, городская ширина, штатное рулевое управление и твёрдое покрытие. ZIP не записывается.",
                    "Same settings as on the home screen. Includes junction repair, street width, original steering and paved shoulders. No ZIP is written.",
                )
            else:
                self._option("tracking_tier", "Width tier", "street_narrow", ("street_narrow", "narrow", "standard"))
                self._option("steering", "Steering", "DONOR", ("DONOR", "VERY_HIGH"))
                self._option("shoulder", "Shoulder", "PAVED", ("PAVED", "ONE_WHEEL"))
                self._check("repair_pit", "Preview entry and yield repair")
                note = "Red points show failed checks. VERY_HIGH tests a steering scenario without changing any car."
            self._label(self.form, note, fg=ORANGE, wraplength=265, font=SMALL).pack(fill="x", pady=6)
        elif op == "export":
            self._heading("Permitted changes")
            self._check("repair_pit", "Repair pit entry and yield")
            self._check("repair_zones", "Adjust braking coverage")
            self._check("align_controllers", "Align local controllers")
            self._check("require_pit_clearance", "Require paved pit clearance")
            self._heading("Output")
            self._check("write_package", "Write a new ZIP", True)
            if self.variable("write_package").get():
                self._output("destination", "New ZIP file")
                self.run.configure(text=self.t("Export package"))
                note = "Use a fresh filename. Controller data from a local game must stay private."
            else:
                note = "Verification only. Inputs up to 2 GiB can be checked in memory."
            self._label(self.form, note, fg=ORANGE, wraplength=265, font=SMALL).pack(fill="x", pady=6)
        elif op == "native-reference":
            self._heading("Installed data")
            choices = ("Eight tracks", "All tracks", *GAMES[self.game_id.get()]["reference_layouts"])
            self._option("reference_track", "Layout", "Eight tracks", choices, True)
            self._option("repeats", "QSS repeats", "3", ("3", "5", "10", "20"))
            self._check("all_teams", "All 22 race vehicles", True)
            self._check("include_partial", "Review partial 3D surfaces")
            track = self.variable("reference_track").get()
            count = {"All tracks": len(choices) - 2, "Eight tracks": 8}.get(track, 1)
            total = count * (22 if self.variable("all_teams").get() else 5)
            self._label(
                self.form,
                self.t.choose(
                    f"Пар «машина и трасса» — {total}. Для каждой проверяются два типа шин и три модели сил. Большие прогоны занимают десятки минут.",
                    f"{total} vehicle and layout pairs. Each includes two compounds and three force models. Large runs can take tens of minutes.",
                ),
                fg=MUTED,
                wraplength=265,
                font=SMALL,
            ).pack(fill="x", pady=6)
            self._label(
                self.form,
                "Missing surfaces and unmatched inputs stay separate. Check the report before drawing conclusions.",
                fg=ORANGE,
                wraplength=265,
                font=SMALL,
            ).pack(fill="x", pady=4)
        elif op == "experiment":
            self._option("model", "Lateral force", DEFAULT_LATERAL, LATERAL_IDS)
            self._option("repeats", "Timed runs", "3", ("3", "5", "10", "20"))
            self._label(
                self.form,
                "Review each physical discrepancy. Run the other model with the same repeat count, save both reports and use Compare versions.",
                fg=MUTED,
                wraplength=265,
                font=SMALL,
            ).pack(fill="x", pady=6)
        elif op == "telemetry":
            self._option("format", "CSV format", "aligned", ("aligned", "ai"), True)
            self._heading("Profile vehicle")
            pick = combo(self.form, self.variable("car"), (), width=15)
            pick.pack(fill="x")
            self.controls["car"] = pick
            self._telemetry_choices()
            if self.variable("format").get() == "ai":
                self._output("validation", "Validation CSV (optional)", open_csv=True)
                self._check("calibrate", "Test offset on validation session")
                note = "AI cohort in km/h. A separate recorded session is required to test the offset. No changes are applied."
            else:
                note = "Aligned lap in metres and m/s. Use distance_m and speed_mps columns."
            self._label(self.form, note, fg=MUTED, wraplength=265, font=SMALL).pack(fill="x", pady=6)
        else:
            self._heading("Output")
            self._label(
                self.form,
                "Read-only report. Save the full JSON locally or create a compact diagnostic ZIP.",
                fg=MUTED,
                wraplength=260,
                font=SMALL,
            ).pack(fill="x", pady=5)

        def bind_scroll(widget):
            widget.bind("<MouseWheel>", self._scroll)
            if isinstance(widget, (ttk.Entry, ttk.Button, ttk.Checkbutton)):
                widget.bind("<FocusIn>", self._ensure_visible, add="+")
            for child in widget.winfo_children():
                bind_scroll(child)

        bind_scroll(self.form)

    def _telemetry_choices(self, *_):
        if self.operation != "telemetry" or "car" not in self.controls:
            return
        try:
            values = sorted(load(Path(self.inputs["report"].get())).get("profiles", {}))
        except (OSError, ValueError, TypeError, AttributeError):
            values = []
        self.controls["car"].configure(values=values)
        if self.variable("car").get() not in values:
            self.variable("car").set(values[0] if values else "")

    def fields(self):
        state = {k: v.get().strip() for k, v in self.inputs.items()}
        state.update({k: var.get() for k, var in self.options[self.operation].items() if k in self.controls})
        state["game_id"] = self.game_id.get()
        if self.operation in ("profiles", "generate", "strategy") and not state.get("complete_roster"):
            state["classes"] = [c for c in GAMES[state["game_id"]]["classes"] if state.get(c)]
            if not state["classes"]:
                raise ValueError("Select at least one vehicle class.")
        return state

    def notify(self, badge, message, color=ACCENT):
        self.badge.configure(text=self.t.status(badge), fg=color)
        self.status.set(self.t.detail(message)[:440])

    def _active(self, active):
        def lock(widget):
            if isinstance(widget, (ttk.Button, ttk.Checkbutton, ttk.Entry)):
                widget.state(["disabled"] if active else ["!disabled"])
            for child in widget.winfo_children():
                lock(child)

        for widget in (self.form, self.paths, self.game, self.operation_menu, self.detect, self.run):
            lock(widget)
        self.cancel_button.configure(state="normal" if active else "disabled")
        for button in (self.report_button, self.zip_button):
            button.configure(state="normal" if self.report and not active else "disabled")

    def start(self, forced=None):
        if self.job or self.closing or self.operation == "result":
            return
        if forced == "benchmark":
            self.mode.set(desktop.ACTIONS["benchmark"].title)
            self.change_mode()
        if forced == "detect" and not self.inputs["game"].get() and not self.choose("game"):
            return
        operation = forced or self.operation
        fields = {}
        try:
            if operation == "detect":
                fields = dict(game=self.inputs["game"].get().strip(), game_id=self.game_id.get())
            else:
                fields = self.fields()
            args = desktop.command(operation, fields, build=self.build)
            self.job = desktop.ChildJob(args)
        except (ValueError, KeyError, OSError) as exc:
            self.history.problem(operation, "setup", exc, package=fields.get("package"), game=fields.get("game"))
            self.notify("CHECK INPUT", exc, ORANGE)
            return
        self.latest_game = fields.get("game") or None
        self.active_log = self.history.begin(operation, package=fields.get("package"), game=self.latest_game)
        self.active_op = operation
        self._active(True)
        self.welcome.grid_remove()
        self.progress.configure(mode="indeterminate")
        self.progress.start(14)
        self.notify("RUNNING", self.t(desktop.ACTIONS[operation].caption) + "…")
        self.root.after(70, self.poll)

    def poll(self):
        while self.job is not None:
            try:
                entry = self.job.events.get_nowait()
            except queue.Empty:
                self.root.after(85, self.poll)
                return
            if isinstance(entry, desktop.Result):
                self.job = None
                self.progress.stop()
                self.progress.configure(mode="determinate", value=100 if entry.code in (0, 1, 3) else 0)
                self._active(False)
                if self.closing:
                    self.root.destroy()
                    return
                self.finish(entry)
                return
            if entry.get("event") != "progress":
                continue
            self.history.progress(self.active_log, entry)
            count, total = entry["done"], entry["total"]
            if total:
                self.progress.stop()
                self.progress.configure(mode="determinate", value=100 * count / total)
            if entry["publishing"]:
                self.cancel_button.configure(state="disabled")
            if not self.job.pending:
                prefix = f"{count} / {total}    " if total > 1 else ""
                self.notify("WRITING" if entry["publishing"] else "RUNNING", prefix + self.t.progress(entry["label"]))

    def finish(self, result):
        data = result.data
        if self.active_log:
            self.history.finish(self.active_log, data)
            self.active_log = None
        self.report = data
        self.view_game = self.guided_game if result is self.guided else self.latest_game
        if info := review.build_info(data):
            self.build = info
            caps = info["capabilities"]
            known = info["version"] != "unknown"
            self.install.configure(
                text=f"{GAMES[info['game']]['title']}  {self.t(info['version'])}    /    " +
                self.t.choose(f"Функций — {len(caps)}", f"{len(caps)} capabilities"),
                fg=ACCENT if known else ORANGE,
            )
        name = data.get("operation", getattr(self, "active_op", "inspect"))
        guided = name == "apply"
        if guided:
            name = "export"
        section = self.t(desktop.GUIDED.title if guided else desktop.ACTIONS[name].title)
        if data.get("track"):
            section += "   /   " + data["track"][:18].replace("_", " ").title()
        self.result_label.configure(text=section)
        self.report_button.configure(state="normal")
        self.zip_button.configure(state="normal")
        self.welcome.grid_remove()
        self.details.configure(state="normal")
        self.details.delete("1.0", "end")
        self.details.configure(state="disabled")
        self.track.set(data)
        has_map = self.track.model is not None
        self.tabs.tab(self.pages["Track"], state="normal" if has_map else "disabled")
        note = ("Verified ZIP  /  Applied route" if guided and data.get("trajectory", {}).get("applied")
                else "Candidate for review only" if data.get("candidate_m")
                else "Markers outside the main route have no main distance.")
        self.map_message.configure(text=self.t(note))
        self.cue_toggle.pack_forget()
        self.focus_button.pack_forget()
        if self.track.issues:
            self.focus_button.pack(side="right", padx=(0, 7))
        if self.track.guidance:
            self.cue_toggle.pack(side="left", after=self.marker_toggle, padx=(8, 0))
        keys = sorted(review.vehicle_rows(data))
        self.vehicle_ids = vehicle_names(keys, self.t)
        self.vehicles.configure(values=list(self.vehicle_ids), state="readonly")
        if keys:
            self.vehicles.grid()
        else:
            self.vehicles.grid_remove()
        self.car.set(self.car.get() if self.car.get() in keys else (keys[0] if keys else ""))
        self.vehicle_title.set(next((title for title, key in self.vehicle_ids.items() if key == self.car.get()), ""))
        self.table.delete(*self.table.get_children())
        self.full_note.configure(text="")
        for state, section, desc in translated_rows(data, self.t):
            self.table.insert("", "end", values=(self.t.status(state), section, desc), tags=(state,))
        children = self.table.get_children()
        if children:
            self.table.selection_set(children[0])
            self.table.see(children[0])
        self.show_vehicle()
        if result.code == 130:
            self.notify("CANCELLED", "Calculation cancelled at the next safe checkpoint.", ORANGE)
        elif data.get("error"):
            self.notify("FAILED", data["error"], RED)
        elif name == "export" and data.get("export_blocked"):
            self.notify("BLOCKED", data["export_blocked"], RED)
        elif name == "pit-audit" and result.code == 3:
            self.notify("REJECTED", "Review pit checks and red marks on Track. No files were changed.", ORANGE)
        elif (name == "export" and data.get("export")
              and data.get("pit_clearance", {}).get("status") in ("Rejected", "Inconclusive")):
            title = "Archive checked in memory" if data["export"]["verification_only"] else "New archive verified"
            self.notify(
                "REVIEW", self.t.choose(
                    self.t(title) + ". " + ("Остались замечания к пит-лейну." if
                    data["pit_clearance"]["status"] == "Rejected" else "Пит-лейн не проверен."),
                    title + ". Pit clearance " + data["pit_clearance"]["status"].lower() + "."), ORANGE
            )
        elif result.code == 3:
            self.notify("REJECTED", "One or more line checks failed. The original route remains in place.", ORANGE)
        elif result.code:
            self.notify("REVIEW", "At least one check failed. See the Checks tab.", RED)
        elif name == "detect" and data.get("version") == "unknown":
            self.notify(
                "UNKNOWN BUILD",
                "The installation is unverified. Only supported read-only operations are available.",
                ORANGE,
            )
        else:
            title = desktop.ACTIONS[name].title
            if name == "export":
                title = "Verification only" if data["export"]["verification_only"] else "New package verified"
            scope = data.get("status", "Complete")
            notices = len(data.get("warnings", []))
            noun = "notice" if notices == 1 else "notices"
            suffix = f"    /    {notices} {noun} in Checks" if notices else ""
            if notices and self.t.ru:
                suffix = f"    /    Замечаний на вкладке «Проверки» — {notices}"
            elapsed = self.t.quantity(f"{data.get('elapsed_s', 0):.2f} s")
            self.notify(
                self.t.status(scope).upper(),
                f"{self.t(title)}    /    {elapsed}" + suffix,
                ORANGE if notices or scope in ("Review", "Inconclusive") else ACCENT,
            )
        tab = (
            "Checks"
            if data.get("error")
            or name in ("detect", "benchmark", "experiment", "compare", "export", "native-reference", "pit-audit")
            else (
                "Graphs"
                if self.views and name not in ("optimize", "trajectory")
                else "Track"
                if has_map
                else "Checks"
            )
        )
        self.tabs.select(self.pages[tab])

    def _indicators(self, _event=None):
        if not self.report:
            return
        if self.report.get("operation") == "apply" and self.tabs.select() == str(self.pages["Track"]):
            rows = map_summary(self.report, self.t)
            for (caption, value), (name, number, status) in zip(self.cards, rows, strict=True):
                caption.configure(text=name)
                value.configure(text=number, fg=ORANGE if status is False else ACCENT if status else TITLE)
            return
        rows = review.indicators(self.report, self.car.get())
        for i, ((caption, value), (name, number)) in enumerate(zip(self.cards, rows)):
            caption.configure(text=self.t(name))
            value.configure(text=self.t.quantity(number), fg=TITLE if i else ACCENT)

    def show_vehicle(self, _event=None):
        if not self.report:
            return
        if _event is not None and self.vehicle_title.get() in self.vehicle_ids:
            self.car.set(self.vehicle_ids[self.vehicle_title.get()])
        car = self.car.get()
        self._indicators()
        self.views = {chart.title: chart for chart in map(self.t.chart, review.charts(self.report, car))}
        titles = list(self.views)
        self.curves.configure(values=titles)
        self.series.set(self.series.get() if self.series.get() in titles else (titles[0] if titles else ""))
        if not titles and self.tabs.select() == str(self.pages["Graphs"]):
            self.tabs.select(self.pages["Track" if self.track.model else "Checks"])
        self.tabs.tab(self.pages["Graphs"], state="normal" if titles else "disabled")
        self._plot()
        self.details.configure(state="normal")
        self.details.delete("1.0", "end")
        content = review.details(self.report, car)
        if self.t.ru:
            content = content.replace("Preview truncated. Save the full local JSON to inspect all fields.",
                                      "Показана часть отчёта. Сохраните JSON, чтобы прочитать все поля.")
        self.details.insert("1.0", content)
        self.details.configure(state="disabled")
        self.details.yview_moveto(0)

    def _note(self, _event=None):
        selected = self.table.selection()
        if selected:
            self.full_note.configure(text=self.table.item(selected[0], "values")[2])

    def _plot(self, _event=None):
        self.graph.set(self.views.get(self.series.get()))

    def focus_pit(self, index=None):
        if not self.track.issues:
            return
        self.tabs.select(self.pages["Track"])
        self.map_message.configure(text=self.track.focus_pit(index))
        if self.panel:
            if self.panel.mode != "pit":
                self.panel.render("pit")
            self.panel.highlight("pit", self.track.issue_index)

    def focus_prompt(self, index):
        self.tabs.select(self.pages["Track"])
        self.show_cues.set(True)
        self._markers()
        self.map_message.configure(text=self.track.focus_prompt(index))
        if self.panel:
            self.panel.highlight("gears", index)

    def _markers(self):
        self.track.show_marks = self.show_marks.get()
        self.track.show_cues = self.show_cues.get()
        self.track.redraw()

    def cancel(self):
        if self.job:
            try:
                if self.job.cancel():
                    self.cancel_button.configure(state="disabled")
                    self.notify(
                        "CANCELLING", "Waiting for the running calculation to reach a safe checkpoint…", ORANGE
                    )
            except OSError as exc:
                self.notify("SIGNAL ERROR", exc, RED)

    def close(self):
        if self.job is None:
            self.root.destroy()
        else:
            self.closing = True
            self.cancel()

    def save(self, compact=False):
        if self.job or not self.report:
            return
        suffix = ".zip" if compact else ".json"
        path = filedialog.asksaveasfilename(
            parent=self.root,
            title=self.t("Save redacted diagnostic" if compact else "Save private local report"),
            defaultextension=suffix,
            confirmoverwrite=False,
            filetypes=[(self.t("Diagnostic ZIP" if compact else "Local JSON"), "*" + suffix)],
        )
        if not path:
            return
        try:
            dest = fresh_path(path, game=self.view_game)
            if self.inputs["game"].get():
                fresh_path(dest, game=self.inputs["game"].get())
            if dest.suffix.lower() != suffix:
                raise ValueError(f"Choose a new {suffix} filename.")
            (diagnostic if compact else write_report)(dest, self.report)
            self.notify(
                "SAVED",
                "Review the diagnostic ZIP before sharing." if compact else "Keep the detailed JSON private.",
            )
        except (OSError, ValueError) as exc:
            self.notify("SAVE FAILED", exc, RED)


def main(package=None):
    from .quick_start import Home

    root = tk.Tk()
    Home(root, package=package)
    root.mainloop()


if __name__ == "__main__":
    main()
