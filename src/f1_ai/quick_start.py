"""Guided, local desktop workflow. One process owns the entire apply transaction."""

from dataclasses import asdict
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox

from . import desktop, drop, run_log
from .history import History
from .catalog import GAMES, operation
from .files import fresh_path, suggested_zip
from .home_view import Dashboard
from .jobs import write_report
from .ui_text import Words, language, remember_language


def _stage(event):
    stage = event.get("stage")
    # Fleet inputs, energy and surface data are also read during preparation.
    # Only use unambiguous checkpoints to advance the five-step indicator.
    if stage in ("pit", "pit_fit", "controls", "brakes", "vp", "corners", "guidance", "resources",
                 "write", "verify", "publish"):
        return run_log.STAGES[stage][0] - 1
    label = event.get("label", "")
    if label.startswith(("Writing verified", "Checking output", "Publishing verified", "Complete")):
        return 4
    if label.startswith("Updating DRL"):
        return 3
    if "/" in label or label.startswith(
        ("Rechecking braking", "Vehicle calculations", "Preparing controllers", "Checking the source archive")
    ):
        return 2
    if label.startswith(
        (
            "Building grids",
            "Reading PIT",
            "Body and wheel",
            "Checking TS",
            "Comparing the original",
            "PIT clearance",
            "Checking PIT",
            "Searching PIT",
            "Verifying PIT",
        )
    ):
        return 1
    return 0


class Home:
    def __init__(self, root, package=None, *, scan=True):
        self.root = root
        self.lang = language()
        self.history = History()
        self.active_log = None
        self.fit_pit = self.guidance = True
        self.strict_pit = False
        self.game_id = next(iter(GAMES))
        self.game = None
        self.games = ()
        self.pending_scan = False
        self.scan_id = 0
        self.scans = queue.SimpleQueue()
        self.package = None
        self.output = None
        self.custom_output = False
        self.preview = None
        self.report = None
        self.issue = None
        self.game_error = None
        self.job = None
        self.running = ""
        self.closing = False
        self.tools = None
        self.step = self.passes = 0
        self.event = {}
        self.started = 0.0
        self.drops = False
        root.title("F1 AI Generator")
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.view = Dashboard(self)
        root.bind("<Control-l>", lambda _: self.show_log())
        root.bind("<Control-o>", lambda _: self.select_package())
        root.bind("<Control-v>", lambda _: self.paste())
        root.bind("<Control-Return>", lambda _: self.start())
        root.bind("<Control-s>", lambda _: self.save())
        root.bind("<Escape>", lambda _: self.cancel())
        root.bind("<F1>", lambda _: self.open_tools())
        try:
            self.drops = drop.register(root, self.open_package)
        except (AttributeError, OSError, tk.TclError):
            self.drops = False
        if scan:
            self.find_game()
        if package is not None:
            self.open_package(Path(package))
        self.draw()
        self.timer = root.after(90, self.poll)

    def tr(self, ru, en):
        return ru if self.lang == "ru" else en

    def show_log(self):
        return self.history.show(self.root, self.lang == "ru")

    def _record_problem(self, action, stage, error):
        self.history.problem(action, stage, error, package=self.package, game=self.game.root if self.game else None)

    def change_language(self):
        self.lang = "en" if self.lang == "ru" else "ru"
        remember_language(self.lang)
        self.draw()

    def draw(self):
        self.view.draw()

    @property
    def saved(self):
        return bool(
            self.report
            and desktop.applied(self.report)
            and not (self.issue and self.issue[0] == "missing")
        )

    @property
    def ready(self):
        return bool(
            not self.job and not self.pending_scan and self.preview and self.game and self.output and not self.saved
        )

    def find_game(self, path=None):
        if self.running == "apply" or self.saved:
            return
        self.scan_id += 1
        token, game_id = self.scan_id, self.game_id
        self.pending_scan = True
        self.game_error = None
        self.game = None

        def worker():
            try:
                rows = (operation(game_id, "probe")(path),) if path else operation(game_id, "discover")()
                self.scans.put((token, rows, None))
            except Exception as error:
                self.scans.put((token, (), str(error)))

        threading.Thread(target=worker, daemon=True, name="local-game-check").start()
        self.draw()

    def _detected(self, token, rows, error):
        if token != self.scan_id:
            return
        self.pending_scan = False
        self.games = tuple(row for row in rows if row.compatible)
        self.game = self.games[0] if len(self.games) == 1 else None
        self.game_error = error or ("unsupported" if rows and not self.games else None)
        if not self.games:
            if error:
                self._record_problem("discover", "game", error)
            else:
                item = self.history.begin("discover")
                self.history.finish(item, dict(status="Review", installations=[]))
        self._suggest()
        self.draw()

    def settings(self):
        if self.job or self.closing or self.saved:
            return
        from .home_view import ACCENT, BG, CARD, FIELD, INK, SOFT

        tr = self.tr
        dialog = tk.Toplevel(self.root, bg=BG)
        dialog.transient(self.root)
        dialog.title(tr("Параметры расчёта", "Calculation settings"))
        dialog.resizable(False, False)
        tk.Label(dialog, text=dialog.title(), bg=BG, fg=INK, font=("Segoe UI Semibold", 16)).pack(
            anchor="w", padx=24, pady=(18, 12)
        )
        choices = [
            ("fit_pit", tr("Исправлять линию пит-лейна", "Adjust the pit line"),
             tr("Применять сдвиги только после повторной проверки. Стены и границы останутся на месте.",
                "Use only changes that pass a second check. Walls and lane limits stay in place.")),
            ("guidance", tr("Обновлять линию-помощник и подсказки передач", "Update the racing aid and gear hints"),
             tr("Пересчитать участки DRL и привязать подсказки к новым зонам торможения. Выключите для сохранения авторской разметки.",
                "Rebuild DRL intervals and align hints with the new braking zones. Turn off to keep authored markup.")),
            ("strict_pit", tr("Не сохранять ZIP при замечаниях к пит-лейну", "Require pit clearance before saving"),
             tr("Если останутся замечания или проверка недоступна, расчёт остановится до записи ZIP.",
                "If issues remain or the check is unavailable, stop before writing the ZIP.")),
        ]
        values = {}
        for key, title, note in choices:
            values[key] = tk.BooleanVar(dialog, getattr(self, key))
            row = tk.Frame(dialog, bg=CARD)
            row.pack(fill="x", padx=24, pady=4)
            tk.Checkbutton(row, text=title, variable=values[key], anchor="w", bg=CARD, fg=INK, cursor="hand2",
                           activebackground=CARD, activeforeground=ACCENT, selectcolor=FIELD, highlightthickness=0,
                           font=("Segoe UI Semibold", 11)).pack(fill="x", padx=14, pady=(10, 0))
            tk.Label(row, text=note, bg=CARD, fg=SOFT, justify="left", anchor="w",
                     font=("Segoe UI", 10), wraplength=440).pack(fill="x", padx=(38, 22), pady=(2, 13))

        def accept():
            for key, variable in values.items():
                setattr(self, key, variable.get())
            dialog.destroy()
            self.draw()

        bar = tk.Frame(dialog, bg=BG)
        bar.pack(fill="x", padx=24, pady=18)
        for text, command, bg, fg in [(tr("Готово", "Done"), accept, ACCENT, BG),
                                      (tr("Отмена", "Cancel"), dialog.destroy, FIELD, INK)]:
            tk.Button(bar, text=text, command=command, bg=bg, fg=fg, bd=0, relief="flat", padx=20, pady=8,
                      cursor="hand2", font=("Segoe UI Semibold", 10)).pack(side="right", padx=(8, 0))
        dialog.bind("<Escape>", lambda _: dialog.destroy())
        dialog.bind("<Return>", lambda _: accept())
        dialog.grab_set()
        return dialog

    def select_game(self):
        if self.running == "apply" or self.saved:
            return

        def choose(item):
            self.scan_id += 1
            self.game = item
            self.pending_scan = False
            self.game_error = None
            self._suggest()
            self.draw()

        def browse():
            path = filedialog.askdirectory(
                parent=self.root,
                mustexist=True,
                title=self.tr("Папка с F1_25.exe", "Directory containing F1_25.exe"),
                initialdir=str(self.game.root) if self.game else None,
            )
            if path:
                self.find_game(Path(path))

        if getattr(self, "game_menu", None):
            self.game_menu.destroy()
        menu = self.game_menu = tk.Menu(self.root, tearoff=False, font=("Segoe UI", 10))
        for item in self.games:
            menu.add_command(label=str(item.root), command=lambda item=item: choose(item))
        if self.games:
            menu.add_separator()
        menu.add_command(label=self.tr("Выбрать папку…", "Choose folder…"), command=browse)
        menu.add_command(label=self.tr("Повторить поиск", "Search again"), command=self.find_game)
        widget = self.view.buttons["game"]
        try:
            menu.tk_popup(widget.winfo_rootx(), widget.winfo_rooty() + widget.winfo_height())
        finally:
            menu.grab_release()

    def _suggest(self):
        if not self.package or self.custom_output or self.saved or self.running == "apply":
            return
        try:
            self.output = suggested_zip(self.package, self.game.root if self.game else None)
        except (OSError, ValueError) as error:
            self.output = None
            self.issue = ("path", str(error))
            self._record_problem("apply", "paths", error)

    def select_package(self):
        if self.job or self.closing:
            return
        path = filedialog.askopenfilename(
            parent=self.root,
            title=self.tr("Выберите архив трассы", "Open track package"),
            filetypes=[(self.tr("Трасса Swofty", "Swofty track"), "*.zip *.swoftyaddon"), ("ZIP", "*.zip")],
        )
        if path:
            self.open_package(Path(path))

    def paste(self):
        try:
            value = self.root.clipboard_get().strip().strip('"')
        except tk.TclError:
            return
        if value and "\n" not in value:
            self.open_package(Path(value))

    def open_package(self, path):
        if self.job or self.closing:
            return
        if self.root.grab_current() is not None:
            return
        if not path or path.suffix.casefold() not in (".zip", ".swoftyaddon") or not path.is_file():
            if self.saved:
                return
            self.reset()
            self.issue = ("input", "")
            self._record_problem("validate", "package", "Choose one Swofty track ZIP.")
            self.draw()
            return
        self.report = self.issue = self.preview = None
        self.package = path.absolute()
        self.custom_output = False
        self._suggest()
        self.run("validate")

    def choose_output(self):
        if not self.preview or self.job or self.saved:
            return
        path = filedialog.asksaveasfilename(
            parent=self.root,
            title=self.tr("Сохранить новый ZIP как", "Save new ZIP as"),
            defaultextension=".zip",
            initialfile=self.output.name if self.output else None,
            initialdir=self.output.parent if self.output else None,
            filetypes=[("ZIP", "*.zip")],
            confirmoverwrite=False,
        )
        if not path:
            return
        try:
            self._check_path(Path(path))
            self.output = Path(path).absolute()
            self.custom_output = True
            self.issue = None
        except (ValueError, OSError) as exc:
            self.custom_output = True
            self.output = None
            self.issue = ("path", str(exc))
            self._record_problem("apply", "paths", exc)
        self.draw()

    def _check_path(self, path):
        if path.suffix.casefold() != ".zip" or not path.parent.is_dir() or not os.access(path.parent, os.W_OK):
            raise ValueError("Choose a writable folder and a new ZIP filename")
        fresh_path(path, game=self.game.root if self.game else None)

    def start(self):
        if not self.ready or self.closing:
            return
        self.report = self.issue = None
        self._suggest()
        try:
            if not self.output:
                raise ValueError("Choose an output path")
            self._check_path(self.output)
        except (OSError, ValueError) as error:
            self.issue = ("path", str(error))
            self._record_problem("apply", "paths", error)
            self.draw()
            return
        self.run("apply")

    def run(self, action):
        fields = dict(
            package=self.package,
            game_id=self.game_id,
            game=self.game.root if self.game else "",
            destination=self.output,
            keep_pit_line=not self.fit_pit,
            keep_guidance=not self.guidance,
            require_pit_clearance=self.strict_pit,
            source_sha256=self.preview["package_sha256"] if action == "apply" else "",
        )
        try:
            args = desktop.command(action, fields, build=asdict(self.game.build) if self.game else None)
            self.job = desktop.ChildJob(args)
        except (OSError, ValueError) as error:
            self.issue = ("input" if action == "validate" else "start", str(error))
            self._record_problem(action, "package" if action == "validate" else "setup", error)
            self.draw()
            return
        self.active_log = self.history.begin(action, package=self.package, game=fields["game"])
        self.running = action
        self.started = time.monotonic()
        self.event = {}
        self.step = 0
        self.passes = 1
        self.draw()

    def poll(self):
        while not self.scans.empty():
            self._detected(*self.scans.get_nowait())
        while self.job:
            try:
                entry = self.job.events.get_nowait()
            except queue.Empty:
                break
            if isinstance(entry, desktop.Result):
                action = self.running
                self.running = ""
                self.job = None
                if self.closing:
                    self.root.destroy()
                    return
                self._finish(action, entry)
                break
            if entry.get("event") == "progress":
                self.history.progress(self.active_log, entry)
                if entry["label"].startswith("Rechecking braking"):
                    self.passes += 1
                self.step = max(self.step, _stage(entry))
                self.event = entry
        if self.job or self.pending_scan:
            self.view.tick()
        self.timer = self.root.after(120, self.poll)

    def _finish(self, action, result):
        data = result.data
        self.issue = None
        item = self.active_log or self.history.begin(action, package=self.package, game=self.game.root if self.game else None)
        self.active_log = None
        if result.code == 130:
            self.report = data
            if action == "validate":
                self.package = self.output = None
            self.issue = ("cancel", "")
        elif data.get("error_type") == "ChangedSource":
            self.preview = None
            self.report = data
            self.issue = ("changed", "")
        elif result.code or data.get("status") != "Passed":
            self.report = data
            message = data.get("error") or data.get("export_blocked") or ", ".join(data.get("missing", []))
            self.issue = (
                "invalid" if action == "validate" else "blocked" if result.code == 3 else "failed",
                message,
            )
        elif action == "validate":
            self.preview = data
            self._suggest()
        else:
            self.report = data
            try:
                present = (
                    self.output
                    and self.output.is_file()
                    and self.output.stat().st_size == data.get("export", {}).get("size_bytes")
                )
            except OSError:
                present = False
            if not self.saved or not present:
                self.issue = ("missing", "")
                data = dict(data, status="Failed", operation=action, output_uncertain=True,
                            error="Could not confirm the output file and its verification records.")
                self.report = run_log.attach(data, stage="verify")
        self.history.finish(item, data)
        self.draw()

    def cancel(self):
        if self.job and not self.job.publishing:
            try:
                self.job.cancel()
            except OSError as error:
                self.issue = ("failed", str(error))
                self.closing = False
            self.draw()

    def close(self):
        if self.tools and self.tools.root.winfo_exists():
            if self.tools.job:
                if not self.closing:
                    self.closing = True
                    dialog = self.tools.root
                    dialog.bind(
                        "<Destroy>",
                        lambda event: self.root.after_idle(self.close) if event.widget is dialog else None,
                        add="+",
                    )
                self.tools.close()
                return
            self.tools.close()
        if self.job:
            self.closing = True
            self.cancel()
        else:
            self.root.after_cancel(self.timer)
            self.root.destroy()

    def pit_details(self):
        self.open_tools()
        if self.tools and self.tools.root.winfo_exists():
            self.tools.root.update_idletasks()
            self.tools.focus_pit()

    def open_tools(self):
        if self.job or self.closing:
            return
        from .gui import Window

        if self.tools and self.tools.root.winfo_exists():
            self.tools.root.lift()
            return
        dialog = tk.Toplevel(self.root)
        guided = None
        if self.saved or (self.report and self.report.get("pit_clearance") and self.report.get("plot")):
            guided = desktop.Result(0 if self.saved else 3, self.report)
        app = self.tools = Window(dialog, lang=self.lang, guided=guided, history=self.history)
        dialog.title(self.tr("Инструменты", "Tools") + "  ·  F1 AI Generator")
        if self.game:
            app.inputs["game"].set(str(self.game.root))
            app.build = asdict(self.game.build)
            app.install.config(text=GAMES[self.game_id]["title"] + "   /   " + self.game.build.version)
            app.latest_game = str(self.game.root)
        if self.package:
            app.inputs["package"].set(str(self.package))
        if guided:
            app.show_guided()
        elif self.preview:
            app.finish(desktop.Result(0, self.preview))
        # Closing tools during a calculation follows the same cooperative stop
        # protocol. The home transaction cannot run concurrently in this window.
        dialog.transient(self.root)
        dialog.grab_set()

    def save(self):
        if not self.report or self.job:
            return
        path = filedialog.asksaveasfilename(
            parent=self.root,
            title=self.tr("Сохранить отчёт", "Save report"),
            initialfile=(self.output.stem if self.output else "f1-ai") + ".json",
            initialdir=self.output.parent if self.output else None,
            defaultextension=".json",
            confirmoverwrite=False,
            filetypes=[("JSON", "*.json")],
        )
        if path:
            try:
                target = fresh_path(path, game=self.game.root if self.game else None)
                if target.suffix.casefold() != ".json":
                    raise ValueError("Choose a .json filename")
                write_report(target, self.report)
            except (OSError, ValueError) as exc:
                messagebox.showerror(self.tr("Отчёт не сохранён", "Report not saved"), Words(self.lang).detail(exc), parent=self.root)

    def reveal(self):
        if not self.saved:
            return
        try:
            if not self.output.is_file():
                self.issue = ("missing", "")
                data = dict(self.report, status="Failed", operation="apply", output_uncertain=True,
                            error="The previously saved ZIP could not be found.")
                self.report = run_log.attach(data, stage="verify")
                item = self.history.begin("apply", package=self.package, game=self.game.root if self.game else None)
                self.history.finish(item, data)
                self.draw()
                return
            if os.name == "nt":
                explorer = Path(os.environ["SystemRoot"]) / "explorer.exe"
                subprocess.Popen([str(explorer), "/select,", str(self.output)])
            else:
                subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(self.output.parent)])
        except OSError as exc:
            messagebox.showerror(self.tr("Папка недоступна", "Cannot open folder"), Words(self.lang).detail(exc), parent=self.root)

    def reset(self):
        if self.job:
            return
        self.report = self.preview = self.issue = self.package = self.output = None
        self.custom_output = False
        self.step = self.passes = 0
        self.draw()

    def details(self):
        from .home_report import show

        show(self)
