"""Read the session history and export private text or a compact support ZIP."""

from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox

from . import desktop, run_log
from .files import fresh_path
from .home_view import ACCENT, BG, CARD, FIELD, GOLD, INK, MUTED, NIGHT, RED, SOFT
from .jobs import diagnostic
from .ui_text import Words


class LogWindow:
    def __init__(self, parent, history, ru):
        self.history, self.ru = history, ru
        self.dialog = top = tk.Toplevel(parent, bg=BG)
        self.words = Words("ru" if ru else "en")
        self.tr = self.words.choose
        self.current = None
        self.follow = True
        self.serial = -1
        self.filter = "all"
        top.title(self.tr("Журнал", "Run log") + "   ·   F1 AI Generator")
        top.transient(parent)
        top.geometry(f"{min(860, top.winfo_screenwidth()-60)}x{min(650, top.winfo_screenheight()-100)}")
        top.minsize(630, 400)
        top.bind("<Escape>", lambda _: top.destroy())
        frame = tk.Frame(top, bg=BG)
        frame.pack(fill="both", expand=True, padx=19, pady=16)
        heading = tk.Frame(frame, bg=BG)
        heading.pack(fill="x")
        tk.Label(heading, text=self.tr("Журнал", "Run log"), bg=BG, fg=INK,
                 font=("Segoe UI Semibold", 16)).pack(side="left", padx=(0, 20))
        self.select_run = tk.Menubutton(heading, text="", bg=FIELD, fg=INK, font=("Segoe UI", 10),
                                        anchor="e", activebackground=CARD, activeforeground=ACCENT,
                                        relief="flat", padx=12, pady=6, cursor="hand2")
        self.menu = tk.Menu(self.select_run, tearoff=False, bg=CARD, fg=INK,
                            activebackground=ACCENT, activeforeground=NIGHT)
        self.select_run.configure(menu=self.menu)
        self.select_run.pack(side="right", fill="x", expand=True)
        self.summary = tk.Label(frame, anchor="w", bg=BG, fg=SOFT, font=("Segoe UI", 10))
        self.summary.pack(fill="x", pady=(9, 10))
        filters = tk.Frame(frame, bg=BG)
        filters.pack(fill="x", pady=(0, 9))
        self.filters = {k: self.button(filters, "", lambda value=k: self.set_filter(value))
                        for k in ("all", *run_log.LEVELS)}
        footer = tk.Frame(frame, bg=BG)
        footer.pack(side="bottom", fill="x", pady=(12, 0))
        self.save_text = self.button(footer, self.tr("Сохранить текст", "Save text log"), self.save)
        self.save_diag = self.button(footer, self.tr("ZIP диагностики", "Diagnostic ZIP"),
                                     lambda: self.save(compact=True))
        self.button(footer, self.tr("Закрыть", "Close"), top.destroy, side="right")
        tk.Label(frame, text=self.tr("В памяти — 12 последних запусков. В тексте могут быть личные пути.",
                                    "Last 12 runs this session. Text logs may include private paths."),
                 fg=MUTED, bg=BG, anchor="w", font=("Segoe UI", 10)).pack(side="bottom", fill="x", pady=(10, 0))
        body = tk.Frame(frame, bg=CARD)
        body.pack(fill="both", expand=True)
        scroll = tk.Scrollbar(body)
        scroll.pack(side="right", fill="y")
        self.text = tk.Text(body, bg=CARD, fg=SOFT, insertbackground=INK, wrap="word", borderwidth=0,
                            highlightthickness=0, padx=17, pady=10, font=("Segoe UI", 11),
                            spacing1=4, spacing3=2, cursor="xterm", yscrollcommand=scroll.set)
        self.text.pack(fill="both", expand=True)
        scroll.configure(command=self.text.yview)
        for tag, color in (("critical", RED), ("warning", GOLD), ("title", INK), ("info", ACCENT)):
            self.text.tag_configure(tag, foreground=color, font=("Segoe UI Semibold", 11), spacing1=13)
        self.text.tag_configure("hint", foreground=ACCENT, spacing3=7)
        self.text.tag_configure("event", foreground=SOFT, font=("Consolas", 10))
        self.text.tag_configure("output", foreground=INK, font=("Segoe UI Semibold", 11))
        self.timer = None
        top.bind("<Destroy>", self.destroyed, add="+")
        self.poll()

    @staticmethod
    def button(parent, caption, method, side="left"):
        btn = tk.Button(parent, text=caption, command=method, relief="flat", bd=0, bg=FIELD,
                        activebackground=ACCENT, activeforeground=NIGHT, fg=INK, padx=12, pady=7,
                        font=("Segoe UI Semibold", 10), cursor="hand2")
        btn.pack(side=side, padx=(0, 6))
        return btn

    def destroyed(self, event):
        if event.widget is self.dialog:
            if self.timer:
                self.dialog.after_cancel(self.timer)
            if self.history.window is self:
                self.history.window = None

    def poll(self):
        if self.serial != self.history.serial:
            self.render()
        self.timer = self.dialog.after(350, self.poll)

    def set_filter(self, value):
        self.filter = value
        self.render(reset=True)

    def select(self, index):
        self.follow = index == 0
        self.current = self.history.items[index] if self.history.items else None
        self.set_filter("all")

    def label(self, item):
        data = item["data"]
        track = data.get("track", "")
        if len(track) > 31:
            track = track[:28] + "…"
        state = self.words.status(data.get("run_log", {}).get("status", data.get("status", "Passed")))
        key = data["operation"]
        op = desktop.ACTIONS.get(key)
        name = self.words(op.title) if op else key
        if key == "apply":
            name = self.words("Calculate and apply all")
        elif key == "discover":
            name = self.words("Detect game")
        return "    ·    ".join(v for v in (item["time"][11:19], name, track, state) if v)

    def render(self, reset=False):
        items = self.history.items
        self.serial = self.history.serial
        self.menu.delete(0, "end")
        for i, item in enumerate(items):
            self.menu.add_command(label=self.label(item), command=lambda idx=i: self.select(idx))
        if self.follow or not any(rec is self.current for rec in items):
            newest = items[0] if items else None
            if newest is not self.current:
                self.filter, reset = "all", True
            self.current = newest
            self.follow = True
        self.select_run.configure(text=self.label(self.current) + "     ▾" if self.current else "",
                                  state="normal" if items else "disabled")
        text = self.text
        before = text.yview()[0]
        text.configure(state="normal")
        text.delete("1.0", "end")
        for btn in (self.save_text, self.save_diag):
            btn.configure(state="normal" if self.current else "disabled")
        if self.current:
            data = self.history.snapshot(self.current)
            log = data["run_log"]
            counts = log["counts"]
            for index, (tag, value) in enumerate(run_log.lines(data, ru=self.ru, include=self.filter)):
                if index == 0:
                    color = RED if counts["critical"] else GOLD if counts["warning"] else SOFT
                    self.summary.configure(text=value, fg=color)
                elif tag != "counts":
                    text.insert("end", value + "\n", tag)
        else:
            counts = dict.fromkeys(run_log.LEVELS, 0)
            self.summary.configure(text=self.tr("Нет запусков", "No runs yet"))
            text.insert("end", self.tr("Откройте ZIP или запустите расчёт, чтобы увидеть его этапы.",
                                       "Open a ZIP or run a calculation to see the stages."), "title")
        for key, btn in self.filters.items():
            caption = self.tr("Все", "All") if key == "all" else run_log.LEVELS[key][self.ru] + f"  {counts[key]}"
            selected = key == self.filter
            color = dict(critical=RED, warning=GOLD).get(key, ACCENT)
            btn.configure(text=caption, bg=color if selected else FIELD, fg=NIGHT if selected else INK)
        text.configure(state="disabled")
        text.yview_moveto(0 if reset else before)

    def save(self, compact=False):
        item = self.current
        if not item:
            return
        data = self.history.snapshot(item)
        ext = ".zip" if compact else ".txt"
        title = self.tr("Сохранить ZIP диагностики", "Save redacted diagnostic") if compact else self.tr(
            "Сохранить локальный журнал", "Save private run log")
        suffix = "diagnostic" if compact else "log"
        path = filedialog.asksaveasfilename(
            parent=self.dialog, title=title, defaultextension=ext, confirmoverwrite=False,
            initialfile="f1-ai-" + suffix + "-" + item["time"][:19].replace(":", "") + ext,
            filetypes=[(title, "*" + ext)])
        if not path:
            return
        try:
            if Path(path).suffix.lower() != ext:
                raise ValueError(self.tr("Нужен файл " + ext, "Select a file ending in " + ext))
            dest = fresh_path(path, game=item["game"])
            if compact:
                diagnostic(dest, data)
            else:
                run_log.write_log(dest, data, ru=self.ru)
        except (OSError, ValueError) as error:
            messagebox.showerror(title, self.words.detail(error), parent=self.dialog)
            return
        self.summary.configure(text=self.tr("Сохранено    ", "Saved    ") + dest.name, fg=ACCENT)
