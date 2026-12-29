"""Racing AI Creator for Windows. Run from an extracted, trusted Creator archive."""
from pathlib import Path
import csv
import json
import os
import re
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from profile_run import run, analyse
import numpy as np


BG, PANEL, INK, SOFT = "#10171f", "#17232e", "#f0f5fa", "#a9bfce"
MINT, CORAL = "#63e6c1", "#ff947e"
SAMPLE = HERE.parent / "Example.csv"


class Creator:
    def __init__(self, root):
        self.root, self.ru, self.path, self.result = root, False, SAMPLE, None
        root.title("Racing AI Creator   /   Beta 1")
        root.configure(bg=BG)
        left, top, right, bottom = 0, 0, root.winfo_screenwidth(), root.winfo_screenheight()
        if os.name == "nt":
            import ctypes
            from ctypes.wintypes import RECT
            area = RECT()
            if ctypes.windll.user32.SystemParametersInfoW(48, 0, ctypes.byref(area), 0):
                left, top, right, bottom = area.left, area.top, area.right, area.bottom
        scale = max(1., root.winfo_fpixels("1i")/96)
        w, h = min(int(940*scale), right-left-24), min(int(640*scale), bottom-top-64)
        root.minsize(min(w, int(760*scale)), min(h, int(550*scale)))
        root.geometry(f"{w}x{h}+{left+(right-left-w)//2}+{top+(bottom-top-h-40)//2}")
        root.option_add("*Font", "{Segoe UI} 10")
        self.grip = tk.StringVar(value="1.0")
        self.render()
        self.select(SAMPLE)

    def tr(self, english, russian):
        return russian if self.ru else english

    def local(self, message):
        if not self.ru:
            return str(message)
        translations = {
            "CSV exceeds 8 MiB": "Размер CSV превышает 8 МиБ",
            "CSV must start with x,y,z (metres, Y up)": "Первая строка должна быть x,y,z. Метры, Y вверх.",
            "Use 24 to 50000 distinct stations along the closed line": "Нужно от 24 до 50 000 точек замкнутой линии.",
            "Closing gap exceeds four median steps. Supply one complete lap": "Слишком большой разрыв на замыкании. Загрузите один полный круг.",
            "Speed solver failed the periodic convergence check": "Не удалось согласовать скорость в начале и конце круга.",
            "Repeated end point removed": "Удалён повтор первой точки в конце круга.",
            "Coarse sampling. Add points on bends": "Редкая сетка. Добавьте точки в поворотах.",
            "Reached model ceiling of 140 m/s": "Достигнут предел модели в 140 м/с.",
            "Choose a new ZIP file": "Выберите новый файл с расширением ZIP.",
            "ZIP integrity check failed": "Не удалось проверить целостность ZIP.",
        }
        if isinstance(message, UnicodeDecodeError):
            return "Сохраните CSV в кодировке UTF-8."
        for prefix, translated in (
            ("Check spacing", "Проверьте шаг от 0,05 до 25 м и уклон до 50% после точки"),
            ("Invalid coordinate", "Проверьте координаты точки"),
            ("Turn exceeds", "Поворот больше 90°. Проверьте порядок точек возле точки"),
        ):
            if str(message).startswith(prefix):
                return translated + " " + re.findall(r"point (\d+)", str(message))[0]
        if str(message).startswith("CSV line "):
            return "Нужно три числа в строке " + str(message).split()[2] + ". До 50 000 точек."
        return translations.get(str(message), str(message))

    def toggle(self):
        self.ru = not self.ru
        self.render()
        self.draw()

    def render(self):
        for widget in self.root.winfo_children():
            widget.destroy()
        tr = self.tr

        def row():
            w = tk.Frame(self.root, bg=BG)
            w.pack(fill="x", padx=24, pady=5)
            return w

        def button(frame, caption, fn, main=False, side="left"):
            w = tk.Button(frame, text=caption, command=fn, relief="flat", fg=BG if main else INK,
                          bg=MINT if main else "#263847", activebackground="#9df2e1",
                          cursor="hand2", padx=15, pady=7, font=("Segoe UI", 10, "bold"))
            w.pack(side=side, padx=4)
            return w

        header = row()
        tk.Label(header, text="Racing AI Creator", font=("Segoe UI", 19, "bold"), fg=INK, bg=BG).pack(side="left")
        tk.Label(header, text="BETA  1", fg=MINT, bg=BG, padx=14).pack(side="left")
        button(header, "English" if self.ru else "Русский", self.toggle, side="right")
        tk.Label(row(), fg=SOFT, bg=BG, text=tr(
            "One closed line  •  CSV with x,y,z in metres  •  Y up  •  800 kg / 200 kW reference car",
            "Замкнутая линия  •  CSV с x,y,z в метрах  •  Y вверх  •  Эталонный автомобиль 800 кг / 200 кВт"
        )).pack(side="left")
        actions = row()
        button(actions, tr("Open CSV", "Открыть CSV"), self.open)
        button(actions, tr("Example", "Пример"), lambda: self.select(SAMPLE))
        tk.Label(actions, text=tr("Grip", "Сцепление"), bg=BG, fg=INK, padx=12).pack(side="left")
        box = ttk.Combobox(actions, textvariable=self.grip, width=5, state="readonly",
                           values=("0.6", "0.8", "1.0", "1.2", "1.4"))
        box.pack(side="left")
        box.bind("<<ComboboxSelected>>", lambda _: self.select(self.path))
        button(actions, tr("Calculate and save ZIP", "Рассчитать и сохранить ZIP"), self.save, True, "right")
        self.stats = tk.Label(row(), fg=INK, bg=BG, font=("Segoe UI", 11, "bold"))
        self.stats.pack(side="left")
        self.tip = tk.Label(self.root, fg=SOFT, bg=BG, anchor="w", justify="left", wraplength=870)
        self.tip.pack(side="bottom", fill="x", padx=24, pady=10)
        self.plot = tk.Canvas(self.root, bg=PANEL, highlightthickness=0, height=260)
        self.plot.pack(fill="both", expand=True, padx=24)
        self.plot.bind("<Configure>", lambda _: self.draw())
        self.plot.bind("<Motion>", self.hover)
        self.plot.bind("<Leave>", lambda _: self.plot.delete("marker"))

    def open(self):
        name = filedialog.askopenfilename(filetypes=[("CSV", "*.csv")])
        if name:
            self.select(Path(name))

    def select(self, path):
        from profile_run import LIMIT
        try:
            with path.open("rb") as stream:
                preview = analyse(stream.read(LIMIT+1), float(self.grip.get()))
        except (OSError, ValueError, csv.Error) as e:
            messagebox.showerror(self.tr("CSV analysis failed", "Ошибка анализа CSV"), self.local(e))
            if self.result:
                self.grip.set(str(self.result[0]["grip"]))
            return
        self.path, self.result = path, preview
        self.draw()

    def save(self):
        name = filedialog.asksaveasfilename(defaultextension=".zip", initialfile=self.path.stem+"-profile.zip",
                                           filetypes=[("ZIP", "*.zip")], confirmoverwrite=False)
        if not name:
            return
        try:
            self.result = run(self.path, name, float(self.grip.get()))
        except FileExistsError:
            messagebox.showerror("ZIP", self.tr("Choose a new filename", "Выберите новое имя файла"))
        except (OSError, ValueError, csv.Error) as e:
            messagebox.showerror(self.tr("Export failed", "Ошибка экспорта"), self.local(e))
        else:
            self.draw()
            messagebox.showinfo(self.tr("Saved", "Готово"), name + "\n\nprofile.csv   +   report.json")

    def draw(self):
        c = self.plot
        c.delete("all")
        if not self.result:
            return
        r, data = self.result
        tr = self.tr
        w, h = c.winfo_width(), c.winfo_height()
        if w < 200 or h < 180:
            return
        self.stats.config(text=(f"{self.path.name[:28]}    /    {r['length_m']/1000:.3f} km     "
                                f"{r['lap_s']:.3f} s     {r['min_kmh']:.0f}–{r['max_kmh']:.0f} km/h     "
                                + tr("Slowdowns", "Замедления") + f"  {r['deceleration_zones']}"))
        msg = tr("Move over the speed trace to inspect a point. Coral marks deceleration above 1 m/s².",
                 "Наведите на график скорости, чтобы найти точку. Коралловым выделено замедление свыше 1 м/с².")
        self.tip.config(text=" • ".join(map(self.local, r["warnings"])) or msg, fg=CORAL if r["warnings"] else SOFT)
        x, z = data[:, 1], data[:, 3]
        scale = min((w-94)/max(np.ptp(x), 1e-6), (0.62*h-54)/max(np.ptp(z), 1e-6))
        self.px = w/2 + (x-(x.max()+x.min())/2)*scale
        self.py = h*.32 - (z-(z.max()+z.min())/2)*scale
        self.sx = 34 + (w-68)*data[:, 0]/r["length_m"]
        self.sy = h-27 - (h*.25-10)*(data[:, 4]-data[:, 4].min())/max(np.ptp(data[:, 4]), 1.)
        c.create_text(20, 17, text=tr("TRACK  /  XZ", "ТРАССА  /  XZ"), anchor="w", fill=SOFT)
        c.create_text(20, h*.65, text=tr("SPEED  /  km/h", "СКОРОСТЬ  /  км/ч"), anchor="w", fill=SOFT)
        c.create_line(34, h-23, w-34, h-23, fill="#344959")
        c.create_text(w-24, h*.65, text=f"{r['min_kmh']:.0f} – {r['max_kmh']:.0f}", fill=SOFT, anchor="e")
        c.create_text(34, h-12, text="0 m", fill=SOFT)
        c.create_text(w-28, h-12, text=f"{r['length_m']:.0f} m", fill=SOFT, anchor="e")
        for a, b, last, thickness in ((self.px, self.py, self.px[0], 4), (self.sx, self.sy, w-34, 2)):
            # Limit rendered segments only. Inspect and export every station.
            stride = max(1, len(a)//3000)
            for i in range(0, len(a), stride):
                j = i + stride
                c.create_line(a[i], b[i], a[j] if j < len(a) else last, b[j] if j < len(a) else b[0],
                              width=thickness, capstyle="round", fill=CORAL if data[i, 7] else MINT)

    def hover(self, event):
        c = self.plot
        c.delete("marker")
        if not self.result or not hasattr(self, "sx") or event.y < c.winfo_height()*.64:
            return
        i = int(np.argmin(abs(self.sx-event.x)))
        row = self.result[1][i]
        for x, y in ((self.px[i], self.py[i]), (self.sx[i], self.sy[i])):
            c.create_oval(x-5, y-5, x+5, y+5, fill=INK, outline=BG, tags="marker")
        c.create_text(c.winfo_width()-20, 18, anchor="e", fill=INK, tags="marker",
                      text=f"{row[0]:.1f} m     {row[4]:.1f} km/h     {row[6]:+.2f} m/s²")


def check(root, app):
    root.update()
    app.toggle()
    root.update()
    if not app.ru or len(app.plot.find_all()) < 50 or app.plot.winfo_height() < 180:
        raise RuntimeError("Plot or language check failed")
    app.plot.event_generate("<Motion>", x=250, y=int(app.plot.winfo_height()*.8))
    root.update()
    if not app.plot.find_withtag("marker") or "точки 52" not in app.local("Invalid coordinate at point 52"):
        raise RuntimeError("View interaction check failed")
    app.toggle()
    root.update()
    report, data = run(SAMPLE, Path.cwd()/"Example-profile.zip")
    with ZipFile("Example-profile.zip") as z:
        if json.loads(z.read("report.json")) != report or len(z.read("profile.csv").splitlines()) != 601:
            raise RuntimeError("Profile verification failed")
    if len(data) != 600 or abs(report["lap_s"]-36.05437657) > 1e-5 or report["deceleration_zones"] != 4:
        raise RuntimeError("Unexpected synthetic result")
    print(json.dumps(dict(status="Passed", languages=2, tk=root.tk.call("info", "patchlevel"), **report)))
    root.destroy()


if __name__ == "__main__":
    if os.name == "nt":
        import ctypes
        ctypes.windll.user32.SetProcessDPIAware()
    root = tk.Tk()
    if sys.argv[1:] == ["--check"]:
        root.attributes("-alpha", 0.0)
        check(root, Creator(root))
    else:
        Creator(root)
        root.mainloop()
