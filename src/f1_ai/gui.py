"""Local read-only analysis window. The computation runs in a cancellable CLI process."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import tkinter as tk
from tkinter import filedialog, ttk

from .cli import diagnostic


class Window:
    def __init__(self, root):
        self.root = root
        self.job = self.report = self.files = None
        root.title("F1 AI Generator   /   Research preview")
        root.geometry("1060x720")
        root.minsize(820, 600)
        root.configure(background="#121923")
        root.protocol("WM_DELETE_WINDOW", self.close)
        top = ttk.Frame(root, padding=12)
        top.pack(fill="x")
        top.columnconfigure(1, weight=1)
        self.paths = []
        for i, label in enumerate(("Swofty track ZIP", "F1 25 installation")):
            value = tk.StringVar()
            self.paths.append(value)
            ttk.Label(top, text=label).grid(row=i, column=0, sticky="w")
            ttk.Entry(top, textvariable=value).grid(row=i, column=1, sticky="ew", padx=10, pady=3)
            ttk.Button(top, text="Browse", command=lambda i=i: self.choose(i)).grid(row=i, column=2)
        options = ttk.Frame(top)
        options.grid(row=2, column=0, columnspan=3, sticky="ew", pady=(8, 0))
        self.config = {}
        for label, values in (("Class", ("All", "f1_2025", "f1_2026", "f2_2025")),
                              ("Wing", ("Auto", "very_low", "low", "medium", "high", "very_high")),
                              ("Fuel kg", None), ("Grip", None)):
            ttk.Label(options, text=label).pack(side="left", padx=5)
            v = tk.StringVar(value=values[0] if values else ("0" if label == "Fuel kg" else "1"))
            self.config[label] = v
            widget = (ttk.Combobox(options, width=11, state="readonly", values=values, textvariable=v)
                      if values else ttk.Entry(options, width=6, textvariable=v))
            widget.pack(side="left")
        self.qualifying = tk.BooleanVar()
        ttk.Checkbutton(options, text="Qualifying ERS", variable=self.qualifying).pack(side="left", padx=8)
        self.run = ttk.Button(options, text="Calculate", command=self.start)
        self.run.pack(side="left", padx=4)
        ttk.Button(options, text="Cancel", command=self.cancel).pack(side="left")
        self.progress = ttk.Progressbar(root, mode="indeterminate")
        self.progress.pack(fill="x")
        self.status = tk.StringVar(value="Select a local track and game. Analysis only. No package writes.")
        self.label = tk.Label(root, textvariable=self.status, anchor="w", justify="left", bg="#121923",
                              fg="#c1d9e7", padx=16, pady=8, wraplength=950)
        self.label.pack(fill="x")
        toolbar = ttk.Frame(root, padding=8)
        toolbar.pack(side="bottom", fill="x")
        self.car = ttk.Combobox(toolbar, state="readonly", width=48)
        self.car.pack(side="left")
        self.car.bind("<<ComboboxSelected>>", self.draw)
        for label, action in (("Save JSON", self.save), ("Diagnostic ZIP", lambda: self.save(True))):
            ttk.Button(toolbar, text=label, command=action).pack(side="right", padx=4)
        self.plot = tk.Canvas(root, bg="#121923", highlightthickness=0)
        self.plot.pack(fill="both", expand=True)
        self.plot.bind("<Configure>", self.draw)

    def choose(self, i):
        path = filedialog.askdirectory() if i else filedialog.askopenfilename(filetypes=[("Track ZIP", "*.zip")])
        if path:
            self.paths[i].set(path)

    def start(self):
        if self.job:
            return
        package, game = [p.get() for p in self.paths]
        if not Path(package).is_file() or not game or not Path(game).is_dir():
            self.status.set("Choose a ZIP file and installation folder.")
            return
        runner = [sys.executable] if getattr(sys, "frozen", False) else [sys.executable, "-m", "f1_ai"]
        args = [*runner, "profiles", package, "--game", game,
                "--fuel", self.config["Fuel kg"].get(), "--grip", self.config["Grip"].get()]
        for key in ("Class", "Wing"):
            v = self.config[key].get()
            if v not in ("Auto", "All"):
                args.extend(["--"+key.lower(), v])
        if self.qualifying.get():
            args.append("--qualifying")
        self.files = (tempfile.TemporaryFile(), tempfile.TemporaryFile())
        self.job = subprocess.Popen(args, stdout=self.files[0], stderr=self.files[1],
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.report = None
        self.car.set("")
        self.car.configure(values=())
        self.draw()
        self.status.set("Checking resources and calculating the selected fleet…")
        self.run.configure(state="disabled")
        self.progress.start()
        self.root.after(150, self.poll)

    def poll(self):
        if not self.job:
            return
        code = self.job.poll()
        if code is None:
            self.root.after(150, self.poll)
            return
        handle = self.files[1 if code else 0]
        handle.seek(0)
        try:
            data = json.load(handle)
            if code:
                self.status.set(data["error"])
            else:
                self.report = data
                self.car.configure(values=sorted(data["profiles"]))
                self.car.current(0)
                self.draw()
        except (ValueError, KeyError):
            self.status.set("Calculation failed. Check numeric options and CLI installation.")
        finally:
            self.finish()

    def finish(self):
        for handle in self.files:
            handle.close()
        self.files = self.job = None
        self.progress.stop()
        self.run.configure(state="normal")

    def cancel(self):
        if self.job:
            self.job.terminate()
            self.job.wait()
            self.finish()
            self.status.set("Calculation cancelled.")

    def close(self):
        self.cancel()
        self.root.destroy()

    def save(self, compact=False):
        if not self.report:
            return
        path = filedialog.asksaveasfilename(defaultextension=".zip" if compact else ".json")
        if not path:
            return
        try:
            if compact:
                diagnostic(path, self.report)
            else:
                with Path(path).open("x", encoding="utf-8") as file:
                    json.dump(self.report, file, allow_nan=False)
        except OSError as exc:
            self.status.set(str(exc))

    def draw(self, event=None):
        c = self.plot
        c.delete("all")
        if not self.report:
            return
        data = self.report
        row = data["profiles"][self.car.get()]
        w, h = c.winfo_width(), c.winfo_height()
        energy = row["energy"]
        self.status.set(f"F1 25 {data['build']['version']}   /   {data['track']}   /   "
                        f"{data['length_m']:.1f} m   /   {row['lap_s']:.3f} s   /   "
                        f"{max(row['speed_mps'])*3.6:.1f} km/h   /   {len(row['braking'])} deceleration intervals"
                        + (f"   /   ERS draw {energy['deployed_j']/1e6:.2f} MJ" if energy else "")
                        + "\n" + " ".join(data["warnings"]))
        if min(w, h) < 80:
            return
        points = data["points_m"]
        x, _, z = zip(*points)
        scale = min((w-64)/max(1,max(x)-min(x)), (.57*h-24)/max(1,max(z)-min(z)))
        mid_x, mid_z, peak = (max(x)+min(x))/2, (max(z)+min(z))/2, max(row["speed_mps"])
        xy = [(w/2 + (a-mid_x)*scale, h*.30 + (b-mid_z)*scale)
              for a, _, b in points]
        v = row["speed_mps"]
        speed = [(42+(w-74)*s/data["length_m"], h-24-(h*.29)*value/peak)
                 for s, value in zip(data["stations_m"], v)]
        for i in range(len(xy)-1):
            colour = "#ff8e69" if v[i+1] < v[i] else "#62e6c6"
            for line, width in ((xy, 3), (speed, 2)):
                c.create_line(*line[i], *line[i+1], width=width, fill=colour)
        c.create_text(18, h*.625, anchor="w", fill="#c1d9e7",
                      text="Speed (m/s) by distance (m)     •     Orange indicates decreasing speed")
        c.create_text(18, h*.71, fill="#c1d9e7", text=f"{max(v):.0f}")
        c.create_text(w-42, h-10, fill="#c1d9e7", text=f"{data['length_m']:.0f} m")


def main():
    root = tk.Tk()
    Window(root)
    root.mainloop()


if __name__ == "__main__":
    main()
