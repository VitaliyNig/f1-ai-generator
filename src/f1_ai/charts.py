"""Interactive, offline views over results from the CLI."""

from bisect import bisect_left
import math
import tkinter as tk

from .driver_report import pit_causes, pit_location
from .review import map_data
from .ui_text import Words

BG = "#0c121a"
PANEL = "#121c28"
FIELD = "#1b2939"
BORDER = "#2a394b"
TITLE = "#eff6fc"
TEXT = "#c8d6e5"
MUTED = "#91a5b9"
ACCENT = "#51e0ba"
BLUE = "#74b4ff"
ORANGE = "#ffa36d"
RED = "#ff858d"
CUE = "#ffe78d"
FONT = ("Segoe UI", 10)
SMALL = ("Segoe UI", 9)
BOLD = ("Segoe UI Semibold", 10)
MONO = ("Consolas", 10)


def _line(canvas, coords, **options):
    if len(coords) >= 2:
        canvas.create_line(*(v for pair in coords for v in pair), **options)


class Plot(tk.Canvas):
    def __init__(self, parent, *, words=None):
        self.t = words or Words()
        super().__init__(parent, bg=BG, highlightthickness=0, width=180, height=160)
        self.bind("<Configure>", lambda _: self.redraw())
        self.model = None

    def redraw(self):
        self.delete("all")
        if not self.model or self.winfo_width() < 130 or self.winfo_height() < 75:
            return
        self.draw(self.winfo_width(), self.winfo_height())

    def legend(self, items, *, y=17):
        from tkinter import font

        x = 18
        face = font.Font(self, font=SMALL)
        for color, label in items:
            text = self.t(label)
            if x+face.measure(text)+39 > self.winfo_width() and x > 18:
                x = 18
                y += 21
                self.create_rectangle(0, y-10, self.winfo_width(), y+11, fill=BG, outline="")
            self.create_line(x, y, x + 17, y, width=3, fill=color)
            item = self.create_text(x + 24, y, text=text, anchor="w", fill=TEXT, font=SMALL)
            x = self.bbox(item)[2] + 20


class CircuitMap(Plot):
    def __init__(self, parent, *, words=None):
        super().__init__(parent, words=words)
        self.bind("<MouseWheel>", self._wheel)
        self.bind("<Button-4>", lambda e: self._zoom(e.x, e.y, 1.3))
        self.bind("<Button-5>", lambda e: self._zoom(e.x, e.y, 1 / 1.3))
        self.bind("<ButtonPress-1>", self._begin)
        self.bind("<B1-Motion>", self._drag)
        self.bind("<Double-Button-1>", self.fit)
        self.bind("<Motion>", self._hover)
        self.bind("<Leave>", lambda _: self.delete("tip"))
        self.markers = []
        self.show_marks = self.show_cues = True
        self.guidance = None
        self.start = None
        self.fit()

    def set(self, data):
        p, q, pit, brakes = map_data(data)
        self.model = (p, q, pit, brakes) if p else None
        self.applied = bool(data.get("trajectory", {}).get("applied"))
        self.pit_faults = data.get("plot", {}).get("pit_faults", ())
        self.pit_on_line = set(data.get("plot", {}).get("pit_on_line", self.pit_faults))
        self.radius_margin = data.get("pit_clearance", {}).get("diagnosis", {}).get("steering") == "reserve"
        self.guidance = data.get("plot", {}).get("guidance")
        self.gears = data.get("guidance", {}).get("gears", ())
        locations = data.get("pit_clearance", {}).get("locations", {})
        self.issues = [row for row in locations.get("sections", ())
                       if 0 <= row["first_sample"] <= row["last_sample"] < len(pit)]
        tightest = locations.get("tightest", {})
        self.tightest = tightest.get("sample", -1)
        if 0 <= self.tightest < len(pit):
            radius = data["pit_clearance"].get("curvature", {})
            turn = dict(tightest, first_sample=self.tightest, last_sample=self.tightest,
                        actual=radius.get("minimum_radius_m"), target=radius.get("required_radius_m"),
                        margin=self.radius_margin)
            self.issues.append(turn)
            self.issues.sort(key=lambda row: row["first_sample"])
        if "pit_on_line" in data.get("plot", {}):
            # Centre-line problems first, with their original distance and map indices.
            self.issues.sort(key=lambda r: r.get("margin", not r.get("breakdown", {}).get("on_line", 0)))
        self.issue_index = -1
        self.fit()

    def fit(self, _event=None):
        self.zoom = 1.0
        self.focused = None
        self.dx = self.dy = 0.0
        self.start = None
        self.markers = []
        self.redraw()

    def focus_pit(self, index=None):
        """Focus a measured area, or cycle through the exact samples from the audit."""
        if not self.issues or not self.model:
            return ""
        if index is None:
            index = (self.issue_index+1) % len(self.issues)
        self.issue_index = index
        item = self.issues[self.issue_index]
        self.focused = item
        self.redraw()
        label = self.t.choose("Пит-лейн", "Pit lane") + f"  {self.issue_index+1}/{len(self.issues)}"
        if "start_m" in item or "at_m" in item:
            label += "  ·  " + pit_location(item, self.t.choose) + self.t.choose(" от въезда", " from entry")
        if reasons := pit_causes(item, self.t.choose):
            label += "  ·  " + reasons
        if item.get("actual") is not None and item.get("target") is not None:
            current, needed = (self.t.number(f"{item[k]:.2f}") for k in ("actual", "target"))
            label += self.t.choose(f"  ·  радиус {current} м, с запасом {needed} м",
                                   f"  ·  radius {current} m, planning target {needed} m")
            if item.get("margin"):
                label += self.t.choose("  ·  только запас", "  ·  margin only")
        return label

    def focus_prompt(self, index):
        """Frame the prompt start and its own brake markers, including seam turns."""
        if not self.guidance or not self.model:
            return ""
        marker = self.guidance["prompts"][index]
        ids = self.gears[index]["brake_ids"]
        anchors = [item["position_m"] for item in self.model[3]
                   if item["id"] in ids and item.get("position_m") is not None]
        self.focused = dict(prompt=marker, points=[marker["position_m"], *anchors])
        self.redraw()
        gear = marker["gear"]
        choice = f"Передача — {gear}." if gear else "Передачу выбирает игра."
        position = round(marker["start_m"])
        speed = round(marker["apex_kph"])
        return self.t.choose(
            f"Начало подсказки — {position} м от старта. {choice} Расчётная скорость в повороте — {speed} км/ч.",
            f"Prompt begins {position} m from the start. Gear   {gear or 'game-selected'}. "
            f"Modelled corner speed   {speed} km/h.",
        )

    def _begin(self, event):
        self.start = event.x, event.y, self.dx, self.dy

    def _drag(self, event):
        if self.start:
            x, y, dx, dy = self.start
            self.focused = None
            self.dx, self.dy = dx + event.x - x, dy + event.y - y
            self.redraw()

    def _wheel(self, event):
        self._zoom(event.x, event.y, 1.3 if event.delta > 0 else 1 / 1.3)

    def _zoom(self, x, y, step):
        self.focused = None
        zoom = min(96.0, max(1.0, self.zoom * step))
        if zoom == 1.0:
            self.fit()
            return
        scale = zoom / self.zoom
        self.dx = self.dx * scale + (x - self.winfo_width() / 2) * (1 - scale)
        self.dy = self.dy * scale + (y - self.winfo_height() / 2) * (1 - scale)
        self.zoom = zoom
        self.redraw()

    def _hover(self, event):
        self.delete("tip")
        for a, b, marker in self.markers:
            if math.hypot(event.x - a, event.y - b) <= 10:
                if "gear" in marker:
                    choice = marker["gear"] or self.t("Automatic")
                    at = self.t.number(f"{marker['start_m']:.0f}")
                    modifier = self.t.number(marker["modifier"])
                    text = f"{self.t('Gear')}   {choice}  /  {at} {self.t('m')}  /  ×{modifier}"
                else:
                    text = f"{self.t('Brake')} {marker['id']}  /  {self.t('Gate')} {marker['gate']}"
                    if marker.get("station_m") is not None:
                        text += "  /  " + self.t.quantity(f"{marker['station_m']:.1f} m")
                item = self.create_text(
                    min(max(event.x, 145), self.winfo_width() - 145),
                    max(54, event.y - 22),
                    text=text,
                    fill=TITLE,
                    font=BOLD,
                    tags="tip",
                )
                x1, y1, x2, y2 = self.bbox(item)
                box = self.create_rectangle(x1 - 7, y1 - 4, x2 + 7, y2 + 4, fill=FIELD, outline=ORANGE, tags="tip")
                self.tag_lower(box, item)
                break

    def draw(self, w, h):
        original, candidate, pit, brakes = self.model
        points = [*original, *candidate, *pit]
        ax, _, az = zip(*points)
        span_x, span_z = max(ax) - min(ax), max(az) - min(az)
        base_scale = min((w - 94) / max(span_x, 1.0), max(5, h - 90) / max(span_z, 1.0))
        mid_x, mid_z = (max(ax) + min(ax)) / 2, (max(az) + min(az)) / 2
        if self.focused:
            if "prompt" in self.focused:
                region = self.focused["points"]
            else:
                first, last = self.focused["first_sample"], self.focused["last_sample"]
                region = pit[first:last+1]
            xs, _, zs = zip(*region)
            fit = min((w-140)/max(max(xs)-min(xs), 40.), (h-130)/max(max(zs)-min(zs), 30.))
            self.zoom = min(96., max(1., fit/max(base_scale, .001)))
            self.dx = (mid_x-(max(xs)+min(xs))*.5)*base_scale*self.zoom
            self.dy = ((max(zs)+min(zs))*.5-mid_z)*base_scale*self.zoom
        scale = base_scale * self.zoom

        def xy(pt):
            return w / 2 + self.dx + (pt[0] - mid_x) * scale, h / 2 + self.dy - (pt[2] - mid_z) * scale

        for x in range(0, w, 46):
            self.create_line(x, 0, x, h, fill="#131e2a")
        for y in range(0, h, 46):
            self.create_line(0, y, w, y, fill="#131e2a")
        track = [xy(p) for p in original]
        base = [*track, track[0]]
        _line(self, base, fill="#25394b", width=9, joinstyle="round")
        _line(self, base, fill=BLUE if candidate else ACCENT, width=5 if candidate else 3, joinstyle="round")
        keys = [(BLUE if candidate else ACCENT, "Input" if candidate else "Main")]
        if candidate:
            _line(self, [xy(p) for p in [*candidate, candidate[0]]], fill=ACCENT, width=2, joinstyle="round")
            keys.append((ACCENT, "Applied" if self.applied else "Candidate"))
        if self.guidance and self.show_cues:
            for part in self.guidance["lines_m"]:
                _line(self, [xy(point) for point in part], fill=CUE, width=2.5, joinstyle="round")
            keys.append((CUE, "DRL"))
        if pit:
            pit_color = "#c59ff6" if candidate else BLUE
            _line(self, [xy(p) for p in pit], fill=pit_color, width=3, joinstyle="round")
            keys.append((pit_color, "Pit"))
            if self.pit_faults:
                # Draw each contiguous run separately. Joining two distant
                # faults would mark a valid section between them.
                runs = []
                for i in self.pit_faults:
                    if type(i) is not int or not 0 <= i < len(pit):
                        continue
                    color = RED if i in self.pit_on_line else ORANGE
                    if not runs or runs[-1][1] + 1 != i or runs[-1][2] != color:
                        runs.append([i, i, color])
                    else:
                        runs[-1][1] = i
                for first, last, color in sorted(runs, key=lambda row: row[2] == RED):
                    a, b = xy(pit[first]), xy(pit[last])
                    if math.dist(a, b) < 2:
                        x, y = a
                        self.create_oval(x - 3, y - 3, x + 3, y + 3, fill=color, outline="")
                    if first < last:
                        _line(
                            self,
                            [xy(point) for point in pit[first : last + 1]],
                            fill=color,
                            width=4,
                            joinstyle="round",
                        )
            if 0 <= self.tightest < len(pit):
                x, y = xy(pit[self.tightest])
                self.create_oval(x-7, y-7, x+7, y+7, outline=ORANGE if self.radius_margin else RED, width=2)
            if self.pit_on_line or (self.tightest >= 0 and not self.radius_margin):
                keys.append((RED, "On line"))
            if len(self.pit_faults) > len(self.pit_on_line) or self.radius_margin:
                keys.append((ORANGE, "Margin"))
        self.markers = []
        if brakes and self.show_marks:
            for marker in brakes:
                if marker.get("position_m") is None:
                    continue
                x, y = xy(marker["position_m"])
                self.create_oval(x - 4, y - 4, x + 4, y + 4, fill=ORANGE, outline=BG, width=1.5)
                self.markers.append((x, y, marker))
            keys.append((ORANGE, "Brake markers"))
        if self.guidance and self.show_cues:
            for marker in self.guidance["prompts"]:
                x, y = xy(marker["position_m"])
                if self.focused and self.focused.get("prompt") is marker:
                    self.create_oval(x-12, y-12, x+12, y+12, outline=CUE, width=2)
                self.create_polygon(x-5, y-6, x+5, y-6, x, y+5, fill=TITLE, outline=BG)
                self.markers.insert(0, (x, y, marker))
            keys.append((TITLE, "Gear"))
        x, y = track[0]
        self.create_rectangle(x - 4, y - 4, x + 4, y + 4, fill=TITLE, outline=BG)
        self.create_rectangle(0, 0, w, 32, fill=BG, outline="")
        self.legend(keys)
        self.create_rectangle(0, h - 26, w, h, fill=BG, outline="")
        if w > 435:
            self.create_text(
                15,
                h - 13,
                text=(self.t("Wheel to zoom   /   Drag to pan   /   Double-click to fit") if w > 560
                      else self.t.choose("Колесо — масштаб   /   Перетаскивание — сдвиг", "Wheel to zoom   /   Drag to pan")),
                anchor="w",
                fill=MUTED,
                font=SMALL,
            )
        self.create_text(w - 15, h - 13, text=self.t.number(f"X / Z    {self.zoom:.1f}×"), anchor="e", fill=TEXT, font=MONO)


class Graph(Plot):
    def __init__(self, parent, *, words=None):
        super().__init__(parent, words=words)
        self.bind("<Motion>", self._hover)
        self.bind("<Leave>", lambda _: self.delete("tip"))
        self.axis = None

    def set(self, model):
        self.model = model
        self.axis = None
        self.redraw()

    def draw(self, w, h):
        chart = self.model
        left, top, right, bottom = 73, 48, w - 24, h - 58
        self.axis = None
        if bottom - top < 45:
            return
        y_values = [value for trace in chart.series.values() for value in trace]
        ymin, ymax = min(y_values), max(y_values)
        margin = 0.08 * (ymax - ymin) if ymax > ymin else max(abs(ymax) * 0.05, 0.01)
        lo, hi = ymin - margin, ymax + margin
        first, last = chart.x[0], chart.x[-1]
        span = last - first if last > first else 1.0

        def x_at(x):
            return left + (right - left) * (x - first) / span

        def y_at(y):
            return bottom - (bottom - top) * (y - lo) / (hi - lo)

        self.axis = left, top, right, bottom, first, span, x_at, y_at
        for start, end in chart.bands:
            if min(end, last) > max(start, first):
                self.create_rectangle(
                    x_at(max(start, first)), top, x_at(min(end, last)), bottom, fill="#392b2c", outline=""
                )
        for x in chart.markers:
            if first <= x <= last:
                self.create_line(x_at(x), top, x_at(x), top + 8, fill=ORANGE, width=2)
        n = min(6, max(2, int((bottom - top) / 38)))
        for i in range(n + 1):
            value = lo + i * (hi - lo) / n
            y = y_at(value)
            self.create_line(left, y, right, y, fill=BORDER)
            self.create_text(left - 10, y, text=self.t.number(f"{value:.4g}"), fill=MUTED, anchor="e", font=MONO)
        if lo < 0 < hi:
            self.create_line(left, y_at(0.0), right, y_at(0.0), fill="#647687", dash=(4, 3))
        ticks = min(8, max(2, int((right - left) / 86)))
        for i in range(ticks + 1):
            value = first + i * span / ticks
            x = x_at(value)
            self.create_line(x, top, x, bottom, fill=BORDER)
            self.create_text(x, bottom + 15, text=self.t.number(f"{value:.5g}"), fill=MUTED, font=MONO)
        self.create_text(16, 29, text=chart.unit, fill=MUTED, anchor="w", font=MONO)
        self.create_text(w - 17, 18, text=chart.x_label, fill=MUTED, anchor="e", font=SMALL)
        self.create_text(left, h - 14, text=chart.subtitle, fill=TEXT, anchor="w", font=SMALL)
        legend = []
        traces = list(zip((ACCENT, BLUE, ORANGE), chart.series.items()))
        for color, (label, _) in traces:
            legend.append((color, label))
        # Reserve the left of the header for the vertical unit.
        lx = left
        for color, label in legend:
            self.create_line(lx, 18, lx + 18, 18, fill=color, width=3)
            key = self.create_text(lx + 23, 18, anchor="w", text=label, fill=TEXT, font=SMALL)
            lx = self.bbox(key)[2] + 16
        for color, (_, values) in reversed(traces):
            coordinates = [(x_at(x), y_at(y)) for x, y in zip(chart.x, values)]
            _line(self, coordinates, fill=color, width=2 if color == ACCENT else 3, joinstyle="round")
            if len(coordinates) < 60:
                for x, y in coordinates:
                    self.create_oval(x - 3, y - 3, x + 3, y + 3, fill=color, outline=BG)

    def _hover(self, event):
        self.delete("tip")
        if not self.model or not self.axis:
            return
        left, top, right, bottom, first, span, x_at, y_at = self.axis
        if not (left <= event.x <= right and top <= event.y <= bottom):
            return
        domain = self.model.x
        target = first + span * (event.x - left) / (right - left)
        idx = min(len(domain) - 1, bisect_left(domain, target))
        if idx and abs(domain[idx - 1] - target) < abs(domain[idx] - target):
            idx -= 1
        x = x_at(domain[idx])
        self.create_line(x, top, x, bottom, fill=MUTED, dash=(2, 2), tags="tip")
        lines = [self.model.x_label + "  " + self.t.number(f"{domain[idx]:.4f}")]
        for color, (key, values) in zip((ACCENT, BLUE, ORANGE), self.model.series.items()):
            val = values[idx]
            y = y_at(val)
            lines.append(key + "  " + self.t.number(f"{val:.4f}") + " " + self.model.unit)
            self.create_oval(x - 4, y - 4, x + 4, y + 4, fill=color, outline=TITLE, tags="tip")
        anchor, dx = ("nw", 16) if x < (left + right) / 2 else ("ne", -16)
        item = self.create_text(
            x + dx, top + 14, anchor=anchor, text="\n".join(lines), font=MONO, fill=TITLE, tags="tip"
        )
        x1, y1, x2, y2 = self.bbox(item)
        box = self.create_rectangle(x1 - 8, y1 - 6, x2 + 8, y2 + 6, outline=BORDER, fill=FIELD, tags="tip")
        self.tag_lower(box, item)
