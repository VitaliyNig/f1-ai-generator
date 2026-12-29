"""Translate human-readable text at the desktop boundary only.

Keep CLI choices, machine identifiers, paths and original JSON values intact.
"""

from dataclasses import replace
import os
from pathlib import Path
import re

from .ui_ru import RU


CAPABILITIES = {
    "inspect": "состав пакета", "vtf": "VTF", "profiles": "профили скорости", "braking": "торможение",
    "native_brakes": "таблицы торможения", "native_vp": "профили VP", "measured": "замеры",
    "trn": "покрытие TRN", "native_pit_limits": "лимиты пит-лейна", "strategy": "стратегия",
    "export": "экспорт", "trajectory": "траектория", "native_reference": "эталоны",
    "pit_clearance": "габариты пит-лейна",
}


def _language_file():
    folder = os.environ.get("LOCALAPPDATA") if os.name == "nt" else os.environ.get("XDG_CONFIG_HOME")
    base = Path(folder) if folder else Path.home() / ".config"
    return base / "F1 AI Generator" / "language.txt"


def remember_language(lang):
    """Persist only an explicitly chosen display language, never paths or job contents."""
    if lang not in ("ru", "en"):
        raise ValueError("Unknown desktop language")
    try:
        path = _language_file()
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.is_symlink() and not path.parent.is_symlink() and not path.parent.is_junction():
            path.write_text(lang, encoding="ascii")
    except OSError:
        # A read-only profile still allows changing language for the current session.
        pass


def language():
    """Start in English on every system unless the user selected a language."""
    try:
        with _language_file().open("rb") as stream:
            preferred = stream.read(3)
        if preferred in (b"ru", b"en"):
            return preferred.decode("ascii")
    except OSError:
        pass
    return "en"


class Words:
    def __init__(self, lang="en"):
        self.ru = lang == "ru"

    def __call__(self, english):
        return RU.get(english, english) if self.ru else english

    def choose(self, ru, en):
        return ru if self.ru else en

    def number(self, value):
        if not self.ru:
            return value
        return re.sub(r"(?<=\d)\.(?=\d)", ",", str(value))

    def status(self, value):
        if not self.ru:
            return value
        if value in RU:
            return RU[value]
        return self(value.title()).upper() if value.isupper() else value

    def progress(self, text):
        if not self.ru or text in RU:
            return self(text)
        if text.startswith("Starting "):
            return "Запускаем расчёт"
        if text.startswith("Physics case "):
            return "Физический тест    " + text[13:]
        if "/" in text:
            return text.replace("_vehicle_package/", "  /  ").replace("_", " ")
        return text

    def detail(self, text):
        text = str(text)
        if not self.ru or text in RU:
            return self(text)
        for key, label in (("package", "ZIP трассы"), ("game", "папку игры"), ("report", "JSON профиля"),
                           ("csv", "запись телеметрии"), ("before", "эталонный отчёт"),
                           ("after", "второй отчёт")):
            if text in {f"Choose the {key} input.", f"Select an existing {key} file."}:
                return "Выберите " + label + "."
        if text.startswith("Pit fitting requires the standard"):
            return "Для подбора линии нужны городская ширина, штатное рулевое управление и твёрдое покрытие."
        if text.startswith("Unavailable for the detected build"):
            return "Текущая версия игры не поддерживает " + self.capabilities(text.split(": ", 1)[-1]) + "."
        if "--keep-guidance" in text:
            return "Разметка содержит особые указания автора. Сохраните исходные подсказки."
        if text.startswith(("No such file", "[WinError 2]", "[Errno 2]")):
            return "Файл или папка недоступны. Проверьте путь."
        if "Permission denied" in text:
            return "Нет доступа к файлу. Проверьте права на папку и закройте открытый ZIP."
        if text.startswith("argument ") and "invalid" in text:
            return "Проверьте значение параметра " + text.split(":", 1)[0].split(" ", 1)[1]
        if text.startswith(("Unsupported", "Incompatible")):
            return "Формат или версия не поддерживаются. Технические сведения сохранены в отчёте JSON."
        return text

    def notice(self, value):
        if not self.ru or value in RU:
            return self(value)
        if value.startswith("Whole-lap targets outside bounds on input and output: "):
            names = ", ".join(self(item) for item in value.split(": ", 1)[1].split(", "))
            return "До и после расчёта не везде соблюдены требования к линии. Проверьте " + names + "."
        if value.startswith("Candidate rejected by "):
            return "Расчётная линия отклонена по результатам проверок. " + value.split(" by ", 1)[-1]
        if value.startswith("PIT clearance Rejected."):
            return "Замечания к пит-лейну перечислены выше. Автоматическая коррекция не снимает оставшиеся ограничения."
        return self.detail(value)

    def capabilities(self, text):
        if not self.ru:
            return text
        return ", ".join(CAPABILITIES.get(key, key) for key in text.split(", "))

    def quantity(self, value):
        if not self.ru or not isinstance(value, str) or value in RU:
            return self(value)
        # Only numbers with known units, never game versions, filenames or hashes.
        match = re.fullmatch(r"([+−\-0-9.,]+) (m|s|kg|m/s|km/h|N|%)", value)
        if match:
            return self.number(match[1]) + " " + self(match[2])
        return value

    def chart(self, model):
        if not self.ru:
            return model
        title = self(model.title)
        for old, new in (("Speed gap / ", "Разница скорости / "), ("Law effect / ", "Влияние модели / ")):
            if title.startswith(old):
                title = new + self(title[len(old):])
        note = self(model.subtitle)
        if note == model.subtitle:
            for a, b in (("First available state", "Первый режим"), ("Dry", "Сухо"), ("VP row", "Строка VP"),
                         (" kg", " кг"), ("Native row", "Строка"),
                         ("One stored mode and state", "Один режим и состояние")):
                note = note.replace(a, b)
            note = self.number(re.sub(r"(?<=\d) s$", " с", note))
        return replace(model, title=title, x_label=self(model.x_label), unit=self(model.unit),
                       series={self(k): v for k, v in model.series.items()}, subtitle=note)
