"""Plugin UI preferences (language selection) persisted under Decky's plugin settings directory."""
import json
import os
import threading

VALID_LANGS = (
    "auto",
    "en",
    "zh-CN",
    "zh-TW",
    "ru",
    "uk",
    "ja",
    "ko",
    "es",
    "pt-BR",
    "de",
    "fr",
)
DEFAULT_LANG = "auto"


def normalize_lang(code):
    raw = str(code or "").strip()
    return raw if raw in VALID_LANGS else DEFAULT_LANG


class Settings:
    def __init__(self, settings_dir, log=print):
        self.path = os.path.join(settings_dir, "ui_settings.json")
        self.log = log
        self.lock = threading.Lock()
        self.data = {"lang": DEFAULT_LANG}
        try:
            with open(self.path, encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                self.data["lang"] = normalize_lang(loaded.get("lang"))
        except (OSError, ValueError):
            pass

    def _save(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=2)
        os.replace(tmp, self.path)

    def get_lang(self):
        with self.lock:
            return normalize_lang(self.data.get("lang"))

    def set_lang(self, code):
        raw = str(code or "").strip()
        if raw not in VALID_LANGS:
            raise ValueError(f"unsupported language {code!r}")
        with self.lock:
            self.data["lang"] = raw
            self._save()
        self.log(f"settings: lang -> {raw}")
        return raw

    def get_all(self):
        return {"lang": self.get_lang()}
