"""Operate registered beauty sliders in an isolated X11 application with real pointer input."""

import json
import subprocess
import time

import numpy as np


def center(rect):
    return (rect[0] + rect[2]) // 2, (rect[1] + rect[3]) // 2


def bounds(event):
    return tuple(event[k] for k in ("x0", "y0", "x1", "y1"))


class SliderDriver:
    def __init__(self, window, mouse, capture):
        self.window = window
        self.mouse = mouse
        self.capture = capture
        self.out = window.out
        self.controls = {
            row["field"]: row for row in json.loads((self.out.parent / "controls.json").read_text())
        }
        self.query = None
        self.filter_start = 0

    def current(self):
        events = self.window.events()
        for i in range(len(events) - 1, self.filter_start - 1, -1):
            if events[i]["phase"] == "qa_filter":
                return events[i:]
        return []

    def filter(self, label):
        if label == self.query:
            return
        # Only the private Xvfb clipboard is touched. xdotool type does not reliably
        # round-trip the Chinese labels or the center dot on a US keyboard map.
        subprocess.run(
            ["xclip", "-selection", "clipboard", "-in", "-target", "UTF8_STRING"],
            input=label.encode(),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
            check=True,
        )
        self.filter_start = len(self.window.events())
        pos = center(self.window.rect("beauty-search"))
        self.mouse("mousemove", *pos, "click", 1, "sleep", "0.06", "key", "ctrl+a", "key", "ctrl+v")
        self.window.wait("filter " + label, self.current, timeout=4)
        self.query = label

    def find(self, key):
        for event in reversed(self.current()):
            if event["phase"] == "qa_rect" and event["label"] == key:
                return bounds(event)
        return None

    def preset(self, field, preset_id):
        self.filter(self.controls[field]["label"])
        key = f"preset/{field}/{preset_id}"
        rect = self.window.wait(key, lambda: self.find(key), timeout=5)
        self.mouse("mousemove", *center(rect), "click", 1)

    def track(self, c):
        # The displayed label, e.g. 高频, can appear in two sections. Match
        # the track to its actual row and the current filtered view only.
        current = self.current()
        # A tool icon (e.g. smile) may share the field's internal name.
        rows = [bounds(e) for e in current if e["phase"] == "qa_rect" and e["label"] == c["field"]]
        if not rows:
            return None
        label = "整体" if c["paired"] else c["label"]
        for event in reversed(self.current()):
            if event["phase"] != "qa_rect" or event["label"] != label:
                continue
            rect = bounds(event)
            x, y = center(rect)
            if any(row[0] <= x <= row[2] and row[1] <= y <= row[3] for row in rows):
                return rect
        return None

    def reading(self, field, start=0):
        for event in reversed(self.window.events()[start:]):
            if event["phase"] == "qa_value" and event["field"] == field:
                return event
        return None

    def activate(self, parent, amount):
        """Manipulate the real parent control, using the same degrees as the SDK sweep."""
        c = self.controls[parent]
        self.filter(c["label"])
        self.window.wait("parent track " + parent, lambda: self.track(c), timeout=5)
        time.sleep(0.16)
        left, top, right, bottom = self.track(c)
        start = len(self.window.events())
        initial = self.reading(parent)["amount"]
        if abs(initial - amount) < 0.01:
            return
        lo, hi = c["min"], c["max"]

        def at(v):
            return round(left + (v - lo) * (right - left) / (hi - lo)), (top + bottom) // 2

        x = self.mouse
        x("mousemove", *at(initial), "sleep", "0.07", "mousedown", 1, "sleep", "0.07")
        try:
            tx, ty = at(amount)
            edge = 3 if amount == hi else (-3 if amount == lo else 0)
            x("mousemove", tx + edge, ty)
            self.window.wait("move parent " + parent, lambda: self.reading(parent, start), timeout=6)
        finally:
            x("mouseup", 1)
        self.window.wait(
            "present parent " + parent, lambda: self.window.presented(start, False), timeout=25
        )
        current = self.reading(parent)["amount"]
        if abs(current - amount) > 0.6:
            raise ValueError(f"{parent} expected {amount}, observed {current}")

    def probe(self, c):
        field = c["field"]
        self.filter(c["label"])
        self.window.wait("enabled track " + field, lambda: self.track(c), timeout=5)
        # Let a newly expanded child finish its animation, then read the current rectangle.
        time.sleep(0.18)
        left, top, right, bottom = self.track(c)
        initial = self.reading(field)["amount"]
        lo, hi = c["min"], c["max"]
        fraction = (initial - lo) / (hi - lo)
        direction = 1 if fraction <= 0.5 else -1

        def at(t):
            return round(left + t * (right - left)), (top + bottom) // 2

        x = self.mouse
        start = len(self.window.events())
        old = self.capture().crop(self.window.crop)
        x("mousemove", *at(fraction), "sleep", "0.07", "mousedown", 1, "sleep", "0.07")
        try:
            x("mousemove", *at(fraction + direction * 0.32))
            moved = self.window.wait("move " + field, lambda: self.reading(field, start), timeout=7)
        finally:
            x("mouseup", 1)
        # The SDK and the photo suites independently check spatial effects.
        # Here we require the bound control to accept, present and undo the edit.
        presented = self.window.wait(
            "present " + field, lambda: self.window.presented(start, False), timeout=24
        )
        new = self.capture().crop(self.window.crop)
        updated = self.reading(field, start)["amount"]
        diff = np.abs(np.asarray(old, dtype=np.int16) - np.asarray(new, dtype=np.int16)).max(axis=2)
        t = len(self.window.events())
        x("mousemove", *at(0.13 if fraction > 0.5 else 0.87), "click", "--repeat", 2, "--delay", 80, 1)
        restored = self.window.wait("reset " + field, lambda: self.reading(field, t), timeout=6)
        self.window.wait("present reset " + field, lambda: self.window.presented(t, False), timeout=24)
        dragged = (moved["amount"] - initial) * direction > 0 and (updated - initial) * direction > 0
        ok = dragged and abs(restored["amount"] - c["default"]) < 0.0001
        self.window.check(
            field,
            ok,
            label=c["label"],
            before=initial,
            moved=updated,
            reset=restored["amount"],
            edit=presented["edit"],
            changed_px=int((diff >= 3).sum()),
        )
        if not ok or field in ("face_slim", "body_slim", "retouch_blemish", "eye_bright", "teeth_white"):
            old.save(self.out / f"{field}-off.png")
            new.save(self.out / f"{field}-on.png")

    def run(self, selected):
        w = self.window
        w.wait("import", lambda: any(r["phase"] == "file_cmd_done" and r["ok"] for r in w.events()))
        a, b, c, d = w.rect("photo")
        w.crop = (a + 12, b + 12, c - 12, d - 12)
        self.mouse("mousemove", *center(w.rect("smile")), "click", 1)
        w.rect("beauty-search")
        w.rect("祛斑祛痘")
        w.stable()
        targets = {
            k: c for k, c in self.controls.items() if c["kind"] == "slider" and not c.get("disabled")
        }
        if selected:
            targets = {k: targets[k] for k in dict.fromkeys(selected)}
        if not targets:
            raise ValueError("no enabled sliders")
        w.data["planned"] = list(targets)
        w.data["disabled"] = [k for k, c in self.controls.items() if c.get("disabled")]
        presets = {"skin_tone_preset_amount": "skin_tone_preset", "hair_color_amount": "hair_color_preset"}
        for key, control in targets.items():
            parent = control.get("parent")
            if key == "body_slim_inc":
                parent = "body_slim"
            base = control["cases"][0]["base"]
            amount = base.get(self.controls[parent].get("recipe")) if parent else None
            preset = "eyelight_preset" if control.get("parent") == "eyelight_preset" else presets.get(key)
            try:
                if preset:
                    self.preset(preset, {"skin_tone_preset": 5, "hair_color_preset": 7}.get(preset, 4))
                elif amount is not None:
                    self.activate(parent, amount)
                self.probe(control)
            except TimeoutError as exc:
                w.check(key, False, label=control["label"], error=str(exc))
                self.query = None
                if sum(not entry["ok"] for entry in w.data["checks"][-4:]) >= 4:
                    raise RuntimeError("four consecutive UI failures; see screenshots and trace") from exc
            finally:
                (self.out / "metrics.json").write_text(json.dumps(w.data, ensure_ascii=False, indent=2))
            if preset:
                self.preset(preset, 0)
            elif amount is not None:
                self.activate(parent, self.controls[parent]["default"])
