"""Linux real-window checks. Run only as a child of qa.py in a private Xvfb."""

import hashlib
import itertools
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageGrab
from suites import PHOTOS


def x(*args):
    return subprocess.run(
        ["xdotool", *map(str, args)], check=True, timeout=10, capture_output=True, text=True
    ).stdout.strip()


def fixture(folder):
    # Asymmetric exposure chart with texture at two scales and ample midtones.
    y, u = np.mgrid[:1350, :1800]
    grid = ((u // 83 + y // 71) % 2) * 44
    a = np.stack((u // 14 + 36 + grid, y // 10 + 24 + grid, 98 + grid), axis=2).astype("uint8")
    for name, rgb in [("01.jpg", a), ("02.jpg", 255 - a[:, ::-1])]:
        Image.fromarray(rgb).save(folder / name, quality=96)
    return [folder / "01.jpg", folder / "02.jpg"]


def image():
    return ImageGrab.grab(xdisplay=os.environ["DISPLAY"]).convert("RGB")


def rgb(im):
    return np.asarray(im, dtype=np.float32)


def diff(a, b):
    return np.abs(rgb(a) - rgb(b))


def board(out, a, b):
    change = Image.fromarray(np.minimum(diff(a, b) * 8, 255).astype("uint8"))
    sheet = Image.new("RGB", (a.width * 3, a.height))
    for i, tile in enumerate([a, b, change]):
        sheet.paste(tile, (a.width * i, 0))
    sheet.save(out, quality=95, subsampling=0)


class Window:
    def __init__(self, out, proc, data):
        self.out, self.proc, self.data = out, proc, data
        self.path = out / "trace.jsonl"
        self.win = self.wait("open window", self.find)
        x("windowsize", "--sync", self.win, 1240, 920)
        x("windowfocus", "--sync", self.win)
        x("mousemove", 60, 304)
        self.wait("import and present", lambda: self.presented(0))
        self.wait("window size", lambda: "WIDTH=1240" in x("getwindowgeometry", "--shell", self.win))
        self.stable()
        self.legacy = not any(r["phase"] == "qa_rect" for r in self.events())
        self.data["layout"] = "v0.2.8" if self.legacy else "trace"
        if self.legacy and os.getenv("PM_QA_LEGACY") != "1":
            raise RuntimeError("missing qa_rect observations for current desktop")

    @staticmethod
    def find():
        try:
            return x("search", "--onlyvisible", "--name", "PixelMaster Studio").splitlines()[0]
        except (subprocess.CalledProcessError, IndexError):
            return None

    def events(self):
        if not self.path.exists():
            return []
        # The writer is asynchronous. Retain complete records across reads and log rotations.
        with self.path.open("rb") as source:
            stat = os.fstat(source.fileno())
            if getattr(self, "log_inode", None) != stat.st_ino:
                self.log_inode = stat.st_ino
                self.log_offset = 0
            source.seek(self.log_offset)
            block = source.read()
        if not hasattr(self, "records"):
            self.records = []
        end = block.rfind(b"\n") + 1
        if end:
            self.records.extend(json.loads(line) for line in block[:end].splitlines() if line)
            self.log_offset += end
        return self.records

    def wait(self, what, predicate, timeout=65):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if self.proc.poll() is not None:
                raise RuntimeError(f"desktop exited {self.proc.returncode} during {what}")
            failed = next((r for r in self.events() if r.get("status") in ("failed", "error")), None)
            if failed:
                raise RuntimeError(f"{what}: {failed}")
            result = predicate()
            if result:
                return result
            time.sleep(0.04)
        raise TimeoutError(what)

    def rect(self, label):
        if self.legacy:
            return {"曝光": (913, 640, 1175, 652), "photo": (224, 140, 668, 686)}[label]

        def locate():
            for r in reversed(self.events()):
                if r.get("phase") == "qa_rect" and r.get("label") == label and r["x1"] <= 1240:
                    return tuple(r[k] for k in ("x0", "y0", "x1", "y1"))

        return self.wait("locate " + label, locate)

    def presented(self, start, quality=None, source=None):
        events = self.events()[start:]
        for r in reversed(events):
            if r["phase"] != "frame_presented" or (source is not None and source != r["source"]):
                continue
            if quality is None or any(
                e.get("phase") in ("direct_gpu_grade", "sdk_exec", "render_submit")
                and e.get("interactive") is quality
                and e.get("source") == r["source"]
                and e.get("edit") == r["edit"]
                and e["ts_ms"] <= r["ts_ms"]
                for e in events
            ):
                return r

    def stable(self):
        end = time.monotonic() + 30
        prev = None
        same_since = time.monotonic()
        while time.monotonic() < end:
            capture = image().crop((199, 180, 653, 630))
            sample = capture.resize((80, 80)).tobytes()
            if sample != prev:
                prev, same_since = sample, time.monotonic()
            if time.monotonic() - same_since > 0.38:
                return
            time.sleep(0.07)
        raise TimeoutError("canvas did not settle")

    def check(self, name, ok, **details):
        self.data["checks"].append(dict(name=name, ok=bool(ok), **details))
        print(name, "PASS" if ok else "FAIL", details, flush=True)
        if not ok:
            image().save(self.out / f"failed-{name}.jpg", quality=96)

    def snap(self, name):
        im = image().crop(self.crop)
        im.save(self.out / f"{name}.png")
        return im

    def key(self, key, name):
        t = len(self.events())
        x("key", "--clearmodifiers", key)
        self.wait(key, lambda: self.presented(t))
        self.stable()
        return self.snap(name)

    def drag(self, label, fractions):
        left, top, right, bottom = self.rect(label)

        def at(f):
            return round(left + f * (right - left)), (top + bottom) // 2

        t = len(self.events())
        x("mousemove", *at(fractions[0]), "sleep", "0.12", "mousedown", 1, "sleep", "0.11")
        captures = []
        try:
            for f in fractions[1:]:
                i = len(self.events())
                x("mousemove", *at(f))
                self.wait(f"drag {label} {f}", lambda start=i: self.presented(start, True))
                captures.append(image().crop(self.crop))
        finally:
            x("mouseup", 1)
        self.wait("settled " + label, lambda: self.presented(t, False))
        self.stable()
        events = self.events()[t:]
        values = [r["value"] for r in events if r.get("kind") == "slider" and r["target"] == label]
        times = [r["e2e_ms"] for r in events if r["phase"] == "frame_presented"]
        self.check(
            "drag-" + label,
            len(values) >= 1 and all(a < b for a, b in itertools.pairwise(values)),
            values=values,
            present_ms=times,
        )
        for i, im in enumerate(captures):
            im.save(self.out / f"drag-{label}-{i}.png")
        return captures

    def export(self, home, edited):
        x("key", "ctrl+shift+e")

        def read_export():
            for path in (home / "pixelmaster_export").glob("01*.jpg"):
                try:
                    with Image.open(path) as f:
                        return f.convert("RGB")
                except OSError:  # encoder has not closed the output yet
                    continue

        exported = self.wait("quick export", read_export, timeout=90)
        self.check("output-size", exported.size == (1800, 1350), size=exported.size)
        a, b, c, d = self.rect("photo")
        scaled = exported.resize((c - a, d - b), Image.Resampling.BOX)
        tile = scaled.crop((12, 12, scaled.width - 12, scaled.height - 12))
        gap = diff(tile, edited)
        self.check(
            "preview-export",
            gap.mean() < 4 and np.percentile(gap, 95) <= 8,
            mean=float(gap.mean()),
            p95=float(np.percentile(gap, 95)),
        )
        board(self.out / "export-x8.jpg", edited, tile)

    def run(self, photos, home):
        events = self.events()
        self.check("import", any(r["phase"] == "file_cmd_done" and r["ok"] for r in events))
        x0, y0, x1, y1 = self.rect("photo")
        self.crop = (x0 + 12, y0 + 12, x1 - 12, y1 - 12)
        base = self.snap("01-before")
        self.check("canvas", min(base.size) > 250 and rgb(base).std() > 12, crop=self.crop)
        frames = self.drag("曝光", [0.5, 0.535, 0.571, 0.605])
        after = self.snap("02-exposure")
        board(self.out / "exposure-x8.jpg", base, after)
        gain = [round(float((rgb(im) - rgb(base)).mean()), 3) for im in frames + [after]]
        self.check("exposure", gain[-1] > 3 and gain[0] > 0 and gain[2] > gain[1] > gain[0], gain=gain)
        gap = float(np.percentile(diff(frames[-1], after), 95))
        self.check("drag-settle", gap <= 5, p95=gap)
        if not self.legacy and not photos:
            self.export(home, after)
        # Test an off-thumb double click, including the intermediate event stream.
        a, b, c, d = self.rect("曝光")
        i = len(self.events())
        x("mousemove", a + 42, (b + d) // 2, "click", "--repeat", 2, "--delay", 80, 1)
        self.wait("reset", lambda: self.presented(i))
        self.stable()
        reset = self.snap("03-reset")
        values = [r["value"] for r in self.events()[i:] if r.get("kind") in ("slider", "slider_reset")]
        err = float(diff(reset, base).mean())
        self.check("double-click", values == [0] and err < 1, events=values, mae=err)
        x("key", "Escape", "mousemove", 440, 400)
        undo = self.key("ctrl+z", "04-undo")
        redo = self.key("ctrl+shift+z", "05-redo")
        self.check("undo-redo", diff(undo, after).mean() < 1 and diff(redo, base).mean() < 1)
        zoom = self.key("ctrl+1", "06-zoom")
        self.check("zoom", rgb(zoom).std() > 10 and diff(base, zoom).mean() > 5)
        fit = self.key("ctrl+0", "07-fit")
        self.check("fit", diff(fit, base).mean() < 1)
        other = self.key("Right", "08-next")
        self.check("switch", diff(other, base).mean() > 10 and rgb(other).std() > 10)
        first_return_event = len(self.events())
        again = self.key("Left", "09-return")
        self.check("return", diff(again, base).mean() < 1)
        opens = [e["detail"] for e in self.events()[first_return_event:] if e["phase"] == "sdk_open"]
        self.check("decoded-cache", any("cache_hit=true" in line for line in opens), opens=opens)
        if photos:
            self.key("Right", "10-portrait")
            a, b, c, d = self.rect("smile")
            x("mousemove", (a + c) // 2, (b + d) // 2, "click", 1)
            self.rect("祛斑祛痘")
            self.stable()
            before = self.snap("11-skin")
            dragged = self.drag("祛斑祛痘", [0, 0.5, 1])
            skin = self.snap("12-skin")
            board(self.out / "blemish-x8.jpg", before, skin)
            delta = diff(before, skin).max(axis=2)
            # Independent landmark boxes for DSC04494 in the fit-to-window view.
            # Keep the background and eyes independent of the production parser.
            if before.size != (478, 728):
                raise ValueError(f"unexpected annotated canvas dimensions: {before.size}")
            face = delta[151:239, 181:255]
            eyes = np.concatenate([delta[179:190, 195:210].ravel(), delta[176:186, 220:235].ravel()])
            outside = delta.copy()
            outside[151:239, 181:255] = 0
            active = int(np.count_nonzero(face >= 3))
            self.check("blemish", active >= 20, changed_px=active, peak=float(face.max()))
            self.check(
                "protect",
                eyes.max() <= 2 and outside.max() <= 2,
                eye_peak=float(eyes.max()),
                outside_peak=float(outside.max()),
            )
            gap = diff(dragged[-1], skin)[151:239, 181:255]
            self.check(
                "skin-settle",
                gap.max() <= 10 and np.percentile(gap, 95) <= 3,
                peak=float(gap.max()),
                p95=float(np.percentile(gap, 95)),
            )
            i = len(self.events())
            x("key", "Escape", "mousemove", 440, 400)
            self.key("Left", "13-back")
            restored = self.key("Right", "14-reopen")
            gap = diff(restored, skin)
            self.check("photo-edit-replay", gap.max() <= 2, peak=float(gap.max()))
            stages = [
                e
                for e in self.events()[i:]
                if e["phase"] == "sdk_exec" and e.get("opening") and e.get("prelim_ms", 0) > 0
            ]
            installs = [e["detail"] for e in self.events()[i:] if e["phase"] == "ai_analysis_install"]
            self.check(
                "analysis-reuse",
                not stages and any("from_cache=true" in e for e in installs),
                preliminary_frames=len(stages),
                installs=installs,
            )
            return skin

    def save_close(self, home):
        (project,) = (home / "PixelMaster Native").glob("*.pmn")
        previous = project.stat().st_mtime_ns
        x("key", "ctrl+s")
        self.wait("project write", lambda: project.stat().st_mtime_ns != previous)
        # Xvfb has no window manager. Restart the isolated process after the
        # explicit save, without assuming that the AppImage wrapper owns X11.
        self.stable()
        pid = int(x("getwindowpid", self.win))
        if pid <= 1 or os.getpgid(pid) != os.getpgrp():
            raise RuntimeError("unexpected X11 client outside this QA process group")
        os.kill(pid, signal.SIGTERM)
        self.proc.wait(timeout=15)
        return project

    def verify_reopen(self, expected, crop):
        self.crop = crop
        selects = [e["target"] for e in self.events() if e.get("kind") == "photo_select"]
        if selects and selects[-1] == "DSC00173.jpg":
            self.key("Right", "15-reselected")
        self.wait(
            "reopen edited photo", lambda: any(e["phase"] == "ai_analysis_install" for e in self.events())
        )
        self.stable()
        restored = self.snap("16-restarted")
        peak = float(diff(restored, expected).max())
        self.check("project-restart", peak <= 2, peak=peak)
        installs = [e["detail"] for e in self.events() if e["phase"] == "ai_analysis_install"]
        self.check("disk-reuse", any("from_cache=true" in e for e in installs), installs=installs)


def main():
    if "xvfb-run." not in os.environ.get("XAUTHORITY", ""):
        raise RuntimeError("run via scripts/qa.py to allocate an isolated display")
    binary, out, *photos = map(Path, sys.argv[1:])
    sliders = out.name == "sliders"
    out.mkdir(exist_ok=True)
    data = {"status": "FAIL", "checks": [], "vk_driver": os.getenv("VK_DRIVER_FILES", "system")}
    try:
        with tempfile.TemporaryDirectory(dir=out) as folder:
            home = Path(folder)
            files = (
                [photos[0] / name for name in ("DSC00173.jpg", "DSC04494.jpg")] if photos else fixture(home)
            )
            if sliders:
                files = [photos[0] / "DSC07526.jpg"]
            data["inputs"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
            if photos:
                if any(data["inputs"][p.name] != PHOTOS[p.name] for p in files):
                    raise ValueError("image hashes changed; verify the annotated regions")
                if sliders:
                    # A short proxy keeps the long input sweep independent of full-image VRAM.
                    from PIL import ImageOps

                    proxy = home / "portrait.png"
                    with Image.open(files[0]) as original:
                        im = ImageOps.exif_transpose(original).convert("RGB")
                        im.thumbnail((1536, 1536), Image.Resampling.LANCZOS)
                        im.save(proxy)
                        data["proxy"] = im.size
                    files = [proxy]
                else:
                    files = [shutil.copyfile(p, home / p.name) for p in files]
            env = dict(
                os.environ,
                HOME=folder,
                TMPDIR=folder,
                XDG_CONFIG_HOME=str(home / "config"),
                XDG_CACHE_HOME=str(home / "cache"),
                XDG_DATA_HOME=str(home / "data"),
                XDG_RUNTIME_DIR=folder,
                PM_AI_CACHE_DIR=str(home / "ai"),
                PM_QA_LAYOUT="1",
                PM_PORTRAIT_TRACE="1",
                PM_TRACE_LOG=str(out / "trace.jsonl"),
            )
            for phase in ["edit", "restart"] if photos and not sliders else ["edit"]:
                work = out if phase == "edit" else out / phase
                work.mkdir(exist_ok=True)
                env["PM_TRACE_LOG"] = str(work / "trace.jsonl")
                with subprocess.Popen([binary, *files], env=env, cwd=home) as proc:
                    try:
                        driver = Window(work, proc, data)
                        if sliders:
                            from sliders import SliderDriver

                            SliderDriver(driver, x, image).run([str(v) for v in photos[1:]])
                        elif phase == "edit":
                            skin = driver.run(bool(photos), home)
                            if photos:
                                crop = driver.crop
                                files = [driver.save_close(home)]
                        else:
                            driver.verify_reopen(skin, crop)
                        if not (photos and phase == "edit") and proc.poll() is not None:
                            raise RuntimeError(f"desktop exited {proc.returncode}")
                    finally:
                        image().save(work / "last.jpg", quality=95)
                        if proc.poll() is None:
                            proc.terminate()
                            try:
                                proc.wait(timeout=5)
                            except subprocess.TimeoutExpired:
                                proc.kill()
            if data["checks"] and all(c["ok"] for c in data["checks"]):
                data["status"] = "PASS"
    except Exception as exc:
        data.update(status="FAIL", error=str(exc))
        raise
    finally:
        (out / "metrics.json").write_text(json.dumps(data, ensure_ascii=False, indent=2))
    return 0 if data["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
