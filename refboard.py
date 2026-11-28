"""
RefBoard - a PureRef-style reference board with its own file format (.rboard),
duplicate detection, and a best-effort PureRef (.pur) importer.

Install:  pip install PySide6 pillow
Run:      python refboard.py [board.rboard | images... | file.pur]

Everything is in the right-click menu (no menu bar). Shortcuts
  Drop files/folders / Ctrl+V          add images at the mouse position
  Mouse wheel / middle-drag            zoom / pan
  Left drag                            move (magnet snaps to other images), rubber-band select
  Corner handles                       resize      Edge handles   crop
  + / -   [ / ]                        scale / rotate selected    F  fit all
  Ctrl+P / Ctrl+Alt+N,D,O,A,R          arrange (Optimal/Randomly give a NEW random packing every time)
  Ctrl+Arrows    align      Ctrl+Alt+Arrows  normalize
  Select 2+ images             corner handles of the selection box resize them all together
  Images > Arrange > Boundary  draw / pick the area the images get packed into (Esc cancels drawing)
  Canvas > Show utilized area  PureRef-style canvas area; colors in Settings (Ctrl+U)
  Window title bar             hidden until the mouse touches the top edge of the window
  Shift + click / drag         keep adding to the selection (Ctrl toggles too)
  Hold Backspace + left drag   pan, same as middle-drag
  Ctrl+W lock window size   Ctrl+R lock canvas (images and videos can be selected, but not moved; drag pans)
  Double-click an image/video  frame it (fit it to the window)     Space  play / pause the selected (or hovered) video
  Ctrl+H (or right-click > Back to home screen) go back to the home screen
  Home screen: pick the boards folder in 'Configurar'; right-click a card to pin / favourite it
  Ctrl+wheel on the home screen = thumbnail size   - all shortcuts editable in Settings
  Ctrl+U settings   Ctrl+Z / Ctrl+Shift+Z undo / redo   Ctrl+D find duplicates   Ctrl+K new board
"""
import hashlib, io, json, math, mmap, os, random, re, shutil, struct, subprocess, sys, threading, time, zipfile, tempfile
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed

from PIL import Image, ImageSequence
import cv2
from PySide6.QtCore import QBuffer, QIODevice, QEvent, QObject, QPoint, QPointF, QRect, QRectF, QSettings, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import (QAction, QActionGroup, QColor, QCursor, QDesktopServices, QFont, QFontMetrics,
                           QGuiApplication, QIcon, QImage, QKeySequence, QLinearGradient, QMouseEvent, QPainter,
                           QPainterPath, QPalette, QPen, QPixmap, QPolygonF, QTransform)
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QFrame,
                               QGraphicsItem, QGraphicsScene, QGraphicsView, QGridLayout, QGroupBox, QHBoxLayout,
                               QHeaderView, QInputDialog, QKeySequenceEdit, QLabel, QLineEdit, QListWidget,
                               QMainWindow, QMenu, QMessageBox, QProgressDialog, QPushButton, QScrollArea, QSlider,
                               QDoubleSpinBox, QSpinBox, QStackedWidget, QSplitter, QStyle, QTabWidget, QTableWidget, QVBoxLayout, QWidget)

THUMB = 384            # thumbnail size stored in the board file
FULL_MAX = 4096        # max decoded size when zoomed in
NEAR = 5               # max dHash distance (of 64 bits) for "similar" images
# Pillow's registered decoders provide broad image coverage (TIFF, TGA, ICO,
# PSD where supported, etc.); Qt/OpenCV handle the common video containers.
EXTS = set(Image.registered_extensions()) | {".heic", ".heif", ".avif"}
VIDEO_EXTS = {".mp4", ".m4v", ".mov", ".avi", ".mkv", ".webm", ".mpg", ".mpeg", ".m4v", ".3gp", ".ts", ".mts", ".m2ts", ".wmv", ".flv", ".ogv"}
EXT_OF = {fmt: ext.lstrip(".") for ext, fmt in Image.registered_extensions().items()}
EXT_OF.update({"JPEG": "jpg", "TIFF": "tiff", "TGA": "tga", "ICO": "ico"})
SHIFTS = (0, 11, 22, 33, 44, 55)   # 6 chunks -> any pair within 5 bits shares a chunk


# ---------------------------------------------------------------- image helpers
def qimg(im):
    im = im.convert("RGBA")
    w, h = im.size
    return QImage(im.tobytes(), w, h, 4 * w, QImage.Format.Format_RGBA8888).copy()


def dhash(rgba):
    bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    g = Image.alpha_composite(bg, rgba).convert("L").resize((9, 8), Image.Resampling.BILINEAR).tobytes()
    v = 0
    for r in range(8):
        for c in range(8):
            v = (v << 1) | (g[r * 9 + c] > g[r * 9 + c + 1])
    return v


def decode_small(data):
    im = Image.open(io.BytesIO(data))
    ext, (w, h) = EXT_OF.get(im.format or "", "png"), im.size
    im.draft("RGB", (THUMB * 2, THUMB * 2))      # fast reduced JPEG decode
    im.load()
    im.thumbnail((THUMB, THUMB), Image.Resampling.LANCZOS, reducing_gap=None)
    return ext, w, h, im.convert("RGBA")


def analyze(data):
    ext, w, h, rgba = decode_small(data)
    buf = io.BytesIO()
    rgba.save(buf, "WEBP", quality=90)
    return dict(hash=hashlib.sha256(data).hexdigest(), ext=ext, w=w, h=h, dh=f"{dhash(rgba):016x}",
                size=len(data), thumb=buf.getvalue(), timg=qimg(rgba))


def analyze_video(data, source_ext=".mp4"):
    # Keep the real container suffix so OpenCV/FFmpeg can select the right demuxer.
    suffix = source_ext.lower() if source_ext.lower() in VIDEO_EXTS else ".mp4"
    fd, tmp = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    try:
        with open(tmp, "wb") as f: f.write(data)
        cap = cv2.VideoCapture(tmp)
        ok, frame = cap.read()
        cap.release()
        if not ok: raise ValueError("Unsupported or unreadable video")
        im = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).convert("RGBA")
        w, h = im.size
        im.thumbnail((THUMB, THUMB))
        buf = io.BytesIO(); im.save(buf, "WEBP", quality=82)
        return dict(hash=hashlib.sha256(data).hexdigest(), ext=suffix.lstrip("."), w=w, h=h,
                    dh=f"{dhash(im):016x}", size=len(data), thumb=buf.getvalue(),
                    timg=qimg(im), kind="video")
    finally:
        try: os.unlink(tmp)
        except OSError: pass


def fingerprint(path):
    data = open(path, "rb").read()
    _, w, h, rgba = decode_small(data)
    return dict(path=path, hash=hashlib.sha256(data).hexdigest(), dh=dhash(rgba), w=w, h=h, size=len(data))


def nat(s):
    """natural sort key: 'img2' < 'img10'"""
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", (s or "").lower())]


class MaxRects:
    """MaxRects bin packer (the family PureRef-style 'optimal' arrangements come from)."""

    def __init__(self, w, h):
        self.free = [(0.0, 0.0, float(w), float(h))]

    def place(self, w, h, heur):
        best = None
        for fx, fy, fw, fh in self.free:
            if w <= fw + 1e-6 and h <= fh + 1e-6:
                lw, lh = fw - w, fh - h
                if heur == 0:
                    sc = (min(lw, lh), max(lw, lh))            # best short side fit
                elif heur == 1:
                    sc = (max(lw, lh), min(lw, lh))            # best long side fit
                elif heur == 2:
                    sc = (fw * fh - w * h, min(lw, lh))        # best area fit
                else:
                    sc = (fy + h, fx)                          # top-left
                if best is None or sc < best[0]:
                    best = (sc, fx, fy)
        if best is None:
            return None
        _, x, y = best
        self._split(x, y, w, h)
        return x, y

    def _split(self, x, y, w, h):
        keep, new = [], []
        for r in self.free:
            fx, fy, fw, fh = r
            if x >= fx + fw or x + w <= fx or y >= fy + fh or y + h <= fy:
                keep.append(r)
                continue
            if x > fx:
                new.append((fx, fy, x - fx, fh))
            if x + w < fx + fw:
                new.append((x + w, fy, fx + fw - x - w, fh))
            if y > fy:
                new.append((fx, fy, fw, y - fy))
            if y + h < fy + fh:
                new.append((fx, y + h, fw, fy + fh - y - h))

        def inside(a, b):                                       # a fully inside b
            return (b[0] <= a[0] + 1e-6 and b[1] <= a[1] + 1e-6 and
                    b[0] + b[2] >= a[0] + a[2] - 1e-6 and b[1] + b[3] >= a[1] + a[3] - 1e-6)
        out = list(keep)
        for i, a in enumerate(new):
            if a[2] < 1e-6 or a[3] < 1e-6:
                continue
            if any(inside(a, b) for b in keep):
                continue
            if any(inside(a, b) and (a != b or j < i) for j, b in enumerate(new) if j != i):
                continue
            out.append(a)
        self.free = out


def pack_layout(sizes, gap, box, aspect, jitter):
    """sizes {key: (w, h)}.  box=(W, H) -> pack inside it (shrinking everything uniformly if it can't fit);
    box=None -> find the smallest box of about `aspect` that fits.  Every call uses fresh randomness:
    random insertion order (jitter = how far from 'biggest first') and a random placement heuristic.
    Returns ({key: (x, y)}, scale) or None."""
    keys = list(sizes)
    # Keep the MaxRects "packed collage" layout at every board size. For large
    # boards, spend fewer randomized attempts rather than switching to row layout.
    count = len(keys)
    tries = 1 if count > 1800 else 2 if count > 700 else 4 if count > 250 else 10

    def attempt(scale, W, H):
        sz = {k: (w * scale + gap, h * scale + gap) for k, (w, h) in sizes.items()}
        for attempt_no in range(tries):
            heur = (attempt_no % 4) if count <= 700 else 0
            order = sorted(keys, key=lambda k: -max(sz[k]) * math.exp(random.gauss(0, jitter)))
            mr, pos = MaxRects(W + gap, H + gap), {}
            for k in order:
                p = mr.place(sz[k][0], sz[k][1], heur)
                if p is None:
                    break
                pos[k] = p
            else:
                return pos
        return None

    if box:
        W, H = box
        if W < 2 or H < 2:
            return None
        pos = attempt(1.0, W, H)
        if pos:
            return pos, 1.0
        lo, hi, best = 0.0, 1.0, None
        for _ in range(8):                                      # fast scale search
            mid = (lo + hi) / 2
            p = attempt(mid, W, H)
            if p:
                lo, best = mid, p
            else:
                hi = mid
        return (best, lo) if best else None
    area = sum((w + gap) * (h + gap) for w, h in sizes.values())
    mw, mh = max(w for w, h in sizes.values()), max(h for w, h in sizes.values())
    W = math.sqrt(area * 1.05 * aspect)
    H = W / aspect
    for _ in range(400):
        W, H = max(W, mw), max(H, mh)
        pos = attempt(1.0, W, H)
        if pos:
            return pos, 1.0
        W, H = W * 1.035, H * 1.035
    return None


def flow_layout(order, sizes, gap, width, box_h=None):
    """Rows in the given order.  With box_h, shrinks everything uniformly until the rows fit."""
    maxw = max(sizes[k][0] for k in order)

    def run(s):
        x = y = rowh = 0.0
        pos = {}
        for k in order:
            w, h = sizes[k][0] * s, sizes[k][1] * s
            if x and x + w > width:
                x, y, rowh = 0.0, y + rowh + gap, 0.0
            pos[k] = (x, y)
            x += w + gap
            rowh = max(rowh, h)
        return pos, y + rowh
    s = 1.0
    if box_h is None:
        return run(1.0)[0], 1.0
    s = min(1.0, width / maxw)
    lo, hi = 0.0, s
    pos, tot = run(hi)
    if tot <= box_h:
        return pos, hi
    for _ in range(30):
        mid = (lo + hi) / 2
        p, t = run(mid)
        if t <= box_h:
            lo = mid
        else:
            hi = mid
    return run(lo)[0], lo


def enable_explorer_previews():
    """Windows: let Explorer show the preview JPEG stored at the top of every .rboard.
    Uses the built-in Photo thumbnail provider (current user only, no admin needed)."""
    import ctypes, winreg
    key = winreg.CreateKey(winreg.HKEY_CURRENT_USER,
                           r"Software\Classes\.rboard\ShellEx\{e357fccd-a995-4576-b01f-234630154e96}")
    winreg.SetValueEx(key, "", 0, winreg.REG_SZ, "{C7657C4A-9F68-40fa-A4DF-96BC08EB3551}")
    winreg.CloseKey(key)
    ctypes.windll.shell32.SHChangeNotify(0x08000000, 0, None, None)     # SHCNE_ASSOCCHANGED


def icon_path():
    """refboard.ico next to the script / the .exe (or inside the PyInstaller bundle)"""
    bases = [getattr(sys, "_MEIPASS", None), os.path.dirname(os.path.abspath(sys.executable)),
             os.path.dirname(os.path.abspath(__file__))]
    for b in bases:
        if b and os.path.isfile(os.path.join(b, "refboard.ico")):
            return os.path.join(b, "refboard.ico")
    return None


def register_file_association():
    """Windows, current user only (no admin): double-clicking a .rboard opens it in RefBoard.
    Keeps the Explorer-preview key (ShellEx) untouched."""
    import ctypes, winreg
    if getattr(sys, "frozen", False):
        cmd, icon = f'"{sys.executable}" "%1"', f"{sys.executable},0"
    else:
        pyw = os.path.join(os.path.dirname(sys.executable), "pythonw.exe")      # pythonw = no console window
        pyw = pyw if os.path.isfile(pyw) else sys.executable
        cmd, ico = f'"{pyw}" "{os.path.abspath(__file__)}" "%1"', icon_path()
        icon = f"{ico},0" if ico else f"{pyw},0"

    def put(path, val):
        k = winreg.CreateKey(winreg.HKEY_CURRENT_USER, r"Software\Classes" + path)
        winreg.SetValueEx(k, "", 0, winreg.REG_SZ, val)
        winreg.CloseKey(k)
    put(r"\.rboard", "RefBoard.Board")
    put(r"\RefBoard.Board", "RefBoard board")
    put(r"\RefBoard.Board\DefaultIcon", icon)
    put(r"\RefBoard.Board\shell\open\command", cmd)
    ctypes.windll.shell32.SHChangeNotify(0x08000000, 0, None, None)             # SHCNE_ASSOCCHANGED


def reveal(path):
    if sys.platform == "win32":
        subprocess.Popen(["explorer", "/select,", os.path.normpath(path)])
    else:
        QDesktopServices.openUrl(QUrl.fromLocalFile(os.path.dirname(path)))


# ---------------------------------------------------------------- .pur recovery
PNG_SIG, JPG_SIG = b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff"
REC = re.compile(rb"(?:JPEG|PNG|WEBP|GIF|BMP|png|jpg|jpeg|webp|gif)[0-9a-f]{32}")  # PureRef 2.x metadata record


def _png_end(m, s):
    p, n = s + 8, len(m)
    while p + 12 <= n:
        ln = struct.unpack(">I", m[p:p + 4])[0]
        t = m[p + 4:p + 8]
        p += 12 + ln
        if t == b"IEND":
            return p if p <= n else None
    return None


def _jpg_end(m, s):
    n, p = len(m), s + 2
    while p + 4 <= n:
        if m[p] != 0xFF:
            return None
        mk = m[p + 1]
        if mk == 0xFF:
            p += 1
        elif mk == 0xD9:
            return p + 2
        elif mk in (0, 1) or 0xD0 <= mk <= 0xD7:
            p += 2
        else:
            p += 2 + ((m[p + 2] << 8) | m[p + 3])
            if mk == 0xDA:
                while p + 1 < n:
                    q = m.find(b"\xff", p)
                    if q < 0 or q + 1 >= n:
                        return None
                    b = m[q + 1]
                    if b == 0 or 0xD0 <= b <= 0xD7:
                        p = q + 2
                    elif b == 0xFF:
                        p = q + 1
                    elif b == 0xD9:
                        return q + 2
                    else:
                        p = q
                        break
    return None


def _riff_end(m, s):
    if m[s + 8:s + 12] != b"WEBP":
        return None
    e = s + 8 + struct.unpack("<I", m[s + 4:s + 8])[0]
    return e if e <= len(m) else None


def _pur_validate_blob(blob, kind):
    """Decode an extracted PureRef image and reject streams with damaged pixels.

    Pillow can silently render damaged JPEG entropy data as large grey/rainbow
    bands. When FFmpeg is installed, use its stricter decoder as an integrity
    check and normalize the decoded frame to PNG. Otherwise use Pillow's strict
    (non-truncated) decoder; never enable LOAD_TRUNCATED_IMAGES here.
    """
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg and kind in ("jpg", "webp"):
        try:
            proc = subprocess.run(
                [ffmpeg, "-v", "error", "-i", "pipe:0", "-frames:v", "1",
                 "-f", "image2pipe", "-vcodec", "png", "pipe:1"],
                input=blob, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                timeout=30, check=False)
            if proc.returncode != 0 or proc.stderr.strip() or not proc.stdout:
                return None
            with Image.open(io.BytesIO(proc.stdout)) as im:
                im.load()
                clean = io.BytesIO()
                im.save(clean, "PNG")
                return clean.getvalue()
        except Exception:
            return None
    try:
        with Image.open(io.BytesIO(blob)) as im:
            im.load()
            clean = io.BytesIO()
            im.save(clean, "PNG")
            return clean.getvalue()
    except Exception:
        return None


def pur_blobs(path):
    """Recover complete and decodable image streams from a PureRef .pur file.

    PureRef 2.x can place metadata records inside otherwise valid image streams,
    so those records are not by themselves a reason to discard an image. We
    validate the actual image data and salvage truncated streams where possible.
    """
    out, bad = [], 0
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
        sigs = []
        for sig, k in ((PNG_SIG, "png"), (JPG_SIG, "jpg"), (b"RIFF", "webp")):
            p = m.find(sig)
            while p >= 0:
                sigs.append((p, k))
                p = m.find(sig, p + 1)
        pos = 0
        for s, k in sorted(sigs):
            if s < pos:
                continue
            e = {"png": _png_end, "jpg": _jpg_end, "webp": _riff_end}[k](m, s)
            if not e or e <= s:
                continue
            pos = e
            if k == "jpg" and s < 4096:      # board preview thumbnail at the top of the file
                continue
            blob = _pur_validate_blob(bytes(m[s:e]), k)
            if blob is None:
                bad += 1
                continue
            out.append(blob)
    return out, bad


# ---------------------------------------------------------------- file format
class Store:
    """.rboard = [preview JPEG] + zip: board.json + img/<sha256>.<ext> (originals, deduplicated) + th/<sha256>.webp
    The JPEG sits in front of the zip data (zip readers find their index at the end), which is what lets
    Explorer show a thumbnail for the file."""

    def __init__(self):
        self.zf, self.path, self.mem, self.lock = None, None, {}, threading.RLock()

    def read(self, kind, h, ext):
        with self.lock:
            if (kind, h) in self.mem:
                return self.mem[(kind, h)]
            return self.zf.read(f"img/{h}.{ext}" if kind == "img" else f"th/{h}.webp")

    def put(self, h, ext, data, thumb):
        with self.lock:
            self.mem[("img", h)], self.mem[("th", h)] = data, thumb

    def open(self, path):
        with self.lock:
            if self.zf:
                self.zf.close()
            self.zf, self.path, self.mem = zipfile.ZipFile(path), path, {}
            return json.loads(self.zf.read("board.json"))

    def save(self, path, doc, hashes, preview=None):
        tmp = path + ".tmp"
        with self.lock:
            with open(tmp, "wb") as fh:
                if preview:
                    fh.write(preview)
                with zipfile.ZipFile(fh, "w", zipfile.ZIP_STORED) as z:
                    z.writestr("board.json", json.dumps(doc))
                    for h, ext in hashes.items():
                        z.writestr(f"img/{h}.{ext}", self.read("img", h, ext))
                        z.writestr(f"th/{h}.webp", self.read("th", h, ext))
            if self.zf:
                self.zf.close()
            os.replace(tmp, path)
            self.zf, self.path, self.mem = zipfile.ZipFile(path), path, {}


# ---------------------------------------------------------------- canvas
class ImgItem(QGraphicsItem):
    def __init__(self, win, m):
        super().__init__()
        self.win, self.m = win, m
        self.fw, self.fh = m["w"], m["h"]                 # full image size in px
        self.crop = [float(v) for v in (m.get("crop") or (0, 0, 1, 1))]   # x0, y0, x1, y1 as fractions
        self.w = self.h = 0.0
        self._geom()
        self.dh = int(m["dh"], 16)
        self.th = self.full = None
        self.th_req = self.full_req = self.is_new = False
        # High-quality viewport resampling cache. The key includes the target
        # pixel size and filter so zooming/settings changes naturally invalidate it.
        self.sample_pm = None
        self.sample_key = None
        self.sample_req = False
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable, True)   # locked mode permits selection; View blocks movement
        self.setPos(m["x"], m["y"])
        self.setScale(m["s"])
        self.setRotation(m["r"])
        self.setZValue(m["z"])

    def _geom(self):
        x0, y0, x1, y1 = self.crop
        self.w, self.h = self.fw * (x1 - x0), self.fh * (y1 - y0)
        self.setTransformOriginPoint(self.w / 2, self.h / 2)

    def set_crop(self, c):
        self.prepareGeometryChange()
        self.crop = [float(v) for v in c]
        self.sample_pm = None
        self.sample_key = None
        self.sample_req = False
        self._geom()
        self.update()

    def src_rect(self, pm):
        x0, y0, x1, y1 = self.crop
        return QRectF(x0 * pm.width(), y0 * pm.height(), (x1 - x0) * pm.width(), (y1 - y0) * pm.height())

    def boundingRect(self):
        return QRectF(0, 0, self.w, self.h)

    def paint(self, p, opt, widget=None):
        t = p.worldTransform()
        screen_scale = math.hypot(t.m11(), t.m12())
        on_screen = screen_scale * max(self.fw, self.fh)
        if max(self.fw, self.fh) > THUMB and self.full is None and on_screen > THUMB * 1.1:
            self.win.request(self, "full")                 # zoomed in: decode full-res on demand
        pm = self.full if self.full is not None else self.th
        if pm is None:
            self.win.request(self, "th")
            p.fillRect(self.boundingRect(), QColor("#444"))
        else:
            sampling = self.win.image_sampling
            # For the higher-quality filters, create a real resampled image at
            # the current viewport resolution instead of relying on QPainter's
            # generic SmoothPixmapTransform. This makes Lanczos/Bicubic/etc.
            # visibly different from simple bilinear filtering.
            crop = self.src_rect(pm)
            crop_w = max(1, int(round(crop.width())))
            crop_h = max(1, int(round(crop.height())))
            target_w = max(1, int(round(self.w * screen_scale)))
            target_h = max(1, int(round(self.h * screen_scale)))
            needs_downsample = target_w < crop_w or target_h < crop_h
            sampled = None
            if sampling != "Nearest neighbor" and needs_downsample and target_w >= 8 and target_h >= 8:
                # Quantize the width only and derive the height from the exact aspect
                # ratio, so the cached image is never distorted and small zoom
                # changes do not spawn a new worker job on every repaint.
                qw = max(8, int(round(target_w / 16.0)) * 16)
                qh = max(8, int(round(qw * target_h / float(target_w))))
                key = (sampling, qw, qh, tuple(round(v, 5) for v in self.crop), pm.width(), pm.height())
                if self.sample_key == key and self.sample_pm is not None:
                    sampled = self.sample_pm
                elif not self.sample_req or self.sample_key != key:
                    self.win.request_sample(self, key, qw, qh, sampling)
                if sampled is not None:
                    # Cached size is within a few % of the target, so a smooth
                    # final blit is invisible and avoids stair-stepping.
                    p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
                    p.drawPixmap(self.boundingRect(), sampled, QRectF(sampled.rect()))
                elif self.sample_pm is not None:
                    # Previous (slightly different size) result is still far better
                    # than Qt's aliased downscale while the new one is computed.
                    p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
                    p.drawPixmap(self.boundingRect(), self.sample_pm, QRectF(self.sample_pm.rect()))
                else:
                    p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
                    p.drawPixmap(self.boundingRect(), pm, crop)
            else:
                smooth = sampling != "Nearest neighbor"
                p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, smooth)
                p.drawPixmap(self.boundingRect(), pm, crop)
        if opt.state & QStyle.StateFlag.State_Selected:
            pen = QPen(QColor("#4aa8ff"), 2)
            pen.setCosmetic(True)
            p.setPen(pen)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(self.boundingRect())


class VideoItem(ImgItem):
    """Embedded video with an always-visible, draggable PureRef-style transport strip."""
    def __init__(self, win, m):
        super().__init__(win, m)
        # Videos stay selectable even while images are locked (Ctrl+R) so the transport shows;
        # the View never moves/resizes anything while locked.
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable, True)
        self.step = 1                                   # frames consumed per timer tick (fast timelapse)
        self.temp_path = os.path.join(tempfile.gettempdir(), "refboard_" + m["hash"] + "." + m.get("ext", "mp4"))
        if not os.path.isfile(self.temp_path):
            with open(self.temp_path, "wb") as f:
                f.write(win.store.read("img", m["hash"], m["ext"]))
        self.cap = cv2.VideoCapture(self.temp_path)
        if not self.cap.isOpened():
            self.cap.release()
            self.cap = None
            raise ValueError("Could not open imported video")
        self.fps = max(1.0, self.cap.get(cv2.CAP_PROP_FPS) or 24.0)
        self.total = max(1, int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1))
        self.frame_no, self.playing = 0, False
        self.filmstrip = []
        self.filmstrip_count = max(3, min(20, win.cfg.value("video/filmstrip_count", 8, type=int)))
        self.hover_mode = win.cfg.value("video/hover_mode", "Normal playback", type=str)
        self.hovered = False
        self.manual_play = False
        self.speed_steps = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0]
        self.speed_index = 3
        self.frame = self.th.toImage() if self.th else QImage()
        self.timer = QTimer()
        self.timer.timeout.connect(self.advance)
        self.normal_interval = max(15, int(1000 / self.fps))
        self.timer.setInterval(self.normal_interval)
        self.advance()
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        self.frame_no = 0
        # Videos remain paused until hovered; manual playback can persist after hover ends.
        self.set_playing(False)

    def _controls_visible(self):
        """Show the transport only when this is the sole selected video.

        Selecting multiple videos should keep the board clean and preserve the
        normal image layout instead of adding a transport strip to every item.
        """
        try:
            selected_videos = sum(1 for item in self.scene().selectedItems()
                                  if isinstance(item, VideoItem))
            return self.isSelected() and selected_videos <= 1
        except RuntimeError:
            return self.isSelected()

    def boundingRect(self):
        # Hide the extra control area entirely when multiple videos are selected.
        extra = self.control_height() if self._controls_visible() else 0.0
        return QRectF(0, 0, self.w, self.h + extra)

    def advance(self):
        if self.cap is None:
            return
        for _ in range(self.step - 1):                  # very fast timelapse: skip frames instead of ticking faster
            if not self.cap.grab():
                break
        ok, frame = self.cap.read()
        if not ok:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self.frame_no = 0
            ok, frame = self.cap.read()
        if ok:
            self.frame_no = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            self.frame = QImage(rgb.data, w, h, 3*w, QImage.Format.Format_RGB888).copy()
            self.update()

    def playback_interval(self, hover=False):
        factor = self.speed_steps[self.speed_index]
        cfg = self.win.cfg
        if hover and cfg.value("video/hover_mode", "Normal playback", type=str) == "Fast timelapse":
            factor *= max(1.0, cfg.value("video/timelapse_speed", 3.0, type=float))
        desired = self.normal_interval / max(0.05, factor)
        floor = 10
        if desired >= floor:
            self.step = 1
            return int(desired)
        self.step = max(1, round(floor / desired))      # too fast for the timer: skip frames per tick
        return floor

    def set_playing(self, value):
        self.playing = bool(value)
        if self.playing:
            if self.cap is not None:
                self.timer.setInterval(self.playback_interval(self.hovered and not self.isSelected()))
                self.timer.start()
                if self.frame_no >= self.total - 1:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    self.frame_no = 0
                self.advance()
        else:
            self.timer.stop()
        self.update()

    def cycle_speed(self):
        self.speed_index = (self.speed_index + 1) % len(self.speed_steps)
        if self.playing:
            self.timer.setInterval(self.playback_interval(self.hovered and not self.isSelected()))
        self.update()

    def set_manual_play(self, play):
        if play:
            self.manual_play = True
            self.timer.setInterval(self.playback_interval(False))
            self.set_playing(True)
        else:
            self.manual_play = False
            self.set_playing(False)

    def toggle_play(self):
        self.set_manual_play(not self.manual_play)

    def _load_filmstrip(self):
        if self.filmstrip or self.cap is None:
            return
        old = self.cap.get(cv2.CAP_PROP_POS_FRAMES)
        frames = []
        for n in range(self.filmstrip_count):
            frame_no = int((self.total - 1) * n / max(1, self.filmstrip_count - 1))
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
            ok, frame = self.cap.read()
            if ok:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                h, w = rgb.shape[:2]
                q = QImage(rgb.data, w, h, 3*w, QImage.Format.Format_RGB888).copy()
                frames.append(QPixmap.fromImage(q).scaled(72, 38, Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                                                           Qt.TransformationMode.SmoothTransformation))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, int(old))
        self.filmstrip = frames

    def set_hovered(self, value):
        value = bool(value)
        if self.hovered == value:
            return
        self.hovered = value
        selected = self.isSelected()
        if value and selected:
            self._load_filmstrip()
        # Hover is preview-only. Selection restores normal speed; leaving pauses
        # unless the user explicitly pressed Play.
        if not self.manual_play:
            if value and not selected:
                self.set_playing(True)
                self.timer.setInterval(self.playback_interval(True))
            elif not value:
                self.set_playing(False)
            elif selected and self.playing:
                self.timer.setInterval(self.playback_interval(False))
        self.update()

    def seek(self, x):
        if self.cap is None:
            return
        self.frame_no = int(max(0, min(1, x)) * (self.total - 1))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.frame_no)
        ok, frame = self.cap.read()
        if ok:
            self.frame_no = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            self.frame = QImage(rgb.data, w, h, 3*w, QImage.Format.Format_RGB888).copy()
        self.update()

    def seek_from_scene(self, scene_point):
        pt = self.mapFromScene(scene_point)
        return (pt.x() - self.timeline_rect().left()) / max(1.0, self.timeline_rect().width())

    def control_height(self):
        return 66.0 if self._controls_visible() else 0.0

    def timeline_rect(self):
        return QRectF(122, self.h + 49, max(8.0, self.w - 196), 5)

    def in_controls(self, scene_point):
        if not self._controls_visible():
            return False
        return self.mapFromScene(scene_point).y() > self.h

    def is_seek_point(self, scene_point):
        if not self._controls_visible():
            return False
        pt = self.mapFromScene(scene_point)
        return self.timeline_rect().adjusted(-8, -10, 8, 10).contains(pt)

    def hit_controls(self, scene_point):
        if not self._controls_visible():
            return False
        pt = self.mapFromScene(scene_point)
        if not QRectF(0, self.h, self.w, self.control_height()).contains(pt):
            return False
        if pt.y() <= self.h + 32 and self.filmstrip:
            self.seek(pt.x() / max(1.0, self.w))
        elif pt.x() < 32:
            self.toggle_play()
        elif 34 <= pt.x() < 112 and pt.y() > self.h + 34:
            self.cycle_speed()
        elif self.timeline_rect().adjusted(-8, -12, 8, 12).contains(pt):
            self.seek(self.seek_from_scene(scene_point))
        return True

    @staticmethod
    def _time_text(seconds):
        seconds = max(0, int(seconds))
        return f"{seconds // 60:02d}:{seconds % 60:02d}"

    def paint(self, p, opt, widget=None):
        # Video pixels occupy only the image rectangle; controls live below it.
        image_rect = QRectF(0, 0, self.w, self.h)
        if not self.frame.isNull():
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
            p.drawImage(image_rect, self.frame)
        else:
            super().paint(p, opt, widget)

        selected = bool(opt.state & QStyle.StateFlag.State_Selected)
        if not selected or not self._controls_visible():
            return
        if not self.filmstrip:
            self._load_filmstrip()

        bh = self.control_height()
        panel = QRectF(0, self.h, self.w, bh)
        p.fillRect(panel, QColor(13, 15, 18, 242))

        # Filmstrip: evenly spaced previews spanning the full width, below video.
        if self.filmstrip:
            fw = self.w / len(self.filmstrip)
            for idx, pm in enumerate(self.filmstrip):
                target = QRectF(idx * fw + 1, self.h + 3, max(1, fw - 2), 29)
                p.drawPixmap(target, pm, QRectF(pm.rect()))
                if idx:
                    p.setPen(QPen(QColor(0, 0, 0, 170), 1))
                    p.drawLine(QPointF(idx * fw, self.h + 2), QPointF(idx * fw, self.h + 32))

        # Compact playback button and timeline, aligned like a media editor.
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#f2f2f2"))
        cy = self.h + 51
        if self.playing:
            p.drawRoundedRect(QRectF(12, cy - 8, 3.5, 16), 1, 1)
            p.drawRoundedRect(QRectF(20, cy - 8, 3.5, 16), 1, 1)
        else:
            path = QPainterPath()
            path.moveTo(12, cy - 9); path.lineTo(12, cy + 9); path.lineTo(26, cy)
            path.closeSubpath(); p.drawPath(path)

        p.setPen(QColor("#dce3eb"))
        p.setFont(QFont("Segoe UI", 8, QFont.Weight.DemiBold))
        speed_rect = QRectF(38, self.h + 35, 70, 22)
        p.setPen(QPen(QColor("#59616b"), 1))
        p.setBrush(QColor("#252a31"))
        p.drawRoundedRect(speed_rect, 5, 5)
        p.setPen(QColor("#dce3eb"))
        p.setFont(QFont("Segoe UI", 8, QFont.Weight.DemiBold))
        p.drawText(speed_rect, Qt.AlignmentFlag.AlignCenter,
                   f"{self.speed_steps[self.speed_index]:g}x  ▾")
        tr = self.timeline_rect()
        p.setBrush(QColor("#59616b")); p.drawRoundedRect(tr, 2.5, 2.5)
        progress = self.frame_no / max(1, self.total - 1)
        p.setBrush(QColor("#49a6ff"))
        p.drawRoundedRect(QRectF(tr.left(), tr.top(), tr.width() * progress, tr.height()), 2.5, 2.5)
        p.setBrush(QColor("#f5f7fa"))
        p.drawEllipse(QPointF(tr.left() + tr.width() * progress, tr.center().y()), 4.5, 4.5)

        p.setPen(QColor("#e5e7eb"))
        p.setFont(QFont("Segoe UI", 9))
        current = self._time_text(self.frame_no / self.fps)
        total = self._time_text(self.total / self.fps)
        p.drawText(QRectF(self.w - 76, self.h + 38, 70, 25),
                   Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
                   f"{current} / {total}")

        pen = QPen(QColor("#4aa8ff"), 2); pen.setCosmetic(True)
        p.setPen(pen); p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(image_rect)

    def close_media(self):
        self.timer.stop()
        if self.cap:
            self.cap.release()
            self.cap = None


class View(QGraphicsView):
    HS = 6                                  # handle half-size in screen px
    CURSORS = {"tl": Qt.CursorShape.SizeFDiagCursor, "br": Qt.CursorShape.SizeFDiagCursor,
               "tr": Qt.CursorShape.SizeBDiagCursor, "bl": Qt.CursorShape.SizeBDiagCursor,
               "t": Qt.CursorShape.SizeVerCursor, "b": Qt.CursorShape.SizeVerCursor,
               "l": Qt.CursorShape.SizeHorCursor, "r": Qt.CursorShape.SizeHorCursor}

    def __init__(self, scene, win):
        super().__init__(scene)
        self.win, self._pan, self._mv, self._hd = win, None, None, None
        self._video_scrub = None
        self._lock_click = None               # locked mode: [item under the press, press pos] until the mouse moves
        self.setDragMode(QGraphicsView.DragMode.RubberBandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._bd = None                       # boundary rectangle being drawn: [start, end] in scene coords
        self._bs = False                      # Backspace held -> left drag pans
        self.setFrameShape(QGraphicsView.Shape.NoFrame)
        self.viewport().setMouseTracking(True)
        self.setAcceptDrops(True)

    # ---- canvas background (background color + PureRef-style "utilized area")
    def drawBackground(self, p, rect):
        w = self.win
        p.fillRect(rect, w.bg_color)
        if not w.show_area:
            return
        a = w.area_rect()
        if a is None:
            return
        vis = a.intersected(rect)
        if vis.isEmpty():
            return
        p.fillRect(vis, w.area_color)
        z = self.transform().m11()
        step = 20.0
        while step * z < 12:
            step *= 2
        while (vis.width() / step + 2) * (vis.height() / step + 2) > 15000:
            step *= 2
        dot = QColor(w.area_color)
        l = dot.lightness()
        dot.setHsl(max(dot.hslHue(), 0), dot.hslSaturation(), min(l + 38, 255) if l < 128 else max(l - 38, 0))
        pen = QPen(dot, 2)
        pen.setCosmetic(True)
        p.setPen(pen)
        pts = QPolygonF()
        x0 = a.left() + math.floor((vis.left() - a.left()) / step) * step
        y0 = a.top() + math.floor((vis.top() - a.top()) / step) * step
        x = x0
        while x <= vis.right():
            y = y0
            while y <= vis.bottom():
                if x >= vis.left() and y >= vis.top():
                    pts.append(QPointF(x, y))
                y += step
            x += step
        p.drawPoints(pts)

    # ---- resize / crop handles (drawn on top of the scene, always the same size on screen)
    def resizeEvent(self, e):
        super().resizeEvent(e)
        if hasattr(self.win, "lock_indicators"):
            self.win.lock_indicators.refresh()

    def single(self):
        s = self.scene().selectedItems()
        return s[0] if len(s) == 1 and isinstance(s[0], ImgItem) else None

    def group(self):
        s = [i for i in self.scene().selectedItems() if isinstance(i, ImgItem)]
        return s if len(s) > 1 else None

    @staticmethod
    def group_rect(g):
        r = QRectF()
        for i in g:
            r = r.united(i.sceneBoundingRect())
        return r

    @staticmethod
    def handle_pts(it):
        w, h = it.w, it.h
        return [("tl", (0, 0)), ("tr", (w, 0)), ("br", (w, h)), ("bl", (0, h)),
                ("t", (w / 2, 0)), ("r", (w, h / 2)), ("b", (w / 2, h)), ("l", (0, h / 2))]

    def group_pts(self, g):
        r = self.group_rect(g)
        return {"tl": r.topLeft(), "tr": r.topRight(), "br": r.bottomRight(), "bl": r.bottomLeft()}

    def handle_at(self, pos):
        if self.win.images_locked:              # locked: nothing can be resized or cropped
            return None
        it = self.single()
        if it is not None:
            for name, (x, y) in self.handle_pts(it):
                p = self.mapFromScene(it.mapToScene(QPointF(x, y)))
                if abs(p.x() - pos.x()) <= self.HS + 2 and abs(p.y() - pos.y()) <= self.HS + 2:
                    return it, name
            return None
        g = self.group()
        if g:                                   # several images selected: the selection box has corner handles
            for name, sp in self.group_pts(g).items():
                p = self.mapFromScene(sp)
                if abs(p.x() - pos.x()) <= self.HS + 2 and abs(p.y() - pos.y()) <= self.HS + 2:
                    return g, name
        return None

    def drawForeground(self, painter, rect):
        w = self.win
        painter.save()
        br = None
        if self._bd:
            br = QRectF(self._bd[0], self._bd[1]).normalized()
        elif w.bounds is not None and w.show_bounds:
            br = w.bounds
        if br is not None:
            pen = QPen(QColor("#ffb84a"), 1.5, Qt.PenStyle.DashLine)
            pen.setCosmetic(True)
            painter.setPen(pen)
            c = QColor("#ffb84a")
            c.setAlpha(28 if self._bd else 0)
            painter.setBrush(c)
            painter.drawRect(br)
        painter.resetTransform()
        it, g = self.single(), self.group()
        if w.images_locked or (it is None and not g):
            painter.restore()
            return
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(QPen(QColor("#ffffff"), 1))
        painter.setBrush(QColor("#4aa8ff"))
        if it is not None:
            for name, (x, y) in self.handle_pts(it):
                c = QPointF(self.mapFromScene(it.mapToScene(QPointF(x, y))))
                painter.drawEllipse(c, 4.5 if len(name) == 2 else 3.5, 4.5 if len(name) == 2 else 3.5)
        else:
            pts = {n: QPointF(self.mapFromScene(sp)) for n, sp in self.group_pts(g).items()}
            pen = QPen(QColor("#4aa8ff"), 1, Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(QRectF(pts["tl"], pts["br"]))
            painter.setPen(QPen(QColor("#ffffff"), 1))
            painter.setBrush(QColor("#4aa8ff"))
            for c in pts.values():
                painter.drawEllipse(c, 4.5, 4.5)
        painter.restore()

    def resize_group(self, hd, M):
        """Scale every selected image together about the opposite corner of the selection box."""
        A, C = hd["A"], hd["C"]
        dv = C - A
        den = dv.x() ** 2 + dv.y() ** 2
        if den <= 0:
            return
        k = max(((M.x() - A.x()) * dv.x() + (M.y() - A.y()) * dv.y()) / den, 1e-3)
        lo, hi, win = 1e-3, 1e9, self.win
        for i, (c, s) in hd["st"].items():                          # respect the min/max size settings
            L = max(i.w, i.h) * s
            if win.min_size:
                lo = max(lo, win.min_size / L)
            if win.max_size:
                hi = min(hi, win.max_size / L)
        if lo <= hi:
            k = min(max(k, lo), hi)
        for i, (c, s) in hd["st"].items():
            i.setScale(s * k)
            nc = A + (c - A) * k
            i.setPos(nc - QPointF(i.w / 2, i.h / 2))                # rotation/scale origin is the item centre

    # ---- frameless window: resize from the edges
    def edge_at(self, pos):
        w = self.win
        if not w.frameless or w.canvas_locked or w.isMaximized() or w.isFullScreen():
            return Qt.Edge(0)
        m, x, y = 6, pos.x(), pos.y()
        W, H = self.viewport().width(), self.viewport().height()
        e = Qt.Edge(0)
        if x < m:
            e |= Qt.Edge.LeftEdge
        if x >= W - m:
            e |= Qt.Edge.RightEdge
        if y >= H - m:
            e |= Qt.Edge.BottomEdge
        return e

    EDGE_CURSORS = {Qt.Edge.LeftEdge: Qt.CursorShape.SizeHorCursor, Qt.Edge.RightEdge: Qt.CursorShape.SizeHorCursor,
                    Qt.Edge.BottomEdge: Qt.CursorShape.SizeVerCursor,
                    Qt.Edge.LeftEdge | Qt.Edge.BottomEdge: Qt.CursorShape.SizeBDiagCursor,
                    Qt.Edge.RightEdge | Qt.Edge.BottomEdge: Qt.CursorShape.SizeFDiagCursor}

    def resize_corner(self, it, name, M):
        w, h = it.w, it.h
        pts = {"tl": QPointF(0, 0), "tr": QPointF(w, 0), "br": QPointF(w, h), "bl": QPointF(0, h)}
        opp = {"tl": "br", "tr": "bl", "br": "tl", "bl": "tr"}
        a_loc, c_loc = pts[opp[name]], pts[name]
        A = it.mapToScene(a_loc)
        dv = it.mapToScene(c_loc) - A
        den = dv.x() ** 2 + dv.y() ** 2
        if den <= 0:
            return
        k = ((M.x() - A.x()) * dv.x() + (M.y() - A.y()) * dv.y()) / den     # keeps aspect ratio
        s = self.win.limit_scale(max(w, h), max(it.scale() * k, 1e-3))
        it.setScale(s)
        B = it.mapToScene(a_loc)
        it.moveBy(A.x() - B.x(), A.y() - B.y())                           # opposite corner stays put

    def crop_edge(self, it, name, M):
        ml = it.mapFromScene(M)
        x0, y0, x1, y1 = it.crop
        mx, my = min(10 / it.fw, 0.4), min(10 / it.fh, 0.4)
        w, h = it.w, it.h
        a_old = {"l": QPointF(w, h / 2), "r": QPointF(0, h / 2), "t": QPointF(w / 2, h), "b": QPointF(w / 2, 0)}[name]
        if name == "l":
            x0 = min(max(x0 + ml.x() / it.fw, 0.0), x1 - mx)
        elif name == "r":
            x1 = max(min(x0 + ml.x() / it.fw, 1.0), x0 + mx)
        elif name == "t":
            y0 = min(max(y0 + ml.y() / it.fh, 0.0), y1 - my)
        else:
            y1 = max(min(y0 + ml.y() / it.fh, 1.0), y0 + my)
        A = it.mapToScene(a_old)
        it.set_crop((x0, y0, x1, y1))
        a_new = {"l": QPointF(it.w, it.h / 2), "r": QPointF(0, it.h / 2),
                 "t": QPointF(it.w / 2, it.h), "b": QPointF(it.w / 2, 0)}[name]
        B = it.mapToScene(a_new)
        it.moveBy(A.x() - B.x(), A.y() - B.y())                           # opposite edge stays put

    # ---- moving items with the magnet
    def snap(self, d, mv):
        z = self.transform().m11()
        th = 8 / z
        r = mv["rect"].translated(d)
        near = r.adjusted(-150 / z, -150 / z, 150 / z, 150 / z)
        bx = by = None
        for o in mv["others"]:
            if not o.intersects(near):
                continue
            for me in (r.left(), r.right()):
                for ot in (o.left(), o.right()):
                    c = ot - me
                    if abs(c) <= th and (bx is None or abs(c) < abs(bx)):
                        bx = c
            for me in (r.top(), r.bottom()):
                for ot in (o.top(), o.bottom()):
                    c = ot - me
                    if abs(c) <= th and (by is None or abs(c) < abs(by)):
                        by = c
        return QPointF(d.x() + (bx or 0.0), d.y() + (by or 0.0))

    def drag_items(self, e):
        mv = self._mv
        d = self.mapToScene(e.position().toPoint()) - mv["start"]
        if not mv["moved"]:
            if math.hypot(d.x(), d.y()) * self.transform().m11() < 3:
                return                                                    # click, not a drag
            mv["moved"] = True
            sel = list(mv["pos"])
            self.win.push_xf(sel)
            mv["rect"] = QRectF()
            for i in sel:
                mv["rect"] = mv["rect"].united(i.sceneBoundingRect())
            mv["others"] = [i.sceneBoundingRect() for i in self.win.items() if i not in mv["pos"]] \
                if self.win.magnet else []
        if self.win.magnet:
            d = self.snap(d, mv)
        for it, p0 in mv["pos"].items():
            it.setPos(p0 + d)
        if self.single() or self.group():
            self.viewport().update()

    # ---- events
    def wheelEvent(self, e):
        f = 1.15 ** (e.angleDelta().y() / 120)
        new_zoom = self.transform().m11() * f
        if 1e-7 < new_zoom < 1e7:
            self.scale(f, f)

    @staticmethod
    def _sc(e):
        """Shift behaves like Ctrl for selection: keep adding to the selection."""
        m = e.modifiers()
        if (m & Qt.KeyboardModifier.ShiftModifier) and not (m & Qt.KeyboardModifier.ControlModifier):
            return QMouseEvent(e.type(), e.position(), e.globalPosition(), e.button(), e.buttons(),
                               m | Qt.KeyboardModifier.ControlModifier)
        return e

    def mousePressEvent(self, e):
        left = e.button() == Qt.MouseButton.LeftButton
        # Video transport remains clickable even while canvas objects are locked.
        if left:
            hit = self.itemAt(e.position().toPoint())
            if isinstance(hit, VideoItem):
                scene_pt = self.mapToScene(e.position().toPoint())
                if hit.is_seek_point(scene_pt):
                    self._video_scrub = hit
                    hit.seek(hit.seek_from_scene(scene_pt))
                    e.accept()
                    return
                if hit.hit_controls(scene_pt):
                    e.accept()
                    return
        # pan: middle button, Backspace + left button, or plain left button while the images are locked (Ctrl+R)
        lock_pan = (left and self.win.images_locked and not self.win.drawing_bounds
                    and not self.edge_at(e.position().toPoint()))
        if e.button() == Qt.MouseButton.MiddleButton or (left and self._bs) or lock_pan:
            self._pan = e.position().toPoint()
            # locked: a plain click (no drag) selects the video under the cursor (or clears the selection)
            self._lock_click = ([self.itemAt(self._pan), self._pan] if lock_pan and not self._bs else None)
            self.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        if e.button() == Qt.MouseButton.LeftButton:
            if self.win.drawing_bounds:                       # drawing the arrange boundary
                s = self.mapToScene(e.position().toPoint())
                self._bd = [s, s]
                e.accept()
                return
            edge = self.edge_at(e.position().toPoint())
            if edge:
                self.win.windowHandle().startSystemResize(edge)
                e.accept()
                return
            h = self.handle_at(e.position().toPoint())
            if h:
                self._hd = dict(it=h[0], name=h[1], moved=False)
                if isinstance(h[0], list):
                    opp = {"tl": "br", "tr": "bl", "br": "tl", "bl": "tr"}
                    pts = self.group_pts(h[0])
                    self._hd.update(A=pts[opp[h[1]]], C=pts[h[1]],
                                    st={i: (i.sceneBoundingRect().center(), i.scale()) for i in h[0]})
                e.accept()
                return
        super().mousePressEvent(self._sc(e))
        if e.button() == Qt.MouseButton.LeftButton:
            it = self.itemAt(e.position().toPoint())
            if isinstance(it, ImgItem) and it.isSelected():
                sel = [i for i in self.scene().selectedItems() if isinstance(i, ImgItem)]
                self._mv = dict(start=self.mapToScene(e.position().toPoint()),
                                pos={i: i.pos() for i in sel}, moved=False)

    def _update_video_hover(self, pos):
        hit = self.itemAt(pos)
        hovered = hit if isinstance(hit, VideoItem) else None
        for video in self.win.video_items():
            video.set_hovered(video is hovered)

    def leaveEvent(self, e):
        for video in self.win.video_items():
            video.set_hovered(False)
        super().leaveEvent(e)

    def mouseMoveEvent(self, e):
        if not e.buttons():
            self._update_video_hover(e.position().toPoint())
        if self._video_scrub is not None and (e.buttons() & Qt.MouseButton.LeftButton):
            self._video_scrub.seek(self._video_scrub.seek_from_scene(self.mapToScene(e.position().toPoint())))
            e.accept()
            return
        if self._pan is not None:
            if self._lock_click is not None and (e.position().toPoint() - self._lock_click[1]).manhattanLength() > 3:
                self._lock_click = None
            d = e.position().toPoint() - self._pan
            self._pan = e.position().toPoint()
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - d.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - d.y())
            return
        if self._bd:
            self._bd[1] = self.mapToScene(e.position().toPoint())
            self.viewport().update()
            return
        if self._hd:
            hd = self._hd
            multi = isinstance(hd["it"], list)
            if not hd["moved"]:
                hd["moved"] = True
                self.win.push_xf(hd["it"] if multi else [hd["it"]])
            M = self.mapToScene(e.position().toPoint())
            if multi:
                self.resize_group(hd, M)
            elif len(hd["name"]) == 2:
                self.resize_corner(hd["it"], hd["name"], M)
            else:
                self.crop_edge(hd["it"], hd["name"], M)
            self.viewport().update()
            return
        if self._mv and (e.buttons() & Qt.MouseButton.LeftButton):
            self.drag_items(e)
            return
        if not e.buttons():
            edge = self.edge_at(e.position().toPoint())
            h = self.handle_at(e.position().toPoint())
            if edge:
                self.viewport().setCursor(self.EDGE_CURSORS.get(edge, Qt.CursorShape.ArrowCursor))
            elif h:
                self.viewport().setCursor(self.CURSORS[h[1]])
            elif self.win.drawing_bounds:
                self.viewport().setCursor(Qt.CursorShape.CrossCursor)
            elif self._bs or self.win.images_locked:
                self.viewport().setCursor(Qt.CursorShape.OpenHandCursor)
            else:
                self.viewport().unsetCursor()
        super().mouseMoveEvent(self._sc(e))

    def mouseReleaseEvent(self, e):
        if self._video_scrub is not None:
            self._video_scrub.seek(self._video_scrub.seek_from_scene(self.mapToScene(e.position().toPoint())))
            self._video_scrub = None
            e.accept()
            return
        if self._bd:
            r = QRectF(self._bd[0], self._bd[1]).normalized()
            self._bd = None
            self.win.end_draw_bounds(r)
            return
        if self._pan is not None:
            click, self._lock_click = self._lock_click, None
            if click is not None and e.button() == Qt.MouseButton.LeftButton:
                self.scene().clearSelection()
                if isinstance(click[0], ImgItem):
                    click[0].setSelected(True)
            self._pan = e.position().toPoint() if self._bs else None
            if self._bs:
                self.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)
            elif self.win.images_locked:
                self.viewport().setCursor(Qt.CursorShape.OpenHandCursor)
            else:
                self.viewport().unsetCursor()
            return
        if self._hd:
            if self._hd["moved"]:
                self.win.dirty = True
                self.win.status()
            self._hd = None
            self.viewport().update()
            return
        if self._mv:
            if self._mv["moved"]:
                self.win.dirty = True
                self.win.status()
            self._mv = None
        super().mouseReleaseEvent(self._sc(e))

    def mouseDoubleClickEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton and not self.win.drawing_bounds:
            pos = e.position().toPoint()
            hit = self.itemAt(pos)
            if isinstance(hit, ImgItem) and not self.handle_at(pos):
                if isinstance(hit, VideoItem) and hit.in_controls(self.mapToScene(pos)):
                    self.mousePressEvent(e)             # double-clicking the transport = two quick clicks
                    return
                self.win.frame_item(hit)
                e.accept()
                return
        super().mouseDoubleClickEvent(e)

    def contextMenuEvent(self, e):
        it = self.itemAt(e.pos())
        if it is not None and not it.isSelected():
            selected = [x for x in self.scene().selectedItems() if isinstance(x, ImgItem)]
            if len(selected) <= 1:
                self.scene().clearSelection()
                it.setSelected(True)
            # With a multi-selection, keep the group intact so context actions
            # continue to operate on the whole selection.
        self.win.ctx_pos = self.mapToScene(e.pos())      # new images land where you right-clicked
        try:
            self.win.ctx.exec(e.globalPos())
        finally:
            self.win.ctx_pos = None

    # ---- Pan shortcut (Settings > Shortcuts > "Pan (hold + drag)", default Backspace)
    def _is_pan_key(self, e, release=False):
        reg = self.win.reg.get("Pan (hold + drag)")
        sc = reg[1].shortcuts() if reg else []
        if not sc or not sc[0].count():
            return False
        c = sc[0][0]
        return e.key() == c.key() and (release or e.modifiers() == c.keyboardModifiers())

    def event(self, e):
        if e.type() == QEvent.Type.ShortcutOverride and self._is_pan_key(e):
            e.accept()                                      # let the key reach keyPressEvent instead of the action
            return True
        return super().event(e)

    def keyPressEvent(self, e):
        k, sel = e.key(), self.scene().selectedItems()
        if k == Qt.Key.Key_Escape and self.win.drawing_bounds:
            self._bd = None
            self.win.end_draw_bounds(None)
        elif self._is_pan_key(e):                           # hold the Pan shortcut + left drag = pan
            if not e.isAutoRepeat():
                self._bs = True                             # moving the mouse pans while the key is held, no click
                self._pan = self.viewport().mapFromGlobal(QCursor.pos())
                self.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)
        elif self.win.images_locked and k in (Qt.Key.Key_Delete, Qt.Key.Key_Plus, Qt.Key.Key_Equal, Qt.Key.Key_Minus,
                                              Qt.Key.Key_BracketLeft, Qt.Key.Key_BracketRight):
            pass                                            # locked: a selected video can't be changed
        elif k == Qt.Key.Key_Delete:
            self.win.remove_items(sel)
        elif k in (Qt.Key.Key_Plus, Qt.Key.Key_Equal, Qt.Key.Key_Minus):
            for i in sel:
                f = 1 / 1.1 if k == Qt.Key.Key_Minus else 1.1
                i.setScale(self.win.limit_scale(max(i.w, i.h), i.scale() * f))
            self.win.dirty = True
            self.viewport().update()
        elif k in (Qt.Key.Key_BracketLeft, Qt.Key.Key_BracketRight):
            for i in sel:
                i.setRotation(i.rotation() + (-15 if k == Qt.Key.Key_BracketLeft else 15))
            self.win.dirty = True
            self.viewport().update()
        elif k == Qt.Key.Key_F and not e.modifiers():
            self.win.fit()
        else:
            super().keyPressEvent(e)

    def keyReleaseEvent(self, e):
        if self._is_pan_key(e, True) and not e.isAutoRepeat():
            self._bs = False
            self._pan = None
            if self.win.images_locked:
                self.viewport().setCursor(Qt.CursorShape.OpenHandCursor)
            else:
                self.viewport().unsetCursor()
        super().keyReleaseEvent(e)

    def focusOutEvent(self, e):
        if self._bs:
            self._pan = None
        self._bs = False
        super().focusOutEvent(e)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    dragMoveEvent = dragEnterEvent

    def dropEvent(self, e):
        self.win.open_paths([u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()],
                            self.mapToScene(e.position().toPoint()))


# ---------------------------------------------------------------- duplicate dialog
class DuplicateCard(QWidget):
    """Whole-card click target for quick duplicate selection."""
    def __init__(self, checkbox=None, parent=None):
        super().__init__(parent)
        self.checkbox = checkbox
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setStyleSheet("DuplicateCard { border: 1px solid #383838; border-radius: 8px; }\n"
                           "DuplicateCard:hover { background: #30343a; border-color: #5b9bd5; }")

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.checkbox is not None:
            self.checkbox.setChecked(not self.checkbox.isChecked())
            event.accept()
            return
        super().mousePressEvent(event)


class DupDialog(QDialog):
    def __init__(self, win, groups, title, note):
        super().__init__(win)
        self.win, self.boxes = win, []
        self.setWindowTitle(title)
        self.resize(1000, 700)
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel(note))
        sa = QScrollArea()
        sa.setWidgetResizable(True)
        host = QWidget()
        v = QVBoxLayout(host)
        sa.setWidget(host)
        lay.addWidget(sa)
        for g in groups:
            box = QGroupBox(g["title"])
            grid = QGridLayout(box)
            row = []
            for n, m in enumerate(g["members"]):
                card = DuplicateCard()
                cl = QVBoxLayout(card)
                pic = QLabel()
                pic.setPixmap(m["pm"].scaled(180, 180, Qt.AspectRatioMode.KeepAspectRatio,
                                             Qt.TransformationMode.SmoothTransformation))
                pic.setAlignment(Qt.AlignmentFlag.AlignCenter)
                lab = QLabel(m["info"])
                lab.setWordWrap(True)
                lab.setMaximumWidth(190)
                cl.addWidget(pic)
                cl.addWidget(lab)
                chk = None
                if m.get("item") is not None:
                    chk = QCheckBox("Remove from board")
                    chk.setChecked(m.get("remove", False))
                    card.checkbox = chk
                    b = QPushButton("Show on board")
                    b.clicked.connect(lambda _=False, it=m["item"]: win.focus_item(it))
                    cl.addWidget(chk)
                    cl.addWidget(b)
                if m.get("path"):
                    b = QPushButton("Reveal file")
                    b.clicked.connect(lambda _=False, p=m["path"]: reveal(p))
                    cl.addWidget(b)
                grid.addWidget(card, n // 5, n % 5)
                row.append((m, chk))
            self.boxes.append(row)
            v.addWidget(box)
        v.addStretch()
        bar = QHBoxLayout()
        ok = QPushButton("Remove checked from board")
        ok.clicked.connect(self.apply)
        cl_ = QPushButton("Close")
        cl_.clicked.connect(self.close)
        bar.addStretch()
        bar.addWidget(ok)
        bar.addWidget(cl_)
        lay.addLayout(bar)

    def apply(self):
        rm, skipped = [], 0
        for row in self.boxes:
            items = [(m, c) for m, c in row if c is not None and m["item"].scene() is not None]
            chosen = [m["item"] for m, c in items if c.isChecked()]
            has_file = any(m.get("path") for m, _ in row)
            if chosen and not has_file and len(chosen) >= len(items):
                skipped += 1            # never remove every copy of an image
                continue
            rm += chosen
        self.win.remove_items(rm)
        if skipped:
            QMessageBox.information(self, "RefBoard", f"{skipped} group(s) skipped: at least one copy must stay.")
        self.close()


# ---------------------------------------------------------------- folder pack importer
class FolderPackDialog(QDialog):
    """Choose several folders and build one visual pack from each folder."""
    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("Import folders as packs")
        self.resize(680, 520)
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("Each folder becomes one pack. Images are sorted by name and normalized to the same height."))

        self.folders = QListWidget()
        self.folders.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        lay.addWidget(self.folders, 1)

        row = QHBoxLayout()
        add = QPushButton("Add folder...")
        add_tree = QPushButton("Add folder + subfolders...")
        remove = QPushButton("Remove selected")
        clear = QPushButton("Clear")
        add.clicked.connect(self.add_folder)
        add_tree.clicked.connect(self.add_folder_tree)
        remove.clicked.connect(lambda: self._remove_selected())
        clear.clicked.connect(self.folders.clear)
        row.addWidget(add)
        row.addWidget(add_tree)
        row.addWidget(remove)
        row.addWidget(clear)
        row.addStretch(1)
        lay.addLayout(row)

        opts = QGroupBox("Pack layout")
        grid = QGridLayout(opts)
        self.columns = QSpinBox(); self.columns.setRange(1, 32); self.columns.setValue(2)
        self.rows = QSpinBox(); self.rows.setRange(1, 32); self.rows.setValue(2)
        self.pack_gap = QSpinBox(); self.pack_gap.setRange(0, 2000); self.pack_gap.setValue(80); self.pack_gap.setSuffix(" px")
        self.image_gap = QSpinBox(); self.image_gap.setRange(0, 200); self.image_gap.setValue(2); self.image_gap.setSuffix(" px")
        self.image_height = QSpinBox(); self.image_height.setRange(20, 4000); self.image_height.setValue(180); self.image_height.setSuffix(" px")
        grid.addWidget(QLabel("Package columns"), 0, 0); grid.addWidget(self.columns, 0, 1)
        grid.addWidget(QLabel("Package rows"), 1, 0); grid.addWidget(self.rows, 1, 1)
        grid.addWidget(QLabel("Space between packages"), 2, 0); grid.addWidget(self.pack_gap, 2, 1)
        grid.addWidget(QLabel("Space between images"), 3, 0); grid.addWidget(self.image_gap, 3, 1)
        grid.addWidget(QLabel("Normalized image height"), 4, 0); grid.addWidget(self.image_height, 4, 1)
        grid.setColumnStretch(1, 1)
        lay.addWidget(opts)
        lay.addWidget(QLabel("If there are more folders than the selected grid has slots, additional rows are added automatically."))

        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.button(QDialogButtonBox.StandardButton.Ok).setText("Import")
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    def add_folder(self):
        start = self.folders.item(self.folders.count() - 1).text() if self.folders.count() else ""
        folder = QFileDialog.getExistingDirectory(self, "Add folder", start)
        if folder and folder not in [self.folders.item(i).text() for i in range(self.folders.count())]:
            self.folders.addItem(folder)

    def add_folder_tree(self):
        start = self.folders.item(self.folders.count() - 1).text() if self.folders.count() else ""
        root = QFileDialog.getExistingDirectory(self, "Add folder and all subfolders", start)
        if not root:
            return
        existing = {self.folders.item(i).text() for i in range(self.folders.count())}
        found = []
        # Every directory containing supported media becomes its own pack.
        # The selected root is included too, if it directly contains media.
        for current, dirs, files in os.walk(root):
            dirs.sort(key=nat)
            if any(os.path.splitext(f)[1].lower() in EXTS for f in files):
                found.append(current)
        found.sort(key=nat)
        added = 0
        for current in found:
            if current not in existing:
                self.folders.addItem(current)
                existing.add(current)
                added += 1
        if not added:
            QMessageBox.information(self, "RefBoard", "No supported images were found in this folder or its subfolders.")

    def _remove_selected(self):
        for item in list(self.folders.selectedItems()):
            self.folders.takeItem(self.folders.row(item))

    def values(self):
        return {
            "folders": [self.folders.item(i).text() for i in range(self.folders.count())],
            "columns": self.columns.value(),
            "rows": self.rows.value(),
            "pack_gap": self.pack_gap.value(),
            "image_gap": self.image_gap.value(),
            "image_height": self.image_height.value(),
        }

    def accept(self):
        if not self.folders.count():
            QMessageBox.information(self, "RefBoard", "Add at least one folder first.")
            return
        super().accept()


# ---------------------------------------------------------------- settings dialog
class SVSquare(QWidget):
    changed = Signal(float, float)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(280, 190)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.hue = self.s = self.v = 0.0

    def paintEvent(self, e):
        p, r = QPainter(self), self.rect()
        g = QLinearGradient(r.left(), 0, r.right(), 0)
        g.setColorAt(0, QColor("white"))
        g.setColorAt(1, QColor.fromHsvF(min(self.hue, 0.9999), 1, 1))
        p.fillRect(r, g)
        g2 = QLinearGradient(0, r.top(), 0, r.bottom())
        g2.setColorAt(0, QColor(0, 0, 0, 0))
        g2.setColorAt(1, QColor("black"))
        p.fillRect(r, g2)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        pt = QPointF(self.s * (r.width() - 1), (1 - self.v) * (r.height() - 1))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor("black"), 3))
        p.drawEllipse(pt, 6, 6)
        p.setPen(QPen(QColor("white"), 1.5))
        p.drawEllipse(pt, 6, 6)

    def _set(self, pos):
        w, h = max(self.width() - 1, 1), max(self.height() - 1, 1)
        self.s, self.v = min(max(pos.x() / w, 0.0), 1.0), 1 - min(max(pos.y() / h, 0.0), 1.0)
        self.update()
        self.changed.emit(self.s, self.v)

    def mousePressEvent(self, e):
        self._set(e.position())

    def mouseMoveEvent(self, e):
        if e.buttons() & Qt.MouseButton.LeftButton:
            self._set(e.position())


class HueBar(QWidget):
    changed = Signal(float)

    def __init__(self):
        super().__init__()
        self.setFixedHeight(22)
        self.hue = 0.0

    def paintEvent(self, e):
        p, r = QPainter(self), self.rect().adjusted(0, 5, 0, -5)
        g = QLinearGradient(r.left(), 0, r.right(), 0)
        for i in range(7):
            g.setColorAt(i / 6, QColor.fromHsvF(min(i / 6, 0.9999), 1, 1))
        p.fillRect(r, g)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        c = QPointF(self.hue * (self.width() - 1), self.height() / 2)
        p.setBrush(QColor.fromHsvF(min(self.hue, 0.9999), 1, 1))
        p.setPen(QPen(QColor("black"), 3))
        p.drawEllipse(c, 7, 7)
        p.setPen(QPen(QColor("white"), 1.5))
        p.drawEllipse(c, 7, 7)

    def _set(self, pos):
        self.hue = min(max(pos.x() / max(self.width() - 1, 1), 0.0), 1.0)
        self.update()
        self.changed.emit(self.hue)

    def mousePressEvent(self, e):
        self._set(e.position())

    def mouseMoveEvent(self, e):
        if e.buttons() & Qt.MouseButton.LeftButton:
            self._set(e.position())


class ColorPicker(QDialog):
    """Saturation/value square + hue bar + RGB/hex fields + presets, recent colours and a screen eyedropper.
    `live(QColor)` is called on every change (preview); it is called with the original colour on Cancel."""
    PRESETS = ["#000000", "#1e1e1e", "#2b2b2b", "#6b2222", "#1f3b5c", "#24452d", "#808080", "#ffffff"]

    def __init__(self, parent, color, title="Select color", live=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.orig, self.live, self._eye = QColor(color), live, None
        self.h = max(self.orig.hsvHueF(), 0.0)
        self.s, self.v = self.orig.hsvSaturationF(), self.orig.valueF()
        lay = QVBoxLayout(self)
        lay.setSpacing(10)
        self.sq, self.hb = SVSquare(), HueBar()
        lay.addWidget(self.sq, 1)
        row = QHBoxLayout()
        row.addWidget(self.hb, 1)
        eye = QPushButton("Eyedropper")
        eye.setToolTip("Click, then click anywhere on screen to pick that colour (Esc cancels)")
        eye.clicked.connect(self.start_eyedropper)
        row.addWidget(eye)
        lay.addLayout(row)
        vals = QHBoxLayout()
        self.prev = QLabel()
        self.prev.setFixedSize(44, 26)
        vals.addWidget(self.prev)
        self.rgb = []
        for n in "RGB":
            vals.addWidget(QLabel(n))
            sp = QSpinBox()
            sp.setRange(0, 255)
            sp.valueChanged.connect(self._from_rgb)
            self.rgb.append(sp)
            vals.addWidget(sp)
        self.hex = QLineEdit()
        self.hex.setMaximumWidth(84)
        self.hex.editingFinished.connect(lambda: self.set_color(QColor("#" + self.hex.text().lstrip("#"))))
        vals.addWidget(QLabel("#"))
        vals.addWidget(self.hex)
        lay.addLayout(vals)
        cfg = QSettings("RefBoard", "RefBoard")
        try:
            self.recent = json.loads(cfg.value("recent_colors", "[]", type=str))
        except Exception:
            self.recent = []
        for name, cols in (("Presets", self.PRESETS), ("Recent", self.recent)):
            r = QHBoxLayout()
            lbl = QLabel(name)
            lbl.setFixedWidth(52)
            r.addWidget(lbl)
            for hx in cols:
                b = QPushButton()
                b.setFixedSize(24, 24)
                b.setStyleSheet(f"background:{hx}; border:1px solid #777;")
                b.clicked.connect(lambda _=False, h=hx: self.set_color(QColor(h)))
                r.addWidget(b)
            if not cols:
                r.addWidget(QLabel("(colours you apply show up here)"))
            r.addStretch(1)
            lay.addLayout(r)
        bb = QDialogButtonBox()
        ok = bb.addButton("Apply", QDialogButtonBox.ButtonRole.AcceptRole)
        bb.addButton("Cancel", QDialogButtonBox.ButtonRole.RejectRole)
        ok.setDefault(True)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        self.sq.changed.connect(lambda s, v: self._hsv(None, s, v))
        self.hb.changed.connect(lambda h: self._hsv(h, None, None))
        self._refresh(live=False)

    def color(self):
        return QColor.fromHsvF(min(self.h, 0.9999), self.s, self.v)

    def _hsv(self, h, s, v):
        self.h = self.h if h is None else h
        self.s = self.s if s is None else s
        self.v = self.v if v is None else v
        self._refresh()

    def _from_rgb(self):
        self.set_color(QColor(*[sp.value() for sp in self.rgb]), skip="rgb")

    def set_color(self, c, hex_text=None, skip=None):
        if not c.isValid():
            self._refresh(live=False)
            return
        if c.hsvHueF() >= 0:
            self.h = c.hsvHueF()
        self.s, self.v = c.hsvSaturationF(), c.valueF()
        self._refresh(skip=skip)

    def _refresh(self, skip=None, live=True):
        c = self.color()
        self.sq.hue, self.sq.s, self.sq.v = self.h, self.s, self.v
        self.hb.hue = self.h
        self.sq.update()
        self.hb.update()
        if skip != "rgb":
            for sp, val in zip(self.rgb, (c.red(), c.green(), c.blue())):
                sp.blockSignals(True)
                sp.setValue(val)
                sp.blockSignals(False)
        self.hex.setText(c.name()[1:])
        self.prev.setStyleSheet(f"background:{c.name()}; border:1px solid #888;")
        if live and self.live:
            self.live(c)

    # ---- screen eyedropper: follows the cursor, the next left click commits
    def start_eyedropper(self):
        if self._eye:
            return
        self._eye_orig = self.color()
        self._eye = QTimer(self)
        self._eye.timeout.connect(self._eye_tick)
        self._eye.start(25)
        QApplication.setOverrideCursor(Qt.CursorShape.CrossCursor)
        self.grabKeyboard()

    def _eye_stop(self, cancel=False):
        if self._eye:
            self._eye.stop()
            self._eye = None
            QApplication.restoreOverrideCursor()
            self.releaseKeyboard()
            if cancel:
                self.set_color(self._eye_orig)

    def _eye_tick(self):
        pos = QCursor.pos()
        scr = QGuiApplication.screenAt(pos)
        if scr:
            g = scr.geometry()
            img = scr.grabWindow(0, pos.x() - g.x(), pos.y() - g.y(), 1, 1).toImage()
            if not img.isNull():
                self.set_color(img.pixelColor(0, 0))
        if QApplication.mouseButtons() & Qt.MouseButton.LeftButton:
            self._eye_stop()

    def keyPressEvent(self, e):
        if e.key() == Qt.Key.Key_Escape and self._eye:
            self._eye_stop(cancel=True)
            return
        super().keyPressEvent(e)

    def done(self, r):
        self._eye_stop(cancel=True)
        if int(r) == 1:
            hx = self.color().name()
            rec = [hx] + [c for c in self.recent if c != hx]
            QSettings("RefBoard", "RefBoard").setValue("recent_colors", json.dumps(rec[:10]))
        elif self.live:
            self.live(self.orig)
        super().done(r)

    @staticmethod
    def pick(parent, color, title="Select color", live=None):
        d = ColorPicker(parent, color, title, live)
        return d.color() if d.exec() else None


class SettingsDialog(QDialog):
    def __init__(self, win, tab=None):
        super().__init__(win)
        self.win = win
        self.setWindowTitle("Settings")
        self.resize(600, 560)
        self.orig = (QColor(win.bg_color), QColor(win.area_color))
        self.bg, self.area = QColor(win.bg_color), QColor(win.area_color)
        lay = QVBoxLayout(self)
        self.tabs = QTabWidget()
        lay.addWidget(self.tabs)
        self._general()
        self._images()
        self._video()
        self._canvas()
        self._boundaries()
        self._shortcuts()
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        for i in range(self.tabs.count()):
            if self.tabs.tabText(i) == tab:
                self.tabs.setCurrentIndex(i)

    def _page(self, name):
        w = QWidget()
        lay = QVBoxLayout(w)
        self.tabs.addTab(w, name)
        return lay

    # ---- General
    def _general(self):
        lay = self._page("General")
        g = QGroupBox("Moving")
        gl = QVBoxLayout(g)
        self.magnet = QCheckBox("Magnet: snap to the borders of other images while moving")
        self.magnet.setChecked(self.win.magnet)
        gl.addWidget(self.magnet)
        lay.addWidget(g)
        if sys.platform == "win32":
            g = QGroupBox("Windows")
            gl = QVBoxLayout(g)
            p = QPushButton("Enable Explorer previews for .rboard files")
            p.clicked.connect(self.win.enable_previews)
            gl.addWidget(p)
            p = QPushButton("Open .rboard files with RefBoard (file association)")
            p.clicked.connect(self.win.associate_files)
            gl.addWidget(p)
            lay.addWidget(g)
        lay.addStretch(1)

    # ---- Images
    def _images(self):
        w, lay = self.win, self._page("Images")
        g = QGroupBox("Image size limits (longest side)")
        gl = QGridLayout(g)
        self.mn, self.mx = QSpinBox(), QSpinBox()
        for r, (sp, val, txt, lbl) in enumerate(((self.mn, w.min_size, "no minimum", "Minimum"),
                                                 (self.mx, w.max_size, "no maximum", "Maximum"))):
            sp.setRange(0, 1000000)
            sp.setSingleStep(50)
            sp.setSuffix(" px")
            sp.setSpecialValueText(txt)
            sp.setValue(val)
            b = QPushButton("Use selected image")
            b.setToolTip("Take the current size of the selected image")
            b.clicked.connect(lambda _=False, s=sp: self.use_selected(s))
            gl.addWidget(QLabel(lbl), r, 0)
            gl.addWidget(sp, r, 1)
            gl.addWidget(b, r, 2)
        gl.setColumnStretch(1, 1)
        gl.addWidget(QLabel("Limits apply to new images, resizing and the +/- keys. Set 0 for no limit."), 2, 0, 1, 3)
        self.image_sampling = QComboBox()
        # These are the common viewport equivalents of IrfanView-style
        # resampling choices. Bilinear corresponds to Triangle; Bicubic is the
        # general cubic/Mitchell-style option; Lanczos is the sharper/slower one.
        self.image_sampling.addItems([
            "Auto (best quality)",
            "Area average (box)",
            "Lanczos",
            "Bicubic",
            "Bilinear",
            "Nearest neighbor",
        ])
        saved_sampling = w.cfg.value("image_sampling", "Auto (best quality)", type=str)
        if saved_sampling not in [self.image_sampling.itemText(i) for i in range(self.image_sampling.count())]:
            saved_sampling = "Auto (best quality)"
        self.image_sampling.setCurrentText(saved_sampling)
        gl.addWidget(QLabel("Default image sampling"), 4, 0)
        gl.addWidget(self.image_sampling, 4, 1, 1, 2)
        ap = QPushButton("Apply limits to all images now")
        ap.clicked.connect(self.apply_now)
        gl.addWidget(ap, 3, 0, 1, 3)
        lay.addWidget(g)
        g = QGroupBox("Arrange")
        fl = QFormLayout(g)
        self.gap = QSpinBox()
        self.gap.setRange(0, 500)
        self.gap.setSuffix(" px")
        self.gap.setValue(w.pack_gap)
        fl.addRow("Gap between arranged images", self.gap)
        lay.addWidget(g)
        lay.addStretch(1)

    def use_selected(self, sp):
        its = self.win.targets(selected_only=True)
        if not its:
            QMessageBox.information(self, "RefBoard", "Select an image on the canvas first "
                                    "(unlock the canvas only if you need to move or resize it).")
            return
        it = its[0]
        sp.setValue(int(round(max(it.w, it.h) * it.scale())))

    # ---- Video playback
    def _video(self):
        lay = self._page("Video")
        g = QGroupBox("Playback on hover")
        fl = QFormLayout(g)
        self.hover_mode = QComboBox(); self.hover_mode.addItems(["Normal playback", "Fast timelapse"])
        self.hover_mode.setCurrentText(self.win.cfg.value("video/hover_mode", "Normal playback", type=str))
        fl.addRow("Hover behavior", self.hover_mode)
        self.timelapse_speed = QDoubleSpinBox(); self.timelapse_speed.setRange(1.5, 60.0)
        self.timelapse_speed.setSingleStep(0.5); self.timelapse_speed.setDecimals(1); self.timelapse_speed.setSuffix("x")
        self.timelapse_speed.setValue(self.win.cfg.value("video/timelapse_speed", 3.0, type=float))
        self.timelapse_speed.setEnabled(self.hover_mode.currentText() == "Fast timelapse")
        self.hover_mode.currentTextChanged.connect(lambda t: self.timelapse_speed.setEnabled(t == "Fast timelapse"))
        fl.addRow("Fast timelapse speed", self.timelapse_speed)
        self.filmstrip_count = QSpinBox(); self.filmstrip_count.setRange(3, 20)
        self.filmstrip_count.setValue(self.win.cfg.value("video/filmstrip_count", 8, type=int))
        fl.addRow("Filmstrip thumbnails", self.filmstrip_count)
        lay.addWidget(g)
        lay.addWidget(QLabel("Click a filmstrip thumbnail to jump to that part of the video."))
        lay.addStretch(1)

    # ---- Canvas
    def _canvas(self):
        w, lay = self.win, self._page("Canvas")
        g = QGroupBox("Colors")
        fl = QFormLayout(g)
        self.bg_btn, self.area_btn = QPushButton(), QPushButton()
        for b, which in ((self.bg_btn, "bg"), (self.area_btn, "area")):
            b.setFixedWidth(110)
            b.clicked.connect(lambda _=False, k=which: self.pick(k))
        self.paint_btns()
        fl.addRow("Background color", self.bg_btn)
        fl.addRow("Utilized area color", self.area_btn)
        lay.addWidget(g)
        g = QGroupBox("Display")
        gl = QVBoxLayout(g)
        self.show_area = QCheckBox("Show utilized area (the box around all images)")
        self.show_area.setChecked(w.show_area)
        self.show_bounds = QCheckBox("Show the arrange boundary outline")
        self.show_bounds.setChecked(w.show_bounds)
        gl.addWidget(self.show_area)
        gl.addWidget(self.show_bounds)
        self.lock_position = QComboBox()
        self.lock_position.addItems(["Top left", "Top right", "Bottom left", "Bottom right"])
        self.lock_position.setCurrentText(w.cfg.value("locks/position", "Top right", type=str))
        gl.addWidget(QLabel("Lock indicators position"))
        gl.addWidget(self.lock_position)
        lay.addWidget(g)
        lay.addStretch(1)

    def pick(self, which):
        w = self.win

        def live(c):
            if which == "bg":
                w.bg_color = QColor(c)
            else:
                w.area_color = QColor(c)
            w.view.viewport().update()
        c = ColorPicker.pick(self, self.bg if which == "bg" else self.area,
                             "Background color" if which == "bg" else "Utilized area color", live)
        if c is not None:
            if which == "bg":
                self.bg = c
            else:
                self.area = c
            self.paint_btns()

    def paint_btns(self):
        for b, c in ((self.bg_btn, self.bg), (self.area_btn, self.area)):
            b.setText(c.name())
            b.setStyleSheet(f"background:{c.name()}; color:{'#000' if c.lightness() > 128 else '#fff'};"
                            f" border:1px solid #888; min-height:20px;")

    # ---- Boundaries (saved boundaries are shared by every board)
    def _boundaries(self):
        lay = self._page("Boundaries")
        lay.addWidget(QLabel("Saved boundaries are available in every board. These buttons act immediately."))
        self.blist = QListWidget()
        lay.addWidget(self.blist, 1)
        row = QHBoxLayout()
        for text, fn in (("Use selected", self.b_use), ("Delete selected", self.b_del),
                         ("Save current boundary...", self.b_save)):
            b = QPushButton(text)
            b.clicked.connect(lambda _=False, f=fn: f())
            row.addWidget(b)
        lay.addLayout(row)
        self.b_fill()

    def b_fill(self):
        self.blist.clear()
        for b in self.win.saved_bounds():
            self.blist.addItem(f"{b['name']}   ({b['w']:.0f} x {b['h']:.0f})")

    def b_name(self):
        r = self.blist.currentRow()
        lst = self.win.saved_bounds()
        return lst[r]["name"] if 0 <= r < len(lst) else None

    def b_use(self):
        n = self.b_name()
        if n:
            self.win.apply_saved(n)

    def b_del(self):
        n = self.b_name()
        if n:
            self.win.delete_saved(n)
            self.b_fill()

    def b_save(self):
        self.win.save_boundary()
        self.b_fill()

    # ---- Shortcuts
    def _shortcuts(self):
        lay = self._page("Shortcuts")
        lay.addWidget(QLabel("Click a box and press the new key combination. Backspace/Delete clear it."))
        self.sc_edits = {}
        self.sc_rows = []
        self.sc_search = QLineEdit()
        self.sc_search.setPlaceholderText("Search actions by name...")
        self.sc_search.textChanged.connect(self.filter_shortcuts)
        lay.addWidget(self.sc_search)
        reg = self.win.reg
        t = self.table = QTableWidget(len(reg), 3)
        t.setHorizontalHeaderLabels(["Action", "Shortcut", ""])
        t.verticalHeader().hide()
        hh = t.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        hh.setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        hh.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        t.setColumnWidth(1, 170)
        t.setColumnWidth(2, 70)
        t.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        t.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        for r, (aid, (text, a, defs)) in enumerate(reg.items()):
            t.setItem(r, 0, self._ti(aid.replace("/", "  \u203a  ")))
            ed = QKeySequenceEdit()
            ed.setMaximumSequenceLength(1)
            cur = a.shortcuts()
            ed.setKeySequence(cur[0] if cur else QKeySequence())
            if len(cur) > 1:
                ed.setToolTip("Also: " + ", ".join(s.toString() for s in cur[1:]) + " (editing replaces all)")
            t.setCellWidget(r, 1, ed)
            rb = QPushButton("Reset")
            flag = [False]
            rb.clicked.connect(lambda _=False, e=ed, d=defs, f=flag: (
                e.setKeySequence(QKeySequence(d[0]) if d else QKeySequence()), f.__setitem__(0, True)))
            t.setCellWidget(r, 2, rb)
            self.sc_rows.append((r, (aid + " " + text).lower()))
            self.sc_edits[aid] = (ed, ed.keySequence().toString(), flag)
        lay.addWidget(t, 1)
        ra = QPushButton("Reset all shortcuts")
        ra.clicked.connect(self.reset_all_shortcuts)
        lay.addWidget(ra)

    def filter_shortcuts(self, query):
        q = (query or "").strip().lower()
        for row, haystack in self.sc_rows:
            self.table.setRowHidden(row, bool(q) and q not in haystack)

    @staticmethod
    def _ti(text):
        from PySide6.QtWidgets import QTableWidgetItem
        return QTableWidgetItem(text)

    def reset_all_shortcuts(self):
        for aid, (ed, init, flag) in self.sc_edits.items():
            defs = self.win.reg[aid][2]
            ed.setKeySequence(QKeySequence(defs[0]) if defs else QKeySequence())
            flag[0] = True

    def _final_shortcuts(self):
        """aid -> list of key strings after this dialog's edits (None = untouched)"""
        out = {}
        for aid, (ed, init, flag) in self.sc_edits.items():
            defs = self.win.reg[aid][2]
            s = ed.keySequence().toString()
            if flag[0]:
                out[aid] = list(defs)                       # reset -> all defaults (e.g. Redo has two)
            elif s != init:
                out[aid] = [s] if s else []
        return out

    # ---- values / buttons
    def values(self):
        mn, mx = self.mn.value(), self.mx.value()
        if mx and mn > mx:
            mx = mn
        return mn, mx

    def apply_now(self):
        self.win.min_size, self.win.max_size = self.values()
        self.win.clamp_limits(self.win.items())

    def reject(self):
        self.win.bg_color, self.win.area_color = QColor(self.orig[0]), QColor(self.orig[1])
        self.win.view.viewport().update()
        super().reject()

    def accept(self):
        w = self.win
        changes = self._final_shortcuts()
        final = {aid: [a.shortcuts()[i].toString() for i in range(len(a.shortcuts()))]
                 for aid, (t, a, d) in w.reg.items()}
        final.update(changes)
        owners = {}
        for aid, keys in final.items():
            for k in keys:
                owners.setdefault(k, []).append(aid)
        clash = {k: v for k, v in owners.items() if len(v) > 1}
        if clash:
            k, v = next(iter(clash.items()))
            QMessageBox.warning(self, "Shortcut conflict",
                                f"{k} is used by more than one action:\n\n" +
                                "\n".join(x.replace("/", " > ") for x in v) +
                                "\n\nChange one of them first.")
            self.tabs.setCurrentIndex(self.tabs.count() - 1)
            return
        for aid, keys in changes.items():
            w.set_shortcut(aid, keys)
        w.magnet = self.magnet.isChecked()
        w.min_size, w.max_size = self.values()
        w.cfg.setValue("magnet", w.magnet)
        w.cfg.setValue("min_size", w.min_size)
        w.cfg.setValue("max_size", w.max_size)
        w.image_sampling = self.image_sampling.currentText()
        w.cfg.setValue("image_sampling", w.image_sampling)
        # Sampling is part of each item's viewport cache key; clearing the
        # current pixmaps also makes the new filter appear immediately.
        for it in w.items():
            it.sample_pm = None
            it.sample_key = None
            it.sample_req = False
        w.bg_color, w.area_color, w.pack_gap = QColor(self.bg), QColor(self.area), self.gap.value()
        w.cfg.setValue("bg_color", self.bg.name())
        w.cfg.setValue("area_color", self.area.name())
        w.cfg.setValue("pack_gap", w.pack_gap)
        w.cfg.setValue("video/hover_mode", self.hover_mode.currentText())
        w.cfg.setValue("video/timelapse_speed", self.timelapse_speed.value())
        w.cfg.setValue("video/filmstrip_count", self.filmstrip_count.value())
        w.cfg.setValue("locks/position", self.lock_position.currentText())
        w.lock_indicators.refresh()
        w.act_area.setChecked(self.show_area.isChecked())
        w.act_show_bounds.setChecked(self.show_bounds.isChecked())
        w.view.viewport().update()
        super().accept()


# ---------------------------------------------------------------- hover title bar
class TitleBar(QWidget):
    """Custom title bar for the frameless window; MainWindow only shows it while the mouse is at the top."""
    H = 30

    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.setFixedHeight(self.H)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(12, 0, 0, 0)
        lay.setSpacing(0)
        self.lbl = QLabel("RefBoard")
        self.lbl.setStyleSheet("color:#ccc;")
        self.lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        lay.addWidget(self.lbl, 1)
        self.setStyleSheet("QPushButton{border:none;background:transparent;color:#ccc;font-size:15px;"
                           "min-width:44px;min-height:%dpx;}QPushButton:hover{background:#444;}"
                           "QPushButton#close:hover{background:#c0392b;color:#fff;}" % self.H)
        for text, name, fn in (("\u2013", "min", win.showMinimized), ("\u25a1", "max", self.toggle_max),
                               ("\u00d7", "close", win.close)):
            b = QPushButton(text)
            b.setObjectName(name)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            b.clicked.connect(lambda _=False, f=fn: f())
            lay.addWidget(b)
        self.hide()

    def toggle_max(self):
        if self.win.canvas_locked:
            return
        self.win.showNormal() if self.win.isMaximized() else self.win.showMaximized()

    def paintEvent(self, e):
        QPainter(self).fillRect(self.rect(), QColor(26, 26, 26, 235))

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton and self.win.windowHandle():
            self.win.windowHandle().startSystemMove()

    def mouseDoubleClickEvent(self, e):
        self.toggle_max()


# ---------------------------------------------------------------- home screen
def ago(ts):
    s = max(0.0, time.time() - ts)
    for sec, name in ((31536000, "year"), (2592000, "month"), (86400, "day"), (3600, "hour"), (60, "minute")):
        if s >= sec:
            n = int(s // sec)
            return f"{n} {name}{'s' if n != 1 else ''} ago"
    return "just now"


def norm(p):
    return os.path.normcase(os.path.abspath(p))


def make_icon(draw, size=22):
    pm = QPixmap(size * 2, size * 2)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.scale(2, 2)
    draw(p, size)
    p.end()
    pm.setDevicePixelRatio(2)
    return QIcon(pm)


def star_path(cx, cy, r):
    pts = []
    for k in range(10):
        a = -math.pi / 2 + k * math.pi / 5
        rr = r if k % 2 == 0 else r * 0.45
        pts.append(QPointF(cx + rr * math.cos(a), cy + rr * math.sin(a)))
    path = QPainterPath()
    path.addPolygon(QPolygonF(pts))
    path.closeSubpath()
    return path


def _d_folder(p, s):
    p.setPen(QPen(QColor("#dddddd"), 1.6))
    p.setBrush(Qt.BrushStyle.NoBrush)
    path = QPainterPath()
    path.moveTo(3, 6.5)
    path.lineTo(8.5, 6.5)
    path.lineTo(10.5, 8.5)
    path.lineTo(19, 8.5)
    path.lineTo(19, 17.5)
    path.lineTo(3, 17.5)
    path.closeSubpath()
    p.drawPath(path)


def _d_hand(p, s):
    f = QFont("Segoe UI Emoji")
    f.setPixelSize(17)
    p.setFont(f)
    p.setPen(QColor("#f5c542"))
    p.drawText(QRectF(0, 0, s, s), Qt.AlignmentFlag.AlignCenter, "\U0001F44B")


def _d_search(p, s):
    p.setPen(QPen(QColor("#9a9a9a"), 1.6))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawEllipse(QPointF(9, 9), 5.5, 5.5)
    p.drawLine(QPointF(13.2, 13.2), QPointF(18, 18))


def _d_star(fill):
    def draw(p, s):
        p.setPen(QPen(QColor("#f5c542" if fill else "#bdbdbd"), 1.5))
        p.setBrush(QColor("#f5c542") if fill else Qt.BrushStyle.NoBrush)
        p.drawPath(star_path(s / 2, s / 2 + 0.5, 8.5))
    return draw


def draw_pin(p, c, on):
    p.save()
    p.translate(c)
    col = QColor("#ffffff") if on else QColor(255, 255, 255, 110)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(col)
    p.drawRoundedRect(QRectF(-5, -9, 10, 3), 1, 1)
    p.drawRect(QRectF(-2.5, -6, 5, 7))
    p.drawRoundedRect(QRectF(-6, 1, 12, 2.5), 1, 1)
    p.setPen(QPen(col, 1.6))
    p.drawLine(QPointF(0, 3.5), QPointF(0, 9))
    p.restore()


class BoardCard(QWidget):
    """One board on the home screen: thumbnail tile, name, 'Edited ... ago'. Click opens, right-click = menu."""

    def __init__(self, home, path):
        super().__init__(home.host)
        self.home, self.path = home, path
        self.key = norm(path)
        self.name = os.path.splitext(os.path.basename(path))[0]
        try:
            st = os.stat(path)
            self.mtime = st.st_mtime
        except OSError:
            self.mtime = 0
        self.hover, self._pm, self._pm_key = False, None, None
        self.hover_pos = QPointF()
        self.setToolTip("Tags: " + (", ".join(home.tags.get(self.key, [])) or "none"))
        self.setMouseTracking(True)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def fav_rect(self):
        # Favourite badge: top-left corner of the thumbnail.
        return QRectF(11 + 17 - 12, 11 + 17 - 12, 24, 24)

    def pin_rect(self):
        # Stack the pin badge directly below the favourite badge in the top-left.
        return QRectF(11 + 17 - 12, 11 + 45 - 12, 24, 24)

    def reset_pm(self):
        self._pm = self._pm_key = None
        self.update()

    def paintEvent(self, e):
        h, S = self.home, self.home.thumb
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        if self.hover:
            p.save()
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(255, 255, 255, 12))
            p.drawRoundedRect(QRectF(self.rect()).adjusted(1, 1, -1, -1), 10, 10)
        tile = QRectF(11, 11, S, S)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#141414"))
        p.drawRoundedRect(tile, 9, 9)
        img = h.thumb_img(self.path)
        if img is not None:
            if self._pm is None or self._pm_key != (S, img.cacheKey()):
                self._pm = QPixmap.fromImage(img.scaled(S * 2, S * 2, Qt.AspectRatioMode.KeepAspectRatio,
                                                        Qt.TransformationMode.SmoothTransformation))
                self._pm_key = (S, img.cacheKey())
            k = min(S / self._pm.width(), S / self._pm.height())
            w, hh = self._pm.width() * k, self._pm.height() * k
            clip = QPainterPath()
            clip.addRoundedRect(tile, 9, 9)
            p.save()
            p.setClipPath(clip)
            p.drawPixmap(QRectF(tile.x() + (S - w) / 2, tile.y() + (S - hh) / 2, w, hh), self._pm,
                         QRectF(self._pm.rect()))
            p.restore()
        pr = self.pin_rect()
        if self.key in h.pins or self.hover:
            # Match the favourite badge: dark circular backing with a white pin.
            p.setPen(QPen(QColor("#171717"), 3))
            p.setBrush(QColor("#242424"))
            p.drawEllipse(pr.adjusted(1, 1, -1, -1))
            draw_pin(p, pr.center(), self.key in h.pins)
        if self.key in h.favs or self.hover:
            # Same badge as the pin: dark circular backing. Gray star = not favourited (click to favourite),
            # yellow star = favourited.
            fr = self.fav_rect()
            on = self.key in h.favs
            p.setPen(QPen(QColor("#171717"), 3))
            p.setBrush(QColor("#242424"))
            p.drawEllipse(fr.adjusted(1, 1, -1, -1))
            if on:
                p.setPen(QPen(QColor("#3a2a00"), 2))
                p.setBrush(QColor("#f5c542"))
            else:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(255, 255, 255, 110))
            p.drawPath(star_path(fr.center().x(), fr.center().y(), 9))
        f = QFont()
        f.setPixelSize(15)
        f.setBold(True)
        p.setFont(f)
        p.setPen(QColor("#f2f2f2"))
        p.drawText(QRectF(11, 11 + S + 14, S, 26), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                   QFontMetrics(f).elidedText(self.name, Qt.TextElideMode.ElideRight, S))
        f2 = QFont()
        f2.setPixelSize(12)
        p.setFont(f2)
        p.setPen(QColor("#9a9a9a"))
        p.drawText(QRectF(11, 11 + S + 40, S, 26), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                   "Edited " + ago(self.mtime))
        if h.show_card_tags:
            tags = h.tags.get(self.key, [])[:4]
            x, y = 11.0, 11 + S + 68
            for tag in tags:
                color = QColor(h.tag_colors.get(tag, "#397f88"))
                fm = QFontMetrics(f2)
                tw = min(S, fm.horizontalAdvance(tag) + 16)
                if x + tw > 11 + S:
                    break
                p.setPen(Qt.PenStyle.NoPen); p.setBrush(color)
                p.drawRoundedRect(QRectF(x, y, tw, 22), 7, 7)
                p.setPen(QColor("#ffffff"))
                p.drawText(QRectF(x + 8, y, tw - 16, 22), Qt.AlignmentFlag.AlignVCenter, tag)
                x += tw + 5
        if self.hover:
            p.restore()

    def enterEvent(self, e):
        self.hover = True
        self.hover_pos = e.position() if hasattr(e, "position") else QPointF(self.width()/2, self.height()/2)
        self.update()

    def mouseMoveEvent(self, e):
        self.hover = True
        self.hover_pos = e.position() if hasattr(e, "position") else QPointF(self.width()/2, self.height()/2)
        self.update()
        super().mouseMoveEvent(e)

    def leaveEvent(self, e):
        self.hover = False
        self.hover_pos = QPointF(self.width() / 2, self.height() / 2)
        self.update()

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            if self.pin_rect().contains(e.position()):
                self.home.toggle_pin(self.path)
            elif self.fav_rect().contains(e.position()):
                self.home.toggle_fav(self.path)
            else:
                self.home.open(self.path)

    def contextMenuEvent(self, e):
        self.home.card_menu(self, e.globalPos())


class CardHost(QWidget):
    def __init__(self, home):
        super().__init__()
        self.home = home

    def contextMenuEvent(self, e):
        self.home.area_menu(e.globalPos())


class BoardHoverPreview(QWidget):
    """Mouse-transparent, floating enlarged board thumbnail (Steam-style hover preview)."""
    def __init__(self, home):
        super().__init__(None, Qt.WindowType.ToolTip | Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint)
        self.home = home
        self.image = QImage()
        self.caption = ""
        self._tilt_x = self._tilt_y = 0.0
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setFixedSize(320, 370)
        self.hide()

    def show_for(self, card, global_pos=None):
        self.caption = card.name
        img = card.home.thumb_img(card.path)
        self.image = QImage(img) if img is not None else QImage()
        pos = global_pos or QCursor.pos()
        screen = QApplication.screenAt(pos) or QApplication.primaryScreen()
        area = screen.availableGeometry() if screen else QRect(0, 0, 1920, 1080)
        w, h = self.width(), self.height()
        # The enlarged preview floats beside the actual pointer, like Steam's
        # inventory-card hover, instead of appearing at a fixed thumbnail edge.
        x = pos.x() + 24
        if x + w > area.right() - 8:
            x = pos.x() - w - 24
        y = pos.y() - int(h * 0.42)
        x = max(area.left() + 8, min(x, area.right() - w - 8))
        y = max(area.top() + 8, min(y, area.bottom() - h - 8))
        self._tilt_x = max(-1.0, min(1.0, (pos.x() - (x + w/2)) / max(1, w/2)))
        self._tilt_y = max(-1.0, min(1.0, (pos.y() - (y + h/2)) / max(1, h/2)))
        self.setGeometry(x, y, w, h)
        if not self.isVisible():
            self.show()
        self.raise_()
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        card = QRectF(13, 10, self.width()-26, self.height()-54)
        # Draw a floating, perspective-leaning enlarged thumbnail. The slight
        # shear/rotation follows the pointer, matching Steam's hover card motion.
        p.save()
        cx, cy = card.center().x(), card.center().y()
        p.translate(cx, cy)
        p.shear(-self._tilt_y * 0.10, self._tilt_x * 0.08)
        p.rotate(self._tilt_x * 4.5)
        p.scale(1.035)
        p.translate(-cx, -cy)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(0, 0, 0, 150))
        p.drawRoundedRect(card.adjusted(3, 6, -3, -2), 8, 8)
        p.setPen(QPen(QColor(210, 220, 235, 150), 1))
        p.setBrush(QColor(25, 29, 36, 248))
        p.drawRoundedRect(card, 8, 8)
        inner = card.adjusted(7, 7, -7, -7)
        p.save()
        clip = QPainterPath(); clip.addRoundedRect(inner, 5, 5)
        p.setClipPath(clip)
        if not self.image.isNull():
            scaled = self.image.scaled(int(inner.width()*2), int(inner.height()*2),
                                       Qt.AspectRatioMode.KeepAspectRatio,
                                       Qt.TransformationMode.SmoothTransformation)
            x = inner.x() + (inner.width()-scaled.width()/2)/2
            y = inner.y() + (inner.height()-scaled.height()/2)/2
            p.drawImage(QPointF(x, y), scaled)
        else:
            p.fillRect(inner, QColor("#303030"))
        p.restore()
        p.restore()
        f = QFont("Segoe UI", 11); f.setBold(True); p.setFont(f)
        p.setPen(QColor("#f2f2f2"))
        p.drawText(QRectF(13, self.height()-38, self.width()-26, 24),
                   Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                   QFontMetrics(f).elidedText(self.caption, Qt.TextElideMode.ElideRight, self.width()-28))


class CardScroll(QScrollArea):
    def __init__(self, home):
        super().__init__()
        self.home = home

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.home.relayout()

    def wheelEvent(self, e):
        if e.modifiers() & Qt.KeyboardModifier.ControlModifier:        # Ctrl + wheel = thumbnail size
            self.home.set_thumb(self.home.thumb + (10 if e.angleDelta().y() > 0 else -10))
            e.accept()
            return
        super().wheelEvent(e)


class HomeTop(QWidget):
    """Top strip of the home screen: drag area + minimise / maximise / close (frameless window only)."""
    H = 34

    def __init__(self, win):
        super().__init__()
        self.win = win
        self.setFixedHeight(self.H)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addStretch(1)
        self.setStyleSheet("QPushButton{border:none;background:transparent;color:#ccc;font-size:15px;"
                           "min-width:44px;min-height:%dpx;}QPushButton:hover{background:#2a2a2a;}"
                           "QPushButton#close:hover{background:#c0392b;color:#fff;}" % self.H)
        self.btns = []
        for text, name, fn in (("\u2013", "min", win.showMinimized), ("\u25a1", "max", win.titlebar.toggle_max),
                               ("\u00d7", "close", win.close)):
            b = QPushButton(text)
            b.setObjectName(name)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            b.clicked.connect(lambda _=False, f=fn: f())
            lay.addWidget(b)
            self.btns.append(b)
        self.sync()

    def sync(self):
        for b in self.btns:
            b.setVisible(self.win.frameless)

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton and self.win.frameless and self.win.windowHandle():
            self.win.windowHandle().startSystemMove()

    def mouseDoubleClickEvent(self, e):
        if self.win.frameless:
            self.win.titlebar.toggle_max()


class HomeScreen(QWidget):
    """Startup screen: every .rboard in the chosen folder as a card. Pin / favourite / sort / search."""
    SORTS = (("name", "Nome"), ("modified", "Modificado"), ("recent", "Recente"), ("created", "Criado"))
    SIZES = (("Pequeno", 110), ("M\u00e9dio", 155), ("Grande", 220), ("Enorme", 300))
    CSS = """
    QFrame#side, QFrame#main {background:#171717; border:1px solid #262626; border-radius:16px;}
    QPushButton#nav {text-align:left; padding:0 12px; border:none; border-radius:8px; color:#e6e6e6;
                     font-size:15px; min-height:34px;}
    QPushButton#nav:checked {background:#2b2b2b;}
    QPushButton#nav:hover:!checked {background:#232323;}
    QLabel#h1 {font-size:30px; font-weight:600; color:#ffffff; background:transparent; border:none;}
    QLabel#h2 {font-size:15px; font-weight:700; color:#eeeeee; background:transparent; border:none;}
    QLabel#hint {font-size:13px; color:#8f8f8f; background:transparent; border:none;}
    QLabel#empty {font-size:15px; color:#8f8f8f; background:transparent;}
    QLineEdit#search {background:#1f1f1f; border:1px solid #2c2c2c; border-radius:8px; padding:3px 6px;
                      color:#dddddd; font-size:15px;}
    QPushButton#new {background:#0b64e8; color:#ffffff; border:none; border-radius:6px; font-weight:700;
                     font-size:15px; padding:0 12px;}
    QPushButton#new:hover {background:#2276f5;}
    QFrame#bar {background:#1a1a1a; border:none; border-top:1px solid #262626;}
    QPushButton#sort, QPushButton#tool {background:transparent; border:none; color:#dddddd; font-weight:700;
                                        font-size:14px; padding:4px 10px; border-radius:6px;}
    QPushButton#sort:hover, QPushButton#tool:hover {background:#262626;}
    QPushButton#sort[active="true"] {color:#ffffff;}
    QPushButton#sort[active="false"] {color:#a8a8a8;}
    QScrollArea#cards {background:#1a1a1a; border:none; border-bottom-left-radius:15px;
                       border-bottom-right-radius:15px;}
    QScrollBar:vertical {background:transparent; width:10px; margin:4px 2px;}
    QScrollBar::handle:vertical {background:#3a3a3a; border-radius:3px; min-height:30px;}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {height:0;}
    """

    def __init__(self, win):
        super().__init__(win)
        self.win, self.cfg = win, win.cfg
        self.cards, self.imgs, self.pending = [], {}, set()
        self.only_fav = False
        self.tag_filter = []
        self.untagged_only = False
        self.dir = self.cfg.value("home/dir", os.path.join(os.path.expanduser("~"), "RefBoards"), type=str)
        self.dirs = self._load("home/dirs", [])
        if not isinstance(self.dirs, list):
            self.dirs = []
        # Migrate the old single-folder setting to the new multi-folder list.
        if not self.dirs:
            self.dirs = [self.dir]
        else:
            self.dirs = [str(d) for d in self.dirs if str(d).strip()]
            if self.dir and self.dir not in self.dirs:
                self.dirs.insert(0, self.dir)
        self.dir = self.dirs[0] if self.dirs else os.path.join(os.path.expanduser("~"), "RefBoards")
        self.thumb = max(90, min(300, self.cfg.value("home/thumb", 155, type=int)))
        self.sort = self.cfg.value("home/sort", "name", type=str)
        if self.sort not in {k for k, _ in self.SORTS}:
            self.sort = "name"
            self.cfg.setValue("home/sort", self.sort)
        self.asc = self.cfg.value("home/asc", True, type=bool)
        self.pins = set(self._load("home/pins", []))
        self.favs = set(self._load("home/favs", []))
        self.recent = dict(self._load("home/recent", {}))
        self.tags = dict(self._load("home/tags", {}))
        self.tag_colors = dict(self._load("home/tag_colors", {}))
        self.show_card_tags = self.cfg.value("home/show_tags", True, type=bool)
        self.home_theme = self.cfg.value("home/theme", "Dark", type=str)
        self.setMouseTracking(True)
        self.setStyleSheet(self.CSS)
        self.set_home_theme(self.home_theme)

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 0, 12, 12)
        root.setSpacing(0)
        self.top = HomeTop(win)
        root.addWidget(self.top)
        body = QHBoxLayout()
        body.setSpacing(14)
        root.addLayout(body, 1)

        # ---- sidebar
        col = QVBoxLayout()
        self.side = QFrame()
        self.side.setObjectName("side")
        self.side.setFixedWidth(212)
        sl = QVBoxLayout(self.side)
        sl.setContentsMargins(8, 8, 8, 8)
        sl.setSpacing(4)
        self.nav = []
        for i, (text, ic) in enumerate((("Projetos", make_icon(_d_folder)), ("Configurar", make_icon(_d_hand)))):
            b = QPushButton("  " + text)
            b.setObjectName("nav")
            b.setIcon(ic)
            b.setIconSize(QSize(22, 22))
            b.setCheckable(True)
            b.setAutoExclusive(True)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            b.clicked.connect(lambda _=False, k=i: self.show_page(k))
            sl.addWidget(b)
            self.nav.append(b)
        self.nav[0].setChecked(True)
        col.addWidget(self.side)
        col.addStretch(1)
        body.addLayout(col)
        self.side.hide()                                   # sidebar starts collapsed (chevron brings it back)

        # ---- main panel
        self.main = QFrame()
        self.main.setObjectName("main")
        body.addWidget(self.main, 1)
        ml = QVBoxLayout(self.main)
        ml.setContentsMargins(1, 1, 1, 1)
        ml.setSpacing(0)
        self.pages = QStackedWidget()
        self.pages.setStyleSheet("QStackedWidget{background:transparent;border:none;}")
        ml.addWidget(self.pages)

        # page 0: projects
        pg = QWidget()
        pl = QVBoxLayout(pg)
        pl.setContentsMargins(0, 0, 0, 0)
        pl.setSpacing(0)
        head = QWidget()
        head.setFixedHeight(106)
        hl = QHBoxLayout(head)
        hl.setContentsMargins(24, 16, 18, 0)
        hl.setSpacing(12)
        t = QLabel("Projetos")
        t.setObjectName("h1")
        hl.addWidget(t, 0, Qt.AlignmentFlag.AlignTop)
        hl.addStretch(1)
        self.search = QLineEdit()
        self.search.setObjectName("search")
        self.search.setPlaceholderText("Pesquisar")
        self.search.addAction(make_icon(_d_search, 20), QLineEdit.ActionPosition.LeadingPosition)
        self.search.setFixedSize(204, 30)
        self.search.textChanged.connect(lambda _: self.refresh())
        hl.addWidget(self.search, 0, Qt.AlignmentFlag.AlignTop)
        nb = QPushButton("+ Novo projeto")
        nb.setObjectName("new")
        nb.setFixedSize(138, 30)
        nb.setCursor(Qt.CursorShape.PointingHandCursor)
        nb.clicked.connect(self.new_project)
        hl.addWidget(nb, 0, Qt.AlignmentFlag.AlignTop)
        ob = QPushButton("Abrir")
        ob.setObjectName("new")
        ob.setFixedSize(82, 30)
        ob.setCursor(Qt.CursorShape.PointingHandCursor)
        ob.setStyleSheet("QPushButton#new {background:#292929; color:#eee; border:1px solid #414141;}"
                         "QPushButton#new:hover {background:#383838;}")
        ob.clicked.connect(win.open_dialog)
        hl.addWidget(ob, 0, Qt.AlignmentFlag.AlignTop)
        # The embedded/right-hand workspace shares project management with the
        # primary pane, so show the search/new/open controls only once.
        if getattr(win, "_embedded", False):
            self.search.hide()
            nb.hide()
            ob.hide()
        pl.addWidget(head)

        bar = QFrame()
        bar.setObjectName("bar")
        bar.setFixedHeight(48)
        bl = QHBoxLayout(bar)
        bl.setContentsMargins(14, 0, 14, 0)
        bl.setSpacing(6)
        self.chev = QPushButton("\u203a")                  # collapses / expands the sidebar
        self.chev.setObjectName("tool")
        self.chev.setStyleSheet("font-size:22px;")
        self.chev.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.chev.clicked.connect(self.toggle_side)
        bl.addWidget(self.chev)
        self.star = QPushButton()                          # show favourites only
        self.star.setObjectName("tool")
        self.star.setCheckable(True)
        self.star.setIcon(make_icon(_d_star(False), 20))
        self.star.setIconSize(QSize(20, 20))
        self.star.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.star.setToolTip("Mostrar s\u00f3 favoritos")
        self.star.toggled.connect(self.set_only_fav)
        bl.addWidget(self.star)
        self.tag_btn = QPushButton("Tags")
        self.tag_btn.setObjectName("tool")
        self.tag_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.tag_btn.clicked.connect(self.show_tag_filter)
        self.tag_btn.setToolTip("Filtrar por tags")
        bl.addWidget(self.tag_btn)
        self.clear_tags_btn = QPushButton("Limpar")
        self.clear_tags_btn.setObjectName("tool")
        self.clear_tags_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.clear_tags_btn.clicked.connect(self.clear_tag_filter)
        self.clear_tags_btn.setToolTip("Limpar filtro de tags")
        self.clear_tags_btn.hide()
        bl.addWidget(self.clear_tags_btn)
        self.sort_btns = {}
        for k, label in self.SORTS:
            b = QPushButton(label)
            b.setObjectName("sort")
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            b.clicked.connect(lambda _=False, key=k: self.set_sort(key))
            bl.addWidget(b)
            self.sort_btns[k] = b
        bl.addStretch(1)
        pl.addWidget(bar)

        self.area = CardScroll(self)
        self.area.setObjectName("cards")
        self.area.setWidgetResizable(False)
        self.area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.area.viewport().setAutoFillBackground(False)
        self.host = CardHost(self)
        self.area.setWidget(self.host)
        self.host.setAutoFillBackground(False)      # setWidget() turns it on; the card area has its own background
        self.empty = QLabel(self.host)
        self.empty.setObjectName("empty")
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        pl.addWidget(self.area, 1)
        self.pages.addWidget(pg)

        # page 1: settings
        cp = QWidget()
        cl = QVBoxLayout(cp)
        cl.setContentsMargins(28, 18, 28, 20)
        cl.setSpacing(8)
        h = QLabel("Configurar")
        h.setObjectName("h1")
        cl.addWidget(h)
        cl.addSpacing(14)
        a = QLabel("Pastas dos boards")
        a.setObjectName("h2")
        cl.addWidget(a)
        b = QLabel("Os arquivos .rboard destas pastas aparecem na tela inicial.")
        b.setObjectName("hint")
        cl.addWidget(b)

        self.dir_list = QListWidget()
        self.dir_list.setMinimumHeight(82)
        self.dir_list.setMaximumHeight(150)
        for d in self.dirs:
            self.dir_list.addItem(d)
        cl.addWidget(self.dir_list)

        row = QHBoxLayout()
        pick = QPushButton("Adicionar pasta...")
        pick.clicked.connect(self.pick_dir)
        row.addWidget(pick)
        rem = QPushButton("Remover selecionada")
        rem.clicked.connect(self.remove_dir)
        row.addWidget(rem)
        op = QPushButton("Abrir pasta")
        op.clicked.connect(self.open_dir)
        row.addWidget(op)
        row.addStretch(1)
        cl.addLayout(row)
        cl.addSpacing(18)
        a = QLabel("Tamanho das miniaturas")
        a.setObjectName("h2")
        cl.addWidget(a)
        b = QLabel("Tamb\u00e9m d\u00e1 para mudar com Ctrl + roda do mouse na tela de projetos.")
        b.setObjectName("hint")
        cl.addWidget(b)
        row = QHBoxLayout()
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(90, 300)
        self.slider.setValue(self.thumb)
        self.slider.valueChanged.connect(self.set_thumb)
        row.addWidget(self.slider, 1)
        self.size_lbl = QLabel(f"{self.thumb} px")
        self.size_lbl.setObjectName("hint")
        self.size_lbl.setFixedWidth(60)
        row.addWidget(self.size_lbl)
        cl.addLayout(row)
        cl.addSpacing(14)
        self.show_tags_check = QCheckBox("Mostrar tags nos cartões da tela inicial")
        self.show_tags_check.setChecked(self.show_card_tags)
        self.show_tags_check.toggled.connect(self.set_show_card_tags)
        cl.addWidget(self.show_tags_check)
        theme_row = QHBoxLayout(); theme_row.addWidget(QLabel("Tema da tela inicial"))
        self.theme_combo = QComboBox(); self.theme_combo.addItems(["Dark", "Charcoal", "Wine", "Blue"])
        self.theme_combo.setCurrentText(self.home_theme); self.theme_combo.currentTextChanged.connect(self.set_home_theme)
        theme_row.addWidget(self.theme_combo); theme_row.addStretch(1); cl.addLayout(theme_row)
        cl.addStretch(1)
        self.pages.addWidget(cp)

        win.bus.thumb.connect(self.on_thumb)
        self.update_sort_btns()
        self.refresh()

    def set_show_card_tags(self, on):
        self.show_card_tags = bool(on); self.cfg.setValue("home/show_tags", self.show_card_tags); self.relayout()

    def set_home_theme(self, name):
        themes = {"Dark": ("#171717", "#1a1a1a", "#2b2b2b"), "Charcoal": ("#20252b", "#252c33", "#39434d"),
                  "Wine": ("#321b1d", "#402426", "#633337"), "Blue": ("#142334", "#192c40", "#29445e")}
        side, main, active = themes.get(name, themes["Dark"])
        self.home_theme = name; self.cfg.setValue("home/theme", name)
        self.setStyleSheet(self.CSS + f"QFrame#side{{background:{side};}} QFrame#main{{background:{main};}} QPushButton#nav:checked{{background:{active};}}")

    # ---- persistence
    def _load(self, key, default):
        try:
            return json.loads(self.cfg.value(key, "", type=str))
        except Exception:
            return default

    def _save(self):
        self.cfg.setValue("home/pins", json.dumps(sorted(self.pins)))
        self.cfg.setValue("home/favs", json.dumps(sorted(self.favs)))
        self.cfg.setValue("home/recent", json.dumps(self.recent))
        self.cfg.setValue("home/tags", json.dumps(self.tags))
        self.cfg.setValue("home/tag_colors", json.dumps(self.tag_colors))

    def touch(self, path):
        self.recent[norm(path)] = time.time()
        self._save()

    # ---- frameless resize from the window edges
    def _edge(self, pos):
        w = self.win
        if not w.frameless or w.canvas_locked or w.isMaximized() or w.isFullScreen():
            return Qt.Edge(0)
        m, e = 8, Qt.Edge(0)
        if pos.x() < m:
            e |= Qt.Edge.LeftEdge
        if pos.x() >= self.width() - m:
            e |= Qt.Edge.RightEdge
        if pos.y() >= self.height() - m:
            e |= Qt.Edge.BottomEdge
        return e

    def mouseMoveEvent(self, e):
        edge = self._edge(e.position().toPoint())
        if edge:
            self.setCursor(View.EDGE_CURSORS.get(edge, Qt.CursorShape.ArrowCursor))
        else:
            self.unsetCursor()

    def mousePressEvent(self, e):
        edge = self._edge(e.position().toPoint())
        if edge and e.button() == Qt.MouseButton.LeftButton and self.win.windowHandle():
            self.win.windowHandle().startSystemResize(edge)

    def paintEvent(self, e):
        QPainter(self).fillRect(self.rect(), QColor("#121212"))

    # ---- navigation / controls
    def show_page(self, i):
        self.pages.setCurrentIndex(i)
        self.nav[i].setChecked(True)
        if i == 0:
            self.refresh()

    def toggle_side(self):
        vis = not self.side.isVisible()
        self.side.setVisible(vis)
        self.chev.setText("\u203a" if not vis else "\u2039")

    def set_only_fav(self, on):
        self.only_fav = on
        self.star.setIcon(make_icon(_d_star(on), 20))
        self.refresh()

    def set_sort(self, key):
        if key == self.sort:
            self.asc = not self.asc
        else:
            self.sort, self.asc = key, key == "name"       # names A-Z first, dates newest first
        self.cfg.setValue("home/sort", self.sort)
        self.cfg.setValue("home/asc", self.asc)
        self.update_sort_btns()
        self.refresh()

    def update_sort_btns(self):
        for k, label in self.SORTS:
            b = self.sort_btns[k]
            on = k == self.sort
            b.setText(label + ((" \u2191" if self.asc else " \u2193") if on else ""))
            b.setProperty("active", "true" if on else "false")
            b.style().unpolish(b)
            b.style().polish(b)

    def set_thumb(self, v):
        v = max(90, min(300, int(v)))
        if v == self.thumb:
            return
        self.thumb = v
        self.cfg.setValue("home/thumb", v)
        self.slider.blockSignals(True)
        self.slider.setValue(v)
        self.slider.blockSignals(False)
        self.size_lbl.setText(f"{v} px")
        for c in self.cards:
            c.reset_pm()
        self.relayout()

    def _save_dirs(self):
        self.dirs = [self.dir_list.item(i).text() for i in range(self.dir_list.count())]
        if not self.dirs:
            # Keep at least one valid default, matching the old behavior.
            self.dirs = [os.path.join(os.path.expanduser("~"), "RefBoards")]
            self.dir_list.addItem(self.dirs[0])
        self.dir = self.dirs[0]
        self.cfg.setValue("home/dirs", json.dumps(self.dirs))
        self.cfg.setValue("home/dir", self.dir)

    def pick_dir(self):
        start = self.dirs[-1] if self.dirs else self.dir
        d = QFileDialog.getExistingDirectory(self, "Adicionar pasta dos boards", start if os.path.isdir(start) else "")
        if d and d not in self.dirs:
            self.dir_list.addItem(d)
            self._save_dirs()
            self.imgs.clear()
            self.refresh()

    def remove_dir(self):
        item = self.dir_list.currentItem()
        if not item:
            return
        self.dir_list.takeItem(self.dir_list.row(item))
        self._save_dirs()
        self.imgs.clear()
        self.refresh()

    def open_dir(self):
        item = self.dir_list.currentItem()
        d = item.text() if item else (self.dirs[0] if self.dirs else self.dir)
        try:
            os.makedirs(d, exist_ok=True)
        except OSError:
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(d))

    # ---- boards
    def open(self, path):
        self.win.open_board(path)

    def new_project(self):
        # Start an untitled board in memory. The .rboard file is created only
        # when the user chooses Save / Save As.
        self.win.new_board()

    def toggle_pin(self, path):
        self.pins.symmetric_difference_update({norm(path)})
        self._save()
        self.refresh()

    def toggle_fav(self, path):
        self.favs.symmetric_difference_update({norm(path)})
        self._save()
        self.refresh()

    def card_menu(self, card, gpos):
        k, m = card.key, QMenu(self)
        for text, fn in (("Abrir", lambda: self.open(card.path)),
                         ("Adicionar/editar tags...", lambda: self.edit_tags(card.path)), (None, None),
                         ("Desafixar" if k in self.pins else "Fixar", lambda: self.toggle_pin(card.path)),
                         ("Remover dos favoritos" if k in self.favs else "Favoritar",
                          lambda: self.toggle_fav(card.path)), (None, None),
                         ("Mostrar na pasta", lambda: reveal(card.path))):
            if text is None:
                m.addSeparator()
                continue
            a = m.addAction(text)
            a.triggered.connect(lambda _=False, f=fn: f())
        m.exec(gpos)

    def edit_tags(self, path):
        key = norm(path)
        dlg = QDialog(self)
        dlg.setWindowTitle("Adicionar/editar tags")
        dlg.resize(420, 500)
        lay = QVBoxLayout(dlg)
        lay.addWidget(QLabel("Selecione as tags deste projeto e ajuste suas cores:"))
        newrow = QHBoxLayout()
        newtag = QLineEdit(); newtag.setPlaceholderText("Nova tag")
        add = QPushButton("Adicionar")
        newrow.addWidget(newtag, 1); newrow.addWidget(add)
        lay.addLayout(newrow)
        scroll = QScrollArea(); scroll.setWidgetResizable(True)
        body = QWidget(); vl = QVBoxLayout(body); vl.setAlignment(Qt.AlignmentFlag.AlignTop)
        scroll.setWidget(body); lay.addWidget(scroll, 1)
        checks = {}
        palette = ["#397f88", "#4779b8", "#8064ad", "#b45d83", "#bd7445", "#b39a3c", "#648b55", "#777777"]
        def rebuild():
            while vl.count():
                item = vl.takeAt(0)
                if item.widget(): item.widget().deleteLater()
            for tag in sorted({t for values in self.tags.values() for t in values} | set(self.tags.get(key, [])), key=str.lower):
                row = QHBoxLayout(); cb = QCheckBox(tag); cb.setChecked(tag in self.tags.get(key, []))
                color = QPushButton(" "); color.setFixedWidth(42)
                current = self.tag_colors.get(tag, palette[0])
                color.setStyleSheet(f"background:{current}; border:1px solid #555; border-radius:5px;")
                def cycle(_=False, t=tag, b=color):
                    old = self.tag_colors.get(t, palette[0]); nxt = palette[(palette.index(old) + 1) % len(palette)] if old in palette else palette[0]
                    self.tag_colors[t] = nxt; b.setStyleSheet(f"background:{nxt}; border:1px solid #555; border-radius:5px;")
                color.clicked.connect(cycle)
                row.addWidget(cb, 1); row.addWidget(color); wrap = QWidget(); wrap.setLayout(row); vl.addWidget(wrap)
                checks[tag] = cb
        def add_tag():
            t = newtag.text().strip()
            if t:
                self.tag_colors.setdefault(t, palette[len(self.tag_colors) % len(palette)])
                self.tags.setdefault(key, [])
                if t not in self.tags[key]: self.tags[key].append(t)
                newtag.clear(); rebuild()
        add.clicked.connect(add_tag); newtag.returnPressed.connect(add_tag)
        rebuild()
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(dlg.accept); bb.rejected.connect(dlg.reject); lay.addWidget(bb)
        if dlg.exec():
            self.tags[key] = sorted([t for t, cb in checks.items() if cb.isChecked()], key=str.lower)
            if not self.tags[key]: self.tags.pop(key, None)
            self._save(); self.refresh()

    def available_tags(self):
        return sorted({t for values in self.tags.values() for t in values}, key=str.lower)

    def update_tag_filter_ui(self):
        n = len(self.tag_filter)
        self.tag_btn.setText(f"Tags ({n})" if n else "Tags")
        self.clear_tags_btn.setVisible(bool(n) or self.untagged_only)
        if n or self.untagged_only:
            suffix = " · sem tags" if self.untagged_only else ""
            self.tag_btn.setText((f"Tags ({n})" if n else "Tags") + suffix)
            self.tag_btn.setStyleSheet("color:#ffffff; background:#2b2b2b; border-radius:6px;")
        else:
            self.tag_btn.setStyleSheet("")

    def show_tag_filter(self):
        tags = self.available_tags()
        dlg = QDialog(self)
        dlg.setWindowTitle("Filtrar por tags")
        dlg.setMinimumWidth(300)
        lay = QVBoxLayout(dlg)
        untagged = QCheckBox("Mostrar apenas projetos sem tags")
        untagged.setChecked(self.untagged_only)
        lay.addWidget(untagged)
        if not tags:
            lay.addWidget(QLabel("Nenhuma tag criada ainda."))
        else:
            lay.addWidget(QLabel("Selecione uma ou mais tags. Um projeto precisa conter todas as tags selecionadas."))
            lst = QListWidget()
            for tag in tags:
                item = lst.addItem(tag)
                it = lst.item(lst.count() - 1)
                it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                it.setCheckState(Qt.CheckState.Checked if tag in self.tag_filter else Qt.CheckState.Unchecked)
            lay.addWidget(lst, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        clear = buttons.addButton("Limpar filtros", QDialogButtonBox.ButtonRole.ResetRole)
        clear.clicked.connect(lambda: self.clear_tag_filter())
        clear.clicked.connect(dlg.reject)
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        lay.addWidget(buttons)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self.tag_filter = ([lst.item(i).text() for i in range(lst.count())
                               if lst.item(i).checkState() == Qt.CheckState.Checked] if tags else [])
            self.tag_filter.sort(key=str.lower)
            self.untagged_only = untagged.isChecked()
            self.update_tag_filter_ui()
            self.refresh()

    def toggle_tag_filter(self, tag, checked):
        if checked and tag not in self.tag_filter:
            self.tag_filter.append(tag)
        elif not checked and tag in self.tag_filter:
            self.tag_filter.remove(tag)
        self.tag_filter.sort(key=str.lower)
        self.update_tag_filter_ui()
        self.refresh()

    def clear_tag_filter(self):
        if not self.tag_filter and not self.untagged_only:
            return
        self.tag_filter.clear()
        self.untagged_only = False
        self.update_tag_filter_ui()
        self.refresh()

    def area_menu(self, gpos):
        m = QMenu(self)
        a = m.addAction("Novo projeto")
        a.triggered.connect(lambda _=False: self.new_project())
        a = m.addAction("Atualizar")
        a.triggered.connect(lambda _=False: (self.imgs.clear(), self.refresh()))
        a = m.addAction("Abrir pasta dos boards")
        a.triggered.connect(lambda _=False: self.open_dir())
        sm = m.addMenu("Tamanho das miniaturas")
        for text, v in self.SIZES:
            a = sm.addAction(f"{text} ({v} px)")
            a.setCheckable(True)
            a.setChecked(self.thumb == v)
            a.triggered.connect(lambda _=False, x=v: self.set_thumb(x))
        m.exec(gpos)

    # ---- thumbnails (the JPEG preview stored in front of each .rboard zip), loaded in the background
    @staticmethod
    def read_preview(path):
        with zipfile.ZipFile(path) as z:
            n = min((i.header_offset for i in z.infolist()), default=0)
        if n <= 0:
            return QImage()
        with open(path, "rb") as fh:
            return QImage.fromData(fh.read(n))

    def _load_thumb(self, path, mt):
        try:
            img = self.read_preview(path)
        except Exception:
            img = QImage()
        self.win.bus.thumb.emit(path, mt, img)

    def thumb_img(self, path):
        try:
            mt = os.stat(path).st_mtime
        except OSError:
            return None
        ent = self.imgs.get(path)
        if ent and ent[0] == mt:
            return ent[1]
        if (path, mt) not in self.pending:
            self.pending.add((path, mt))
            self.win.pool.submit(self._load_thumb, path, mt)
        return ent[1] if ent else None

    def on_thumb(self, path, mt, img):
        self.pending.discard((path, mt))
        self.imgs[path] = (mt, None if img.isNull() else img)
        for c in self.cards:
            if c.path == path:
                c.reset_pm()
                if getattr(self, "_hover_card", None) is c and getattr(self, "_hover_preview", None) is not None:
                    self._hover_preview.show_for(c)

    # ---- list
    def scan(self):
        paths = []
        seen = set()
        for d in self.dirs:
            try:
                entries = os.listdir(d)
            except OSError:
                continue
            for f in entries:
                if f.lower().endswith(".rboard"):
                    p = os.path.join(d, f)
                    k = norm(p)
                    if k not in seen:
                        seen.add(k)
                        paths.append(p)
        return paths

    def refresh(self):
        self.update_tag_filter_ui()
        q = self.search.text().strip().lower()
        paths = [p for p in self.scan() if q in os.path.splitext(os.path.basename(p))[0].lower()
                 or any(q in tag.lower() for tag in self.tags.get(norm(p), []))]
        if self.only_fav:
            paths = [p for p in paths if norm(p) in self.favs]
        if self.tag_filter:
            wanted = {t.lower() for t in self.tag_filter}
            paths = [p for p in paths if wanted.issubset({t.lower() for t in self.tags.get(norm(p), [])})]

        def stat(p, attr):
            try:
                return getattr(os.stat(p), attr)
            except OSError:
                return 0
        key = {"name": lambda p: nat(os.path.splitext(os.path.basename(p))[0]),
               "modified": lambda p: stat(p, "st_mtime"),
               "created": lambda p: stat(p, "st_ctime"),
               "recent": lambda p: self.recent.get(norm(p), 0)}[self.sort]
        paths.sort(key=key, reverse=not self.asc)
        paths.sort(key=lambda p: norm(p) not in self.pins)           # pinned boards always come first
        for c in self.cards:
            c.setParent(None)
            c.deleteLater()
        self.cards = [BoardCard(self, p) for p in paths]
        for c in self.cards:
            c.show()
        if self.cards:
            self.empty.hide()
        else:
            if not os.path.isdir(self.dir):
                self.empty.setText("A pasta dos boards ainda n\u00e3o existe.\nCrie um projeto ou escolha outra em Configurar.")
            elif q or self.only_fav or self.tag_filter or self.untagged_only:
                self.empty.setText("Nenhum resultado.")
            else:
                self.empty.setText("Nenhum projeto aqui ainda.\nClique em \u201cNovo projeto\u201d.")
            self.empty.show()
        self.relayout()

    def relayout(self):
        if not hasattr(self, "host"):
            return
        cw, ch, sp, mx, my = self.thumb + 22, self.thumb + (112 if self.show_card_tags else 86), 24, 18, 18
        vp = self.area.viewport()
        for _ in range(2):                                           # a scrollbar may appear and narrow the viewport
            vw = vp.width()
            cols = max(1, (vw - 2 * mx + sp) // (cw + sp))
            for i, c in enumerate(self.cards):
                c.setFixedSize(cw, ch)
                c.move(mx + (i % cols) * (cw + sp), my + (i // cols) * (ch + sp))
            rows = -(-len(self.cards) // cols)
            self.host.resize(vw, max(vp.height(), 2 * my + rows * (ch + sp) - sp))
            if vp.width() == vw:
                break
        self.empty.setGeometry(0, 50, self.host.width(), 80)
        for c in self.cards:
            c.update()


class LockIndicators(QWidget):
    """Small, translucent status indicators for canvas and window locks."""
    def __init__(self, win, parent):
        super().__init__(parent)
        self.win = win
        # Window HUD, not a scene item: intercept pointer events so dragging
        # on an icon cannot pan/move the board beneath it.
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, False)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.setCursor(Qt.CursorShape.ArrowCursor)
        self.setFixedSize(76, 34)
        if parent is not None:
            parent.installEventFilter(self)
        self.refresh()

    def eventFilter(self, obj, event):
        if obj is self.parentWidget() and event.type() in (
                QEvent.Type.Resize, QEvent.Type.Show, QEvent.Type.Move, QEvent.Type.WindowStateChange):
            self.move_to_corner()
        return super().eventFilter(obj, event)

    def refresh(self):
        self.move_to_corner()
        self.update()

    def move_to_corner(self):
        host = self.parentWidget()
        if host is None: return
        # Coordinates are in the main RefBoard window. Scene coordinates, scrollbars,
        # zoom, pan and item positions are deliberately irrelevant.
        pos = self.win.cfg.value("locks/position", "Top right", type=str)
        x = 12 if "left" in pos.lower() else max(4, host.width() - self.width() - 16)
        y = 12 if "top" in pos.lower() else max(4, host.height() - self.height() - 16)
        self.move(x, y)
        self.raise_()

    def mousePressEvent(self, e):
        e.accept()

    def mouseMoveEvent(self, e):
        e.accept()

    def mouseReleaseEvent(self, e):
        e.accept()

    def paintEvent(self, e):
        p = QPainter(self); p.setRenderHint(QPainter.RenderHint.Antialiasing)
        for idx, locked in enumerate((self.win.images_locked, self.win.canvas_locked)):
            x = 17 + idx * 37
            alpha = 255 if locked else 92
            col = QColor(245, 245, 245, alpha)
            p.setPen(QPen(col, 2)); p.setBrush(Qt.BrushStyle.NoBrush)
            if idx == 0:  # padlock = canvas/images lock
                p.drawArc(QRectF(x-6, 3, 12, 13), 0*16, 180*16)
                p.drawRoundedRect(QRectF(x-8, 11, 16, 13), 2, 2)
                p.drawPoint(QPointF(x, 17))
            else:          # monitor = window-size lock
                p.drawRoundedRect(QRectF(x-10, 5, 20, 14), 2, 2)
                p.drawLine(QPointF(x, 19), QPointF(x, 24))
                p.drawLine(QPointF(x-6, 24), QPointF(x+6, 24))
        p.end()


# ---------------------------------------------------------------- main window
class Bus(QObject):
    loaded = Signal(object, str, QImage)
    imported = Signal(dict)
    thumb = Signal(str, float, QImage)


class MainWindow(QMainWindow):
    GAP = 10          # space kept between images by Distribute
    ALIGN_GAP = 0     # space between images when aligning to an edge

    def __init__(self, embedded=False):
        super().__init__()
        self._embedded = embedded
        self.cfg = QSettings("RefBoard", "RefBoard")
        # Keep the lock HUD's default at the upper-right; position remains configurable.
        if self.cfg.value("locks/position", "Top right", type=str) == "Top left":
            self.cfg.setValue("locks/position", "Top right")
        self.magnet = self.cfg.value("magnet", True, type=bool)
        self.min_size = self.cfg.value("min_size", 0, type=int)
        self.max_size = self.cfg.value("max_size", 500, type=int)
        self.image_sampling = self.cfg.value("image_sampling", "Auto (best quality)", type=str)
        self.norm_first = self.cfg.value("norm_first", True, type=bool)
        self.bg_color = QColor(self.cfg.value("bg_color", "#2b2b2b", type=str))
        self.area_color = QColor(self.cfg.value("area_color", "#000000", type=str))
        self.show_area = self.cfg.value("show_area", False, type=bool)
        self.show_bounds = self.cfg.value("show_bounds", True, type=bool)
        self.pack_gap = self.cfg.value("pack_gap", 2, type=int)
        self.frameless = self.cfg.value("frameless", True, type=bool)
        self.bounds, self.drawing_bounds, self._area = None, False, None
        self.images_locked = self.cfg.value("locks/canvas_locked", True, type=bool)
        self.canvas_locked = self.cfg.value("locks/window_locked", False, type=bool)
        if self.frameless and not self._embedded:
            self.setWindowFlag(Qt.WindowType.FramelessWindowHint, True)
        self.scene = QGraphicsScene(self)
        self.scene.setItemIndexMethod(QGraphicsScene.ItemIndexMethod.NoIndex)  # linear index is faster for huge, frequently-changing boards
        self.scene.setSceneRect(-5e6, -5e6, 1e7, 1e7)
        self.view = View(self.scene, self)
        # HUD is a direct child of the RefBoard window (not the graphics viewport
        # or scene), so scrolling/panning/zooming the board cannot move the icons.
        self.lock_indicators = LockIndicators(self, self)
        self.lock_indicators.show()
        self.view.setDragMode(QGraphicsView.DragMode.NoDrag)  # projects start locked
        self.titlebar = TitleBar(self)
        self.hover_timer = QTimer(self)
        self.hover_timer.timeout.connect(self._hover_tick)
        if not self._embedded:
            self.hover_timer.start(60)
        self.scene.changed.connect(lambda _: self._on_scene_changed())
        self.store, self.bus = Store(), Bus()
        # More parallel decoding workers improves throughput for large image batches.
        # Cap at 8 to avoid excessive memory use with very large images.
        self.import_limit = min(8, max(4, os.cpu_count() or 4))
        self.pool = ThreadPoolExecutor(max_workers=self.import_limit)
        self.import_queue, self.import_active = deque(), 0
        self.lru, self.dlg = OrderedDict(), None
        self._z_counter = 0
        self.undo_stack, self.redo_stack = [], []
        self.path, self.dirty, self.seq, self.last_dir = None, False, 0, None
        self.pend, self.batch, self.failed, self.pur_note = 0, [], [], ""
        self.import_total = 0
        self.import_done = 0
        self.pack_import_options = None
        self.sel_order, self.ctx_pos, self.drop_pos = [], None, None
        self.bus.loaded.connect(self.on_loaded)
        self.bus.imported.connect(self.on_imported)
        self.scene.selectionChanged.connect(self._sel_changed)
        self.toast_lbl = QLabel(self.view.viewport())
        self.toast_lbl.setStyleSheet("background:#1e1e1e; color:#ddd; border-radius:8px; padding:8px 16px;")
        self.toast_lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.toast_lbl.hide()
        self.toast_timer = QTimer(self)
        self.toast_timer.setSingleShot(True)
        self.toast_timer.timeout.connect(self.toast_lbl.hide)
        self.resize(1200, 800)
        self._splitter = None
        self._split_transition = False
        self._split_peer = None
        self._split_peer_container = None
        self._split_restore_sizes = None
        self._split_maximized = False
        self.home = HomeScreen(self)
        self.stack = QStackedWidget()
        self.stack.addWidget(self.home)               # 0: startup home screen
        self.stack.addWidget(self.view)               # 1: current board
        self.stack.currentChanged.connect(self._sync_lock_hud_visibility)
        self.setCentralWidget(self.stack)
        self._sync_lock_hud_visibility(self.stack.currentIndex())
        self._menus()
        self.set_home_mode(True)
        self.lock_indicators.hide()
        self._title()

    # ---- the only menu: right-click anywhere (no menu bar, no status bar)
    def _menus(self):
        self.reg = {}                                   # id -> (text, QAction, default shortcuts): the Shortcuts tab

        def act(menu, text, fn, key=None, checked=None):
            a = QAction(text, self)
            if checked is None:
                a.triggered.connect(lambda _=False: fn())
            else:
                a.setCheckable(True)
                a.setChecked(checked)
                a.toggled.connect(fn)
            defs = [] if not key else ([key] if isinstance(key, str) else list(key))
            a.setShortcuts([QKeySequence(k) for k in defs])
            self.addAction(a)                       # keeps the shortcut alive while the menu is closed
            menu.addAction(a)
            title = menu.title().replace("&", "")
            self.reg[f"{title}/{text}" if title else text] = (text, a, defs)
            return a
        c = self.ctx = QMenu(self)
        act(c, "Back to home screen", self.go_home, "Ctrl+H")
        c.addSeparator()
        act(c, "Settings", self.settings_dialog, "Ctrl+U")
        c.addSeparator()
        act(c, "Undo", self.undo, "Ctrl+Z")
        act(c, "Redo", self.redo, ["Ctrl+Shift+Z", "Ctrl+Y"])
        c.addSeparator()
        act(c, "Copy selected item", self.copy_selection, "Ctrl+C")
        act(c, "Paste", self.paste, "Ctrl+V")
        c.addSeparator()
        wm = c.addMenu("Window")
        self.act_split = act(wm, "Split screen", self.toggle_split_screen, "Ctrl+Shift+2")
        act(wm, "Fullscreen active pane", self.toggle_split_pane_fullscreen, "Ctrl+F")
        act(wm, "Fullscreen window", self.toggle_fullscreen, "Ctrl+Shift+F")
        act(wm, "Always on top", self.set_on_top, checked=False)
        self.act_frameless = act(wm, "Title bar only on hover", self.set_frameless, checked=self.frameless)
        self.act_lock_canvas = act(wm, "Lock canvas (window size)", self.set_canvas_locked, "Ctrl+W", checked=False)
        cv = c.addMenu("Canvas")
        act(cv, "Fit all", self.fit, "F")
        self.act_area = act(cv, "Show utilized area", self.set_show_area, checked=self.show_area)
        act(cv, "Canvas colors...", lambda: self.settings_dialog("Canvas"))
        act(cv, "Zoom 100%", self.zoom_100, "Ctrl+0")
        vm = c.addMenu("Videos")
        act(vm, "Play / pause selected video", self.toggle_selected_video, "Space")
        act(vm, "Play all videos", lambda: self.set_all_videos_playing(True), "Ctrl+Alt+V")
        act(vm, "Pause all videos", lambda: self.set_all_videos_playing(False), "Ctrl+Alt+Shift+V")
        vm.addSeparator()
        act(vm, "Reset time of all videos", self.restart_all_videos, "Ctrl+Alt+0")
        im = c.addMenu("Images")
        act(im, "Select all", self.select_all, "Ctrl+A")
        act(im, "Rotate clockwise 90°", lambda: self.rotate_selected(90), "Ctrl+]")
        act(im, "Rotate counterclockwise 90°", lambda: self.rotate_selected(-90), "Ctrl+[")
        act(im, "Export selection...", self.export_selection)
        act(im, "Optimize media...", self.optimize_media)
        self.act_lock_images = act(im, "Lock images (no selecting)", self.set_images_locked, "Ctrl+R", checked=self.images_locked)
        arr, ali, nor = im.addMenu("Arrange"), im.addMenu("Align"), im.addMenu("Normalize")
        for text, mode, key in (("Optimal", "optimal", "Ctrl+P"), ("By name", "name", "Ctrl+Alt+N"),
                                ("By path", "path", "Ctrl+Alt+D"), ("By order", "order", "Ctrl+Alt+O"),
                                ("By addition", "addition", "Ctrl+Alt+A"), ("Randomly", "random", "Ctrl+Alt+R")):
            act(arr, text, lambda m=mode: self.arrange_cmd(m), key)
        for text, mode, key in (("Left", "left", "Ctrl+Left"), ("Right", "right", "Ctrl+Right"),
                                ("Top", "top", "Ctrl+Up"), ("Bottom", "bottom", "Ctrl+Down"),
                                ("Stack", "stack", "Ctrl+Alt+S"),
                                ("Distribute horizontal", "disth", "Ctrl+Alt+Shift+Up"),
                                ("Distribute vertical", "distv", "Ctrl+Alt+Shift+Down")):
            act(ali, text, lambda m=mode: self.align(m), key)
        grp = QActionGroup(self)
        grp.setExclusive(True)
        for text, first in (("From first", True), ("Average", False)):
            a = QAction(text, self)
            a.setCheckable(True)
            a.setChecked(self.norm_first == first)
            a.triggered.connect(lambda _=False, f=first: self.set_norm_first(f))
            grp.addAction(a)
            nor.addAction(a)
        nor.addSeparator()
        for text, mode, key in (("Height", "height", "Ctrl+Alt+Left"), ("Width", "width", "Ctrl+Alt+Right"),
                                ("Size", "size", "Ctrl+Alt+Up"), ("Area", "area", None),
                                ("Scale", "scale", "Ctrl+Alt+Down")):
            act(nor, text, lambda m=mode: self.normalize(m), key)
        im.addSeparator()
        act(im, "Find duplicates", self.find_dups, "Ctrl+D")
        act(im, "Merge selected images into one", self.merge_selected, "Ctrl+Shift+M")
        act(im, "Compare with a folder...", self.compare_folder)
        im.addSeparator()
        act(im, "Apply size limits", lambda: self.clamp_limits())
        act(im, "Reset crop", self.reset_crop)
        bm = c.addMenu("Boundary")
        act(bm, "Draw boundary...", self.start_draw_bounds)
        act(bm, "Use selection as boundary", self.bounds_from_selection)
        act(bm, "Clear boundary (automatic size)", self.clear_bounds)
        self.act_show_bounds = act(bm, "Show boundary", self.set_show_bounds, checked=self.show_bounds)
        bm.addSeparator()
        act(bm, "Save current boundary...", self.save_boundary)
        self.m_saved, self.m_del = bm.addMenu("Use saved boundary"), bm.addMenu("Delete saved boundary")
        self.m_saved.aboutToShow.connect(lambda: self._fill_saved(self.m_saved, self.apply_saved))
        self.m_del.aboutToShow.connect(lambda: self._fill_saved(self.m_del, self.delete_saved))
        c.addSeparator()
        sv = c.addMenu("Save")
        act(sv, "Save", self.save, "Ctrl+S")
        act(sv, "Save as...", lambda: self.save(True), "Ctrl+Shift+S")
        act(sv, "Create optimized copy...", self.optimize_board_copy)
        op = c.addMenu("Open")
        act(op, "Open board...", self.open_dialog, "Ctrl+O")
        act(op, "Add images...", self.add_dialog, "Ctrl+I")
        act(op, "Import folders as packs...", self.import_folders_dialog)
        act(op, "Import PureRef (.pur)...", self.import_pur_dialog)
        act(c, "New board", self.new_board, ["Ctrl+K", "Ctrl+N"])
        c.addSeparator()
        act(c, "Close", self.close, "Ctrl+Q")
        pan = QAction("Pan (hold + drag)", self)           # listed in Settings > Shortcuts, handled by the view
        pan.setShortcuts([QKeySequence("Backspace")])
        self.addAction(pan)
        self.reg["Pan (hold + drag)"] = ("Pan (hold + drag)", pan, ["Backspace"])
        for aid, (text, a, defs) in self.reg.items():   # user-edited shortcuts
            v = self.cfg.value("shortcuts/" + aid.replace("/", "|"), None)
            if v is not None:
                try:
                    a.setShortcuts([QKeySequence(s) for s in json.loads(v)])
                except Exception:
                    pass

    def set_shortcut(self, aid, keys):
        text, a, defs = self.reg[aid]
        a.setShortcuts([QKeySequence(k) for k in keys])
        key = "shortcuts/" + aid.replace("/", "|")
        if list(keys) == list(defs):
            self.cfg.remove(key)
        else:
            self.cfg.setValue(key, json.dumps(list(keys)))

    # ---- locks
    def set_canvas_locked(self, on):
        self.canvas_locked = bool(on)
        self.cfg.setValue("locks/window_locked", self.canvas_locked)
        self.lock_indicators.refresh()
        if on:
            self.setFixedSize(self.size())
            self.toast("Window locked     CTRL+W", 1800)
        else:
            self.setMinimumSize(0, 0)
            self.setMaximumSize(16777215, 16777215)
            self.toast("Window unlocked     CTRL+W", 1800)

    def set_images_locked(self, on, _sync_peer=True):
        # Canvas lock is an application-wide preference, not a per-board property.
        on = bool(on)
        self.images_locked = on
        self.cfg.setValue("locks/canvas_locked", on)
        self.lock_indicators.refresh()
        self.scene.clearSelection()
        for i in self.items():
            i.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable, not on or isinstance(i, VideoItem))
        self.view.setDragMode(QGraphicsView.DragMode.NoDrag if on else QGraphicsView.DragMode.RubberBandDrag)
        self.view._mv = None
        if hasattr(self, "act_lock_images"):
            self.act_lock_images.blockSignals(True)
            self.act_lock_images.setChecked(on)
            self.act_lock_images.blockSignals(False)
        peer = getattr(self, "_split_peer", None)
        if _sync_peer and peer is not None:
            peer.set_images_locked(on, _sync_peer=False)
        self.toast("Canvas locked     CTRL+R" if on else "Canvas unlocked     CTRL+R", 1800)

    def set_norm_first(self, first):
        self.norm_first = first
        self.cfg.setValue("norm_first", first)

    def toggle_fullscreen(self):
        # Fullscreen is an explicit window command; the window-size lock should
        # not disable a user-requested fullscreen transition.
        self.showNormal() if self.isFullScreen() else self.showFullScreen()

    def set_on_top(self, on):
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, on)
        self.show()

    def set_frameless(self, on):
        self.frameless = on
        self.cfg.setValue("frameless", on)
        self.titlebar.hide()
        self.setWindowFlag(Qt.WindowType.FramelessWindowHint, on)
        self.show()
        self.home.top.sync()

    def _hover_tick(self):
        """Show the title bar while the mouse is at the very top of the native window."""
        # Embedded split panes are child workspaces, not native windows. Polling
        # the desktop cursor against their unshown QMainWindow geometry can
        # spuriously show titlebars during taskbar/window transitions.
        if self._embedded:
            return
        tb = self.titlebar
        if not self.frameless or self.stack.currentIndex() == 0:     # the home screen has its own buttons
            tb.hide()
            return
        p = self.mapFromGlobal(QCursor.pos())
        inside = 0 <= p.x() < self.width() and 0 <= p.y() < (TitleBar.H + 4 if tb.isVisible() else 8)
        busy = QApplication.mouseButtons() != Qt.MouseButton.NoButton and not tb.isVisible()
        want = inside and not busy and QApplication.activeModalWidget() is None
        if want and not tb.isVisible():
            tb.setGeometry(0, 0, self.width(), TitleBar.H)
            tb.show()
            tb.raise_()
        elif not want and tb.isVisible() and QApplication.activePopupWidget() is None:
            tb.hide()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.titlebar.setGeometry(0, 0, self.width(), TitleBar.H)
        self.lock_indicators.refresh()

    # ---- utilized area / boundary
    def area_rect(self):
        """PureRef-style canvas: bounding box of all images (plus the arrange boundary, if set)."""
        if self._area is None:
            r = QRectF()
            for i in self.items():
                r = r.united(i.sceneBoundingRect())
            if self.bounds is not None:
                r = r.united(self.bounds)
            self._area = r
        return None if self._area.isEmpty() else self._area

    def _on_scene_changed(self):
        old, self._area = self._area, None
        if self.show_area and old != self.area_rect():
            self.view.viewport().update()

    def set_show_area(self, on):
        self.show_area = on
        self.cfg.setValue("show_area", on)
        self.view.viewport().update()

    def set_show_bounds(self, on):
        self.show_bounds = on
        self.cfg.setValue("show_bounds", on)
        self.view.viewport().update()

    def _set_bounds(self, r):
        self.bounds = r
        self._area = None
        self.dirty = True
        self.view.viewport().update()

    def start_draw_bounds(self):
        self.drawing_bounds = True
        self.view.viewport().setCursor(Qt.CursorShape.CrossCursor)
        self.toast("Drag a rectangle on the canvas to set the arrange boundary  (Esc cancels)", 4000)

    def end_draw_bounds(self, r):
        self.drawing_bounds = False
        self.view.viewport().unsetCursor()
        if r is not None and r.width() > 20 and r.height() > 20:
            self.act_show_bounds.setChecked(True)
            self._set_bounds(r)
            self.status(f"boundary set ({r.width():.0f} x {r.height():.0f}) - Arrange now packs inside it")
        else:
            self.view.viewport().update()

    def bounds_from_selection(self):
        g = [i for i in self.scene.selectedItems() if isinstance(i, ImgItem)]
        if not g:
            self.status("select some images first")
            return
        self.act_show_bounds.setChecked(True)
        self._set_bounds(View.group_rect(g))
        self.status("boundary = selection")

    def clear_bounds(self):
        if self.bounds is not None:
            self._set_bounds(None)
            self.status("boundary cleared - Arrange picks its own size")

    def zoom_100(self):
        self.view.resetTransform()

    def settings_dialog(self, tab=None):
        SettingsDialog(self, tab).exec()

    # ---- boundaries saved for use in any board (kept in the app settings, not in the .rboard)
    def saved_bounds(self):
        try:
            return [b for b in json.loads(self.cfg.value("boundaries", "[]", type=str)) if "name" in b]
        except Exception:
            return []

    def save_boundary(self):
        if self.bounds is None:
            self.status("no boundary to save - draw one first")
            return
        r = self.bounds
        name, ok = QInputDialog.getText(self, "Save boundary", "Name:", text=f"{r.width():.0f}x{r.height():.0f}")
        name = name.strip()
        if not ok or not name:
            return
        lst = self.saved_bounds()
        if any(b["name"] == name for b in lst):
            if QMessageBox.question(self, "RefBoard", f'Replace the saved boundary "{name}"?') != \
                    QMessageBox.StandardButton.Yes:
                return
            lst = [b for b in lst if b["name"] != name]
        lst.append(dict(name=name, x=r.x(), y=r.y(), w=r.width(), h=r.height()))
        self.cfg.setValue("boundaries", json.dumps(lst))
        self.status(f'boundary saved as "{name}"')

    def _fill_saved(self, menu, fn):
        menu.clear()
        lst = self.saved_bounds()
        if not lst:
            menu.addAction("(none saved)").setEnabled(False)
        for b in lst:
            a = menu.addAction(f"{b['name']}   ({b['w']:.0f} x {b['h']:.0f})")
            a.triggered.connect(lambda _=False, n=b["name"]: fn(n))

    def apply_saved(self, name):
        for b in self.saved_bounds():
            if b["name"] == name:
                r = QRectF(b["x"], b["y"], b["w"], b["h"])
                self.act_show_bounds.setChecked(True)
                self._set_bounds(r)
                vr = self.view.mapToScene(self.view.viewport().rect()).boundingRect()
                if not vr.intersects(r):
                    self.view.fitInView(r.adjusted(-60, -60, 60, 60), Qt.AspectRatioMode.KeepAspectRatio)
                self.status(f'boundary "{name}" applied')
                return

    def delete_saved(self, name):
        if QMessageBox.question(self, "RefBoard", f'Delete the saved boundary "{name}"?') != \
                QMessageBox.StandardButton.Yes:
            return
        self.cfg.setValue("boundaries", json.dumps([b for b in self.saved_bounds() if b["name"] != name]))
        self.status(f'boundary "{name}" deleted')

    def _title(self):
        t = (f"RefBoard - {os.path.basename(self.path) if self.path else 'untitled'}"
             f"{' *' if self.dirty else ''}  ({len(self.items())} images)")
        if getattr(self, "stack", None) is not None and self.stack.currentIndex() == 0:
            t = "RefBoard"
        self.setWindowTitle(t)
        if hasattr(self, "titlebar"):
            self.titlebar.lbl.setText(t)

    def toast(self, msg, ms=2200):
        t, vp = self.toast_lbl, self.view.viewport()
        t.setText(msg)
        t.adjustSize()
        t.move((vp.width() - t.width()) // 2, vp.height() - t.height() - 24)
        t.show()
        t.raise_()
        self.toast_timer.start(ms)

    def status(self, msg=""):
        self._title()
        if msg:
            self.toast(msg)

    def _sel_changed(self):
        try:
            cur = [i for i in self.scene.selectedItems() if isinstance(i, ImgItem)]
            cur_set = set(cur)
            old_order = self.sel_order
            old_set = set(old_order)
            new = sorted((i for i in cur if i not in old_set), key=lambda i: i.zValue())
            self.sel_order = [i for i in old_order if i in cur_set] + new
            if new:                                               # calculate the z base once, not once per item
                z = max((i.zValue() for i in self.items()), default=0) + 1
                for i in new:
                    i.setZValue(z)
                    z += 1
            selected_videos = {i for i in cur if isinstance(i, VideoItem)}
            for video in self.video_items():
                video.prepareGeometryChange()
                if video not in selected_videos:
                    video.manual_play = False
                    video.set_playing(False)
                elif video.playing and not video.manual_play:
                    video.timer.setInterval(video.playback_interval(False))
                video.update()
            self.view.viewport().update()
        except RuntimeError:        # scene is being cleared
            self.sel_order = []

    def select_all(self):
        """Select every board item in one scene operation (avoids thousands of UI events)."""
        path = QPainterPath()
        bounds = self.scene.itemsBoundingRect()
        if bounds.isEmpty():
            return
        path.addRect(bounds.adjusted(-1, -1, 1, 1))
        self.scene.setSelectionArea(path, Qt.ItemSelectionMode.IntersectsItemShape)
        self.toast(f"selected {len(self.scene.selectedItems())} item(s)")

    def video_items(self):
        return [i for i in self.scene.items() if isinstance(i, VideoItem)]

    def toggle_selected_video(self):
        """Play/pause the selected video(s); if none is selected, the video under the mouse."""
        vids = [i for i in self.scene.selectedItems() if isinstance(i, VideoItem)] \
            or [v for v in self.video_items() if v.hovered]
        if not vids:
            return
        play = not any(v.playing for v in vids)
        for v in vids:
            v.set_manual_play(play)

    def set_all_videos_playing(self, playing):
        videos = self.video_items()
        for video in videos:
            video.set_playing(playing)
        self.toast(("Playing" if playing else "Paused") + f" {len(videos)} video(s)")

    def restart_all_videos(self):
        videos = self.video_items()
        for video in videos:
            was_playing = video.playing
            video.seek(0)
            video.set_playing(was_playing)
        self.toast(f"Reset {len(videos)} video(s) to the beginning")

    def items(self):
        return [i for i in self.scene.items() if isinstance(i, ImgItem)]

    def merge_selected(self):
        selected = [i for i in self.scene.selectedItems() if isinstance(i, ImgItem)]
        if len(selected) < 2:
            self.toast("Select at least two images to stitch")
            return
        bounds = QRectF()
        for item in selected:
            bounds = bounds.united(item.sceneBoundingRect())
        if bounds.isEmpty():
            self.toast("The selected images have no drawable area")
            return
        # Stitch at native scene resolution when practical; otherwise downsample the
        # combined canvas proportionally instead of rejecting large selections.
        max_pixels, max_side = 48_000_000, 16000
        scale = min(1.0, math.sqrt(max_pixels / max(1.0, bounds.width() * bounds.height())),
                    max_side / max(1.0, bounds.width()), max_side / max(1.0, bounds.height()))
        out_w = max(1, int(math.ceil(bounds.width() * scale)))
        out_h = max(1, int(math.ceil(bounds.height() * scale)))
        image = QImage(out_w, out_h, QImage.Format.Format_ARGB32_Premultiplied)
        if image.isNull():
            self.toast("Not enough memory to stitch this selection")
            return
        image.fill(Qt.GlobalColor.transparent)
        painter = QPainter(image)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        self.scene.render(painter, QRectF(0, 0, out_w, out_h), bounds)
        painter.end()
        buf = QBuffer()
        buf.open(QIODevice.OpenModeFlag.WriteOnly)
        image.save(buf, "PNG")
        data = bytes(buf.data())
        # Remove the source items only after the merged image has been captured.
        self.remove_items(selected)
        self.add_inputs([("merged.png", data)])
        note = " (downsampled to fit memory)" if scale < .999 else ""
        self.toast(f"Stitched {len(selected)} images{note}")

    def targets(self, selected_only=False):
        """Selected images in the order they were selected; everything (in order added) if nothing is selected."""
        cur = {i for i in self.scene.selectedItems() if isinstance(i, ImgItem)}
        if cur or selected_only:
            return [i for i in self.sel_order if i in cur] + \
                sorted([i for i in cur if i not in self.sel_order], key=lambda i: i.zValue())
        return sorted(self.items(), key=lambda i: i.m.get("n", i.zValue()))

    # ---- items / loading
    def add_item(self, m):
        it = VideoItem(self, m) if m.get("kind") == "video" else ImgItem(self, m)
        self.scene.addItem(it)
        return it

    def next_z(self):
        # Monotonic z counter avoids rescanning the entire scene for each import.
        self._z_counter = getattr(self, "_z_counter", 0) + 1
        return self._z_counter

    def request_sample(self, it, key, target_w, target_h, sampling):
        if it.sample_req and it.sample_key == key:
            return
        it.sample_req = True
        it.sample_key = key
        self.pool.submit(self._work_sample, it, key, target_w, target_h, sampling)

    def _work_sample(self, it, key, target_w, target_h, sampling):
        try:
            m = it.m
            im = Image.open(io.BytesIO(self.store.read("img", m["hash"], m["ext"])))
            if max(im.size) > FULL_MAX:
                im.draft("RGB", (FULL_MAX, FULL_MAX))
            im.load()
            im = im.convert("RGBA")
            x0, y0, x1, y1 = it.crop
            left = max(0, min(im.width - 1, int(round(x0 * im.width))))
            top = max(0, min(im.height - 1, int(round(y0 * im.height))))
            right = max(left + 1, min(im.width, int(round(x1 * im.width))))
            bottom = max(top + 1, min(im.height, int(round(y1 * im.height))))
            im = im.crop((left, top, right, bottom))
            filters = {
                "Auto (best quality)": Image.Resampling.LANCZOS,
                "Area average (box)": Image.Resampling.BOX,
                "Bicubic": Image.Resampling.BICUBIC,
                "Lanczos": Image.Resampling.LANCZOS,
                "Bilinear": Image.Resampling.BILINEAR,
                "Nearest neighbor": Image.Resampling.NEAREST,
            }
            filt = filters.get(sampling, Image.Resampling.LANCZOS)
            # Premultiply alpha so transparent edges do not bleed dark halos, and
            # let Pillow box-reduce first (reducing_gap) for speed on huge sources.
            im = im.convert("RGBa").resize((max(1, int(target_w)), max(1, int(target_h))), filt,
                                           reducing_gap=3.0).convert("RGBA")
            self.bus.loaded.emit(it, "sample:" + repr(key), qimg(im))
        except Exception:
            self.bus.loaded.emit(it, "sample_error:" + repr(key), QImage())

    def request(self, it, kind):
        if kind == "th":
            if it.th_req:
                return
            it.th_req = True
        else:
            if it.full_req:
                return
            it.full_req = True
        self.pool.submit(self._work, it, kind)

    def _work(self, it, kind):
        try:
            m = it.m
            im = Image.open(io.BytesIO(self.store.read("th" if kind == "th" else "img", m["hash"], m["ext"])))
            if kind == "full" and max(im.size) > FULL_MAX:
                im.draft("RGB", (FULL_MAX, FULL_MAX))
                im.thumbnail((FULL_MAX, FULL_MAX))
            im.load()
            self.bus.loaded.emit(it, kind, qimg(im))
        except Exception:
            self.bus.loaded.emit(it, kind, QImage())

    def on_loaded(self, it, kind, img):
        try:
            if it.scene() is None:
                return
        except RuntimeError:        # item was deleted (board cleared) while loading
            return
        if kind.startswith("sample:"):
            try:
                key = eval(kind[7:], {"__builtins__": {}}, {})
            except Exception:
                key = None
            it.sample_req = False
            if key is not None and key == it.sample_key and not img.isNull():
                it.sample_pm = QPixmap.fromImage(img)
            it.update()
            return
        if kind.startswith("sample_error:"):
            it.sample_req = False
            it.update()
            return
        if img.isNull():
            if kind == "th":
                it.th = QPixmap(64, 64)
                it.th.fill(QColor("#733"))
            it.update()
            return
        pm = QPixmap.fromImage(img)
        if kind == "th":
            it.th = pm
        else:
            it.full = pm
            self.lru[it] = 1
            self.lru.move_to_end(it)
            while len(self.lru) > 40:
                old, _ = self.lru.popitem(last=False)
                old.full, old.full_req = None, False
        it.update()

    def thumb_pm(self, it):
        if it.th is None:
            try:
                it.th = QPixmap.fromImage(qimg(Image.open(io.BytesIO(self.store.read("th", it.m["hash"], it.m["ext"])))))
            except Exception:
                it.th = QPixmap(64, 64)
        return it.th

    def serialize(self, it):
        m = dict(it.m)
        m.update(x=it.pos().x(), y=it.pos().y(), s=it.scale(), r=it.rotation(), z=it.zValue(), crop=list(it.crop))
        return m

    # ---- undo / redo
    def push_xf(self, items):
        self.undo_stack.append(("xf", [(i, i.pos(), i.scale(), i.rotation(), list(i.crop)) for i in items]))
        del self.undo_stack[:-50]
        self.redo_stack.clear()

    def remove_items(self, items):
        items = [i for i in items if i.scene() is not None]
        if not items:
            return
        self.undo_stack.append(("del", [self.serialize(i) for i in items]))
        self.redo_stack.clear()
        for i in items:
            if isinstance(i, VideoItem): i.close_media()
            self.scene.removeItem(i)
            self.lru.pop(i, None)
        self.dirty = True
        self.status(f"removed {len(items)} (Ctrl+Z to undo)")

    def undo(self):
        self._step(self.undo_stack, self.redo_stack, "undone")

    def redo(self):
        self._step(self.redo_stack, self.undo_stack, "redone")

    def _step(self, src, dst, msg):
        if not src:
            return
        kind, data = src.pop()
        if kind == "del":                           # bring removed images back
            dst.append(("add", [self.add_item(m) for m in data]))
        elif kind == "add":                         # take images away again
            its = [i for i in data if i.scene() is not None]
            dst.append(("del", [self.serialize(i) for i in its]))
            for i in its:
                if isinstance(i, VideoItem): i.close_media()
                self.scene.removeItem(i)
                self.lru.pop(i, None)
        else:                                       # "xf": position / scale / rotation / crop
            live = []
            for t in data:
                try:
                    if t[0].scene() is not None:
                        live.append(t)
                except RuntimeError:
                    pass
            dst.append(("xf", [(i, i.pos(), i.scale(), i.rotation(), list(i.crop)) for i, *_ in live]))
            for it, pos, sc, rot, crop in live:
                it.set_crop(crop)
                it.setPos(pos)
                it.setScale(sc)
                it.setRotation(rot)
        self.dirty = True
        self.view.viewport().update()
        self.status(msg)

    def frame_item(self, it):
        """Zoom the view so the item (just the picture, not a video's controls) fills the window; selection is untouched."""
        if it.scene() is None:
            return
        r = it.mapToScene(QRectF(0, 0, it.w, it.h)).boundingRect()
        m = 0.03
        self.view.fitInView(r.adjusted(-r.width() * m, -r.height() * m, r.width() * m, r.height() * m),
                            Qt.AspectRatioMode.KeepAspectRatio)

    def focus_item(self, it):
        if it.scene() is None:
            return
        self.scene.clearSelection()
        it.setSelected(True)
        r = it.sceneBoundingRect()
        self.view.fitInView(r.adjusted(-r.width() * .4, -r.height() * .4, r.width() * .4, r.height() * .4),
                            Qt.AspectRatioMode.KeepAspectRatio)

    def fit(self):
        r = self.scene.itemsBoundingRect()
        if not r.isEmpty():
            self.view.fitInView(r.adjusted(-60, -60, 60, 60), Qt.AspectRatioMode.KeepAspectRatio)

    # ---- size limits
    def limit_scale(self, longest, s):
        if self.min_size and longest * s < self.min_size:
            s = self.min_size / longest
        if self.max_size and longest * s > self.max_size:
            s = self.max_size / longest
        return s

    def clamp_limits(self, its=None):
        its = self.targets() if its is None else its
        if not its:
            return
        self.push_xf(its)
        for i in its:
            i.setScale(self.limit_scale(max(i.w, i.h), i.scale()))
        self.dirty = True
        self.view.viewport().update()
        self.status(f"size limits applied to {len(its)}")

    def reset_crop(self):
        its = [i for i in self.targets() if i.crop != [0.0, 0.0, 1.0, 1.0]]
        if not its:
            return
        self.push_xf(its)
        for i in its:
            c = i.sceneBoundingRect().center()
            i.set_crop((0, 0, 1, 1))
            c2 = i.sceneBoundingRect().center()
            i.moveBy(c.x() - c2.x(), c.y() - c2.y())
        self.dirty = True
        self.view.viewport().update()
        self.status(f"crop reset on {len(its)}")

    # ---- arrange / align / normalize
    def arrange(self, items, mode="optimal", key=None):
        """key given -> rows in that order.  key None -> random MaxRects packing (new result every call).
        Packs into the boundary if one is set (shrinking everything uniformly when it doesn't fit),
        otherwise into the smallest box that fits.  Returns the scale applied (1.0 = unchanged) or None."""
        if not items:
            return None
        rects = {i: i.sceneBoundingRect() for i in items}
        sizes = {i: (r.width(), r.height()) for i, r in rects.items()}
        g = self.pack_gap
        b = self.bounds
        if b is not None and not b.isEmpty():
            origin, box = b.topLeft(), (b.width(), b.height())
        else:
            u = QRectF()
            for r in rects.values():
                u = u.united(r)
            origin, box = u.topLeft(), None
        if key is None:
            vp = self.view.viewport()
            aspect = min(max(vp.width() / max(vp.height(), 1), 0.6), 2.4)
            res = pack_layout(sizes, g, box, aspect, 3.0 if mode == "random" else 0.3)
        else:
            order = sorted(items, key=key)
            total = sum(w * h for w, h in sizes.values())
            width = box[0] if box else max(max(w for w, h in sizes.values()), math.sqrt(total) * 1.4)
            res = flow_layout(order, sizes, g, width, box[1] if box else None)
        if res is None:
            self.toast("could not fit the images in that boundary")
            return None
        pos, k = res
        if abs(k - 1) > 1e-9:
            for i in items:
                i.setScale(i.scale() * k)
        for i in items:
            r, (x, y) = i.sceneBoundingRect(), pos[i]
            i.moveBy(origin.x() + x - r.left(), origin.y() + y - r.top())
        self.dirty = True
        return k

    def arrange_cmd(self, mode):
        its = self.targets()
        if len(its) < 2:
            return
        key = None
        if mode == "name":
            key = lambda i: nat(i.m.get("name"))
        elif mode == "path":
            key = lambda i: (not i.m.get("src"), nat(i.m.get("src")), nat(i.m.get("name")))
        elif mode == "addition":
            key = lambda i: i.m.get("n", i.zValue())
        elif mode == "order":                       # current reading order: top to bottom, left to right
            hs = sorted(i.sceneBoundingRect().height() for i in its)
            rh = max(hs[len(hs) // 2], 1.0)
            key = lambda i: (round(i.sceneBoundingRect().center().y() / rh), i.sceneBoundingRect().left())
        # "optimal" and "random" keep key=None -> random packing, different on every call
        self.push_xf(its)
        k = self.arrange(its, mode, key)
        self.view.viewport().update()
        if k is None:
            self.undo_stack.pop()
            return
        self.status(f"arranged {len(its)} ({mode})" +
                    (f" - shrunk to {k * 100:.0f}% to fit the boundary" if k < 0.999 else ""))

    def align(self, mode):
        its = self.targets(selected_only=True)
        if len(its) < 2:
            self.status("select 2 or more images to align")
            return
        rs = {i: i.sceneBoundingRect() for i in its}
        u = QRectF()
        for r in rs.values():
            u = u.united(r)
        g = self.GAP
        self.push_xf(its)
        if mode in ("left", "right", "top", "bottom"):
            # PureRef-style: every image slides towards that edge of the selection until it hits the edge or
            # the image already sitting there (no overlaps, the gaps between neighbours close up)
            ag, E = self.ALIGN_GAP, 1e-6
            h = mode in ("left", "right")
            fwd = mode in ("left", "top")
            key = (lambda r: r.left()) if mode == "left" else (lambda r: -r.right()) if mode == "right" else \
                  (lambda r: r.top()) if mode == "top" else (lambda r: -r.bottom())
            placed = []
            for i in sorted(its, key=lambda i: key(rs[i])):
                r = rs[i]
                if h:
                    pos = u.left() if fwd else u.right() - r.width()
                else:
                    pos = u.top() if fwd else u.bottom() - r.height()
                for p in placed:
                    q = rs[p]
                    if h and r.top() < q.bottom() - E and r.bottom() > q.top() + E:        # same row(s)
                        pos = max(pos, q.right() + ag) if fwd else min(pos, q.left() - ag - r.width())
                    elif not h and r.left() < q.right() - E and r.right() > q.left() + E:  # same column(s)
                        pos = max(pos, q.bottom() + ag) if fwd else min(pos, q.top() - ag - r.height())
                d = (pos - (r.left() if h else r.top()))
                i.moveBy(d if h else 0, 0 if h else d)
                rs[i] = r.translated(d if h else 0, 0 if h else d)
                placed.append(i)
        elif mode in ("disth", "distv"):
            h = mode == "disth"
            order = sorted(its, key=lambda i: rs[i].left() if h else rs[i].top())
            size = sum(rs[i].width() if h else rs[i].height() for i in order)
            gap = max(((u.width() if h else u.height()) - size) / (len(order) - 1), g)
            pos = u.left() if h else u.top()
            for i in order:
                r = rs[i]
                i.moveBy(pos - r.left(), 0) if h else i.moveBy(0, pos - r.top())
                pos += (r.width() if h else r.height()) + gap
        else:                                       # stack: deliberately on top of each other
            for i, r in rs.items():
                i.moveBy(u.center().x() - r.center().x(), u.center().y() - r.center().y())
        self.dirty = True
        self.view.viewport().update()
        self.status(f"aligned {len(its)} ({mode})")

    def normalize(self, mode):
        its = self.targets()
        if not its:
            return
        metric = {"height": lambda i: i.h * i.scale(), "width": lambda i: i.w * i.scale(),
                  "size": lambda i: max(i.w, i.h) * i.scale(),         # longest side
                  "area": lambda i: i.w * i.h * i.scale() ** 2,
                  "scale": lambda i: i.scale()}[mode]
        vals = [metric(i) for i in its]
        t = vals[0] if self.norm_first else sum(vals) / len(vals)    # "From first" or "Average"
        self.push_xf(its)
        for i in its:
            if mode == "height":
                i.setScale(t / i.h)
            elif mode == "width":
                i.setScale(t / i.w)
            elif mode == "size":
                i.setScale(t / max(i.w, i.h))
            elif mode == "area":
                i.setScale(math.sqrt(t / (i.w * i.h)))
            else:
                i.setScale(t)
        self.dirty = True
        self.view.viewport().update()
        self.status(f"normalized {len(its)} ({mode}, {'from first' if self.norm_first else 'average'})")

    def rotate_selected(self, degrees):
        items = self.targets(selected_only=True)
        if not items:
            self.status("select one or more images to rotate")
            return
        self.push_xf(items)
        for item in items:
            item.setRotation(item.rotation() + degrees)
        self.dirty = True
        self.view.viewport().update()
        self.status(f"rotated {len(items)} image(s)")

    def export_selection(self):
        items = self.targets(selected_only=True)
        if not items:
            self.status("select the images you want to export")
            return
        folder = QFileDialog.getExistingDirectory(self, "Export selected media to folder", self.last_dir or "")
        if not folder:
            return
        done, failed = 0, []
        for item in items:
            try:
                data = self.store.read("img", item.m["hash"], item.m["ext"])
                base = os.path.basename(item.m.get("name") or "media")
                name = base
                root, ext = os.path.splitext(name)
                n = 2
                while os.path.exists(os.path.join(folder, name)):
                    name = f"{root} ({n}){ext}"
                    n += 1
                with open(os.path.join(folder, name), "wb") as f:
                    f.write(data)
                done += 1
            except Exception:
                failed.append(item.m.get("name", "unknown"))
        self.status(f"exported {done} item(s)" + (f"; {len(failed)} failed" if failed else ""))

    def optimize_board_copy(self):
        """Write a separate, smaller .rboard while leaving the current board untouched."""
        items = sorted(self.items(), key=lambda i: i.zValue())
        if not items:
            self.toast("there is no board to optimize")
            return
        base = os.path.splitext(os.path.basename(self.path or "untitled"))[0]
        suggested = os.path.join(os.path.dirname(self.path) if self.path else (self.last_dir or os.path.expanduser("~")),
                                 base + "_optimized.rboard")
        out_path, _ = QFileDialog.getSaveFileName(self, "Create optimized board copy", suggested,
                                                  "RefBoard (*.rboard)")
        if not out_path:
            return
        if not out_path.lower().endswith(".rboard"):
            out_path += ".rboard"
        if os.path.abspath(out_path) == os.path.abspath(self.path or ""):
            QMessageBox.warning(self, "Optimize board", "Choose a different file so the original stays unchanged.")
            return
        quality, ok = QInputDialog.getInt(self, "Optimize board copy",
            "Image quality (WebP, 1–100). Videos use H.264 CRF 27 when FFmpeg is available:",
            78, 40, 95, 1)
        if not ok:
            return
        ffmpeg = shutil.which("ffmpeg")
        progress = QProgressDialog("Preparing optimized board...", "Cancel", 0, len(items), self)
        progress.setWindowTitle("Optimize board copy")
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(0)
        new_store = Store()
        new_items, failed, saved = [], [], 0
        # Multiple board items can reference identical source media. Convert each
        # unique asset once and reuse its optimized blob for all those items.
        optimized_cache = {}
        try:
            for idx, item in enumerate(items, 1):
                if progress.wasCanceled():
                    return
                meta = self.serialize(item)
                raw = None
                try:
                    source_key = (meta["hash"], meta["ext"])
                    cached = optimized_cache.get(source_key)
                    if cached is not None:
                        cached_meta, optimized, thumb = cached
                        meta.update(cached_meta)
                        new_store.put(meta["hash"], meta["ext"], optimized, thumb)
                        new_items.append(meta)
                        progress.setValue(idx)
                        progress.setLabelText(f"Optimizing {idx}/{len(items)}")
                        QApplication.processEvents()
                        continue
                    raw = self.store.read("img", meta["hash"], meta["ext"])
                    if meta.get("kind") == "video":
                        if not ffmpeg:
                            raise RuntimeError("FFmpeg not installed")
                        fd, tmp_in = tempfile.mkstemp(suffix="." + meta["ext"])
                        os.close(fd)
                        fd, tmp_out = tempfile.mkstemp(suffix=".mp4")
                        os.close(fd)
                        try:
                            with open(tmp_in, "wb") as f:
                                f.write(raw)
                            proc = subprocess.run([ffmpeg, "-y", "-i", tmp_in, "-c:v", "libx264",
                                "-crf", "27", "-preset", "fast", "-c:a", "aac", "-b:a", "96k",
                                "-movflags", "+faststart", tmp_out], stdout=subprocess.DEVNULL,
                                stderr=subprocess.PIPE, timeout=900)
                            if proc.returncode:
                                raise RuntimeError("video conversion failed")
                            with open(tmp_out, "rb") as f:
                                optimized = f.read()
                        finally:
                            for p in (tmp_in, tmp_out):
                                try: os.unlink(p)
                                except OSError: pass
                        analyzed = analyze_video(optimized, ".mp4")
                        meta["ext"] = "mp4"
                        meta["kind"] = "video"
                        meta["name"] = os.path.splitext(meta.get("name") or "video")[0] + ".mp4"
                    else:
                        im = Image.open(io.BytesIO(raw))
                        im.load()
                        buf = io.BytesIO()
                        if getattr(im, "n_frames", 1) > 1:
                            frames, durations = [], []
                            for frame in ImageSequence.Iterator(im):
                                frames.append(frame.convert("RGBA"))
                                durations.append(frame.info.get("duration", 100))
                            frames[0].save(buf, "WEBP", save_all=True, append_images=frames[1:],
                                duration=durations, loop=im.info.get("loop", 0), quality=quality, method=0)
                        else:
                            im.convert("RGBA").save(buf, "WEBP", quality=quality, method=0)
                        optimized = buf.getvalue()
                        analyzed = analyze(optimized)
                        meta.pop("kind", None)
                        meta["name"] = os.path.splitext(meta.get("name") or "image")[0] + ".webp"
                    meta.update(hash=analyzed["hash"], ext=analyzed["ext"], w=analyzed["w"],
                                h=analyzed["h"], dh=analyzed["dh"], size=len(optimized))
                    new_store.put(meta["hash"], meta["ext"], optimized, analyzed["thumb"])
                    optimized_cache[source_key] = (
                        {k: meta[k] for k in ("hash", "ext", "w", "h", "dh", "size")
                         if k in meta}, optimized, analyzed["thumb"])
                    saved += max(0, len(raw) - len(optimized))
                    new_items.append(meta)
                except Exception as ex:
                    if raw is None:
                        raise
                    failed.append(f'{meta.get("name", "media")}: {ex}')
                    # Preserve a failed item byte-for-byte rather than dropping it.
                    new_store.put(meta["hash"], meta["ext"], raw, self.store.read("th", meta["hash"], meta["ext"]))
                    new_items.append(meta)
                progress.setValue(idx)
                progress.setLabelText(f"Optimizing {idx}/{len(items)}")
                QApplication.processEvents()
            if progress.wasCanceled():
                return
            doc = {"version": 1, "items": new_items,
                   "bounds": ([self.bounds.x(), self.bounds.y(), self.bounds.width(), self.bounds.height()]
                              if self.bounds is not None else None)}
            hashes = {m["hash"]: m["ext"] for m in new_items}
            preview = None
            try:
                preview = self.make_preview()
            except Exception:
                pass
            new_store.save(out_path, doc, hashes, preview)
        except Exception as ex:
            QMessageBox.warning(self, "Optimize board", f"Could not create optimized copy:\\n{ex}")
            return
        finally:
            progress.close()
        original_size = os.path.getsize(self.path) if self.path and os.path.isfile(self.path) else 0
        output_size = os.path.getsize(out_path) if os.path.isfile(out_path) else 0
        QMessageBox.information(self, "Optimized board copy",
            f"Created: {out_path}\\nItems: {len(new_items)}\\n"
            f"Optimized media savings (estimate): {saved / 1048576:.1f} MB\\n"
            f"Board file size: {original_size / 1048576:.1f} MB → {output_size / 1048576:.1f} MB"
            + (f"\\n\\nKept original data for {len(failed)} item(s):\\n" + "\\n".join(failed[:10]) if failed else ""))

    def optimize_media(self):
        items = self.targets()
        if not items:
            return
        folder = QFileDialog.getExistingDirectory(self, "Save optimized media in", self.last_dir or "")
        if not folder:
            return
        quality, ok = QInputDialog.getInt(self, "Optimize media",
            "Image quality (WebP, 1–100). Videos use FFmpeg H.264 CRF 25 when available:",
            82, 50, 95, 1)
        if not ok:
            return
        ffmpeg = shutil.which("ffmpeg")
        done, skipped, saved = 0, [], 0
        for item in items:
            try:
                raw = self.store.read("img", item.m["hash"], item.m["ext"])
                base = os.path.splitext(os.path.basename(item.m.get("name") or "media"))[0]
                if item.m.get("kind") == "video":
                    if not ffmpeg:
                        skipped.append(item.m.get("name", "video") + " (FFmpeg not installed)")
                        continue
                    out = os.path.join(folder, base + "_optimized.mp4")
                    proc = subprocess.run([ffmpeg, "-y", "-i", "pipe:0", "-c:v", "libx264", "-crf", "25",
                        "-preset", "medium", "-c:a", "aac", "-b:a", "128k", out],
                        input=raw, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
                    if proc.returncode:
                        skipped.append(item.m.get("name", "video"))
                        continue
                else:
                    im = Image.open(io.BytesIO(raw))
                    out = os.path.join(folder, base + "_optimized.webp")
                    if getattr(im, "n_frames", 1) > 1:
                        frames, durations = [], []
                        for frame in ImageSequence.Iterator(im):
                            frames.append(frame.convert("RGBA"))
                            durations.append(frame.info.get("duration", 100))
                        frames[0].save(out, "WEBP", save_all=True, append_images=frames[1:],
                            duration=durations, loop=im.info.get("loop", 0), quality=quality, method=6)
                    else:
                        im.load()
                        im.convert("RGBA").save(out, "WEBP", quality=quality, method=6)
                if os.path.exists(out):
                    saved += max(0, len(raw) - os.path.getsize(out))
                    done += 1
            except Exception:
                skipped.append(item.m.get("name", "unknown"))
        QMessageBox.information(self, "Optimize media",
            f"Optimized: {done}\nApprox. space saved: {saved / 1024 / 1024:.1f} MB\nSkipped/failed: {len(skipped)}" +
            (("\n\n" + "\n".join(skipped[:12])) if skipped else ""))

    # ---- file ops
    def _reset_board(self):
        for it in self.items():
            if isinstance(it, VideoItem): it.close_media()
        self.scene.clear()
        self.lru.clear(); self.undo_stack.clear(); self.redo_stack.clear()
        self.store, self.path, self.dirty, self.seq = Store(), None, False, 0
        self.bounds, self._area = None, None

    def new_board(self):
        self._reset_board()
        self.show_canvas()
        self.status()

    # ---- home screen <-> board
    def set_home_mode(self, on):
        """On the home screen only a few actions (and their shortcuts) stay alive."""
        keep = {"Settings", "New board", "Close", "Open/Open board...", "Window/Split screen",
                "Window/Fullscreen active pane", "Window/Fullscreen window", "Window/Always on top", "Window/Title bar only on hover"}
        for aid, (text, a, defs) in self.reg.items():
            a.setEnabled(not on or aid in keep)
        if hasattr(self, "lock_indicators"):
            self.lock_indicators.setVisible(not on)
            if not on:
                self.lock_indicators.move_to_corner()

    def toggle_split_screen(self):
        """Toggle split view with a guard against duplicate/re-entrant window events."""
        if self._embedded or getattr(self, "_split_transition", False):
            return
        self._split_transition = True
        try:
            self._toggle_split_screen_impl()
        except Exception as ex:
            QMessageBox.warning(self, "RefBoard", f"Could not change split-screen mode:\n{ex}")
        finally:
            self._split_transition = False

    def _toggle_split_screen_impl(self):
        """Toggle the embedded split view, preserving the workspace under the pointer."""
        if self._embedded:
            return
        if self._splitter is not None:
            peer = self._split_peer
            # Determine the pane under the actual global cursor, not which window owns
            # the QAction/shortcut. This is important when the shortcut is pressed
            # while the pointer is over the right-hand workspace.
            cursor = QCursor.pos()
            right_container = self._split_peer_container
            keep_right = False
            if right_container is not None:
                right_origin = right_container.mapToGlobal(QPoint(0, 0))
                right_rect = QRect(right_origin, right_container.size())
                keep_right = right_rect.contains(cursor)
            # If the pointer is outside the app (for example over the Windows
            # taskbar), retain the pane that currently owns keyboard focus.
            if not keep_right and not QRect(self.mapToGlobal(QPoint(0, 0)), self.size()).contains(cursor):
                focus = QApplication.focusWidget()
                peer_stack = peer.stack if peer is not None else None
                keep_right = bool(peer_stack is not None and focus is not None
                                  and (focus is peer_stack or peer_stack.isAncestorOf(focus)))
            elif not keep_right:
                left_origin = self.stack.mapToGlobal(QPoint(0, 0))
                left_rect = QRect(left_origin, self.stack.size())
                if not left_rect.contains(cursor) and right_container is not None:
                    keep_right = False

            if keep_right and peer is not None:
                # The primary MainWindow owns the surviving application shell.
                # Snapshot the right-hand board into a temporary .rboard before
                # disposing of the embedded workspace, then load it into the shell.
                if not self.confirm_discard():
                    return
                survivor_path = peer.path
                survivor_dirty = peer.dirty
                survivor_home = peer.stack.currentIndex() == 0
                snapshot = None
                if not survivor_home:
                    try:
                        fd, snapshot = tempfile.mkstemp(prefix="refboard_split_", suffix=".rboard")
                        os.close(fd)
                        ms = [peer.serialize(i) for i in sorted(peer.items(), key=lambda i: i.zValue())]
                        try:
                            preview = peer.make_preview()
                        except Exception:
                            preview = None
                        peer.store.save(snapshot, {"version": 1, "items": ms,
                            "bounds": ([peer.bounds.x(), peer.bounds.y(), peer.bounds.width(), peer.bounds.height()]
                                       if peer.bounds is not None else None)},
                            {m["hash"]: m["ext"] for m in ms}, preview)
                    except Exception as ex:
                        if snapshot and os.path.exists(snapshot):
                            try: os.remove(snapshot)
                            except OSError: pass
                        QMessageBox.warning(self, "RefBoard", f"Could not preserve the right-hand board:\n{ex}")
                        return
            else:
                if peer is not None and not peer.confirm_discard():
                    return
                snapshot = None
                survivor_home = False

            if peer is not None:
                for it in peer.items():
                    if isinstance(it, VideoItem):
                        it.close_media()
                peer.pool.shutdown(wait=False, cancel_futures=True)
                # The peer is a hidden workspace controller; its stack is owned
                # by the splitter's plain QWidget pane, not by a nested QMainWindow.
                peer.hide()
                peer.deleteLater()
            old_splitter = self.takeCentralWidget()
            self.setCentralWidget(self.stack)
            if old_splitter is not None:
                old_splitter.deleteLater()
            if self._split_peer_container is not None:
                self._split_peer_container.deleteLater()
            self._splitter = self._split_peer = self._split_peer_container = None
            self._split_maximized = False
            self.act_split.setText("Split screen")

            if keep_right and peer is not None:
                self._reset_board()
                if survivor_home:
                    self.stack.setCurrentIndex(0)
                    self.set_home_mode(True)
                    self.home.refresh()
                elif snapshot:
                    loaded = self.open_board(snapshot)
                    if loaded is not None:
                        self.path = survivor_path
                        self.dirty = bool(survivor_dirty or not survivor_path)
                        if self.home is not None:
                            self.home.recent.pop(norm(snapshot), None)
                            self.home._save()
                self._title()
            else:
                self.set_home_mode(self.stack.currentIndex() == 0)
                self._title()
            return

        # Keep the current workspace on the left; the new right pane starts at Projects.
        peer = MainWindow(embedded=True)
        # Keep the controller hidden as a QObject child; never turn a second
        # QMainWindow into a child native window (unstable on Windows taskbar/
        # windowed transitions). Only its workspace stack enters the splitter.
        # Keep the secondary controller as a hidden top-level QObject/QMainWindow.
        # Reparenting a QMainWindow as a QWidget child creates a native child HWND
        # on Windows and is unstable when the owner is windowed or crosses taskbar.
        peer.setParent(None)
        peer.setWindowFlag(Qt.WindowType.Tool, True)
        peer.hide()
        peer.titlebar.hide()
        peer_stack = peer.takeCentralWidget()
        if peer_stack is None:
            raise RuntimeError("The secondary workspace has no central stack")
        peer_container = QWidget()
        peer_container.setObjectName("splitPeerContainer")
        peer_layout = QVBoxLayout(peer_container)
        peer_layout.setContentsMargins(0, 0, 0, 0)
        peer_layout.setSpacing(0)
        peer_layout.addWidget(peer_stack)
        primary_stack = self.takeCentralWidget()
        if primary_stack is not self.stack:
            # Defensive recovery for unexpected central-widget ownership changes.
            if primary_stack is not None:
                self.setCentralWidget(primary_stack)
            peer.deleteLater()
            peer_container.deleteLater()
            return
        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(7)
        splitter.setStyleSheet("QSplitter::handle { background:#353535; } QSplitter::handle:hover { background:#0b64e8; }")
        splitter.addWidget(self.stack)
        splitter.addWidget(peer_container)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)
        self.setCentralWidget(splitter)
        self._splitter, self._split_peer = splitter, peer
        self._split_peer_container = peer_container
        self._split_restore_sizes = [1, 1]
        self._split_maximized = False
        self.act_split.setText("Exit split screen")
        self.home.refresh()
        peer.home.refresh()
        local_mouse = self.mapFromGlobal(QCursor.pos())
        target_stack = self.stack if local_mouse.x() < self.width() / 2 else peer.stack
        target_stack.setFocus(Qt.FocusReason.MouseFocusReason)
        self._title()

    def go_home_if_needed(self):
        if self.stack.currentIndex() == 0:
            return True
        return self.go_home()

    def toggle_split_pane_fullscreen(self):
        """Expand the pane under the pointer; toggle back to the previous divider position."""
        if self._splitter is None:
            self.toggle_fullscreen()
            return
        if self._split_maximized:
            self._splitter.setSizes(self._split_restore_sizes or [1, 1])
            self._split_maximized = False
            return
        cursor = QCursor.pos()
        peer_container = self._split_peer_container
        target = 0
        if peer_container is not None:
            origin = peer_container.mapToGlobal(QPoint(0, 0))
            if QRect(origin, peer_container.size()).contains(cursor):
                target = 1
        sizes = self._splitter.sizes()
        self._split_restore_sizes = sizes if sum(sizes) else [1, 1]
        self._splitter.setSizes([0, 1] if target == 1 else [1, 0])
        self._split_maximized = True

    def _sync_lock_hud_visibility(self, index=None):
        # Lock indicators belong to the RefBoard window, but are meaningful only
        # while a canvas is open. Never paint them over Projects/home controls.
        visible = self.stack.currentIndex() != 0
        if hasattr(self, "lock_indicators"):
            if visible and not self._embedded:
                self.lock_indicators.show()
                self.lock_indicators.move_to_corner()
            else:
                self.lock_indicators.hide()

    def show_canvas(self):
        self.stack.setCurrentIndex(1)
        self._sync_lock_hud_visibility(1)
        self.set_home_mode(False)
        self.view.setFocus()
        self._title()

    def go_home(self):
        if self.stack.currentIndex() == 0:
            return True
        if not self.confirm_discard():
            return False
        self._reset_board()
        self.stack.setCurrentIndex(0)
        self._sync_lock_hud_visibility(0)
        self.set_home_mode(True)
        self.titlebar.hide()
        self.home.refresh()
        self._title()
        return True

    def open_dialog(self):
        d = self.last_dir or (self.home.dir if os.path.isdir(self.home.dir) else "")
        ps, _ = QFileDialog.getOpenFileNames(self, "Open boards", d, "RefBoard (*.rboard)")
        for p in ps:
            self.open_board(p)

    def open_board(self, path):
        store = Store()
        try:
            doc = store.open(path)
        except Exception as ex:
            QMessageBox.warning(self, "RefBoard", f"Could not open this board:\n{ex}")
            return None
        self._reset_board()
        # Preserve the application-wide canvas-lock preference when switching boards.
        self.images_locked = self.cfg.value("locks/canvas_locked", True, type=bool)
        self.act_lock_images.setChecked(self.images_locked)
        self.view.setDragMode(QGraphicsView.DragMode.NoDrag if self.images_locked else QGraphicsView.DragMode.RubberBandDrag)
        self.show_canvas()
        self.store = store
        for m in doc["items"]:
            self.add_item(m)
        self.seq = max([m.get("n", -1) for m in doc["items"]] + [-1]) + 1
        self._z_counter = max((m.get("z", 0) for m in doc["items"]), default=0)
        b = doc.get("bounds")
        self.bounds, self._area = (QRectF(*b) if b else None), None
        self.last_dir = os.path.dirname(path)
        self.path, self.dirty = path, False
        if self.home is not None:
            self.home.touch(path)
        self.fit()
        self.status("opened")
        return self

    def ask_save_path(self):
        if self.path:
            d = os.path.dirname(self.path)
        else:                                               # new boards go to the home-screen folder by default
            try:
                os.makedirs(self.home.dir, exist_ok=True)
            except OSError:
                pass
            d = self.home.dir if os.path.isdir(self.home.dir) else self.last_dir
        d = d or os.path.expanduser("~")
        base = os.path.splitext(os.path.basename(self.path))[0] if self.path else "untitled"
        name, n = base + ".rboard", 2
        while os.path.exists(os.path.join(d, name)):        # never pre-fill the name of an existing file
            name, n = f"{base} {n}.rboard", n + 1
        dlg = QFileDialog(self, "Save board", os.path.join(d, name), "RefBoard (*.rboard)")
        dlg.setAcceptMode(QFileDialog.AcceptMode.AcceptSave)
        dlg.setDefaultSuffix("rboard")                      # so the overwrite warning checks the real file name
        if not dlg.exec():
            return None
        p = dlg.selectedFiles()[0]
        p = p if p.lower().endswith(".rboard") else p + ".rboard"
        self.last_dir = os.path.dirname(p)
        return p

    def make_preview(self, size=512):
        """JPEG collage of the whole board; stored at the start of the .rboard for Explorer thumbnails."""
        its = sorted(self.items(), key=lambda i: i.zValue())
        r = self.scene.itemsBoundingRect()
        if not its or r.isEmpty():
            return None
        k = size / max(r.width(), r.height())
        img = QImage(max(1, int(r.width() * k)), max(1, int(r.height() * k)), QImage.Format.Format_RGB32)
        img.fill(QColor("#2b2b2b"))
        base = QTransform()
        base.scale(k, k)
        base.translate(-r.x(), -r.y())
        p = QPainter(img)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        for it in its:
            pm = self.thumb_pm(it)
            p.setTransform(it.sceneTransform() * base)
            p.drawPixmap(QRectF(0, 0, it.w, it.h), pm, it.src_rect(pm))
        p.end()
        buf = QBuffer()
        buf.open(QIODevice.OpenModeFlag.WriteOnly)
        img.save(buf, "JPEG", 85)
        return bytes(buf.data())

    def save(self, as_new=False):
        path = self.path
        if as_new or not path:
            path = self.ask_save_path()
            if not path:
                return False
        ms = [self.serialize(i) for i in sorted(self.items(), key=lambda i: i.zValue())]
        try:
            preview = self.make_preview()
        except Exception:
            preview = None
        self.store.save(path, {"version": 1, "items": ms,
                                     "bounds": ([self.bounds.x(), self.bounds.y(), self.bounds.width(),
                                                 self.bounds.height()] if self.bounds is not None else None)}, {m["hash"]: m["ext"] for m in ms}, preview)
        self.path, self.dirty = path, False
        self.undo_stack.clear(); self.redo_stack.clear()
        self.home.touch(path)
        self.status("saved")
        return True

    def enable_previews(self):
        try:
            enable_explorer_previews()
        except Exception as ex:
            QMessageBox.warning(self, "RefBoard", f"Could not register previews:\n{ex}")
            return
        QMessageBox.information(self, "RefBoard",
                                "Explorer previews enabled for .rboard files.\n\n"
                                "Boards get their preview when saved, so re-save older boards once. "
                                "Use Medium/Large/Extra large icons in Explorer's View menu.")

    def associate_files(self):
        try:
            register_file_association()
        except Exception as ex:
            QMessageBox.warning(self, "RefBoard", f"Could not register the file type:\n{ex}")
            return
        QMessageBox.information(self, "RefBoard",
                                ".rboard files now open with RefBoard (double-click them in Explorer).\n\n"
                                "If Windows still asks which app to use, pick RefBoard once and choose 'Always'.\n"
                                "If you move the program, click this button again.")

    def confirm_discard(self):
        if not (self.dirty and self.items()):
            return True
        r = QMessageBox.question(self, "RefBoard", "Save changes to this board?",
                                 QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard |
                                 QMessageBox.StandardButton.Cancel)
        if r == QMessageBox.StandardButton.Save:
            return bool(self.save())
        return r == QMessageBox.StandardButton.Discard

    def closeEvent(self, e):
        if self._split_peer is not None and not self._split_peer.confirm_discard():
            e.ignore()
            return
        if self.confirm_discard():
            for it in self.items():
                if isinstance(it, VideoItem): it.close_media()
            if self._split_peer is not None:
                for it in self._split_peer.items():
                    if isinstance(it, VideoItem): it.close_media()
                self._split_peer.pool.shutdown(wait=False, cancel_futures=True)
            e.accept()
        else:
            e.ignore()

    # ---- importing (new images land under the mouse / where you right-clicked)
    def mouse_scene(self):
        if self.ctx_pos is not None:
            return self.ctx_pos
        vp = self.view.viewport()
        p = vp.mapFromGlobal(QCursor.pos())
        if not vp.rect().contains(p):
            p = vp.rect().center()
        return self.view.mapToScene(p)

    def add_dialog(self):
        pos = self.mouse_scene()
        ps, _ = QFileDialog.getOpenFileNames(self, "Add images", self.last_dir or "",
                                             "All supported media (*.*)")
        self.open_paths(ps, pos)

    def import_folders_dialog(self):
        dlg = FolderPackDialog(self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        opts = dlg.values()
        inputs = []
        pack_count = 0
        for pack_id, folder in enumerate(opts["folders"]):
            try:
                files = [os.path.join(folder, f) for f in os.listdir(folder)
                         if os.path.isfile(os.path.join(folder, f)) and
                         (os.path.splitext(f)[1].lower() in EXTS)]
            except OSError:
                continue
            files.sort(key=lambda p: nat(os.path.basename(p)))
            if not files:
                continue
            pack_count += 1
            for p in files:
                inputs.append((os.path.basename(p), p, pack_id))
        if not inputs:
            QMessageBox.information(self, "RefBoard", "None of the selected folders contains supported images or videos.")
            return
        self.show_canvas()
        self.drop_pos = self.mouse_scene()
        self.pack_import_options = opts
        self.add_inputs(inputs)
        self.toast(f"Importing {len(inputs)} media item(s) from {pack_count} folder pack(s)...", 60000)

    def import_pur_dialog(self):
        p, _ = QFileDialog.getOpenFileName(self, "Import PureRef file", self.last_dir or "", "PureRef (*.pur)")
        if p:
            self.drop_pos = self.mouse_scene()
            self.import_pur(p)

    def open_paths(self, paths, pos=None):
        if pos is not None:
            self.drop_pos = pos
        imgs = []
        for p in paths:
            if os.path.isdir(p):
                for root, _, fs in os.walk(p):
                    imgs += [os.path.join(root, f) for f in fs if os.path.splitext(f)[1].lower() in EXTS or os.path.splitext(f)[1].lower() in VIDEO_EXTS]
            elif p.lower().endswith(".rboard"):
                self.open_board(p)
                continue
            elif p.lower().endswith(".pur"):
                self.import_pur(p)
                continue
            elif os.path.splitext(p)[1].lower() in EXTS or os.path.splitext(p)[1].lower() in VIDEO_EXTS:
                imgs.append(p)
        if imgs:
            self.show_canvas()
            self.add_inputs([(os.path.basename(p), p) for p in imgs])
        return self

    def import_pur(self, path):
        self.show_canvas()
        self.toast("Scanning PureRef file...", 60000)
        QApplication.processEvents()
        blobs, bad = pur_blobs(path)
        base = os.path.splitext(os.path.basename(path))[0]
        self.pur_note = (f"Recovered images: {len(blobs)}.\n"
                         f"Images that could not be decoded: {bad}.\n"
                         "Damaged image streams are skipped rather than imported with visible corruption. "
                         "Original positions are not available yet, so images were arranged in a grid. "
                         "For stricter JPEG/WebP validation, install FFmpeg and make sure it is on PATH.")
        self.add_inputs([(f"{base} #{i + 1}", b) for i, b in enumerate(blobs)])

    def copy_selection(self):
        selected = self.scene.selectedItems()
        if not selected:
            self.toast("Select an item to copy", 1400)
            return
        rect = QRectF()
        for item in selected:
            rect = rect.united(item.sceneBoundingRect())
        if rect.isEmpty(): return
        # Render only the selected objects to an image and put that image on the system clipboard.
        hidden = []
        for item in self.scene.items():
            if item not in selected and item.isVisible():
                item.setVisible(False); hidden.append(item)
        try:
            scale = min(1.0, 4096.0 / max(rect.width(), rect.height(), 1.0))
            image = QImage(max(1, int(rect.width()*scale)), max(1, int(rect.height()*scale)), QImage.Format.Format_ARGB32)
            image.fill(Qt.GlobalColor.transparent)
            painter = QPainter(image)
            self.scene.render(painter, QRectF(0, 0, image.width(), image.height()), rect)
            painter.end()
            QApplication.clipboard().setImage(image)
            self.toast("Copied to clipboard", 1400)
        finally:
            for item in hidden: item.setVisible(True)

    def paste(self):
        img = QApplication.clipboard().image()
        if img.isNull():
            return
        self.drop_pos = self.mouse_scene()
        buf = QBuffer()
        buf.open(QIODevice.OpenModeFlag.WriteOnly)
        img.save(buf, "PNG")
        self.add_inputs([("pasted", bytes(buf.data()))])

    def add_inputs(self, inputs):
        if not inputs:
            self.status("nothing to add")
            return
        if self.pend == 0:
            self.batch, self.failed = [], []
            self.import_total = 0
            self.import_done = 0
        self.import_total += len(inputs)
        for entry in inputs:
            name, src = entry[0], entry[1]
            pack_id = entry[2] if len(entry) > 2 else None
            self.pend += 1
            self.import_queue.append((name, src, self.seq, pack_id))
            self.seq += 1
        self._schedule_imports()
        if not getattr(self, "pack_import_options", None):
            self.toast(f"Importing images: {self.pend} remaining ({self.import_done}/{self.import_total} completed)", 60000)

    def _schedule_imports(self):
        while self.import_queue and self.import_active < self.import_limit:
            name, src, seq, pack_id = self.import_queue.popleft()
            self.import_active += 1
            self.pool.submit(self._import_one, name, src, seq, pack_id)

    def _import_one(self, name, src, seq, pack_id=None):
        try:
            data, path = (bytes(src), "") if isinstance(src, (bytes, bytearray)) else (open(src, "rb").read(), src)
            source_ext = os.path.splitext(path or name)[1].lower()
            r = analyze_video(data, source_ext) if source_ext in VIDEO_EXTS else analyze(data)
            r.update(data=data, name=name, src=path, seq=seq)
            if pack_id is not None:
                r["pack_id"] = pack_id
            self.bus.imported.emit(r)
        except Exception:
            self.bus.imported.emit({"err": name})

    def on_imported(self, r):
        self.pend -= 1
        self.import_done += 1
        self.import_active = max(0, self.import_active - 1)
        if self.pend > 0:
            self.toast(f"Importing images: {self.pend} remaining ({self.import_done}/{self.import_total} completed)", 60000)
        if "err" in r:
            self.failed.append(r["err"])
        else:
            self.store.put(r["hash"], r["ext"], r["data"], r["thumb"])
            k = self.limit_scale(max(r["w"], r["h"]), 1.0)
            m = dict(hash=r["hash"], ext=r["ext"], w=r["w"], h=r["h"], dh=r["dh"], size=r["size"], name=r["name"],
                     src=r["src"], n=r["seq"], x=0, y=0, s=k, r=0, z=self.next_z(),
                     **({"kind": "video"} if r.get("kind") == "video" else {}))
            if r.get("pack_id") is not None:
                m["pack_id"] = r["pack_id"]
            it = self.add_item(m)
            it.th, it.is_new = QPixmap.fromImage(r["timg"]), True
            self.batch.append(it)
        if self.pend == 0:
            self.finish_import()
        else:
            self._schedule_imports()

    def finish_import(self):
        new = self.batch
        old = [i for i in self.items() if i not in new]
        if new and any(i.m.get("pack_id") is not None for i in new):
            self.finish_pack_import(new, old)
            return
        self.arrange(new, QPointF(0, 0))
        if new:
            r = QRectF()
            for i in new:
                r = r.united(i.sceneBoundingRect())
            if old:                                  # center the new images on the mouse
                tgt = self.drop_pos if self.drop_pos is not None else \
                    self.view.mapToScene(self.view.viewport().rect().center())
                d = tgt - r.center()
                for i in new:
                    i.moveBy(d.x(), d.y())
            self.scene.clearSelection()
            for i in new:
                i.setSelected(True)
            self.undo_stack.append(("add", list(new)))
            self.redo_stack.clear()
        self.drop_pos = None
        if not old:
            self.fit()
        msg = f"added {len(new)}" + (f", {len(self.failed)} unreadable" if self.failed else "")
        self.status(msg)
        if self.pur_note:
            QMessageBox.information(self, "PureRef import", self.pur_note + f"\nAdded to board: {len(new)}.\n"
                                    "Use Save to write them as a .rboard file.")
            self.pur_note = ""
        groups = self.dup_groups() if len(self.items()) <= 500 else []
        mine = [g for g in groups if any(m["item"].is_new for m in g["members"])]
        if len(self.items()) > 500:
            self.toast("Large import complete — run Images > Find duplicates when needed")
        if mine:
            r = QMessageBox.question(self, "Duplicates found",
                                     f"{len(mine)} group(s) of duplicate or similar images involve the images you "
                                     "just added. Review them now?")
            if r == QMessageBox.StandardButton.Yes:
                self.show_dups(mine)
        for i in new:
            i.is_new = False

    def finish_pack_import(self, new, old):
        """Normalize each folder's images and place the folders as separate visual packs."""
        opts = getattr(self, "pack_import_options", None) or {}
        target_h = float(opts.get("image_height", 180))
        image_gap = float(opts.get("image_gap", 2))
        pack_gap = float(opts.get("pack_gap", 80))
        cols = max(1, int(opts.get("columns", 2)))
        rows = max(1, int(opts.get("rows", 2)))

        groups = OrderedDict()
        for it in new:
            groups.setdefault(it.m.get("pack_id", 0), []).append(it)

        packs = []
        for pack_id, its in groups.items():
            its.sort(key=lambda i: nat(i.m.get("name", "")))
            # All images in a pack get the same displayed height.
            for it in its:
                it.setScale(target_h / max(1.0, it.h))
            sizes = {it: (it.w * it.scale(), it.h * it.scale()) for it in its}
            total_area = sum(w * h for w, h in sizes.values())
            maxw = max((w for w, _ in sizes.values()), default=target_h)
            # A compact, readable collage: roughly 1.5:1, with enough width for the largest image.
            width = max(maxw, math.sqrt(max(1.0, total_area) * 1.5))
            pos, _ = flow_layout(its, sizes, image_gap, width)
            pack_w = max((x + sizes[it][0] for it, (x, y) in pos.items()), default=0.0)
            pack_h = max((y + sizes[it][1] for it, (x, y) in pos.items()), default=0.0)
            packs.append((pack_id, its, pos, pack_w, pack_h))

        if not packs:
            self.pack_import_options = None
            self.finish_import_empty(old)
            return

        cell_w = max(p[3] for p in packs)
        cell_h = max(p[4] for p in packs)
        # The requested rows/columns define the initial grid. More rows are appended when necessary.
        actual_cols = cols
        actual_rows = max(rows, math.ceil(len(packs) / actual_cols))
        total_w = actual_cols * cell_w + max(0, actual_cols - 1) * pack_gap
        total_h = actual_rows * cell_h + max(0, actual_rows - 1) * pack_gap
        origin = self.drop_pos if self.drop_pos is not None else self.view.mapToScene(self.view.viewport().rect().center())
        top_left = origin - QPointF(total_w / 2, total_h / 2)

        for idx, (_, its, pos, pack_w, pack_h) in enumerate(packs):
            col, row = idx % actual_cols, idx // actual_cols
            cell_x = top_left.x() + col * (cell_w + pack_gap)
            cell_y = top_left.y() + row * (cell_h + pack_gap)
            # Align every package to the TOP-LEFT of its grid cell.
            # This keeps every folder pack on the same left edge, matching
            # the reference layout even when a pack is smaller than the cell.
            off_x = 0.0
            off_y = 0.0
            for it in its:
                r = it.sceneBoundingRect()
                x, y = pos[it]
                it.moveBy(cell_x + off_x + x - r.left(), cell_y + off_y + y - r.top())

        self.dirty = True
        self.scene.clearSelection()
        for i in new:
            i.setSelected(True)
        self.undo_stack.append(("add", list(new)))
        self.redo_stack.clear()
        self.drop_pos = None
        self.pack_import_options = None
        if not old:
            self.fit()
        self.status(f"added {len(new)} image(s) in {len(packs)} folder pack(s)")
        for i in new:
            i.is_new = False

    def finish_import_empty(self, old):
        self.drop_pos = None
        self.pack_import_options = None
        self.status("no readable media was imported")

    # ---- duplicates
    def dup_groups(self):
        its = self.items()
        parent = list(range(len(its)))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a
        first = {}
        for i, it in enumerate(its):
            j = first.setdefault(it.m["hash"], i)
            if j != i:
                parent[find(i)] = find(j)
        buckets, cand = {}, set()
        for i, it in enumerate(its):
            for k, sh in enumerate(SHIFTS):
                lst = buckets.setdefault((k, (it.dh >> sh) & 0x7FF), [])
                cand.update((j, i) for j in lst)
                lst.append(i)
        for j, i in cand:
            a, b = its[j], its[i]
            if (a.dh ^ b.dh).bit_count() <= NEAR and abs(math.log((a.fw / a.fh) / (b.fw / b.fh))) < 0.05:
                parent[find(i)] = find(j)
        groups = {}
        for i, it in enumerate(its):
            groups.setdefault(find(i), []).append(it)
        out = []
        for g in groups.values():
            if len(g) < 2:
                continue
            best = max(g, key=lambda i: (i.fw * i.fh, i.m["size"], not i.is_new))
            exact = len({i.m["hash"] for i in g}) == 1
            out.append(dict(title=("Exact copies" if exact else "Similar images") + f" ({len(g)})",
                            members=[self.member(i, remove=(i is not best)) for i in
                                     sorted(g, key=lambda i: -(i.fw * i.fh))]))
        return sorted(out, key=lambda g: -len(g["members"]))

    def member(self, it, remove=False):
        kb = it.m["size"] / 1024
        return dict(item=it, pm=self.thumb_pm(it), remove=remove,
                    info=f"{it.fw}x{it.fh} px, {kb:,.0f} KB\n{it.m.get('name') or ''}"
                         f"{'  (NEW)' if it.is_new else ''}\n{it.m.get('src') or ''}")

    def find_dups(self):
        groups = self.dup_groups()
        if not groups:
            QMessageBox.information(self, "RefBoard", "No duplicates or near-duplicates on this board.")
        else:
            self.show_dups(groups)

    def show_dups(self, groups):
        self.dlg = DupDialog(self, groups, "Duplicates on board",
                             "Checked images will be removed from the board (undo with Ctrl+Z). "
                             "The best copy is kept by default; nothing is deleted from disk.")
        self.dlg.show()

    def compare_folder(self):
        d = QFileDialog.getExistingDirectory(self, "Folder to compare with the board")
        its = self.items()
        if not d or not its:
            return
        files = [os.path.join(r, f) for r, _, fs in os.walk(d) for f in fs if os.path.splitext(f)[1].lower() in EXTS or os.path.splitext(f)[1].lower() in VIDEO_EXTS]
        prog = QProgressDialog("Scanning folder...", "Cancel", 0, len(files), self)
        prog.setWindowModality(Qt.WindowModality.WindowModal)
        futs = {self.pool.submit(fingerprint, p): p for p in files}
        fps = []
        for n, f in enumerate(as_completed(futs)):
            if prog.wasCanceled():
                for x in futs:
                    x.cancel()
                return
            prog.setValue(n)
            QApplication.processEvents()
            try:
                fps.append(f.result())
            except Exception:
                pass
        prog.close()
        groups = []
        for fp in fps:
            hits = [i for i in its if i.m["hash"] == fp["hash"] or
                    ((i.dh ^ fp["dh"]).bit_count() <= NEAR and abs(math.log((i.fw / i.fh) / (fp["w"] / fp["h"]))) < 0.05)]
            if hits:
                try:
                    pm = QPixmap.fromImage(qimg(decode_small(open(fp["path"], "rb").read())[3]))
                except Exception:
                    continue
                exact = any(i.m["hash"] == fp["hash"] for i in hits)
                groups.append(dict(title=("Same file on disk: " if exact else "Similar file on disk: ") + fp["path"],
                                   members=[dict(path=fp["path"], pm=pm, item=None,
                                                 info=f"{fp['w']}x{fp['h']} px, {fp['size'] / 1024:,.0f} KB\n"
                                                      f"{os.path.basename(fp['path'])}")] +
                                           [self.member(i) for i in hits]))
        if not groups:
            QMessageBox.information(self, "RefBoard", f"None of the {len(fps)} images in that folder match the board.")
            return
        self.dlg = DupDialog(self, groups, "Board vs folder",
                             f"{len(groups)} file(s) in the folder match images on the board. Check board images to "
                             "remove them from the board; files on disk are never touched.")
        self.dlg.show()



def dark_theme(app):
    app.setStyle("Fusion")
    p, R, G = QPalette(), QPalette.ColorRole, QPalette.ColorGroup
    for role, col in ((R.Window, "#262626"), (R.WindowText, "#dddddd"), (R.Base, "#1e1e1e"),
                      (R.AlternateBase, "#2b2b2b"), (R.Text, "#dddddd"), (R.Button, "#333333"),
                      (R.ButtonText, "#dddddd"), (R.ToolTipBase, "#1e1e1e"), (R.ToolTipText, "#dddddd"),
                      (R.Highlight, "#2f7fc4"), (R.HighlightedText, "#ffffff")):
        p.setColor(role, QColor(col))
    for role in (R.Text, R.WindowText, R.ButtonText):
        p.setColor(G.Disabled, role, QColor("#6e6e6e"))
    app.setPalette(p)


def main():
    if sys.platform == "win32":
        try:                                              # own taskbar identity so the taskbar shows our icon
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("RefBoard.App")
        except Exception:
            pass
    app = QApplication(sys.argv)
    dark_theme(app)
    if icon_path():
        app.setWindowIcon(QIcon(icon_path()))
    w = MainWindow()          # always starts as a new, untitled board
    w.showMaximized()         # starts maximized
    args = [a for a in sys.argv[1:] if os.path.exists(a)]
    if args:
        w.open_paths(args)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
