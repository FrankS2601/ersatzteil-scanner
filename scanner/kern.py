"""Bildverarbeitung: Foto -> Marker -> Entzerrung -> Kontur -> 3D-Modell."""
from dataclasses import dataclass, field
import math

import cv2
import numpy as np
from PIL import Image, ImageOps
from shapely import affinity
from shapely.geometry import Polygon, MultiPolygon, Point
from shapely.ops import unary_union
from shapely.validation import make_valid

from . import vorlage as V

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except Exception:  # HEIC dann nicht verfügbar
    pillow_heif = None

AUFLOESUNG = 10.0  # Pixel pro mm im entzerrten Bild


# --------------------------------------------------------------------------- Laden

def foto_laden(pfad):
    """Lädt JPG/PNG/HEIC, dreht nach EXIF und liefert (BGR-Bild, Brennweite KB-äquivalent oder None)."""
    pil = Image.open(pfad)
    f35 = None
    try:
        exif = pil.getexif()
        sub = exif.get_ifd(0x8769)
        f35 = sub.get(41989) or exif.get(41989)
        if f35:
            f35 = float(f35)
    except Exception:
        f35 = None
    pil = ImageOps.exif_transpose(pil).convert("RGB")
    bgr = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
    return bgr, f35


# --------------------------------------------------------------------------- Marker

@dataclass
class Erfassung:
    H: np.ndarray                 # Blatt-mm -> Foto-Pixel
    marker_ids: list
    reproj_px: float
    kamera: tuple                 # (x, y, höhe) in Blatt-mm
    entzerrt: np.ndarray          # BGR-Bild des Arbeitsbereichs, AUFLOESUNG px/mm
    hinweise: list = field(default_factory=list)


def marker_finden(bgr):
    grau = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    wb = cv2.aruco.getPredefinedDictionary(V.ARUCO_DICT)
    par = cv2.aruco.DetectorParameters()
    par.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det = cv2.aruco.ArucoDetector(wb, par)
    ecken, ids, _ = det.detectMarkers(grau)
    gefunden = {}
    if ids is not None:
        for c, i in zip(ecken, ids.flatten()):
            i = int(i)
            if i in V.MARKER_POS and i not in gefunden:
                gefunden[i] = c.reshape(4, 2).astype(np.float64)
    return gefunden


def _kamera_schaetzen(H, w, h, f35):
    """Schätzt Kameraposition (Blatt-mm) aus Homographie. Liefert (x, y, z)."""
    diag = math.hypot(w, h)
    f_std = (f35 or 26.0) * diag / 43.27
    cx, cy = w / 2.0, h / 2.0
    T = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]], dtype=np.float64)
    Hc = T @ H
    f = f_std
    if not f35 and _neigung(Hc, f_std) > 20.0:
        # Ohne EXIF-Brennweite: bei deutlich schrägem Foto aus der Homographie schätzen
        h11, h12, h21, h22, h31, h32 = Hc[0, 0], Hc[0, 1], Hc[1, 0], Hc[1, 1], Hc[2, 0], Hc[2, 1]
        den = h31 * h32
        if abs(den) > 1e-12:
            f2 = -(h11 * h12 + h21 * h22) / den
            if f2 > 0 and 0.5 * f_std < math.sqrt(f2) < 2.0 * f_std:
                f = math.sqrt(f2)
    return _pose(Hc, f)


def _neigung(Hc, f):
    """Winkel (Grad) zwischen Blickrichtung und Senkrechter."""
    M = np.diag([1 / f, 1 / f, 1.0]) @ Hc
    r1 = M[:, 0] / np.linalg.norm(M[:, 0])
    r2 = M[:, 1] / np.linalg.norm(M[:, 1])
    n = np.cross(r1, r2)
    return math.degrees(math.acos(min(1.0, abs(n[2]) / np.linalg.norm(n))))


def _pose(Hc, f):
    Kinv = np.diag([1 / f, 1 / f, 1.0])
    M = Kinv @ Hc
    lam = 2.0 / (np.linalg.norm(M[:, 0]) + np.linalg.norm(M[:, 1]))
    r1, r2, t = lam * M[:, 0], lam * M[:, 1], lam * M[:, 2]
    if t[2] < 0:
        r1, r2, t = -r1, -r2, -t
    R = np.column_stack([r1, r2, np.cross(r1, r2)])
    U, _, Vt = np.linalg.svd(R)
    R = U @ Vt
    C = -R.T @ t
    return float(C[0]), float(C[1]), float(abs(C[2]))


def erfassen(bgr, f35=None, druck_faktor=1.0):
    """Findet die Marker, berechnet Entzerrung und Kameraposition.

    druck_faktor: gemessene Länge der 100-mm-Kontrollstrecke / 100.
    """
    gef = marker_finden(bgr)
    if len(gef) < 3:
        raise ValueError(
            f"Nur {len(gef)} von 4 Markern erkannt. Bitte alle vier Marker vollständig, "
            "scharf und ohne Spiegelung aufs Foto bringen.")
    obj, bild = [], []
    for i, c in sorted(gef.items()):
        obj.append(V.marker_ecken(i) * druck_faktor)
        bild.append(c)
    obj = np.vstack(obj)
    bild = np.vstack(bild)
    H, _ = cv2.findHomography(obj, bild, 0)
    proj = cv2.perspectiveTransform(obj.reshape(-1, 1, 2), H).reshape(-1, 2)
    reproj = float(np.sqrt(np.mean(np.sum((proj - bild) ** 2, axis=1))))

    hinweise = []
    if len(gef) == 3:
        hinweise.append("Nur 3 Marker erkannt – Ergebnis ist etwas ungenauer.")

    hgt, wid = bgr.shape[:2]
    kam = _kamera_schaetzen(H, wid, hgt, f35)
    # Pixel pro mm auf dem Blatt (Mittelwert über die Marker) als Qualitätshinweis
    mpx = np.mean([np.linalg.norm(c[0] - c[1]) for c in gef.values()]) / (V.MARKER * druck_faktor)
    if mpx < 6:
        hinweise.append(f"Geringe Auflösung ({mpx:.1f} Pixel/mm). Näher ran oder höhere Auflösung "
                        "verwenden – Ziel: mindestens 8 Pixel/mm.")
    if reproj > 3:
        hinweise.append("Marker passen schlecht zusammen – liegt das Blatt ganz flach?")

    # Arbeitsbereich entzerren
    x0, y0, x1, y1 = [v * druck_faktor for v in V.ARBEIT]
    s = AUFLOESUNG
    ow, oh = int(round((x1 - x0) * s)), int(round((y1 - y0) * s))
    A = np.array([[1 / s, 0, x0], [0, 1 / s, y0], [0, 0, 1]])  # Zielpixel -> Blatt-mm
    W = H @ A
    entz = cv2.warpPerspective(bgr, W, (ow, oh), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_REPLICATE)
    return Erfassung(H=H, marker_ids=sorted(gef), reproj_px=reproj, kamera=kam, entzerrt=entz,
                     hinweise=hinweise)


# --------------------------------------------------------------------------- Segmentierung

def bewertung(entz):
    """Wie stark weicht jeder Pixel vom Papier ab? (0 = Papier, ~100 = sehr anders)."""
    lab = cv2.cvtColor(entz, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[..., 0]
    L8 = cv2.GaussianBlur(L, (5, 5), 0).astype(np.uint8)
    t, _ = cv2.threshold(L8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    papier = L8 > t
    if papier.mean() < 0.15:
        papier = L8 >= np.percentile(L8, 70)
    # Beleuchtung als Fläche 2. Ordnung über das Papier legen
    h, w = L.shape
    ys, xs = np.nonzero(papier[::6, ::6])
    ys = ys * 6
    xs = xs * 6
    vals = L[ys, xs]
    xn, yn = xs / w - 0.5, ys / h - 0.5
    Amat = np.column_stack([np.ones_like(xn), xn, yn, xn * xn, xn * yn, yn * yn])
    for _ in range(2):  # robust: Ausreißer verwerfen
        koef, *_ = np.linalg.lstsq(Amat, vals, rcond=None)
        rest = vals - Amat @ koef
        ok = rest > -2.5 * (np.std(rest) + 1e-6)
        Amat, vals = Amat[ok], vals[ok]
    gx, gy = np.meshgrid(np.arange(w) / w - 0.5, np.arange(h) / h - 0.5)
    Lbg = (koef[0] + koef[1] * gx + koef[2] * gy + koef[3] * gx * gx + koef[4] * gx * gy
           + koef[5] * gy * gy)
    Lnorm = L / np.maximum(Lbg, 1.0)
    a, b = lab[..., 1], lab[..., 2]
    am, bm = np.median(a[papier]), np.median(b[papier])
    chroma = np.sqrt((a - am) ** 2 + (b - bm) ** 2)
    dunkel = np.clip((1.0 - Lnorm) * 100.0, 0, 100)
    hell = np.clip((Lnorm - 1.0) * 100.0, 0, 100) * 0.5
    sc = np.maximum(np.maximum(dunkel, hell), chroma * 1.5)
    return np.clip(sc, 0, 100).astype(np.float32)


def auto_schwelle(score):
    s8 = (cv2.GaussianBlur(score, (5, 5), 0) * 2.55).astype(np.uint8)
    t, _ = cv2.threshold(s8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float(max(t / 2.55, 6.0))


def maske(score, schwelle):
    m = (cv2.GaussianBlur(score, (5, 5), 0) > schwelle).astype(np.uint8) * 255
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k_close)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k_open)
    return m


def teile_finden(m, min_flaeche_mm2=20.0):
    """Liefert (Label-Bild, Liste der Labels absteigend nach Fläche)."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    minpx = min_flaeche_mm2 * AUFLOESUNG ** 2
    kand = [(stats[i, cv2.CC_STAT_AREA], i) for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= minpx]
    kand.sort(reverse=True)
    return lab, [i for _, i in kand]


# --------------------------------------------------------------------------- Geometrie

def _px_zu_mm(pts, druck_faktor):
    x0, y0 = V.ARBEIT[0] * druck_faktor, V.ARBEIT[1] * druck_faktor
    return pts / AUFLOESUNG + np.array([x0, y0])


def kanten_maske(score, lab, label, schwelle):
    """Verfeinert die Maske eines Teils: Kante genau bei halbem Kontrast.

    Die automatische Schwelle liegt oft näher am Papier als an der Teilfarbe,
    wodurch das Teil etwas zu dick erscheint. Für die Kantenlage wird deshalb
    die Hälfte des tatsächlichen Teil-Kontrasts verwendet.
    """
    comp = (lab == label).astype(np.uint8)
    kern_ = cv2.erode(comp, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    if kern_.sum() < 50:
        return comp * 255
    kontrast = float(np.median(score[kern_ > 0]))
    s_neu = max(schwelle, 0.5 * kontrast)
    # nur in der Umgebung des Teils neu schwellen
    umg = cv2.dilate(comp, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    m = (cv2.GaussianBlur(score, (5, 5), 0) > s_neu).astype(np.uint8) & umg
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    n, l2, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return comp * 255
    groesst = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    return (l2 == groesst).astype(np.uint8) * 255


def kontur_polygon(lab, label, druck_faktor=1.0, score=None, schwelle=None):
    """Polygon (Blatt-mm, y nach unten) eines erkannten Teils inkl. Löcher."""
    if score is not None and schwelle is not None:
        comp = kanten_maske(score, lab, label, schwelle)
    else:
        comp = (lab == label).astype(np.uint8) * 255
    ks, hier = cv2.findContours(comp, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if not ks:
        return None
    hier = hier[0]
    aussen_idx = max((i for i in range(len(ks)) if hier[i][3] < 0), key=lambda i: cv2.contourArea(ks[i]))
    aussen = _px_zu_mm(ks[aussen_idx].reshape(-1, 2).astype(np.float64), druck_faktor)
    loecher = []
    for i in range(len(ks)):
        if hier[i][3] == aussen_idx and cv2.contourArea(ks[i]) >= 0.8 * AUFLOESUNG ** 2:
            loecher.append(_px_zu_mm(ks[i].reshape(-1, 2).astype(np.float64), druck_faktor))
    if len(aussen) < 3:
        return None
    poly = Polygon(aussen, [l for l in loecher if len(l) >= 3])
    poly = make_valid(poly)
    # Kontur liegt auf den Randpixel-Mitten -> halben Pixel nach außen
    poly = poly.buffer(0.5 / AUFLOESUNG, join_style=2)
    return _groesstes(poly)


def _groesstes(geom):
    if geom is None or geom.is_empty:
        return None
    if isinstance(geom, Polygon):
        return geom
    polys = [g for g in getattr(geom, "geoms", []) if isinstance(g, (Polygon, MultiPolygon))]
    flach = []
    for g in polys:
        flach.extend(g.geoms if isinstance(g, MultiPolygon) else [g])
    return max(flach, key=lambda p: p.area) if flach else None


def perspektive_ausgleichen(poly, kamera, dicke):
    """Korrigiert die Vergrößerung der Oberkante durch die Teiledicke.

    Für prismatische Teile (senkrechte Wände) gilt entlang jedes Strahls vom
    Lotpunkt der Kamera exakt: Teil = S ∩ s⁻¹(S), mit S = sichtbare Silhouette
    und s = Streckung um den Faktor h/(h-d) um den Lotpunkt.
    """
    kx, ky, kh = kamera
    if dicke <= 0 or kh <= dicke * 2:
        return poly
    f = (kh - dicke) / kh
    klein = affinity.scale(poly, xfact=f, yfact=f, origin=(kx, ky))
    return _groesstes(make_valid(poly.intersection(klein)))


def _kreis_fit(pts):
    x, y = pts[:, 0], pts[:, 1]
    A = np.column_stack([x, y, np.ones_like(x)])
    bb = x * x + y * y
    c, *_ = np.linalg.lstsq(A, bb, rcond=None)
    cx, cy = c[0] / 2, c[1] / 2
    r = math.sqrt(max(c[2] + cx * cx + cy * cy, 0))
    rest = np.sqrt((x - cx) ** 2 + (y - cy) ** 2) - r
    return cx, cy, r, float(np.sqrt(np.mean(rest ** 2)))


@dataclass
class Loch:
    art: str          # "Kreis" oder "Form"
    mitte: tuple      # Blatt-mm
    durchmesser: float = 0.0   # bei Kreis (gemessen, ohne Zugabe)
    breite: float = 0.0
    hoehe: float = 0.0


@dataclass
class Ergebnis:
    teil: Polygon              # fertige Kontur in Blatt-mm (mit Toleranzen)
    roh: Polygon               # erkannte Kontur (ohne Toleranzen)
    loecher: list
    breite: float
    hoehe: float
    hinweise: list


def bearbeiten(poly, *, glaettung=0.2, kreise=True, loch_zugabe=0.2, aussen_korrektur=0.0,
               ecken_radius=0.0):
    """Glättet, erkennt Kreise und wendet Toleranzen an. Alle Werte in mm."""
    hinweise = []
    if glaettung > 0:
        r = glaettung / 2
        poly = _groesstes(poly.buffer(-r, join_style=1).buffer(2 * r, join_style=1).buffer(-r, join_style=1))
        poly = poly.simplify(min(0.03, glaettung / 4), preserve_topology=True)
    aussen = Polygon(poly.exterior)
    loecher = []
    loch_geom = []
    for ring in poly.interiors:
        lp = Polygon(ring)
        # gleichmäßig abtasten, sonst "sehen" Vielecke mit wenigen Ecken rund aus
        pts = np.asarray(ring.segmentize(0.1).coords)[:-1]
        cx, cy, r, rms = _kreis_fit(pts)
        rund = 4 * math.pi * lp.area / (lp.length ** 2) if lp.length > 0 else 0
        if kreise and rund > 0.9 and rms < max(0.08, 0.03 * r):
            d = 2 * r
            loecher.append(Loch("Kreis", (cx, cy), durchmesser=d))
            loch_geom.append(Point(cx, cy).buffer(r + loch_zugabe / 2, quad_segs=32))
        else:
            minx, miny, maxx, maxy = lp.bounds
            loecher.append(Loch("Form", (lp.centroid.x, lp.centroid.y), breite=maxx - minx,
                                hoehe=maxy - miny))
            loch_geom.append(lp.buffer(loch_zugabe / 2, join_style=2) if loch_zugabe else lp)
    if aussen_korrektur:
        aussen = aussen.buffer(aussen_korrektur, join_style=2)
    if ecken_radius > 0:
        aussen = aussen.buffer(-ecken_radius, join_style=1).buffer(ecken_radius, join_style=1)
    teil = aussen.difference(unary_union(loch_geom)) if loch_geom else aussen
    teil = _groesstes(make_valid(teil))
    if teil is None:
        raise ValueError("Nach Anwendung der Toleranzen bleibt kein Teil übrig.")
    minx, miny, maxx, maxy = teil.bounds
    return Ergebnis(teil=teil, roh=poly, loecher=loecher, breite=maxx - minx, hoehe=maxy - miny,
                    hinweise=hinweise)


# --------------------------------------------------------------------------- 3D

def zu_cad(poly):
    """Blatt-Koordinaten (y nach unten) -> CAD (y nach oben), Ursprung unten links."""
    p = affinity.scale(poly, xfact=1, yfact=-1, origin=(0, 0))
    minx, miny, _, _ = p.bounds
    return affinity.translate(p, -minx, -miny)


def netz(poly, dicke):
    import trimesh
    mesh = trimesh.creation.extrude_polygon(zu_cad(poly), dicke)
    mesh.merge_vertices()
    return mesh


def exportieren(poly, dicke, pfad):
    mesh = netz(poly, dicke)
    if not mesh.is_watertight:
        raise ValueError("Das erzeugte Modell ist nicht geschlossen.")
    mesh.export(pfad)
    return mesh
