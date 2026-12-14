"""Geometrie und Erzeugung der Marker-Vorlage (A4).

Alle Maße in Millimetern, Ursprung oben links auf dem Blatt, y nach unten.
"""
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BLATT_B = 210.0
BLATT_H = 297.0
MARKER = 30.0          # Kantenlänge eines Markers
RAND = 12.0            # Abstand Marker zum Blattrand
ARUCO_DICT = cv2.aruco.DICT_4X4_50

# Marker-ID -> linke obere Ecke (mm)
MARKER_POS = {
    0: (RAND, RAND),
    1: (BLATT_B - RAND - MARKER, RAND),
    2: (BLATT_B - RAND - MARKER, BLATT_H - RAND - MARKER),
    3: (RAND, BLATT_H - RAND - MARKER),
}

# Arbeitsbereich, in den das Teil gelegt wird (x0, y0, x1, y1)
ARBEIT = (RAND, RAND + MARKER + 3.0, BLATT_B - RAND, BLATT_H - RAND - MARKER - 3.0)

KONTROLL_LAENGE = 100.0  # Kontrollstrecke zum Nachmessen


def marker_ecken(mid):
    """Die vier Ecken eines Markers in Blatt-mm (Reihenfolge wie ArUco: OL, OR, UR, UL)."""
    x, y = MARKER_POS[mid]
    return np.array([[x, y], [x + MARKER, y], [x + MARKER, y + MARKER], [x, y + MARKER]],
                    dtype=np.float64)


def _schrift(groesse):
    for name in ("arial.ttf", "Arial.ttf", "DejaVuSans.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, groesse)
        except OSError:
            continue
    try:
        return ImageFont.load_default(groesse)
    except TypeError:
        return ImageFont.load_default()


def vorlage_bild(dpi=300):
    """A4-Vorlage als PIL-Bild in der angegebenen Auflösung."""
    pmm = dpi / 25.4
    w, h = round(BLATT_B * pmm), round(BLATT_H * pmm)
    img = Image.new("L", (w, h), 255)
    d = ImageDraw.Draw(img)
    wb = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)

    def px(v):
        return round(v * pmm)

    for mid, (x, y) in MARKER_POS.items():
        groesse = px(MARKER)
        m = cv2.aruco.generateImageMarker(wb, mid, groesse, borderBits=1)
        img.paste(Image.fromarray(m), (px(x), px(y)))

    # Ecken des Arbeitsbereichs markieren (außerhalb, damit sie nicht stören)
    x0, y0, x1, y1 = ARBEIT
    t = 5.0
    grau = 150
    lw = max(1, px(0.3))
    for (cx, cy, sx, sy) in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x1, y1, -1, -1), (x0, y1, 1, -1)):
        d.line([(px(cx), px(cy - sy * 1.0)), (px(cx + sx * t), px(cy - sy * 1.0))], fill=grau, width=lw)

    f_gross = _schrift(px(4.2))
    f_klein = _schrift(px(3.0))
    mitte = BLATT_B / 2
    d.text((px(mitte), px(RAND + 6)), "Ersatzteil-Scanner – Fotovorlage", font=f_gross,
           fill=0, anchor="mm")
    d.text((px(mitte), px(RAND + 13)), "Teil in den Bereich zwischen den Ecken legen,",
           font=f_klein, fill=60, anchor="mm")
    d.text((px(mitte), px(RAND + 18)), "alle 4 Marker mit aufs Foto, möglichst senkrecht von oben.",
           font=f_klein, fill=60, anchor="mm")
    d.text((px(mitte), px(RAND + 23)), "Mit „Tatsächliche Größe / 100 %“ drucken!",
           font=f_klein, fill=0, anchor="mm")

    # Kontrollstrecke unten
    ly = BLATT_H - RAND - 12
    lx0 = mitte - KONTROLL_LAENGE / 2
    lx1 = mitte + KONTROLL_LAENGE / 2
    d.line([(px(lx0), px(ly)), (px(lx1), px(ly))], fill=0, width=max(1, px(0.25)))
    for xx in (lx0, lx1):
        d.line([(px(xx), px(ly - 3)), (px(xx), px(ly + 3))], fill=0, width=max(1, px(0.25)))
    for k in range(1, 10):
        xx = lx0 + k * 10
        d.line([(px(xx), px(ly - 1.5)), (px(xx), px(ly))], fill=0, width=max(1, px(0.2)))
    d.text((px(mitte), px(ly + 7)), "Kontrollstrecke: genau 100 mm – nachmessen und im Programm eintragen",
           font=f_klein, fill=60, anchor="mm")
    return img


def vorlage_speichern(pfad, dpi=300):
    img = vorlage_bild(dpi)
    if str(pfad).lower().endswith(".pdf"):
        img.convert("RGB").save(pfad, "PDF", resolution=dpi)
    else:
        img.save(pfad, dpi=(dpi, dpi))
    return pfad
