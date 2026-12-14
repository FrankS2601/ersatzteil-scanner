"""Simuliert ein Handyfoto eines dicken Teils auf der Vorlage (echte Perspektive)
und prüft, wie genau der Scanner die Maße zurückgewinnt.

Aufruf:  python -m tests.test_simuliert
"""
import math
import sys

import cv2
import numpy as np
from shapely.geometry import Polygon, Point, LineString
from shapely import affinity

from scanner import vorlage as V
from scanner import kern as K


def testteil():
    aussen = Polygon([(0, 0), (90, 0), (90, 20), (34, 20), (30, 24), (30, 60), (0, 60)])
    loch1 = Point(10, 10).buffer(2.5, quad_segs=64)
    loch2 = Point(75, 10).buffer(4.1, quad_segs=64)
    lang = LineString([(15, 35), (15, 50)]).buffer(2.5, quad_segs=32)
    p = aussen.difference(loch1).difference(loch2).difference(lang)
    return affinity.translate(p, 55, 95), {"Ø5": 5.0, "Ø8.2": 8.2}


def rendern(teil, dicke, kam_pos, kipp_deg=(4.0, -3.0), groesse=(2016, 1512), f35=26.0,
            farbe=(70, 75, 80), seed=1):
    rng = np.random.default_rng(seed)
    w, h = groesse
    f = f35 * math.hypot(w, h) / 43.27
    Kmat = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
    ax, ay = [math.radians(a) for a in kipp_deg]
    Rx = np.array([[1, 0, 0], [0, math.cos(ax), -math.sin(ax)], [0, math.sin(ax), math.cos(ax)]])
    Ry = np.array([[math.cos(ay), 0, math.sin(ay)], [0, 1, 0], [-math.sin(ay), 0, math.cos(ay)]])
    # Querformat: Kamera um 90° gedreht -> Blatt-y entlang Bild-x
    Rz = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], dtype=float)
    R = Rx @ Ry @ Rz       # Welt -> Kamera
    C = np.array([kam_pos[0], kam_pos[1], -kam_pos[2]])

    blatt = np.asarray(V.vorlage_bild(dpi=254))  # 10 px/mm
    blatt = cv2.cvtColor(blatt, cv2.COLOR_GRAY2BGR).astype(np.float32)
    blatt[..., 0] *= 0.97; blatt[..., 2] *= 1.0  # leicht warmes Papier
    s = 10.0
    st = 20.0  # feineres Raster für das Teil
    teilmaske = np.zeros((int(V.BLATT_H * st), int(V.BLATT_B * st)), np.uint8)
    # fillPoly füllt inklusive Rand und rechnet mit Pixelmitten -> exakt ausgleichen
    exakt = teil.buffer(-0.5 / st, join_style=2)

    def ringe(p):
        return [np.round((np.asarray(r.coords) * st - 0.5) * 8).astype(np.int32)
                for r in [p.exterior, *p.interiors]]
    cv2.fillPoly(teilmaske, ringe(exakt), 255, lineType=cv2.LINE_8, shift=3)

    uu, vv = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    pix = np.stack([uu.ravel(), vv.ravel(), np.ones(uu.size)])
    d = R.T @ np.linalg.inv(Kmat) @ pix  # Strahlrichtungen in Welt

    def schnitt(z):
        t = (z - C[2]) / d[2]
        return C[0] + d[0] * t, C[1] + d[1] * t

    def im_teil(x, y):
        xi, yi = np.floor(x * st).astype(int), np.floor(y * st).astype(int)
        ok = (xi >= 0) & (yi >= 0) & (xi < teilmaske.shape[1]) & (yi < teilmaske.shape[0])
        r = np.zeros(x.shape, bool)
        r[ok] = teilmaske[yi[ok], xi[ok]] > 0
        return r

    n_stufen = 40
    treffer = np.full(d.shape[1], -1)
    for k in range(n_stufen + 1):   # k=0 oben
        z = -dicke * (1 - k / n_stufen)
        x, y = schnitt(z)
        neu = (treffer < 0) & im_teil(x, y)
        treffer[neu] = k

    x0, y0 = schnitt(0.0)
    map_x = (x0 * s - 0.5).reshape(h, w).astype(np.float32)
    map_y = (y0 * s - 0.5).reshape(h, w).astype(np.float32)
    bild = cv2.remap(blatt, map_x, map_y, cv2.INTER_LINEAR, borderValue=(90, 80, 70))
    tr = treffer.reshape(h, w)
    oben = np.array(farbe, np.float32)
    bild[tr == 0] = oben
    bild[tr > 0] = oben * 0.6
    # Beleuchtung, Unschärfe, Rauschen
    gx, gy = np.meshgrid(np.linspace(-1, 1, w), np.linspace(-1, 1, h))
    licht = 0.85 + 0.12 * gx - 0.06 * gy - 0.05 * (gx ** 2 + gy ** 2)
    bild = bild * licht[..., None]
    bild = cv2.GaussianBlur(bild, (0, 0), 0.8)
    bild += rng.normal(0, 3.0, bild.shape)
    return np.clip(bild, 0, 255).astype(np.uint8)


def pruefen(name, kam, dicke=4.0, kipp=(4.0, -3.0), farbe=(70, 75, 80), speichern=None):
    teil, soll = testteil()
    foto = rendern(teil, dicke, kam, kipp, farbe=farbe)
    if speichern:
        cv2.imwrite(speichern, foto, [cv2.IMWRITE_JPEG_QUALITY, 92])
    erf = K.erfassen(foto, f35=26.0)
    sc = K.bewertung(erf.entzerrt)
    schw = K.auto_schwelle(sc)
    m = K.maske(sc, schw)
    lab, teile = K.teile_finden(m)
    roh = K.kontur_polygon(lab, teile[0], score=sc, schwelle=schw)
    ohne = K.bearbeiten(roh, loch_zugabe=0, kreise=True)
    korr = K.perspektive_ausgleichen(roh, erf.kamera, dicke)
    erg = K.bearbeiten(korr, loch_zugabe=0, kreise=True)

    def fehler(p):
        return p.symmetric_difference(teil).area / teil.length

    print(f"\n== {name}")
    print(f"  Kamera geschätzt: x={erf.kamera[0]:.0f} y={erf.kamera[1]:.0f} Höhe={erf.kamera[2]:.0f} mm "
          f"(echt {kam[0]:.0f}/{kam[1]:.0f}/{kam[2]:.0f}), Reproj {erf.reproj_px:.2f}px")
    print(f"  Außenmaß: {erg.breite:.2f} x {erg.hoehe:.2f} mm (Soll 90.00 x 60.00), "
          f"ohne Ausgleich {ohne.breite:.2f} x {ohne.hoehe:.2f}")
    print(f"  mittl. Randabweichung: {fehler(erg.teil):.3f} mm (ohne Ausgleich {fehler(ohne.teil):.3f} mm)")
    kreise = sorted(l.durchmesser for l in erg.loecher if l.art == "Kreis")
    formen = [(round(l.breite, 2), round(l.hoehe, 2)) for l in erg.loecher if l.art == "Form"]
    print(f"  Kreise: {[round(k, 2) for k in kreise]} (Soll 5.00, 8.20), Formen: {formen} (Soll 5 x 20)")
    return fehler(erg.teil), kreise


if __name__ == "__main__":
    ergebnisse = []
    ergebnisse.append(pruefen("Senkrecht, Teil mittig unter Kamera", (105, 140, 380), kipp=(0.5, 0.3),
                              speichern=sys.argv[1] if len(sys.argv) > 1 else None))
    ergebnisse.append(pruefen("Leicht schräg, Kamera versetzt", (140, 170, 350), kipp=(6, -5)))
    ergebnisse.append(pruefen("Nah dran, dickes Teil (8 mm)", (100, 150, 300), dicke=8.0, kipp=(3, 2)))
    ergebnisse.append(pruefen("Helles Teil (hellgrau)", (105, 150, 380), farbe=(185, 190, 195)))
    ergebnisse.append(pruefen("Rotes Teil", (105, 150, 380), farbe=(40, 40, 200)))
    # Zulässig: Randabweichung < 0.15 mm, erkannte Kreise auf 0.2 mm genau
    schlecht = [e for e, k in ergebnisse
                if e > 0.15 or any(min(abs(d - 5.0), abs(d - 8.2)) > 0.2 for d in k)]
    print("\nERGEBNIS:", "OK" if not schlecht else f"{len(schlecht)} Fälle zu ungenau")
    sys.exit(1 if schlecht else 0)
