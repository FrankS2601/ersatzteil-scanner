"""Startpunkt für den Ersatzteil-Scanner."""
import sys


def selbsttest():
    """Prüft, ob alle Bausteine im fertigen Programm vorhanden sind (für den automatischen Build)."""
    import os
    import tempfile
    import cv2
    from shapely.geometry import Point
    from scanner import kern as K, vorlage as V

    img = cv2.cvtColor(__import__("numpy").asarray(V.vorlage_bild(dpi=127)), cv2.COLOR_GRAY2BGR)
    assert len(K.marker_finden(img)) == 4, "Marker nicht erkannt"
    teil = Point(50, 50).buffer(20).difference(Point(50, 50).buffer(3))
    with tempfile.TemporaryDirectory() as d:
        for endung in (".3mf", ".stl"):
            pfad = os.path.join(d, "test" + endung)
            K.exportieren(teil, 3.0, pfad)
            assert os.path.getsize(pfad) > 0
    if K.pillow_heif is None:
        raise RuntimeError("HEIC-Unterstützung fehlt")
    return 0


if __name__ == "__main__":
    if "--selbsttest" in sys.argv:
        try:
            sys.exit(selbsttest())
        except Exception as e:  # Fehlercode für den Build
            with open("selbsttest-fehler.txt", "w", encoding="utf-8") as f:
                f.write(repr(e))
            sys.exit(1)
    from scanner.gui import main
    main()
