"""Windows-Oberfläche des Ersatzteil-Scanners (tkinter)."""
import json
import os
import sys
import threading
import traceback
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog

import cv2
import numpy as np
from PIL import Image, ImageTk, ImageDraw

from . import kern as K
from . import vorlage as V

VERSION = "0.1.0"
TITEL = "Ersatzteil-Scanner"

STANDARD = {
    "dicke": 3.0,
    "loch_zugabe": 0.2,
    "aussen_korrektur": 0.0,
    "glaettung": 0.2,
    "ecken_radius": 0.0,
    "kreise": True,
    "perspektive": True,
    "oeffnen": True,
    "druck_faktor": 1.0,
    "ordner_foto": "",
    "ordner_export": "",
}


def _config_pfad():
    basis = os.environ.get("APPDATA") or os.path.join(os.path.expanduser("~"), ".config")
    ordner = os.path.join(basis, "ErsatzteilScanner")
    os.makedirs(ordner, exist_ok=True)
    return os.path.join(ordner, "einstellungen.json")


def config_laden():
    cfg = dict(STANDARD)
    try:
        with open(_config_pfad(), encoding="utf-8") as f:
            cfg.update(json.load(f))
    except Exception:
        pass
    return cfg


def config_speichern(cfg):
    try:
        with open(_config_pfad(), "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2, ensure_ascii=False)
    except Exception:
        pass


def _zahl(text, standard):
    try:
        return float(str(text).replace(",", "."))
    except ValueError:
        return standard


def _de(v, stellen=2):
    return f"{v:.{stellen}f}".replace(".", ",")


class App:
    def __init__(self, root):
        self.root = root
        self.cfg = config_laden()
        root.title(f"{TITEL} {VERSION}")
        root.geometry("1280x880")
        root.minsize(900, 600)

        # Zustand
        self.foto_pfad = None
        self.erf = None
        self.score = None
        self.auto_thr = 20.0
        self.lab = None
        self.teile = []
        self.gewaehlt = None
        self.ergebnis = None
        self._timer = None
        self._bild_tk = None
        self._ansicht = None   # (faktor, offset_x, offset_y)

        self._aufbauen()
        self._status("Vorlage ausdrucken, Teil drauflegen, von oben fotografieren und Foto öffnen.")

    # ------------------------------------------------------------------ Aufbau
    def _aufbauen(self):
        style = ttk.Style()
        try:
            style.theme_use("vista" if sys.platform == "win32" else "clam")
        except tk.TclError:
            pass
        style.configure("Kopf.TLabel", font=("Segoe UI", 10, "bold"))
        style.configure("Gross.TButton", padding=6)

        menue = tk.Menu(self.root)
        datei = tk.Menu(menue, tearoff=0)
        datei.add_command(label="Foto öffnen…", command=self.foto_oeffnen, accelerator="Strg+O")
        datei.add_command(label="Marker-Vorlage speichern…", command=self.vorlage_speichern)
        datei.add_separator()
        datei.add_command(label="Als 3MF speichern…", command=lambda: self.exportieren(".3mf"))
        datei.add_command(label="Als STL speichern…", command=lambda: self.exportieren(".stl"))
        datei.add_separator()
        datei.add_command(label="Beenden", command=self.root.destroy)
        menue.add_cascade(label="Datei", menu=datei)
        einst = tk.Menu(menue, tearoff=0)
        einst.add_command(label="Druckkorrektur (Kontrollstrecke)…", command=self.druckkorrektur)
        einst.add_command(label="Alle Einstellungen zurücksetzen", command=self.zuruecksetzen)
        menue.add_cascade(label="Einstellungen", menu=einst)
        hilfe = tk.Menu(menue, tearoff=0)
        hilfe.add_command(label="Tipps für gute Fotos", command=self.tipps)
        hilfe.add_command(label="Über", command=lambda: messagebox.showinfo(
            TITEL, f"{TITEL} {VERSION}\nAus Fotos druckfertige Ersatzteile (STL/3MF)."))
        menue.add_cascade(label="Hilfe", menu=hilfe)
        self.root.config(menu=menue)
        self.root.bind("<Control-o>", lambda e: self.foto_oeffnen())

        haupt = ttk.Frame(self.root)
        haupt.pack(fill="both", expand=True)

        links = ttk.Frame(haupt, padding=10, width=360)
        links.pack(side="left", fill="y")
        links.pack_propagate(False)

        rechts = ttk.Frame(haupt)
        rechts.pack(side="left", fill="both", expand=True)
        self.canvas = tk.Canvas(rechts, bg="#2b2b2b", highlightthickness=0, cursor="crosshair")
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda e: self._zeichnen())
        self.canvas.bind("<Button-1>", self._klick)

        self.statuszeile = ttk.Label(self.root, anchor="w", padding=(10, 4), relief="sunken")
        self.statuszeile.pack(side="bottom", fill="x")

        # 1 + 2
        ttk.Label(links, text="1. Vorlage & Foto", style="Kopf.TLabel").pack(anchor="w")
        ttk.Button(links, text="Marker-Vorlage speichern (PDF)…",
                   command=self.vorlage_speichern).pack(fill="x", pady=(4, 2))
        ttk.Button(links, text="Foto öffnen…", style="Gross.TButton",
                   command=self.foto_oeffnen).pack(fill="x", pady=2)

        # 3 Einstellungen
        ttk.Separator(links).pack(fill="x", pady=8)
        ttk.Label(links, text="2. Teil", style="Kopf.TLabel").pack(anchor="w")
        raster = ttk.Frame(links)
        raster.pack(fill="x", pady=4)
        self.var = {}

        def feld(zeile, text, key, von, bis, schritt, hilfe=""):
            ttk.Label(raster, text=text).grid(row=zeile, column=0, sticky="w", pady=2)
            v = tk.StringVar(value=_de(self.cfg[key], 2 if schritt < 0.1 else 1))
            sp = ttk.Spinbox(raster, from_=von, to=bis, increment=schritt, textvariable=v, width=8,
                             command=self._geaendert)
            sp.grid(row=zeile, column=1, sticky="e", padx=(6, 0))
            sp.bind("<KeyRelease>", lambda e: self._geaendert())
            sp.bind("<FocusOut>", lambda e: self._geaendert())
            ttk.Label(raster, text="mm").grid(row=zeile, column=2, sticky="w", padx=(3, 0))
            self.var[key] = v

        feld(0, "Dicke des Teils", "dicke", 0.2, 200, 0.1)
        raster.columnconfigure(0, weight=1)

        rs = ttk.Frame(links)
        rs.pack(fill="x", pady=(6, 0))
        ttk.Label(rs, text="Erkennungsschwelle").pack(side="left")
        ttk.Button(rs, text="Auto", width=6, command=self._schwelle_auto).pack(side="right")
        self.thr_var = tk.DoubleVar(value=20)
        self.thr_scale = ttk.Scale(links, from_=3, to=90, variable=self.thr_var,
                                   command=lambda e: self._geaendert(schwelle=True))
        self.thr_scale.pack(fill="x")
        ttk.Label(links, text="Links = mehr erkennen, rechts = weniger (z. B. Schatten)",
                  foreground="#666", wraplength=330).pack(anchor="w")

        ttk.Separator(links).pack(fill="x", pady=8)
        ttk.Label(links, text="3. Passung", style="Kopf.TLabel").pack(anchor="w")
        raster = ttk.Frame(links)
        raster.pack(fill="x", pady=4)
        raster.columnconfigure(0, weight=1)
        feld(0, "Lochzugabe (Ø)", "loch_zugabe", -2, 5, 0.05)
        feld(1, "Außenmaß-Korrektur", "aussen_korrektur", -5, 5, 0.05)
        feld(2, "Glättung", "glaettung", 0, 2, 0.05)
        feld(3, "Außenecken abrunden", "ecken_radius", 0, 20, 0.5)

        self.var_kreise = tk.BooleanVar(value=self.cfg["kreise"])
        self.var_persp = tk.BooleanVar(value=self.cfg["perspektive"])
        ttk.Checkbutton(links, text="Runde Löcher als exakte Kreise", variable=self.var_kreise,
                        command=self._geaendert).pack(anchor="w")
        ttk.Checkbutton(links, text="Perspektive durch Teiledicke ausgleichen",
                        variable=self.var_persp, command=self._geaendert).pack(anchor="w")

        ttk.Separator(links).pack(fill="x", pady=8)
        ttk.Label(links, text="4. Speichern", style="Kopf.TLabel").pack(anchor="w")
        knoepfe = ttk.Frame(links)
        knoepfe.pack(fill="x", pady=4)
        ttk.Button(knoepfe, text="3MF speichern…", style="Gross.TButton",
                   command=lambda: self.exportieren(".3mf")).pack(side="left", expand=True, fill="x")
        ttk.Button(knoepfe, text="STL speichern…", style="Gross.TButton",
                   command=lambda: self.exportieren(".stl")).pack(side="left", expand=True, fill="x",
                                                                    padx=(4, 0))
        self.var_oeffnen = tk.BooleanVar(value=self.cfg["oeffnen"])
        ttk.Checkbutton(links, text="Danach öffnen (z. B. in Bambu Studio)",
                        variable=self.var_oeffnen).pack(anchor="w")

        ttk.Separator(links).pack(fill="x", pady=8)
        self.info = tk.Text(links, height=10, wrap="word", relief="flat", bg=self.root.cget("bg"),
                            font=("Segoe UI", 9))
        self.info.pack(fill="both", expand=True)
        self.info.configure(state="disabled")

    # ------------------------------------------------------------------ Hilfen
    def _status(self, text):
        self.statuszeile.configure(text=text)

    def _info(self, text):
        self.info.configure(state="normal")
        self.info.delete("1.0", "end")
        self.info.insert("1.0", text)
        self.info.configure(state="disabled")

    def _werte(self):
        g = {k: _zahl(v.get(), STANDARD[k]) for k, v in self.var.items()}
        g["kreise"] = self.var_kreise.get()
        g["perspektive"] = self.var_persp.get()
        return g

    def _einstellungen_merken(self):
        self.cfg.update(self._werte())
        self.cfg["oeffnen"] = self.var_oeffnen.get()
        config_speichern(self.cfg)

    # ------------------------------------------------------------------ Aktionen
    def vorlage_speichern(self):
        pfad = filedialog.asksaveasfilename(
            title="Marker-Vorlage speichern", defaultextension=".pdf",
            initialfile="Ersatzteil-Scanner Vorlage A4.pdf",
            filetypes=[("PDF", "*.pdf"), ("PNG", "*.png")])
        if not pfad:
            return
        try:
            V.vorlage_speichern(pfad)
        except Exception as e:
            messagebox.showerror(TITEL, f"Vorlage konnte nicht gespeichert werden:\n{e}")
            return
        if messagebox.askyesno(TITEL, "Vorlage gespeichert.\n\nWichtig: In Originalgröße "
                               "(„Tatsächliche Größe“ / 100 %) drucken.\n\nJetzt öffnen?"):
            self._oeffnen(pfad)

    def foto_oeffnen(self):
        pfad = filedialog.askopenfilename(
            title="Foto öffnen", initialdir=self.cfg.get("ordner_foto") or None,
            filetypes=[("Fotos", "*.jpg *.jpeg *.png *.heic *.heif *.bmp *.tif *.tiff"),
                       ("Alle Dateien", "*.*")])
        if not pfad:
            return
        self.cfg["ordner_foto"] = os.path.dirname(pfad)
        self.foto_pfad = pfad
        self._status("Foto wird ausgewertet …")
        self.root.configure(cursor="watch")
        faktor = self.cfg.get("druck_faktor", 1.0)
        threading.Thread(target=self._laden_thread, args=(pfad, faktor), daemon=True).start()

    def _laden_thread(self, pfad, faktor):
        try:
            bgr, f35 = K.foto_laden(pfad)
            erf = K.erfassen(bgr, f35=f35, druck_faktor=faktor)
            score = K.bewertung(erf.entzerrt)
            thr = K.auto_schwelle(score)
            self.root.after(0, self._geladen, erf, score, thr, None)
        except Exception as e:
            fehler = str(e) if isinstance(e, ValueError) else f"{e}\n\n{traceback.format_exc()}"
            self.root.after(0, self._geladen, None, None, None, fehler)

    def _geladen(self, erf, score, thr, fehler):
        self.root.configure(cursor="")
        if fehler:
            self._status("Foto konnte nicht ausgewertet werden.")
            messagebox.showerror(TITEL, fehler)
            return
        self.erf, self.score, self.auto_thr = erf, score, thr
        self.thr_var.set(thr)
        self.gewaehlt = None
        self._maske_neu()
        self._status(f"{os.path.basename(self.foto_pfad)} – Teil anklicken, falls mehrere erkannt wurden.")

    def _schwelle_auto(self):
        self.thr_var.set(self.auto_thr)
        self._geaendert(schwelle=True)

    def _geaendert(self, schwelle=False):
        if self._timer:
            self.root.after_cancel(self._timer)
        self._timer = self.root.after(250, lambda: self._maske_neu() if schwelle else self._berechnen())

    def _maske_neu(self):
        if self.score is None:
            return
        m = K.maske(self.score, self.thr_var.get())
        self.lab, self.teile = K.teile_finden(m)
        if self.gewaehlt not in self.teile:
            self.gewaehlt = self.teile[0] if self.teile else None
        self._berechnen()

    def _berechnen(self):
        self._timer = None
        if self.erf is None:
            return
        self.ergebnis = None
        if self.gewaehlt is None:
            self._info("Kein Teil erkannt. Erkennungsschwelle nach links schieben.")
            self._zeichnen()
            return
        w = self._werte()
        try:
            roh = K.kontur_polygon(self.lab, self.gewaehlt, self.cfg.get("druck_faktor", 1.0),
                                   score=self.score, schwelle=self.thr_var.get())
            if w["perspektive"]:
                roh = K.perspektive_ausgleichen(roh, self.erf.kamera, w["dicke"])
            self.ergebnis = K.bearbeiten(roh, glaettung=w["glaettung"], kreise=w["kreise"],
                                         loch_zugabe=w["loch_zugabe"],
                                         aussen_korrektur=w["aussen_korrektur"],
                                         ecken_radius=w["ecken_radius"])
        except Exception as e:
            self._info(f"Fehler bei der Berechnung:\n{e}")
            self._zeichnen()
            return
        self._info_aktualisieren()
        self._zeichnen()
        self._einstellungen_merken()

    def _info_aktualisieren(self):
        e, erf = self.ergebnis, self.erf
        z = []
        z.append(f"Größe: {_de(e.breite)} × {_de(e.hoehe)} mm")
        z.append(f"Dicke: {_de(self._werte()['dicke'])} mm")
        kreise = [l for l in e.loecher if l.art == "Kreis"]
        formen = [l for l in e.loecher if l.art == "Form"]
        if kreise:
            z.append("")
            z.append("Runde Löcher (gemessen):")
            for i, l in enumerate(sorted(kreise, key=lambda l: l.durchmesser), 1):
                z.append(f"  Ø {_de(l.durchmesser)} mm")
        if formen:
            z.append("")
            z.append("Andere Ausschnitte:")
            for l in formen:
                z.append(f"  {_de(l.breite, 1)} × {_de(l.hoehe, 1)} mm")
        z.append("")
        z.append(f"Marker erkannt: {len(erf.marker_ids)} von 4")
        z.append(f"Kamerahöhe geschätzt: {erf.kamera[2]:.0f} mm")
        if len(self.teile) > 1:
            z.append(f"{len(self.teile)} Teile erkannt – gewünschtes anklicken.")
        for h in erf.hinweise + e.hinweise:
            z.append("⚠ " + h)
        x0, y0, x1, y1 = [v * self.cfg.get("druck_faktor", 1.0) for v in V.ARBEIT]
        bx0, by0, bx1, by1 = e.teil.bounds
        if bx0 < x0 + 0.5 or by0 < y0 + 0.5 or bx1 > x1 - 0.5 or by1 > y1 - 0.5:
            z.append("⚠ Das Teil berührt den Rand des Arbeitsbereichs – es könnte abgeschnitten sein.")
        self._info("\n".join(z))

    def _klick(self, ev):
        if self.lab is None or not self._ansicht:
            return
        f, ox, oy = self._ansicht
        x = int((ev.x - ox) / f)
        y = int((ev.y - oy) / f)
        h, w = self.lab.shape
        if 0 <= x < w and 0 <= y < h:
            # in kleiner Umgebung suchen, damit auch schmale Teile treffbar sind
            r = 15
            fenster = self.lab[max(0, y - r):y + r, max(0, x - r):x + r]
            werte = [v for v in np.unique(fenster) if v in self.teile]
            if werte:
                self.gewaehlt = int(werte[0]) if self.lab[y, x] not in self.teile else int(self.lab[y, x])
                self._berechnen()

    # ------------------------------------------------------------------ Zeichnen
    def _zeichnen(self):
        c = self.canvas
        c.delete("all")
        cw, ch = max(c.winfo_width(), 10), max(c.winfo_height(), 10)
        if self.erf is None:
            c.create_text(cw / 2, ch / 2, fill="#bbbbbb", font=("Segoe UI", 13), justify="center",
                          text="1. Marker-Vorlage in Originalgröße ausdrucken\n"
                               "2. Teil in den Arbeitsbereich legen\n"
                               "3. Von oben fotografieren (alle 4 Marker sichtbar)\n"
                               "4. Foto öffnen")
            return
        img = self.erf.entzerrt
        h, w = img.shape[:2]
        f = min((cw - 20) / w, (ch - 20) / h)
        nw, nh = max(1, int(w * f)), max(1, int(h * f))
        ox, oy = (cw - nw) // 2, (ch - nh) // 2
        self._ansicht = (f, ox, oy)

        rgb = cv2.cvtColor(cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        basis = Image.fromarray(rgb).convert("RGBA")
        over = Image.new("RGBA", basis.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(over)
        faktor = self.cfg.get("druck_faktor", 1.0)
        x0, y0 = V.ARBEIT[0] * faktor, V.ARBEIT[1] * faktor
        s = K.AUFLOESUNG * f

        def p(pt):
            return ((pt[0] - x0) * s, (pt[1] - y0) * s)

        # andere Teile grau umranden
        if self.lab is not None:
            klein = cv2.resize(self.lab.astype(np.int32).astype(np.float32), (nw, nh),
                               interpolation=cv2.INTER_NEAREST).astype(np.int32)
            for t in self.teile:
                if t == self.gewaehlt:
                    continue
                mk = (klein == t).astype(np.uint8)
                ks, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for k in ks:
                    if len(k) >= 2:
                        d.line([tuple(q) for q in k.reshape(-1, 2)] + [tuple(k[0][0])],
                               fill=(255, 200, 0, 220), width=2)

        e = self.ergebnis
        if e is not None:
            aussen = [p(q) for q in e.teil.exterior.coords]
            d.polygon(aussen, fill=(0, 200, 90, 70))
            for ring in e.teil.interiors:
                d.polygon([p(q) for q in ring.coords], fill=(0, 0, 0, 0))
            d.line(aussen, fill=(0, 230, 100, 255), width=2)
            for ring in e.teil.interiors:
                d.line([p(q) for q in ring.coords], fill=(255, 70, 70, 255), width=2)
            basis = Image.alpha_composite(basis, over)
            d = ImageDraw.Draw(basis)
            schrift = V._schrift(14)
            for l in e.loecher:
                if l.art == "Kreis":
                    mx, my = p(l.mitte)
                    d.text((mx, my), f"Ø{_de(l.durchmesser, 1)}", fill=(255, 255, 255, 255),
                           anchor="mm", stroke_width=2, stroke_fill=(0, 0, 0, 255), font=schrift)
            bx0, by0, bx1, by1 = e.teil.bounds
            a, b = p((bx0, by1)), p((bx1, by1))
            d.text(((a[0] + b[0]) / 2, a[1] + 16), f"{_de(e.breite, 1)} mm", fill=(255, 255, 255, 255),
                   anchor="mm", stroke_width=2, stroke_fill=(0, 0, 0, 255), font=schrift)
            a, b = p((bx1, by0)), p((bx1, by1))
            d.text((a[0] + 10, (a[1] + b[1]) / 2), f"{_de(e.hoehe, 1)} mm", fill=(255, 255, 255, 255),
                   anchor="lm", stroke_width=2, stroke_fill=(0, 0, 0, 255), font=schrift)
        else:
            basis = Image.alpha_composite(basis, over)

        self._bild_tk = ImageTk.PhotoImage(basis.convert("RGB"))
        c.create_image(ox, oy, image=self._bild_tk, anchor="nw")

    # ------------------------------------------------------------------ Export
    def exportieren(self, endung):
        if self.ergebnis is None:
            messagebox.showinfo(TITEL, "Bitte zuerst ein Foto öffnen, auf dem ein Teil erkannt wird.")
            return
        name = os.path.splitext(os.path.basename(self.foto_pfad or "Ersatzteil"))[0]
        pfad = filedialog.asksaveasfilename(
            title="Modell speichern", defaultextension=endung,
            initialdir=self.cfg.get("ordner_export") or self.cfg.get("ordner_foto") or None,
            initialfile=f"{name}{endung}",
            filetypes=[("3MF", "*.3mf")] if endung == ".3mf" else [("STL", "*.stl")])
        if not pfad:
            return
        self.cfg["ordner_export"] = os.path.dirname(pfad)
        try:
            mesh = K.exportieren(self.ergebnis.teil, self._werte()["dicke"], pfad)
        except Exception as e:
            messagebox.showerror(TITEL, f"Speichern fehlgeschlagen:\n{e}")
            return
        self._einstellungen_merken()
        self._status(f"Gespeichert: {pfad}  ({len(mesh.faces)} Dreiecke)")
        if self.var_oeffnen.get():
            self._oeffnen(pfad)

    def _oeffnen(self, pfad):
        try:
            if sys.platform == "win32":
                os.startfile(pfad)  # noqa
            elif sys.platform == "darwin":
                os.system(f'open "{pfad}"')
            else:
                os.system(f'xdg-open "{pfad}" >/dev/null 2>&1 &')
        except Exception as e:
            messagebox.showwarning(TITEL, f"Datei gespeichert, konnte aber nicht geöffnet werden:\n{e}")

    # ------------------------------------------------------------------ Einstellungen
    def druckkorrektur(self):
        akt = self.cfg.get("druck_faktor", 1.0) * 100
        wert = simpledialog.askstring(
            TITEL, "Miss die Kontrollstrecke unten auf der ausgedruckten Vorlage\n"
                   "(soll genau 100 mm sein) und trage den gemessenen Wert ein:",
            initialvalue=_de(akt, 1), parent=self.root)
        if wert is None:
            return
        v = _zahl(wert, 0)
        if not 90 <= v <= 110:
            messagebox.showerror(TITEL, "Bitte einen Wert zwischen 90 und 110 mm eintragen.\n"
                                        "Weicht der Druck stärker ab, mit 100 % neu drucken.")
            return
        self.cfg["druck_faktor"] = v / 100.0
        config_speichern(self.cfg)
        if self.foto_pfad:
            pfad = self.foto_pfad
            self.root.configure(cursor="watch")
            self._status("Foto wird mit neuer Druckkorrektur ausgewertet …")
            threading.Thread(target=self._laden_thread, args=(pfad, self.cfg["druck_faktor"]),
                             daemon=True).start()

    def zuruecksetzen(self):
        if not messagebox.askyesno(TITEL, "Alle Einstellungen (auch die Druckkorrektur) zurücksetzen?"):
            return
        self.cfg = dict(STANDARD)
        config_speichern(self.cfg)
        for k, v in self.var.items():
            v.set(_de(STANDARD[k], 2))
        self.var_kreise.set(True)
        self.var_persp.set(True)
        self.var_oeffnen.set(True)
        self._berechnen()

    def tipps(self):
        messagebox.showinfo(TITEL, (
            "So wird das Ergebnis genau:\n\n"
            "• Vorlage mit „Tatsächliche Größe / 100 %“ drucken und die Kontrollstrecke nachmessen "
            "(Menü Einstellungen → Druckkorrektur).\n"
            "• Blatt ganz flach auf den Tisch legen.\n"
            "• Handy möglichst senkrecht über das Teil halten, ca. 40–50 cm Abstand, "
            "am besten mit 2×-Zoom – so wird die Perspektive kleiner.\n"
            "• Gleichmäßiges Licht, kein Blitz, wenig Schatten (z. B. am Fenster ohne direkte Sonne).\n"
            "• Teil so legen, dass die flachste Seite unten liegt.\n"
            "• Helle oder weiße Teile: Vorlage auf farbiges Papier drucken – dann hebt sich das Teil ab.\n"
            "• Die Dicke mit dem Messschieber messen und eintragen.\n"
            "• Erst einen Probedruck machen und Lochzugabe/Außenkorrektur an deinen Drucker anpassen."))


def main():
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
