# Ersatzteil-Scanner

Aus einem Handyfoto ein druckfertiges Ersatzteil (STL/3MF) – für flache Teile wie
Halter, Abdeckungen, Platten, Dichtungen und Distanzstücke.

## So geht's

1. **Vorlage drucken:** Im Programm „Marker-Vorlage speichern (PDF)…“ und auf A4 mit
   **„Tatsächliche Größe / 100 %“** drucken.
2. **Kontrollstrecke messen:** Die Linie unten auf dem Blatt ist genau 100 mm lang.
   Nachmessen und unter *Einstellungen → Druckkorrektur* eintragen (einmalig pro Drucker).
3. **Fotografieren:** Teil mit der flachsten Seite nach unten zwischen die Ecken legen,
   Handy möglichst senkrecht darüber halten, alle 4 Marker müssen drauf sein.
4. **Foto öffnen:** JPG, PNG und iPhone-HEIC werden unterstützt.
5. **Dicke eintragen** (mit dem Messschieber gemessen) und Passung einstellen.
6. **Als 3MF oder STL speichern** – öffnet sich auf Wunsch direkt in Bambu Studio.

## Einstellungen

| Einstellung | Bedeutung |
|---|---|
| Dicke des Teils | Höhe der Extrusion. Wird auch für den Perspektiv-Ausgleich gebraucht. |
| Erkennungsschwelle | Wie stark sich ein Pixel vom Papier unterscheiden muss. Auto passt meistens. |
| Lochzugabe (Ø) | Löcher werden um diesen Wert im Durchmesser größer – damit Schrauben passen. Standard 0,2 mm. |
| Außenmaß-Korrektur | Außenkontur rundum größer (+) oder kleiner (−). |
| Glättung | Entfernt Pixelrauschen an den Kanten. |
| Außenecken abrunden | Rundet Außenecken mit diesem Radius ab. |
| Runde Löcher als exakte Kreise | Erkannte Bohrungen werden durch perfekte Kreise ersetzt. |
| Perspektive ausgleichen | Bei dicken Teilen sieht die Oberkante auf dem Foto größer aus. Das Programm schätzt die Kameraposition aus den Markern und rechnet das heraus. |

## Genauigkeit

Mit simulierten Fotos (12 MP, 30–40 cm Abstand, 4–8 mm dicke Teile) liegt die mittlere
Randabweichung bei etwa 0,05–0,1 mm, Bohrungen werden auf etwa ±0,1 mm erkannt.
Echte Fotos hängen stark von Licht, Schärfe und Druckgenauigkeit der Vorlage ab –
immer erst einen Probedruck machen.

**Tipps:** 2×-Zoom aus ca. 40–50 cm Abstand, gleichmäßiges Licht ohne Blitz,
helle Teile auf farbig gedruckter Vorlage fotografieren.

## Entwicklung

```
pip install -r requirements.txt
python main.py                      # Programm starten
python -m tests.test_simuliert      # Genauigkeitstest mit simulierten Fotos
```

Bei jedem Push auf `main` baut GitHub automatisch die Windows-EXE und stellt sie unter
*Releases → aktuell* zum Download bereit.
