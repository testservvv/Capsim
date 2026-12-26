# -*- coding: utf-8 -*-
"""
Capsim — Übersetzungstabelle der GUI (Englisch/Deutsch)
=======================================================

Alle sichtbaren Texte der Streamlit-Oberfläche liegen hier als
``{schlüssel: {"en": ..., "de": ...}}``. Platzhalter werden per
``str.format(**kwargs)`` gefüllt.

WICHTIG — Projektkompatibilität: Die kanonischen WERTE der Auswahl-
Widgets (Architektur, Material, Lochposition, axialer Körper) bleiben
die deutschen Bestandsschlüssel aus app.py. Projektdateien speichern
IMMER den kanonischen Wert; die Anzeige übersetzt ``format_func`` über
``LABEL_TR``. Dadurch sind Projekte zwischen beiden Sprachen (und mit
allen älteren Versionen) voll austauschbar.
"""

TR = {
    # ------------------------- Seite / Kopf -----------------------------
    "page_title": {
        "en": "Capsim — Capsule Simulation",
        "de": "Capsim — Kapselsimulation",
    },
    "app_title": {
        "en": "Condenser Microphone Capsule — Simulation",
        "de": "Kondensatormikrofonkapsel — Simulation",
    },
    "app_caption": {
        "en": "Electroacoustic simulation (network, 2D and 3D field models) "
              "· 10 Hz – 25 kHz",
        "de": "Elektroakustische Simulation (Netzwerk-, 2D- und "
              "3D-Feldmodell) · 10 Hz – 25 kHz",
    },
    "sidebar_caption": {
        "en": "Simulation of a condenser microphone capsule",
        "de": "Simulation einer Kondensatormikrofonkapsel",
    },
    # In beiden Sprachen IDENTISCH: das Label geht in die Widget-Identität
    # ein; ein sprachabhängiges Label würde den Umschalter bei jedem
    # Wechsel als neues Widget erscheinen lassen.
    "lang_label": {
        "en": "🌐 Language / Sprache",
        "de": "🌐 Language / Sprache",
    },

    # ------------------------- Projekt ----------------------------------
    "exp_project": {"en": "📁 Project", "de": "📁 Projekt"},
    "upload_label": {
        "en": "Load project (.json)",
        "de": "Projekt laden (.json)",
    },
    "save_btn": {
        "en": "💾 Save project (.json)",
        "de": "💾 Projekt speichern (.json)",
    },
    "project_filename": {
        "en": "capsim_project.json",
        "de": "capsim_projekt.json",
    },
    "load_ok": {
        "en": "Project loaded — {n} parameters applied.",
        "de": "Projekt geladen — {n} Parameter übernommen.",
    },
    "load_rings_cut": {
        "en": "**Only the first {max} pitch circles of “{typ}” were "
              "applied** ({n} in the file) — the capsule computed here "
              "has fewer holes than the project.",
        "de": "**Von „{typ}“ wurden nur die ersten {max} Lochkreise "
              "übernommen** ({n} in der Datei) — die hier gerechnete "
              "Kapsel hat weniger Löcher als das Projekt.",
    },
    "lbl_example": {
        "en": "Example project",
        "de": "Beispielprojekt",
    },
    "example_placeholder": {
        "en": "Choose …",
        "de": "Auswählen …",
    },
    "btn_example": {
        "en": "📂 Load example",
        "de": "📂 Beispiel laden",
    },
    "btn_default": {
        "en": "↩️ Restore default model",
        "de": "↩️ Voreinstellung wiederherstellen",
    },
    "help_default": {
        "en": "Back to the model the app starts with (K67, 45 µm backplate "
              "gap, fine 3D field model). Its results are stored, so they "
              "appear at once.",
        "de": "Zurück zu dem Modell, mit dem die App startet (K67, 45 µm "
              "Zwischenspalt, feines 3D-Feldmodell). Dessen Ergebnisse sind "
              "gespeichert und erscheinen sofort.",
    },
    "default_done": {
        "en": "Default model restored.",
        "de": "Voreinstellung wiederhergestellt.",
    },
    "lbl_notes": {
        "en": "Notes",
        "de": "Notizen",
    },
    "help_notes": {
        "en": "Free text for sources, assumptions and remarks. Saved in the "
              "project file and shown again when it is loaded.",
        "de": "Freier Text für Quellen, Annahmen und Anmerkungen. Wird in "
              "der Projektdatei gespeichert und beim Laden wieder "
              "angezeigt.",
    },
    "load_unknown": {
        "en": "Ignored unknown entries: {keys} — check the spelling; "
              "missing parameters use their standard value.",
        "de": "Unbekannte Einträge übergangen: {keys} — Schreibweise "
              "prüfen; fehlende Parameter gelten mit ihrem Standardwert.",
    },
    "load_newer": {
        "en": "The file comes from a newer project format (version {v}, "
              "this app reads {eigene}).",
        "de": "Die Datei stammt aus einem neueren Projektformat (Version "
              "{v}, diese App liest {eigene}).",
    },
    "err_no_params": {
        "en": "the file contains no parameters",
        "de": "die Datei enthält keine Parameter",
    },
    "warn_stiff_foil": {
        "en": "⚠️ Stiff foil: the membrane is so stiff in bending that the "
              "membrane model misses the fundamental frequency of the "
              "clamped plate under tension by {pct:+.1f} %. Shape, modes "
              "and compliance are correspondingly uncertain — use a thinner "
              "foil, more tension or a larger diameter.",
        "de": "⚠️ Biegesteife Folie: Die Membran ist so biegesteif, dass "
              "das Membranmodell die Grundfrequenz der eingespannten Platte "
              "unter Zug um {pct:+.1f} % verfehlt. Form, Moden und "
              "Nachgiebigkeit sind entsprechend unsicher — dünnere Folie, "
              "mehr Spannung oder größerer Durchmesser helfen.",
    },
    "warn_holes_overlap": {
        "en": "⚠️ Hole layout: {n} pairs of hole mouths from different "
              "pitch circles overlap (by up to {mm:.2f} mm; positions as in "
              "the 3D solver). The model treats them as separate mouths, "
              "not as one merged opening. Give the circles their real "
              "angles (column 'Angle') or check counts and diameters.",
        "de": "⚠️ Lochlage: {n} Mündungspaare verschiedener Lochkreise "
              "überlappen (bis {mm:.2f} mm; Lage wie im 3D-Löser). Das "
              "Modell rechnet sie als getrennte Mündungen, nicht als eine "
              "gemeinsame Öffnung. Abhilfe: den Kreisen ihre realen Winkel "
              "geben (Spalte „Winkel“) oder Anzahl und Durchmesser prüfen.",
    },
    "warn_cores_aligned": {
        "en": "⚠️ Centre gap: {n} pairs of cores from the two halves overlap "
              "(positions as in the 3D solver). {model} treats them as just "
              "touching, an upper bound for the flow path between the "
              "halves; only the 3D solver resolves the direct passage.",
        "de": "⚠️ Zwischenspalt: {n} Kernpaare beider Hälften überlappen "
              "(Lage wie im 3D-Löser). {model} rechnet sie als sich "
              "berührend, eine obere Schranke des Querwegs zwischen den "
              "Hälften; den direkten Durchtritt löst nur der 3D-Löser.",
    },
    "warn_cores_cells": {
        "en": "⚠️ Centre gap: {n} cores are too many for the position-based "
              "calculation (at most {max}). {model} uses the Škvor cell "
              "instead, which underestimates the flow path between "
              "staggered cores (K67: 26 %).",
        "de": "⚠️ Zwischenspalt: {n} Kerne sind zu viele für die Rechnung "
              "aus den Kernlagen (höchstens {max}). {model} rechnet "
              "stattdessen mit der Škvor-Zelle, die den Querweg versetzter "
              "Kerne unterschätzt (K67: 26 %).",
    },
    "warn_band_fallback": {
        "en": "⚠️ Pitch circles in the 2D model: {grund}, so the 2D field "
              "cannot use the exact ring macro element and computes the "
              "circles as Gaussian bands with the Škvor cell (as up to "
              "cross-check 59). For large holes that overestimated the "
              "film resistance by up to 60 % (B&K 4134). Use the 3D solver "
              "for this layout.",
        "de": "⚠️ Lochkreise im 2D-Modell: {grund}, deshalb kann das "
              "2D-Feld das exakte Lochkreis-Makroelement nicht verwenden "
              "und rechnet die Kreise als Gaußband mit Škvor-Zelle (wie bis "
              "Gegenprobe 59). Bei großen Löchern überschätzte das den "
              "Filmwiderstand um bis zu 60 % (B&K 4134). Für dieses "
              "Bohrbild den 3D-Löser verwenden.",
    },
    "grund_mittelloch_pfosten": {
        "en": "a centre hole sits on the centre post",
        "de": "ein Mittelloch sitzt auf dem Mittenpfosten",
    },
    "grund_mittelloecher": {
        "en": "there is more than one centre hole",
        "de": "es gibt mehr als ein Mittelloch",
    },
    "grund_pfosten": {
        "en": "a pitch circle reaches under the centre post",
        "de": "ein Lochkreis reicht unter den Mittenpfosten",
    },
    "grund_ohne_film": {
        "en": "the holes of a band leave no film area",
        "de": "die Löcher eines Bandes lassen keine Filmfläche frei",
    },
    "grund_scipy": {
        "en": "SciPy is not installed",
        "de": "SciPy ist nicht installiert",
    },
    "grund_sonst": {
        "en": "the ring band could not be set up",
        "de": "das Lochband ließ sich nicht aufbauen",
    },
    "info_holes_edge": {
        "en": "Hole layout: {n} mouths reach up to {mm:.3f} mm beyond the "
              "electrode edge; the model counts only the part on the plate.",
        "de": "Lochlage: {n} Mündungen reichen bis {mm:.3f} mm über den "
              "Elektrodenrand; das Modell rechnet nur den Teil auf der "
              "Platte.",
    },
    "info_holes_post": {
        "en": "Hole layout: {n} mouths reach up to {mm:.3f} mm under the "
              "centre post; the model counts only the part outside it.",
        "de": "Lochlage: {n} Mündungen reichen bis {mm:.3f} mm unter den "
              "Mittenpfosten; das Modell rechnet nur den Teil außerhalb.",
    },
    "err_format": {
        "en": "not a Capsim project file",
        "de": "kein Capsim-Projektformat",
    },
    "err_value": {
        "en": "invalid value for '{key}': {val}",
        "de": "ungültiger Wert für '{key}': {val}",
    },
    "load_fail": {
        "en": "Could not load project: {exc}",
        "de": "Projekt konnte nicht geladen werden: {exc}",
    },
    "clamp_item": {
        "en": "{lbl}: {alt:g} → {neu:g} (range {lo:g} to {hi:g})",
        "de": "{lbl}: {alt:g} → {neu:g} (Bereich {lo:g} bis {hi:g})",
    },
    "warn_clamp": {
        "en": "**Value outside its input range — clamped to the nearest "
              "limit and computed with it:** {items}. The capsule computed "
              "here therefore differs from the loaded project or the "
              "previous input.",
        "de": "**Wert außerhalb seines Eingabebereichs — auf die nächste "
              "Grenze geklemmt und damit gerechnet:** {items}. Die "
              "gerechnete Kapsel weicht deshalb vom geladenen Projekt bzw. "
              "von der vorherigen Eingabe ab.",
    },
    "btn_reset": {
        "en": "🗑️ Set all values to zero",
        "de": "🗑️ Alle Werte auf null setzen",
    },
    "help_reset": {
        "en": "Sets every capsule parameter to zero (or to the smallest "
              "permitted value where zero is not allowed) after a "
              "confirmation step — a blank canvas to design from scratch. "
              "Material, architecture and simulation settings are kept. "
              "Because the empty capsule has no holes, the 3D field model "
              "is switched off and the body model is set to the sphere.",
        "de": "Setzt nach einem Bestätigungsschritt alle Kapselparameter "
              "auf null (bzw. auf den kleinsten zulässigen Wert, wo null "
              "nicht erlaubt ist) — eine leere Leinwand für einen Entwurf "
              "von Grund auf. Material, Architektur und "
              "Simulationseinstellungen bleiben erhalten. Weil die leere "
              "Kapsel keine Löcher hat, wird das 3D-Feldmodell abgeschaltet "
              "und das Körpermodell auf die Kugel gestellt.",
    },
    "reset_confirm": {
        "en": "Really set ALL capsule parameters to zero? The current "
              "values are lost — save the project first if needed.",
        "de": "Wirklich ALLE Kapselparameter auf null setzen? Die "
              "aktuellen Werte gehen verloren — bei Bedarf vorher das "
              "Projekt speichern.",
    },
    "btn_reset_yes": {
        "en": "✔️ Yes, set to zero",
        "de": "✔️ Ja, auf null",
    },
    "btn_reset_no": {
        "en": "✖️ Cancel",
        "de": "✖️ Abbrechen",
    },
    "reset_done": {
        "en": "All capsule parameters set to zero.",
        "de": "Alle Kapselparameter auf null gesetzt.",
    },

    # ------------------------- Membran ----------------------------------
    "exp_membrane": {"en": "Membrane", "de": "Membran"},
    "lbl_material": {"en": "Material", "de": "Material"},
    "lbl_use_fres": {
        "en": "Specify resonance frequency",
        "de": "Resonanzfrequenz vorgeben",
    },
    "help_use_fres": {
        "en": "Disabled: the resonance is computed from tension, bending "
              "stiffness and areal density.",
        "de": "Deaktiviert: Resonanz wird aus Vorspannung, "
              "Biegesteifigkeit und Flächendichte berechnet.",
    },
    "lbl_fres": {
        "en": "Resonance frequency [Hz]",
        "de": "Resonanzfrequenz [Hz]",
    },
    "lbl_mem_dia": {"en": "Diameter [mm]", "de": "Durchmesser [mm]"},
    "lbl_mem_thick": {"en": "Thickness [µm]", "de": "Dicke [µm]"},
    "lbl_mem_tension": {"en": "Tension [N/m]", "de": "Vorspannung [N/m]"},
    "lbl_mem_modes": {
        "en": "Membrane modes (0,m)",
        "de": "Membranmoden (0,m)",
    },
    "help_mem_modes": {
        "en": "Number of axisymmetric Bessel modes J0(x_m·r/a) carried by "
              "the membrane in the 1D/2D path. 1 = fundamental only "
              "(default, the previous behaviour bit-for-bit). Above a few "
              "kHz a real membrane no longer moves like a piston but forms "
              "nodal rings; under uniform pressure load these modes sit in "
              "PARALLEL, with M_A,m = M_A,1·(x_m/x_1)² and "
              "f_m = f_1·x_m/x_1 — no fitted coefficient. The split is "
              "COMPLIANCE-CONSERVING: a membrane's static compliance "
              "πa⁴/(8T) is a fixed number no matter how many modes "
              "describe it (Rayleigh sum Σ1/x_m⁴ = 1/32), so all branch "
              "impedances carry the factor Σ(x_1/x_m)⁴. Low-frequency "
              "sensitivity, f_res and pull-in are therefore independent of "
              "this setting; the higher modes make the membrane "
              "acoustically lighter (three modes: factor 0.822) and lift "
              "the TOP OCTAVE. The high-frequency limit approaches the "
              "free-PISTON mass sigma/S from above (1 mode 8/x_1² = "
              "1.383, 3 modes 1.138, 5 modes 1.083) and reaches it exactly "
              "for many modes — that is the exact limit of the modal "
              "series. NOTE: the ~7 kHz saddle is NOT a modal effect "
              "— it does not move (Gegenprobe 28); its cause is the "
              "internal antiresonance, which the real K67 damps via the "
              "rotation of the hole patterns (3D mode). The 3D solver "
              "carries the membranes as full fields anyway and ignores "
              "this setting.",
        "de": "Anzahl der axialsymmetrischen Bessel-Moden "
              "J0(x_m·r/a), die die Membran im 1D/2D-Pfad "
              "führt. 1 = nur Grundmode (Voreinstellung, "
              "bit-für-bit der bisherige Stand). Oberhalb "
              "weniger kHz schwingt eine reale Membran nicht "
              "mehr kolbenförmig, sondern bildet Knotenringe; "
              "bei gleichförmiger Drucklast liegen diese Moden "
              "PARALLEL, mit M_A,m = M_A,1·(x_m/x_1)² und "
              "f_m = f_1·x_m/x_1 — ohne Fit-Koeffizient. Die "
              "Aufteilung ist NACHGIEBIGKEITSERHALTEND: die "
              "statische Nachgiebigkeit einer Membran ist die "
              "feste Zahl πa⁴/(8T), egal mit wie vielen Moden "
              "man sie beschreibt (Rayleigh-Summe "
              "Σ1/x_m⁴ = 1/32) — deshalb tragen alle "
              "Zweigimpedanzen den Faktor Σ(x_1/x_m)⁴. "
              "Tieftonempfindlichkeit, f_res und Pull-in hängen "
              "damit nicht von dieser Einstellung ab; die "
              "höheren Moden machen die Membran akustisch "
              "leichter (drei Moden: Faktor 0,822) und heben "
              "die OBERSTE OKTAVE. Der Hochtongrenzwert nähert "
              "sich von oben der freien KOLBENmasse sigma/S "
              "(1 Mode 8/x_1² = 1,383, 3 Moden 1,138, 5 Moden "
              "1,083) und erreicht sie bei vielen Moden exakt — "
              "das ist der exakte Grenzwert der Modenreihe. "
              "HINWEIS: der ~7-kHz-Sattel ist KEIN Modeneffekt "
              "— er bewegt sich nicht (Gegenprobe 28); seine "
              "Ursache ist die interne Antiresonanz, die die "
              "reale K67 über die Verdrehung der Lochbilder "
              "bedämpft (3D-Modus). Der 3D-Löser führt die "
              "Membranen ohnehin als volle Felder und "
              "ignoriert diese Einstellung.",
    },
    "lbl_center_post": {
        "en": "Center termination ⌀ [mm]",
        "de": "Mittenterminierung ⌀ [mm]",
    },
    "help_center_post": {
        "en": "Diameter of a CENTER TERMINATION — a contact stud or bolt "
              "that pins the middle of the diaphragm. 0 (default) = the "
              "classic edge-clamped circular membrane. A pinned centre "
              "makes the diaphragm an ANNULAR membrane, and that is not a "
              "small correction: the static solution of T∇²w = −p with two "
              "boundaries carries a logarithm, "
              "C_T(ring)/C_T(circle) = 1 − r⁴ + (1−r²)²/ln r with "
              "r = r_i/a, and a logarithm does not vanish like r². A "
              "0.26-mm stud on a 26-mm diaphragm (r = 0.01) already "
              "removes 22 % of the compliance, lifts the fundamental "
              "eigenvalue from 2.4048 to 2.8009 — 16 % more resonance at "
              "the same tension — and raises the pull-in voltage by 18 %. "
              "The peak deflection also moves off centre, to r/a ≈ 0.33. "
              "Everything downstream follows: mass factor, effective "
              "area, mode shapes (ring modes instead of J0), the working "
              "point and spring softening, C0, the squeeze-film profile "
              "and the aperture averaging of the diffraction. Anchored "
              "against J. E. Warren, JASA 58(3), 733–740 (1975), who gives "
              "the critical forcing parameter for circular (0.789) and "
              "annular (1.548 at r = 0.1) membranes (Gegenprobe 45). "
              "The 3D field solver carries them too: its membrane grid "
              "starts at the post edge, and the innermost face — radius 0 "
              "without a post, so silently the axis condition — becomes "
              "the clamped wall (Gegenprobe 47). The bending stiffness of "
              "the foil acts at both clamps as a boundary layer of width "
              "√(D/T), i.e. as clamps moved inwards by that width "
              "(Gegenprobe 62). LIMIT: a foil whose boundary layer takes "
              "up more than a quarter of the membrane width is a plate, "
              "not a membrane, and is rejected.",
        "de": "Durchmesser einer MITTENTERMINIERUNG — Kontaktstift "
              "oder Bolzen, der die Membranmitte festlegt. 0 "
              "(Voreinstellung) = klassische randgespannte "
              "Kreismembran. Eine festgelegte Mitte macht die "
              "Membran zur RINGMEMBRAN, und das ist kein kleiner "
              "Korrekturterm: die statische Lösung von T∇²w = −p "
              "mit zwei Rändern enthält einen Logarithmus, "
              "C_T(Ring)/C_T(Kreis) = 1 − r⁴ + (1−r²)²/ln r mit "
              "r = r_i/a, und ein Logarithmus verschwindet nicht "
              "wie r². Ein 0,26-mm-Stift auf einer 26-mm-Membran "
              "(r = 0,01) nimmt schon 22 % der Nachgiebigkeit "
              "weg, hebt den Grundmoden-Eigenwert von 2,4048 auf "
              "2,8009 — bei gleicher Vorspannung 16 % mehr "
              "Resonanz — und die Pull-in-Spannung um 18 %. Das "
              "Auslenkungsmaximum wandert außerdem aus der Mitte "
              "heraus, auf r/a ≈ 0,33. Alles Weitere folgt: "
              "Massenfaktor, wirksame Fläche, Modenformen "
              "(Ringmoden statt J0), Arbeitspunkt und "
              "Feder-Erweichung, C0, das Spaltfilmprofil und die "
              "Aperturmittelung der Beugung. Verankert an "
              "J. E. Warren, JASA 58(3), 733–740 (1975), der den "
              "kritischen Antriebsparameter für Kreis- (0,789) "
              "und Ringmembran (1,548 bei r = 0,1) angibt "
              "(Gegenprobe 45). Der 3D-Feldlöser führt sie "
              "ebenfalls: sein Membrangitter beginnt am "
              "Pfostenrand, und die innerste Fläche — ohne "
              "Pfosten mit Radius 0, also stillschweigend die "
              "Achsenbedingung — wird zur eingespannten Wand "
              "(Gegenprobe 47). Die Biegesteifigkeit der Folie "
              "wirkt an beiden Einspannungen als Randschicht der "
              "Breite √(D/T), also wie um diese Breite nach innen "
              "versetzte Ränder (Gegenprobe 62). GRENZE: eine Folie, "
              "deren Randschicht mehr als ein Viertel der "
              "Membranbreite einnimmt, ist eine Platte, keine "
              "Membran, und wird abgewiesen.",
    },
    "lbl_modal_source": {
        "en": "Mode-dependent source pressure",
        "de": "Modenabhängiger Quelldruck",
    },
    "help_modal_source": {
        "en": "Off (default) drives every membrane mode with one common "
              "scalar pressure. On gives each mode its own Galerkin "
              "projection <p_f·psi_0m>, the physically correct drive. "
              "Because the modes sit in parallel at the same gap node, "
              "this collapses EXACTLY to one equivalent source "
              "p_eff = Sum Y_m p_m / Sum Y_m — no approximation, no fitted "
              "coefficient. Two paths differ: WITH diffraction the chain "
              "already carries the fundamental's projection, so only the "
              "ratio p_m/p_1 enters (factor exactly 1 for a single mode). "
              "WITHOUT diffraction the chain carries a uniform pressure "
              "and knows no aperture effect at all, so D_m enters in "
              "absolute terms — there the switch matters even with one "
              "mode. Effect measured against two independent published "
              "references at OFF-AXIS incidence: against the FEM curve at "
              "grazing incidence the RMS deviation above 5 kHz drops from "
              "14.1 to 7.3 dB with three modes and 6.4 dB with five "
              "(Gegenprobe 34); against Grinnip's computed curves the "
              "deviation drops from 3.9 to 2.5 dB at 90 deg and from 3.1 "
              "to 1.8 dB at 180 deg (Gegenprobe 43). On axis nothing "
              "changes — the effect scales with k·a·sin(theta). "
              "Convergence over the mode count is monotone in both cases, "
              "so more modes are simply better; the cost is one extra "
              "branch per mode. (Until the weighting was made consistent "
              "with the network in Gegenprobe 43 it was not: branch 4 was "
              "practically undamped there and five modes came out worse "
              "than three.) The 3D solver carries the membranes as full "
              "fields. With the BEM body it always uses the real pressure "
              "distribution and ignores this setting (Gegenprobe 88); "
              "with the other bodies the setting still scales the source "
              "slightly.",
        "de": "Aus (Voreinstellung) treibt alle Membranmoden "
              "mit einem gemeinsamen skalaren Druck. Ein gibt "
              "jeder Mode ihre eigene Galerkin-Projektion "
              "<p_f·psi_0m> — den physikalisch richtigen "
              "Antrieb. Da die Moden parallel am selben "
              "Spaltknoten liegen, lässt sich das EXAKT zu "
              "einer Ersatzquelle p_eff = Σ Y_m p_m / Σ Y_m "
              "zusammenziehen: keine Näherung, kein "
              "Fit-Koeffizient. Zwei Pfade sind zu "
              "unterscheiden: MIT Beugung trägt die Kette "
              "bereits die Projektion der Grundmode, dort geht "
              "nur das Verhältnis p_m/p_1 ein (bei einer Mode "
              "exakt 1). OHNE Beugung führt die Kette einen "
              "uniformen Druck und kennt gar keinen "
              "Aperturfaktor, dort geht D_m absolut ein — "
              "hier wirkt der Schalter also schon bei einer "
              "Mode. Wirkung, gegen eine veröffentlichte "
              "FEM-Referenz bei STREIFENDEM Einfall gemessen: "
              "Mode. Wirkung, an zwei unabhängigen "
              "veröffentlichten Referenzen abseits der Achse "
              "gemessen: gegen die FEM-Kurve bei streifendem "
              "Einfall sinkt die RMS-Abweichung oberhalb 5 kHz "
              "von 14,1 auf 7,3 dB mit drei und 6,4 dB mit fünf "
              "Moden (Gegenprobe 34); gegen Grinnips gerechnete "
              "Kurven von 3,9 auf 2,5 dB bei 90° und von 3,1 "
              "auf 1,8 dB bei 180° (Gegenprobe 43). Auf Achse "
              "ändert sich nichts — der Effekt skaliert mit "
              "k·a·sin(theta). Die Konvergenz über die "
              "Modenzahl ist in beiden Fällen monoton, mehr "
              "Moden sind also schlicht besser; der Preis ist "
              "ein Zweig mehr je Mode. (Bis die Gewichtung in "
              "Gegenprobe 43 mit dem Netzwerk in Deckung "
              "gebracht wurde, galt das nicht: Zweig 4 war dort "
              "praktisch ungedämpft, und fünf Moden fielen "
              "schlechter aus als drei.) Der 3D-Löser führt die "
              "Membranen als volle Felder und ignoriert diese "
              "Einstellung.",
    },

    # ------------------------- Backplate --------------------------------
    "exp_backplate": {"en": "Backplate", "de": "Backplate"},
    "lbl_air_gap": {"en": "Air gap [µm]", "de": "Luftspalt [µm]"},
    "lbl_bp_dia": {"en": "Diameter [mm]", "de": "Durchmesser [mm]"},
    "help_bp_dia": {
        "en": "If the backplate is smaller than the membrane, the membrane "
              "area outside the plate rim still displaces air — but that "
              "air does not travel under the plate. It enters through the "
              "much deeper annular space between plate rim and membrane "
              "clamp, whose lubrication resistance is smaller by "
              "(gap/annulus)³. The squeeze film therefore only carries the "
              "flow generated OVER the plate, f = u·(2 − u) with "
              "u = (r_plate/r_membrane)², and its impedance scales with f². "
              "For a 1 inch B&K capsule that is −36 %. All gap-film "
              "models account for this (1D and 2D with the membrane's "
              "fundamental mode as source and weight).",
        "de": "Ist die Backplate kleiner als die Membran, verdrängt die "
              "Membranfläche außerhalb des Plattenrands trotzdem Luft — "
              "diese läuft aber nicht unter der Platte hindurch. Sie tritt "
              "über den viel tieferen Ringraum zwischen Plattenrand und "
              "Membraneinspannung ein, dessen Schmierwiderstand um "
              "(Spalt/Ringraum)³ kleiner ist. Der Quetschfilm trägt deshalb "
              "nur den ÜBER der Platte erzeugten Fluss, f = u·(2 − u) mit "
              "u = (r_Platte/r_Membran)², und seine Impedanz skaliert mit "
              "f². Bei einer 1-Zoll-B&K-Kapsel sind das −36 %. Alle "
              "Spaltfilm-Modelle führen das aus (1D und 2D mit der "
              "Grundmode der Membran als Quelle und Gewicht).",
    },
    "lbl_bp_thick": {"en": "Thickness [mm]", "de": "Dicke [mm]"},
    "lbl_bias": {
        "en": "Polarization voltage [V]",
        "de": "Polarisationsspannung [V]",
    },
    "help_bias": {
        "en": "Voltage PER GAP, not the total supply. With two symmetric "
              "backplates it therefore sits across both gaps in full "
              "(plates at ±U against the membrane, total supply 2·U) — "
              "that is the push-pull wiring the design exists for, and it "
              "doubles the transducer coefficient. The price is that the "
              "spring softening of both gaps adds up. Pull-in still rises, "
              "but only by about 1.354× (full solid electrode), not 2×: "
              "the gain comes solely from the static forces cancelling, so "
              "the membrane stays at rest instead of creeping to about "
              "0.45·gap as it does with one backplate. To model one supply "
              "split symmetrically instead "
              "(U/2 per gap), enter half the value: sensitivity then falls "
              "back to the single-backplate figure and pull-in is twice as "
              "high.",
        "de": "Spannung JE SPALT, nicht die Gesamtversorgung. Bei zwei "
              "symmetrischen Backplates liegt sie damit an BEIDEN Spalten "
              "voll an (Platten auf ±U gegen die Membran, Gesamtversorgung "
              "also 2·U) — das ist die Gegentakt-Verschaltung, für die es "
              "die Bauform gibt, und sie verdoppelt den Wandler-"
              "koeffizienten. Der Preis: die Feder-Erweichung beider "
              "Spalte addiert sich. Die Pull-in-Spannung steigt trotzdem, "
              "aber nur um etwa den Faktor 1.354 (volle, lochfreie "
              "Elektrode), nicht 2: der Gewinn kommt allein daraus, dass "
              "sich die statischen Kräfte aufheben und die Membran im "
              "Ruhepunkt bleibt, statt wie bei einer Backplate bis auf etwa "
              "0.45·Spalt zu kriechen. Wer stattdessen "
              "EINE Versorgung symmetrisch teilen will (U/2 je Spalt), "
              "trägt den halben Wert ein: die Empfindlichkeit fällt dann "
              "auf den Einzel-Backplate-Wert zurück, die Pull-in-Spannung "
              "liegt doppelt so hoch.",
    },
    "lbl_arch": {"en": "Architecture", "de": "Architektur"},
    "help_arch": {
        "en": "K67 design: two membranes on the outside, two inner "
              "backplates separated only by the backplate gap. The passive "
              "rear membrane forms the phase-shifter network (cardioid) — "
              "no delay line or cavity needed.",
        "de": "K67-Bauform: zwei Membranen außen, zwei innen-"
              "liegende Backplates, getrennt nur durch den "
              "Backplate-Spalt. Die passive Rückmembran bildet "
              "das Phasenschiebernetzwerk (Niere) — Laufzeitglied "
              "und Hohlraum entfallen.",
    },
    "lbl_center_gap": {
        "en": "Backplate gap (K67) [µm]",
        "de": "Backplate-Spalt (K67) [µm]",
    },
    "help_center_gap": {
        "en": "Spacer between the two backplate halves of the dual-"
              "diaphragm design. 0 = one-piece, fully drilled-through "
              "center electrode (Braunmühl-Weber); the backplate thickness "
              "is then HALF the plate thickness per side.",
        "de": "Spacer zwischen den beiden Backplate-Hälften "
              "der Doppelmembran-Bauform. 0 = einteilige, "
              "komplett durchbohrte Mittelelektrode "
              "(Braunmühl-Weber); die Backplate-Dicke ist "
              "dann die HALBE Plattendicke je Seite.",
    },
    "hd_holes": {"en": "**Hole pattern**", "de": "**Lochmuster**"},
    "cap_holes": {
        "en": "Each hole type can be spread over several pitch circles "
              "with ➕ (per circle: count + seat Ø; pitch circle Ø 0 = "
              "distributed evenly). The radial layout acts in the 2D field "
              "model and on the electrode porosity; the 1D gap model "
              "distributes the holes evenly (only counts and sizes "
              "matter).",
        "de": "Jeder Lochtyp lässt sich mit ➕ auf mehrere Lochkreise "
              "verteilen (je Kreis: Anzahl + Sitz-Ø; Lochkreis-Ø 0 = "
              "gleichmäßig verteilt). Die radiale Anordnung wirkt im "
              "2D-Feldmodell und auf die Elektrodenporosität; das "
              "1D-Spaltmodell verteilt die Löcher gleichmäßig (es zählen "
              "nur Anzahl und Maße).",
    },
    "md_through": {"en": "Through holes", "de": "Durchgangslöcher"},
    "help_through": {
        "en": "The through holes are the only path through the backplate. "
              "0 holes in total = backplate closed → capsule hermetically "
              "sealed (pressure transducer), regardless of the rear side. "
              "The dual architecture needs at least 1 hole.",
        "de": "Die Durchgangslöcher sind der einzige Weg durch "
              "die Backplate. 0 Löcher insgesamt = Backplate "
              "geschlossen → Kapsel hermetisch dicht "
              "(Druckempfänger), unabhängig von der Rückseite. "
              "Bei Dual-Architektur ist mindestens 1 Loch nötig.",
    },
    "lbl_th_dia": {
        "en": "Through holes — Ø [mm]",
        "de": "Durchgangslöcher — Ø [mm]",
    },
    "help_hole_dia": {
        "en": "Bore diameter (applies to all pitch circles of this type).",
        "de": "Bohrungsdurchmesser (gilt für alle "
              "Lochkreise dieses Typs).",
    },
    "lbl_stepped": {
        "en": "Stepped bore (concentric inside blind hole)",
        "de": "Stufenbohrung (konzentrisch im Sackloch)",
    },
    "help_stepped": {
        "en": "K67/K87 construction: each through hole sits at the BOTTOM "
              "of a blind hole with the blind-hole Ø and depth — only the "
              "remaining plate thickness is drilled through narrowly. "
              "Counting ONLY while this switch is on: blind holes = TOTAL "
              "number of counterbores, through holes = how many of them "
              "are additionally drilled through (K67: 120 counterbores, "
              "60 drilled through). With the switch off both hole types "
              "stay independent as before. Requires blind-hole Ø > "
              "through-hole Ø and through ≤ blind count.",
        "de": "K67/K87-Bauweise: jedes Durchgangsloch sitzt am "
              "GRUND eines Sacklochs mit Sackloch-Ø und Sackloch-"
              "Tiefe — nur die Restdicke der Platte ist eng "
              "durchbohrt. Zählweise NUR bei aktivem Schalter: "
              "Blindlöcher = GESAMTZAHL aller Sacklöcher, "
              "Durchgangslöcher = wie viele davon zusätzlich "
              "durchgebohrt sind (K67: 120 Sacklöcher, davon 60 "
              "durchgebohrt). Bei ausgeschaltetem Schalter bleiben "
              "beide Lochtypen unabhängig wie bisher. Erfordert "
              "Sackloch-Ø > Durchgangsloch-Ø und Durchgangs- ≤ "
              "Blindlochzahl.",
    },
    "md_blind": {"en": "Blind holes", "de": "Blindlöcher"},
    "help_blind": {
        "en": "Blind holes on the membrane side: damping and volume "
              "bores, no path through the plate.",
        "de": "Sacklöcher auf der Membranseite: Dämpfungs- und "
              "Volumen-Bohrungen, kein Weg durch die Platte.",
    },
    "lbl_bh_dia": {
        "en": "Blind holes — Ø [mm]",
        "de": "Blindlöcher — Ø [mm]",
    },
    "lbl_bh_depth": {
        "en": "Blind holes — depth [mm]",
        "de": "Blindlöcher — Tiefe [mm]",
    },
    "hd_clr": {
        "en": "**Clearance ring (face relief)**",
        "de": "**Clearance-Ring (Freistich der Stirnflächen)**",
    },
    "help_clr": {
        "en": "Annular relief in the electrode faces (per side): position "
              "via the ring Ø, radial width, axial depth. Wide rings "
              "(≥ 1 grid cell) deepen the gap locally and RELIEVE the "
              "mouth constrictions of bores sitting there — decisive for "
              "cardioid depth with few narrow through holes (e.g. "
              "Debenham). Very narrow rings act as a slot stub. Only "
              "effective in the 2D field model. 0 = no ring.",
        "de": "Ringförmiger Freistich in den Elektroden-Stirn"
              "flächen (je Seite): Position über den Ring-Ø, "
              "radiale Breite, axiale Tiefe. Breite Ringe "
              "(≥ 1 Gitterzelle) vertiefen den Spalt lokal und "
              "ENTLASTEN die Mündungs-Engstellen dort sitzender "
              "Bohrungen — entscheidend für die Nierentiefe bei "
              "wenigen engen Durchgangslöchern (z. B. Debenham). "
              "Sehr schmale Ringe wirken als Schlitz-Stub. Nur "
              "im 2D-Feldmodell wirksam. 0 = kein Ring.",
    },
    "lbl_clr_dia": {
        "en": "Clearance ring — Ø [mm]",
        "de": "Clearance-Ring — Ø [mm]",
    },
    "help_clr_dia": {
        "en": "Mean diameter of the ring (e.g. the pitch circle of the "
              "through holes).",
        "de": "Mittlerer Durchmesser des Rings (z. B. der "
              "Lochkreis der Durchgangslöcher).",
    },
    "lbl_clr_w": {
        "en": "Clearance ring — width [mm]",
        "de": "Clearance-Ring — Breite [mm]",
    },
    "help_clr_w": {
        "en": "Radial width of the relief.",
        "de": "Radiale Breite des Freistichs.",
    },
    "lbl_clr_d": {
        "en": "Clearance ring — depth [mm]",
        "de": "Clearance-Ring — Tiefe [mm]",
    },
    "help_clr_d": {
        "en": "Axial removal (additional gap height in the ring area).",
        "de": "Axialer Abtrag (zusätzliche Spalthöhe im "
              "Ringbereich).",
    },
    "hd_clamp": {
        "en": "**Clamp rings (in front of the membranes)**",
        "de": "**Klemmringe (vor den Membranen)**",
    },
    "help_clamp": {
        "en": "Rings in front of both membranes (K67/K87). They recess "
              "the membranes by their thickness → the geometric front-to-"
              "rear distance d_ext grows by 2×thickness. The cardioid "
              "null forms when the internal delay of the phase-shifter "
              "network (bores, gap films, spacer) matches this external "
              "delay. The width only enters the outer radius. "
              "0 = no rings.",
        "de": "Ringe vor beiden Membranen (K67/K87). Sie "
              "versenken die Membranen um ihre Dicke → die "
              "geometrische Front-Rück-Distanz d_ext wächst "
              "um 2×Dicke. Die Nierennull entsteht, wenn die "
              "interne Laufzeit des Phasenschieber-Netzwerks "
              "(Bohrungen, Spaltfilme, Spacer) diese externe "
              "Laufzeit trifft. Die Breite geht nur in den "
              "Außenradius ein. 0 = keine Ringe.",
    },
    "lbl_clamp_t": {
        "en": "Clamp ring — thickness per side [mm]",
        "de": "Klemmring — Dicke je Seite [mm]",
    },
    "help_clamp_t": {
        "en": "Axial build-up in front of each membrane.",
        "de": "Axiale Auftragung vor jeder Membran.",
    },
    "lbl_clamp_w": {
        "en": "Clamp ring — width [mm]",
        "de": "Klemmring — Breite [mm]",
    },
    "help_clamp_w": {
        "en": "Radial extent of the ring.",
        "de": "Radiale Ausdehnung des Rings.",
    },

    # ------------------------- Lochkreis-Zeilen -------------------------
    "cap_ring_n": {"en": "Count", "de": "Anzahl"},
    "cap_ring_pcd": {
        "en": "Pitch circle Ø [mm]",
        "de": "Lochkreis Ø [mm]",
    },
    "lbl_ring_n": {
        "en": "Count · circle {i}",
        "de": "Anzahl · Kreis {i}",
    },
    "lbl_ring_pcd": {
        "en": "Pitch circle Ø [mm] · circle {i}",
        "de": "Lochkreis Ø [mm] · Kreis {i}",
    },
    "cap_ring_phi": {"en": "Angle [°]", "de": "Winkel [°]"},
    "help_ring_phi": {
        "en": "Angle of the first hole of this circle (the others follow "
              "evenly). Empty = convention (through circle m turned by "
              "20°·m, blind circle m by 15° + 20°·m), which can make "
              "holes of dense patterns overlap. With an angle, a "
              "blind-hole row of stepped holes counts only purely blind "
              "counterbores. Disabled at Ø 0 (evenly distributed).",
        "de": "Winkel des ersten Lochs dieses Kreises (die übrigen folgen "
              "gleichmäßig). Leer = Konvention (Durchgangskreis m um "
              "20°·m verdreht, Sacklochkreis m um 15° + 20°·m); bei "
              "dichten Bohrbildern überlappen so Löcher. Mit Winkel zählt "
              "eine Sacklochzeile bei Stufenbohrung nur rein blinde "
              "Senkungen. Gesperrt bei Ø 0 (gleichmäßig verteilt).",
    },
    "lbl_ring_phi": {
        "en": "Angle [°] · circle {i}",
        "de": "Winkel [°] · Kreis {i}",
    },
    "ph_ring_phi": {"en": "auto", "de": "auto"},
    "btn_ring_add": {"en": "➕ Circle", "de": "➕ Kreis"},
    "help_ring_add": {
        "en": "Adds another pitch circle (one per click) to model real "
              "hole patterns.",
        "de": "Fügt einen weiteren Lochkreis hinzu (je Druck ein "
              "Kreis), um reale Lochmuster nachzubilden.",
    },
    "btn_ring_del": {"en": "➖ Last", "de": "➖ Letzter"},
    "help_ring_del": {
        "en": "Removes the last pitch circle.",
        "de": "Entfernt den letzten Lochkreis.",
    },
    "cap_ring_total": {
        "en": "total: {total} holes on {n} pitch circles",
        "de": "gesamt: {total} Löcher auf {n} Lochkreisen",
    },

    # ------------------------- Rückseite --------------------------------
    "exp_rear": {
        "en": "Rear side & delay line",
        "de": "Rückseite & Laufzeitglied",
    },
    "cap_rear_k67": {
        "en": "In the K67 design the passive rear membrane takes over "
              "this function — the following parameters are inactive.",
        "de": "Bei der K67-Bauform übernimmt die passive "
              "Rückmembran diese Funktion — die folgenden "
              "Parameter sind inaktiv.",
    },
    "lbl_rear_on": {"en": "Rear side active", "de": "Rückseite aktiv"},
    "help_rear_on": {
        "en": "Disabled: the rear assembly (delay line, cavity, inlet "
              "holes) is omitted — the backplate through holes then open "
              "(through the rear fabric) DIRECTLY into the sound field "
              "(simple gradient transducer, path difference = gap + "
              "backplate thickness). The capsule is hermetically sealed "
              "only with 0 through holes.",
        "de": "Deaktiviert: die rückwärtige Baugruppe (Laufzeit-"
              "glied, Hohlraum, Einlasslöcher) entfällt — die "
              "Durchgangslöcher der Backplate münden dann durch "
              "das rückwärtige Gewebe DIREKT ins Schallfeld "
              "(einfacher Gradientenempfänger, Wegdifferenz = "
              "Spalt + Backplate-Dicke). Hermetisch geschlossen "
              "ist die Kapsel nur mit 0 Durchgangslöchern.",
    },
    "hd_spacer": {
        "en": "**Spacer & rear plate (K103 design)**",
        "de": "**Spacer & Rückplatte (K103-Bauform)**",
    },
    "help_spacer_hd": {
        "en": "Directly behind the backplate: thin spacer ring and a "
              "massive perforated rear plate — as in the Neumann K103 "
              "(TLM 103), whose K87-style front is closed by a plate "
              "instead of a rear membrane. The narrow spacer provides the "
              "frictional resistance of the cardioid phase shifter. If "
              "delay line, cavity and inlet holes are 0, the plate holes "
              "open directly into the rear sound field. A rear plate "
              "without holes seals the capsule (pressure transducer).",
        "de": "Direkt hinter der Backplate: dünner Distanzring "
              "(Spacer) und massive, gelochte Rückplatte — wie "
              "beim Neumann K103 (TLM 103), dessen K87-artige "
              "Front statt einer Rückmembran durch eine Platte "
              "abgeschlossen ist. Der enge Spacer liefert den "
              "Reibungswiderstand des Nieren-Phasenschiebers. "
              "Sind Laufzeitglied, Hohlraum und Einlasslöcher 0, "
              "münden die Plattenlöcher direkt ins rückwärtige "
              "Schallfeld. Eine Rückplatte ohne Löcher "
              "verschließt die Kapsel (Druckempfänger).",
    },
    "lbl_spacer": {
        "en": "Spacer — height [µm]",
        "de": "Spacer — Höhe [µm]",
    },
    "help_spacer": {
        "en": "Air layer between backplate and rear plate. 0 = no spacer. "
              "Narrow gap = more friction (R ~ 1/h³) — the tuning element "
              "of the polar pattern.",
        "de": "Luftschicht zwischen Backplate und Rück-"
              "platte. 0 = kein Spacer. Enger Spalt = mehr "
              "Reibung (R ~ 1/h³) — das Abstimmelement der "
              "Richtcharakteristik.",
    },
    "lbl_rp_t": {
        "en": "Rear plate — thickness [mm]",
        "de": "Rückplatte — Dicke [mm]",
    },
    "help_rp_t": {
        "en": "Massive plate behind the spacer. 0 = no rear plate.",
        "de": "Massive Platte hinter dem Spacer. "
              "0 = keine Rückplatte.",
    },
    "lbl_rp_n": {
        "en": "Rear plate — hole count",
        "de": "Rückplatte — Löcher Anzahl",
    },
    "help_rp_n": {
        "en": "0 = rear plate without holes → rear side sealed (pressure "
              "transducer).",
        "de": "0 = Rückplatte ohne Löcher → Rückseite "
              "verschlossen (Druckempfänger).",
    },
    "lbl_rp_d": {
        "en": "Rear plate — hole Ø [mm]",
        "de": "Rückplatte — Löcher Ø [mm]",
    },
    "hd_delay": {
        "en": "**Delay line & cavity**",
        "de": "**Laufzeitglied & Hohlraum**",
    },
    "lbl_delay": {
        "en": "Delay line — length [mm]",
        "de": "Laufzeitglied — Länge [mm]",
    },
    "help_delay": {
        "en": "Acoustic line behind the membrane; delay τ = L/c.",
        "de": "Akustische Leitung hinter der Membran; "
              "Laufzeit τ = L/c.",
    },
    "lbl_cav_len": {
        "en": "Cavity — length [mm]",
        "de": "Hohlraum — Länge [mm]",
    },
    "lbl_cav_wall": {
        "en": "Cavity — wall thickness [mm]",
        "de": "Hohlraum — Wandstärke [mm]",
    },
    "lbl_hole_pos": {
        "en": "Cavity holes — position",
        "de": "Hohlraumlöcher — Position",
    },
    "lbl_cav_n": {
        "en": "Cavity holes — count",
        "de": "Hohlraumlöcher — Anzahl",
    },
    "help_cav_n": {
        "en": "0 = rear side closed → pressure transducer "
              "(omnidirectional).",
        "de": "0 = Rückseite geschlossen → Druckempfänger "
              "(Kugelcharakteristik).",
    },
    "lbl_cav_d": {
        "en": "Cavity holes — Ø [mm]",
        "de": "Hohlraumlöcher — Ø [mm]",
    },
    "help_cav_d": {
        "en": "0 = rear side closed.",
        "de": "0 = Rückseite geschlossen.",
    },
    "lbl_cav_ax": {
        "en": "Cavity holes — axial position [mm]",
        "de": "Hohlraumlöcher — axiale Position [mm]",
    },
    "help_cav_ax": {
        "en": "Distance from the cavity entrance (only for position "
              "'circumference').",
        "de": "Abstand vom Hohlraumeingang "
              "(nur bei Position 'Umfang').",
    },

    # ------------------------- Gewebe -----------------------------------
    "exp_fabric": {"en": "Acoustic fabric", "de": "Akustisches Gewebe"},
    "lbl_fab_front": {
        "en": "In front of the membrane [Rayl]",
        "de": "Vor der Membran [Rayl]",
    },
    "lbl_fab_rear": {
        "en": "Behind the backplate [Rayl]",
        "de": "Hinter der Backplate [Rayl]",
    },
    "lbl_fab_pos": {
        "en": "Rear fabric position",
        "de": "Gewebe-Position (Rückseite)",
    },
    "help_fab_pos": {
        "en": "At the backplate: the cloth spans the full cylinder bore "
              "directly behind the plate (Z = Rayl/S_bore — often nearly "
              "transparent). Over the inlet openings: the cloth is "
              "wrapped/laid OVER the rear inlet holes (cavity inlets, "
              "K103 rear-plate holes, or the through holes when venting "
              "directly). Only the hole area is traversed — the same "
              "cloth acts S_bore/S_holes times stronger — and the "
              "resistance sits behind the delay-line/cavity volumes, in "
              "series with the inlet-hole mass (damps their Helmholtz "
              "resonator directly). With a closed rear there is no inlet "
              "and the fabric has no effect. Not applicable to the "
              "dual-diaphragm design (its rear fabric lies over the rear "
              "membrane).",
        "de": "An der Backplate: das Tuch überspannt die volle Zylinder-"
              "bohrung direkt hinter der Platte (Z = Rayl/S_Bohrung — "
              "oft fast transparent). Über den Einlassöffnungen: das "
              "Tuch liegt AUSSEN über den rückwärtigen Einlässen "
              "(Hohlraum-Einlasslöcher, K103-Rückplattenlöcher bzw. bei "
              "Direktmündung die Durchgangslöcher). Durchströmt wird nur "
              "die Lochfläche — dasselbe Tuch wirkt um den Faktor "
              "S_Bohrung/S_Löcher stärker — und der Widerstand liegt "
              "hinter den Volumina von Laufzeitrohr/Hohlraum, in Serie "
              "mit der Einlassloch-Masse (bedämpft deren Helmholtz-"
              "Resonator direkt). Bei geschlossener Rückseite gibt es "
              "keinen Einlass — das Gewebe bleibt wirkungslos. Für die "
              "Doppelmembran-Bauform nicht anwendbar (ihr rückwärtiges "
              "Gewebe liegt über der Rückmembran).",
    },
    "cap_fab_pos_k67": {
        "en": "Dual-diaphragm design: the rear fabric lies over the rear "
              "membrane — the position choice does not apply.",
        "de": "Doppelmembran-Bauform: das rückwärtige Gewebe liegt über "
              "der Rückmembran — die Positionswahl entfällt.",
    },

    # ------------------------- Gehäuse & Beugung ------------------------
    "exp_body": {"en": "Body & diffraction", "de": "Gehäuse & Beugung"},
    "lbl_diffr": {
        "en": "Diffraction at the body (pressure build-up)",
        "de": "Beugung am Gehäuse (Druckstau)",
    },
    "help_diffr": {
        "en": "Scattering of the plane wave at the rigid equivalent "
              "sphere (Morse series): frontal pressure build-up of up to "
              "+6 dB, rear shadowing and the membrane aperture effect. "
              "This makes even a pure pressure transducer directional at "
              "high frequencies — as in reality. Disable only to compare "
              "against the idealized point model.",
        "de": "Streuung der ebenen Welle am starren Kugel-Ersatz-"
              "gehäuse (Morse-Reihe): frontaler Druckstau bis "
              "+6 dB, rückwärtige Abschattung und Apertureffekt "
              "der Membran. Dadurch richtet auch ein reiner "
              "Druckempfänger zu hohen Frequenzen hin — wie in "
              "der Realität. Deaktivieren nur zum Vergleich mit "
              "dem idealisierten Punktmodell.",
    },
    "lbl_body_dia": {
        "en": "Body diameter [mm]",
        "de": "Gehäusedurchmesser [mm]",
    },
    "help_body_dia": {
        "en": "Diameter of the spherical equivalent body; sets the "
              "frequency where pressure build-up and shadowing begin: "
              "ka = 1 at f ≈ 109/d Hz (d in m) — for Ø 26 mm from "
              "≈ 4 kHz.",
        "de": "Durchmesser des kugelförmigen Ersatz-"
              "gehäuses; bestimmt, ab welcher Frequenz "
              "Druckstau und Abschattung einsetzen: "
              "ka = 1 bei f ≈ 109/d Hz (d in m) — für "
              "Ø 26 mm also ab ≈ 4 kHz.",
    },
    "lbl_rad_load": {
        "en": "Radiation load in the pressure response",
        "de": "Strahlungslast im Druckgang",
    },
    "help_rad_load": {
        "en": "Without diffraction a closed capsule computes the PRESSURE "
              "response: uniform pressure at the diaphragm, as in COMSOL, "
              "a coupler or an electrostatic actuator. The diaphragm does "
              "not radiate into a free field there, so the radiation "
              "impedance is left out by default (self-test, check 65; the "
              "3D model then meets the COMSOL FEM of the B&K 4134 to "
              "0.07 dB RMS instead of 0.10 dB). Switch it on to add the "
              "radiation load of a piston in an infinite baffle, as up to "
              "check 64 (B&K 4134: −0.3 dB at 20 kHz). With diffraction, "
              "an open rear side or the K67 design the load is always "
              "present.",
        "de": "Ohne Beugung rechnet eine dichte Kapsel den DRUCKGANG: "
              "gleichförmiger Druck an der Membran wie in COMSOL, im Kuppler "
              "oder am Aktuator. Dort strahlt die Membran nicht ins freie "
              "Feld, deshalb fehlt die Strahlungsimpedanz standardmäßig "
              "(Selbsttest, Gegenprobe 65; der 3D-Löser trifft die "
              "COMSOL-FEM der B&K 4134 damit auf 0,07 statt 0,10 dB RMS). "
              "Eingeschaltet kommt die Strahlungslast eines Kolbens in "
              "unendlicher Schallwand dazu, wie bis Gegenprobe 64 (B&K "
              "4134: −0,3 dB bei 20 kHz). Mit Beugung, bei offener "
              "Rückseite und bei der K67-Bauform liegt sie immer an.",
    },
    "lbl_ax_body": {
        "en": "Axial body (front-to-rear transfer)",
        "de": "Axialer Körper (Front-Rück-Transfer)",
    },
    "help_ax_body": {
        "en": "Reference body for the axial front-to-rear transfer "
              "G(180°) of the dual-diaphragm design. Sphere (d_ext): "
              "default — describes the capsule MOUNTED on the microphone "
              "body (the body blocks the disc-edge detour). Spheroid: "
              "exact scattering at the FREE-standing disc (radial R_body, "
              "axial d_ext/2, self-built special functions with Wronskian "
              "self-check) — considerably longer effective distance (K67: "
              "~32 instead of 18 mm, thin disc: 4R/π at the pole), the "
              "minimum moves well before 180°. Documented reference case, "
              "see Gegenprobe 20. BEM: mounting-faithful boundary-element "
              "method on the head + microphone-body contour (m=0, "
              "validated against BOTH the sphere and spheroid series) — "
              "lies between the two reference bodies. In BEM mode the "
              "FRONT drive also comes from the same solve: the exact "
              "pressure buildup of the real FLAT front face replaces the "
              "spherical-cap approximation (which underestimates it by "
              "3–4 dB around ka ≈ 2–3; Gegenprobe 26), and so does the "
              "radiation load of the diaphragms on this body, including "
              "their coupling through the outside air; the other bodies "
              "use a piston in an infinite baffle (Gegenprobe 87). In 3D "
              "the incident sound also acts with its real distribution "
              "over the diaphragm, which matters off axis above about "
              "10 kHz (Gegenprobe 88). "
              "Note: a rigidly "
              "mounted body forms an undamped annular gap resonator "
              "below the head (visible response ripple ~4–6 kHz); in "
              "reality the elastic mount damps this — body Ø 0 (free "
              "head) gives the smooth reference. CONSIDERABLY slower "
              "(~1–2 s per frequency point), results are cached.",
        "de": "Referenzkörper für den axialen Front-Rück-"
              "Transfer G(180°) der Doppelmembran-Bauform. "
              "Kugel (d_ext): Standard — beschreibt die am "
              "Mikrofonkörper MONTIERTE Kapsel (der Körper "
              "unterbindet den Scheibenrand-Umweg). "
              "Sphäroid: exakte Streuung an der FREI "
              "stehenden Scheibe (radial R_body, axial "
              "d_ext/2, eigene Spezialfunktionen mit "
              "Wronski-Selbstprüfung) — deutlich längere "
              "effektive Distanz (K67: ~32 statt 18 mm, "
              "dünne Scheibe: 4R/π am Pol), Minimum "
              "wandert weit vor 180°. Dokumentierter "
              "Referenzfall, s. Gegenprobe 20. BEM: "
              "montagetreues Randelementverfahren auf der "
              "Kontur Kopf + Mikrofonkörper (m=0, gegen "
              "Kugel- UND Sphäroid-Reihe validiert) — "
              "liegt zwischen beiden Referenzkörpern. Im "
              "BEM-Modus kommt auch der FRONT-Antrieb aus "
              "demselben Lösungsgang: der exakte Druckstau "
              "der realen FLACHEN Stirnfläche ersetzt die "
              "Kugelkalotten-Näherung (die ihn um 3-4 dB "
              "bei ka ≈ 2-3 unterschätzt; Gegenprobe 26), und "
              "ebenso die Strahlungslast der Membranen auf "
              "diesem Körper samt ihrer Kopplung über die "
              "Außenluft; die anderen Körper rechnen mit dem "
              "Kolben in unendlicher Schallwand (Gegenprobe 87). "
              "In 3D wirkt auch der einfallende Schall mit seiner "
              "echten Verteilung über die Membran; das zählt "
              "abseits der Achse ab etwa 10 kHz (Gegenprobe 88). "
              "Hinweis: ein STARR montierter Körper bildet "
              "unter dem Kopf einen ungedämpften Ringspalt-"
              "Resonator (sichtbare Welligkeit ~4-6 kHz); "
              "real dämpft die elastische Halterung — "
              "Körper-Ø 0 (freier Kopf) liefert die glatte "
              "Referenz. DEUTLICH langsamer (~1-2 s je "
              "Frequenzpunkt), Ergebnisse werden gecacht.",
    },
    "lbl_body_len": {
        "en": "BEM: capsule length [mm]",
        "de": "BEM: Kapsellänge [mm]",
    },
    "help_body_len": {
        "en": "Axial length of the capsule body. The BEM contour is a "
              "rounded cylinder of body Ø × this length, with the "
              "membrane on its FLAT front face — that is the whole point "
              "of the model: a flat face piles the pressure up much more "
              "than a sphere cap of the same diameter (up to +9 dB "
              "instead of +5 dB at ka ≈ 3, because the rim waves focus "
              "on the axis). The sphere model does not need this value, "
              "which is why it is separate from the body diameter. "
              "Single-membrane capsules only, one or two symmetric "
              "backplates. A gradient capsule works too: its rear "
              "inlets get their own patch on the contour — a ring of "
              "holes in the side wall, or the rear end face for end "
              "holes (Gegenprobe 44). The depth is measured from the "
              "front face, which is the front sound inlet: with two "
              "backplates that is the outer face of the FRONT plate, so "
              "the depth is d_ext, gap + plate thickness more than to "
              "the membrane. Make the body LONGER than that, otherwise "
              "the ring is clamped to the rear face and you get a "
              "warning.",
        "de": "Axiale Länge des Kapselkörpers. Die BEM-Kontur ist ein "
              "verrundeter Zylinder aus Körper-Ø × dieser Länge, die "
              "Membran liegt auf seiner FLACHEN Stirnfläche — und genau "
              "darum geht es: eine flache Fläche staut den Druck viel "
              "stärker als eine Kugelkalotte gleichen Durchmessers (bis "
              "+9 dB statt +5 dB bei ka ≈ 3, weil die Randwellen auf die "
              "Achse fokussieren). Die Kugelrechnung braucht den Wert "
              "nicht, deshalb steht er getrennt vom Körperdurchmesser. "
              "Nur für Ein-Membran-Bauformen, mit einer oder zwei "
              "symmetrischen Backplates. Der Gradientenempfänger geht "
              "ebenfalls: seine rückwärtigen Einlässe bekommen einen "
              "eigenen Patch auf der Kontur — einen Bohrungskranz im "
              "Mantel, bei Endlöchern die hintere Stirnfläche "
              "(Gegenprobe 44). Gemessen wird ab der Stirnfläche, und "
              "die ist der vordere Schalleinlass: bei zwei Backplates "
              "also die Außenseite der VORDEREN Platte, die Tiefe ist "
              "damit d_ext — um Spalt + Plattendicke mehr als bis zur "
              "Membran. Den Körper LÄNGER wählen, sonst wird der Ring "
              "auf die Stirnfläche geklemmt und es gibt eine Warnung.",
    },
    "cap_bem_front": {
        "en": "⏳ BEM solves a boundary-element system per frequency "
              "point — fast for a bare capsule (body Ø 0), much slower "
              "with a microphone body attached. It replaces the sphere "
              "cap by the real flat front face and is verified against a "
              "measured prototype (Grinnip 2006, JAES 54(3)): 1.0 dB RMS "
              "on axis where the sphere cap gives 3.2 dB. Off axis a "
              "smaller error remains above ~10 kHz — turning on the "
              "mode-dependent source pressure with several membrane modes "
              "removes about half of it.",
        "de": "⏳ BEM rechnet je Frequenzpunkt ein Randelementsystem — "
              "schnell für die nackte Kapsel (Körper-Ø 0), deutlich "
              "langsamer mit Mikrofonkörper dahinter. Es ersetzt die "
              "Kugelkalotte durch die reale flache Stirnfläche und ist "
              "gegen einen gemessenen Prototyp verifiziert (Grinnip 2006, "
              "JAES 54(3)): 1,0 dB RMS auf Achse, wo die Kugelkalotte "
              "3,2 dB liefert. Off-axis bleibt oberhalb ~10 kHz ein "
              "kleinerer Fehler — der modenabhängige Quelldruck mit "
              "mehreren Membranmoden nimmt davon etwa die Hälfte weg.",
    },
    "warn_bem_gradient": {
        "en": "**BEM with an open rear inlet.** The inlet is placed {wo} "
              "{d:.1f} mm behind the front sound inlet on the real "
              "contour — with two symmetric backplates that front inlet "
              "is the outer face of the FRONT plate, not the membrane. "
              "Its ring pressure matches the exact Morse series on a "
              "sphere contour to 2e-4. What the contour does NOT know: "
              "the basket, the capsule grille, and the finite hole "
              "spacing — it is a smooth cylinder. It also gives a longer "
              "external path than the equivalent sphere (the wave has to "
              "round the sharp front edge), so the rear rejection comes "
              "out higher than with 'sphere'.",
        "de": "**BEM mit offenem Rückeinlass.** Der Einlass sitzt {wo}, "
              "{d:.1f} mm hinter dem vorderen Schalleinlass auf der "
              "realen Kontur — bei zwei symmetrischen Backplates ist das "
              "die Außenseite der VORDEREN Platte, nicht die Membran. "
              "Sein Ringdruck trifft auf einer Kugelkontur "
              "die exakte Morse-Reihe auf 2e-4. Was die Kontur NICHT "
              "kennt: Korb, Kapselgitter und die endliche Lochteilung — "
              "sie ist ein glatter Zylinder. Sie liefert außerdem einen "
              "längeren Außenweg als die Ersatzkugel (der Schall muss um "
              "die scharfe Frontkante), die Rückdämpfung fällt also höher "
              "aus als mit 'Kugel'.",
    },
    "warn_bem_circ": {
        "en": "as a ring of holes in the side wall",
        "de": "als Bohrungskranz im Mantel",
    },
    "warn_bem_end": {
        "en": "in the rear end face",
        "de": "in der hinteren Stirnfläche",
    },
    "exp_hint": {"en": "Note", "de": "Hinweis"},
    "warn_sphere_flat": {
        "en": "**Body model 'sphere' for a single-diaphragm capsule.** The "
              "sphere puts the diaphragm on a curved cap and underestimates "
              "the pressure build-up of a flat front face: for the B&K 4134 "
              "(⌀13.2 mm) up to 3.8 dB at 20 kHz below the NBS measurement, "
              "2.3 dB RMS over 4–20 kHz; the flat face in the BEM: 0.5 dB "
              "(self-test, check 64). For measurement microphones and "
              "cylindrical housings choose 'BEM (head + body)', set 'BEM: "
              "capsule length' to the housing length (capsule plus "
              "preamplifier; beyond ~30 mm it changes ≤ 0.3 dB) and "
              "'BEM: body Ø' to 0, unless a separate body sits behind "
              "the capsule.",
        "de": "**Körpermodell „Kugel“ bei einer Ein-Membran-Kapsel.** Die "
              "Kugel legt die Membran auf eine gekrümmte Kalotte und "
              "unterschätzt den Druckstau einer flachen Stirnfläche: bei der "
              "B&K 4134 (⌀13,2 mm) bis 3,8 dB bei 20 kHz unter der "
              "NBS-Messung, 2,3 dB RMS über 4–20 kHz; die flache Stirnfläche "
              "im BEM: 0,5 dB (Selbsttest, Gegenprobe 64). Für Messmikrofone "
              "und zylindrische Gehäuse „BEM (Kopf + Körper)“ wählen, „BEM: "
              "Kapsellänge“ auf die Gehäuselänge (Kapsel samt "
              "Vorverstärker; ab ~30 mm ändert sich ≤ 0,3 dB) und „BEM: "
              "Körper-Ø“ auf 0 setzen, sofern kein eigener Körper hinter "
              "der Kapsel sitzt.",
    },
    "warn_grid_capped": {
        "en": "**Fine 3D grid capped at {n} cells per field.** The smallest "
              "hole mouth is resolved with only {c:.1f} instead of {k:.0f} "
              "cells per radius — finer than the coarse grid, but coarser "
              "than the fine-grid rule requires (self-test, check 50).",
        "de": "**Feines 3D-Gitter auf {n} Zellen je Feld begrenzt.** Die "
              "kleinste Lochmündung ist nur mit {c:.1f} statt {k:.0f} "
              "Zellen je Radius aufgelöst — feiner als das grobe Gitter, "
              "aber gröber, als die Regel des feinen Gitters verlangt "
              "(Selbsttest, Gegenprobe 50).",
    },
    "warn_sparse_holes": {
        "en": "**Hole pattern too sparse for the {model} model above about "
              "{f:.1f} kHz.** Some areas of the electrode are up to "
              "{rho:.1f} mm from the nearest through-hole. 1D and 2D smear "
              "the holes out and force the membrane into its global mode "
              "shape above every hole cell. Over large hole-free areas "
              "the film builds up pressure and the tensioned membrane "
              "bulges locally out of its way (the stiffer the film "
              "relative to the membrane tension, the more). Above the "
              "stated frequency the result is no longer backed by the 3D "
              "solver to within 1 dB; with very sparse patterns the "
              "difference reaches 10 dB. With a wide gap the inertia of the "
              "gap air also counts, and near the bulge's own resonance even "
              "a small film force is enough. The 3D solver resolves the "
              "holes and the membrane field (self-test, checks 48 and 53).",
        "de": "**Lochbild oberhalb von etwa {f:.1f} kHz zu spärlich für "
              "das {model}-Modell.** Teile der Elektrode liegen bis zu "
              "{rho:.1f} mm von der nächsten Durchgangsbohrung entfernt. "
              "1D und 2D verschmieren die Löcher und zwingen der Membran "
              "über jeder Lochzelle die globale Modenform auf. Über großen "
              "lochfreien Bereichen staut sich der Film, und die gespannte "
              "Membran beult sich örtlich aus (umso stärker, je steifer "
              "der Film gegenüber der Membranspannung ist). Oberhalb der "
              "genannten Frequenz ist das Ergebnis nicht mehr auf 1 dB "
              "gegen den 3D-Löser abgesichert; bei sehr spärlichen "
              "Lochbildern erreicht die Abweichung 10 dB. Beim weiten "
              "Spalt zählt auch die Trägheit der Spaltluft, und nahe der "
              "Eigenresonanz der Beule reicht schon eine kleine Filmkraft. "
              "Der 3D-Löser löst Löcher und Membranfeld auf (Selbsttest, "
              "Gegenproben 48 und 53).",
    },
    "warn_ring_repr": {
        "en": "**Hole circles: the {model} model is not reliable above "
              "about {f:.2f} kHz.** Around a hole circle the gap pressure "
              "changes strongly with radius. The 2D model computes the film "
              "there exactly (macro element), but the membrane vibrates in "
              "one fixed shape and cannot follow this pressure field (the "
              "1D model lumps the circles anyway). The check uses the band "
              "representation as an indicator: above the stated frequency "
              "it changes by more than {db:.1f} dB with the band width. The "
              "3D solver deviates by 1 dB and more only above that; in 80 "
              "test cases the warning always came first (self-test, checks "
              "53 and 60). The check is cautious: with two hole circles it "
              "can warn well before a real deviation appears. Use the 3D "
              "solver for this range.",
        "de": "**Lochkreise: das {model}-Modell ist oberhalb von etwa "
              "{f:.2f} kHz nicht belastbar.** Um einen Lochkreis ändert "
              "sich der Spaltdruck radial stark. Das 2D-Modell rechnet den "
              "Film dort exakt (Makroelement), aber die Membran schwingt in "
              "einer festen Form und folgt diesem Druckfeld nicht (das "
              "1D-Modell fasst die Lochkreise ohnehin pauschal). Angezeigt "
              "wird das über die Banddarstellung: oberhalb der genannten "
              "Frequenz ändert sie sich um mehr als {db:.1f} dB mit der "
              "Bandbreite. Der 3D-Löser weicht erst danach um 1 dB und mehr "
              "ab; in 80 Prüffällen kam die Warnung immer zuerst "
              "(Selbsttest, Gegenproben 53 und 60). Die Prüfung ist "
              "vorsichtig: bei zwei Lochkreisen kann sie deutlich vor einer "
              "echten Abweichung warnen. Für diesen Bereich den 3D-Löser "
              "verwenden.",
    },
    "lbl_bem_dia": {
        "en": "BEM: body Ø [mm]",
        "de": "BEM: Körper-Ø [mm]",
    },
    "help_bem_dia": {
        "en": "Microphone-body cylinder below the capsule head; 0 = "
              "free-standing head (disc reference).",
        "de": "Mikrofonkörper-Zylinder unter dem "
              "Kapselkopf; 0 = frei stehender Kopf "
              "(Scheiben-Referenz).",
    },
    "lbl_bem_gap": {
        "en": "BEM: air gap head→body [mm]",
        "de": "BEM: Luftspalt Kopf→Körper [mm]",
    },
    "help_bem_gap": {
        "en": "Axial distance between the head's rear face and the "
              "body's top face.",
        "de": "Axialer Abstand zwischen Kopf-Rück"
              "seite und Körper-Oberseite.",
    },
    "lbl_bem_len": {
        "en": "BEM: body length [mm]",
        "de": "BEM: Körperlänge [mm]",
    },
    "help_bem_len": {
        "en": "Length of the body cylinder (finite, capped with "
              "rounded fillets).",
        "de": "Länge des Körperzylinders (endlich, "
              "verrundet gekappt).",
    },
    "lbl_ring_vent": {
        "en": "Edge vent width [µm]",
        "de": "Randspalt-Breite [µm]",
    },
    "help_ring_vent": {
        "en": "CONTINUOUS ring gap around the backplate (B&K-style "
              "measurement capsules): a circumferential channel of this "
              "radial width connects the air gap AT THE RIM to the rear "
              "volume. 0 = rim sealed (previous behaviour: air could only "
              "leave through the holes). This is NOT what the clearance "
              "ring does — that one is a groove IN the electrode face "
              "(a relief or a dead-end stub) and never opens a path to "
              "the rear. Modelled as a thermoviscous SLIT LINE (exact "
              "low-frequency limits R = 12μL/(b·w³), M = (6/5)ρ₀L/(b·w), "
              "isothermal compliance V/P_atm), and the film's rim "
              "boundary becomes a port instead of a no-flux wall. A "
              "plate WITHOUT holes then gets the analytic edge "
              "resistance R = 3μ/(2πh³) — much larger than a perforated "
              "plate, since the air must travel all the way out. Gates: "
              "single/dual only, not combined with spacer/rear plate "
              "(K103). The 3D solver carries the same ring channel (verified "
              "against 2D in the piston limit, 0.4 dB). NOTE: with a "
              "SOFT membrane 3D reads several dB higher — a free "
              "membrane evades the long edge path by working near the "
              "rim, which the single-mode 2D model cannot represent. "
              "For edge-vented designs 3D is the more reliable mode.",
        "de": "DURCHGEHENDER Ringspalt um die Backplate "
              "(B&K-artige Messkapseln): ein umlaufender "
              "Kanal dieser radialen Breite verbindet den "
              "Luftspalt AM RAND mit dem Rückvolumen. "
              "0 = Rand dicht (bisheriges Verhalten: die "
              "Luft konnte den Spalt nur durch die "
              "Bohrungen verlassen). Das kann der "
              "Clearance-Ring NICHT leisten — der ist eine "
              "Nut IN der Elektrodenfläche (Freistich bzw. "
              "Sack-Stub) und öffnet nie einen Weg nach "
              "hinten. Modelliert als thermoviskose "
              "SCHLITZLEITUNG (exakte Tieftongrenzwerte "
              "R = 12μL/(b·w³), M = (6/5)ρ₀L/(b·w), "
              "isotherme Nachgiebigkeit V/P_atm); der "
              "Filmrand wird vom dichten Neumann-Rand zum "
              "Port. Eine Platte OHNE Bohrungen bekommt "
              "dann den analytischen Randwiderstand "
              "R = 3μ/(2πh³) — viel größer als bei "
              "gelochter Platte, weil die Luft den ganzen "
              "Weg nach außen muss. Gatter: nur "
              "single/dual, nicht mit Spacer/Rückplatte "
              "(K103). Der 3D-Löser führt denselben "
              "Ringkanal (gegen 2D im Kolben-Grenzfall "
              "verifiziert, 0,4 dB). HINWEIS: bei WEICHER "
              "Membran liegt 3D mehrere dB höher — eine "
              "freie Membran umgeht den langen Randweg, "
              "indem sie bevorzugt außen arbeitet; das kann "
              "das Einmoden-2D-Modell nicht abbilden. Für "
              "randbelüftete Bauformen ist 3D der "
              "belastbarere Modus.",
    },
    "lbl_ring_vent_len": {
        "en": "Edge vent channel length [mm]",
        "de": "Randspalt-Kanallänge [mm]",
    },
    "help_ring_vent_len": {
        "en": "Axial length of the ring channel; 0 = use the backplate "
              "thickness.",
        "de": "Axiale Länge des Ringkanals; 0 = "
              "Backplate-Dicke verwenden.",
    },
    "cap_bem": {
        "en": "⏳ BEM solves a boundary-element system per frequency "
              "point, and the cost grows with the SQUARE of the number "
              "of mesh points. A bare capsule head needs ~50 points "
              "(~0.02 s per frequency), with a microphone body ~150 "
              "(~0.1 s per frequency); long slim bodies need more. With "
              "“Interpolate diffraction (BEM)” switched on, only some "
              "30–80 frequencies are solved. Every "
              "frequency is solved once — directivity and self-noise "
              "reuse that solution.",
        "de": "⏳ BEM rechnet je Frequenzpunkt ein Randelementsystem, "
              "und der Aufwand wächst QUADRATISCH mit der Zahl der "
              "Netzpunkte. Der nackte Kapselkopf braucht ~50 Punkte "
              "(~0,02 s je Frequenz), mit Mikrofonkörper ~150 (~0,1 s je "
              "Frequenz); lange schlanke Körper brauchen mehr. Mit "
              "„Beugung (BEM) interpolieren“ werden nur etwa 30–80 "
              "Frequenzen gerechnet. Jede Frequenz wird "
              "nur EINMAL gelöst — Richtdiagramm und Eigenrauschen "
              "greifen darauf zurück.",
    },

    # ------------------------- Spaltfilm-Modell -------------------------
    "exp_squeeze": {"en": "Gap-film model", "de": "Spaltfilm-Modell"},
    "lbl_2d": {
        "en": "2D field model (modified Reynolds equation)",
        "de": "2D-Feldmodell (modifizierte Reynolds-Gleichung)",
    },
    "help_2d": {
        "en": "Off: the gap field is solved in closed form for EVENLY "
              "distributed holes and a uniform gap (membrane in its "
              "fundamental mode; through holes as the path to the rear, "
              "blind holes as dead ends). Fast and exact for even hole "
              "patterns.\n\n"
              "On: the same modified Reynolds equation (Homentcovschi & "
              "Miles) on a radial grid. In addition it knows the hole "
              "layout (pitch circles, PCD), the local gap of the "
              "deflected membrane and the clearance ring. Somewhat "
              "slower.",
        "de": "Aus: das Spaltfeld wird für GLEICHMÄSSIG verteilte "
              "Löcher und gleichförmigen Spalt geschlossen gelöst "
              "(Membran in ihrer Grundmode; Durchgangslöcher als Weg "
              "nach hinten, Sacklöcher als Sackgassen). Schnell und "
              "für gleichmäßige Lochmuster exakt.\n\n"
              "An: dieselbe modifizierte Reynolds-Gleichung "
              "(Homentcovschi & Miles) auf einem Radialgitter. Sie "
              "kennt zusätzlich die Lochlage (Lochkreise, PCD), den "
              "örtlichen Spalt der durchgebogenen Membran und den "
              "Freistich. Etwas langsamer.",
    },
    "cap_2d": {
        "en": "The pitch circles in the Backplate section now control "
              "the radial hole distribution in the gap field.",
        "de": "Die Lochkreise im Abschnitt Backplate steuern "
              "jetzt die radiale Lochverteilung im Spaltfeld.",
    },
    "lbl_3d": {
        "en": "3D field model (discrete holes, r-φ sandwich)",
        "de": "3D-Feldmodell (diskrete Löcher, r-φ-Sandwich)",
    },
    "help_3d": {
        "en": "Full (r, φ) field model: all gap films AND the membrane(s) "
              "as fields; through and blind holes sit DISCRETELY at their "
              "positions (azimuthal inflow and partially decoupled blind "
              "holes are resolved; damps the internal Helmholtz resonance "
              "realistically). All architectures with through holes: "
              "single/dual route the discrete holes into a manifold node "
              "terminated by the same lumped rear assembly as 1D/2D "
              "(spacer/rear plate, delay line, cavity). Dual diaphragm "
              "with center gap > 0 computes the TWO-PIECE electrode (K67 "
              "type): center gap as a third film, stepped bores as a "
              "two-port chain per hole, electrode halves rotated against "
              "each other. Takes precedence over the 2D switch. Since "
              "Gegenprobe 27 the membrane outsides also carry radiation "
              "impedance and fabric via collector nodes (before that, "
              "fabric had NO effect in 3D). "
              "CONSIDERABLY slower (on one core ~0.3–2 s per frequency "
              "point: one-piece ~0.5 s, dual backplate and K67 type "
              "~1.5–2 s) — reduce frequency points!",
        "de": "Volles (r, φ)-Feldmodell: alle Spaltfilme UND "
              "die Membran(en) als Felder, Durchgangs- und "
              "Sacklöcher sitzen DISKRET an ihren Positionen "
              "(azimutale Zuströmung und teilentkoppelte Sack-"
              "löcher werden aufgelöst; bedämpft die interne "
              "Helmholtz-Resonanz realistisch). Alle Bauformen "
              "mit Durchgangslöchern: single/dual führen die "
              "diskreten Löcher in einen Sammelknoten, dessen "
              "Abschluss dieselbe Lumped-Rückbaugruppe wie bei "
              "1D/2D bildet (Spacer/Rückplatte, Laufzeitglied, "
              "Hohlraum). Doppelmembran mit Mittelabstand > 0 "
              "rechnet die ZWEITEILIGE Elektrode (K67-Typ): "
              "Zwischenspalt als dritter Film, Stufenbohrungen "
              "als Zweitor-Kette je Loch, Elektrodenhälften "
              "gegeneinander verdreht. Hat Vorrang vor dem "
              "2D-Schalter. Seit Gegenprobe 27 tragen auch die "
              "Membranaußenseiten Strahlungsimpedanz und Gewebe "
              "über Sammelknoten (vorher blieb Gewebe im "
              "3D-Modus wirkungslos). DEUTLICH langsamer "
              "(auf einem Kern ~0,3–2 s je Frequenzpunkt: "
              "einteilig ~0,5 s, Doppel-Backplate und K67-Typ "
              "~1,5–2 s) — Frequenzpunkte reduzieren!",
    },
    "lbl_grid_fine": {
        "en": "Fine 3D grid",
        "de": "Feines 3D-Gitter",
    },
    "help_grid_fine": {
        "en": "Resolution of the 3D solver's (r, φ) grid. Off = COARSE "
              "(default, fast): hole mouths are only about one cell per "
              "radius wide. The mouth edges follow the true circular "
              "outline (self-test, check 51), so in the test capsules the "
              "level usually lies within ~0.2 dB of finer grids; where "
              "mouths are smaller than a cell (e.g. 12 small holes on "
              "the 96-cell ring) up to ~0.5 dB, the 180° rejection up to "
              "~1 dB. On = FINE: every hole mouth gets at least 2 cells "
              "per radius, radially and azimuthally, and both directions "
              "are at least 1.5× finer than coarse — remainder ~0.1 dB. "
              "Meant as a reference run for the final design, with few "
              "frequency points. Only active with the 3D field model.",
        "de": "Auflösung des (r, φ)-Gitters des 3D-Lösers. Aus = GROB "
              "(Standard, schnell): Lochmündungen sind nur etwa eine "
              "Zelle je Radius breit. Ihre Ränder folgen der wahren "
              "Kreiskontur (Selbsttest, Gegenprobe 51), an den "
              "Prüfkapseln liegt der Pegel damit meist auf ~0,2 dB bei "
              "feineren Gittern; wo Mündungen kleiner als eine Zelle "
              "sind (z. B. 12 kleine Löcher auf dem 96er-Raster), bis "
              "~0,5 dB, die 180°-Dämpfung bis ~1 dB. Ein = FEIN: jede "
              "Lochmündung bekommt mindestens 2 Zellen je Radius, radial "
              "wie azimutal, und beide Richtungen sind mindestens 1,5-mal "
              "feiner als grob — Rest ~0,1 dB. Als Referenzrechnung für "
              "den Endstand gedacht, mit wenigen Frequenzpunkten. Nur mit "
              "dem 3D-Feldmodell wirksam.",
    },
    "lbl_interpol_bem": {
        "en": "Interpolate diffraction (BEM)",
        "de": "Beugung (BEM) interpolieren",
    },
    "help_interpol_bem": {
        "en": "On (default): the boundary element method computes some "
              "30–80 frequencies for the head shape and interpolates the "
              "pressure on its surface in between. It only stops when "
              "freshly computed control frequencies agree with the "
              "prediction to 0.01 % twice in a row; otherwise every "
              "frequency is computed. The result applies to every capsule "
              "with the same head, so changes to holes, gap or voltage cost "
              "no new diffraction computation. The polar patterns are always "
              "computed individually. Off: every frequency is computed "
              "individually, interpolated values are never used.",
        "de": "An (Standard): Das Randelementverfahren rechnet für die "
              "Kopfform rund 30–80 Frequenzen und interpoliert den Druck an "
              "ihrer Oberfläche dazwischen. Es hört erst auf, wenn frisch "
              "gerechnete Kontrollfrequenzen zweimal nacheinander auf 0,01 % "
              "mit der Vorhersage übereinstimmen; sonst wird jede Frequenz "
              "gerechnet. Das Ergebnis gilt für jede Kapsel mit demselben "
              "Kopf: Änderungen an Löchern, Spalt oder Spannung kosten keine "
              "neue Beugungsrechnung. Die Richtdiagramme werden immer "
              "einzeln gerechnet. Aus: Jede Frequenz wird einzeln gerechnet, "
              "interpolierte Werte werden nie verwendet.",
    },
    "lbl_interpol": {
        "en": "Interpolate 3D frequencies",
        "de": "3D-Frequenzen interpolieren",
    },
    "help_interpol": {
        "en": "On (default): the app computes only as many frequencies as "
              "needed and interpolates the rest with a rational function. "
              "It does not guess whether that is enough: in every round "
              "freshly computed control frequencies are compared with the "
              "prediction, and only when they agree to 0.1 % (0.009 dB) "
              "twice in a row does it stop. The number of computed "
              "frequencies and the measured deviation are shown above the "
              "results. If the limit is not reached, every frequency is "
              "computed. Off: every frequency is computed individually; "
              "those already computed are reused, interpolated values "
              "never. Only active with the 3D field model.",
        "de": "An (Standard): Die App rechnet nur so viele Frequenzen wie "
              "nötig und interpoliert den Rest mit einer rationalen "
              "Funktion. Ob das reicht, schätzt sie nicht: In jeder Runde "
              "vergleicht sie frisch gerechnete Kontrollfrequenzen mit der "
              "Vorhersage und hört erst auf, wenn beide zweimal "
              "nacheinander auf 0,1 % (0,009 dB) übereinstimmen. Die Zahl "
              "der gerechneten Frequenzen und die gemessene Abweichung "
              "stehen über den Ergebnissen. Wird die Grenze nicht erreicht, "
              "rechnet sie jede Frequenz. Aus: Jede Frequenz wird einzeln "
              "gerechnet; schon gerechnete werden weiterverwendet, "
              "interpolierte Werte nie. Nur mit dem 3D-Feldmodell aktiv.",
    },
    "cap_grid_fine": {
        "en": "⏳ Fine grid: 2–6× the cells, about 0.3–3 s per computed "
              "frequency on one core (K67 type ~2 s) and up to about "
              "0.6 GB of memory. The result is cached per parameter set.",
        "de": "⏳ Feines Gitter: 2- bis 6-mal so viele Zellen, etwa "
              "0,3–3 s je gerechneter Frequenz auf einem Kern (K67-Typ "
              "~2 s) und bis zu etwa 0,6 GB Speicher. Das Ergebnis wird "
              "je Parametersatz gespeichert.",
    },
    "lbl_rot_auto": {
        "en": "Half rotation automatic (half hole pitch)",
        "de": "Verdrehung der Hälften automatisch (halbe Lochteilung)",
    },
    "help_rot_auto": {
        "en": "K67 type only (center gap > 0): the real electrode halves "
              "are rotated so the through holes do not face each other — "
              "automatically 180°/n_through_holes (with 60 holes that is "
              "3°). Aligned holes (0°) short-circuit the cardioid phase "
              "shifter through the center gap: shallower 180° "
              "cancellation, higher sensitivity.",
        "de": "Nur K67-Typ (Mittelabstand > 0): die realen "
              "Elektrodenhälften sind so verdreht, dass die "
              "Durchgangslöcher nicht zueinander zeigen — "
              "automatisch 180°/n_Durchgangslöcher (bei 60 "
              "Löchern also 3°). Ausgerichtete Löcher (0°) "
              "kurzschließen den Nieren-Phasenschieber "
              "durch den Zwischenspalt: flachere 180°-Aus"
              "löschung, höhere Empfindlichkeit.",
    },
    "lbl_rot_deg": {
        "en": "Rotation of electrode halves [°]",
        "de": "Verdrehung der Elektrodenhälften [°]",
    },
    "help_rot_deg": {
        "en": "0° = through holes of both halves face each other (short-"
              "circuits the phase shifter); half pitch = maximum offset "
              "as on the real K67.",
        "de": "0° = Durchgangslöcher beider Hälften "
              "zeigen aufeinander (Kurzschluss des "
              "Phasenschiebers); halbe Teilung = "
              "maximaler Versatz wie an der realen "
              "K67.",
    },
    "cap_3d": {
        "en": "⏳ 3D solves one large system of equations per computed "
              "frequency (coarse grid ~0.1–1 s, fine ~0.3–3 s). With "
              "interpolation usually 25–140 computed frequencies suffice, "
              "however many points are shown. Results are cached per "
              "parameter set — reruns without changes are instant.",
        "de": "⏳ 3D löst je gerechneter Frequenz ein großes "
              "Gleichungssystem (grobes Gitter ~0,1–1 s, feines ~0,3–3 s). "
              "Mit Interpolation reichen meist 25–140 gerechnete "
              "Frequenzen, egal wie viele Punkte angezeigt werden. "
              "Ergebnisse werden je Parametersatz gespeichert — ein neuer "
              "Lauf ohne Änderung ist sofort da.",
    },

    # ------------------------- Simulation -------------------------------
    "exp_sim": {"en": "Simulation", "de": "Simulation"},
    "lbl_npts": {"en": "Frequency points", "de": "Frequenzpunkte"},
    "lbl_norm": {
        "en": "Normalize amplitude to 1 kHz",
        "de": "Amplitude auf 1 kHz normieren",
    },
    "lbl_dirf": {
        "en": "Polar pattern frequencies [Hz]",
        "de": "Richtdiagramm-Frequenzen [Hz]",
    },

    # ------------------------- Fortschritt / Fehler ---------------------
    "prog_fmt": {
        "en": "⚙️ Computing — {label} … {pct:.0f} %",
        "de": "⚙️ Berechnung — {label} … {pct:.0f} %",
    },
    "prog_fmt_eta": {
        "en": "⚙️ Computing — {label} … {pct:.0f} % · about {eta} left",
        "de": "⚙️ Berechnung — {label} … {pct:.0f} % · noch etwa {eta}",
    },
    "prog_fmt_offen": {
        "en": "⚙️ Computing — {label} …",
        "de": "⚙️ Berechnung — {label} …",
    },
    "prog_bem": {
        "en": "Diffraction at the head (BEM)",
        "de": "Beugung am Kopf (BEM)",
    },
    "prog_interpol_start": {
        "en": "3D field model: computing the first frequencies",
        "de": "3D-Feldmodell: erste Frequenzen rechnen",
    },
    "prog_interpol": {
        "en": "3D field model: {n} frequencies computed, deviation of the "
              "interpolation {pct} % (target 0.1 %)",
        "de": "3D-Feldmodell: {n} Frequenzen gerechnet, Abweichung der "
              "Interpolation {pct} % (Ziel 0,1 %)",
    },
    "prog_3d_probe": {
        "en": "3D field model: timing one frequency",
        "de": "3D-Feldmodell: Rechenzeit einer Frequenz messen",
    },
    "info_3d_estimate": {
        "en": "3D calculation: {n} frequencies are still to be computed, "
              "about {t:.1f} s each (just measured on this computer) — "
              "together about {min:.0f} min. Fewer points (Simulation), "
              "fewer directivity frequencies or the coarse grid shorten it.",
        "de": "3D-Rechnung: {n} Frequenzen fehlen noch, je etwa {t:.1f} s "
              "(eben auf diesem Rechner gemessen) — zusammen etwa "
              "{min:.0f} min. Weniger Punkte (Simulation), weniger "
              "Richtfrequenzen oder das grobe Gitter verkürzen das.",
    },
    "info_3d_estimate_par": {
        "en": "3D calculation: {n} frequencies are still to be computed, "
              "about {t:.1f} s each (just measured on this computer), in "
              "{w} processes in parallel — together about {min:.0f} min. "
              "Fewer points (Simulation), fewer directivity frequencies or "
              "the coarse grid shorten it.",
        "de": "3D-Rechnung: {n} Frequenzen fehlen noch, je etwa {t:.1f} s "
              "(eben auf diesem Rechner gemessen), in {w} Prozessen "
              "parallel — zusammen etwa {min:.0f} min. Weniger Punkte "
              "(Simulation), weniger Richtfrequenzen oder das grobe Gitter "
              "verkürzen das.",
    },
    "info_3d_estimate_interpol": {
        "en": "3D calculation: {n} frequencies are still missing. With "
              "interpolation usually {lo}–{hi} of them have to be computed, "
              "about {t:.1f} s each (just measured on this computer; "
              "processes in parallel: {w}) — together about "
              "{min_lo:.1f}–{min_hi:.1f} min. How many it takes is only "
              "known at the end. The coarse grid shortens it.",
        "de": "3D-Rechnung: {n} Frequenzen fehlen noch. Mit Interpolation "
              "müssen davon meist {lo}–{hi} gerechnet werden, je etwa "
              "{t:.1f} s (eben auf diesem Rechner gemessen; Prozesse "
              "parallel: {w}) — zusammen etwa {min_lo:.1f}–{min_hi:.1f} min. "
              "Wie viele es werden, steht erst am Ende fest. Das grobe "
              "Gitter verkürzt das.",
    },
    "btn_3d_start": {
        "en": "Start 3D calculation (about {min:.0f} min)",
        "de": "3D-Rechnung starten (etwa {min:.0f} min)",
    },
    "warn_3d_mem_est": {
        "en": "3D calculation paused: one frequency of this 3D model needs "
              "an estimated {lo:.1f}–{hi:.1f} GB of memory (the range comes "
              "from the hole pattern; the exact figure is known only after "
              "the first frequency), but only {frei:.1f} GB can be used "
              "safely. If memory runs out, the system terminates the app. "
              "2D — or, on the fine grid, the coarse 3D grid — needs far "
              "less.",
        "de": "3D-Rechnung angehalten: Eine Frequenz dieses 3D-Modells "
              "braucht schätzungsweise {lo:.1f}–{hi:.1f} GB Arbeitsspeicher "
              "(die Spanne kommt vom Bohrbild; genau steht der Wert erst "
              "nach der ersten Frequenz fest), sicher nutzbar sind aber nur "
              "{frei:.1f} GB. Reicht der Speicher nicht, beendet das System "
              "die App. 2D — oder, im feinen Gitter, das grobe 3D-Gitter — "
              "braucht weit weniger.",
    },
    "warn_3d_mem_count": {
        "en": "3D calculation paused: one frequency of this 3D model needs "
              "about {hi:.1f} GB of memory (counted from the frequency "
              "already computed), but only {frei:.1f} GB can be used "
              "safely. If memory runs out, the system terminates the app. "
              "2D — or, on the fine grid, the coarse 3D grid — needs far "
              "less.",
        "de": "3D-Rechnung angehalten: Eine Frequenz dieses 3D-Modells "
              "braucht etwa {hi:.1f} GB Arbeitsspeicher (gezählt an der "
              "schon gerechneten Frequenz), sicher nutzbar sind aber nur "
              "{frei:.1f} GB. Reicht der Speicher nicht, beendet das System "
              "die App. 2D — oder, im feinen Gitter, das grobe 3D-Gitter — "
              "braucht weit weniger.",
    },
    "btn_3d_mem": {
        "en": "Calculate anyway",
        "de": "Trotzdem rechnen",
    },
    "prog_build": {"en": "building model", "de": "Modell aufbauen"},
    "prog_par": {
        "en": "3D field model: {n} frequencies in {w} processes",
        "de": "3D-Feldmodell: {n} Frequenzen in {w} Prozessen",
    },
    "prog_fr": {"en": "frequency response", "de": "Frequenzgang"},
    "prog_noise": {"en": "self-noise", "de": "Eigenrauschen"},
    "prog_di": {
        "en": "polar pattern {f:.0f} Hz",
        "de": "Richtdiagramm {f:.0f} Hz",
    },
    "err_params": {
        "en": "⚠️ Invalid parameter combination: {exc}",
        "de": "⚠️ Ungültige Parameterkombination: {exc}",
    },

    # ------------------------- Kennwerte --------------------------------
    "met_sens": {
        "en": "Sensitivity @ 1 kHz",
        "de": "Empfindlichkeit @ 1 kHz",
    },
    "help_met_sens": {
        "en": "{db:.1f} dB re 1 V/Pa (open circuit, without stray "
              "capacitance)",
        "de": "{db:.1f} dB re 1 V/Pa (Leerlauf, ohne Streukapazität)",
    },
    "met_disp": {
        "en": "Membrane displacement @ 1 kHz",
        "de": "Membranauslenkung @ 1 kHz",
    },
    "help_met_disp": {
        "en": "Largest movement anywhere on the (front) membrane per "
              "pascal of sound from the front; 1 Pa is 94 dB SPL. Area "
              "mean: {m:.3g} nm/Pa. This is the movement around the rest "
              "position; the static deflection caused by the bias "
              "({w0:.1f} µm) is not included.",
        "de": "Größte Bewegung irgendwo auf der (Front-)Membran je Pascal "
              "Schall von vorn; 1 Pa sind 94 dB Schalldruckpegel. "
              "Flächenmittel: {m:.3g} nm/Pa. Das ist die Bewegung um die "
              "Ruhelage; die statische Durchbiegung durch die Vorspannung "
              "({w0:.1f} µm) ist nicht enthalten.",
    },
    "help_disp_est": {
        "en": "1D/2D compute only the area mean. The largest value is "
              "estimated from the shape of the fundamental mode; the 3D "
              "model computes it locally, also above the holes "
              "(Gegenprobe 89).",
        "de": "1D/2D berechnen nur das Flächenmittel. Der größte Wert ist "
              "mit der Form der Grundmode geschätzt; das 3D-Modell "
              "berechnet ihn örtlich, auch über den Löchern "
              "(Gegenprobe 89).",
    },
    "met_fres": {"en": "Membrane resonance", "de": "Membranresonanz"},
    "help_met_fres": {
        "en": "Consistency check from tension/bending stiffness: "
              "{f:.0f} Hz",
        "de": "Konsistenz-Check aus Vorspannung/Biegesteifigkeit: "
              "{f:.0f} Hz",
    },
    "met_c0": {
        "en": "Static capacitance C₀",
        "de": "Ruhekapazität C₀",
    },
    "help_met_c0": {
        "en": "per backplate · architecture: {n} backplate(s)",
        "de": "je Backplate · Architektur: {n} Backplate(s)",
    },
    "met_soft": {
        "en": "Spring softening (bias)",
        "de": "Feder-Erweichung (Bias)",
    },
    "help_met_soft": {
        "en": "Share of the membrane stiffness consumed by the "
              "electrostatic attraction at the operating point. Pull-in "
              "voltage of this configuration: ≈ {upi}; static deflection "
              "{w0:.1f} µm (residual center gap {hmin:.1f} µm).",
        "de": "Anteil der Membransteifigkeit, den die elektrostatische "
              "Anziehung am Arbeitspunkt aufzehrt. Pull-in-Spannung "
              "dieser Konfiguration: ≈ {upi}; statische Durchbiegung "
              "{w0:.1f} µm (Restspalt Mitte {hmin:.1f} µm).",
    },
    "met_tau_ext": {
        "en": "External delay τ_ext",
        "de": "Externe Laufzeit τ_ext",
    },
    "help_tau_ext": {
        "en": "Front-to-rear transfer G(180°) of the sound field around "
              "the capsule body (axial body diffraction), evaluated as "
              "phase at {f:.0f} Hz. Equivalent path length: {d:.1f} mm.",
        "de": "Front-Rück-Übertragung G(180°) des Schallfelds um "
              "den Kapselkörper (axiale Körperbeugung), als Phase "
              "bei {f:.0f} Hz ausgewertet. "
              "Äquivalente Wegstrecke: {d:.1f} mm.",
    },
    "met_tau_int": {
        "en": "Internal delay τ_int",
        "de": "Interne Laufzeit τ_int",
    },
    "help_tau_int": {
        "en": "Reverse transfer D_r of the internal phase-shifter network "
              "(bores, gap films, spacer, rear side), evaluated as phase "
              "at {f:.0f} Hz — frequency dependent, since it is an RC "
              "phase shifter with film inertia. Equivalent path length: "
              "{d:.1f} mm.",
        "de": "Rück-Übertragung D_r des internen Phasenschieber-"
              "Netzwerks (Bohrungen, Spaltfilme, Spacer, Rückseite), "
              "als Phase bei {f:.0f} Hz "
              "ausgewertet — frequenzabhängig, da RC-Phasenschieber "
              "mit Filmträgheit. Äquivalente Wegstrecke: "
              "{d:.1f} mm.",
    },
    "met_ratio": {
        "en": "Ratio internal / external",
        "de": "Verhältnis intern / extern",
    },
    "delta_ratio": {
        "en": "{d:+.0f} % vs. matched",
        "de": "{d:+.0f} % vs. Anpassung",
    },
    "help_ratio": {
        "en": "≈ 1: delays matched → deepest cancellation at 180°. < 1: "
              "internal delay too short — the pattern minimum moves "
              "before 180° (towards hypercardioid). > 1: internal delay "
              "too long — the minimum stays pinned at 180° but the "
              "cancellation gets shallower. Only meaningful near the "
              "probe frequency if the internal Helmholtz resonance lies "
              "in the band!",
        "de": "≈ 1: Laufzeiten angepasst → tiefste Auslöschung bei "
              "180°. < 1: interne Laufzeit zu kurz — das Pattern-"
              "Minimum wandert vor 180° (Richtung Hyperniere). "
              "> 1: interne Laufzeit zu lang — das Minimum bleibt "
              "bei 180° gepinnt, die Auslöschung wird aber flacher. "
              "Nur nahe der Sondenfrequenz aussagekräftig, wenn die "
              "interne Helmholtz-Resonanz im Band liegt!",
    },
    "met_fh": {
        "en": "Internal Helmholtz resonance",
        "de": "Interne Helmholtz-Resonanz",
    },
    "fh_band": {
        "en": "inside the passband!",
        "de": "im Übertragungsband!",
    },
    "help_fh": {
        "en": "Resonance of the through-hole inertia against the inner "
              "compliance (gap + blind holes), determined as the 90° "
              "phase crossing of D_r. If it lies IN the band, |D_r| "
              "collapses below it and the pattern shape drifts with "
              "frequency (supercardioid → wide cardioid → omni) — "
              "remedies: stepped bores, thinner plate, larger/more "
              "through holes. Healthy: well above the passband.",
        "de": "Resonanz der Durchgangsloch-Trägheit gegen die innere "
              "Nachgiebigkeit (Spalt + Blindlöcher), bestimmt als "
              "90°-Phasendurchgang von D_r. Liegt sie IM Band, "
              "bricht |D_r| darunter ein und die Pattern-Form "
              "wandert über die Frequenz (Superniere → breite Niere "
              "→ Kugel) — Abhilfe: Stufenbohrung, dünnere Platte, "
              "größere/mehr Durchgangslöcher. Gesund: deutlich "
              "oberhalb des Übertragungsbands.",
    },

    # ------------------------- Eigenrauschen ----------------------------
    "met_noise_a": {
        "en": "Self-noise (A)",
        "de": "Eigenrauschen (A)",
    },
    "help_noise_a": {
        "en": "Thermal-acoustic equivalent input noise of the CAPSULE "
              "alone (A-weighted, IEC 61672), referred to the free-field "
              "sound pressure — the physical noise floor of this geometry "
              "from the fluctuation-dissipation theorem (every acoustic "
              "resistance: gap film, holes, fabric, radiation). Excludes "
              "the FET/amplifier, which usually dominates a real "
              "microphone's data-sheet self-noise.",
        "de": "Thermisch-akustisches Ersatzrauschen der KAPSEL allein "
              "(A-bewertet, IEC 61672), bezogen auf den freien "
              "Feld-Schalldruck — die physikalische Rauschuntergrenze "
              "dieser Geometrie aus dem Fluktuations-Dissipations-Theorem "
              "(jeder akustische Widerstand: Spaltfilm, Bohrungen, "
              "Gewebe, Strahlung). OHNE FET/Verstärker, der das "
              "Datenblatt-Eigenrauschen eines realen Mikrofons meist "
              "dominiert.",
    },
    "met_noise_z": {
        "en": "Self-noise (lin.)",
        "de": "Eigenrauschen (lin.)",
    },
    "help_noise_z": {
        "en": "Unweighted (linear/Z) equivalent input noise level, "
              "integrated 20 Hz – 20 kHz. Always higher than the "
              "A-weighted value.",
        "de": "Unbewerteter (linearer/Z) Ersatzgeräuschpegel, integriert "
              "20 Hz – 20 kHz. Liegt stets über dem A-bewerteten Wert.",
    },
    "met_snr": {
        "en": "S/N @ 94 dB SPL",
        "de": "Störabstand @ 94 dB SPL",
    },
    "help_snr": {
        "en": "Signal-to-noise ratio at 1 Pa (94 dB SPL) = 94 dB − "
              "self-noise(A). Capsule-only reference; a real microphone's "
              "S/N is lower because of the electronics.",
        "de": "Störabstand bei 1 Pa (94 dB SPL) = 94 dB − "
              "Eigenrauschen(A). Nur die Kapsel; der Störabstand eines "
              "realen Mikrofons ist wegen der Elektronik geringer.",
    },
    "met_noise_dom": {
        "en": "Dominant noise path",
        "de": "Dominanter Rauschpfad",
    },
    "help_noise_dom": {
        "en": "The path contributing most of the A-weighted noise power. "
              "Contributions: front {f:.1f} / membrane film {m:.1f} / rear "
              "path {r:.1f} dB(A). The rear path is the cardioid "
              "phase-shifter network (gaps, holes, delay line, cavity) — "
              "the very resistances that form the polar pattern are the "
              "noise source.",
        "de": "Der Pfad mit dem größten Anteil an der A-bewerteten "
              "Rauschleistung. Anteile: Front {f:.1f} / Membranfilm "
              "{m:.1f} / Rückpfad {r:.1f} dB(A). Der Rückpfad ist das "
              "Nieren-Phasenschieber-Netzwerk (Spalte, Bohrungen, "
              "Laufzeitglied, Hohlraum) — genau die Widerstände, die die "
              "Richtcharakteristik bilden, sind die Rauschquelle.",
    },
    "noise_path_front": {"en": "Front", "de": "Front"},
    "noise_path_mem": {"en": "Membrane film", "de": "Membranfilm"},
    "noise_path_rear": {"en": "Rear path", "de": "Rückpfad"},
    "fig_disp_title": {
        "en": "Membrane displacement per pascal (sound from the front)",
        "de": "Membranauslenkung je Pascal (Schall von vorn)",
    },
    "fig_disp_axis": {
        "en": "Displacement [nm/Pa]",
        "de": "Auslenkung [nm/Pa]",
    },
    "cap_disp_interpol": {
        "en": "Largest value: only at the {k} computed frequencies (dots). "
              "Above about 10 kHz it has narrow local peaks that cannot be "
              "interpolated reliably. For every frequency, switch off "
              "“Interpolate 3D frequencies”.",
        "de": "Größter Wert: nur an den {k} gerechneten Frequenzen "
              "(Punkte). Über etwa 10 kHz hat er schmale örtliche Spitzen, "
              "die sich nicht verlässlich interpolieren lassen. Um ihn an "
              "jeder Frequenz zu rechnen, „3D-Frequenzen interpolieren“ "
              "ausschalten.",
    },
    "name_disp_max": {"en": "largest value", "de": "größter Wert"},
    "name_disp_est": {
        "en": "largest value (estimate)",
        "de": "größter Wert (Schätzung)",
    },
    "name_disp_mean": {"en": "area mean", "de": "Flächenmittel"},
    "name_disp_front": {"en": "Front: {s}", "de": "Vorn: {s}"},
    "name_disp_rear": {"en": "Rear: {s}", "de": "Hinten: {s}"},
    "fig_noise_title": {
        "en": "Equivalent input noise density (self-noise)",
        "de": "Äquivalente Eingangs-Rauschdichte (Eigenrauschen)",
    },
    "noise_asd_name": {
        "en": "input noise density",
        "de": "Eingangs-Rauschdichte",
    },
    "noise_asd_axis": {
        "en": "Noise density [dB re 20 µPa/√Hz]",
        "de": "Rauschdichte [dB re 20 µPa/√Hz]",
    },
    "noise_asd_aline": {
        "en": "A-weighted total {v:.1f} dB(A)",
        "de": "A-bewerteter Gesamtpegel {v:.1f} dB(A)",
    },
    "noise_none": {
        "en": "Self-noise could not be evaluated. It needs at least 50 "
              "frequency points between 20 Hz and 20 kHz — increase the "
              "number of frequency points.",
        "de": "Das Eigenrauschen ließ sich nicht auswerten. Es braucht "
              "mindestens 50 Frequenzpunkte zwischen 20 Hz und 20 kHz — "
              "erhöhe die Zahl der Frequenzpunkte.",
    },
    "warn_noise_grid": {
        "en": "Self-noise: the frequency grid is coarse. With only every "
              "second point the A-weighted level changes by {d:.1f} dB. "
              "Increase the number of frequency points for a reliable value.",
        "de": "Eigenrauschen: Das Frequenzraster ist grob. Mit nur jedem "
              "zweiten Punkt ändert sich der A-Pegel um {d:.1f} dB. Erhöhe "
              "die Zahl der Frequenzpunkte für einen verlässlichen Wert.",
    },

    # ------------------------- Hauptbereich -----------------------------
    "cap_default_stored": {
        "en": "Default model: stored results of the fine 3D field model "
              "(generated {datum}, {min:.0f} min of computation). Any "
              "change is computed live; another directivity frequency "
              "costs only its own solution.",
        "de": "Voreinstellung: gespeicherte Ergebnisse des feinen "
              "3D-Feldmodells (erzeugt {datum}, {min:.0f} min Rechenzeit). "
              "Jede Änderung wird live gerechnet; eine weitere "
              "Richtfrequenz kostet nur ihre eigene Lösung.",
    },
    "cap_3d_reused": {
        "en": "3D field model: {n} frequencies taken from the stored "
              "default (same capsule, only points or directivity "
              "frequencies differ); only the others were computed.",
        "de": "3D-Feldmodell: {n} Frequenzen aus der gespeicherten "
              "Voreinstellung übernommen (dieselbe Kapsel, nur Punktzahl "
              "oder Richtfrequenzen anders); gerechnet wurden nur die "
              "übrigen.",
    },
    "cap_3d_process": {
        "en": "3D field model: {n} frequencies taken from earlier runs of "
              "this capsule on this server; only the others were computed.",
        "de": "3D-Feldmodell: {n} Frequenzen aus früheren Rechnungen dieser "
              "Kapsel auf diesem Server übernommen; gerechnet wurden nur die "
              "übrigen.",
    },
    "cap_interpol_bem": {
        "en": "Diffraction (BEM): {n} frequencies computed for this head "
              "shape, the others interpolated. Deviation measured at the "
              "last {k} control frequencies: at most {pct:.1g} %. To compute "
              "every frequency, switch off “Interpolate diffraction (BEM)”.",
        "de": "Beugung (BEM): {n} Frequenzen für diese Kopfform gerechnet, "
              "die übrigen interpoliert. An den letzten {k} "
              "Kontrollfrequenzen gemessene Abweichung: höchstens "
              "{pct:.1g} %. Um jede Frequenz zu rechnen, „Beugung (BEM) "
              "interpolieren“ ausschalten.",
    },
    "cap_interpol": {
        "en": "3D field model: {n} of {plan} frequencies computed, the rest "
              "interpolated. Deviation measured at the last {k} control "
              "frequencies: at most {pct:.2g} % ({db:.2g} dB). To compute "
              "every frequency, switch off “Interpolate 3D frequencies”.",
        "de": "3D-Feldmodell: {n} von {plan} Frequenzen gerechnet, der Rest "
              "interpoliert. An den letzten {k} Kontrollfrequenzen gemessene "
              "Abweichung: höchstens {pct:.2g} % ({db:.2g} dB). Um jede "
              "Frequenz zu rechnen, „3D-Frequenzen interpolieren“ "
              "ausschalten.",
    },
    "info_interpol_failed": {
        "en": "3D field model: the interpolation did not reach its limit of "
              "0.1 % — all {plan} frequencies were computed individually. "
              "The results are not affected, only the computing time.",
        "de": "3D-Feldmodell: Die Interpolation hat ihre Grenze von 0,1 % "
              "nicht erreicht — alle {plan} Frequenzen wurden einzeln "
              "gerechnet. Die Ergebnisse sind davon nicht betroffen, nur die "
              "Rechenzeit.",
    },
    "cap_3d_parallel": {
        "en": "3D field model: {n} frequencies computed in parallel in {w} "
              "processes.",
        "de": "3D-Feldmodell: {n} Frequenzen parallel in {w} Prozessen "
              "gerechnet.",
    },
    "info_default_stale": {
        "en": "The stored results of the default model no longer match "
              "the model code. Regenerate them with `python "
              "voreinstellung.py` (a few minutes) and push them — or compute "
              "the default here (fine 3D field model: minutes with "
              "interpolation, much longer without). For quick results "
              "choose 2D in the sidebar.",
        "de": "Die gespeicherten Ergebnisse der Voreinstellung passen nicht "
              "mehr zum Modellcode. Neu erzeugen mit `python "
              "voreinstellung.py` (einige Minuten) und pushen — oder die "
              "Voreinstellung hier rechnen (feines 3D-Feldmodell: Minuten "
              "mit Interpolation, ohne deutlich länger). Für schnelle "
              "Ergebnisse in der Seitenleiste 2D wählen.",
    },
    "info_default_missing": {
        "en": "No usable stored results for the default model. Generate "
              "them with `python voreinstellung.py` (a few minutes) — or "
              "compute the default here (fine 3D field model: minutes with "
              "interpolation, much longer without). For quick results "
              "choose 2D in the sidebar.",
        "de": "Keine passenden gespeicherten Ergebnisse für die "
              "Voreinstellung. Erzeugen mit `python voreinstellung.py` "
              "(einige Minuten) — oder die Voreinstellung hier rechnen "
              "(feines 3D-Feldmodell: Minuten mit Interpolation, ohne "
              "deutlich länger). Für schnelle Ergebnisse in der "
              "Seitenleiste 2D wählen.",
    },
    "btn_default_compute": {
        "en": "Compute the default now (minutes)",
        "de": "Voreinstellung jetzt rechnen (Minuten)",
    },
    "info_no_dr": {
        "en": "Rear side closed (pressure transducer) — there is no "
              "internal phase-shifter path and therefore no D_r.",
        "de": "Rückseite geschlossen (Druckempfänger) — es gibt keinen "
              "internen Phasenschieber-Pfad und damit kein D_r.",
    },
    "exp_diag": {
        "en": "Derived model parameters (diagnostics)",
        "de": "Abgeleitete Modellparameter (Diagnose)",
    },
    "hd_data": {"en": "Data & export", "de": "Daten & Export"},
    "tab_fr": {"en": "Frequency response", "de": "Frequenzgang"},
    "tab_di": {"en": "Polar pattern", "de": "Richtdiagramm"},
    "lbl_csv": {"en": "CSV format", "de": "CSV-Format"},
    "csv_intl": {
        "en": "Comma / point (international)",
        "de": "Komma / Punkt (international)",
    },
    "csv_excel_de": {
        "en": "Semicolon / comma (Excel DE)",
        "de": "Semikolon / Komma (Excel DE)",
    },
    "btn_csv_fr": {
        "en": "⬇️ Frequency response as CSV",
        "de": "⬇️ Frequenzgang als CSV",
    },
    "btn_csv_di": {
        "en": "⬇️ Polar pattern as CSV",
        "de": "⬇️ Richtdiagramm als CSV",
    },
    "csv_fr_name": {
        "en": "capsim_frequency_response.csv",
        "de": "capsim_frequenzgang.csv",
    },
    "csv_di_name": {
        "en": "capsim_polar_pattern.csv",
        "de": "capsim_richtdiagramm.csv",
    },
    "footer": {
        "en": "Capsim · physics model: acoustic network (ABCD chain "
              "matrices) or 2D/3D field model of the gap films, "
              "thermoviscous holes, electrostatic transduction with spring "
              "softening, body diffraction. Sensitivity = open-circuit "
              "voltage at the capsule, without stray capacitance, amplifier "
              "or grille.",
        "de": "Capsim · Physikmodell: akustisches Netzwerk "
              "(ABCD-Kettenmatrizen) oder 2D-/3D-Feldmodell der Spaltfilme, "
              "thermoviskose Bohrungen, elektrostatische Wandlung mit "
              "Feder-Erweichung, Körperbeugung. Empfindlichkeit = "
              "Leerlaufspannung an der Kapsel, ohne Streukapazität, "
              "Verstärker und Korb.",
    },

    # ------------------------- Diagramme --------------------------------
    "fig_amp_norm": {
        "en": "Amplitude [dB rel. 1 kHz]",
        "de": "Amplitude [dB rel. 1 kHz]",
    },
    "fig_amp_abs": {
        "en": "Amplitude [dB re 1 V/Pa]",
        "de": "Amplitude [dB re 1 V/Pa]",
    },
    "fig_freq": {"en": "Frequency [Hz]", "de": "Frequenz [Hz]"},
    "fig_phase": {"en": "Phase [°]", "de": "Phase [°]"},
    "fig_bode_title": {
        "en": "Frequency response (0° incidence)",
        "de": "Frequenzgang (0° Einfall)",
    },
    "fig_rear_title": {
        "en": "Directivity vs. frequency (lateral/rear)",
        "de": "Richtwirkung über die Frequenz (seitlich/rückwärtig)",
    },
    "fig_rear_ann": {
        "en": "−6 dB (ideal cardioid @90°)",
        "de": "−6 dB (ideale Niere @90°)",
    },
    "fig_lvl": {
        "en": "Level rel. 0° [dB]",
        "de": "Pegel rel. 0° [dB]",
    },
    "name_freefield": {
        "en": "Free field 0° (with body)",
        "de": "Freifeld 0° (mit Körper)",
    },
    "name_pressure": {
        "en": "Pressure response (no body, as COMSOL/coupler)",
        "de": "Druckfrequenzgang (ohne Körper, wie COMSOL/Kuppler)",
    },
    "name_pressure_short": {"en": "pressure", "de": "Druck"},
    "name_90": {"en": "90° rel. 0°", "de": "90° rel. 0°"},
    "name_180": {"en": "180° rel. 0°", "de": "180° rel. 0°"},
    "fig_dr_title": {
        "en": "Phase shifter D_r — does it match the external target?",
        "de": "Phasenschieber D_r — trifft er das externe Ziel?",
    },
    "name_dr": {"en": "|D_r| internal", "de": "|D_r| intern"},
    "name_g": {
        "en": "|G(180°)| external (target)",
        "de": "|G(180°)| extern (Ziel)",
    },
    "name_arg_dr": {"en": "arg D_r internal", "de": "arg D_r intern"},
    "name_arg_g": {
        "en": "arg G(180°) external (target)",
        "de": "arg G(180°) extern (Ziel)",
    },
    "fig_mag": {"en": "Magnitude [–]", "de": "Betrag [–]"},
    "fig_polar_title": {
        "en": "Polar pattern (normalized to 0°)",
        "de": "Richtdiagramm (normiert auf 0°)",
    },

    # ------------------------- Datenspalten -----------------------------
    "col_freq": {"en": "frequency_hz", "de": "frequenz_hz"},
    "col_sens": {"en": "sensitivity_mv_pa", "de": "empfindlichkeit_mv_pa"},
    "col_amp": {
        "en": "amplitude_db_re_1v_pa",
        "de": "amplitude_db_re_1v_pa",
    },
    "col_ampn": {
        "en": "amplitude_db_norm_1khz",
        "de": "amplitude_db_norm_1khz",
    },
    "col_phase": {"en": "phase_deg", "de": "phase_deg"},
    "col_pressure": {
        "en": "pressure_response_db",
        "de": "pressure_response_db",
    },
    "col_l90": {"en": "level_90_rel0_db", "de": "pegel_90_rel0_db"},
    "col_l180": {"en": "level_180_rel0_db", "de": "pegel_180_rel0_db"},
    "col_drmag": {"en": "dr_magnitude", "de": "dr_betrag"},
    "col_drph": {"en": "dr_phase_deg", "de": "dr_phase_deg"},
    "col_disp_fmax": {
        "en": "displacement_front_max_nm_pa",
        "de": "auslenkung_vorn_max_nm_pa",
    },
    "col_disp_fmean": {
        "en": "displacement_front_mean_nm_pa",
        "de": "auslenkung_vorn_mittel_nm_pa",
    },
    "col_disp_rmax": {
        "en": "displacement_rear_max_nm_pa",
        "de": "auslenkung_hinten_max_nm_pa",
    },
    "col_disp_rmean": {
        "en": "displacement_rear_mean_nm_pa",
        "de": "auslenkung_hinten_mittel_nm_pa",
    },
    "col_angle": {"en": "angle_deg", "de": "winkel_deg"},
    "col_lvl_prefix": {"en": "level_db_", "de": "pegel_db_"},
    "col_lin_prefix": {"en": "linear_", "de": "linear_"},
}

# Kanonische Auswahl-Werte -> Anzeige je Sprache. Die KANONISCHEN Werte
# (Dict-Schlüssel) sind die Bestandsschlüssel aus app.py und wandern
# unverändert in Session-State und Projektdateien.
LABEL_TR = {
    # Material
    "PET (Mylar)": {"en": "PET (Mylar)", "de": "PET (Mylar)"},
    "Nickel": {"en": "Nickel", "de": "Nickel"},
    "Titan": {"en": "Titanium", "de": "Titan"},
    "Aluminium": {"en": "Aluminium", "de": "Aluminium"},
    "Gold": {"en": "Gold", "de": "Gold"},
    # Architektur
    "Single Backplate": {
        "en": "Single backplate",
        "de": "Single Backplate",
    },
    "Dual Symmetrical Backplates": {
        "en": "Dual symmetrical backplates",
        "de": "Dual Symmetrical Backplates",
    },
    "Doppelmembran (K67-Bauform)": {
        "en": "Dual diaphragm (K67 design)",
        "de": "Doppelmembran (K67-Bauform)",
    },
    # Hohlraumloch-Position
    "Umfang": {"en": "Circumference", "de": "Umfang"},
    "Ende (Stirnfläche)": {"en": "End (face)", "de": "Ende (Stirnfläche)"},
    # Gewebe-Position (Rückseite)
    "An der Backplate": {
        "en": "At the backplate",
        "de": "An der Backplate",
    },
    "Über den Einlassöffnungen": {
        "en": "Over the inlet openings",
        "de": "Über den Einlassöffnungen",
    },
    # Axialer Körper
    "Kugel (d_ext, montiert)": {
        "en": "Sphere (d_ext, mounted)",
        "de": "Kugel (d_ext, montiert)",
    },
    "Sphäroid (freie Scheibe)": {
        "en": "Spheroid (free disc)",
        "de": "Sphäroid (freie Scheibe)",
    },
    "BEM (Kopf + Körper)": {
        "en": "BEM (head + body)",
        "de": "BEM (Kopf + Körper)",
    },
}
