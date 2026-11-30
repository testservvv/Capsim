"""Gegenprobe 79: der Spaltfilm des 1D-Pfads als geschlossen gelöstes
Spaltfeld (Grundmode statt Kolben, Durchfluss getrennt von Aufnahme) und
die Gitterkonvergenz des 2D-Felds dagegen."""
import json
import logging
import os
import warnings

import numpy as np
import pytest

from basis import *  # noqa: F401,F403

_WURZEL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Prüflinge mit GLEICHVERTEILTEN Löchern: dort lösen 1D und 2D dasselbe
# Feld, 1D geschlossen, 2D auf dem Radialgitter
_FAELLE = {
    "Standardkapsel": {},
    "Mittenpfosten 2 mm": dict(center_post_diameter=2e-3),
    "Stufenbohrung": dict(through_holes_stepped=True,
                          through_hole_diameter=0.5e-3,
                          blind_hole_diameter=1.2e-3,
                          blind_hole_depth=1.0e-3, n_blind_holes=90),
    "kleine Platte (15 mm)": dict(backplate_diameter=15e-3),
    "Randspalt ohne Löcher": dict(n_through_holes=0, n_blind_holes=0,
                                  ring_vent_width=50e-6),
    "Randspalt mit Löchern": dict(n_through_holes=24,
                                  through_hole_diameter=0.8e-3,
                                  n_blind_holes=0, ring_vent_width=50e-6),
}


def _projekt_kapsel(name, **aend):
    """Kapsel eines Beispielprojekts, gebaut wie in der App."""
    logging.disable(logging.CRITICAL)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            import app as A
    finally:
        logging.disable(logging.NOTSET)
    with open(os.path.join(_WURZEL, "examples", name + ".json"),
              encoding="utf-8") as fh:
        p = A._projekt_params(json.load(fh))[0]
    p.update(aend)
    return A.build_capsule(p)


@pytest.mark.skipif(not _HAS_SCIPY, reason="SciPy fehlt (Bessel-Lösung)")
def test_gp79a_geschlossen_gegen_2d_gitter(stand):
    """Gegenprobe 79 a: geschlossene Lösung gegen das 2D-Radialgitter.

    Bei gleichverteilten Löchern und gleichförmigem Spalt lösen beide
    dieselbe Gleichung; der Unterschied ist der Gitterfehler des 2D-Felds
    und muss mit dem Gitter in ZWEITER Ordnung fallen. Dabei fiel der
    Randdruck des 2D-Felds auf: er stand in der Mitte der äußersten Zelle
    statt am Rand (erste Ordnung; bei kleiner Platte, also großem
    Umgehungsfluss, 10 % in α bei N = 60). Seit Gegenprobe 79 trägt er
    die halbe Zelle mit dem Randgradienten nach."""
    om = 2.0 * np.pi * np.array([20.0, 100.0, 1000.0, 5000.0, 20000.0])
    fehler = {}
    for name, kw in _FAELLE.items():
        c = MicrophoneCapsule(squeeze_model="2d", **kw)
        T1 = c._gap_feld_1d(om, c.h_gap)
        e = []
        try:
            for N in (60, 120):
                MicrophoneCapsule._FLD_N = N
                cN = MicrophoneCapsule(squeeze_model="2d", **kw)
                T2 = cN._gap_field_2port(om, h_film=cN.h_gap)
                e.append(float(np.max(np.abs(T2 / T1 - 1.0))))
        finally:
            MicrophoneCapsule._FLD_N = 60
        fehler[name] = e
        assert e[0] < 0.02, (name, e)
        assert e[0] / e[1] > 3.0, \
            f"{name}: Konvergenz zweiter Ordnung erwartet ({e})"
    stand.wert("gitter_standard_n60", fehler["Standardkapsel"][0], "",
               "max |T_2D/T_1D − 1|, Standardkapsel, N = 60")
    stand.wert("gitter_kleine_platte_n60",
               fehler["kleine Platte (15 mm)"][0], "",
               "max |T_2D/T_1D − 1|, a_bp 7.5 mm, N = 60 (vorher 0.10)")
    print("Spaltfeld 1D geschlossen gegen 2D-Gitter (N = 60 -> 120): "
          + "; ".join(f"{k} {v[0]:.1e} -> {v[1]:.1e}"
                      for k, v in fehler.items()) + "  OK")


@pytest.mark.skipif(not _HAS_SCIPY, reason="SciPy fehlt (Bessel-Lösung)")
def test_gp79b_modenkonvention_exakt(stand):
    """Gegenprobe 79 b: die Membran sieht den Film mit ihrer Grundmode.

    a) Randbelüftete Platte (a_bp = a_mem, ohne Pfosten, Tiefton): für
       gleichförmigen Kolbenantrieb ist der Filmwiderstand
       R_edge = 3μ/(2πh³); mit der Parabel v ∝ 1 − r²/a² als Quelle und
       Gewicht folgt aus der radialen Poiseuille-Strömung von Hand
       11μ/(4πh³), also 11/6 davon. Abgezogen wird die Schlitzleitung
       (Tiefton: ihr Widerstand B). Die Randschicht der Folie verschiebt
       den wirksamen Rand um √(D/T); mit 1 µm Folie bleibt 4·10⁻⁴.
    b) Geschlossene Platte (nur Sacklöcher): im Tiefton gleicht der Film
       den Druck aus, die Membran sieht die Nachgiebigkeit aller Volumina:
       α·Y_ges → 1.
    c) Die Kolben-Kette (_FILM_1D_FELD = False) trägt die Randplatte mit
       dem Faktor 1 — das war der alte Stand."""
    om = 2.0 * np.pi * np.array([0.5])
    kw = dict(architecture="single", n_through_holes=0, n_blind_holes=0,
              ring_vent_width=100e-6, membrane_diameter=24e-3,
              backplate_diameter=24e-3, membrane_thickness=1e-6,
              bias_voltage=0.0, squeeze_model="1d")
    c = MicrophoneCapsule(**kw)
    Bl = c._slit_line_abcd(om, c.ring_vent_w, 2.0 * np.pi * c.a_bp,
                           c.ring_vent_L)[0, 1]

    def r_film(cap):
        T = cap._backplate_gap_abcd(om, outside_to_membrane=False,
                                    polarized=False)
        return float(((T[0, 1] / T[1, 1]) - Bl).real[0]
                     / cap._edge_R(cap.h_gap))

    v = r_film(c)
    assert abs(v / (11.0 / 6.0) - 1.0) < 1e-3, v
    MicrophoneCapsule._FILM_1D_FELD = False
    try:
        v_alt = r_film(MicrophoneCapsule(**kw))
    finally:
        MicrophoneCapsule._FILM_1D_FELD = True
    assert abs(v_alt - 1.0) < 2e-3, v_alt
    stand.wert("randplatte_moden_zu_kolben", v, "",
               "Randbelüftete Platte, Tiefton: Film/R_edge (exakt 11/6)")

    # b) geschlossene Platte
    cz = MicrophoneCapsule(n_through_holes=0, n_blind_holes=20,
                           squeeze_model="1d")
    om_b = 2.0 * np.pi * np.array([2.0])
    Tz = cz._gap_feld_1d(om_b, cz.h_gap)
    alpha = 1.0 / Tz[1, 0, 0]
    stub = cz._closed_hole_stub(om_b, cz.r_bh, cz.d_bh)
    Y = (cz._film_compliance_Y(om_b, cz.h_gap, cz._fld_S_elec)
         + cz.n_bh / stub)
    rest = abs(alpha * Y[0] - 1.0)
    assert rest < 1e-3, rest
    print(f"Modenkonvention: Randplatte Film/R_edge = {v:.5f} (11/6 = "
          f"{11 / 6:.5f}; Kolben-Kette {v_alt:.4f}); geschlossene Platte "
          f"|α·Y − 1| = {rest:.1e}  OK")


@pytest.mark.skipif(not _HAS_SCIPY, reason="SciPy fehlt (Bessel-Lösung)")
def test_gp79c_wirkung(stand):
    """Gegenprobe 79 c: Wirkung auf die Kapseln.

    a) Gleichverteilte Löcher: 1D trifft 2D (Frequenzgang 20 Hz–20 kHz).
       Vorher lag der 1D-Filmwiderstand der Standardkapsel beim 0,35-
       Fachen (Sacklöcher als Abfluss gezählt, Kolben).
    b) K67-Raster (Doppelmembran, Lochkreise mit Winkel): die interne
       Laufzeit bei 100 Hz in 1D gegen 2D. Was bleibt, ist die Lochlage,
       die nur das 2D-Feld kennt (gegen 3D s. Gegenprobe 76 c)."""
    f = np.logspace(np.log10(20.0), np.log10(20000.0), 25)
    h1 = MicrophoneCapsule(squeeze_model="1d").transfer_function(f)
    h2 = MicrophoneCapsule(squeeze_model="2d").transfer_function(f)
    d = float(np.max(np.abs(20.0 * np.log10(np.abs(h1 / h2)))))
    MicrophoneCapsule._FILM_1D_FELD = False
    try:
        h1a = MicrophoneCapsule(squeeze_model="1d").transfer_function(f)
    finally:
        MicrophoneCapsule._FILM_1D_FELD = True
    d_alt = float(np.max(np.abs(20.0 * np.log10(np.abs(h1a / h2)))))
    assert d < 0.05, d
    stand.wert("standard_1d_2d_db", d, "dB",
               "Standardkapsel, max |1D/2D| 20 Hz–20 kHz")

    werte = {}
    for sm in ("1d", "2d"):
        c = _projekt_kapsel("k67_experimentell_bohrbild", center_gap_um=40.0,
                            squeeze_2d=sm == "2d", squeeze_3d=False)
        werte[sm] = c.delay_diagnostics(100.0)["dist_int_m"]
    v = werte["1d"] / werte["2d"]
    stand.wert("k67_laufzeit_1d_zu_2d", v, "",
               "K67-Raster, 40 µm, interne Laufzeit 100 Hz, 1D/2D")
    assert 0.9 < v < 1.0, v
    print(f"Wirkung: Standardkapsel 1D/2D max {d:.3f} dB (Kolben-Kette "
          f"{d_alt:.2f} dB); K67 interne Laufzeit 1D/2D {v:.3f} "
          f"(Kolben-Kette 0.84)  OK")
