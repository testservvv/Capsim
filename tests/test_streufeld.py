"""Gegenprobe 83: elektrisches Streufeld an den Lochkanten — Kapazität,
Kraft und Federerweichung der Lochmündungen."""
import warnings

import numpy as np
import pytest

from basis import *  # noqa: F401,F403
from laplace_loch import carter, kapazitaet
from microphone_capsule import _Lochfeld

pytestmark = pytest.mark.skipif(not _HAS_SCIPY, reason="Gegenlöser: SciPy")


def test_gp83a_lochfeld_gegen_laplace():
    """Gegenprobe 83 a: Feld einer Lochmündung.

    Bis hier zählte die Elektrostatik nur Plattenfelder: eine Bohrung trug
    nichts bei (Sackloch: Plattenfeld bis zum Boden). Das Feld greift aber
    vom Lochrand in die Öffnung hinein.

    1) Der Gegenlöser (finite Volumen, tests/laplace_loch.py) trifft am
       ebenen, tiefen Schlitz Carters exakte Formel auf 0,5 %.
    2) Das Modell (Modenreihen) trifft den Gegenlöser an Rundlöchern auf
       1 %: tief und flach, eng und weit, Senkung mit Kern.
    3) Enger Spalt: der Zuwachs je Spaltverhältnis geht auf Carters
       Steigung dT/d ln(a/g) = 2πa·2/π."""
    schlimmste = 0.0
    for u in (2.0, 13.0):
        C, R = kapazitaet(1.0, u, 6.0 * u, eben=True, rand=14.0)
        schlimmste = max(schlimmste, abs((C - (R - u)) / carter(u, 1.0) - 1))
    assert schlimmste < 0.005, f"Gegenlöser gegen Carter {schlimmste:.1e}"
    faelle = [(50e-6, 0.65e-3, 3.75e-3, 0.0),      # K67-Senkung
              (20.8e-6, 0.5e-3, 1.5e-3, 0.0),      # B&K 4134
              (50e-6, 0.10e-3, 0.4e-3, 0.0),       # Loch eng gegen Spalt
              (50e-6, 0.65e-3, 0.05e-3, 0.0),      # flache Sackbohrung
              (50e-6, 0.65e-3, 0.05e-3, 0.3e-3),   # flache Senkung, Kern
              (50e-6, 0.65e-3, 0.30e-3, 0.3e-3)]
    werte = []
    for g, a, d, kern in faelle:
        C, R = kapazitaet(g, a, d, kern, 1.0e-3)
        soll = C - np.pi * (R**2 - a**2) / g
        ist = float(_Lochfeld(a, d, kern).werte(np.array([g]))[0][0])
        werte.append(ist / soll - 1.0)
    assert max(abs(x) for x in werte) < 0.01, werte
    a = 1.0
    _, F, _ = _Lochfeld(a).werte(np.array([a / 55.0]))
    steigung = float(F[0]) * (a / 55.0) / (2.0 * np.pi * a)
    assert abs(steigung / (2.0 / np.pi) - 1.0) < 0.02, steigung
    print(f"Lochfeld: Gegenlöser am Schlitz auf {100 * schlimmste:.2f} % an "
          f"Carter, Modell an 6 Lochformen auf "
          f"{100 * max(abs(x) for x in werte):.2f} % am Gegenlöser; enger "
          f"Spalt: Steigung {steigung:.3f} (2/π = {2 / np.pi:.3f})  OK")


def test_gp83b_grenzfaelle_und_ableitungen():
    """Gegenprobe 83 b: Kapazität, Kraft und Erweichung gehören zu EINER
    Energie (−T′ und T″/2 sind die Ableitungen von T); eine Sackbohrung
    ohne Tiefe ist volle Platte; ein verschwindender Kern ändert nichts;
    tiefer als drei Radien ist das Loch feldfrei (die Dicke einer Platte
    mit Bohrungen länger als ihr Radius ist damit gleichgültig)."""
    g = np.array([8.0, 20.0, 50.0, 80.0, 300.0]) * 1e-6
    a = 0.65e-3
    abl = 0.0
    for feld in (_Lochfeld(a), _Lochfeld(a, 0.2e-3),
                 _Lochfeld(a, 0.2e-3, 0.3e-3), _Lochfeld(a, 3.75e-3, 0.3e-3)):
        e = 1e-3 * g
        T, F, K = feld.werte(g)
        p, m = feld.werte(g + e)[0], feld.werte(g - e)[0]
        abl = max(abl, float(np.max(np.abs((m - p) / (2 * e) / F - 1))))
        F1, F2 = feld.werte(g + e)[1], feld.werte(g - e)[1]
        abl = max(abl, float(np.max(np.abs((F2 - F1) / (4 * e) / K - 1))))
    assert abl < 1e-4, f"Ableitungen {abl:.1e}"
    platte = np.pi * a**2 / g
    flach = float(np.max(np.abs(
        _Lochfeld(a, 1e-4 * a).werte(g)[0] / platte - 1.0)))
    assert flach < 0.02, f"Sackbohrung ohne Tiefe {flach:.1e}"
    ohne = _Lochfeld(a, 0.2e-3).werte(g)[0]
    kern = float(np.max(np.abs(
        _Lochfeld(a, 0.2e-3, 1e-3 * a).werte(g)[0] / ohne - 1.0)))
    assert kern < 1e-3, f"Kern gegen null {kern:.1e}"
    tief = float(np.max(np.abs(
        _Lochfeld(a, 2.0 * a).werte(g)[0] / _Lochfeld(a).werte(g)[0] - 1)))
    assert tief < 2e-3, f"Tiefe zwei gegen drei Radien {tief:.1e}"
    print(f"Lochfeld-Grenzfälle: Ableitungen {abl:.0e}, Tiefe → 0 volle "
          f"Platte ({flach:.0e}), Kern → 0 ({kern:.0e}), Tiefe 2 statt 3 "
          f"Radien ({tief:.0e})  OK")


def test_gp83c_kapsel(monkeypatch, stand):
    """Gegenprobe 83 c: in der Kapsel.

    1) Ohne Bohrungen ist nichts anders (bitgleich).
    2) K67 ohne Auslenkung (1 mV): C0 = solide Fläche als Plattenfeld plus
       120 Mündungen aus dem Gegenlöser, auf 0,2 %.
    3) Wandlung aus derselben Energie: I_F ist die Ableitung von I_C nach
       der Modenauslenkung (Reziprozität), mit und ohne Vorspannung.
       Und die Erweichung hängt nicht an der Rundung: der Spalt um
       wenige 1e-15 geändert ändert sie um höchstens 2e-13 (vorher sprang
       sie um 1e-12 und fiel je nach NumPy-Version anders aus).
    4) Richtung: C0 steigt, der Pull-in sinkt, die Leerlaufspannung sinkt
       (Kraft und dC steigen weniger als C0)."""
    K = MicrophoneCapsule

    def _paar(f):
        mit = f()
        monkeypatch.setattr(K, "_STREUFELD", False)
        try:
            return f(), mit
        finally:
            monkeypatch.setattr(K, "_STREUFELD", True)
    glatt = dict(architecture="single", membrane_diameter=12e-3,
                 membrane_resonance_hz=8000.0, air_gap=25e-6,
                 backplate_diameter=10e-3, backplate_thickness=1e-3,
                 n_through_holes=0, n_blind_holes=0, ring_vent_width=0.2e-3,
                 bias_voltage=60.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        o, m = _paar(lambda: K(**glatt))
    for q in ("C_elec_0", "U_pullin", "_theta", "C_A_eff"):
        assert getattr(o, q) == getattr(m, q), q
    # 2)
    ruhe = k67_capsule(bias_voltage=1e-3)
    h, a = ruhe.h_gap, ruhe.r_bh
    C, R = kapazitaet(h, a, ruhe.d_bh, ruhe.r_th, 1.0e-3)
    loch = C - np.pi * (R**2 - a**2) / h
    soll = EPS0 * (np.pi * (ruhe.a_bp**2 - 120 * a**2) / h + 120 * loch)
    dev = ruhe.C_elec_0 / soll - 1.0
    assert abs(dev) < 2e-3, f"C0 gegen Einzelsumme {dev:.1e}"
    # 3)
    ohne, mit = _paar(k67_capsule)
    rez = 0.0
    for k in (ruhe, mit):
        e = 1e-3 * k.h_gap
        p, m_ = (k._electrode_integrals(profile=k._es_w + s * e * k._es_phi)
                 for s in (1.0, -1.0))
        I_F = k._electrode_integrals(profile=k._es_w)[0]
        rez = max(rez, abs((p[2] - m_[2]) / (2 * e) / I_F - 1.0))
    assert rez < 1e-4, f"dC/dw gegen I_F {rez:.1e}"
    sprung = max(abs(k67_capsule(
        air_gap=mit.h_gap * (1.0 + i * 1e-15)).softening_ratio
        / mit.softening_ratio - 1.0) for i in (-4, -3, -2, -1, 1, 2, 3, 4))
    assert sprung < 2e-13, f"Rundungssprung der Erweichung {sprung:.1e}"
    # 4)
    f = np.array([1000.0])
    db = float(20 * np.log10(abs(mit.transfer_function(f)[0]
                                 / ohne.transfer_function(f)[0])))
    assert mit.C_elec_0 > ohne.C_elec_0 and mit.U_pullin < ohne.U_pullin \
        and db < 0.0
    ruhe_o = _paar(lambda: k67_capsule(bias_voltage=1e-3))[0]
    stand.wert("k67_c0_zuwachs", ruhe.C_elec_0 / ruhe_o.C_elec_0 - 1.0, "",
               "K67 nominal, 0 V: Ruhekapazität mit/ohne Streufeld − 1")
    stand.wert("k67_empfindlichkeit", db, "dB",
               "K67 nominal, 60 V: 1 kHz mit/ohne Streufeld (2D)")
    print(f"Streufeld in der Kapsel: ohne Bohrungen bitgleich; K67 0 V "
          f"{ruhe_o.C_elec_0 * 1e12:.1f} → {ruhe.C_elec_0 * 1e12:.1f} pF "
          f"(Einzelsumme {100 * dev:+.2f} %), 60 V "
          f"{ohne.C_elec_0 * 1e12:.1f} → {mit.C_elec_0 * 1e12:.1f} pF, "
          f"Pull-in {ohne.U_pullin:.1f} → {mit.U_pullin:.1f} V, 1 kHz "
          f"{db:+.2f} dB; dC/dw == I_F ({rez:.0e}); Erweichung "
          f"rundungsfest ({sprung:.0e})  OK")
