"""Gegenprobe 84: Beugung (BEM) — irreguläre Frequenzen, Matrixaufbau und
Interpolation der Randlösung."""
import warnings

import numpy as np
import pytest

from basis import *  # noqa: F401,F403
import microphone_capsule as M

pytestmark = [pytest.mark.bem,
              pytest.mark.skipif(not _HAS_SCIPY, reason="BEM: SciPy")]

K = MicrophoneCapsule
_TH = np.array([0.0, 0.5 * np.pi, np.pi])


def _k67(**kw):
    """K67 in 1D mit BEM-Kopf Ø 34 mm (frei, wenn kein Körper genannt)."""
    p = dict(squeeze_model="1d", axial_body_model="bem",
             body_diameter=34e-3, bem_body_diameter=0.0)
    p.update(kw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return k67_capsule(**p)


def _druck(kapsel, f):
    """Front- und Rückdruck (0/90/180°) an den Frequenzen f [Hz]."""
    F, G = kapsel._bem_front_modes(2 * np.pi * np.asarray(f), _TH)
    return np.concatenate([F[0], F[0] * G], axis=1)


@pytest.fixture(autouse=True)
def _leerer_randspeicher(monkeypatch):
    monkeypatch.setattr(M, "_BEM_RAND", {})


def test_gp84a_irregulaere_frequenzen(monkeypatch):
    """Gegenprobe 84 a: bei den Eigenfrequenzen des INNENRAUMS (Druck null
    am Rand; Zylinder: k² = (j0n/R)² + (mπ/L)²) ist die Randintegral-
    gleichung nicht eindeutig. Außen gibt es dort keine Resonanz: der
    Druck muss glatt durchlaufen.

    Geprüft an der ersten Kopf- und zwei Körperformen: der Wert an der
    Stelle gegen die Parabel durch vier Nachbarn (±1,5 %, ±3 %). Mit den
    alten Innenpunkten (zwei im Kopf, drei im Körper) springt er."""
    k = _k67(bem_body_diameter=56e-3)
    geo = k._bem_geometry()
    z0 = -0.5 * k._bem_head_len - k.bem_body_gap
    Rb, L = 0.5 * k.bem_body_diameter, k.bem_body_length
    j01 = 2.404825557695773

    def _innen(R, laenge, m):
        return C_AIR / (2 * np.pi) * np.hypot(j01 / R, m * np.pi / laenge)
    stellen = [_innen(Rb, L, 1), _innen(Rb, L, 4)]

    def _sprung():
        aus = 0.0
        for f0 in stellen:
            # schmale Spitze: mehrere Stellen um die gerechnete Frequenz
            x = np.array([-3e-2, -1.5e-2, 1.5e-2, 3e-2])
            nah = np.array([-2e-3, -1e-3, -5e-4, -2.5e-4, 0.0, 2.5e-4,
                            5e-4])
            p = _druck(k, f0 * (1 + np.concatenate([x, nah])))
            c = np.polyfit(x, p[:4], 2)
            soll = c[0] * nah[:, None]**2 + c[1] * nah[:, None] + c[2]
            aus = max(aus, float(np.max(np.abs(p[4:] - soll))))
        return aus
    neu = _sprung()
    geo_alt = {n: v for n, v in geo.items() if n[0] != "_"}
    Rh = k.R_body
    geo_alt["chief"] = [(0.0, 0.0), (0.55 * Rh, 0.0),
                        (0.0, z0 - 0.25 * L), (0.0, z0 - 0.75 * L),
                        (0.5 * Rb, z0 - 0.5 * L)]
    k._bem_geo, k._bem_cache = geo_alt, None
    monkeypatch.setattr(K, "_BEM_CHIEF_GEWICHT", 1.0)
    alt = _sprung()
    assert neu < 0.02, f"Sprung an irregulärer Frequenz {neu:.1e}"
    assert alt > 0.3, f"die alten Punkte müssen hier auffallen ({alt:.1e})"
    print(f"Irreguläre Frequenzen ({', '.join(f'{x:.0f}' for x in stellen)}"
          f" Hz, Körper Ø 56 mm): Sprung des Oberflächendrucks "
          f"{alt:.2f} → {neu:.4f} (Einfall = 1)  OK")


def test_gp84b_matrixaufbau():
    """Gegenprobe 84 b: der reelle, geblockte Aufbau gegen den Kern in
    Lehrbuchform (komplexe Exponentialfunktion), Zeile für Zeile."""
    k = _k67()
    el = k._bem_geometry()["elems"]
    cphi, wphi = K._bem_phi_quad()
    q = np.array([0, 7, 20, 33, 50])
    xr, xz = el["mid_r"][q], el["mid_z"][q]
    abw = 0.0
    for kw, statisch in ((55.0, False), (430.0, False), (0.0, True)):
        ist = K._bem_ring_rows(kw, xr, xz, el, cphi, wphi, static=statisch)
        soll = np.zeros_like(ist)
        for i in range(q.size):
            for g in range(4):
                gr, gz = el["gr"][:, g, None], el["gz"][:, g, None]
                R = np.sqrt((xz[i] - gz)**2 + xr[i]**2 + gr**2
                            - 2 * xr[i] * gr * cphi)
                n = (el["nr"][:, None] * (gr - xr[i] * cphi)
                     + el["nz"][:, None] * (gz - xz[i]))
                kern = (n * (1j * kw * R - 1) * np.exp(1j * kw * R)
                        / (4 * np.pi * R**3))
                soll[i] += (np.sum(kern * gr * wphi, axis=1)
                            * K._BEM_W4[g] * el["L"])
        abw = max(abw, float(np.max(np.abs(ist - soll))
                             / np.max(np.abs(soll))))
    assert abw < 1e-12, f"Matrixaufbau {abw:.1e}"
    print(f"BEM-Matrix: reeller Aufbau gegen Lehrbuchkern {abw:.0e}  OK")


def test_gp84c_interpolation_gegen_einzeln():
    """Gegenprobe 84 c: Empfindlichkeit bei 0/90/180° mit interpolierter
    gegen einzeln gerechnete Beugung, an Frequenzen, die keine Stützen
    sind, über das ganze Band (10 Hz–25 kHz) — auch im Tiefton, wo die
    Niere von der kleinen Differenz der Drücke lebt.

    Drei Köpfe: K67 frei, K67 mit kleinem Körper dicht dahinter (Echos),
    Druckempfänger 1/2" (4134-Maße). Bezug ist |H| bei 0°."""
    halbzoll = dict(
        architecture="single", membrane_diameter=8.95e-3,
        membrane_resonance_hz=22000.0, air_gap=20e-6,
        backplate_diameter=7.2e-3, backplate_thickness=0.9e-3,
        n_through_holes=6, through_hole_diameter=1e-3, n_blind_holes=0,
        bias_voltage=200.0, squeeze_model="1d", body_diameter=13.2e-3,
        body_length=12.7e-3, axial_body_model="bem", bem_body_diameter=0.0)

    def _halbzoll(**kw):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return K(**{**halbzoll, **kw})
    faelle = {"K67 frei": _k67,
              "K67 mit Körper": lambda **kw: _k67(
                  bem_body_diameter=30e-3, bem_body_gap=8e-3,
                  bem_body_length=25e-3, **kw),
              '1/2"': _halbzoll}
    rng = np.random.default_rng(84)
    f = np.sort(np.concatenate([[10.0, 25000.0],
                                10.0 * 2500.0**rng.random(8),
                                rng.uniform(3000.0, 25000.0, 15)]))
    teile = []
    for name, bau in faelle.items():
        M._BEM_RAND.clear()
        k_ip = bau(bem_interpolation=True)
        k_ip.beugung_vorbereiten(np.geomspace(10.0, 25000.0, 400))
        b = k_ip.bem_bericht
        a = k_ip.angle_responses(f)["H"]
        M._BEM_RAND.clear()
        k_ex = bau()
        e = k_ex.angle_responses(f)["H"]
        assert k_ex.bem_bericht is None
        abw = max(float(np.max(np.abs(a[w] - e[w]) / np.abs(e[0.0])))
                  for w in (0.0, 90.0, 180.0))
        assert b is not None and b["gerechnet"] < 80, (name, b)
        assert b["fehler"] < K._BEM_IP_TOL
        assert abw < K._BEM_IP_TOL, f"{name}: {abw:.1e}"
        teile.append(f"{name} {b['gerechnet']} Stützen, {abw:.0e}")
    print(f"BEM-Interpolation gegen einzeln ({f.size} Frequenzen, "
          f"0/90/180°): {'; '.join(teile)}  OK")


def test_gp84d_schalter_und_rueckfall(monkeypatch):
    """Gegenprobe 84 d: 1) ausgeschaltet kommt nie ein interpolierter Wert
    zurück, auch wenn eine andere Kapsel mit demselben Kopf interpoliert
    hat (bitgleich zur frischen Rechnung). 2) Eine weitere Kapsel mit
    demselben Kopf nutzt die Interpolation ohne neue Lösung. 3) Wenige
    Frequenzen und Richtdiagramm-Winkel werden einzeln gerechnet.
    4) Reicht die Höchstzahl nicht, wird jede Frequenz gerechnet."""
    f = np.array([31.0, 777.0, 5000.5, 17001.0])
    raster = np.geomspace(20.0, 20000.0, 60)
    frisch = _k67().angle_responses(f)["H"][180.0]
    M._BEM_RAND.clear()
    an = _k67(bem_interpolation=True)
    an.beugung_vorbereiten(raster)
    assert an.bem_bericht is not None
    aus = _k67()
    aus.beugung_vorbereiten(raster)
    assert np.array_equal(aus.angle_responses(f)["H"][180.0], frisch)
    M._BEM_RAND.clear()
    an = _k67(bem_interpolation=True)
    an.beugung_vorbereiten(raster)
    zwei = _k67(bem_interpolation=True, bias_voltage=50.0)
    zwei._bem_solves = 0
    zwei.angle_responses(f)
    assert zwei._bem_solves == 0 and zwei.bem_bericht == an.bem_bericht
    zwei.directivity(frequencies_hz=(1234.0,))
    assert zwei._bem_solves == 1, "Richtdiagramm einzeln"
    M._BEM_RAND.clear()
    monkeypatch.setattr(K, "_BEM_IP_MAX", 14)
    kurz = _k67(bem_interpolation=True)
    kurz.beugung_vorbereiten(raster)
    assert kurz.bem_bericht is None
    assert np.array_equal(kurz.angle_responses(f)["H"][180.0], frisch)
    print("BEM-Schalter: aus bitgleich zur frischen Rechnung; zweite Kapsel "
          "mit demselben Kopf ohne neue Lösung; Richtdiagramm einzeln; ohne "
          "erreichte Grenze jede Frequenz gerechnet  OK")
