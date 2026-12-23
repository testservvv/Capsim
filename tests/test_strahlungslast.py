"""Gegenprobe 87: Strahlungslast der Membran auf dem wirklichen Körper."""
import json
import os
import warnings

import numpy as np
import pytest

import microphone_capsule as M
from microphone_capsule import C_AIR, RHO0, MicrophoneCapsule

pytest.importorskip("scipy")
pytestmark = [pytest.mark.bem, pytest.mark.feld3d]

EX = os.path.join(os.path.dirname(__file__), "..", "examples")

K67 = dict(architecture="dual_diaphragm", membrane_diameter=25.4e-3,
           membrane_tension=60.0, membrane_thickness=6e-6,
           air_gap=45e-6, backplate_diameter=25.4e-3,
           backplate_thickness=2.5e-3, n_through_holes=24,
           through_hole_diameter=0.6e-3, n_blind_holes=0,
           center_gap=45e-6, bias_voltage=60.0, body_diameter=34e-3,
           axial_body_model="bem", include_diffraction=True)
EINZEL = dict(architecture="single", membrane_diameter=22e-3,
              membrane_tension=60.0, membrane_thickness=6e-6,
              air_gap=50e-6, backplate_diameter=21e-3,
              backplate_thickness=2e-3, n_through_holes=24,
              through_hole_diameter=1.0e-3, n_blind_holes=0,
              bias_voltage=50.0, body_diameter=30e-3, body_length=14e-3,
              axial_body_model="bem", include_diffraction=True)
OFFEN = dict(EINZEL, rear_network_enabled=True, delay_length=3e-3,
             cavity_length=4e-3, n_cavity_holes=6,
             cavity_hole_diameter=1.5e-3, fabric_rear_rayl=30.0)
DICHT = dict(EINZEL, rear_network_enabled=True, delay_length=0.0,
             cavity_length=6e-3, n_cavity_holes=0)


def _bau(kw, klasse=MicrophoneCapsule, **mehr):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return klasse(**dict(kw, **mehr))


def _leistung(k, om, vorn, hinten):
    """Abgestrahlte Leistung ∫⟨p⟩_i·⟨p⟩_j* über alle Einfallsrichtungen:
    nach der Reziprozität ist der Fernfelddruck je Volumenfluss der
    Beugungsfaktor. (R_vv, R_vh) der Grundmode."""
    x, w = np.polynomial.legendre.leggauss(32)
    F, G = k._bem_front_modes(om, np.arccos(x))
    F = F[0]
    H = F * G if hinten else F
    fak = RHO0 * C_AIR * (om / C_AIR) ** 2 / (4.0 * np.pi)
    return (fak * (np.abs(F) ** 2 @ w) / 2.0,
            fak * (np.real(F * np.conj(H)) @ w) / 2.0)


@pytest.mark.parametrize("name", ["K67 frei", "K67 mit Körper", "einzeln"])
def test_gp87a_reziprozitaet_mit_der_beugung(name):
    """a) Der Realteil der Last ist die abgestrahlte Leistung. Dieselbe
    Leistung folgt aus den Beugungsfaktoren aller Einfallsrichtungen, also
    aus einer anderen rechten Seite und einer anderen Auswertung."""
    kw = {"K67 frei": K67, "einzeln": DICHT,
          "K67 mit Körper": dict(K67, bem_body_diameter=56e-3,
                                 bem_body_gap=5e-3,
                                 bem_body_length=0.12)}[name]
    k = _bau(kw, squeeze_model="2d")
    om = 2.0 * np.pi * np.array([500.0, 4000.0, 12000.0, 20000.0])
    Z = k._strahlungsmatrix(om, einzeln=True)
    n = k._STRAHLUNG_POLYNOME
    # Grundmode in den Polynomen, auf Volumenfluss 1
    r_q, W = k._bem_geometry()["front"]
    g = np.sum(W, axis=1) * k._membrane_mode_weight(r_q)
    c = k._strahlung_polynome(r_q, k.a_mem) @ g / np.sum(g)
    zwei = k.architecture == "dual_diaphragm"
    R_vv, R_vh = _leistung(k, om, True, zwei)
    ist = np.einsum("i,fij,j->f", c, Z[:, :n, :n].real, c)
    assert np.max(np.abs(ist / R_vv - 1.0)) < 2e-4, ist / R_vv - 1.0
    if zwei:
        ist = np.einsum("i,fij,j->f", c, Z[:, :n, n:].real, c)
        assert np.max(np.abs(ist - R_vh) / R_vv) < 2e-4


def test_gp87b_netz_und_schallwand(monkeypatch):
    """b) Netzkonvergenz: mit einem viermal feineren Netz ändern sich die
    Lasten der Kette um weniger als 0,3 % und das 3D-Ergebnis mit der
    ganzen Matrix um weniger als 0,01 dB (die Diagonale der höchsten
    Polynome trifft das Netz nur auf 10–30 %, sie trägt fast nichts). Für einen Körper, der viel größer ist
    als die Membran, geht die Last des Kolbens gegen die geschlossene
    Lösung der unendlichen Schallwand."""
    class Fein(MicrophoneCapsule):
        _BEM_H_MAX = MicrophoneCapsule._BEM_H_MAX / 4.0
        _BEM_H_REL = MicrophoneCapsule._BEM_H_REL / 4.0
        _BEM_P = 6
    om = 2.0 * np.pi * np.array([500.0, 8000.0, 20000.0])
    Z = _bau(K67, squeeze_model="2d")._strahlungsmatrix(om, einzeln=True)
    Zf = _bau(K67, Fein, squeeze_model="2d")._strahlungsmatrix(
        om, einzeln=True)
    n = MicrophoneCapsule._STRAHLUNG_POLYNOME
    for i, j in ((0, 0), (n, n), (0, n)):
        d = np.abs(Z[:, i, j] - Zf[:, i, j]) / np.abs(Zf[:, 0, 0])
        assert np.max(d) < 3e-3, (i, j, d)
    k = _bau(K67, squeeze_model="3d")
    f = om / (2.0 * np.pi)
    H = [k.transfer_function(f, w) for w in (0.0, 180.0)]
    monkeypatch.setattr(
        MicrophoneCapsule, "_strahlungsmatrix",
        lambda self, o, einzeln=False: Zf[[int(np.argmin(np.abs(om - o[0])))]])
    for w, h in zip((0.0, 180.0), H):
        d = 20.0 * np.log10(np.abs(k.transfer_function(f, w) / h))
        assert 0.0 < np.max(np.abs(d)) < 0.01, d
    monkeypatch.undo()
    abw = []
    for r in (1.3, 3.0, 9.0):
        k = _bau(DICHT, squeeze_model="2d", body_diameter=r * 22e-3)
        o = 2.0 * np.pi * np.array([200.0])
        abw.append(abs(k._strahlungslast(o)[0][0].imag
                       / k._radiation_impedance_membrane(o)[0].imag - 1.0))
    assert abw[0] > abw[1] > abw[2] and abw[2] < 0.03, abw


@pytest.mark.parametrize("sm", ["1d", "2d"])
@pytest.mark.parametrize("kw", [K67, OFFEN], ids=["K67", "einzeln"])
def test_gp87c_kopplung_in_der_kette(sm, kw):
    """c) Signal und Rauschen der Kette mit gekoppelten Enden gegen das
    direkt gelöste Gleichungssystem: vorn p − Z_v·q_v + Z_g·q_h, hinten
    p + Z_h·q_h − Z_g·q_v."""
    k = _bau(kw, squeeze_model=sm)
    om = 2.0 * np.pi * np.array([100.0, 1000.0, 7000.0, 16000.0])
    Z_v, Z_h, Z_g = k._strahlungslast(om)
    assert np.min(np.abs(Z_g)) > 0.0
    Tv, Tm, Tr = k._assemble_parts(om)
    T = k._assemble_network(om)[0]
    a = k._membrane_volume_velocity(om, T, Tr, np.ones(4), np.zeros(4))
    b = k._membrane_volume_velocity(om, T, Tr, np.zeros(4), np.ones(4))
    Zt, Zf, Zm, Zr = k._membrane_port_impedance(om)
    for i in range(om.size):
        # Rückkette ohne ihre äußere Last, Unbekannte q_v, q_h, p1, p2
        aussen = np.array([[1.0, Z_h[i] - Z_g[i]], [0.0, 1.0]])
        K = Tr[:, :, i] @ np.linalg.inv(aussen)
        gew = k.rayl_front / k.S_mem
        for quelle, soll in (((1.0, 0.0, 0.0), a[i]), ((0.0, 1.0, 0.0), b[i]),
                             ((0.0, 0.0, 1.0), 1.0 / Zt[i])):
            p_v, p_h, e = quelle
            G = np.array([
                [Z_v[i] + gew, -Z_g[i], 1.0, 0.0],        # p1 vor Membran
                [Zm[i], 0.0, -1.0, 1.0],                  # p2 dahinter
                [-K[0, 0] * -Z_g[i], -(K[0, 0] * Z_h[i] + K[0, 1]), 0.0, 1.0],
                [1.0 + K[1, 0] * Z_g[i], -(K[1, 0] * Z_h[i] + K[1, 1]),
                 0.0, 0.0]], dtype=complex)
            r = np.array([p_v, e, K[0, 0] * p_h, K[1, 0] * p_h], dtype=complex)
            q = np.linalg.solve(G, r)[0]
            assert abs(q / soll - 1.0) < 1e-7, (sm, om[i], quelle, q, soll)
    assert np.all((Zf + Zm + Zr) == Zt) or np.allclose(Zf + Zm + Zr, Zt)
    assert np.all(Zf.real > 0.0) and np.all(Zr.real > 0.0)


@pytest.mark.parametrize("kw", [K67, OFFEN, DICHT],
                         ids=["K67", "offen", "dicht"])
def test_gp87d_kopplung_in_3d(kw, monkeypatch):
    """d) 3D: (1) die Verluste mit verteilter Last sind −ω·Im χ der
    gekoppelten Lösung, (2) Reziprozität der Anschlüsse, (3) mit einer
    Matrix, die nur die Kolbenlast enthält, kommt genau die Rechnung ohne
    BEM-Körper heraus, (4) sechs Polynome genügen."""
    gemerkt = {}
    orig = MicrophoneCapsule._strahlung_koppeln_3d

    def _merken(self, last, x, *rest, **kwr):
        aus = orig(self, last, x, *rest, **kwr)
        gemerkt["y"] = aus[0]
        return aus
    monkeypatch.setattr(MicrophoneCapsule, "_strahlung_koppeln_3d", _merken)
    k = _bau(kw, squeeze_model="3d")
    g = k._g3d
    for f in (300.0, 9000.0):
        om = 2.0 * np.pi * f
        D = k._solve_3d(np.array([om]), want_loss=True)[0]
        ow = g["n_films"] * g["NF"]
        w = -np.repeat(g["A_fw"] * k._output_weight_3d(g["r_f"]), g["Np"])
        chi = np.sum(w * gemerkt["y"][ow:ow + g["NF"], 2])
        soll = abs(om * chi.imag)
        assert abs(np.sum(D) / soll - 1.0) < 1e-7, (f, D, soll)
        assert np.all(D > 0.0)
        if k.rear_open and k.architecture == "single":
            a, b = k._recip_3d
            assert abs(a / b - 1.0) < 1e-9
    # (3)
    n = k._STRAHLUNG_POLYNOME

    def _nur_kolben(self, omega, einzeln=False):
        zwei = self.architecture == "dual_diaphragm"
        P = 2 * n if zwei else n + int(self.rear_open)
        Z = np.zeros((np.size(omega), P, P), dtype=complex)
        Z[:, 0, 0] = self._radiation_impedance_membrane(omega)
        if zwei:
            Z[:, n, n] = Z[:, 0, 0]
        return Z
    om = 2.0 * np.pi * np.array([300.0, 9000.0])
    with monkeypatch.context() as m:
        m.setattr(MicrophoneCapsule, "_strahlungsmatrix", _nur_kolben)
        X1 = np.array(k._solve_3d(om))
        D1 = k._solve_3d(om, want_loss=True)
        m.setattr(MicrophoneCapsule, "_strahlung_bem", lambda self: False)
        X2 = np.array(k._solve_3d(om))
        D2 = k._solve_3d(om, want_loss=True)
    X1, X2 = (X[np.any(X2 != 0.0, axis=1)] for X in (X1, X2))
    assert np.max(np.abs(X1 / X2 - 1.0)) < 1e-9
    assert np.max(np.abs(D1 / D2 - 1.0)) < 1e-6
    # (4)
    om = 2.0 * np.pi * np.array([4000.0, 12000.0, 18000.0])

    class Mehr(MicrophoneCapsule):
        _STRAHLUNG_POLYNOME = 8
    p_f, p_r = k._source_pressures(om, np.array([0.0]))
    e = []
    for klasse in (MicrophoneCapsule, Mehr):
        Xf, Xr = _bau(kw, klasse, squeeze_model="3d")._solve_3d(om)
        e.append(Xf * p_f[:, 0] + (Xr * p_r[:, 0] if k.rear_open else 0.0))
    d = np.max(np.abs(20.0 * np.log10(np.abs(e[0] / e[1]))))
    assert d < 0.1, d


def test_gp87e_schalter_druckgang_und_kugelmodell():
    """e) 3D-Lösungen nehmen die Last immer einzeln gerechnet, sind also
    in beiden Stellungen des Schalters bitgleich; f) der Druckgang trägt
    keine Freifeldlast; g) Interpolation der Last gegen einzeln
    gerechnet; h) Kugelmodell: unverändert der Kolben ohne Kopplung."""
    om = 2.0 * np.pi * np.array([1000.0, 11000.0])
    raster = 2.0 * np.pi * np.geomspace(20.0, 20000.0, 90)
    X = []
    for an in (True, False):
        M._BEM_RAND.clear()
        k = _bau(DICHT, squeeze_model="3d", bem_interpolation=an)
        k._strahlungsmatrix(raster)
        X.append(np.array(k._solve_3d(om)))
        if an:
            Zi = k._strahlungsmatrix(raster).copy()
            assert k.bem_bericht["gerechnet"] < 90
        else:
            Ze = k._strahlungsmatrix(raster)
            assert k.bem_bericht is None
    assert np.array_equal(X[0], X[1])
    d = np.max(np.abs(Zi - Ze), axis=(1, 2)) / np.max(np.abs(Ze), axis=(1, 2))
    assert np.max(d) < 1e-4, np.max(d)
    f = om / (2.0 * np.pi)
    ohne = _bau(DICHT, squeeze_model="3d", include_diffraction=False)
    d = np.max(np.abs(k.pressure_response(f) / ohne.pressure_response(f)
                      - 1.0))
    assert d < 1e-8, d
    kugel = _bau(dict(K67, axial_body_model="sphere"), squeeze_model="2d")
    Z_v, Z_h, Z_g = kugel._strahlungslast(om)
    assert np.array_equal(Z_v, kugel._radiation_impedance_membrane(om))
    assert np.array_equal(Z_v, Z_h) and not np.any(Z_g)


def test_gp87f_kette_folgt_3d(stand):
    """i) Was die neue Last in 3D ändert, ändert sie in 2D höchstens in
    dieselbe Richtung: gegenüber dem Kolben in der Schallwand rückt 2D an
    Debenhams Kapsel und der K103-Demo näher an die 3D-Wirkung."""
    import app as A
    f = np.array([1000.0, 3000.0, 6000.0, 9000.0, 12000.0, 15000.0])

    class Koerper(MicrophoneCapsule):
        # nur die Last vergleichen, nicht die Schallverteilung (Gegen-
        # probe 88), die am selben Körpermodell hängt
        _SCHALLVERTEILUNG_3D = False

    class Wand(Koerper):
        def _strahlung_bem(self):
            return False
    for name in ("debenham_stereo_condenser", "k103_bauform_demo"):
        with open(os.path.join(EX, name + ".json"), encoding="utf-8") as fh:
            p = A._projekt_params(json.load(fh))[0]
        kw = A._capsule_kwargs(dict(
            p, axial_body="BEM (Kopf + Körper)", diffraction_on=True,
            squeeze_3d=True, squeeze_2d=False, grid_3d_fine=False))
        w = {}
        for sm in ("2d", "3d"):
            H = [_bau(kw, kl, squeeze_model=sm).transfer_function(f)
                 for kl in (Koerper, Wand)]
            w[sm] = 20.0 * np.log10(np.abs(H[0] / H[1]))
        rest = np.sqrt(np.mean((w["2d"] - w["3d"]) ** 2))
        assert rest < np.sqrt(np.mean(w["3d"] ** 2)), (name, w)
        assert np.max(np.abs(w["3d"])) < 1.5, w
        stand.wert(f"{name}_3d_wirkung", float(np.max(np.abs(w["3d"]))),
                   "dB")
