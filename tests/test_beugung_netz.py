"""Gegenprobe 85: Netz der Beugungsrechnung (BEM)."""
import warnings

import numpy as np
import pytest

from basis import *  # noqa: F401,F403
import microphone_capsule as M

pytestmark = [pytest.mark.bem,
              pytest.mark.skipif(not _HAS_SCIPY, reason="BEM: SciPy")]

K = MicrophoneCapsule
_TH = np.array([0.0, 0.5 * np.pi, np.pi])
_HALBZOLL = dict(
    architecture="single", membrane_diameter=8.95e-3,
    membrane_resonance_hz=22000.0, air_gap=20e-6,
    backplate_diameter=7.2e-3, backplate_thickness=0.9e-3,
    n_through_holes=6, through_hole_diameter=1e-3, n_blind_holes=0,
    bias_voltage=200.0, squeeze_model="1d", body_diameter=13.2e-3,
    body_length=12.7e-3, axial_body_model="bem", bem_body_diameter=0.0)


class _Fein(K):
    """Mehr Punkte je Abschnitt, halb so lange Abschnitte, flacheres
    Wachstum an den Kanten, doppelte Winkelquadratur."""
    _BEM_P = 6
    _BEM_H_MAX = K._BEM_H_MAX / 2.0
    _BEM_H_REL = K._BEM_H_REL / 2.0
    _BEM_WACHSTUM = 1.7
    _BEM_NPHI = 2 * K._BEM_NPHI


def _kapsel(**kw):
    p = dict(squeeze_model="1d", axial_body_model="bem",
             body_diameter=34e-3, bem_body_diameter=0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if "architecture" in kw:
            return K(**kw)
        return k67_capsule(**{**p, **kw})


def _druck(kapsel, f, klasse=K):
    """Front- und Rückdruck (0/90/180°) mit dem Netz von ``klasse``."""
    kapsel.__class__ = klasse
    kapsel._bem_geo = kapsel._bem_cache = None
    F, G = kapsel._bem_front_modes(2 * np.pi * np.asarray(f), _TH)
    n = kapsel._bem_geometry()["netz"]["r"].size
    kapsel.__class__ = K
    return np.concatenate([F[0], F[0] * G], axis=1), n


@pytest.fixture(autouse=True)
def _leerer_randspeicher(monkeypatch):
    monkeypatch.setattr(M, "_BEM_RAND", {})


@pytest.mark.parametrize("name, par", [
    ("K67 frei", {}),
    ("K67 mit Körper Ø 56 mm", dict(bem_body_diameter=56e-3)),
    ("K67 mit Körper Ø 21 mm", dict(bem_body_diameter=21e-3)),
    ("1/2 Zoll frei", _HALBZOLL)])
def test_gp85a_netzkonvergenz(name, par):
    """Gegenprobe 85 a: Druck auf Front und Rückseite gegen ein Netz mit
    rund dreifacher Punktzahl. Die alten Elemente lagen am Körper Ø 56 mm
    bei 23,7 kHz um 9 % daneben."""
    f = [300.0, 3000.0, 12000.0, 20000.0, 23650.0]
    k = _kapsel(**par)
    p, n = _druck(k, f)
    p_f, n_f = _druck(k, f, _Fein)
    abw = np.max(np.abs(p - p_f), axis=1)
    assert n_f > 2.0 * n, f"feineres Netz muss feiner sein ({n} -> {n_f})"
    assert np.max(abw) < 3e-3, f"{name}: Netzfehler {np.max(abw):.1e}"
    print(f"BEM-Netz {name}: {n} gegen {n_f} Punkte, Druck auf "
          f"{np.max(abw):.1e} gleich (Einfall = 1)  OK")


def _konstante_elemente(kapsel, f, h, je_bogen):
    """UNABHÄNGIGER zweiter Löser für den freien Kopf: konstante Elemente
    der Länge h auf einem Polygon, Aufpunkt in der Elementmitte — das
    Verfahren bis Gegenprobe 84. Rückgabe: Frontdruck (nf, nθ)."""
    R, zf = kapsel.R_body, 0.5 * kapsel._bem_head_len
    rf = min(0.8e-3, 0.2 * R, 0.4 * zf)
    n1, n2 = int(np.ceil((R - rf) / h)), int(np.ceil(2 * (zf - rf) / h))
    a = 0.5 * np.pi * (1.0 - np.arange(1, je_bogen + 1) / je_bogen)
    r = np.concatenate([np.linspace(0, R - rf, n1 + 1), R - rf + rf
                        * np.cos(a), np.full(n2, R)])
    z = np.concatenate([np.full(n1 + 1, zf), zf - rf + rf * np.sin(a),
                        np.linspace(zf - rf, rf - zf, n2 + 1)[1:]])
    r = np.concatenate([r, R - rf + rf * np.cos(a[::-1])[1:],
                        np.linspace(R - rf, 0, n1 + 1)])
    z = np.concatenate([z, rf - zf - rf * np.sin(a[::-1])[1:],
                        np.full(n1 + 1, -zf)])
    dr, dz = np.diff(r), np.diff(z)
    L = np.hypot(dr, dz)
    mr, mz, nr, nz = r[:-1] + dr / 2, z[:-1] + dz / 2, -dz / L, dr / L
    xg, wg = np.polynomial.legendre.leggauss(4)
    qr = (mr[:, None] + 0.5 * dr[:, None] * xg)[..., None]
    qz = (mz[:, None] + 0.5 * dz[:, None] * xg)[..., None]
    t = (np.arange(192) + 0.5) / 192
    cphi, wphi = np.cos(np.pi * t**2), 4 * np.pi * t / 192

    def _zeile(k, x, y):
        D = np.sqrt((y - qz)**2 + x**2 + qr**2 - 2 * x * qr * cphi)
        g = (nr[:, None, None] * (qr - x * cphi)
             + nz[:, None, None] * (qz - y))
        g = (1j * k * D - 1) * np.exp(1j * k * D) * g / (4 * np.pi * D**3)
        return np.sum((g * qr * wphi).sum(-1) * wg / 2, axis=1) * L
    innen = kapsel._bem_geometry()["chief"]
    diagonale = np.array([_zeile(0.0, *q).real.sum() for q in zip(mr, mz)])
    # Membranrand: Flächenanteil jedes Stirnelements innerhalb a_mem
    ra, rb = np.minimum(r[:-1], kapsel.a_mem), np.minimum(r[1:],
                                                          kapsel.a_mem)
    w = np.where(mz > zf - 1e-9, rb**2 - ra**2, 0.0)
    w = w * kapsel._membrane_mode_weight(0.5 * (ra + rb))
    aus = []
    for x in f:
        k = 2 * np.pi * x / C_AIR
        A = -np.array([_zeile(k, *q) for q in zip(mr, mz)])
        A[np.arange(mr.size), np.arange(mr.size)] += 1.0 + diagonale
        A = np.vstack([A, [-10.0 * _zeile(k, *q) for q in innen]])
        cr, cz = np.array(innen).T

        def _ein(r_, z_):
            return np.stack([_besselj(0, k * r_ * np.sin(th))
                             * np.exp(-1j * k * z_ * np.cos(th))
                             for th in _TH], axis=1)
        b = np.vstack([_ein(mr, mz), 10.0 * _ein(cr, cz)])
        u = np.linalg.lstsq(A, b, rcond=None)[0]
        aus.append(np.conj(w @ u / np.sum(w)))
    return np.array(aus)


def test_gp85b_zweiter_loeser():
    """Gegenprobe 85 b: konstante Elemente (altes Verfahren, eigener Code)
    laufen mit feinerem Netz gegen das Ergebnis des neuen Netzes."""
    f = [3000.0, 12000.0]
    k = _kapsel()
    soll = _druck(k, f)[0][:, :3]
    abw = [float(np.max(np.abs(_konstante_elemente(k, f, h, n) - soll)))
           for h, n in ((1e-3, 7), (0.5e-3, 10), (0.25e-3, 14))]
    assert abw[2] < 5e-4 and abw[2] < 0.35 * abw[0], \
        f"alte Elemente laufen nicht auf das neue Netz zu ({abw})"
    print("BEM-Netz, zweiter Löser: Abstand zum neuen Netz bei 1/0,5/0,25 mm "
          "Elementen " + " / ".join(f"{x:.1e}" for x in abw) + "  OK")


def test_gp85c_membranrand():
    """Gegenprobe 85 c: der Membranrand schneidet seinen Abschnitt genau
    an — die Gewichte summieren sich zur Kreisfläche."""
    for par in ({}, _HALBZOLL):
        k = _kapsel(**par)
        _, W = k._bem_geometry()["front"]
        assert abs(np.sum(W) / (np.pi * k.a_mem**2) - 1.0) < 1e-9
    print("BEM-Netz: Frontgewichte ergeben genau die Membranfläche  OK")
