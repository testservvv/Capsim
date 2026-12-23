"""Gegenprobe 86: Eigenrauschen im 3D-Modell aus der Verlustbilanz."""
import json
import os
import warnings

import numpy as np
import pytest

from basis import *  # noqa: F401,F403
import microphone_capsule as M
from test_beschleunigung_3d import _BAUFORMEN

pytestmark = [pytest.mark.feld3d,
              pytest.mark.skipif(not _HAS_SCIPY, reason="3D: SciPy")]

_WURZEL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_KT4 = 4.0 * K_BOLTZ * T_KELVIN


def _kapsel(**kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return MicrophoneCapsule(**{**kw, "squeeze_model": "3d"})


@pytest.mark.parametrize("name", list(_BAUFORMEN))
def test_gp86a_jede_quelle_einzeln(name, monkeypatch):
    """Gegenprobe 86 a: das Rauschen aus der Verlustbilanz gegen die
    Überlagerung der örtlichen Quellen.

    Jeder örtliche Verlust ist eine thermische Quelle (Nyquist; für Zwei-
    tore und Felder Twiss 1955): der Luftleitwert Y speist einen Fluss der
    Dichte 4kT·(Y + Y^H)/2, die Folie eine Kraft der Dichte 4kT·Im K/ω.
    Die Übertragung jeder Quelle auf den Ausgang kommt aus dem
    TRANSPONIERTEN System, einer eigenen Lösung — das Modell löst das
    nicht transponierte mit einer Kraft am Ausgang."""
    from scipy.sparse.linalg import splu
    par = dict(_BAUFORMEN[name], fabric_front_rayl=20.0,
               fabric_rear_rayl=15.0)
    k = _kapsel(**par)
    fang = []
    lu = MicrophoneCapsule._lu_solve_3d

    def _merken(self, S, rhs):
        fang.append((S.copy(), rhs[:, 2].copy()))
        return lu(self, S, rhs)
    monkeypatch.setattr(MicrophoneCapsule, "_lu_solve_3d", _merken)
    g = k._g3d
    a0 = g["n_films"] * g["NF"]
    zellen = np.arange(a0, a0 + g["n_mem"] * g["NM"])
    if g["dof"] is not None:
        zellen = g["dof"][zellen]
    abw = 0.0
    for f in (100.0, 2000.0, 12000.0):
        om = 2.0 * np.pi * f
        fang.clear()
        D = k._solve_3d(np.array([om]), want_loss=True)[0]
        S, b = fang[0]
        a = splu(S.T.tocsc()).solve(b)       # Übertragung je Zeile von S
        folie = np.zeros(S.shape[0], bool)
        folie[zellen] = True
        p, w = np.where(folie, 0.0, a), np.where(folie, a, 0.0)
        # (Y + Y^H)/2 und Im K/ω, jeweils mit a von beiden Seiten
        quellen = (np.real(p @ (S @ np.conj(p)))
                   + np.imag(w @ (S @ np.conj(w))) / om)
        abw = max(abw, abs(quellen * om**2 / np.sum(D) - 1.0))
        assert np.all(D >= 0.0), f"Verluste müssen positiv sein ({D})"
    assert abw < 1e-6, f"{name}: Quellen gegen Verlustbilanz {abw:.1e}"
    print(f"Eigenrauschen 3D, {name}: jede Quelle einzeln überlagert gegen "
          f"Verlustbilanz {abw:.0e}  OK")


@pytest.mark.parametrize("name", list(_BAUFORMEN))
def test_gp86b_vorderer_pfad(name):
    """Gegenprobe 86 b: der Frontanteil gegen das Rauschen von Strahlung
    und Gewebe allein. Deren Rauschdruck liegt in Reihe mit dem
    Schalldruck, seine Übertragung ist also X_f aus der gewöhnlichen
    Lösung: D_vorn = ω²·Re Z_vorn·|X_f|². Bei zwei Backplates gehört auch
    der vordere Film zum Pfad, dort ist es eine untere Schranke."""
    par = dict(_BAUFORMEN[name], fabric_front_rayl=20.0,
               include_diffraction=True)
    k = _kapsel(**par)
    om = 2.0 * np.pi * np.array([200.0, 3000.0, 12000.0])
    D = k._solve_3d(om, want_loss=True)
    Xf = k._solve_3d(om)[0]
    Z = k._front_radiation(om) + k.rayl_front / k.S_mem
    soll = om**2 * np.real(Z) * np.abs(Xf)**2
    if name == "dual":
        assert np.all(D[:, 0] > soll)
    else:
        assert np.max(np.abs(D[:, 0] / soll - 1.0)) < 1e-6
    print(f"Eigenrauschen 3D, {name}: Frontanteil gegen Z_vorn·|X_f|²  OK")


def _projekt_4134(app, **kw):
    with open(os.path.join(_WURZEL, "examples",
                           "bk4134_comsol_geometrie.json")) as fh:
        p, _ = app._projekt_params(json.load(fh))[:2]
    return app._capsule_kwargs(dict(p, squeeze_2d=False, squeeze_3d=True,
                                    **kw))


def test_gp86c_bk4134(stand):
    """Gegenprobe 86 c: A-Pegel der B&K 4134 im Druckfeld. COMSOL nennt
    für dieselbe Geometrie 18,7 dB(A) (FEM, Modellbibliothek 6.4), die
    Universität Aalborg für das Mikrofon 18 dB(A)."""
    import app as A
    k3 = _kapsel(**_projekt_4134(A, grid_3d_fine=False))
    f = np.logspace(np.log10(20.0), np.log10(20000.0), 60)
    s3 = k3.self_noise(spectrum=k3.noise_spectrum(f))
    kw = {n: v for n, v in _projekt_4134(A).items()
          if not n.startswith("grid_3d")}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s2 = MicrophoneCapsule(**dict(kw, squeeze_model="2d")).self_noise()
    assert abs(s3["spl_a_db"] - 18.7) < 0.5, s3["spl_a_db"]
    assert abs(s3["spl_a_db"] - s2["spl_a_db"]) < 0.5
    assert s3["raster_db"] < 0.05
    stand.wert("bk4134_rauschen_3d", s3["spl_a_db"], "dB(A)",
               "Eigenrauschen B&K 4134 in 3D (COMSOL 18,7)")
    stand.wert("bk4134_rauschen_2d", s2["spl_a_db"], "dB(A)",
               "Eigenrauschen B&K 4134 in 2D (COMSOL 18,7)")
    print(f"Eigenrauschen B&K 4134: 3D {s3['spl_a_db']:.2f}, 2D "
          f"{s2['spl_a_db']:.2f} dB(A) gegen COMSOL 18,7  OK")


def test_gp86d_interpolation():
    """Gegenprobe 86 d: interpolierte Verluste gegen einzeln gerechnete,
    und die Verluste kosten die Übertragung keine Genauigkeit. Einträge
    ohne Verluste (ältere Lösungen) werden neu gerechnet, nicht still als
    null gelesen."""
    k = _kapsel(**_BAUFORMEN["single"])
    f = np.logspace(np.log10(20.0), np.log10(20000.0), 100)
    om = 2.0 * np.pi * f
    b = k.interpolation_3d(f)
    assert b["erreicht"] and b["interpoliert"] >= 40, b
    n = k._lu_3d_count
    D_i = k._solve_3d(om, want_loss=True)
    s_i = k.self_noise(spectrum=k.noise_spectrum(f))
    assert k._lu_3d_count == n, "interpolierte Verluste dürfen nicht lösen"
    k.interpolation_3d_verwerfen()
    D = k._solve_3d(om, want_loss=True)
    s = k.self_noise(spectrum=k.noise_spectrum(f))
    assert k._lu_3d_count == f.size
    abw = np.max(np.abs(D_i - D) / np.sum(D, axis=1)[:, None])
    assert abw < k._INTERPOL_TOL_VERLUST, f"{abw:.1e}"
    d = abs(s_i["spl_a_db"] - s["spl_a_db"])
    assert d < 0.01, f"A-Pegel {d:.3f} dB"
    # Eintrag ohne Verluste
    speicher = k._solve_3d_cache()
    o = float(om[50])
    speicher[o] = {q: v for q, v in speicher[o].items() if q != "verlust"}
    D_neu = k._solve_3d(om[50:51], want_loss=True)
    assert k._lu_3d_count == f.size + 1
    assert np.allclose(D_neu, D[50:51], rtol=1e-12)
    print(f"Eigenrauschen 3D interpoliert: {b['gerechnet']} von {f.size} "
          f"gerechnet, Verluste auf {abw:.1e}, A-Pegel auf {d:.4f} dB  OK")


def test_gp86e_app():
    """Gegenprobe 86 e: die App rechnet das Eigenrauschen in 3D aus den
    Lösungen des Frequenzplans, ohne eine weitere; ein grobes Raster
    meldet sich."""
    import app as A
    with open(os.path.join(_WURZEL, "examples",
                           "bk4134_comsol_geometrie.json")) as fh:
        p = dict(A._projekt_params(json.load(fh))[0])
    p.update(squeeze_2d=False, squeeze_3d=True, grid_3d_fine=False,
             n_points=100, dir_freqs=[1000])
    A._session_store("_results_cache").clear()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        k = A.build_capsule(p)
    erg = A.compute_results(A._ergebnis_schluessel(p), k)
    assert k._lu_3d_count == A._frequenzplan(p).size
    s = erg["noise"]["self"]
    assert abs(s["spl_a_db"] - 18.7) < 0.5 and s["raster_db"] < 0.05
    # schmale Spitze im Raster: jede zweite Stelle ändert den Pegel
    f = np.logspace(np.log10(20.0), np.log10(20000.0), 60)
    S = np.full(60, 1e-12)
    S[41] = 1e-7
    sp = {"frequency_hz": f, "psd_pa2_hz": S, "frac_front": 0 * f,
          "frac_mem": 0 * f, "frac_rear": 0 * f + 1.0}
    grob = k.self_noise(spectrum=sp)["raster_db"]
    assert grob > A._RAUSCH_RASTER_DB, grob
    print(f"Eigenrauschen 3D in der App: {s['spl_a_db']:.1f} dB(A) ohne "
          f"zusätzliche Lösung, grobes Raster meldet {grob:.0f} dB  OK")
