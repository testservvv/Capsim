"""Gegenprobe 89: Membranauslenkung je Pascal (membrane_displacement)."""
import json
import os
import warnings

import numpy as np
import pytest

import microphone_capsule as M
from microphone_capsule import MicrophoneCapsule
from test_schallverteilung import ZWEI
from test_strahlungslast import DICHT, EX, K67, OFFEN, _bau

pytest.importorskip("scipy")
pytestmark = [pytest.mark.bem, pytest.mark.feld3d]

_WURZEL = os.path.join(os.path.dirname(__file__), "..")


@pytest.mark.parametrize("pfosten", [0.0, 3e-3], ids=["frei", "Pfosten"])
def test_gp89a_statische_membran(pfosten):
    """a) Tiefton gegen die exakte Lösung der gespannten Membran unter
    gleichförmigem Druck, T·∇²w = −p: randgespannt w = p·(a² − r²)/4T, mit
    Mittenpfosten (Radius b) kommt der Logarithmus dazu. Prüfling: dünne
    Folie (keine Randschicht), 0,1 V (keine Erweichung) und bei 0,2 Hz ein
    so großes Volumen hinter der Platte, dass sein Luftpolster nicht mehr
    zählt (2 m statt 20 m Tiefe: 1,4 % weniger)."""
    T, a = 60.0, 11e-3
    kw = dict(DICHT, membrane_resonance_hz=None, membrane_tension=T,
              membrane_thickness=1e-6, bias_voltage=0.1,
              include_diffraction=False, cavity_length=20.0, center_post_diameter=pfosten)
    r = np.linspace(0.5 * pfosten, a, 20001)
    w = (a ** 2 - r ** 2) / (4.0 * T)
    if pfosten:
        b = 0.5 * pfosten
        w -= (a ** 2 - b ** 2) / (4.0 * T) * np.log(a / r) / np.log(a / b)
    mittel = 2.0 * M._trapz(w * r, r) / a ** 2
    d = _bau(kw, squeeze_model="3d").membrane_displacement([0.2])
    assert abs(d["front_max_m_pa"][0] / np.max(w) - 1.0) < 0.01
    assert abs(d["front_mean_m_pa"][0] / mittel - 1.0) < 0.01
    # die Kette trifft das Mittel ebenso; ihr Größtwert ist die Schätzung
    # mit der Grundmode (randgespannt 2,316 statt 2 mal das Mittel)
    d = _bau(kw, squeeze_model="2d").membrane_displacement([0.2])
    assert abs(d["front_mean_m_pa"][0] / mittel - 1.0) < 0.02
    assert d["max_estimated"]
    assert 1.0 < d["front_max_m_pa"][0] / np.max(w) < 1.2


@pytest.mark.parametrize("kw", [K67, OFFEN, DICHT],
                         ids=["K67", "offen", "dicht"])
def test_gp89b_feld_spannung_und_reziprozitaet(kw, monkeypatch):
    """b) Das ganze Feld bei 0°, aus einzeln gekoppelten Druckformen
    zusammengesetzt, gibt dasselbe Maximum und Mittel, und seine Spannung
    ist die Übertragung. Das Mittel folgt außerdem aus der Reziprozität:
    der Fluss der Membran ist Σ a_m·q_m mit den Flüssen q_m, die ein
    gleichförmiger Druck an den Druckformen erzeugt."""
    orig = MicrophoneCapsule._strahlung_koppeln_3d
    fang = {}

    def _haken(self, last, x, om, phi_m, A_w, off_w, n_poly, *rest):
        einzeln = []
        for j in range(x.shape[1]):
            x2 = x.copy()
            x2[:, 2] = x[:, j]
            einzeln.append(orig(self, last, x2, om, phi_m, A_w, off_w,
                                n_poly, *rest)[0][:, 2])
        # Quellen und Druckformen; Spalte 2 ist die Ausgangskraft. Mit
        # Rückeinlass ist Spalte 1 keine reine Lösung ohne Außendruck.
        aus = orig(self, last, x, om, phi_m, A_w, off_w, n_poly, *rest)
        einzeln[0], einzeln[1] = aus[0][:, 0], aus[0][:, 1]
        fang.update(y=np.array(einzeln).T, q=aus[2])
        return aus
    monkeypatch.setattr(MicrophoneCapsule, "_strahlung_koppeln_3d", _haken)
    k = _bau(kw, squeeze_model="3d")
    zwei = k.architecture == "dual_diaphragm"
    n = k._STRAHLUNG_POLYNOME
    for f in (700.0, 13000.0):
        om = 2.0 * np.pi * f
        d = k.membrane_displacement([f])
        g = k._g3d
        A = k._bem_druckformen(np.array([om]), np.zeros(1))[:, 0, 0]
        p_r = k._source_pressures_fundamental(np.array([om]),
                                              np.zeros(1))[1][0, 0]
        misch = np.concatenate([[A[0], A[n] if zwei else p_r, 0.0], A[1:n],
                                A[n + 1:] if zwei else []])
        w = fang["y"] @ misch
        off = g["n_films"] * g["NF"]
        A_w = np.repeat(g["A_mw"], g["Np"])
        for i, s in enumerate(("front", "rear") if zwei else ("front",)):
            w_i = w[off + i * g["NM"]:off + (i + 1) * g["NM"]]
            assert np.isclose(np.max(np.abs(w_i)), d[f"{s}_max_m_pa"][0],
                              rtol=1e-9)
            assert np.isclose(abs(A_w @ w_i) / k.S_mem,
                              d[f"{s}_mean_m_pa"][0], rtol=1e-9)
        w_el = w[off:off + g["NF"]]
        e = k._theta * np.sum(np.repeat(
            g["A_fw"] * k._output_weight_3d(g["r_f"]), g["Np"]) * w_el)
        assert np.isclose(-e, k.transfer_function([f], 0.0)[0], rtol=1e-9)
        if zwei:                    # Reziprozität, vorn und hinten
            for i, s in enumerate(("front", "rear")):
                v = A @ fang["q"][:, i] / (1j * om) / k.S_mem
                assert np.isclose(abs(v), d[f"{s}_mean_m_pa"][0], rtol=1e-8)
    assert (d["rear_max_m_pa"] is not None) == zwei


def test_gp89c_modelle_und_gitter():
    """c) Das Flächenmittel ist in 1D, 2D und 3D im Tiefton dasselbe. Das
    Maximum hängt nicht am Gitter: die gespeicherte Voreinstellung (fein)
    gegen das grobe Gitter. Über den Löchern der K67 schwingt die Membran
    im Hochton örtlich weiter aus als im Mittel über den Umfang; ein
    Radialprofil würde das Maximum verfehlen."""
    import app as A
    import voreinstellung as V
    p = dict(A.DEFAULTS, squeeze_3d=False)
    f = np.array([200.0, 1000.0])
    m = []
    for sm in ("1d", "2d", "3d"):
        k = _bau(dict(A._capsule_kwargs(p), squeeze_model=sm,
                      grid_3d="coarse"))
        m.append(k.membrane_displacement(f)["front_mean_m_pa"])
    assert np.max(np.abs(np.array(m) / m[2] - 1.0)) < 0.06, m
    with open(V.DATEI) as fh:
        L = V._dekodieren(json.load(fh)["ergebnis"])["disp"]
    q = [int(np.argmin(np.abs(L["frequency_hz"] - x)))
         for x in (100.0, 1000.0, 8000.0, 16000.0)]
    d = k.membrane_displacement(L["frequency_hz"][q])
    namen = ("front_mean_m_pa", "rear_mean_m_pa",
             "front_max_m_pa", "rear_max_m_pa")
    fein = np.array([L[x][q] for x in namen])
    grob = np.array([d[x] for x in namen])
    assert np.max(np.abs(20.0 * np.log10(grob / fein))) < 0.5, grob / fein

    # örtliches Maximum gegen das größte Mittel über den Umfang
    ringe = []
    orig = MicrophoneCapsule._strahlung_koppeln_3d

    class Ring(MicrophoneCapsule):
        def _strahlung_koppeln_3d(self, last, x, om, phi_m, A_w, off_w,
                                  n_poly, *rest):
            aus = orig(self, last, x, om, phi_m, A_w, off_w, n_poly, *rest)
            g = self._g3d
            w = (np.delete(aus[3], 2, axis=1)[:g["NM"]]
                 @ self._schall_vorn_3d(om, n_poly, einzeln=True)[0])
            ringe.append(np.max(np.abs(np.mean(w.reshape(-1, g["Np"]),
                                               axis=1))))
            return aus
    k = _bau(dict(A._capsule_kwargs(p), squeeze_model="3d",
                  grid_3d="coarse"), Ring)
    d = k.membrane_displacement([12000.0])
    assert d["front_max_m_pa"][0] > 1.2 * ringe[0]


def test_gp89d_kette_ohne_vorspannung():
    """d) 1D/2D: mit der schon gerechneten Übertragung dasselbe wie mit
    eigenem Netzwerk; ohne Vorspannung (keine Spannung, Θ = 0) bleibt die
    Auslenkung endlich. In 3D kostet sie keine weitere Lösung."""
    f = np.array([100.0, 1000.0, 9000.0])
    k = _bau(K67, squeeze_model="2d")
    a = k.membrane_displacement(f)
    b = k.membrane_displacement(f, sensitivity=k.transfer_function(f))
    assert np.allclose(a["front_max_m_pa"], b["front_max_m_pa"], rtol=1e-12)
    assert a["rear_max_m_pa"] is None
    k0 = _bau(K67, squeeze_model="2d", bias_voltage=0.0)
    H = k0.transfer_function(f)
    w0 = k0.membrane_displacement(f, sensitivity=H)["front_mean_m_pa"]
    assert np.all(np.isfinite(w0)) and np.all(w0 > 0.0)
    # die Vorspannung macht die Membran weicher
    assert w0[0] < a["front_mean_m_pa"][0]
    k3 = _bau(DICHT, squeeze_model="3d")
    k3.transfer_function(f)
    n = k3._lu_3d_count
    k3.membrane_displacement(f)
    assert k3._lu_3d_count == n


@pytest.mark.parametrize("kw", [DICHT, ZWEI],
                         ids=["einzeln", "zwei Backplates"])
def test_gp89e_interpolation_und_speicher(kw):
    """e) Interpolation: das Flächenmittel (linear im Feld) wie die
    Übertragungen; der größte Wert bleibt an interpolierten Frequenzen
    offen (er hat im Hochton schmale örtliche Spitzen, die keine
    Kontrollfrequenz verrät), an gerechneten und immer bei 1 kHz ist er
    da. Ein Speichereintrag ohne Auslenkung wird neu gerechnet."""
    f = np.unique(np.r_[np.geomspace(100.0, 20000.0, 120), 1000.0])
    om = 2.0 * np.pi * f
    k = _bau(kw, squeeze_model="3d")
    b = k.interpolation_3d(f)
    assert b["erreicht"] and b["gerechnet"] < 80, b
    gerechnet = set(k.loesungen_3d())
    offen = np.array([x for x in om if float(x) not in gerechnet])[::7]
    n = k._lu_3d_count
    R, g = k._solve_3d(offen, want_disp=True)
    r = k.membrane_displacement(offen / (2.0 * np.pi))["front_mean_m_pa"]
    assert k._lu_3d_count == n, "interpoliert, nicht gelöst"
    frisch = _bau(kw, squeeze_model="3d")
    W, _ = frisch._solve_3d(offen, want_disp=True)
    w = frisch.membrane_displacement(offen / (2.0 * np.pi))[
        "front_mean_m_pa"]
    abw = max(np.max(np.abs(R - W) / np.abs(W[:, :1, :1])),
              np.max(np.abs(r / w - 1.0)))
    assert abw < k._INTERPOL_TOL, abw
    assert np.all(np.isnan(g))
    d = k.membrane_displacement(f)
    da = np.array([float(x) in gerechnet for x in om])
    assert np.array_equal(np.isfinite(d["front_max_m_pa"]), da)
    assert np.all(np.isfinite(d["front_mean_m_pa"]))
    assert da[f == 1000.0].all() and k._lu_3d_count == n
    # alter Eintrag ohne Auslenkung
    o = float(offen[0])
    eintrag = dict(frisch.loesungen_3d()[o])
    soll = eintrag.pop("mittel")
    assert len(eintrag.pop("groesster")) == 1
    alt = _bau(kw, squeeze_model="3d")
    alt.loesungen_3d_einsetzen({o: eintrag})
    alt._solve_3d(offen[:1])
    assert getattr(alt, "_lu_3d_count", 0) == 0
    assert np.allclose(np.ravel(alt._solve_3d(
        offen[:1], want_disp=True)[0]), soll, rtol=1e-9)
    assert alt._lu_3d_count == 1


def test_gp89f_vorgeschichte():
    """f) Der Schalleinfall, den die 3D-Lösung für die Auslenkung einzeln
    rechnet, ändert den Frequenzgang nicht: der liest die Beugung weiter
    aus ihrer Interpolation (Gegenprobe 84), auch wenn vorher schon eine
    Kapsel mit demselben Kopf gerechnet wurde. Lag er im selben Speicher,
    wich eine zweite gleiche Kapsel um 1e-7 dB von der ersten ab."""
    f = np.geomspace(150.0, 19000.0, 10)
    om = 2.0 * np.pi * f
    k = _bau(OFFEN, squeeze_model="3d", bem_interpolation=True)
    k.beugung_vorbereiten(np.geomspace(20.0, 20000.0, 200))
    _, rand = k._bem_bereit()
    vorher = {s for s in rand if s[1] == 0.0}
    H = k.transfer_function(f)
    d = k.membrane_displacement(f)
    assert all((float(o), "vorn") in rand for o in om)
    assert {s for s in rand if s[1] == 0.0} == vorher
    k2 = _bau(OFFEN, squeeze_model="3d", bem_interpolation=True)
    d2 = k2.membrane_displacement(f)
    assert np.max(np.abs(k2.transfer_function(f) / H - 1.0)) < 1e-12
    for q in ("front_max_m_pa", "front_mean_m_pa"):
        assert np.allclose(d[q], d2[q], rtol=1e-12)
    # einzeln gelöst und aus der Interpolation: derselbe Einfall
    a, b = (k._schall_vorn_3d(om, 5, einzeln=e) for e in (True, False))
    assert np.max(np.abs(a - b)) < 1e-5 * np.max(np.abs(a))


def test_gp89g_app():
    """g) App: Kennwert neben der Empfindlichkeit, Kurve, CSV-Spalten; in
    1D/2D ist der Größtwert als Schätzung gekennzeichnet."""
    import app as A
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(os.path.join(_WURZEL, "app.py"),
                           default_timeout=120).run()
    assert not at.exception
    wert = {m.label: m.value for m in at.metric}
    w = wert["Membrane displacement @ 1 kHz"]
    assert w.endswith(" nm/Pa") and 15.0 < float(w.split()[0]) < 30.0
    spalten = [s for d in at.dataframe for s in d.value.columns]
    for s in ("front_max", "front_mean", "rear_max", "rear_mean"):
        assert f"displacement_{s}_nm_pa" in spalten
    with open(os.path.join(EX, "bk4134_comsol_geometrie.json")) as fh:
        p = dict(A._projekt_params(json.load(fh))[0])
    p.update(squeeze_2d=False, squeeze_3d=False, n_points=60,
             dir_freqs=[1000])
    A._session_store("_results_cache").clear()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        k = A.build_capsule(p)
    d = A.compute_results(A._ergebnis_schluessel(p), k)["disp"]
    assert d["max_estimated"] and set(d["bei_1k"]) == {
        "front_max_m_pa", "front_mean_m_pa"}
    assert len(A.displacement_figure(d, False).data) == 2
    d = dict(d, rear_max_m_pa=d["front_max_m_pa"],
             rear_mean_m_pa=d["front_mean_m_pa"], max_estimated=False)
    assert len(A.displacement_figure(d, True).data) == 4
