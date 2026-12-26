"""Gegenprobe 88: einfallender Schall in 3D mit seiner wirklichen Verteilung
über die Membran."""
import warnings

import numpy as np
import pytest

import microphone_capsule as M
from basis import (_grin_rms, exp0_grin, exp90_grin, f_exp0, f_exp90)
from microphone_capsule import C_AIR, RHO0, MicrophoneCapsule
from test_strahlungslast import DICHT, K67, OFFEN, _bau

pytest.importorskip("scipy")
pytestmark = [pytest.mark.bem, pytest.mark.feld3d]

ZWEI = dict(DICHT, architecture="dual", n_through_holes=36)
ZWEI_OFFEN = dict(OFFEN, architecture="dual", n_through_holes=36)
# Grinnips Kapsel (JAES 54, 157; wie Gegenprobe 41)
GRINNIP = dict(
    membrane_material={"rho": 1630.0, "E": 4.9e9, "nu": 0.37},
    membrane_resonance_hz=3500.0, membrane_diameter=2 * 1.0945e-2,
    membrane_thickness=2.4e-6, air_gap=5.08e-5,
    backplate_diameter=2 * 1.1e-2, backplate_thickness=7.62e-4,
    bias_voltage=73.5, architecture="single",
    through_hole_rings=[(6, 4e-3), (12, 8e-3), (18, 12e-3), (24, 16e-3),
                        (24, 20e-3)],
    through_hole_diameter=2 * 7.62e-4, n_blind_holes=0,
    rear_network_enabled=True, delay_length=0.0,
    cavity_length=5.955e-7 / (np.pi * 1.1e-2 ** 2), n_cavity_holes=0,
    fabric_front_rayl=0.0, fabric_rear_rayl=0.0, body_diameter=33e-3,
    include_diffraction=True, axial_body_model="bem", body_length=11.5e-3,
    bem_body_diameter=0.0)


class Grundmode(MicrophoneCapsule):
    """Bis Gegenprobe 87: das Druckmittel über die Grundmode."""
    _SCHALLVERTEILUNG_3D = False


@pytest.mark.parametrize("kw", [K67, DICHT, ZWEI],
                         ids=["K67", "einzeln", "zwei Backplates"])
def test_gp88a_empfang_und_abstrahlung(kw):
    """a) Reziprozität der ganzen Kapsel: wird sie am Ausgang angetrieben,
    strahlt sie in jede Richtung so stark, wie sie von dort empfängt. Die
    Leistung aus der Strahlungsmatrix (Flüsse X, andere rechte Seite des
    BEM) ist deshalb das Integral des Richtdiagramms über die Kugel. Mit
    dem Mittel über die Grundmode ging das nicht auf."""
    om = 2.0 * np.pi * np.array([500.0, 4000.0, 12000.0, 19000.0])
    x, w = np.polynomial.legendre.leggauss(32)
    fak = RHO0 * C_AIR * (om / C_AIR) ** 2 / (8.0 * np.pi)
    abw = []
    for klasse in (MicrophoneCapsule, Grundmode):
        k = _bau(kw, klasse, squeeze_model="3d")
        Xf, Xr, X_m = k._solve_3d(om, want_forms=True)
        n = k._STRAHLUNG_POLYNOME
        P = k._strahlungsmatrix(om, einzeln=True).shape[1]
        X = np.zeros((om.size, P), dtype=complex)
        X[:, 0] = Xf
        if X_m.shape[1]:
            X[:, 1:n] = X_m[:, :n - 1]
        if k.architecture == "dual_diaphragm":
            X[:, n], X[:, n + 1:] = Xr, X_m[:, n - 1:]
        Z = k._strahlungsmatrix(om, einzeln=True)
        strahlung = np.einsum("fi,fij,fj->f", X.conj(), Z.real, X).real
        Xf, Xr, p_f, p_r = k._antwort_3d(om, np.arccos(x))
        e = Xf[:, None] * p_f + Xr[:, None] * p_r
        empfang = fak * (np.abs(e) ** 2 @ w)
        abw.append(np.abs(empfang / strahlung - 1.0))
    assert np.max(abw[0]) < 1e-3, abw[0]
    assert np.max(abw[1]) > 0.03, abw[1]


@pytest.mark.parametrize("kw", [K67, OFFEN, DICHT],
                         ids=["K67", "offen", "dicht"])
def test_gp88b_antworten_direkt_gerechnet(kw, monkeypatch):
    """b) Die Antworten auf die Druckformen kommen aus den Flüssen der
    Ausgangskraft. Direkt gerechnet, mit dem Außendruck φ_m als rechter
    Seite und derselben Strahlungslast, kommt dasselbe heraus."""
    orig = MicrophoneCapsule._strahlung_koppeln_3d
    direkt = []

    def _direkt(self, last, x, om, phi_m, A_w, off_w, n_poly, *rest):
        g = self._g3d
        w = -np.repeat(g["A_fw"] * self._output_weight_3d(g["r_f"]), g["Np"])
        zeile = []
        for j in range(3, x.shape[1]):
            x2 = x.copy()
            x2[:, 2] = x[:, j]
            y = orig(self, last, x2, om, phi_m, A_w, off_w, n_poly, *rest)[0]
            zeile.append(w @ y[off_w:off_w + g["NF"], 2])
        direkt.append(zeile)
        return orig(self, last, x, om, phi_m, A_w, off_w, n_poly, *rest)
    monkeypatch.setattr(MicrophoneCapsule, "_strahlung_koppeln_3d", _direkt)
    k = _bau(kw, squeeze_model="3d")
    Xf, _, X_m = k._solve_3d(2.0 * np.pi * np.array([700.0, 13000.0]),
                             want_forms=True)
    d = np.abs(X_m - np.array(direkt)) / np.abs(Xf)[:, None]
    assert X_m.shape[1] == (10 if kw is K67 else 5)
    assert np.max(d) < 1e-9, np.max(d)


def test_gp88c_grenzfall_und_reihe():
    """c) Im Tiefton ist der Druck gleichförmig und nichts ändert sich;
    sechs Polynome beschreiben ihn auch bei 90° und 18 kHz."""
    class Mehr(MicrophoneCapsule):
        _STRAHLUNG_POLYNOME = 8
    f = np.array([60.0, 4000.0, 12000.0, 18000.0])
    neu, alt, mehr = (_bau(K67, kl, squeeze_model="3d")
                      for kl in (MicrophoneCapsule, Grundmode, Mehr))
    for w in (0.0, 90.0, 180.0):
        H = [k.transfer_function(f, w) for k in (neu, alt, mehr)]
        d = 20.0 * np.log10(np.abs(np.array(H[1:]) / H[0]))
        assert abs(d[0, 0]) < 0.01, (w, d)
        assert np.max(np.abs(d[1])) < 0.1, (w, d)


def test_gp88d_gegen_grinnips_messung(stand):
    """d) Gegen Grinnips MESSUNG (nicht Grinnips Rechnung) rückt 3D auf
    Achse und bei 90° näher."""
    alt, neu = (_bau(GRINNIP, kl, squeeze_model="3d")
                for kl in (Grundmode, MicrophoneCapsule))
    for w, f, a in ((0.0, f_exp0, exp0_grin), (90.0, f_exp90, exp90_grin)):
        r_alt, r_neu = (_grin_rms(k, w, f, a)[0] for k in (alt, neu))
        assert r_neu < r_alt - 0.4, (w, r_alt, r_neu)
        stand.wert(f"grinnip_messung_{int(w)}grad", r_neu, "dB",
                   f"3D gegen Grinnips Messung bei {int(w)}°, RMS")


def test_gp88e_eine_rechnung_in_allen_auswertungen():
    """e) Frequenzgang, Winkelgänge, Richtdiagramm und Laufzeit rechnen mit
    derselben Verteilung; der Schalter modal_source (Näherung derselben
    Sache in der Kette) wirkt in 3D nicht zusätzlich; Kugelmodell und
    Rechnung ohne Beugung bleiben beim Mittel."""
    f = np.array([1000.0, 9000.0])
    k = _bau(K67, squeeze_model="3d")
    H = {w: k.transfer_function(f, w) for w in (0.0, 90.0, 180.0)}
    r = k.angle_responses(f)
    for w in H:
        assert np.allclose(r["H"][w], H[w], rtol=1e-12, atol=0.0)
    p = k.directivity([9000.0], n_angles=5)["patterns"][9000.0]["linear"]
    assert np.allclose(p[[1, 2]], [abs(H[w][1] / H[0.0][1])
                                   for w in (90.0, 180.0)], rtol=1e-12)
    # Auslöschung bei D_r = G: e(180°) = jω·X_f·p_f·(1 − G/D_r)·Θ/(jω)
    om = 2.0 * np.pi * f
    Xf, Xr, p_f, p_r = k._antwort_3d(om, np.array([np.pi]))
    assert np.allclose(k._theta * Xf * p_f[:, 0] * (1.0 - r["G180"]
                                                    / r["D_r"]),
                       H[180.0], rtol=1e-10)
    tau = k.delay_diagnostics(1000.0)["tau_ext_s"]
    assert abs(tau - np.angle(r["G180"][0]) / om[0]) < 1e-15
    k2 = _bau(K67, squeeze_model="3d", modal_source=1, membrane_modes=3)
    assert np.allclose(k2.transfer_function(f, 90.0), H[90.0], rtol=1e-12)
    for mehr in (dict(axial_body_model="sphere"),
                 dict(include_diffraction=False)):
        a, b = (_bau(dict(K67, **mehr), kl, squeeze_model="3d")
                .transfer_function(f, 90.0)
                for kl in (MicrophoneCapsule, Grundmode))
        assert np.array_equal(a, b), mehr


def test_gp88f_interpolation_und_speicher():
    """f) Die Interpolation trägt die Antworten auf die Druckformen mit; ein
    Speichereintrag ohne sie wird neu gerechnet statt falsch benutzt."""
    f = np.geomspace(100.0, 20000.0, 120)
    om = 2.0 * np.pi * f
    k = _bau(DICHT, squeeze_model="3d")
    b = k.interpolation_3d(f)
    assert b["erreicht"] and b["gerechnet"] < 80, b
    gerechnet = set(k.loesungen_3d())
    offen = [i for i in range(f.size) if float(om[i]) not in gerechnet]
    probe = offen[::9]
    H_i = [k.transfer_function(f[probe], w) for w in (0.0, 90.0)]
    n = k._lu_3d_count
    frisch = _bau(DICHT, squeeze_model="3d")
    for w, h in zip((0.0, 90.0), H_i):
        d = 20.0 * np.log10(np.abs(h / frisch.transfer_function(f[probe], w)))
        assert np.max(np.abs(d)) < 0.02, (w, d)
    assert k._lu_3d_count == n
    eintrag = frisch._solve_3d_cache()[float(om[probe[0]])]
    assert M._formen_3d(eintrag).size == 5
    soll = eintrag.pop("formen")
    X_m = frisch._solve_3d(om[probe[:1]], want_forms=True)[2][0]
    assert frisch._lu_3d_count == len(probe) + 1
    assert np.allclose(X_m, soll, rtol=1e-12)


@pytest.mark.slow
@pytest.mark.parametrize("kw", [ZWEI, ZWEI_OFFEN], ids=["dicht", "offen"])
def test_gp88h_interpolation_ohne_druckformen(kw):
    """h) Zwei Backplates: vor der Frontplatte zählt nur das Flächenmittel,
    die Liste der Druckformen ist LEER, nicht unbekannt. Die interpolierten
    Einträge tragen sie leer weiter, und nach der Interpolation löst weder
    der Winkelgang noch das Rauschen auf dem Plan eine Frequenz (vorher:
    jede interpolierte noch einmal). None bleibt der Eintrag ohne diese
    Größe und wird weiter neu gerechnet."""
    f = np.geomspace(100.0, 20000.0, 100)
    om = 2.0 * np.pi * f
    k = _bau(kw, squeeze_model="3d")
    b = k.interpolation_3d(f)
    assert b["erreicht"] and b["interpoliert"] >= 40, b
    assert k._lu_3d_count == b["gerechnet"]
    ip = k._interpolation_3d_speicher()
    assert len(ip) == b["interpoliert"]
    assert all(e["formen"] == () for e in ip.values())
    # auf dem ganzen Plan keine weitere Zerlegung
    r, s = k.angle_responses(f), k.noise_spectrum(f)
    D = k._solve_3d(om, want_loss=True)
    assert k._lu_3d_count == b["gerechnet"], "Plan löst interpolierte neu"
    # interpolierte Werte gegen einzeln gerechnete
    probe = np.array([i for i in range(f.size) if float(om[i]) in ip])[::9]
    frisch = _bau(kw, squeeze_model="3d")
    r0, s0 = frisch.angle_responses(f[probe]), frisch.noise_spectrum(f[probe])
    D0 = frisch._solve_3d(om[probe], want_loss=True)
    assert frisch._lu_3d_count == probe.size
    # 180° bezogen auf 0°: die Niere löscht hinten aus
    abw = max(np.max(np.abs(r["H"][w][probe] - r0["H"][w])
                     / np.abs(r0["H"][0.0])) for w in r0["H"])
    abw_v = np.max(np.abs(D[probe] - D0) / np.sum(D0, axis=1)[:, None])
    abw_s = np.max(np.abs(s["asd_pa_shz"][probe] / s0["asd_pa_shz"] - 1.0))
    assert abw < k._INTERPOL_TOL, abw
    assert max(abw_v, abw_s) < k._INTERPOL_TOL_VERLUST, (abw_v, abw_s)
    # ein Eintrag ganz ohne die Größe wird weiterhin neu gerechnet
    del ip[float(om[probe[0]])]["formen"]
    X_m = k._solve_3d(om[probe[:1]], want_forms=True)[2]
    assert k._lu_3d_count == b["gerechnet"] + 1 and X_m.shape == (1, 0)
    print(f"Zwei Backplates interpoliert: {b['gerechnet']} von {f.size} "
          f"gerechnet, danach keine; Übertragung auf {abw:.1e}, Verluste "
          f"auf {abw_v:.1e}  OK")


# Neumann U 87 Ai, Niere bei 16 kHz: Polardiagramm der Bedienungsanleitung
# (OPIN0134, 06/2010, S. 30; Freifeld nach IEC 60268-4, Toleranz ±2 dB), dB
# gegen 0°. Digitalisiert bei 900 dpi, Skala aus den sechs Gitterkreisen auf
# 0,03 dB. Zwischen 80° und 145° liegt die Kurve unter −24 dB (die Skala
# endet bei −25 dB).
_U87_16K = {15: -0.9, 20: -1.8, 25: -2.6, 30: -3.9, 35: -5.4, 40: -7.1,
            45: -9.3, 50: -11.6, 55: -14.0, 60: -16.5, 65: -19.1,
            70: -21.4, 75: -23.1, 165: -19.0, 170: -18.6, 175: -18.4,
            180: -18.3}


@pytest.mark.slow
def test_gp88g_k67_gegen_u87(stand):
    """g) Voreinstellung (freie K67) gegen das Datenblatt der U 87 Ai bei
    16 kHz, über eine Terz gemittelt. Das Mikrofon hat Korb und Gehäuse,
    das Modell nicht; geprüft wird deshalb nur, was weit außerhalb davon
    liegt: der Pegel seitlich und hinten."""
    import app as A
    kw = A._capsule_kwargs(dict(A.DEFAULTS, squeeze_3d=True,
                                squeeze_2d=False, grid_3d_fine=False))
    f = 16000.0 * 2.0 ** (np.array([-5, -3, -1, 1, 3, 5]) / 36.0)
    seite = np.arange(80, 150, 5)
    winkel = np.concatenate([[0], list(_U87_16K), seite])
    aus = []
    for klasse in (Grundmode, MicrophoneCapsule):
        k = _bau(kw, klasse)
        Xf, Xr, p_f, p_r = k._antwort_3d(2.0 * np.pi * f,
                                         np.radians(winkel.astype(float)))
        P = np.abs(Xf[:, None] * p_f + Xr[:, None] * p_r) ** 2
        L = 10.0 * np.log10(np.mean(P / P[:, :1], axis=0))[1:]
        d = L[:len(_U87_16K)] - np.array(list(_U87_16K.values()))
        aus.append((float(np.sqrt(np.mean(d ** 2))), float(d[-1]),
                    int(np.sum(L[len(_U87_16K):] > -24.0))))
    alt, neu = aus
    assert abs(neu[1]) < 1.5 < 3.0 < abs(alt[1]), aus
    assert neu[2] <= seite.size // 3 and alt[2] > seite.size // 2, aus
    stand.wert("k67_16k_gegen_u87", neu[0], "dB",
               "Voreinstellung (3D grob) gegen U 87 Ai, 16 kHz, RMS")
