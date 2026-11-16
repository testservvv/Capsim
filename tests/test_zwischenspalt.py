"""Gegenproben 76, 77: Querweg im K67-Zwischenspalt aus den Kernlagen,
Spacer der K103, Rückfall des Lochkreis-Makroelements gemeldet."""
import json
import logging
import os
import warnings

import numpy as np
import pytest

from basis import *  # noqa: F401,F403

_WURZEL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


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


def _schachbrett_ewald(eta=0.4, n=12):
    """Unendliches Schachbrett aus Quellen (+1) und Senken (−1) im
    Quadratraster mit Abstand 1, −∇²φ = Σ s·δ: regulärer Teil von φ an
    einer Quelle, 2π·lim[φ + ln|x|/2π] (Ewald-Summe in 2D, Punkt minus
    Gaußwolke im Ortsraum, die Wolken im Fourierraum)."""
    from scipy.special import exp1
    a1, a2 = np.array([1.0, 1.0]), np.array([1.0, -1.0])
    lad = [(np.zeros(2), 1.0), (np.array([1.0, 0.0]), -1.0)]
    B = 2.0 * np.pi * np.linalg.inv(np.array([a1, a2]).T).T
    ij = np.arange(-n, n + 1)
    I, J = np.meshgrid(ij, ij, indexing="ij")
    Rg = I.ravel()[:, None] * a1 + J.ravel()[:, None] * a2
    Kg = I.ravel()[:, None] * B[:, 0] + J.ravel()[:, None] * B[:, 1]
    Kg = Kg[np.any(Kg != 0.0, axis=1)]
    s = 0.0
    for pos, q in lad:
        d2 = np.sum((-pos - Rg) ** 2, axis=1)
        d2 = d2[d2 > 1e-24]
        s += q * np.sum(exp1(d2 / (4 * eta**2))) / (4 * np.pi)
    k2 = np.sum(Kg**2, axis=1)
    rho = sum(q * np.exp(-1j * Kg @ pos) for pos, q in lad)
    t = float(np.sum(np.exp(-eta**2 * k2) / k2 * rho).real) / 2.0
    selbst = (np.log(4 * eta**2) - np.euler_gamma) / (4 * np.pi)
    return 2.0 * np.pi * (s + t + selbst)


def _k67_kerne():
    """Kerne des K67-Fotorasters (Gegenproben 71, 73): vordere Hälfte und
    die um den kreisweisen Rückversatz (Lochpaare: 90°) gedrehte hintere."""
    th, _ = k67_raster()
    zv = np.array([0.5 * d * np.exp(1j * np.radians(a + 180.0 * k))
                   for _, d, a in th for k in (0, 1)])
    return zv, zv * 1j


def test_gp76a_grenzfall_unendliches_schachbrett():
    """Gegenprobe 76 a: Grenzfall unendliches Schachbrett.

    Der Querweg zwischen Quellen und Senken im Quadratraster (Abstand p,
    Kernradius a) ist (Q/πK)·[ln(p/a) + C] je Kernpaar, C aus der Ewald-
    Summe: −0.6174 (unabhängig von der Aufteilung η). Die Lagerechnung des
    Modells muss in der Mitte eines großen Rasters genau diesen Kernfluss
    liefern — beide sind Punktquellen mit Randmittel, also bis auf die
    Randwirkung gleich."""
    C = [_schachbrett_ewald(eta) for eta in (0.3, 0.4, 0.5)]
    assert max(C) - min(C) < 1e-9, C
    C = C[1]
    p, a, R = 1e-3, 0.05e-3, 26e-3
    ij = np.arange(-24, 25)
    pk = [(i, j) for i in ij for j in ij if i * i + j * j <= 24 * 24]
    zv = np.array([p * (i + 1j * j) for i, j in pk if (i + j) % 2 == 0])
    zh = np.array([p * (i + 1j * j) for i, j in pk if (i + j) % 2 == 1])
    _, _, paare, Q = _zwischenspalt_querweg(zv, a, zh, a, R, 0.0,
                                            fluesse=True)
    Q_inf = 2.0 * np.pi / (np.log(p / a) + C)
    mitte = int(np.argmin(np.abs(zv)))
    nachbar = zv.size + int(np.argmin(np.abs(zh - p)))
    abw = max(abs(Q[mitte] / Q_inf - 1.0), abs(-Q[nachbar] / Q_inf - 1.0))
    assert paare == 0
    assert abw < 1e-4, \
        (f"Kernfluss in der Rastermitte {Q[mitte]:.6f} gegen das unendliche "
         f"Schachbrett {Q_inf:.6f} (Abweichung {abw:.2e})")
    print(f"Zwischenspalt a) unendliches Schachbrett: C = {C:.5f} (Ewald), "
          f"Kernfluss Rastermitte/Ewald − 1 = {abw:.1e} "
          f"({zv.size + zh.size} Kerne)  OK")


@pytest.mark.slow
def test_gp76b_gegen_differenzenloeser(stand):
    """Gegenprobe 76 b: gegen einen unabhängigen Differenzenlöser.

    K67-Fotoraster (54 + 54 Kerne, 0.6 mm, Elektrode 25.4 mm, Pfosten
    1 mm): kartesische Differenzen mit Shortley–Weller-Kernrändern
    (tests/querweg_fd.py) gegen die Punktquellen des Modells. Es bleibt
    die Verteilung des Drucks längs des Kernrands, ein Fehler O((a/d)²):
    mit halbem Kern muss die Abweichung mindestens auf ein Drittel fallen.
    Der Pfosten ändert an der K67 nichts (3 mm: 0.35 %)."""
    from querweg_fd import querweg_fd
    zv, zh = _k67_kerne()
    R, b, h = 12.7e-3, 0.5e-3, 0.03e-3
    abw = {}
    for a in (0.3e-3, 0.15e-3):
        R1, R2, _ = _zwischenspalt_querweg(zv, a, zh, a, R, b)
        fd = querweg_fd(zv, a, zh, a, R, b, h)[0]
        abw[a] = fd / (R1 + R2) - 1.0
    stand.wert("fd_zu_modell", 1.0 + abw[0.3e-3], "",
               "K67-Raster, Querweg Differenzen/Punktquellen, Kern 0.6 mm")
    assert abs(abw[0.3e-3]) < 7e-3, abw
    assert abs(abw[0.15e-3]) < abs(abw[0.3e-3]) / 3.0, abw
    print(f"Zwischenspalt b) Differenzenlöser/Modell − 1: Kern 0.6 mm "
          f"{abw[0.3e-3] * 100:+.2f} %, 0.3 mm {abw[0.15e-3] * 100:+.3f} %  "
          f"OK")


@pytest.mark.slow
@pytest.mark.feld3d
def test_gp76c_kette_gegen_3d(stand):
    """Gegenprobe 76 c: die 1D/2D-Kette gegen den 3D-Löser.

    Im Tiefton (100 Hz) ist die interne Laufzeit die RC-Laufzeit des
    Phasenschiebers, und mit engem Zwischenspalt trägt dessen Querweg fast
    alles: dort muss die Kette den 3D-Löser (feines Gitter), der den Film
    zwischen den Kernen auflöst, treffen. Bis Gegenprobe 76 lag die
    2D-Kette mit der Škvor-Zelle 20 % darunter (1D mit halben Zellen
    noch weiter). Gewarnt wird hier nichts: kein Kern fluchtet."""
    if not _HAS_SCIPY:
        pytest.skip("SciPy fehlt (3D-Feldlöser)")
    werte = {}
    for hc in (20.0, 40.0):
        d = {}
        for sm in ("1d", "2d", "3d"):
            c = _projekt_kapsel("k67_experimentell_bohrbild",
                                center_gap_um=hc, squeeze_2d=sm == "2d",
                                squeeze_3d=sm == "3d", grid_3d_fine=True)
            assert c.zwischenspalt_befund == {}, c.zwischenspalt_befund
            d[sm] = c.delay_diagnostics(100.0)["dist_int_m"]
        werte[hc] = d
    v20 = werte[20.0]["2d"] / werte[20.0]["3d"]
    stand.wert("zwischen20_2d_zu_3d", v20, "",
               "K67-Raster, 20 µm, interne Laufzeit 100 Hz, 2D/3D fein")
    stand.wert("zwischen40_2d_zu_3d",
               werte[40.0]["2d"] / werte[40.0]["3d"], "",
               "K67-Raster, 40 µm, interne Laufzeit 100 Hz, 2D/3D fein")
    stand.wert("zwischen40_1d_zu_3d",
               werte[40.0]["1d"] / werte[40.0]["3d"], "",
               "K67-Raster, 40 µm, interne Laufzeit 100 Hz, 1D/3D fein")
    assert abs(v20 - 1.0) < 0.01, \
        f"2D-Kette gegen 3D im Grenzfall engen Zwischenspalts: {v20:.4f}"
    print(f"Zwischenspalt c) interne Laufzeit 100 Hz, 2D/3D: 20 µm "
          f"{v20:.4f}, 40 µm {werte[40.0]['2d'] / werte[40.0]['3d']:.4f}; "
          f"1D/3D 40 µm {werte[40.0]['1d'] / werte[40.0]['3d']:.3f}  OK")


def test_gp76d_spacer_volle_zelle(stand):
    """Gegenprobe 76 d: Spacer der K103 — volle Škvor-Zelle je Seite.

    Die Lage der Rückplattenlöcher ist unbekannt. Bis Gegenprobe 76 trug
    jede Seite die HALBE Zelle, die Hälfte des Ausbreitungswiderstands,
    den jedes Loch mindestens hat. Jetzt die volle Zelle (Querweg vom Loch
    zum Mitteldruck bei unkorrelierter Lage auf gleichmäßigen Zellen).
    Zur Einordnung: die Lagerechnung mit Zufallslagen der 60 Rückplatten-
    löcher (nicht überlappend) liegt im Mittel darüber; die halbe Zelle
    unterschreitet sie alle deutlich."""
    c = MicrophoneCapsule(architecture="single", n_through_holes=24,
                          through_hole_diameter=0.8e-3, backplate_diameter=23e-3,
                          rear_spacer_height=50e-6, rear_plate_thickness=2e-3,
                          n_rear_plate_holes=60, rear_plate_hole_diameter=0.8e-3,
                          delay_length=0.0, cavity_length=0.0,
                          n_cavity_holes=0)
    R = c.a_bp

    def zelle(n, a):
        q = n * a * a / R**2
        return (q / 2 - q * q / 8 - np.log(q) / 4 - 3 / 8) / (np.pi * n)

    K = c.h_sp**3 / (12.0 * MU_AIR)
    soll_in, soll_aus = zelle(c.n_th, c.r_th), zelle(c.n_rp, c.r_rp)
    assert abs(c.R_A_sp_in * K / soll_in - 1.0) < 1e-12
    assert abs(c.R_A_sp_out * K / soll_aus - 1.0) < 1e-12
    hp = c._hole_positions()
    zv = np.array([r * np.exp(1j * np.radians(d)) for r, d, _ in hp["th"]])
    rng = np.random.default_rng(1)
    verh = []
    for _ in range(40):
        pk = []
        while len(pk) < c.n_rp:
            z = complex(*rng.uniform(-R, R, 2))
            if (abs(z) <= R - c.r_rp
                    and all(abs(z - w) >= 2 * c.r_rp for w in pk)
                    and np.all(np.abs(zv - z) >= c.r_th + c.r_rp)):
                pk.append(z)
        R1, R2, _ = _zwischenspalt_querweg(zv, c.r_th, np.array(pk),
                                           c.r_rp, R, 0.0)
        verh.append((R1 + R2) / (soll_in + soll_aus))
    verh = np.array(verh)
    stand.wert("spacer_zufall_zu_zelle", float(verh.mean()), "",
               "K103-Vorlage: Lagerechnung mit Zufallslagen / volle Zellen")
    assert verh.min() > 0.5, \
        f"halbe Zelle über einer Zufallslage ({verh.min():.3f})"
    print(f"Zwischenspalt d) Spacer volle Škvor-Zelle je Seite; Zufallslagen "
          f"im Mittel {verh.mean():.2f}-fach (min {verh.min():.2f}), die "
          f"halbe Zelle 0.50-fach  OK")


def test_gp76e_meldungen():
    """Gegenprobe 76 e: fluchtende Kerne und zu große Bohrbilder werden in
    1D/2D gemeldet, im 3D-Löser nicht (er löst den Film selbst auf)."""
    th, bh = k67_raster()
    k67r = dict(K67_KWARGS, backplate_diameter=25.6e-3, bias_voltage=40.0,
                through_hole_rings=th, blind_hole_rings=bh)

    def bau(**kw):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            c = MicrophoneCapsule(**kw)
        return c, [str(x.message) for x in w
                   if str(x.message).startswith("Zwischenspalt")]

    # a) fluchtend: Rückhälfte nicht verdreht -> alle 54 Kernpaare
    c, w = bau(**dict(k67r, half_rotation_deg=0.0))
    assert c.zwischenspalt_befund == {"fluchtend": 54} and len(w) == 1, w
    assert "54 Kernpaare" in w[0]
    # b) versetzt (Standard): keine Meldung
    c, w = bau(**k67r)
    assert c.zwischenspalt_befund == {} and not w
    # c) mehr Kerne als _QUERWEG_MAX: Škvor-Zelle, gemeldet
    n = _QUERWEG_MAX // 2 + 1
    c, w = bau(**dict(K67_KWARGS, n_through_holes=n, n_blind_holes=n,
                      through_hole_diameter=0.1e-3, blind_hole_diameter=0.2e-3,
                      through_hole_rings=None, blind_hole_rings=None,
                      bias_voltage=20.0))
    q = n * c.r_th**2 / c.a_bp**2
    B = q / 2 - q**2 / 8 - np.log(q) / 4 - 3 / 8
    assert c.zwischenspalt_befund == {"zellnaeherung": 2 * n} and len(w) == 1
    assert c._beta_center == (B, B)
    # d) im 3D-Löser keine Warnung
    if _HAS_SCIPY:
        c, w = bau(**dict(k67r, half_rotation_deg=0.0, squeeze_model="3d"))
        assert not w
    print("Zwischenspalt e) fluchtend (54 Paare) und Zellnäherung gemeldet, "
          "versetzt und im 3D-Löser still  OK")


def test_gp77_rueckfall_gemeldet():
    """Gegenprobe 77: das 2D-Feld rechnet Lochkreise ohne Makroelement
    (Gaußband mit Škvor-Zelle wie bis Gegenprobe 59), wenn ein Mittelloch
    auf dem Pfosten sitzt oder ein Lochkreis unter ihn reicht. Bis hier
    stand der Grund nur intern (_fld_band_note); jetzt meldet ihn das
    Modell (band_rueckfall, UserWarning), und die App zeigt ihn."""
    a = 3.6e-3
    bk = dict(membrane_material={"rho": 8900.0, "E": 221e9, "nu": 0.31},
              membrane_diameter=2 * a, membrane_thickness=5e-6,
              air_gap=18.6e-6, backplate_diameter=2 * a,
              backplate_thickness=0.5e-3, bias_voltage=1.0,
              architecture="single", n_blind_holes=0,
              rear_network_enabled=False, fabric_front_rayl=0.0,
              fabric_rear_rayl=0.0, include_diffraction=False,
              squeeze_model="2d")

    def bau(**kw):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            c = MicrophoneCapsule(**{**bk, **kw})
        return c, [str(x.message) for x in w
                   if "ohne Makroelement" in str(x.message)]

    faelle = {
        None: dict(n_through_holes=6, through_hole_rings=[(6, 3.4e-3)],
                   through_hole_diameter=0.8e-3),
        "mittelloch_pfosten": dict(n_through_holes=7,
                                   through_hole_rings=[(1, 0.0), (6, 3.4e-3)],
                                   through_hole_diameter=0.8e-3,
                                   center_post_diameter=0.5e-3),
        "pfosten": dict(n_through_holes=6, through_hole_rings=[(6, 1.0e-3)],
                        through_hole_diameter=0.8e-3,
                        center_post_diameter=0.5e-3),
    }
    for soll, kw in faelle.items():
        c, w = bau(**kw)
        assert c.band_rueckfall == soll, (soll, c.band_rueckfall)
        assert len(w) == (0 if soll is None else 1), w
        assert bool(c._fld_bands) == (soll is None)
    # 1D und 3D betrifft es nicht
    c, w = bau(**faelle["pfosten"], squeeze_model="1d")
    assert c.band_rueckfall is None and not w
    print("Lochkreise ohne Makroelement: Mittelloch auf dem Pfosten und "
          "Lochkreis unter dem Pfosten gemeldet, sonst still  OK")
