"""Gegenproben 81 und 82: schnellere 3D-Rechnung.

81: eine Unbekannte je Lochmündung und eine Ordnung je Kapsel — dieselbe
    Lösung wie bisher, mit weniger Auffüllung.
82: rationale Interpolation über der Frequenz mit gemessenem Fehler an
    Kontrollfrequenzen, abschaltbar."""
import json
import os
import sys
import warnings

import numpy as np
import pytest

from basis import *  # noqa: F401,F403
import microphone_capsule as M

_WURZEL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DATEN = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      "daten_interpolation_3d.npz")

_EIN_MEMBRAN = dict(
    membrane_material="PET", membrane_resonance_hz=8000.0,
    membrane_diameter=22e-3, membrane_thickness=6e-6,
    membrane_tension=400.0, air_gap=40e-6, backplate_diameter=20e-3,
    backplate_thickness=3e-3, bias_voltage=60.0, n_through_holes=60,
    through_hole_diameter=1.0e-3, n_blind_holes=30,
    blind_hole_diameter=1.2e-3, delay_length=3e-3, cavity_length=12e-3,
    cavity_wall_thickness=1.5e-3, n_cavity_holes=200,
    cavity_hole_diameter=0.2e-3, cavity_hole_axial_position=6e-3,
    fabric_front_rayl=0.0, fabric_rear_rayl=0.0, body_diameter=24e-3,
    include_diffraction=False)
# alle vier Verschaltungen der Lochmündungen im 3D-System
_BAUFORMEN = {
    "single": dict(_EIN_MEMBRAN, architecture="single"),
    "dual": dict(_EIN_MEMBRAN, architecture="dual"),
    "Debenham": dict(DEB_KWARGS, **DEB_CLEARANCE),
    "K67": dict(K67_KWARGS)}


def _alle(kapsel, om):
    """Alle Ausgaben (Gewichte, Knoten, Reziprozität) je Frequenz."""
    kapsel._solve_3d(om)
    loes = kapsel.loesungen_3d()
    return np.array([M._ausgaben_3d(loes[float(o)]) for o in om])


def _abw(a, b):
    """Größte relative Abweichung; exakte Nullen müssen Nullen bleiben."""
    nz = b != 0.0
    assert np.array_equal(a[~nz], b[~nz])
    return float(np.max(np.abs(a[nz] / b[nz] - 1.0)))


@pytest.mark.feld3d
@pytest.mark.skipif(not _HAS_SCIPY, reason="SciPy fehlt (3D-Feldlöser)")
@pytest.mark.parametrize("name", list(_BAUFORMEN))
def test_gp81a_muendung_als_eine_unbekannte(name, monkeypatch):
    """Gegenprobe 81 a: eine Unbekannte je Lochmündung.

    Über einer Mündung ist der Druck einheitlich. Bis Gegenprobe 80
    erzwang das ein Kurzschlussleitwert G_s (10⁴-fach über dem größten
    Flächenleitwert) zwischen je zwei Zellen; jetzt teilen sie sich eine
    Unbekannte. Das muss der Grenzfall G_s → ∞ des alten Systems sein: der
    Abstand ist klein und fällt mit wachsendem G_s wie 1/G_s (geprüft bei
    10- und 100-fach; bei 10⁴-fach liegt er schon nahe der Rundung)."""
    om = 2.0 * np.pi * np.array([100.0, 3000.0, 20000.0])
    kw = dict(_BAUFORMEN[name], squeeze_model="3d")
    neu = MicrophoneCapsule(**kw)
    X = _alle(neu, om)
    g = neu._g3d
    # Zellen einer Mündung teilen sich eine Unbekannte, alle anderen
    # haben eine eigene
    fuss = [(0, c) for c in (g["th_cells"] or []) + (g["th_f"] or [])
            + (g["bhf_cells"] or [])]
    fuss += [(1, c) for c in (g["th_cells"] or []) + (g["th_r"] or [])
             + (g["bhr_cells"] or [])]
    fuss += [(2, c) for c in (g["th_cf"] or []) + (g["th_cr"] or [])]
    if name == "single":
        fuss = [f for f in fuss if f[0] == 0]
    zellen = [f * g["NF"] + c for f, c in fuss]
    assert all(np.unique(g["dof"][z]).size == 1 for z in zellen)
    alle_z = np.concatenate(zellen)
    assert alle_z.size == np.unique(alle_z).size, "Prüfling ohne Überlappung"
    assert (g["dof"].size - (g["dof"].max() + 1)
            == sum(z.size - 1 for z in zellen))
    abst = {}
    monkeypatch.setattr(MicrophoneCapsule, "_MUENDUNG_KONDENSIERT", False)
    for fak in (1.0e1, 1.0e2, 1.0e4):
        monkeypatch.setattr(MicrophoneCapsule, "_EQUI_SHORT", fak)
        alt = MicrophoneCapsule(**kw)
        abst[fak] = _abw(_alle(alt, om), X)
    assert abst[1.0e4] < 1e-5, abst
    assert 7.0 < abst[1.0e1] / abst[1.0e2] < 13.0, \
        f"der Abstand muss wie 1/G_s fallen ({abst})"
    assert neu._lu_3d_groesse[2] < alt._lu_3d_groesse[2]
    print(f"Mündung als eine Unbekannte, {name}: Abstand zum Kurzschluss "
          f"{abst[1.0e1]:.1e}/{abst[1.0e2]:.1e}/{abst[1.0e4]:.1e} bei "
          f"G_s 10/100/10⁴-fach; Unbekannte "
          f"{alt._lu_3d_groesse[0]} → {neu._lu_3d_groesse[0]}, L+U "
          f"{alt._lu_3d_groesse[2] / 1e6:.1f} → "
          f"{neu._lu_3d_groesse[2] / 1e6:.1f} Mio.  OK")


@pytest.mark.feld3d
@pytest.mark.skipif(not _HAS_SCIPY, reason="SciPy fehlt (3D-Feldlöser)")
def test_gp81b_ordnung_einmal_je_kapsel(monkeypatch):
    """Gegenprobe 81 b: die Ordnung der Unbekannten.

    a) Sie wird je Kapsel EINMAL gerechnet (das Muster hängt nicht von der
       Frequenz ab), nach einem neuen Gitter neu.
    b) Ohne pymetis: die Ordnung aus der unvollständigen Zerlegung ist
       genau die, die SuperLU bis Gegenprobe 80 bei jeder Frequenz
       bestimmte (MMD auf A+Aᵀ).
    c) Mit pymetis dieselbe Lösung und höchstens dieselbe Auffüllung;
       fehlt das Paket, rechnet das Modell ohne Meldung mit b)."""
    from scipy.sparse.linalg import splu
    om = 2.0 * np.pi * np.array([200.0, 1000.0, 9000.0])
    kw = dict(DEB_KWARGS, squeeze_model="3d", **DEB_CLEARANCE)
    # ohne das Paket (None in sys.modules: import scheitert)
    monkeypatch.setitem(sys.modules, "pymetis", None)
    ohne = MicrophoneCapsule(**kw)
    systeme = []
    lu_orig = MicrophoneCapsule._lu_solve_3d
    monkeypatch.setattr(
        ohne, "_lu_solve_3d",
        lambda S, rhs: (systeme.append(S), lu_orig(ohne, S, rhs))[1],
        raising=False)
    X0 = _alle(ohne, om[:1])
    p0 = ohne._ordnung_3d_merk[3]
    X_ohne = np.concatenate([X0, _alle(ohne, om[1:])])
    assert ohne._ordnung_art == "mmd"
    # a)
    assert ohne._ordnung_3d_merk[3] is p0, "einmal je Kapsel"
    assert all(np.array_equal(S.indices, systeme[0].indices)
               and np.array_equal(S.indptr, systeme[0].indptr)
               for S in systeme[1:]), "das Muster hängt an der Frequenz"
    # b)
    lu = splu(systeme[0], permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
              options=dict(SymmetricMode=True))
    assert np.array_equal(np.argsort(lu.perm_c), p0)
    assert ohne._lu_3d_groesse[2] == lu.nnz
    ohne._n_phi_3d = ohne._g3d["Np"] // 2
    ohne._build_3d_geometry()
    ohne._solve_3d(om[:1])
    assert ohne._ordnung_3d_merk[3].size < p0.size, "neues Gitter, neu"
    monkeypatch.undo()
    # c)
    text = "pymetis fehlt hier (nur b geprüft)"
    try:
        import pymetis  # noqa: F401
    except ImportError:
        pass
    else:
        mit = MicrophoneCapsule(**kw)
        X_mit = _alle(mit, om)
        assert mit._ordnung_art == "metis"
        d = _abw(X_mit, X_ohne)
        assert d < 1e-9, f"METIS gegen MMD {d:.1e}"
        assert mit._lu_3d_groesse[2] <= lu.nnz
        text = (f"METIS {mit._lu_3d_groesse[2] / 1e6:.2f} statt "
                f"{lu.nnz / 1e6:.2f} Mio. Einträge, Lösung gleich auf "
                f"{d:.0e}")
    print(f"Ordnung einmal je Kapsel, ohne Paket wie SuperLU; {text}  OK")


# ---------------------------------------------------------------------------
# Gegenprobe 82: Interpolation über der Frequenz
# ---------------------------------------------------------------------------
_MUSTER = {"output": (0j,) * 4, "volume": (0j,) * 4, "membrane": (0j,) * 4,
           "recip": None, "knoten": None}


def _probe_kapsel():
    """Kleine Doppelmembran; sie dient nur als Träger der Lösungen."""
    c = MicrophoneCapsule(**dict(DEB_KWARGS, squeeze_model="3d"))
    c._n_r_3d, c._n_phi_3d = 12, 48
    c._build_3d_geometry()
    return c


def _aus_tabelle(kapsel, f, X):
    """``rechnen`` für interpolation_3d, das statt zu lösen die fertigen
    Werte X (je Frequenz f) einsetzt; dazu die Liste der Aufrufe."""
    zeile = {float(x): i for i, x in enumerate(f)}
    aufrufe = []

    def rechnen(liste):
        aufrufe.append(len(liste))
        kapsel.loesungen_3d_einsetzen({
            float(2.0 * np.pi * x): M._eintrag_3d(X[zeile[x]], _MUSTER)
            for x in liste})
    return rechnen, aufrufe


def _wahre_abweichung(kapsel, f, X):
    ip = kapsel._interpolation_3d_speicher()
    e = [np.max(np.abs(M._ausgaben_3d(ip[float(2.0 * np.pi * x)]) - X[i])
                / np.abs(X[i]))
         for i, x in enumerate(f) if float(2.0 * np.pi * x) in ip]
    return float(np.max(e)), len(e)


@pytest.mark.skipif(not _HAS_SCIPY, reason="SciPy fehlt (3D-Feldlöser)")
def test_gp82a_rationale_anpassung():
    """Gegenprobe 82 a: die Anpassung selbst. Rationale Funktionen mit
    sechs gemeinsamen Polpaaren (Güte 0,7 bis 80) muss sie aus wenigen
    Stellen bis auf Rundung treffen, auch zwischen ihnen."""
    f = np.logspace(1, np.log10(25000.0), 400)
    z = 2j * np.pi * f
    rng = np.random.default_rng(3)
    F = np.zeros((f.size, 3), dtype=complex)
    for f0, q in ((60.0, 0.7), (900.0, 5.0), (2100.0, 80.0), (5200.0, 20.0),
                  (9000.0, 60.0), (17000.0, 10.0)):
        w0 = 2.0 * np.pi * f0
        F += (rng.uniform(0.5, 2.0, 3) * w0 ** 2
              / (z ** 2 + z * w0 / q + w0 ** 2)[:, None])
    stellen = np.linspace(0, f.size - 1, 40).round().astype(int)
    R = M._aaa_auswerten(M._aaa_anpassen(z[stellen], F[stellen]), z)
    e = float(np.max(np.abs(R / F - 1.0)))
    assert e < 1e-8, f"{e:.1e}"
    print(f"Rationale Anpassung: sechs Resonanzen aus 40 Stellen auf "
          f"{e:.0e}  OK")


@pytest.mark.slow
@pytest.mark.feld3d
@pytest.mark.skipif(not _HAS_SCIPY, reason="SciPy fehlt (3D-Feldlöser)")
def test_gp82b_interpolation_gegen_volle_rechnung():
    """Gegenprobe 82 b: Interpolation gegen VOLL gerechnete Frequenzgänge.

    Drei Sätze zu je 406 Frequenzen (Plan der App), jede Frequenz gelöst:
    die Voreinstellung fein (assets/voreinstellung.json) sowie `opti` und
    `u87_k67_projekt` grob (tests/daten_interpolation_3d.npz) — die beiden
    schwierigsten Beispielkapseln: `opti` mit den meisten schmalen
    Resonanzen, `u87` mit der größten wahren Abweichung.

    Die Regel endet mit höchstens einem Drittel (`opti`: der Hälfte) der
    Frequenzen, und an den NICHT gerechneten liegt die wahre Abweichung
    höchstens beim Dreifachen der Schwelle (0,026 dB; die Schwelle selbst
    gilt an den Kontrollfrequenzen). Dasselbe auf ausgedünnten Plänen
    (jede zweite und dritte Frequenz, alle Versätze): dort trifft der
    Start andere Stellen, und die Regel darf nicht zufällig passen."""
    import voreinstellung as V
    with open(V.DATEI, encoding="utf-8") as fh:
        L = V._dekodieren(json.load(fh)["loesungen_3d"])
    om = np.array(sorted(L))
    saetze = {"Voreinstellung": (om / (2.0 * np.pi), np.array(
        [M._ausgaben_3d(L[o]) for o in om]))}
    with np.load(_DATEN) as d:
        for name in ("opti", "u87"):
            saetze[name] = (d["f"], d[name])
    tol = MicrophoneCapsule._INTERPOL_TOL
    kapsel = _probe_kapsel()
    zeilen = []
    for name, (f, X) in saetze.items():
        kapsel._build_3d_geometry()             # leerer Lösungsspeicher
        rechnen, _ = _aus_tabelle(kapsel, f, X)
        b = kapsel.interpolation_3d(f, rechnen)
        assert b["erreicht"] and b["plan"] == f.size, (name, b)
        assert b["gerechnet"] + b["interpoliert"] == f.size
        assert b["gerechnet"] <= f.size // (2 if name == "opti" else 3), b
        assert b["fehler"] < tol and b["kontrollen"] == 8, (name, b)
        e, n = _wahre_abweichung(kapsel, f, X)
        assert n == b["interpoliert"]
        assert e < 3.0 * tol, f"{name}: wahre Abweichung {e:.1e}"
        zeilen.append(f"{name} {b['gerechnet']} von {f.size}, "
                      f"{8.686 * e:.4f} dB")
    schlimmste, anteil = 0.0, 0.0
    for name, (f, X) in saetze.items():
        for schritt, versatz in ((2, 0), (2, 1), (3, 0), (3, 1), (3, 2)):
            f_, X_ = f[versatz::schritt], X[versatz::schritt]
            kapsel._build_3d_geometry()
            b = kapsel.interpolation_3d(f_, _aus_tabelle(kapsel, f_, X_)[0])
            assert b["erreicht"], (name, schritt, versatz, b)
            e, _ = _wahre_abweichung(kapsel, f_, X_)
            assert e < 3.0 * tol, f"{name} 1/{schritt}+{versatz}: {e:.1e}"
            schlimmste = max(schlimmste, e)
            anteil = max(anteil, b["gerechnet"] / f_.size)
    print("Interpolation gegen volle Rechnung: " + "; ".join(zeilen)
          + f"; 15 ausgedünnte Pläne: höchstens {8.686 * schlimmste:.4f} dB"
          f", höchstens {100 * anteil:.0f} % der Frequenzen gerechnet  OK")


@pytest.mark.feld3d
@pytest.mark.skipif(not _HAS_SCIPY, reason="SciPy fehlt (3D-Feldlöser)")
def test_gp82c_interpolierte_werte_bleiben_getrennt(monkeypatch):
    """Gegenprobe 82 c: ein interpolierter Wert gilt nie als gerechneter.

    a) Nach der Interpolation bedient _solve_3d den ganzen Plan ohne
       Zerlegung; loesungen_3d gibt nur die gerechneten heraus. An diesen
       gilt der gerechnete Wert, dazwischen trifft die Interpolation eine
       eigene Lösung.
    b) Nach interpolation_3d_verwerfen und nach einer Änderung der Kapsel
       (Strahlungsimpedanz) wird gelöst, nicht interpoliert.
    c) Lässt sich nichts anpassen (Rauschen), wird jede Frequenz
       gerechnet und nichts interpoliert; ebenso bei einem kurzen Plan.
    d) Die Rechnung beginnt nicht von vorn: schon gerechnete Frequenzen
       des Plans zählen mit."""
    c = _probe_kapsel()
    f = np.logspace(1, np.log10(25000.0), 150)
    om = 2.0 * np.pi * f
    verlauf = []
    b = c.interpolation_3d(f, fortschritt=lambda n, e: verlauf.append(n))
    assert b["erreicht"] and b["interpoliert"] > 0, b
    assert c._lu_3d_count == b["gerechnet"] == len(c.loesungen_3d())
    assert verlauf == sorted(verlauf) and verlauf[-1] == b["gerechnet"]
    # a)
    Xi = np.array(c._solve_3d(om, want_rear=True))
    assert c._lu_3d_count == b["gerechnet"], "Plan ohne weitere Zerlegung"
    da = c.loesungen_3d()
    assert len(da) == b["gerechnet"]
    offen = [i for i in range(f.size) if float(om[i]) not in da]
    frisch = _probe_kapsel()
    probe = offen[:: max(1, len(offen) // 6)]
    Xf = np.array(frisch._solve_3d(om[probe], want_rear=True))
    e = _abw(Xi[:, probe], Xf)
    assert e < 3.0 * c._INTERPOL_TOL, f"{e:.1e}"
    # b)
    n0, o1 = c._lu_3d_count, om[probe[1:2]]
    rad = MicrophoneCapsule._radiation_impedance_membrane
    with monkeypatch.context() as m:
        m.setattr(MicrophoneCapsule, "_radiation_impedance_membrane",
                  lambda self, w: 50.0 * rad(self, w))
        x2 = c._solve_3d(o1)[0]
        assert c._lu_3d_count == n0 + 1 and abs(
            x2[0] / Xf[0][1] - 1.0) > 1e-4
    c2 = _probe_kapsel()
    c2.loesungen_3d_einsetzen(da)
    b2 = c2.interpolation_3d(f)                 # d)
    assert b2["erreicht"] and getattr(c2, "_lu_3d_count", 0) \
        == b2["gerechnet"] - b["gerechnet"]
    c2.interpolation_3d_verwerfen()
    n0 = getattr(c2, "_lu_3d_count", 0)
    o1 = om[[i for i in range(f.size)
             if float(om[i]) not in c2.loesungen_3d()][:1]]
    c2._solve_3d(o1)
    assert c2._lu_3d_count == n0 + 1 and float(o1[0]) in c2.loesungen_3d()
    # c)
    monkeypatch.setattr(MicrophoneCapsule, "_INTERPOL_MAX", 40)
    rng = np.random.default_rng(1)
    X = (rng.normal(size=(f.size, 12)) + 1j * rng.normal(size=(f.size, 12)))
    c3 = _probe_kapsel()
    rechnen, aufrufe = _aus_tabelle(c3, f, X)
    b3 = c3.interpolation_3d(f, rechnen)
    assert not b3["erreicht"] and b3["versucht"] and b3["fehler"] is None
    assert b3["gerechnet"] == f.size == sum(aufrufe) \
        and b3["interpoliert"] == 0
    assert c3._interpolation_3d_speicher() is None
    c3._build_3d_geometry()
    kurz = f[::10]
    b4 = c3.interpolation_3d(kurz, _aus_tabelle(c3, f, X)[0])
    assert b4["gerechnet"] == kurz.size and not b4["versucht"]
    print(f"Interpolierte Werte getrennt: {b['gerechnet']} von {f.size} "
          f"gerechnet, dazwischen {e:.0e} gegen eigene Lösungen; verworfen "
          f"bzw. Kapsel geändert → gelöst; Rauschen und kurzer Plan → alle "
          f"gerechnet  OK")
