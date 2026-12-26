# -*- coding: utf-8 -*-
"""
Capsim — Physikalisches Modell einer Kondensatormikrofonkapsel
===============================================================

Schritt 1 des Projekts: die reine Berechnungsklasse ``MicrophoneCapsule``
(Lumped-Element-Modell / elektroakustisches Ersatzschaltbild).
Die GUI mit Plots und Datenexport folgt in einem späteren Schritt.

Modellierungsansatz
-------------------
Die Kapsel wird in der elektroakustischen Impedanz-Analogie beschrieben:

    Schalldruck p        ~  elektrische Spannung   [Pa]
    Volumenfluss q (U)   ~  elektrischer Strom     [m^3/s]
    akust. Impedanz Z_A  ~  elektrische Impedanz   [Pa*s/m^3]

Das gesamte akustische Netzwerk (Strahlung -> Gewebe -> (ggf. vordere
Backplate) -> Membran -> Luftspalt -> Backplate-Löcher -> Gewebe ->
Laufzeitglied -> Hohlraum -> Hohlraumlöcher -> rückwärtiges Schallfeld)
wird als Kette von Zweitoren (ABCD-/Kettenmatrizen) aufgebaut und für
jede Frequenz gelöst. Die beiden "Quellen" sind der Schalldruck am
vorderen Einlass und der Schalldruck an den rückwärtigen Einlassöffnungen;
ihre Phasenbeziehung hängt vom Schalleinfallswinkel ab und erzeugt so die
Richtcharakteristik (Druckgradienten-Prinzip).

Konventionen der Kettenmatrix:  [p_in; q_in] = T * [p_out; q_out]
    Serienimpedanz Z:   T = [[1, Z], [0, 1]]
    Shunt-Admittanz Y:  T = [[1, 0], [Y, 1]]
    Leitung (Länge L):  T = [[cosh(gL), Zc*sinh(gL)],
                             [sinh(gL)/Zc, cosh(gL)]]

Alle Größen in SI-Einheiten, sofern nicht anders angegeben.
"""

import hashlib
import time as _time
import types
import warnings
from functools import reduce

import numpy as np

try:
    # Für die exakte thermoviskose Rohrimpedanz (Zwikker–Kosten) werden
    # Besselfunktionen mit komplexem Argument benötigt; für die Beugung
    # am Kapselkörper sphärische Besselfunktionen.
    from scipy.linalg import solve_banded as _solve_banded
    from scipy.special import jv as _besselj
    from scipy.special import spherical_jn as _sph_jn
    from scipy.special import spherical_yn as _sph_yn
    from scipy.special import yv as _bessely

    _HAS_SCIPY = True
except ImportError:  # pragma: no cover — Fallback auf Näherungsformeln
    _HAS_SCIPY = False

    def _solve_banded(l_and_u, ab, b):
        """Thomas-Algorithmus für das tridiagonale solve_banded-Format
        (1, 1) — damit der exakte statische Arbeitspunkt auch ohne SciPy
        rechnet (ab[0, j] = A[j−1, j], ab[1, j] = A[j, j],
        ab[2, j] = A[j+1, j])."""
        if tuple(l_and_u) != (1, 1):
            raise ValueError("Fallback kann nur tridiagonal (1, 1).")
        sup, dia, sub = ab[0, 1:], ab[1].astype(complex), ab[2, :-1]
        x = np.array(b, dtype=complex)
        n = dia.size
        d = dia.copy()
        for i in range(1, n):
            m = sub[i - 1] / d[i - 1]
            d[i] = d[i] - m * sup[i - 1]
            x[i] = x[i] - m * x[i - 1]
        x[-1] = x[-1] / d[-1]
        for i in range(n - 2, -1, -1):
            x[i] = (x[i] - sup[i] * x[i + 1]) / d[i]
        if np.isrealobj(ab) and np.isrealobj(b):
            return x.real
        return x


def _j0_mode(x):
    """J0(x) für das Membran-Modengewicht (0 <= x <= z_0m).

    Mit SciPy exakt. Ohne SciPy über die Potenzreihe: für die Grundmode
    (x <= 2.405) konvergiert sie nach ~12 Gliedern auf Maschinen-
    genauigkeit. Für höhere Moden reicht das Argument bis z_05 = 14.93;
    dort braucht die Reihe mehr Glieder UND verliert durch Auslöschung
    Stellen (größtes Glied ~7e4 gegen J0 ~ 1e-2). 40 Glieder halten den
    Fehler unter 1e-9 — ausreichend für ein Gewicht, aber bewusst
    dokumentiert statt stillschweigend.
    """
    x = np.asarray(x, dtype=float)
    if _HAS_SCIPY:
        return _besselj(0, x)
    t = -0.25 * x * x
    term = np.ones_like(x)
    out = np.ones_like(x)
    for m in range(1, 41):
        term = term * t / (m * m)
        out = out + term
    return out


def _j1_mode(x):
    """J1(x) für die Modenintegrale (gleiche Konvention wie _j0_mode)."""
    x = np.asarray(x, dtype=float)
    if _HAS_SCIPY:
        return _besselj(1, x)
    t = -0.25 * x * x
    term = 0.5 * x
    out = term.copy()
    for m in range(1, 41):
        term = term * t / (m * (m + 1.0))
        out = out + term
    return out


def _ring_static_shape(u, u_i):
    """Statische Auslenkungsform einer (Ring-)Membran über u = (r/a)².

    Aus T·∇²w = −p mit w(a) = 0 und — bei MITTENTERMINIERUNG — zusätzlich
    w(r_i) = 0:

        w(r) = p/(4T)·[(a²−r²) + (a²−r_i²)·ln(r/a)/ln(a/r_i)]

    In der Modenkoordinate u = (r/a)², u_i = (r_i/a)² (dS = S·du):

        φ(u) = (1−u) − (1−u_i)·ln(u)/ln(u_i).

    ``u_i = 0`` liefert exakt die Parabel 1−u, also bitgleich den Stand
    ohne Mittenterminierung. Der Logarithmus ist der Grund dafür, dass
    schon ein winziger Mittenpfosten die Membran stark versteift: er
    verschwindet nicht wie u_i, sondern nur wie 1/ln(u_i).
    """
    u = np.asarray(u, dtype=float)
    if u_i <= 0.0:
        return 1.0 - u
    su = np.clip(u, u_i, 1.0)
    return (1.0 - su) - (1.0 - u_i) * np.log(su) / np.log(u_i)


def _ring_compliance_factor(rho):
    """C_T(Ring)/C_T(Kreis) = 1 − ρ⁴ + (1−ρ²)²/ln ρ, ρ = r_i/a.

    Geschlossene Form des Volumenintegrals über :func:`_ring_static_shape`
    (Gegenprobe 45 prüft sie gegen die numerische Quadratur). Der
    Grenzwert ρ → 0 ist 1, aber NICHT stetig differenzierbar: bei
    ρ = 0.01 stehen schon 0.783, bei ρ = 0.05 nur noch 0.668.
    """
    if rho <= 0.0:
        return 1.0
    return 1.0 - rho**4 + (1.0 - rho**2) ** 2 / np.log(rho)


def _platten_verduennung(z, D, T, rho_s, a, ri=0.0, nur_f=False):
    """Biegeanteil einer Membranmode mit Vorspannung (Folienverlust,
    Gegenprobe 61; exakte Frequenz, Gegenprobe 62).

    Die Folie ist eine eingespannte Platte unter Zug:

        D·∇⁴w − T·∇²w = ρ_s·ω²·w,   w = w' = 0 am Rand (und am Pfosten).

    Axialsymmetrisch ist w = A·J0(αr) + B·Y0(αr) + C·I0(βr) + D'·K0(βr)
    mit α² = (−T + s)/(2D), β² = (T + s)/(2D), s² = T² + 4D·ρ_s·ω²; ohne
    Pfosten entfallen Y0 und K0. Die Eigenwertgleichung (Determinante der
    Randbedingungen, I und K exponentiell skaliert) wird für die Mode in
    der Nähe der reinen Membranfrequenz ω_T = (z/a)·√(T/ρ_s) gelöst.

    Rückgabe (q, f): q = ∂ln ω²/∂ln D ist der Anteil der Biegeenergie an
    der Formänderungsenergie (Rayleigh), f = ω/ω_T. Für λ = √(D/(T a²))
    ≪ 1 gilt ohne Pfosten q ≈ λ + z²λ² (Randschicht der Breite λ·a an
    der Einspannung plus Krümmung im Innern) und f ≈ 1 + λ. Mit
    ``nur_f`` nur f (eine statt drei Nullstellen). None, wenn keine
    Nullstelle gefunden wird.
    """
    from scipy.optimize import brentq
    from scipy.special import ive, jv, kve, yv

    def det(x, Dx):
        om2 = x * (z / a) ** 2 * T / rho_s
        s = np.sqrt(T * T + 4.0 * Dx * rho_s * om2)
        al = np.sqrt((s - T) / (2.0 * Dx))
        be = np.sqrt((s + T) / (2.0 * Dx))
        if ri <= 0.0:
            return (jv(0, al * a) * be * ive(1, be * a) / ive(0, be * a)
                    + al * jv(1, al * a))
        M = np.empty((4, 4))
        for k, r in enumerate((ri, a)):
            ei = np.exp(be * (r - a))
            ek = np.exp(-be * (r - ri))
            M[2 * k] = (jv(0, al * r), yv(0, al * r),
                        ive(0, be * r) * ei, kve(0, be * r) * ek)
            M[2 * k + 1] = (-al * jv(1, al * r), -al * yv(1, al * r),
                            be * ive(1, be * r) * ei,
                            -be * kve(1, be * r) * ek)
        M /= np.max(np.abs(M), axis=0)
        return float(np.linalg.det(M))

    lam = np.sqrt(D / (T * a * a))

    def wurzel(Dx):
        hi = (1.0 + 4.0 * lam + 4.0 * (z * lam) ** 2 + 1e-3) ** 2
        xs = np.linspace(1.0 - 1e-3, hi, 400)
        vs = [det(x, Dx) for x in xs]
        for k in range(len(xs) - 1):
            if np.isfinite(vs[k]) and np.isfinite(vs[k + 1]) \
                    and vs[k] * vs[k + 1] < 0.0:
                return brentq(det, xs[k], xs[k + 1], args=(Dx,),
                              xtol=1e-15, rtol=1e-15)
        return None

    if nur_f:
        x0 = wurzel(D)
        return None if x0 is None else float(np.sqrt(x0))
    eps = 1e-2
    x0, xp, xm = wurzel(D), wurzel(D * (1 + eps)), wurzel(D * (1 - eps))
    if x0 is None or xp is None or xm is None:
        return None
    q = (np.log(xp) - np.log(xm)) / (np.log(1 + eps) - np.log(1 - eps))
    return float(q), float(np.sqrt(x0))


def _abgestuft(lo, hi, spans, h_max, wachs=0.3):
    """Knoten auf [lo, hi]: in jeder Spanne (a, b, h) die Weite h, nach
    außen wachsend (h + wachs·Abstand), höchstens h_max; lo und hi exakt.
    Jede Spanne bestimmt die Weite nur in ihrer Nähe: eine kleine Mündung
    verfeinert das Gitter um sich, nicht um alle anderen (Gegenprobe 72)."""
    def h_at(x):
        return min([h_max] + [h + wachs * max(a - x, x - b, 0.0)
                              for a, b, h in spans])
    pts = [lo]
    x = lo
    while True:
        h = h_at(x)
        if x + h >= hi - 0.3 * h:
            break
        x += h
        pts.append(x)
    pts.append(hi)
    return np.array(pts)


def _linsen_flaeche(rho, R, r):
    """Fläche des Lochs (Mitte im Abstand R, Radius r) innerhalb des
    Kreises vom Radius rho um die Achse (Kreis-Kreis-Schnitt)."""
    if rho <= 0.0:
        return 0.0
    if R <= 0.0:
        return np.pi * min(rho, r) ** 2
    if rho >= R + r:
        return np.pi * r * r
    if rho <= R - r:
        return 0.0
    if rho <= r - R:
        return np.pi * rho * rho
    if r >= rho + R:
        return np.pi * rho * rho
    a1 = np.arccos(np.clip((R * R + rho * rho - r * r) / (2 * R * rho), -1, 1))
    a2 = np.arccos(np.clip((R * R + r * r - rho * rho) / (2 * R * r), -1, 1))
    w = max((-R + rho + r) * (R + rho - r) * (R - rho + r) * (R + rho + r), 0.0)
    return float(rho * rho * a1 + r * r * a2 - 0.5 * np.sqrt(w))


_MAKRO_CACHE = {}


class _BemRand(dict):
    """Randlösungen u(ω, θ) EINER BEM-Kontur {(ω, θ): u} und ihr statischer
    Kern (Gegenprobe 74). Der Speicher zählt seine Bytes mit."""

    def __init__(self):
        super().__init__()
        self.k0 = None
        self.quellen = None          # s. _bem_quellen
        self.interpol = None         # s. _bem_interpolation
        self.bytes = 0

    def setze(self, schluessel, u):
        # der erste Wert bleibt: mit einer anderen Zahl rechter Seiten
        # fällt dieselbe Lösung in der letzten Stelle anders aus
        if schluessel not in self:
            self.bytes += u.nbytes
            self[schluessel] = u


# Konturfingerabdruck -> _BemRand, zuletzt benutzte Kontur am Ende;
# höchstens _BEM_RAND_MAX Bytes Randlösungen insgesamt
_BEM_RAND = {}
_BEM_RAND_MAX = 64_000_000


def _bem_randspeicher(netz, chief, cphi, wphi, quellen=()):
    """Speicher der Randlösungen für diese Kontur (Gegenprobe 74).

    Die BEM-Randlösung hängt nur an der Kontur (Netzpunkte, Normalen,
    Bogengewichte, CHIEF-Punkte), der φ-Quadratur und k = ω/c. Der Schlüssel ist
    deshalb der Fingerabdruck genau dieser Felder (und der Schall-
    geschwindigkeit): eine Kapsel mit anderen Löchern, anderer Spannung
    oder anderer Folie, aber demselben Kopf und Körper findet die
    Lösungen einer früheren wieder (der Membranspalt geht bei der
    Doppelmembran über die Kopflänge in die Kontur ein); eine injizierte
    Kontur (Gegenproben 21/26/44) hat ihren eigenen Speicher.
    ``quellen``: Zahlen, an denen das von den Membranen abgestrahlte Feld
    hängt (Radius, Polynome, Zahl der Membranen; Gegenprobe 87)."""
    h = hashlib.sha256()
    for k in ("r", "z", "nr", "nz", "ds"):
        h.update(k.encode())
        h.update(np.ascontiguousarray(netz[k], dtype=float).tobytes())
    for teil in (chief, cphi, wphi, [C_AIR, *quellen]):
        h.update(np.ascontiguousarray(teil, dtype=float).tobytes())
    schluessel = h.hexdigest()
    eintrag = _BEM_RAND.pop(schluessel, None)
    if eintrag is None or eintrag.bytes > _BEM_RAND_MAX:
        eintrag = _BemRand()
    _BEM_RAND[schluessel] = eintrag
    while (len(_BEM_RAND) > 1
           and sum(e.bytes for e in _BEM_RAND.values()) > _BEM_RAND_MAX):
        _BEM_RAND.pop(next(iter(_BEM_RAND)))
    return eintrag
# Einträge des dichten Lösungsblocks im Makroelement (8 Byte je Eintrag)
_MAKRO_BLOCK = 4_000_000
# Größtes Sektorgitter eines Lochbands (Gegenprobe 72): gemessen ~0,7 GB
# je Million Knoten (LU-Faktoren), dazu ~0,3 GB Grundlast. Bis Gegenprobe
# 72 wuchs das Gitter ohne Grenze mit 1/r² der kleinsten Mündung (K67 ohne
# Stufe mit 0,2-mm-Kern: 5,9 Mio. Knoten, 6 GB); seit der Verfeinerung je
# Mündung braucht derselbe Fall 0,46 Mio.
_MAKRO_GITTER_MAX = 2_000_000


def _lochband_makro(gruppen, faces, innen, aussen, kappa=None, n_fein=10,
                    nur_knoten=False, je_muendung=True):
    """Lochband als exaktes Makroelement für das axialsymmetrische FV-Feld
    (statischer Reynolds-Film, Leitfähigkeit K = 1; Gegenprobe 60).

    ``gruppen``: Lochgruppen [(n, R, r, Phase)] — n gleichverteilte,
    äquipotentiale Mündungen vom Radius r auf dem Kreis R, das erste Loch
    unter dem Winkel Phase; R < r ist ein Mittelloch (dann ``innen`` None).
    ``faces``: die K+1 Flächenradien der K Bandzellen. ``innen``/``aussen``:
    Radius des Randknotens (Mitte der Nachbarzelle bzw. Plattenrand) oder
    None = dichte Wand am ersten/letzten Face. ``kappa``: relative
    Leitfähigkeit der K+2 Zellen [innere Randzelle, Band, äußere
    Randzelle] (Freistich), sonst 1.

    Gelöst in der log-Ebene ζ = ln z, in der die Reynolds-Gleichung
    konform invariant bleibt: der Kreisring wird zum Streifen, das
    Lochmuster periodisch mit 2π/g (g = ggT der Lochzahlen). Tensorgitter,
    um JEDE Mündung mit n_fein Zellen auf ihren Radius r/R verdichtet
    (Gegenprobe 72; ``je_muendung=False``: überall die Weite der kleinsten
    Mündung wie bis dahin — das Gitter wuchs mit deren 1/r²); am Lochrand
    die symmetrische Shortley–Weller-Form (Gibou et al. 2002, zweite
    Ordnung) mit den analytischen Schnittpunkten der Kreiskontur. Gelöst
    wird das Schurkomplement spaltenblockweise mit dünnen Gewichten; im
    Speicher stehen nur die LU-Faktoren (~0,7 GB je Million Knoten, höchstens
    _MAKRO_GITTER_MAX Knoten, sonst ParameterFehler).

    Knoten des Makroelements: die K Bandzellen (Zellmittel des Drucks
    über die FILMfläche der Zelle — über den Löchern gibt es keinen Film
    — gegen eine über dieselbe Fläche gleichverteilte Quelle; beides ist
    zueinander reziprok), dann [innen], [außen] und je Gruppe ein
    Lochknoten. Rückgabe: Leitwertmatrix Y (symmetrisch, Zeilensumme 0,
    mal K(ω) zu nehmen), die diskreten Filmflächen der Bandzellen und die
    Maske der Zellen mit eigenem Knoten — eine Zelle ganz ohne Filmknoten
    (überlappende Löcher) hat keinen. Das Ergebnis ist maßstabsfrei und
    wird nach der normierten Geometrie zwischengespeichert.
    """
    import math
    from scipy.sparse import csc_matrix, csr_matrix, diags, hstack
    from scipy.sparse.linalg import splu

    faces = np.asarray(faces, dtype=float)
    K = faces.size - 1
    kap = (np.ones(K + 2) if kappa is None
           else np.asarray(kappa, dtype=float))
    s = float(faces[-1])
    key = (tuple((int(n), round(R / s, 12), round(r / s, 12), round(ph, 12))
                 for n, R, r, ph in gruppen),
           tuple(np.round(faces / s, 12)),
           None if innen is None else round(innen / s, 12),
           None if aussen is None else round(aussen / s, 12),
           tuple(np.round(kap, 12)), int(n_fein), bool(je_muendung))
    hit = None if nur_knoten else _MAKRO_CACHE.get(key)
    if hit is not None:
        return hit[0], hit[1] * s * s, hit[2]

    ring = [(gi, n, R / s, r / s, ph) for gi, (n, R, r, ph)
            in enumerate(gruppen) if R >= r]
    mitte = [(gi, n, R / s, r / s, ph) for gi, (n, R, r, ph)
             in enumerate(gruppen) if R < r]
    fz = faces / s
    g = 0
    for _, n, *_ in ring:
        g = math.gcd(g, int(n))
    g = max(g, 1)
    per = 2.0 * math.pi / g
    terms = (["innen"] if innen is not None else []) + \
        (["aussen"] if aussen is not None else [])
    T_grp = {gi: len(terms) + gi for gi in range(len(gruppen))}
    nT = len(terms) + len(gruppen)

    # x = ln ρ: Bandflächen als Gitterknoten, um die Löcher verdichtet
    if mitte:
        x_a = math.log(mitte[0][3])
    elif innen is not None:
        x_a = math.log(innen / s)
    else:
        x_a = math.log(max(fz[0], 1e-4))
    x_b = math.log(aussen / s) if aussen is not None else math.log(fz[-1])
    lf = np.log(np.maximum(fz, 1e-4))
    # Gitterweite je Mündung: n_fein Zellen auf ihren Radius in der
    # log-Ebene (r/R), um jede Mündung für sich verdichtet
    x_spans = [(math.log(max(R - r, 1e-12)), math.log(R + r), r / R / n_fein)
               for _, n, R, r, ph in ring]
    h_t = min(h for _, _, h in x_spans) if ring else None
    if not je_muendung:               # bis Gegenprobe 72: überall die feinste
        x_spans = [(a, b, h_t) for a, b, _ in x_spans]
    bps = sorted(set([x_a, x_b] + [v for v in lf if x_a < v < x_b]))
    X = [bps[0]]
    for a, b in zip(bps[:-1], bps[1:]):
        seg = (np.linspace(a, b, 3) if h_t is None
               else _abgestuft(a, b, x_spans, max(b - a, h_t)))
        X += list(seg[1:])
    X = np.array(X)
    Nx = X.size
    # y periodisch über [0, per)
    loecher = []
    for gi, n, R, r, ph in ring:
        for j in range(int(n)):
            psi = ph + 2.0 * math.pi * j / n
            psi -= per * math.floor(psi / per)
            for k in (-1, 0, 1):
                loecher.append((gi, r, R, psi + k * per))
    if ring:
        y_spans = [(ps - math.asin(min(r / R, 1.0)),
                    ps + math.asin(min(r / R, 1.0)),
                    r / R / n_fein if je_muendung else h_t)
                   for (gi, r, R, ps) in loecher]
        Yg = _abgestuft(0.0, per, y_spans, per / 12.0)[:-1]
    else:
        Yg = np.linspace(0.0, per, 9)[:-1]
    Ny = Yg.size
    if nur_knoten:                    # Größe des Sektorgitters (Aufwand)
        return Nx * Ny
    if Nx * Ny > _MAKRO_GITTER_MAX:   # Speicher ~0,7 GB je Million Knoten
        raise ParameterFehler("lochband_gitter", knoten=Nx * Ny,
                              max=_MAKRO_GITTER_MAX)
    dy = np.diff(np.append(Yg, per))
    wy = 0.5 * (dy + np.roll(dy, 1))
    rho = np.exp(X)[:, None]
    Lg = -np.ones((Nx, Ny), dtype=int)
    Li = -np.ones((Nx, Ny), dtype=int)
    cos_y, sin_y = np.cos(Yg)[None, :], np.sin(Yg)[None, :]
    for li, (gi, r, R, ps) in enumerate(loecher):
        # nur im umschreibenden Fenster des Lochs (ρ in [R − r, R + r],
        # Winkel ps ± asin(r/R), mit Rand) — dort derselbe Ausdruck, also
        # dieselbe Maske; über das ganze Gitter kostete das bei vielen
        # Löchern O(Löcher × Knoten) (64 Kreise à 2000 Löcher: 60 s)
        i0 = int(np.searchsorted(X, math.log(max(R - r, 1e-300)) - 1e-9))
        i1 = int(np.searchsorted(X, math.log(R + r) + 1e-9, side="right"))
        hw = math.asin(min(r / R, 1.0)) + 1e-9
        j0 = int(np.searchsorted(Yg, ps - hw))
        j1 = int(np.searchsorted(Yg, ps + hw, side="right"))
        if i1 <= i0 or j1 <= j0:
            continue
        inn = ((rho[i0:i1] * cos_y[:, j0:j1] - R * math.cos(ps)) ** 2
               + (rho[i0:i1] * sin_y[:, j0:j1] - R * math.sin(ps)) ** 2) \
            < r * r
        Lg[i0:i1, j0:j1][inn] = gi
        Li[i0:i1, j0:j1][inn] = li
    unb = Lg < 0
    if mitte or innen is not None:
        unb[0] = False
    if aussen is not None:
        unb[-1] = False
    idx = -np.ones((Nx, Ny), dtype=int)
    nu = int(unb.sum())
    idx[unb] = np.arange(nu)
    t_in = (T_grp[mitte[0][0]] if mitte
            else (terms.index("innen") if innen is not None else None))
    t_out = terms.index("aussen") if aussen is not None else None
    # Leitfähigkeit je x-Intervall: jedes liegt in genau einer Zelle
    zelle = np.searchsorted(lf, 0.5 * (X[:-1] + X[1:])) - 1
    kap_int = kap[np.clip(zelle + 1, 0, K + 1)]
    hx = np.diff(X)
    wx = np.zeros(Nx)
    wx[:-1] += 0.5 * hx * kap_int
    wx[1:] += 0.5 * hx * kap_int

    def _x_schnitt(xa, xb, y, li):
        gi, r, R, ps = loecher[li]
        d = r * r - (R * math.sin(y - ps)) ** 2
        best = None
        if d >= 0.0:
            c = R * math.cos(y - ps)
            for q in (c - math.sqrt(d), c + math.sqrt(d)):
                if q > 0.0:
                    xq = math.log(q)
                    if min(xa, xb) - 1e-14 <= xq <= max(xa, xb) + 1e-14:
                        dd = abs(xq - xa)
                        best = dd if best is None else min(best, dd)
        return best

    def _y_schnitt(x, ya, richt, li):
        gi, r, R, ps = loecher[li]
        rr = math.exp(x)
        c = (rr * rr + R * R - r * r) / (2.0 * rr * R)
        if abs(c) > 1.0:
            return None
        hw = math.acos(c)
        best = None
        for yq in (ps - hw, ps + hw):
            for k in (-1, 0, 1):
                d = (yq + k * per - ya) * richt
                if d >= -1e-14:
                    best = d if best is None else min(best, d)
        return best

    rows, cols, vals = [], [], []
    diag = np.zeros(nu)
    Bi, Bt, Bv = [], [], []

    def _rand(k, c, t):
        diag[k] += c
        Bi.append(k)
        Bt.append(t)
        Bv.append(c)

    for i in range(Nx - 1):
        a_u, b_u = unb[i], unb[i + 1]
        c0 = wy * kap_int[i] / hx[i]
        both = a_u & b_u
        ka, kb, cb = idx[i, both], idx[i + 1, both], c0[both]
        rows += [ka, kb]
        cols += [kb, ka]
        vals += [-cb, -cb]
        np.add.at(diag, ka, cb)
        np.add.at(diag, kb, cb)
        for (ii, jj_sel, nb) in ((i, np.nonzero(a_u & ~b_u)[0], i + 1),
                                 (i + 1, np.nonzero(b_u & ~a_u)[0], i)):
            for j in jj_sel:
                if Lg[nb, j] >= 0:
                    d = _x_schnitt(X[ii], X[nb], Yg[j], Li[nb, j]) or hx[i]
                    _rand(idx[ii, j], wy[j] * kap_int[i]
                          / max(d, 1e-3 * hx[i]), T_grp[Lg[nb, j]])
                else:
                    _rand(idx[ii, j], c0[j], t_out if nb > ii else t_in)
    for j in range(Ny):
        jn = (j + 1) % Ny
        a_u, b_u = unb[:, j], unb[:, jn]
        c0 = wx / dy[j]
        both = a_u & b_u
        ka, kb, cb = idx[both, j], idx[both, jn], c0[both]
        rows += [ka, kb]
        cols += [kb, ka]
        vals += [-cb, -cb]
        np.add.at(diag, ka, cb)
        np.add.at(diag, kb, cb)
        for (jj, ii_sel, nb, richt) in ((j, np.nonzero(a_u & ~b_u)[0], jn, 1),
                                        (jn, np.nonzero(b_u & ~a_u)[0], j, -1)):
            for i in ii_sel:
                if Lg[i, nb] < 0:
                    continue
                d = _y_schnitt(X[i], Yg[jj], richt, Li[i, nb])
                d = dy[j] if d is None or d > dy[j] else d
                _rand(idx[i, jj], wx[i] / max(d, 1e-3 * dy[j]),
                      T_grp[Lg[i, nb]])
    M = csr_matrix((np.concatenate(vals) if vals else np.zeros(0),
                    (np.concatenate(rows) if rows else np.zeros(0, int),
                     np.concatenate(cols) if cols else np.zeros(0, int))),
                   shape=(nu, nu)) + diags(diag)
    B = csr_matrix((Bv, (Bi, Bt)), shape=(nu, nT))
    # Flächengewichte (ρ² dx dy) je Knoten und Zelle, Hälften je Intervall;
    # dünn besetzt (jeder Knoten liegt in höchstens zwei Zellen)
    Wi, Wj, Wv = [], [], []
    for i in range(Nx):
        m = unb[i]
        if not np.any(m):
            continue
        for iv in (i - 1, i):
            if 0 <= iv < Nx - 1 and 0 <= zelle[iv] < K:
                Wi.append(idx[i, m])
                Wj.append(np.full(int(m.sum()), zelle[iv]))
                Wv.append(0.5 * hx[iv] * math.exp(2 * X[i]) * wy[m])
    W = csc_matrix((np.concatenate(Wv) if Wv else np.zeros(0),
                    (np.concatenate(Wi) if Wi else np.zeros(0, int),
                     np.concatenate(Wj) if Wj else np.zeros(0, int))),
                   shape=(nu, K))
    # Zellen ohne Filmknoten (überlappende Löcher bilden dort einen
    # geschlossenen Ringschlitz) haben keinen eigenen Knoten; der Aufrufer
    # bindet sie an den Lochknoten
    W_sum = np.asarray(W.sum(axis=0)).ravel()
    keep = W_sum > 0.0
    if not np.any(keep):
        raise ValueError("Lochband ohne Filmfläche")
    W, W_sum = W[:, keep], W_sum[keep]
    K = int(keep.sum())
    # Schurkomplement G = Rᵀ M⁻¹ R mit R = [W/W_sum, B], spaltenblockweise
    # gelöst: im Speicher stehen nur die LU-Faktoren und ein Block
    R = hstack([W @ diags(1.0 / W_sum), B], format="csc")
    lu = splu(M.tocsc(), permc_spec="MMD_AT_PLUS_A",
              options=dict(SymmetricMode=True), diag_pivot_thresh=0.0)
    nR = K + nT
    G = np.empty((nR, nR))
    blk = max(1, min(nR, int(_MAKRO_BLOCK // max(nu, 1))))
    for c0 in range(0, nR, blk):
        c1 = min(nR, c0 + blk)
        G[:, c0:c1] = R.T @ lu.solve(R[:, c0:c1].toarray())
    del lu
    # Sektor -> ganze Platte (g Sektoren): Druck je Quelle /g, Ströme je
    # Druck ·g; die gemischten Blöcke sind dimensionslos
    H_cc = G[:K, :K] / g
    H_cc = 0.5 * (H_cc + H_cc.T)
    H_cT = 0.5 * (G[:K, K:] + G[K:, :K].T)
    H_TT = (G[K:, K:] - np.diag(np.asarray(B.sum(axis=0)).ravel())) * g
    H_TT = 0.5 * (H_TT + H_TT.T)
    Hi = np.linalg.inv(H_cc)
    Y = np.empty((K + nT, K + nT))
    Y[:K, :K] = Hi
    Y[:K, K:] = -Hi @ H_cT
    Y[K:, :K] = Y[:K, K:].T
    Y[K:, K:] = H_cT.T @ Hi @ H_cT - H_TT
    A_film = W_sum * g
    if len(_MAKRO_CACHE) > 256:
        _MAKRO_CACHE.clear()
    _MAKRO_CACHE[key] = (Y, A_film, keep)
    return Y, A_film * s * s, keep


# Obergrenze der Kerne beider Hälften für die Lagerechnung des Zwischen-
# spalts (dichtes System, O(N³): 2000 Kerne ~0.5 s, ~200 MB Spitze);
# darüber die Zellnäherung mit Meldung (Gegenprobe 76). Reale Kapseln
# haben ein paar Dutzend bis wenige Hundert Kerne je Hälfte.
_QUERWEG_MAX = 2000


def _zwischenspalt_querweg(zv, av, zh, ah, R, b=0.0, fluesse=False):
    """Querweg im membranlosen Zwischenspalt aus den Kernlagen (Gegenprobe
    76): Reynolds-Film der Leitfähigkeit K = 1 auf dem Kreisring
    b ≤ |z| ≤ R, an beiden Rändern dicht wie der Zwischenspalt des
    3D-Lösers. Die Kerne der vorderen Hälfte (komplexe Lagen zv, Radien av)
    liegen auf dem Druck +1, die der hinteren (zh, ah) auf −1 — gleicher
    Druck je Hälfte wie am Kettenknoten des 1D/2D-Pfads.

    Verfahren: eine Quelle je Kern, Neumann-Funktion der Kreisscheibe
        G(z, ζ) = −[ln|z − ζ| + ln|R² − ζ̄z|] / 2π
    (die Ausgleichsglieder fallen heraus, weil die Flüsse sich zu null
    summieren), der dichte Pfosten über eine Laurent-Reihe, die seine
    Randbedingung Mode für Mode erfüllt. Die Druckbedingung gilt für das
    MITTEL über den Kernrand: für die Felder aller anderen Kerne ist es nach
    dem Mittelwertsatz exakt der Wert in der Kernmitte, für den eigenen
    −ln(a)/2π. Es bleibt die Verteilung längs des Rands, ein Fehler
    O((a/d)²): an der K67 0.44 % gegen einen unabhängigen Differenzen-
    löser, mit halbem Kern 0.01 %. Überlappende Kerne beider Hälften (fluchtend)
    rechnet es als sich berührend — eine obere Schranke; den direkten
    Durchtritt löst nur der 3D-Löser.

    Rückgabe (R_1, R_2, Paare): R_1 = (1 − ⟨p⟩)/Q und R_2 = (⟨p⟩ + 1)/Q
    in Einheiten von 1/K, mit Q dem Fluss durch die vorderen Kerne und ⟨p⟩
    dem Flächenmittel des Drucks — dort hängt die Nachgiebigkeit des
    Schichtvolumens; Paare = Anzahl überlappender Kernpaare beider Hälften.
    Mit ``fluesse`` zusätzlich die Flüsse je Kern (vorn, dann hinten).
    """
    zv = np.asarray(zv, dtype=complex).ravel()
    zh = np.asarray(zh, dtype=complex).ravel()
    z = np.concatenate([zv, zh])
    a = np.concatenate([np.broadcast_to(np.asarray(av, float), zv.shape),
                        np.broadcast_to(np.asarray(ah, float), zh.shape)])
    nv, N = zv.size, zv.size + zh.size
    D = np.abs(z[:, None] - z[None, :])
    # Randmittel des Felds eines Kerns l über den Rand von Kern k: ln d,
    # liegt die Quelle innerhalb des Rands ln a_k (exakt). Kerne beider
    # Hälften, die sich überlappen, rechnen als sich berührend.
    kreuz = np.zeros((N, N), dtype=bool)
    kreuz[:nv, nv:] = True
    kreuz[nv:, :nv] = True
    beruehr = a[:, None] + a[None, :]
    ueb = kreuz & (D < beruehr)
    paare = int(np.count_nonzero(ueb[:nv, nv:]))
    D = np.where(ueb, beruehr, np.maximum(D, a[:, None]))
    del kreuz, beruehr, ueb
    bild = np.abs(R * R - np.conj(z)[None, :] * z[:, None])
    M = -(np.log(D) + np.log(np.maximum(bild, 1e-30 * R * R))) / (2.0 * np.pi)
    del D, bild
    beta = b / R
    if beta > 0.0:
        # Pfosten: H = Σ_m Re[c_m (z̄^−m + z^m/R^2m)] ist am Außenrand
        # dicht; c_m hebt die Radialableitung der Quellfelder bei r = b auf.
        # Je Mode ein symmetrischer Rang-2-Anteil Re(c cᴴ), dimensionslos
        # mit w = z/R: c_k = (β/w̄_k)^m + (β·w_k)^m, |c_k| ≤ 1. Ein Kern,
        # dessen Mitte unter dem Pfosten läge (loch_befund meldet den
        # Überstand), sitzt für die Reihe knapp vor dessen Rand. Nur Kerne
        # mit noch nicht abgeklungenem Glied rechnen weiter mit.
        w = z / R
        rw = np.abs(w)
        w = np.where(rw < 1.01 * beta, w / np.maximum(rw, 1e-300)
                     * 1.01 * beta, w)
        s = np.ones(N, dtype=complex)
        t = np.ones(N, dtype=complex)
        for m in range(1, 4001):
            s = s * (beta / np.conj(w))
            t = t * (beta * w)
            c = s + t
            idx = np.flatnonzero(np.abs(c) > 1e-15)
            if idx.size == 0:
                break
            ci = c[idx]
            M[np.ix_(idx, idx)] += (
                np.real(np.outer(ci, np.conj(ci)))
                / (2.0 * np.pi * m * (1.0 - beta ** (2 * m))))
    A = np.zeros((N + 1, N + 1))
    A[:N, :N] = M
    A[:N, N] = 1.0
    A[N, :N] = 1.0
    rhs = np.concatenate([np.ones(nv), -np.ones(N - nv), [0.0]])
    sol = np.linalg.solve(A, rhs)
    Q, kst = sol[:N], sol[N]
    Qv = float(np.sum(Q[:nv]))
    # Flächenmittel über den Ring: Mittel über die Scheibe minus Pfosten-
    # fläche (dort ist G harmonisch: π b²·G(0, ζ)); H hat Mittel null
    rho2 = np.abs(z) ** 2
    g_scheibe = -(np.log(R) - (R * R - rho2) / (2.0 * R * R)
                  + 2.0 * np.log(R)) / (2.0 * np.pi)
    g_null = -(np.log(np.maximum(np.sqrt(rho2), 1e-300))
               + 2.0 * np.log(R)) / (2.0 * np.pi)
    g_ring = (R * R * g_scheibe - b * b * g_null) / (R * R - b * b)
    p_mittel = float(g_ring @ Q + kst)
    if fluesse:
        return (1.0 - p_mittel) / Qv, (p_mittel + 1.0) / Qv, paare, Q
    return (1.0 - p_mittel) / Qv, (p_mittel + 1.0) / Qv, paare


# ---------------------------------------------------------------------------
# Stoffwerte Luft bei 20 °C, 1013 hPa
# ---------------------------------------------------------------------------
RHO0 = 1.204          # Dichte der Luft                      [kg/m^3]
C_AIR = 343.4         # Schallgeschwindigkeit                [m/s]
MU_AIR = 1.82e-5      # dynamische Viskosität                [Pa*s]
P_ATM = 101325.0      # statischer Luftdruck                 [Pa]
GAMMA = 1.402         # Adiabatenexponent                    [-]
PRANDTL = 0.71        # Prandtl-Zahl                         [-]
EPS0 = 8.8541878128e-12  # elektrische Feldkonstante         [F/m]
_trapz = getattr(np, "trapezoid", None) or np.trapz  # np>=2.0: trapezoid
K_BOLTZ = 1.380649e-23   # Boltzmann-Konstante               [J/K]
T_KELVIN = 293.15        # Lufttemperatur (20 °C, konsistent
                         # mit RHO0/C_AIR/MU_AIR)            [K]
P_REF = 2.0e-5           # Bezugsschalldruck                 [Pa]


# ---------------------------------------------------------------------------
# Meldungen bei ungültigen Parametern (zweisprachig, Gegenprobe 66)
# ---------------------------------------------------------------------------
# Jede Meldung, die eine Parameterwahl auslösen kann — beim Bau einer
# Kapsel oder in einer Rechnung, die an ihren Maßen scheitert —, steht hier
# auf Deutsch und Englisch, mit denselben Platzhaltern. Das Modell meldet
# deutsch (str(exc)); die Oberfläche zeigt dieselbe Meldung über
# ParameterFehler.text(sprache) in ihrer Sprache. Fehler, die nur ein
# falscher Aufruf aus eigenem Code auslösen kann (Argumente interner
# Löser, Rauschspektrum, Druckgang bei offener Rückseite), bleiben
# einfache ValueError.
_MELDUNGEN = {
    "material_unbekannt": {
        "de": "Unbekanntes Membranmaterial '{name}'. Verfügbar: {liste} "
              "oder dict mit rho/E/nu.",
        "en": "Unknown membrane material '{name}'. Available: {liste} or "
              "a dict with rho/E/nu.",
    },
    "eta_negativ": {
        "de": "Verlustfaktor eta der Folie darf nicht negativ sein.",
        "en": "The loss factor eta of the film must not be negative.",
    },
    "membran_positiv": {
        "de": "Membrangeometrie und Vorspannung müssen > 0 sein.",
        "en": "Membrane geometry and tension must be > 0.",
    },
    "moden_bereich": {
        "de": "membrane_modes muss zwischen 1 und {n} liegen "
              "(axialsymmetrische (0,m)-Moden).",
        "en": "membrane_modes must be between 1 and {n} (axisymmetric "
              "(0,m) modes).",
    },
    "modal_source": {
        "de": "modal_source ist ein Schalter: 0 (aus, Voreinstellung) oder "
              "1 (modenabhängiger Quelldruck).",
        "en": "modal_source is a switch: 0 (off, default) or 1 "
              "(mode-dependent source pressure).",
    },
    "pfosten_negativ": {
        "de": "center_post_diameter darf nicht negativ sein.",
        "en": "center_post_diameter must not be negative.",
    },
    "pfosten_zu_gross": {
        "de": "Mittenterminierung: r_i/a = {rho:.3f} — über 0.6 ist die "
              "Membran ein schmaler Ring, für den die hier benutzten "
              "Lumped-Formen (ein Freiheitsgrad, Kolbenmasse) nicht mehr "
              "sinnvoll sind.",
        "en": "Center termination: r_i/a = {rho:.3f} — above 0.6 the "
              "membrane is a narrow ring, for which the lumped forms used "
              "here (one degree of freedom, piston mass) no longer make "
              "sense.",
    },
    "pfosten_scipy": {
        "de": "Mittenterminierung braucht SciPy (Besselfunktionen zweiter "
              "Art für die Ringmoden).",
        "en": "Center termination requires SciPy (Bessel functions of the "
              "second kind for the ring modes).",
    },
    "architektur": {
        "de": "architecture muss 'single', 'dual' oder 'dual_diaphragm' "
              "sein.",
        "en": "architecture must be 'single', 'dual' or 'dual_diaphragm'.",
    },
    "zwischenspalt_negativ": {
        "de": "center_gap darf nicht negativ sein.",
        "en": "center_gap must not be negative.",
    },
    "lochkreis_paar": {
        "de": "{art}: jeder Lochkreis braucht das Paar (Anzahl, "
              "Lochkreis-Durchmesser).",
        "en": "{art}: every pitch circle needs the pair (count, "
              "pitch-circle diameter).",
    },
    "lochzahl_negativ": {
        "de": "{art}: Lochanzahl darf nicht negativ sein.",
        "en": "{art}: the number of holes must not be negative.",
    },
    "lochband_gitter": {
        "de": "2D-Feldmodell: das Lochband bräuchte {knoten} Gitterknoten "
              "(höchstens {max}, etwa 0,7 GB je Million). Bitte das 1D- "
              "oder 3D-Modell wählen.",
        "en": "2D field model: the hole band would need {knoten} grid "
              "nodes (at most {max}, about 0.7 GB per million). Please "
              "choose the 1D or 3D model.",
    },
    "lochkreis_winkel": {
        "de": "{art}: ein Winkel gilt nur für einen Lochkreis (Ø > 0) "
              "und muss endlich sein.",
        "en": "{art}: an angle applies only to a pitch circle (Ø > 0) "
              "and must be finite.",
    },
    "lochkreis_radius": {
        "de": "{art}: Lochkreisradius muss zwischen 0 und "
              "Backplate-Radius liegen.",
        "en": "{art}: the pitch-circle radius must lie between 0 and the "
              "backplate radius.",
    },
    "durchgangsloch_d": {
        "de": "Durchgangslochdurchmesser muss > 0 sein.",
        "en": "The through-hole diameter must be > 0.",
    },
    "dual_ohne_loecher": {
        "de": "Dual-Architektur ohne Durchgangslöcher: die vordere "
              "Backplate würde die Membran vollständig vom Schallfeld "
              "isolieren.",
        "en": "Dual architecture without through holes: the front "
              "backplate would isolate the membrane completely from the "
              "sound field.",
    },
    "blindloch_tiefe": {
        "de": "Blindlochtiefe muss zwischen 0 und Backplate-Dicke liegen.",
        "en": "The blind-hole depth must lie between 0 and the backplate "
              "thickness.",
    },
    "stufe_tiefe": {
        "de": "Stufenbohrung: die Senkungstiefe (= Blindlochtiefe) muss "
              "zwischen 0 und Backplate-Dicke liegen.",
        "en": "Stepped bore: the counterbore depth (= blind-hole depth) "
              "must lie between 0 and the backplate thickness.",
    },
    "stufe_weite": {
        "de": "Stufenbohrung: die Senkung muss weiter sein als der Kern "
              "(Sackloch-Ø > Durchgangsloch-Ø).",
        "en": "Stepped bore: the counterbore must be wider than the core "
              "(blind-hole Ø > through-hole Ø).",
    },
    "stufe_anzahl": {
        "de": "Stufenbohrung: höchstens so viele Durchgangslöcher wie "
              "Senkungen (jedes Durchgangsloch sitzt in einer Senkung; "
              "Blindlochanzahl = Gesamtzahl der Senkungen).",
        "en": "Stepped bore: at most as many through holes as "
              "counterbores (every through hole sits in a counterbore; "
              "number of blind holes = total number of counterbores).",
    },
    "klemmring_negativ": {
        "de": "Klemmring-Dicke und -Breite dürfen nicht negativ sein.",
        "en": "Clamp-ring thickness and width must not be negative.",
    },
    "freistich_negativ": {
        "de": "Clearance-Ring-Maße dürfen nicht negativ sein.",
        "en": "Clearance-ring dimensions must not be negative.",
    },
    "randspalt_negativ": {
        "de": "Randspalt-Breite darf nicht negativ sein.",
        "en": "The edge-vent width must not be negative.",
    },
    "randspalt_laenge": {
        "de": "Randspalt-Kanallänge muss > 0 sein.",
        "en": "The edge-vent channel length must be > 0.",
    },
    "randspalt_bauform": {
        "de": "Randspalt (ring_vent_width) gilt nur für die Bauformen "
              "'single'/'dual' — bei der Doppelmembran-Bauform versiegeln "
              "Spacer/Klemmringe den Elektrodenrand.",
        "en": "An edge vent (ring_vent_width) applies only to the "
              "'single'/'dual' architectures — in the dual-diaphragm "
              "design, spacers/clamp rings seal the electrode rim.",
    },
    "rueckplatte_negativ": {
        "de": "Spacer-Höhe, Rückplatten-Dicke und -Lochzahl dürfen nicht "
              "negativ sein.",
        "en": "Spacer height, rear-plate thickness and rear-plate hole "
              "count must not be negative.",
    },
    "rueckplatte_loch": {
        "de": "Rückplatten-Lochdurchmesser muss > 0 sein.",
        "en": "The rear-plate hole diameter must be > 0.",
    },
    "hohlraum_lochlage": {
        "de": "cavity_hole_position muss 'circumference' oder 'end' sein.",
        "en": "cavity_hole_position must be 'circumference' or 'end'.",
    },
    "gewebe_lage": {
        "de": "fabric_rear_position muss 'backplate' oder 'inlet' sein.",
        "en": "fabric_rear_position must be 'backplate' or 'inlet'.",
    },
    "gewebe_einlass": {
        "de": "fabric_rear_position='inlet': die Doppelmembran-Bauform hat "
              "keine rückwärtigen Einlasslöcher — ihr rückwärtiges Gewebe "
              "liegt über der Rückmembran ('backplate' nutzen).",
        "en": "fabric_rear_position='inlet': the dual-diaphragm design has "
              "no rear inlet holes — its rear fabric lies over the rear "
              "membrane (use 'backplate').",
    },
    "koerperlaenge": {
        "de": "body_length muss > 0 sein (oder None).",
        "en": "body_length must be > 0 (or None).",
    },
    "spaltmodell": {
        "de": "squeeze_model muss '1d', '2d' oder '3d' sein.",
        "en": "squeeze_model must be '1d', '2d' or '3d'.",
    },
    "dreid_stufe": {
        "de": "squeeze_model='3d' mit Stufenbohrung erfordert bei der "
              "Doppelmembran-Bauform center_gap > 0 (zwei "
              "Elektrodenhälften, K67-Typ).",
        "en": "squeeze_model='3d' with stepped bores requires "
              "center_gap > 0 in the dual-diaphragm design (two electrode "
              "halves, K67 type).",
    },
    "dreid_ohne_loecher": {
        "de": "squeeze_model='3d' erfordert Durchgangslöcher oder einen "
              "Randspalt.",
        "en": "squeeze_model='3d' requires through holes or an edge vent.",
    },
    "gitter": {
        "de": "grid_3d muss 'coarse' oder 'fine' sein.",
        "en": "grid_3d must be 'coarse' or 'fine'.",
    },
    "randspalt_rueckplatte": {
        "de": "Randspalt ist nicht mit Spacer/Rückplatte (K103-Bauform) "
              "kombinierbar — beide teilen sich den Backplate-Rand.",
        "en": "An edge vent cannot be combined with spacer/rear plate "
              "(K103 design) — both share the backplate rim.",
    },
    "randspalt_1d": {
        "de": "Randspalt PLUS Durchgangslöcher erfordert ein Feldmodell "
              "(Stromaufteilung Rand/Löcher); die Kolben-Kette des "
              "1D-Pfads ohne SciPy rechnet nur den rein randbelüfteten "
              "Fall (n_through_holes = 0).",
        "en": "Edge vent PLUS through holes requires a field model (flow "
              "split between rim and holes); the piston chain of the 1D "
              "path without SciPy only handles the purely edge-vented "
              "case (n_through_holes = 0).",
    },
    "koerpermodell": {
        "de": "axial_body_model muss 'sphere', 'spheroid' oder 'bem' sein.",
        "en": "axial_body_model must be 'sphere', 'spheroid' or 'bem'.",
    },
    "koerpermodell_scipy": {
        "de": "axial_body_model='{modell}' erfordert SciPy.",
        "en": "axial_body_model='{modell}' requires SciPy.",
    },
    "bem_koerper": {
        "de": "BEM-Körper: Luftspalt > 2 mm und Länge > 5 mm nötig "
              "(getrennte, verrundete Konturen).",
        "en": "BEM body: air gap > 2 mm and length > 5 mm required "
              "(separate, rounded contours).",
    },
    "pfosten_ring": {
        "de": "Mittenterminierung: der Pfosten (r_i = {r_i:.2f} mm) lässt "
              "von der Backplate (a_bp = {a_bp:.2f} mm) keinen brauchbaren "
              "Ring übrig.",
        "en": "Center termination: the post (r_i = {r_i:.2f} mm) leaves "
              "no usable ring of the backplate (a_bp = {a_bp:.2f} mm).",
    },
    "loecher_flaeche": {
        "de": "Durchgangs- und Blindlöcher bedecken >= 90 % der Backplate "
              "— keine wirksame Elektrode mehr.",
        "en": "Through and blind holes cover >= 90 % of the backplate — "
              "no effective electrode left.",
    },
    "pullin": {
        "de": "Elektrostatischer Kollaps (Pull-in): die statische "
              "Anziehung der Backplate übersteigt die Rückstellkraft der "
              "Membran. Maximal stabile Polarisationsspannung für diese "
              "Konfiguration: ca. {u:.1f} V. Abhilfe: Spannung senken, "
              "Luftspalt vergrößern oder Membran steifer (höhere "
              "Resonanzfrequenz/Vorspannung). Hinweis: statisch trägt nur "
              "die Membran-Vorspannung — das Luftpolster entweicht durch "
              "die Löcher; gemessene Kapselresonanzen enthalten dagegen "
              "die Luftpolster-Steifigkeit und liegen deshalb unter der "
              "hier maßgeblichen Vorspannungs-Resonanz.",
        "en": "Electrostatic collapse (pull-in): the static attraction of "
              "the backplate exceeds the restoring force of the membrane. "
              "Maximum stable polarization voltage for this "
              "configuration: approx. {u:.1f} V. Remedy: lower the "
              "voltage, enlarge the air gap or stiffen the membrane "
              "(higher resonance frequency/tension). Note: statically only "
              "the membrane tension carries the load — the air cushion "
              "escapes through the holes; measured capsule resonances, by "
              "contrast, include the air-cushion stiffness and therefore "
              "lie below the tension resonance that matters here.",
    },
    "pullin_feder": {
        "de": "Elektrostatischer Kollaps (Feder-Erweichung).",
        "en": "Electrostatic collapse (spring softening).",
    },
    "lochanteil": {
        "de": "Lochflächenanteil q={q:.3f} der Bohrungen muss in (0, 1) "
              "liegen.",
        "en": "The hole area fraction q={q:.3f} of the bores must lie in "
              "(0, 1).",
    },
    "gehaeuse": {
        "de": "Gehäusedurchmesser muss mindestens so groß sein wie "
              "Membran- und Backplate-Durchmesser.",
        "en": "The body diameter must be at least as large as the "
              "membrane and backplate diameters.",
    },
    "sphaeroid_bauform": {
        "de": "axial_body_model='spheroid' gilt nur für die "
              "Doppelmembran-Bauform (axialer Front-Rück-Transfer). Für "
              "den Frontfaktor einer Ein-Membran-Kapsel 'bem' nehmen.",
        "en": "axial_body_model='spheroid' applies only to the "
              "dual-diaphragm design (axial front-to-rear transfer). For "
              "the front factor of a single-membrane capsule use 'bem'.",
    },
    "bem_laenge_fehlt": {
        "de": "axial_body_model='bem' braucht die axiale Körperlänge "
              "body_length (die Kugelrechnung kennt nur body_diameter).",
        "en": "axial_body_model='bem' needs the axial body length "
              "body_length (the sphere model only knows body_diameter).",
    },
    "koerperlaenge_doppel": {
        "de": "body_length gilt nicht für die Doppelmembran-Bauform — dort "
              "spannen die beiden Membranen die Stirnflächen auf, die "
              "axiale Länge ist d_ext.",
        "en": "body_length does not apply to the dual-diaphragm design — "
              "there the two membranes form the end faces, and the axial "
              "length is d_ext.",
    },
    "bem_kontur": {
        "de": "BEM-Kontur: die axiale Körperlänge muss >= 2 mm sein "
              "({l:.2f} mm).",
        "en": "BEM contour: the axial body length must be >= 2 mm "
              "({l:.2f} mm).",
    },
    "sphaeroid_halbachse": {
        "de": "axial_body_model='spheroid': die axiale Halbachse d_ext/2 = "
              "{d:.1f} mm muss kleiner als der Körperradius {r:.1f} mm "
              "sein (oblate Scheibe).",
        "en": "axial_body_model='spheroid': the axial semi-axis d_ext/2 = "
              "{d:.1f} mm must be smaller than the body radius {r:.1f} mm "
              "(oblate disc).",
    },
    "randschicht": {
        "de": "Biegesteife Folie: die Randschicht √(D/T) = {ell:.0f} µm "
              "nimmt mehr als ein Viertel der Membranbreite ein "
              "(T = {T:.4g} N/m) — das ist eine Platte, keine Membran, und "
              "dafür ist das Modell nicht gebaut.",
        "en": "Bending-stiff film: the boundary layer √(D/T) = {ell:.0f} µm "
              "takes up more than a quarter of the membrane width "
              "(T = {T:.4g} N/m) — that is a plate, not a membrane, and "
              "the model is not built for it.",
    },
    "ring_eigenwerte": {
        "de": "Mittenterminierung: Ring-Eigenwerte nicht gefunden.",
        "en": "Center termination: ring eigenvalues not found.",
    },
    "bem_unloesbar": {
        "de": "BEM: die Randintegralgleichung ist bei {f:.0f} Hz nicht "
              "lösbar ({n} Elemente, Kondition {kond:.2e}). Körpermaße "
              "prüfen.",
        "en": "BEM: the boundary integral equation cannot be solved at "
              "{f:.0f} Hz ({n} elements, condition number {kond:.2e}). "
              "Check the body dimensions.",
    },
    "gitter_grob": {
        "de": "3D-Gitter: zwischen den wirksamen Einspannungen liegt keine "
              "freie Membranzelle — das Gitter ist zu grob.",
        "en": "3D grid: there is no free membrane cell between the "
              "effective clamps — the grid is too coarse.",
    },
}


def _i1_i0(x):
    """I₁(x)/I₀(x): Kettenbruch rückwärts, ab x = 30 asymptotisch."""
    x = np.asarray(x, dtype=float)
    q = np.zeros_like(x)
    for n in range(60, 0, -1):
        q = 1.0 / (2.0 * n / np.maximum(x, 1e-300) + q)
    y = 1.0 / np.maximum(x, 30.0)
    asym = ((1 - 3 / 8 * y - 15 / 128 * y**2 - 105 / 1024 * y**3)
            / (1 + 1 / 8 * y + 9 / 128 * y**2 + 75 / 1024 * y**3))
    return np.where(x > 30.0, asym, q)


def _k1_k0(x):
    """K₁(x)/K₀(x) aus K_n = ∫exp(−x·cosh t)·cosh(n·t) dt (Trapezregel,
    hier exponentiell genau)."""
    x = np.asarray(x, dtype=float)[:, None]
    t = np.linspace(0.0, 1.0, 201)[None, :] * np.arccosh(1.0 + 40.0 / x)
    e = np.exp(-x * (np.cosh(t) - 1.0))
    e[:, 0] *= 0.5
    return np.sum(e * np.cosh(t), axis=1) / np.sum(e, axis=1)


def _lochfeld_loesen(g, d, N, kern=0.0):
    """Elektrisches Feld einer Lochmündung (Radius 1) gegenüber einer
    ebenen Membran im Abstand ``g`` (Gegenprobe 83): Membran auf 1,
    Platte, Lochwand und Boden in der Tiefe ``d`` auf 0.

    Zwei Modenreihen, am Lochradius über das Band 0 < z < g gekoppelt:
    außen φ = 1 − z/g + Σ b_n sin(nπz/g)·K₀, innen (Zylinder der Höhe
    H = g + d) φ = 1 − z/H + Σ a_k sin(kπz/H)·I₀. Die b_n folgen aus der
    Stetigkeit der Normalableitung (Galerkin, N Moden), die Kapazität aus
    der Feldenergie; sie nähert sich dem Grenzwert von oben.

    Rückgabe: (Z, κ). Z = C/ε0 über die beiden Plattenfelder 1/g (außen)
    und 1/H (innen) hinaus; κ = Feld am Boden, gemittelt über einen
    konzentrischen ``kern``, bezogen auf das Plattenfeld 1/H (1 ohne
    Kern).
    """
    H = g + d
    n = np.arange(1, N + 1)
    k = np.arange(1, int(np.ceil(6 * N * H / g)) + 1)
    al, be = n * np.pi / g, k * np.pi / H
    sg = np.sin(be * g)
    # ∫ sin(nπz/g)·sin(kπz/H) dz und ∫ (1 − z/g − [1 − z/H])·sin(kπz/H) dz
    nen = al[:, None] ** 2 - be[None, :] ** 2
    gleich = np.abs(nen) < 1e-9 * al[:, None] ** 2
    S = np.where(gleich, 0.5 * g, -((-1.0) ** n * al)[:, None] * sg
                 / np.where(gleich, 1.0, nen))
    p = -sg / (be**2 * g)
    Yi, Ya = be * _i1_i0(be), al * _k1_k0(al)
    M = (2.0 / H) * (S * Yi) @ S.T + np.diag(0.5 * g * Ya)
    b = np.linalg.solve(M, -(2.0 / H) * S @ (Yi * p))
    a = (2.0 / H) * (b @ S + p)
    Z = np.pi * (H * np.sum(a**2 * Yi) + g * np.sum(b**2 * Ya))
    if kern <= 0.0:
        return Z, 1.0
    # Mittel von I₀(βr)/I₀(β) über r < kern: (2/βkern)·I₁(β·kern)/I₀(β),
    # aus der Potenzreihe, für β > 60 asymptotisch (dort ~ e^(−β(1−kern)))
    x = be * kern
    m = 2.0 * np.arange(200)
    v = np.exp(x - be) * np.sqrt(be / x)
    klein = be < 60.0
    v[klein] = [np.exp(np.logaddexp.reduce(m * np.log(0.5 * y) - 2.0 * _LN_FAK)
                       - np.logaddexp.reduce(m * np.log(0.5 * z)
                                             - 2.0 * _LN_FAK))
                for y, z in zip(x[klein], be[klein])]
    return Z, float(1.0 - H * np.sum(a * be * (-1.0) ** k
                                     * (2.0 / x) * _i1_i0(x) * v))


# ln(m!) für die Potenzreihe von I₀
_LN_FAK = np.concatenate([[0.0], np.cumsum(np.log(np.arange(1, 200)))])


class _Lochfeld:
    """Kapazität einer Lochmündung über dem Spalt g, samt Streufeld an
    der Lochkante (Gegenprobe 83).

    ``werte(g)`` gibt T, −T′ und T″/2: T(g)·ε0 ist die Kapazität, die das
    Loch gegenüber der Platte OHNE seine Fläche beiträgt (T in m). Eine
    Durchgangsbohrung trägt ohne Streufeld nichts, eine Sackbohrung das
    Plattenfeld π·a²/(g + d), eine Senkung mit Kern das ihres Rings.

    Das Streufeld hängt nur von a/g, d/a und kern/a ab. T/(2πa) ist über
    x = ln(a/g) glatt (für enge Spalte wird es die Gerade 2x/π + const:
    der Schlitz von Carter) und liegt als Tschebyschow-Reihe vor, je
    Formverhältnis einmal gerechnet; außerhalb setzt sie sich linear
    fort. Tiefer als drei Lochradien ist die Bohrung feldfrei.
    """
    _X = (np.log(0.05), np.log(60.0))
    _GRAD = 22
    _TIEF = 3.0
    _speicher = {}

    def __init__(self, a, d=None, kern=0.0, streufeld=True):
        self.a, self.d, self.kern = float(a), d, float(kern)
        self.tief = d is None or d >= self._TIEF * a
        self.reihe = None
        if streufeld:
            schluessel = ((self._TIEF, 0.0) if self.tief
                          else (round(d / a, 12), round(kern / a, 12)))
            if schluessel not in self._speicher:
                self._speicher[schluessel] = self._reihe_bauen(*schluessel)
            self.reihe = self._speicher[schluessel]

    @classmethod
    def _reihe_bauen(cls, d, kern):
        """Tschebyschow-Reihen von T/(2πa) und zwei Ableitungen nach x
        (mit a = 1)."""
        lo, hi = cls._X
        t = np.cos(np.pi * (np.arange(cls._GRAD + 1) + 0.5)
                   / (cls._GRAD + 1))
        tief = d >= cls._TIEF
        y = np.empty(t.size)
        for i, x in enumerate(0.5 * (lo + hi) + 0.5 * (hi - lo) * t):
            g = np.exp(-x)
            # Kantensingularität r^(2/3): Fehler der Energie ~ N^(−4/3)
            (z1, _), (z2, kap) = (_lochfeld_loesen(g, d, N, kern)
                                  for N in (10, 20))
            f = 2.0 ** (4.0 / 3.0)
            z = (f * z2 - z1) / (f - 1.0)
            if tief:
                z += np.pi / (g + d)        # ganze Kapazität, s. T
            elif kern > 0.0:
                # Kern im Boden: er nimmt dem Boden das Feld über seiner
                # Fläche und trägt dafür selbst wie eine tiefe Bohrung am
                # Spalt g + d; beides mit dem Quadrat des örtlichen
                # Bodenfelds (Störung erster Ordnung)
                q = np.log(kern / (g + d))
                tk = 2.0 * np.pi * kern * cls._auswerten(
                    _Lochfeld(1.0).reihe, q)[0]
                z += (kap**2 * (tk - np.pi * kern**2 / (g + d))
                      + np.pi * kern**2 / (g + d))
            y[i] = z / (2.0 * np.pi)
        # Gerundet weit unter der Genauigkeit der Reihe (~1e-5): sonst
        # verstärkt die zweite Ableitung die Rundung verschiedener NumPy-
        # Versionen, und dieselbe Kapsel fiele je Rechner anders aus
        c = np.round(np.polynomial.chebyshev.chebfit(t, y, cls._GRAD), 10)
        s = 2.0 / (hi - lo)
        return (c, s * np.polynomial.chebyshev.chebder(c),
                s**2 * np.polynomial.chebyshev.chebder(c, 2))

    @classmethod
    def _auswerten(cls, reihe, x):
        lo, hi = cls._X
        x = np.asarray(x, dtype=float)
        xi = np.clip(x, lo, hi)
        t = (2.0 * xi - lo - hi) / (hi - lo)
        z, z1, z2 = (np.polynomial.chebyshev.chebval(t, c) for c in reihe)
        return z + z1 * (x - xi), z1, np.where(x == xi, z2, 0.0)

    def werte(self, g):
        g = np.asarray(g, dtype=float)
        T, F, K = np.zeros_like(g), np.zeros_like(g), np.zeros_like(g)
        if self.d is not None and (self.reihe is None or not self.tief):
            # Plattenfeld bis zum Boden (Ring um den Kern)
            A, H = np.pi * (self.a**2 - self.kern**2), g + self.d
            T, F, K = A / H, A / H**2, A / H**3
        if self.reihe is not None:
            z, z1, z2 = self._auswerten(self.reihe, np.log(self.a / g))
            u = 2.0 * np.pi * self.a
            T = T + u * z
            F = F + u * z1 / g
            K = K + 0.5 * u * (z2 + z1) / g**2
        return T, F, K


class ParameterFehler(ValueError):
    """Ungültige Kapselparameter (beim Bau oder in einer Rechnung).

    Ein ValueError mit der deutschen Meldung (``str(exc)``) wie bisher; dazu
    ``schluessel`` und ``werte``, mit denen :meth:`text` dieselbe Meldung
    in einer anderen Sprache bildet (Tabelle ``_MELDUNGEN``). Ein Wert, der
    selbst übersetzt werden muss (etwa die Lochart), wird als
    ``{"de": ..., "en": ...}`` übergeben.
    """

    def __init__(self, schluessel, **werte):
        self.schluessel = schluessel
        self.werte = werte
        super().__init__(self.text("de"))

    def text(self, sprache="de"):
        tab = _MELDUNGEN[self.schluessel]
        sprache = sprache if sprache in tab else "de"
        werte = {k: (v.get(sprache, v["de"]) if isinstance(v, dict) else v)
                 for k, v in self.werte.items()}
        return tab[sprache].format(**werte)


# ===========================================================================
# Rationale Interpolation der 3D-Ausgaben über der Frequenz (Gegenprobe 82)
# ===========================================================================
_AUSGABEN_3D = ("output", "volume", "membrane", "knoten", "recip")


def _ausgaben_3d(eintrag):
    """Eintrag des 3D-Lösungsspeichers als Vektor (Reihenfolge
    _AUSGABEN_3D, fehlende ausgelassen)."""
    return np.array([x for k in _AUSGABEN_3D if eintrag[k] is not None
                     for x in eintrag[k]], dtype=complex)


def _eintrag_3d(vektor, muster):
    """Umkehrung von _ausgaben_3d, mit der Gliederung von ``muster``."""
    aus, i = {}, 0
    for k in _AUSGABEN_3D:
        if muster[k] is None:
            aus[k] = None
            continue
        m = len(muster[k])
        aus[k] = tuple(complex(x) for x in vektor[i:i + m])
        i += m
    return aus


def _verluste_3d(eintrag):
    """Verluste (vorn, Folie, hinten) eines Speichereintrags für das
    Eigenrauschen (Gegenprobe 86) oder None (Eintrag ohne sie)."""
    v = eintrag.get("verlust")
    return None if v is None else np.real(np.array(v))


def _formen_3d(eintrag):
    """Antworten auf die Druckformen φ_1, φ_2, … je Membran eines Speicher-
    eintrags (Gegenprobe 88) oder None (Eintrag ohne sie). LEER ist nicht
    None: vor einer Frontplatte (zwei Backplates) zählt nur das Flächen-
    mittel, es gibt keine Druckformen, und der Eintrag ist vollständig."""
    v = eintrag.get("formen")
    return None if v is None else np.array(v, dtype=complex)


def _auslenkung_3d(eintrag):
    """Membranauslenkung eines Speichereintrags (Gegenprobe 89) oder None
    (Eintrag ohne sie): (Flächenmittel je Membran und Lösungsspalte je
    Pascal, Form (Membranen, Spalten), Reihenfolge von _schall_vorn_3d;
    größter Betrag je Membran bei Freifeldschall von vorn, NaN an einer
    interpolierten Frequenz)."""
    v, g = eintrag.get("mittel"), eintrag.get("groesster")
    if v is None or g is None:
        return None
    g = np.real(np.array(g, dtype=complex))
    return np.array(v, dtype=complex).reshape(g.size, -1), g


def _doppelte_3d(X):
    """Paare (Spalte, frühere gleiche Spalte) der Ausgabenmatrix X."""
    paare = []
    for q in range(X.shape[1]):
        for v in range(q):
            if np.array_equal(X[:, q], X[:, v]):
                paare.append((q, v))
                break
    return paare


def _spalten_3d(X):
    """Spalten von X, die anzupassen sind: ohne Nullspalten (geschlossene
    Rückseite: X_r = 0) und ohne Doppelte. None, wenn eine Spalte nur
    stellenweise null ist (keine relative Anpassung möglich)."""
    null = X == 0.0
    if np.any(null.any(axis=0) != null.all(axis=0)):
        return None
    doppelt = {q for q, _ in _doppelte_3d(X)}
    return [q for q in range(X.shape[1])
            if q not in doppelt and not null[0, q]]


def _speicher_zurueckgeben():
    """Freigegebenen, aber von der Speicherverwaltung behaltenen Speicher
    an das System zurückgeben (glibc; anderswo ohne Wirkung). Vor der
    LU-Zerlegung blieben sonst je nach Kapsel bis ~80 MB vom Aufbau der
    Matrix und von METIS stehen (Gegenprobe 80)."""
    try:
        import ctypes
        ctypes.CDLL(None).malloc_trim(0)
    except Exception:            # keine glibc
        pass


def _aaa_anpassen(z, F, m_max=None, tol=1e-12, norm=None):
    """Mengenwertige AAA-Anpassung: rationale Funktionen mit GEMEINSAMEN
    Stützstellen und Gewichten an F (M × p) auf z (Nakatsukasa, Sète,
    Trefethen 2018; mehrere Funktionen: Lietaert u. a. 2022).

    Je Schritt wird die Stelle mit der größten relativen Abweichung zur
    Stützstelle; die Gewichte folgen aus dem kleinsten Singulärvektor der
    relativ gewichteten Loewner-Matrix aller Funktionen. Höchstens
    ``m_max`` Stützstellen (Vorgabe: so viele, wie die übrigen Stellen
    bestimmen). ``norm``: Bezug der Abweichung je Stelle (M Werte) statt
    des Betrags jeder einzelnen Funktion; die Loewner-Matrix entsteht dann
    aus höchstens M orthogonalen Kombinationen der Funktionen (dieselben
    Singulärwerte und rechten Singulärvektoren, viel weniger Zeilen). Rückgabe (z_j, F_j, w_j)."""
    M, p = F.shape
    if norm is None:
        Fs = F / np.max(np.abs(F), axis=0)
        betrag = np.abs(Fs)
    else:
        Fs, betrag = F, np.asarray(norm)[:, None]
    Fl = Fs
    if norm is not None and p > M:
        Fl = np.linalg.qr(Fs.T, mode="r").T         # Fs = Fl·Qᵀ
    grenze = max(1, (M * p) // (p + 1))
    grenze = grenze if m_max is None else max(1, min(grenze, m_max))
    frei = np.ones(M, dtype=bool)
    stuetz = []
    R = np.tile(Fs.mean(axis=0), (M, 1))
    w = np.ones(1, dtype=complex)
    while True:
        abw = np.max(np.abs(Fs - R) / betrag, axis=1)
        abw[~frei] = -1.0
        j = int(np.argmax(abw))
        if stuetz and (abw[j] < tol or len(stuetz) >= grenze):
            break
        stuetz.append(j)
        frei[j] = False
        C = 1.0 / (z[frei][:, None] - z[stuetz][None, :])
        L = ((Fl[frei][:, None, :] - Fl[stuetz][None, :, :])
             * C[:, :, None] / betrag[frei][:, None, :])
        L = L.transpose(0, 2, 1).reshape(-1, len(stuetz))
        # kleinster Singulärvektor über R der QR-Zerlegung (L ist hoch
        # und schmal)
        if L.shape[0] > L.shape[1]:
            L = np.linalg.qr(L, mode="r")
        w = np.linalg.svd(L)[2][-1].conj()
        R = Fs.copy()
        R[frei] = (C @ (w[:, None] * Fs[stuetz])) / (C @ w)[:, None]
    return z[stuetz], F[stuetz], w


def _aaa_auswerten(anpassung, z):
    """Anpassung aus _aaa_anpassen an den Stellen z (baryzentrisch)."""
    zs, Fs, w = anpassung
    d = z[:, None] - zs[None, :]
    treffer = d == 0.0
    C = 1.0 / np.where(treffer, 1.0, d)
    aus = (C @ (w[:, None] * Fs)) / (C @ w)[:, None]
    for i, j in zip(*np.nonzero(treffer)):
        aus[i] = Fs[j]
    return aus


def _aaa_pole(anpassung):
    """Pole der Anpassung aus _aaa_anpassen (verallgemeinertes
    Eigenwertproblem der baryzentrischen Form)."""
    from scipy.linalg import eigvals
    zs, _, w = anpassung
    m = len(zs)
    E = np.zeros((m + 1, m + 1), dtype=complex)
    E[0, 1:], E[1:, 0] = w, 1.0
    E[1:, 1:] = np.diag(zs)
    B = np.eye(m + 1)
    B[0, 0] = 0.0
    with np.errstate(all="ignore"):
        pole = eigvals(E, B)
    return pole[np.isfinite(pole)]


# Die Anpassung an 3D-Lösungen endet drei Größenordnungen unter der
# Fehlergrenze der Interpolation. Genauer angepasst folgt sie der Rundung
# der Feldlösungen (~1e-8) und bekommt Pol-Nullstellen-Paare zwischen den
# Stützstellen: an der Voreinstellung sprang der gemessene Fehler mit
# 1e-12 noch bei 156 gerechneten Frequenzen auf 1e-2 zurück, mit 1e-6
# genügen je nach Startfrequenz 72 bis 97 (Gegenprobe 87).
_AAA_TOL_3D = 1e-6


def _aaa_zwei_grade(z, idx, F):
    """Anpassung an F auf z[idx], ausgewertet auf ganz z, und je Stelle
    die relative Abweichung zu einer Anpassung mit zwei Stützstellen
    weniger als Fehlerschätzung (0 an den gerechneten Stellen)."""
    voll = _aaa_anpassen(z[idx], F, tol=_AAA_TOL_3D)
    klein = _aaa_anpassen(z[idx], F, m_max=max(1, len(voll[0]) - 2),
                          tol=_AAA_TOL_3D)
    R = _aaa_auswerten(voll, z)
    with np.errstate(divide="ignore", invalid="ignore"):
        e = np.max(np.abs(R - _aaa_auswerten(klein, z)) / np.abs(R), axis=1)
    e = np.where(np.isfinite(e), e, np.inf)
    e[idx] = 0.0
    return R, e


def _aaa_mit_leitspalten(z, idx, X, V):
    """Weitere Ausgaben V auf z[idx] zusammen mit den Übertragungen X
    angepasst (gleiche Resonanzen): (Werte, Werte mit zwei Stützstellen
    weniger) von V auf ganz z."""
    F = np.concatenate([X, V], axis=1)
    voll = _aaa_anpassen(z[idx], F, tol=_AAA_TOL_3D)
    klein = _aaa_anpassen(z[idx], F, m_max=max(1, len(voll[0]) - 2),
                          tol=_AAA_TOL_3D)
    return tuple(_aaa_auswerten(q, z)[:, X.shape[1]:] for q in (voll, klein))


class MicrophoneCapsule:
    """Lumped-Element-Modell einer Kondensatormikrofonkapsel.

    Die Klasse nimmt alle physikalischen Parameter der Kapsel auf und
    stellt Methoden für Frequenzgang (:meth:`frequency_response`) und
    Richtdiagramm (:meth:`directivity`) bereit. Beide geben reine
    NumPy-Arrays zurück, damit eine spätere GUI sie direkt plotten kann.

    Parameter
    ---------
    Membran
        membrane_material : str oder dict
            Materialname aus :attr:`MATERIALS` (z. B. ``"PET"``, ``"nickel"``)
            oder eigenes dict ``{"rho": ..., "E": ..., "nu": ...}``, wahl-
            weise mit dem Verlustfaktor ``"eta"`` des Werkstoffs (sonst
            :attr:`_ETA_DEFAULT`, s. Folienverlust, Gegenprobe 61).
        membrane_resonance_hz : float oder None
            Resonanzfrequenz der Membran [Hz]. Ist sie angegeben, wird die
            akustische Nachgiebigkeit der Membran so gewählt, dass genau
            diese Resonanz entsteht (die Vorspannung dient dann als
            Konsistenz-Check, s. :meth:`summary`). Bei ``None`` wird die
            Resonanz aus Vorspannung + Biegesteifigkeit berechnet.
        membrane_diameter : float   — Membrandurchmesser [m]
        membrane_thickness : float  — Membrandicke [m]
        membrane_tension : float    — mechanische Vorspannung [N/m]
        center_post_diameter : float
            Durchmesser der MITTENTERMINIERUNG [m]; 0 (Voreinstellung) =
            klassische randgespannte Kreismembran. Ein Kontaktstift oder
            Mittenbolzen legt die Membranmitte fest — sie ist dann keine
            Kreis-, sondern eine RINGMEMBRAN, und das ist kein kleiner
            Korrekturterm. Die statische Lösung von T∇²w = −p enthält bei
            zwei Rändern einen Logarithmus:

                C_T(Ring)/C_T(Kreis) = 1 − ρ⁴ + (1−ρ²)²/ln ρ,  ρ = r_i/a,

            und ein Logarithmus verschwindet nicht wie ρ². Schon ρ = 0.01
            — ein 0.26-mm-Stift auf einer 26-mm-Membran — nimmt 22 % der
            Nachgiebigkeit weg, hebt den Grundmoden-Eigenwert von 2.4048
            auf 2.8009 (bei fester Vorspannung also die Resonanz um 16 %)
            und die Pull-in-Spannung um 18 %. Betroffen sind:
            Nachgiebigkeit, Massenfaktor, wirksame Fläche, Eigenwerte und
            Modenformen (Ringmoden statt J0), Elektrostatik (Arbeitspunkt,
            Feder-Erweichung, Pull-in, C0), Spaltfilm-Profil und die
            Aperturmittelung der Beugung. Anker: J. E. Warren, JASA 58(3),
            733–740 (1975) gibt den kritischen Antriebsparameter für
            Kreis- (0.789) und Ringmembran (1.548 bei ρ = 0.1);
            Gegenprobe 45 prüft beides. Der 3D-Feldlöser führt die
            Ringmembran ebenfalls: sein Gitter beginnt am Pfostenrand,
            und die innerste Fläche — ohne Pfosten mit Radius 0, also
            stillschweigend die Achsenbedingung — wird zur eingespannten
            Wand (Gegenprobe 47). GRENZE: der Ringfaktor gilt für den
            VORSPANNUNGSANTEIL — eine biegesteife Platte wird abgewiesen.

    Backplate-System
        air_gap : float             — Luftspalt Membran/Backplate [m]
        backplate_diameter : float  — Backplate-Durchmesser [m]
        backplate_thickness : float — Backplate-Dicke [m]
        bias_voltage : float
            Polarisationsspannung [V] JE SPALT, nicht als Gesamtversorgung.
            Bei ``"dual"`` liegt sie damit an BEIDEN Spalten voll an (die
            Backplates auf ±U gegen die Membran, Gesamtversorgung also 2·U)
            — das ist die Gegentakt-Verschaltung, die den Sinn der Bauform
            ausmacht: der Wandlerkoeffizient verdoppelt sich. Der Preis ist,
            dass sich auch die Feder-Erweichung beider Spalte ADDIERT. Die
            Pull-in-Spannung steigt trotzdem, aber nur um den Faktor 1.3464
            (Gegenprobe 39): der Gewinn kommt allein daraus, dass sich die
            statischen Kräfte aufheben und die Membran im Ruhepunkt bleibt,
            statt wie bei ``"single"`` bis auf 0.44·h zu kriechen, wo der
            verkleinerte Spalt die Erweichung hochtreibt. Wer stattdessen
            EINE Versorgung symmetrisch auf beide Spalte teilen will (U/2
            je Spalt), setzt ``bias_voltage`` auf die Hälfte: die
            Empfindlichkeit fällt dann auf den Wert der Einzel-Backplate
            zurück, die Pull-in-Spannung liegt doppelt so hoch.
        architecture : str
            ``"single"``          — eine Backplate hinter der Membran;
            ``"dual"``            — symmetrische Backplates vor UND hinter
                                    der Membran (Gegentakt-Wandlung);
            ``"dual_diaphragm"``  — K67-Bauform: ZWEI Membranen außen,
                                    zwei innenliegende Backplates, nur
                                    durch ``center_gap`` getrennt. Die
                                    hintere Membran ist passiv (Nieren-
                                    modus) und bildet zusammen mit den
                                    Spalt-/Lochwiderständen das Phasen-
                                    schiebernetzwerk; Laufzeitglied und
                                    Hohlraum werden ignoriert.
        center_gap : float
            Nur ``"dual_diaphragm"``: Luftspalt zwischen den beiden
            Backplate-Hälften (Spacer) [m].
        n_through_holes, through_hole_diameter
            Anzahl/Durchmesser der Durchgangslöcher in der Backplate.
            Die Durchgangslöcher sind der einzige Weg von der Membran-
            rückseite in die dahinterliegende Struktur: ``0`` verschließt
            die Backplate — die Kapsel ist dann hermetisch dicht
            (Druckempfänger), egal was dahinter montiert ist.
        n_blind_holes, blind_hole_diameter, blind_hole_depth
            Anzahl/Durchmesser/Tiefe der Blindlöcher (Sacklöcher) auf der
            Membranseite der Backplate. ``blind_hole_depth=None`` ->
            halbe Backplate-Dicke.
        through_hole_rings, blind_hole_rings
            Optional: Verteilung der Löcher eines Typs auf MEHRERE
            Lochkreise als Liste ``[(anzahl, lochkreis_durchmesser_m),
            ...]``; Lochkreis ``None`` -> dieser Anteil ist gleichmäßig
            über die Elektrode verteilt. Wenn gesetzt, ersetzen sie
            ``n_*_holes`` und ``*_pcd`` (Gesamtzahl = Summe der
            Anzahlen). Der Lochdurchmesser gilt weiterhin je Lochtyp.
            Die radiale Sitzverteilung wirkt im 2D-Feldmodell und (über
            die Porositätsprofile) in der Elektrostatik. Ein dritter Wert
            ``(anzahl, lochkreis_durchmesser_m, winkel_grad)`` legt den
            Winkel des ersten Lochs fest (die übrigen gleich verteilt);
            ohne ihn gilt die Lagekonvention (s. _hole_positions). So
            lassen sich reale Bohrbilder exakt eingeben (Gegenprobe 73).
            Bei Stufenbohrung sind Sacklochzeilen MIT Winkel rein blinde
            Senkungen; die Zählweise unten gilt für die Zeilen ohne.
        through_holes_stepped : bool
            ``True``: STUFENBOHRUNG wie bei K67/K87 — jedes Durchgangs-
            loch sitzt konzentrisch am GRUND einer Senkung mit Sackloch-
            Geometrie (Durchmesser ``blind_hole_diameter``, Tiefe
            ``blind_hole_depth``); nur die Restdicke
            ``backplate_thickness − blind_hole_depth`` ist mit
            ``through_hole_diameter`` eng durchbohrt. Zählweise (an der
            realen Kapsel orientiert): ``n_blind_holes`` = GESAMTZAHL der
            Senkungen, ``n_through_holes`` davon sind zusätzlich
            durchgebohrt (K67: 120 Senkungen, 60 durchgebohrt). Die
            Senkungen zählen als Sackvolumen, in der Elektrostatik als
            Stirnöffnung (feldfreier Kern + Blindloch-Ring) und im
            Spaltfilm als je EINE weite Senke. Erfordert Sackloch-Ø >
            Durchgangsloch-Ø und n_through_holes ≤ n_blind_holes.

    Klemmringe (nur Doppelmembran-Bauform)
        clamp_ring_thickness, clamp_ring_width : float
            Vor jeder Membran montierter Klemmring [m] (Dicke = axiale
            Auftragung, Breite = radiale Ausdehnung). Bei K67/K87 sitzen
            solche Ringe vor beiden Membranen; sie versenken die Membranen
            um ihre Dicke und verlängern damit die EHRLICHE geometrische
            Front-Rück-Distanz: ``d_ext += 2 · Dicke``. Die Breite
            vergrößert nur den Außenradius (Geometrieangabe, kein eigener
            d_ext-Beitrag). Die Nierennull entsteht, wenn die interne
            akustische Laufzeit des Phasenschieber-Netzwerks (Bohrungen,
            Spaltfilme, Spacer) diese externe Laufzeit d_ext/c trifft.
            ``0`` = keine Ringe. Wirkt nur bei ``dual_diaphragm``.
        clearance_ring_diameter, clearance_ring_width, clearance_ring_depth : float
            Ringförmiger FREISTICH in den Elektroden-Stirnflächen (je
            Seite) [m]: mittlerer Ring-Ø (Position), radiale Breite,
            axialer Abtrag. Breite Ringe (≥ 1 Feldgitterzelle) werden als
            lokale Spaltvertiefung ``h -> h + Tiefe`` aufgelöst und
            ENTLASTEN die Mündungs-Engstellen dort sitzender Bohrungen —
            bei wenigen engen Durchgangslöchern (Braunmühl-Weber-Platten
            wie der Debenham) ist genau diese Engstelle der begrenzende
            Widerstand des Nieren-Phasenschiebers, und der Freistich
            vertieft die 180°-Auslöschung dramatisch. Schmalere Ringe
            wirken als konzentrierter Schlitz-Stub (R–C) an ihrer Zelle.
            ``0`` = kein Ring. Wirkt nur im 2D-Feldmodell.
        ring_vent_width, ring_vent_length : float
            DURCHGEHENDER RANDSPALT um die Backplate (B&K-Bauform):
            ringförmiger Kanal der radialen Breite ``ring_vent_width``
            [m] am Plattenumfang, der den Luftspalt am Rand mit der
            Rückseite verbindet (axiale Kanallänge ``ring_vent_length``;
            ``None`` = Backplate-Dicke). Der Filmrand ist damit nicht
            mehr dicht: die Randströmung läuft durch eine thermoviskose
            SCHLITZLEITUNG (LRF, exakte Grenzfälle R = 12μL/(b·w³) und
            M = (6/5)·ρ0·L/(b·w) mit b = 2π·a_bp) zum selben
            rückwärtigen Port wie die Durchgangslöcher. ``0`` = kein
            Randspalt (Filmrand dicht, Bestand). Gatter: nur
            ``single``/``dual`` (bei ``dual_diaphragm`` versiegeln
            Spacer/Klemmringe den Rand); nicht kombinierbar mit
            Spacer/Rückplatte (K103); im 1D-Pfad nur OHNE
            Durchgangslöcher (Löcher UND Randspalt brauchen die
            Stromaufteilung eines Feldmodells). Im 3D-Löser hängt der
            Ringkanal über den Randflächen-Leitwert an der äußersten
            Filmzellreihe (s. Gegenprobe 29).

    Akustische Netzwerke & Rückseite
        rear_network_enabled : bool
            ``True``: hinter der Backplate sitzt die rückwärtige Baugruppe
            (Gewebe -> Laufzeitglied -> Hohlraum -> Einlasslöcher).
            ``False``: keine Baugruppe — die Durchgangslöcher der Backplate
            münden (durch das rückwärtige Gewebe) DIREKT ins rückwärtige
            Schallfeld; die Kapsel wird zum einfachen Gradientenempfänger
            mit der äußeren Wegdifferenz Spalt + Backplate-Dicke.
        rear_spacer_height : float
            Höhe des Distanzrings (Spacer) DIREKT hinter der Backplate [m]:
            eine dünne laterale Luftschicht zwischen Backplate und
            Rückplatte, wie bei K103-artigen Bauformen (TLM 103 — K87-
            Front, Rückseite durch Platte statt Rückmembran abgeschlossen).
            ``0`` = kein Spacer. Bei ``"dual_diaphragm"`` ignoriert.
        rear_plate_thickness, n_rear_plate_holes, rear_plate_hole_diameter
            Massive Rückplatte hinter dem Spacer: Dicke [m] (``0`` = keine
            Rückplatte), Anzahl und Durchmesser ihrer Durchgangslöcher.
            Ohne Löcher verschließt die Platte die Rückseite (die Kapsel
            wird zum Druckempfänger). Ist hinter der Platte nichts mehr
            konfiguriert (Laufzeitglied 0, Hohlraum 0, keine Einlass-
            löcher), münden die Plattenlöcher DIREKT ins rückwärtige
            Schallfeld — der Normalfall der K103-Bauform.
        delay_length : float
            Länge des akustischen Laufzeitglieds hinter der Membran [m].
            Modelliert als (schwach verlustbehaftete) akustische Leitung;
            Laufzeit tau = L / c.
        cavity_length, cavity_wall_thickness
            Zylindrischer Hohlraum hinter dem Laufzeitglied (zur Backplate
            offen, nach hinten geschlossen). Innendurchmesser = Backplate-
            Durchmesser (Annahme). Die Wandstärke bestimmt die Länge der
            Einlasslöcher.
        cavity_hole_position : str
            ``"circumference"`` — Löcher radial in der Zylinderwand,
            ``"end"``           — Löcher axial in der hinteren Stirnfläche.
        n_cavity_holes : int
            Anzahl der Hohlraumlöcher. ``0`` -> Rückseite geschlossen,
            die Kapsel wird zum reinen Druckempfänger (Kugelcharakteristik).
        cavity_hole_diameter : float
        cavity_hole_axial_position : float
            Axialer Abstand der Umfangslöcher vom Hohlraumeingang [m]
            (nur für ``"circumference"`` relevant; Löcher gleichmäßig am
            Umfang verteilt).
        fabric_front_rayl : float
            Strömungswiderstand des Gewebes VOR der Membran [Pa*s/m] (Rayl).
        fabric_rear_rayl : float
            Strömungswiderstand des Gewebes HINTER der Backplate [Pa*s/m].

    Gehäuse & Beugung (Druckstau)
        body_diameter : float oder None
            Durchmesser des kugelförmigen Ersatz-Gehäuses für die Beugungs-
            rechnung [m]. ``None`` -> 1.2 * max(Membran-, Backplate-Ø).
        body_length : float oder None
            AXIALE Länge des Kapselkörpers [m]. Wird NUR von
            ``axial_body_model='bem'`` gebraucht: dort ist der Körper ein
            verrundeter Zylinder ``body_diameter × body_length``, und die
            Membran liegt auf seiner FLACHEN Stirnfläche. Die Kugel-
            rechnung braucht sie nicht (eine Kugel hat nur einen
            Durchmesser), deshalb ``None`` als Voreinstellung. Für die
            Doppelmembran-Bauform wird stattdessen ``d_ext`` benutzt (die
            beiden Membranen sitzen auf den beiden Stirnflächen).
        bem_interpolation : bool
            Nur mit ``axial_body_model='bem'``. ``True``: werden viele
            Frequenzen gebraucht, rechnet das Randelementverfahren nur
            einige und interpoliert den Rest (s.
            :meth:`_bem_interpolation`, Gegenprobe 84). ``False``
            (Standard): jede Frequenz einzeln.
        include_diffraction : bool
            ``True`` (Standard): Druckstau/Abschattung am Kapselkörper wird
            über die exakte Streuung der ebenen Welle an einer starren
            Kugel berechnet (s. :meth:`_diffraction_factors`) — dadurch
            richtet auch ein reiner Druckempfänger zu hohen Frequenzen hin
            und die Freifeldempfindlichkeit steigt frontal um bis zu +6 dB.
            ``False``: einfache ebene-Welle-Phasen (nur zu Vergleichs-
            zwecken; ohne SciPy automatisch dieser Fallback).
        pressure_radiation_load : bool
            Strahlungslast der Membran im DRUCKFREQUENZGANG. Ohne Beugung
            und bei dichter Rückseite rechnet die Kapsel den Druckgang:
            gleichförmiger Druck AN der Membran (bzw. außen am Gewebe),
            wie COMSOL-FEM, Kuppler und Aktuator. Dort gibt es keine
            Abstrahlung ins freie Feld; ``False`` (Standard) lässt die
            Strahlungsimpedanz deshalb weg. ``True`` legt sie wie bis
            Gegenprobe 64 dazu (Kolben in unendlicher Schallwand). Mit
            Beugung, bei offener Rückseite und bei der Doppelmembran-
            Bauform liegt sie immer an (Gegenprobe 65).

    Spaltfilm-Modell
        squeeze_model : str
            ``"1d"`` (Standard): der Luftspalt wird als ein einziges
            Lumped-Element modelliert (Škvor-Widerstand + Nachgiebigkeit
            + Lochimpedanz in einer festen Topologie). Schnell, für dichte
            gleichmäßige Lochmuster ausreichend.
            ``"2d"``: das Druckfeld im Spalt wird als modifizierte
            REYNOLDS-GLEICHUNG (Homentcovschi & Miles, JASA 2004; Bao)
            axialsymmetrisch als Feldgleichung gelöst — s.
            :meth:`_gap_field_2port`. Trennt korrekt den Nachgiebigkeits-
            Rückweg (Spaltvolumen + Blindlöcher, lokal) vom Rückkopplungs-
            weg (nur durch die Durchgangslöcher) und erfasst den radialen
            Druckaufbau. Wichtig bei WENIGEN, engen Durchgangslöchern
            (z. B. Braunmühl-Weber-Platten), wo das 1D-Modell die interne
            Übertragung überschätzt. Braucht SciPy (sonst Fallback 1D).
            ``"3d"``: volles (r, phi)-Sandwich mit DISKRETEN Löchern und
            Membranen als FD-Feldern — s. :meth:`_build_3d_geometry` /
            :meth:`_solve_3d`. Löst die azimutale Zuströmung zu den
            einzelnen Bohrungen und die dadurch teilentkoppelten Sack-
            löcher auf (bedämpft die interne Helmholtz-Resonanz
            realistisch). Alle Architekturen mit Durchgangslöchern oder
            Randspalt; Stufenbohrung bei ``dual_diaphragm`` nur mit
            ``center_gap > 0`` (K67-Typ). DEUTLICH langsamer (LU-
            Faktorisierung je Frequenzpunkt).
        grid_3d : str
            Auflösung des 3D-Gitters (nur ``squeeze_model="3d"``):
            ``"coarse"`` (Standard) oder ``"fine"`` — s.
            :meth:`_grid_3d_size`.
    """

    # Membranmaterialien: Dichte rho [kg/m^3], E-Modul E [Pa],
    # Poissonzahl nu [-] (für die Biegesteifigkeit), Verlustfaktor eta [-]
    # des Werkstoffs (komplexer E-Modul E·(1 + j·eta), Folienverlust,
    # Gegenprobe 61). eta sind Größenordnungen bei Raumtemperatur und
    # kleiner Amplitude: PET glasig zwischen β-Relaxation und Glas-
    # übergang 0,01…0,06; Metalle 1e-4…1e-3 (Blanter et al., Internal
    # Friction in Metallic Materials, Springer 2007; Nickel überwiegend
    # magnetomechanisch). Durch die Vorspannung verdünnt wirken davon nur
    # 0,1…0,7 % (s. _folienverlust); der Frequenzgang hängt deshalb nicht
    # an der genauen Zahl (Gegenprobe 61: ×10 ändert < 0,01 dB).
    MATERIALS = {
        "pet":       {"rho": 1390.0, "E": 4.9e9,   "nu": 0.37,
                      "eta": 0.02},                          # PET/Mylar
        "mylar":     {"rho": 1390.0, "E": 4.9e9,   "nu": 0.37, "eta": 0.02},
        "nickel":    {"rho": 8908.0, "E": 200.0e9, "nu": 0.31, "eta": 1e-3},
        "titan":     {"rho": 4506.0, "E": 116.0e9, "nu": 0.32, "eta": 1e-3},
        "aluminium": {"rho": 2700.0, "E": 70.0e9,  "nu": 0.35, "eta": 1e-4},
        "gold":      {"rho": 19320.0, "E": 79.0e9, "nu": 0.42, "eta": 1e-3},
    }

    # FOLIENVERLUST (Gegenprobe 61): Verlustfaktor eines eigenen
    # Materials ohne Angabe — der Polymerwert, also eher zu hoch.
    # Bis Gegenprobe 60 stand hier eine Materialgüte Q = 100 als
    # „numerischer Boden", in 2D und 3D verschieden umgesetzt.
    _ETA_DEFAULT = 0.02

    # 3D-Löser: Kurzschlussleitwert der Lochmündungen relativ zum größten
    # Film-Flächenleitwert (Äquipotential-Mündung, s. _build_3d_geometry).
    # Numerischer Parameter, kein physikalischer: das Ergebnis muss davon
    # unabhängig sein (Gegenprobe 48 prüft 10³ gegen 10⁵).
    _EQUI_SHORT = 1.0e4

    # Feines 3D-Gitter (grid_3d='fine', s. _grid_3d_size, Gegenprobe 50):
    # Zellen je kleinstem Mündungsradius und Obergrenze der Zellen je Feld
    # (K67-Typ fein: rund 43 000 Zellen je Feld, 5 Felder).
    _GRID_FINE_CELLS = 2.0
    _GRID_FINE_MAX = 50000

    # Konturtreue Mündungen im 3D-Löser (Shortley–Weller, Gegenprobe 51):
    # Filmflächen am Mündungsrand mit dem wahren Abstand zur Kreiskontur.
    # _SW_CAP begrenzt den Faktor Δ/ℓ (Filmzellmitte fast auf der Kontur,
    # sich fast berührende Mündungen); der Kurzschluss G_s wird mit dem
    # größten Faktor mitskaliert. Abschaltbar nur für den Vergleich.
    _SHORTLEY_WELLER = True
    _SW_CAP = 20.0

    # Membranring außerhalb der Platte (a_bp < r < a_mem) im 3D-Löser an
    # den Ringraum gekoppelt (Gegenprobe 52). Abschaltbar nur für den
    # Vergleich.
    _ANNULUS_COUPLED = True

    # Statischer Versatz 2D/3D (Gegenprobe 54): der 3D-Löser wandelt sein
    # Auslenkungsfeld mit demselben Elektrodenintegral wie Θ der Kette in
    # Spannung (s. _output_weight_3d), und seine Membranspannung ist bei
    # vorgegebener Vorspannung die physikalische (s. _membrane_tension_3d).
    # Abschaltbar nur für den Vergleich.
    _OUTPUT_EXACT_3D = True
    _TENSION_EXACT_3D = True

    # Wiederverwendung der 3D-Feldlösung je Frequenz (Gegenprobe 56):
    # directivity, transfer_function, delay_diagnostics und die Diagnosen
    # lösen bei gleicher Frequenz dasselbe System — es wird nur einmal
    # faktorisiert. Abschaltbar nur für den Vergleich.
    _REUSE_3D = True

    # LU-Zerlegung des 3D-Systems (Gegenprobe 57): symmetrische Ordnung
    # (MMD auf A+Aᵀ) mit Diagonal-Pivots statt COLAMD mit Zeilentausch.
    # Das System ist strukturell symmetrisch; die Zeilentausche der
    # pivotisierenden Zerlegung zerstörten die füllungsarme Ordnung
    # (Doppel-Backplate: 101 statt 8,6 Mio. Einträge, 137 statt 1,4 s).
    # Jede Lösung wird am komponentenweisen Rückwärtsfehler geprüft;
    # über _LU_BERR_MAX (oder wenn die Zerlegung scheitert) wird mit
    # Pivotisierung neu gerechnet. Abschaltbar nur für den Vergleich.
    _LU_SYMMETRIC = True
    _LU_BERR_MAX = 1e-11
    # MÜNDUNG ALS EINE UNBEKANNTE (Gegenprobe 81): alle Zellen einer
    # Lochmündung haben denselben Druck. Bis Gegenprobe 80 erzwang das ein
    # Kurzschlussleitwert G_s zwischen je zwei Zellen (volle Blöcke, an
    # `opti` fein 5 Mio. Einträge); jetzt teilen sie sich eine Unbekannte.
    # Das ist genau der Grenzfall G_s → ∞, mit dem das alte System
    # auskommen musste, und kostet weit weniger Auffüllung. False: der
    # alte Kurzschluss, nur für den Vergleich.
    _MUENDUNG_KONDENSIERT = True
    # ORDNUNG der Unbekannten, einmal je Kapsel (Gegenprobe 81; das
    # Muster des Systems ist bei allen Frequenzen gleich): "auto" nimmt
    # die geschachtelte Zerlegung von METIS, wenn das Zusatzpaket pymetis
    # installiert ist, sonst die Ordnung MMD auf A+Aᵀ aus SciPy. "mmd"
    # erzwingt die zweite, nur für den Vergleich. Die Lösung ist bis auf
    # Rundung dieselbe, nur die Rechenzeit nicht.
    _LU_ORDNUNG = "auto"

    # INTERPOLATION ÜBER DER FREQUENZ (Gegenprobe 82, s. interpolation_3d):
    # gerechnet wird, bis die Vorhersage an frisch gerechneten Kontroll-
    # frequenzen in _INTERPOL_RUNDEN Runden nacheinander auf _INTERPOL_TOL
    # relativ (0,009 dB) stimmt; jede Runde bringt vier neue Frequenzen.
    # Nach _INTERPOL_MAX gerechneten Frequenzen ohne Erfolg — oder bei
    # einem Plan unter _INTERPOL_MIN Frequenzen — wird jede gerechnet.
    _INTERPOL_TOL = 1e-3
    # Grenze für die Verluste des Eigenrauschens (0,04 dB, Gegenprobe 86)
    _INTERPOL_TOL_VERLUST = 1e-2
    _INTERPOL_RUNDEN = 2
    _INTERPOL_START = 8
    _INTERPOL_MIN = 24
    _INTERPOL_MAX = 200

    # Arbeitsspeicher einer 3D-Frequenz (Gegenprobe 80, s. speicher_3d).
    # Byte je Eintrag aus den Speicherformaten: S als CSC komplex (Wert
    # 16 B + Zeilenindex 4 B) in der Größe der Triplets (SciPy verdichtet
    # die Puffer nach dem Summieren doppelter Einträge erst, wenn weniger
    # als die Hälfte übrig bleibt), die umgeordnete Matrix samt gemerktem
    # Muster (20 + 4 B je Eintrag von S), L+U so, wie SuperLU sie hält
    # (Wert 16 B, dazu die Indizes der Superknoten; gemessen 18,3 B). Je
    # Unbekannter kommen die Arbeitsfelder von SuperLU hinzu: 20 dichte
    # Spalten (die Blockbreite) und 46 ganze Zahlen (Gegenprobe 81:
    # neben den kleineren Faktoren fallen sie ins Gewicht). Fest: die
    # SciPy-Module der Zerlegung (seit Gegenprobe 83 nur noch 4 statt
    # 14 MB: die Lochfelder rechnen schon beim Bau der Kapsel, rund 10 MB
    # Arbeitsspeicher sind dann bereits belegt). Der Aufbau der Matrix (Teillisten,
    # Triplets, CSC-Umwandlung) ist vor der Zerlegung wieder freigegeben
    # und kostet bis _SPEICHER_AUFBAU je Triplet (gemessen 43–67 B).
    _SPEICHER_S = 20.0
    _SPEICHER_UM = 24.0
    _SPEICHER_LU = 18.3
    _SPEICHER_UNB = 20 * 16.0 + 46 * 4.0
    _SPEICHER_AUFBAU = 70.0
    _SPEICHER_FEST = 4e6
    # Vor der ersten Zerlegung ist nnz(L+U) nicht bekannt (SciPy bietet
    # keine rein symbolische Zerlegung). Geschätzt nach dem Füllgesetz
    # zweidimensionaler Gitter, nnz(L+U) = k·√(T·N)·log₂N (T Triplets,
    # N Unbekannte). k hängt vom Bohrbild und von der Ordnung ab und lag
    # an allen Beispielprojekten (fein und grob) zwischen 0,99 und 1,51
    # (METIS) bzw. 1,17 und 1,93 (MMD); die Spanne _FUELL_K deckt beide
    # mit mindestens 10 % Rand.
    _FUELL_K = (0.85, 2.12)

    # Massenfaktor der Kette (Gegenprobe 55): 8/(z1²·g) statt des
    # Rayleigh-Werts der statischen Form (Parabel 4/3). Damit sind
    # statische Nachgiebigkeit UND Grundresonanz exakt, s. _derive_
    # parameters. Abschaltbar nur für den Vergleich.
    _MASS_EXACT = True

    # RANDSCHICHT DER FOLIE (Gegenprobe 62): die eingespannte Folie ist am
    # Rand eine Platte unter Zug und biegt sich in einer Randschicht der
    # Breite ℓ = √(D/T) in die Einspannung. In erster Ordnung wirkt das wie
    # eine um ℓ nach innen versetzte Einspannung (am Pfosten nach außen):
    # Kette, Moden, statische Form und 3D-Feld rechnen die Membran mit dem
    # wirksamen Radius a − ℓ (s. _wirk_membran). Abschaltbar für den
    # Vergleich mit Referenzen, die die Folie als reine Membran rechnen
    # (COMSOL-Membraninterface, Zuckerwar 1978, Warren 1975).
    _RANDSCHICHT = True
    # Ab dieser relativen Abweichung der Grundfrequenz gegen die exakte
    # Platte unter Zug warnt das Modell (λ ≈ 0.06 ohne Pfosten).
    _RAND_GRENZE = 0.01

    # Homogenisierungsgrenze der 1D/2D-Modelle (Gegenproben 48/53):
    # kritische lokale Kennzahl über dem größten lochfreien Bereich
    # (Radius ρ), das Verhältnis der Filmkraft zur Membransteifigkeit auf
    # dieser Skala. Im Tiefton Π = ω·12μ·ρ⁴/(h³·T·j01²); allgemein mit der
    # VOLLEN Filmleitfähigkeit K(ω) (Reibung + Trägheit der Spaltluft) und
    # der dynamischen Steifigkeit der Beule (Membranmasse, Beulresonanz
    # f_ρ = f_res·a_mem/ρ), s. homogenization_limit. Gegen den 3D-Löser
    # (konturtreue Mündungen, gekoppelter Membranring) setzt die 1-dB-
    # Mehrabweichung bei gleichverteilten Lochbildern oberhalb von Π = 10
    # ein — zwei Kapseln (T ≈ 45 und 109 N/m), Spalte 20/25/38/65 µm, 42
    # Fälle; knappster Fall ½"-Kapsel, 20 µm, 32 Löcher: Warnung ab
    # 11,4 kHz, Einsatz 19,2 kHz. Π = 10 ist der VORSICHTIGE Rand.
    # Gemessen als Mehrabweichung gegen das dichte
    # Raster gleicher Lochfläche, |2D/3D| − |2D/3D dicht|: die frühere
    # vorzeichenrichtige Differenz schob beim weiten Spalt die eigene
    # Resonanzabweichung des dichten Rasters (±1,5 dB) in den Befund.
    # Die frühere Streuung der steifen Kapsel (Π ≈ 3…9) war der unbelastete
    # Membranring (Gegenprobe 52), die Lücke beim weiten Spalt (65 µm:
    # bis 107 kHz statt 18 kHz) die fehlende Filmträgheit und Beulresonanz.
    # Oberhalb von _F_BAND_TOP interessiert die Grenze nicht mehr.
    _PI_HOM = 10.0
    _F_BAND_TOP = 20.0e3

    # Lochkreis-Darstellung (Gegenprobe 53): das Radialfeld verschmiert
    # jeden Lochkreis zu einem Gaußband der Breite _RING_BAND·a_bp — eine
    # Darstellungswahl ohne eindeutigen physikalischen Wert. Bei Kreisen
    # mit vielen Löchern (Liniensenke) hängt das Ergebnis davon um mehrere
    # dB ab, und dort weicht es auch vom 3D-Löser ab (Filmwiderstand bei
    # erzwungener Form dagegen auf 3 % gleich: Formanpassung an das radial
    # stark gegliederte Druckfeld). Gewarnt wird, wo das Ergebnis mit dem
    # schmalsten darstellbaren Band (Liniensenke, 1,5 Zellen) um mehr als
    # _RING_REPR_DB abweicht — die halbe 1-dB-Toleranz, weil die Wahrheit
    # nicht zwischen beiden Darstellungen liegen muss (3D-Abweichung bis
    # zum Doppelten der Spanne). Damit kam die Warnung in allen 72
    # Lochkreis-Fällen der Sweeps vor dem 1-dB-Einsatz; knappster Fall
    # steife Kapsel, 65 µm, 48 Löcher auf einem Kreis: Warnung ab 2,23 kHz,
    # Mehrabweichung dort 0,95 dB, 1 dB erst bei 2,26 kHz (direkt nach-
    # gerechnet, Stand Gegenprobe 55; vorher 2,20 kHz und 0,91 dB). Der
    # Abstand ist knapp. Die Prüfung ist sonst vorsichtig — bei zwei
    # Lochkreisen warnt sie bis zu 40-fach zu früh.
    # Seit dem Makroelement (Gegenprobe 60) rechnet das 2D-Feld die Loch-
    # kreise selbst exakt; die Prüfung misst weiter die Spanne der GAUSS-
    # BAND-Darstellung als Anzeiger für das radial stark gegliederte
    # Druckfeld, dem die Einmoden-Membran nicht folgen kann. Neu vermessen
    # (80 Lochkreis-Fälle): alle vor dem 1-dB-Einsatz gewarnt, im
    # knappsten Fall (derselbe) setzt die Abweichung erst zwischen 2,6 und
    # 2,9 kHz ein; ohne die Prüfung blieben 8 Fälle (½", 65 µm) ungewarnt.
    _RING_BAND = 0.10
    _RING_REPR_DB = 0.5

    # LOCHKREIS ALS MAKROELEMENT (Gegenprobe 60): im 2D-Feld ersetzt ein
    # exakt gerechnetes Netzwerk das Lochband jedes Lochkreises — Knoten
    # sind die FV-Zellen des Bandes, die Nachbarzellen innen und außen und
    # je Lochgruppe ein Lochknoten (s. _lochband_makro). Die azimutale
    # Zuströmung zu den diskreten Mündungen, die Lochfläche ohne Film und
    # die Abschirmung durch große Löcher stecken darin; das Gaußband mit
    # Škvor-Zelle überschätzte den Filmwiderstand großer Löcher (B&K 4134)
    # um bis zu 60 %. False = Gaußband plus Škvor-Zelle (bis Gegenprobe
    # 59), für Vergleiche erreichbar. _RING_MARGIN: Bandrand in Vielfachen
    # der Abklinglänge R/g der Lochharmonischen (g = ggT der Lochzahlen),
    # e^-3 der Störung am Rand. _MAKRO_KNOTEN: größtes Sektorgitter, für
    # das benachbarte Kreise mit nicht abgeklungenen Harmonischen noch ein
    # gemeinsames Band erhalten (B&K 4146: getrennt 1,5 % weniger Film-
    # widerstand); darüber, etwa bei vielen teilerfremden Kreisen wie der
    # Debenham-Platte, werden sie an einer gemeinsamen Randzelle getrennt.
    _RING_MAKRO = True
    # STREUFELD AN DEN LOCHKANTEN (Gegenprobe 83): das elektrische Feld
    # greift vom Lochrand in die Öffnung hinein, die Mündung trägt also zu
    # Kapazität, Kraft und Erweichung bei (s. _Lochfeld). False = nur das
    # Plattenfeld (bis Gegenprobe 82), für Vergleiche mit Formeln und
    # Modellen, die es nicht enthalten.
    _STREUFELD = True
    _RING_MARGIN = 3.0
    _MAKRO_KNOTEN = 30000
    # Gründe, aus denen das 2D-Feld Lochkreise ohne Makroelement rechnet
    # (_fld_band_note -> Code für band_rueckfall, Gegenprobe 77)
    _BAND_GRUENDE = {"ohne SciPy": "scipy",
                     "Mittelloch mit Pfosten": "mittelloch_pfosten",
                     "mehrere Mittellöcher": "mittelloecher",
                     "Lochkreis über dem Pfosten": "pfosten",
                     "Lochband ohne Filmfläche": "ohne_film"}

    # MÜNDUNG SPALTFILM → BOHRUNG (Gegenprobe 67): zwischen Reynolds-Film
    # (bis an den Lochrand) und voll entwickeltem Rohr fehlte die Umlenkung
    # selbst — Dreitor aus der Stokes-Zelle, s. _muendung_spalt. Wirkt an
    # allen membranseitigen Mündungen (Durchgangs-, Sack-, Stufenbohrung;
    # 1D, 2D, 3D) und seit Gegenprobe 70 auch in den membranlosen
    # Spalten (K67-Zwischenspalt, K103-Spacer; s. _portmuendung).
    # Abschaltbar nur für den Vergleich.
    _MUENDUNG = True
    # Zwischenspalt der K67 im 3D-Löser (Gegenprobe 70): die Mündung sitzt
    # auf den FILMFLÄCHEN um jede Mündung (nur der Filmzufluss lenkt um).
    # True legt sie stattdessen je Loch in Serie wie im 1D/2D-Pfad — nur
    # für den Vergleich: das sperrt bei fluchtenden Kernen den Durchgang
    # von Loch zu Loch, den es dort gar nicht gibt.
    _MUENDUNG_ZWISCHEN_SERIE = False

    # Nullstellen von J0 — die axialsymmetrischen (0,m)-Membranmoden.
    # Konstanten, deshalb ohne SciPy hinterlegt.
    _J0_ZEROS = (2.404825557695773, 5.520078110286311, 8.653727912911011,
                 11.791534439014281, 14.930917708487787)


    def __init__(
        self,
        # --- Membran -------------------------------------------------------
        membrane_material="PET",
        membrane_resonance_hz=8000.0,
        membrane_diameter=22e-3,
        membrane_thickness=6e-6,
        membrane_tension=400.0,
        membrane_modes=1,
        modal_source=0,
        center_post_diameter=0.0,
        # --- Backplate-System ---------------------------------------------
        air_gap=40e-6,
        backplate_diameter=20e-3,
        backplate_thickness=3e-3,
        bias_voltage=60.0,
        architecture="single",
        center_gap=50e-6,
        n_through_holes=60,
        through_hole_diameter=1.0e-3,
        through_hole_pcd=None,
        through_hole_rings=None,
        n_blind_holes=30,
        blind_hole_diameter=1.2e-3,
        blind_hole_depth=None,
        blind_hole_pcd=None,
        blind_hole_rings=None,
        through_holes_stepped=False,
        # --- Klemmringe (Doppelmembran-Bauform) -----------------------------
        clamp_ring_thickness=0.0,
        clamp_ring_width=0.0,
        # --- Clearance-Ring (Freistich in den Elektroden-Stirnflächen) ------
        clearance_ring_diameter=0.0,
        clearance_ring_width=0.0,
        clearance_ring_depth=0.0,
        ring_vent_width=0.0,
        ring_vent_length=None,
        # --- Akustische Netzwerke & Rückseite -------------------------------
        rear_network_enabled=True,
        rear_spacer_height=0.0,
        rear_plate_thickness=0.0,
        n_rear_plate_holes=0,
        rear_plate_hole_diameter=1.0e-3,
        delay_length=3e-3,
        cavity_length=12e-3,
        cavity_wall_thickness=1.5e-3,
        cavity_hole_position="circumference",
        n_cavity_holes=200,
        cavity_hole_diameter=0.2e-3,
        cavity_hole_axial_position=6e-3,
        fabric_front_rayl=10.0,
        fabric_rear_rayl=25.0,
        fabric_rear_position="backplate",
        # --- Gehäuse & Beugung ----------------------------------------------
        body_diameter=None,
        body_length=None,
        include_diffraction=True,
        pressure_radiation_load=False,
        axial_body_model="sphere",
        bem_body_diameter=56e-3,
        bem_body_gap=15e-3,
        bem_body_length=80e-3,
        bem_interpolation=False,
        # --- Spaltfilm-Modell -----------------------------------------------
        squeeze_model="1d",
        half_rotation_deg=None,
        grid_3d="coarse",
    ):
        # ------------------------- Membran ---------------------------------
        if isinstance(membrane_material, dict):
            mat = membrane_material
        else:
            key = str(membrane_material).strip().lower()
            if key not in self.MATERIALS:
                raise ParameterFehler(
                    "material_unbekannt", name=membrane_material,
                    liste=sorted(self.MATERIALS))
            mat = self.MATERIALS[key]
        self.mat_rho = float(mat["rho"])
        self.mat_E = float(mat["E"])
        self.mat_nu = float(mat.get("nu", 0.35))
        self.mat_eta = float(mat.get("eta", self._ETA_DEFAULT))
        if self.mat_eta < 0.0:
            raise ParameterFehler("eta_negativ")
        self.membrane_material = membrane_material

        self.f_res_user = membrane_resonance_hz
        self.a_mem = 0.5 * float(membrane_diameter)      # Membranradius [m]
        self.t_mem = float(membrane_thickness)
        self.tension = float(membrane_tension)
        if self.a_mem <= 0 or self.t_mem <= 0 or self.tension <= 0:
            raise ParameterFehler("membran_positiv")
        self.membrane_modes = int(membrane_modes)
        if not 1 <= self.membrane_modes <= len(self._J0_ZEROS):
            raise ParameterFehler("moden_bereich", n=len(self._J0_ZEROS))
        self.modal_source = int(modal_source)
        if self.modal_source not in (0, 1):
            raise ParameterFehler("modal_source")
        # ---------------------- MITTENTERMINIERUNG -------------------------
        # Eine in der Mitte festgelegte Membran (Kontaktstift, Mittenbolzen)
        # ist keine Kreis-, sondern eine RINGMEMBRAN. Das ist kein kleiner
        # Korrekturterm: die statische Lösung enthält einen Logarithmus, und
        # der macht schon einen winzigen Pfosten zu einer Größe erster
        # Ordnung (r_i/a = 1 % -> 22 % weniger Nachgiebigkeit).
        self.r_post = 0.5 * float(center_post_diameter)
        if self.r_post < 0.0:
            raise ParameterFehler("pfosten_negativ")
        self.rho_post = self.r_post / self.a_mem
        if self.rho_post >= 0.6:
            raise ParameterFehler("pfosten_zu_gross", rho=self.rho_post)
        if self.r_post > 0.0 and not _HAS_SCIPY:
            raise ParameterFehler("pfosten_scipy")
        self.u_post = self.rho_post ** 2

        # ---------------------- Backplate-System ---------------------------
        self.h_gap = float(air_gap)
        self.a_bp = 0.5 * float(backplate_diameter)
        self.t_bp = float(backplate_thickness)
        self.u_bias = float(bias_voltage)

        arch = str(architecture).strip().lower()
        if arch.startswith(("dual_d", "k67", "doppelmembran")):
            self.architecture = "dual_diaphragm"
        elif arch.startswith("dual"):
            self.architecture = "dual"
        elif arch.startswith("single"):
            self.architecture = "single"
        else:
            raise ParameterFehler("architektur")
        # Anzahl der wandelnden Backplates (Gegentakt nur bei 'dual';
        # bei der K67-Bauform ist im Nierenmodus nur die vordere Seite
        # polarisiert)
        self.n_bp = 2 if self.architecture == "dual" else 1
        self.h_center = float(center_gap)
        if self.architecture == "dual_diaphragm" and self.h_center < 0:
            raise ParameterFehler("zwischenspalt_negativ")
        # center_gap = 0 ist zulässig und beschreibt eine EINZELNE, komplett
        # durchbohrte Mittelelektrode (Braunmühl-Weber-Bauform, z. B.
        # Debenham/Robinson/Stebbings): die Durchgangslöcher beider Seiten
        # fluchten, es existiert keine laterale Zwischenschicht.
        # backplate_thickness ist dann die HALBE Plattendicke (je Seite).

        # Lochmuster: jeder Lochtyp (Durchgang/Blind) sitzt auf einem oder
        # MEHREREN Lochkreisen. Intern wird alles auf eine Ringliste
        # [(anzahl, lochkreisRADIUS oder None), ...] normiert; None = dieser
        # Anteil ist gleichmäßig über die Elektrode verteilt. Die Skalar-
        # Parameter n_*_holes/*_pcd sind der Ein-Ring-Sonderfall. Der
        # radiale Sitz steuert im 2D-Feldmodell die Verteilung der Loch-
        # leitwerte (der Versatz zwischen beiden Lochtypen bildet dort die
        # Laufzeitstrecke der Niere ab) und geht über die Porositäts-
        # profile in die Elektrostatik ein.
        def _normalize_rings(rings, n_scalar, pcd_scalar, label):
            # Einträge (Anzahl, Lochkreis-Ø) oder (Anzahl, Lochkreis-Ø,
            # Winkel des ersten Lochs in Grad); ohne Winkel gilt die
            # Lagekonvention (s. _hole_positions, Gegenprobe 73)
            if rings is None:
                rings = [(n_scalar, pcd_scalar)]
            out, phasen, n_tot = [], [], 0
            for entry in rings:
                try:
                    cnt, pcd, *rest = entry
                except (TypeError, ValueError):
                    raise ParameterFehler("lochkreis_paar", art=label)
                if len(rest) > 1:
                    raise ParameterFehler("lochkreis_paar", art=label)
                phase = rest[0] if rest else None
                cnt = int(cnt)
                if cnt < 0:
                    raise ParameterFehler("lochzahl_negativ", art=label)
                r = None if pcd is None else 0.5 * float(pcd)
                if r is not None and not (0.0 <= r <= self.a_bp):
                    raise ParameterFehler("lochkreis_radius", art=label)
                if phase is not None:
                    phase = float(phase)
                    if r is None or not np.isfinite(phase):
                        raise ParameterFehler("lochkreis_winkel", art=label)
                out.append((cnt, r))
                phasen.append(phase)
                n_tot += cnt
            return out, phasen, n_tot

        self._th_rings, self._th_phase, self.n_th = _normalize_rings(
            through_hole_rings, n_through_holes, through_hole_pcd,
            {"de": "Durchgangslöcher", "en": "Through holes"})
        self.r_th = 0.5 * float(through_hole_diameter)
        if self.n_th > 0 and self.r_th <= 0:
            raise ParameterFehler("durchgangsloch_d")
        if self.n_th == 0 and self.architecture == "dual":
            raise ParameterFehler("dual_ohne_loecher")

        self._bh_rings, self._bh_phase, self.n_bh = _normalize_rings(
            blind_hole_rings, n_blind_holes, blind_hole_pcd,
            {"de": "Blindlöcher", "en": "Blind holes"})
        self.r_bh = 0.5 * float(blind_hole_diameter)
        if blind_hole_depth is None:
            blind_hole_depth = 0.5 * self.t_bp
        self.d_bh = float(blind_hole_depth)
        if self.n_bh > 0 and not (0 < self.d_bh < self.t_bp):
            raise ParameterFehler("blindloch_tiefe")

        # Stufenbohrung (K67/K87): jedes Durchgangsloch sitzt konzentrisch
        # am Grund einer Senkung mit Sackloch-Geometrie (r_bh, d_bh); nur
        # die Restdicke t_bp − d_bh ist mit r_th eng durchbohrt.
        # ZÄHLWEISE (an der realen Kapsel orientiert): ``n_blind_holes`` ist
        # die GESAMTZAHL der Senkungen; ``n_through_holes`` davon sind
        # zusätzlich durchgebohrt (jede zweite bei der K67 -> 120 Senkungen,
        # 60 durchgebohrt). Intern zählt ``self.n_bh`` nur die REIN blinden
        # Senkungen (Gesamt − durchgebohrt); die durchgebohrten tragen ihre
        # Senkung über ``self.n_th`` (C_A_cb, Porosität, Škvor-Senken), so
        # dass die Gesamtzahl der Senkungen erhalten bleibt.
        # Lochkreise MIT Winkel (Gegenprobe 73) beschreiben die Löcher an
        # genau diesen Stellen: eine Sacklochzeile mit Winkel sind rein
        # blinde Senkungen, ein Durchgangsloch mit Winkel trägt seine
        # Senkung selbst. Die Zählweise oben gilt für die Zeilen ohne
        # Winkel unter sich.
        self.stepped = bool(through_holes_stepped) and self.n_th > 0
        if self.stepped:
            if not (0 < self.d_bh < self.t_bp):
                raise ParameterFehler("stufe_tiefe")
            if self.r_bh <= self.r_th:
                raise ParameterFehler("stufe_weite")
            frei_th = sum(c for (c, _), ph in zip(self._th_rings,
                                                  self._th_phase)
                          if ph is None)
            frei_bh = sum(c for (c, _), ph in zip(self._bh_rings,
                                                  self._bh_phase)
                          if ph is None)
            if frei_th > frei_bh:
                raise ParameterFehler("stufe_anzahl")
            # rein blinde Senkungen = Gesamt − durchgebohrt; die Ring-
            # verteilung wird anteilig auf die blind bleibenden skaliert
            # (Durchgangs- und Blindlöcher sind gleich verteilt).
            n_pure = frei_bh - frei_th
            frac = n_pure / frei_bh if frei_bh else 0.0
            self._bh_rings = [(c if ph is not None else int(round(c * frac)),
                               r)
                              for (c, r), ph in zip(self._bh_rings,
                                                    self._bh_phase)]
            # Rundungsrest korrigieren, damit Σ = n_pure exakt bleibt
            frei = [i for i, ph in enumerate(self._bh_phase) if ph is None]
            drift = n_pure - sum(self._bh_rings[i][0] for i in frei)
            if drift and frei:
                c0, r0 = self._bh_rings[frei[0]]
                self._bh_rings[frei[0]] = (c0 + drift, r0)
            self.n_bh = n_pure + self.n_bh - frei_bh
        # wirksame Länge der engen Durchgangsbohrung
        self.t_th_eff = self.t_bp - self.d_bh if self.stepped else self.t_bp

        # Klemmringe vor den Membranen (Doppelmembran-Bauform): sie sitzen
        # außen vor jeder Membran und versenken sie um ihre Dicke — das
        # verlängert die ehrliche geometrische Front-Rück-Distanz d_ext um
        # 2× die Ringdicke. Die Breite vergrößert nur den Außenradius
        # (reine Geometrieangabe).
        self.clamp_ring_thickness = float(clamp_ring_thickness)
        self.clamp_ring_width = float(clamp_ring_width)
        if self.clamp_ring_thickness < 0 or self.clamp_ring_width < 0:
            raise ParameterFehler("klemmring_negativ")

        # Clearance-Ring: ringförmiger Freistich in den Elektroden-
        # Stirnflächen (je Seite). Position über den Ring-Ø, radiale
        # Breite, axiale Tiefe; 0 = kein Ring. Breite Ringe (>= 1 Feld-
        # gitterzelle) wirken als lokale Spaltvertiefung h -> h + Tiefe
        # und ENTLASTEN die Mündungs-Engstellen dort sitzender Bohrungen
        # (entscheidend für die Nierentiefe bei wenigen engen Durchgangs-
        # löchern, z. B. Debenham); schmalere Ringe wirken als
        # konzentrierter Schlitz-Stub. Den Film tragen 2D-Feld und
        # 3D-Löser (der 1D-Pfad nicht); die Elektrostatik sieht den
        # tieferen Spalt in allen Modellen (Gegenprobe 71). Ein Ring mit
        # Innenkante am Pfosten bzw. bei r = 0 beschreibt eine
        # Mittenaussparung (K67).
        self.clearance_ring_diameter = float(clearance_ring_diameter)
        self.clearance_ring_width = float(clearance_ring_width)
        self.clearance_ring_depth = float(clearance_ring_depth)
        if (self.clearance_ring_diameter < 0 or self.clearance_ring_width < 0
                or self.clearance_ring_depth < 0):
            raise ParameterFehler("freistich_negativ")

        # Durchgehender Randspalt um die Backplate (B&K-Bauform)
        self.ring_vent_w = float(ring_vent_width)
        if self.ring_vent_w < 0.0:
            raise ParameterFehler("randspalt_negativ")
        self.ring_vent_L = (self.t_bp if ring_vent_length is None
                            else float(ring_vent_length))
        if self.ring_vent_w > 0.0:
            if self.ring_vent_L <= 0.0:
                raise ParameterFehler("randspalt_laenge")
            if arch == "dual_diaphragm":
                raise ParameterFehler("randspalt_bauform")

        # ------------------ Akustische Netzwerke & Rückseite ----------------
        self.rear_network_enabled = bool(rear_network_enabled)

        # Spacer + massive Rückplatte (K103-Bauform) direkt hinter der
        # Backplate; Teil der rückwärtigen Baugruppe.
        self.h_sp = float(rear_spacer_height)
        self.t_rp = float(rear_plate_thickness)
        self.n_rp = int(n_rear_plate_holes)
        self.r_rp = 0.5 * float(rear_plate_hole_diameter)
        if self.h_sp < 0 or self.t_rp < 0 or self.n_rp < 0:
            raise ParameterFehler("rueckplatte_negativ")
        if self.t_rp > 0 and self.n_rp > 0 and self.r_rp <= 0:
            raise ParameterFehler("rueckplatte_loch")

        self.l_delay = float(delay_length)
        self.l_cav = float(cavity_length)
        self.t_cav_wall = float(cavity_wall_thickness)

        pos = str(cavity_hole_position).strip().lower()
        if pos not in ("circumference", "end"):
            raise ParameterFehler("hohlraum_lochlage")
        self.cavity_hole_position = pos
        self.n_ch = int(n_cavity_holes)
        self.r_ch = 0.5 * float(cavity_hole_diameter)
        # Die axiale Lochposition ergibt nur innerhalb des Hohlraums Sinn;
        # sie wird still in [0, cavity_length] geklammert (0 = am Eingang,
        # cavity_length = am geschlossenen Ende). Bei l_cav = 0 (kein
        # Hohlraum) fällt sie auf 0.
        if self.l_cav > 0.0:
            self.x_ch = min(max(float(cavity_hole_axial_position), 0.0),
                            self.l_cav)
        else:
            self.x_ch = 0.0

        self.rayl_front = float(fabric_front_rayl)
        self.rayl_rear = float(fabric_rear_rayl)
        # Position des rückwärtigen Gewebes: "backplate" = im Zylinder
        # direkt hinter der Backplate, über die volle Bohrung gespannt
        # (Z = Rayl/S_bp, Bestand); "inlet" = außen ÜBER den Einlass-
        # öffnungen (Hohlraum-Einlasslöcher, K103-Rückplattenlöcher bzw.
        # bei Direktmündung die Durchgangslöcher selbst). Dort zählt nur
        # die LOCHFLÄCHE als Durchströmfläche — dasselbe Tuch ist um den
        # Faktor S_bp/S_Löcher hochohmiger — und der Widerstand liegt
        # HINTER den Shunt-Volumina von Laufzeitrohr/Hohlraum sowie in
        # Serie mit der Einlassloch-Masse (bedämpft deren Helmholtz-
        # Resonator direkt). Bei geschlossener Rückseite gibt es keinen
        # Einlass — das Gewebe entfällt dann wirkungslos (s.
        # _rear_chain_mats, Gegenprobe 24).
        frp = str(fabric_rear_position).strip().lower()
        if frp not in ("backplate", "inlet"):
            raise ParameterFehler("gewebe_lage")
        if frp == "inlet" and self.architecture == "dual_diaphragm":
            raise ParameterFehler("gewebe_einlass")
        self.fabric_rear_position = frp

        self.body_diameter = (None if body_diameter is None
                              else float(body_diameter))
        self.body_length = (None if body_length is None
                            else float(body_length))
        if self.body_length is not None and self.body_length <= 0.0:
            raise ParameterFehler("koerperlaenge")
        self.include_diffraction = bool(include_diffraction)
        self.pressure_radiation_load = bool(pressure_radiation_load)

        sm = str(squeeze_model).strip().lower()
        if sm not in ("1d", "2d", "3d"):
            raise ParameterFehler("spaltmodell")
        if sm == "3d":
            # Der 3D-(r,phi)-Löser rechnet das Sandwich der durchbohrten
            # Elektrode(n) mit DISKRETEN Löchern. Moden:
            #   * dual_diaphragm, center_gap = 0: einteilige Elektrode
            #     (Debenham-Typ, 2 Filme) — der ursprüngliche Löser;
            #   * dual_diaphragm, center_gap > 0: ZWEI Elektrodenhälften
            #     mit Zwischenspalt als drittem Reynolds-Film (K67-Typ),
            #     eigene, um half_rotation_deg VERDREHTE Lochbilder je
            #     Hälfte, Stufenbohrungen als Zweitor-Kette je Loch
            #     (Gegenprobe 22);
            #   * single: EIN Film + EIN Membranfeld; die Durchgangs-
            #     löcher münden in einen SAMMELKNOTEN, dessen Abschluss
            #     die rückwärtige Baugruppe (Spacer/Rückplatte, Gewebe,
            #     Laufzeitglied, Hohlraum) als Lumped-Kette bildet
            #     (Gegenprobe 23);
            #   * dual: ZWEI Filme um das Membranfeld; je Backplate ein
            #     eigener Sammelknoten (vorn: Gewebe+Strahlung, hinten:
            #     rückwärtige Baugruppe).
            if self.architecture == "dual_diaphragm" and self.stepped \
                    and self.h_center <= 0.0:
                raise ParameterFehler("dreid_stufe")
            if self.n_th <= 0 and self.ring_vent_w <= 0.0:
                raise ParameterFehler("dreid_ohne_loecher")
        # Verdrehung der Elektrodenhälften gegeneinander (nur 3D-K67-
        # Modus): die realen Hälften sind so verdreht, dass die
        # Durchgangslöcher nicht zueinander zeigen. None = automatisch
        # eine halbe Teilung des Durchgangs-Lochbilds — JE LOCHKREIS
        # (s. _hole_positions). Bis Gegenprobe 47 galt pauschal 180°/n_th;
        # das ist nur für EINEN Kreis mit allen Löchern eine halbe
        # Teilung, auf einem Mehrkreis-Raster lagen die Kerne der beiden
        # Hälften damit im Zwischenspalt fast übereinander (Gegenprobe 48).
        # Der gespeicherte Wert ist dann der Anzeigewert für diesen
        # Einkreis-Fall; gerechnet wird kreisweise.
        self._half_rot_auto = half_rotation_deg is None
        if half_rotation_deg is None:
            self.half_rotation_deg = 180.0 / max(self.n_th, 1)
        else:
            self.half_rotation_deg = float(half_rotation_deg)

        # Die Feldmodelle (2D/3D) brauchen SciPy.
        self.squeeze_model = sm if (sm == "1d" or _HAS_SCIPY) else "1d"
        # Auflösung des 3D-Gitters (s. _grid_3d_size); in 1D/2D ohne
        # Wirkung, wird aber immer geprüft (Projektdateien).
        g3 = str(grid_3d).strip().lower()
        if g3 not in ("coarse", "fine"):
            raise ParameterFehler("gitter")
        self.grid_3d = g3

        # Randspalt-Gatter, die die endgültige Konfiguration brauchen:
        # K103-Spacer/Rückplatte teilen sich den Plattenrand mit dem
        # Randspalt (nicht modelliert). Die Stromaufteilung Löcher/Rand-
        # spalt rechnet seit Gegenprobe 79 auch der 1D-Pfad (geschlossenes
        # Spaltfeld); nur die alte Kolben-Kette kann sie nicht.
        if self.ring_vent_w > 0.0:
            if self.h_sp > 0.0 or self.t_rp > 0.0:
                raise ParameterFehler("randspalt_rueckplatte")
            if (self.squeeze_model == "1d" and self.n_th > 0
                    and not (self._FILM_1D_FELD and _HAS_SCIPY)):
                raise ParameterFehler("randspalt_1d")

        # Axiales Körpermodell für den Front-Rück-Transfer der
        # Doppelmembran-Bauform: "sphere" (Kugel mit Durchmesser d_ext,
        # Standard — beschreibt die am Mikrofonkörper MONTIERTE Kapsel)
        # oder "spheroid" (frei stehende Scheibe: oblates Sphäroid mit
        # radialer Halbachse R_body und axialer d_ext/2 — dokumentierter
        # Befund: die freie Scheibe hat eine DEUTLICH längere effektive
        # Distanz, am Pol bis 4R/π; ein dahinterliegender Mikrofonkörper
        # unterbindet den Scheibenrand-Umweg, weshalb die Kugel der
        # montierten Realität entspricht, s. Gegenprobe 20).
        # "bem": axisymmetrisches Randelementverfahren auf der Kontur
        # Kapselkopf + Mikrofonkörper (Zylinder ⌀ bem_body_diameter,
        # Länge bem_body_length, axialer Luftspalt bem_body_gap unter dem
        # Kopf; Durchmesser 0 = frei stehender Kopf). Das ist die
        # montagetreue Rechnung ZWISCHEN den Referenzkörpern d_ext-Kugel
        # (montiert-idealisiert) und freiem Sphäroid.
        # "bem" gilt AUSSERDEM für Ein-Membran-Kapseln mit dichter
        # Rückseite (Druckempfänger): dort liefert es den absoluten
        # FRONTFAKTOR der realen flachen Stirnfläche. Die Kopflänge ist
        # dann body_length; bem_body_diameter = 0 heißt frei stehende
        # Kapsel ohne Mikrofonkörper dahinter.
        ab = str(axial_body_model).strip().lower()
        if ab not in ("sphere", "spheroid", "bem"):
            raise ParameterFehler("koerpermodell")
        if ab in ("spheroid", "bem") and not _HAS_SCIPY:
            raise ParameterFehler("koerpermodell_scipy", modell=ab)
        self.axial_body_model = ab
        self.bem_body_diameter = float(bem_body_diameter)
        self.bem_body_gap = float(bem_body_gap)
        self.bem_body_length = float(bem_body_length)
        # Randlösung interpolieren (Gegenprobe 84); Vorgabe: jede Frequenz
        # einzeln. bem_bericht: s. _bem_interpolation
        self.bem_interpolation = bool(bem_interpolation)
        self.bem_bericht = None
        if ab == "bem" and self.bem_body_diameter > 0.0:
            if self.bem_body_gap <= 2e-3 or self.bem_body_length <= 5e-3:
                raise ParameterFehler("bem_koerper")
        self._bem_geo = None

        # ------------------------ abgeleitete Größen ------------------------
        self._derive_parameters()

        # Plausibilität der Lochlage (Gegenprobe 73): sich schneidende
        # Mündungen, Überstand über Plattenrand und Mittenpfosten werden
        # gemeldet (die App zeigt sie zweisprachig), nicht verworfen
        self.loch_befund = self._loch_befund()
        if self.loch_befund:
            warnings.warn(self._loch_befund_text(), UserWarning, stacklevel=2)
        # Querweg im Zwischenspalt (Gegenprobe 76): fluchtende Kerne oder
        # Zellnäherung betreffen nur die 1D/2D-Kette (3D löst den Film auf)
        if self.zwischenspalt_befund and self.squeeze_model in ("1d", "2d"):
            warnings.warn(self._zwischenspalt_text(), UserWarning,
                          stacklevel=2)
        # Lochkreise ohne Makroelement im 2D-Feld (Gegenprobe 77)
        if self.band_rueckfall is not None:
            warnings.warn(
                f"squeeze_model='2d': die Lochkreise rechnet das 2D-Feld "
                f"ohne Makroelement ({self._fld_band_note}), als Gaußband "
                f"mit Škvor-Zelle wie bis Gegenprobe 59. Das überschätzt "
                f"den Filmwiderstand großer Löcher um bis zu 60 % (B&K "
                f"4134); für diesen Fall squeeze_model='3d' verwenden.",
                UserWarning, stacklevel=2)

    # ======================================================================
    # Abgeleitete Lumped-Element-Parameter
    # ======================================================================
    def _derive_parameters(self):
        a, t = self.a_mem, self.t_mem
        if self.r_post >= 0.9 * self.a_bp:
            # Spaltfilm und Elektrode leben auf dem Ring r_i..a_bp — der
            # muss auch einer sein.
            raise ParameterFehler(
                "pfosten_ring", r_i=self.r_post * 1e3, a_bp=self.a_bp * 1e3)
        self.S_mem = np.pi * a**2                 # Membranfläche [m^2]
        self.S_bp = np.pi * self.a_bp**2          # Backplate-Fläche [m^2]
        rho_s = self.mat_rho * t                  # Flächendichte [kg/m^2]
        self.sigma_mem = rho_s
        # Biegesteifigkeit der Folie (eingespannte Platte):
        #        D = E * t^3 / (12 * (1 - nu^2))      [N*m]
        D_plate = self.mat_E * t**3 / (12.0 * (1.0 - self.mat_nu**2))
        self._D_plate = D_plate

        # ------------------------------------------------------------------
        # RANDSCHICHT UND WIRKSAME MEMBRAN (Gegenprobe 62)
        # Die Folie ist eine Platte unter Zug, D·∇⁴w − T·∇²w = p, eingespannt
        # mit w = w' = 0. Für λ = √(D/(T a²)) ≪ 1 ist sie im Innern eine
        # Membran; nur in einer Randschicht der Breite ℓ = √(D/T) biegt sie
        # sich in die Einspannung. Die Membranlösung außerhalb der Schicht
        # erfüllt am Rand w = ℓ·∂w/∂r, verschwindet also um ℓ VOR dem Rand:
        # in erster Ordnung ist die Folie eine Membran mit dem wirksamen
        # Radius a − ℓ (am Pfosten r_i + ℓ), s. _wirk_membran. Das trifft
        # die exakte statische Nachgiebigkeit der Platte,
        #     C = πa⁴/(8T)·[1 − 4λ·(I0(1/λ)/I1(1/λ) − 2λ)],
        # für die B&K-Nickelfolie (λ = 6.3·10⁻³, −2.5 %) auf 6·10⁻⁷ und ihre
        # Grundfrequenz (+0.65 %) auf 1.2·10⁻⁴; der Rest ist die Platten-
        # dispersion im Innern, ≈ z1²λ²/2, die nicht gerechnet wird. Bis
        # Gegenprobe 61 stand die Biegung als parallele Plattenfeder
        # C_B = πa⁶/(192D) in der Kette — ein Effekt der Ordnung λ², die
        # Randschicht ist einer der Ordnung λ und fehlte ganz.
        # Form, Momente, Moden, Ringfaktor, Statik und 3D-Feld rechnen mit
        # der wirksamen Membran, ausgedrückt in der Bezugsgröße a_mem
        # (u = (r/a_mem)², S_mem). Bei vorgegebener Resonanz ist T die
        # Spannung, deren wirksame Membran f_res trifft — ein Fixpunkt,
        # weil ℓ von T abhängt (Kontraktion ≈ λ, wenige Schritte).
        # ------------------------------------------------------------------
        z1_geo = (self._J0_ZEROS[0] if self.r_post <= 0.0
                  else float(self._ring_eigen(self.rho_post, 1)["z"][0]))
        self._z1_geo = z1_geo
        if self.f_res_user is not None:
            w0 = 2.0 * np.pi * float(self.f_res_user)
            T_m = rho_s * (w0 * a / z1_geo) ** 2
            for _ in range(60):
                T_n = rho_s * (w0 * a / self._wirk_membran(T_m)["z1"]) ** 2
                fertig = abs(T_n / T_m - 1.0) < 1e-14
                T_m = T_n
                if fertig:
                    break
        else:
            T_m = self.tension
        self._T_mech = float(T_m)
        W = self._wirk_membran(self._T_mech)
        self._wirk = W
        self._ell = W["ell"]
        self._a_w, self._r_iw = W["a_w"], W["r_iw"]
        self._u_w, self._u_iw = W["u_w"], W["u_iw"]
        self._rho_w = W["rho_w"]
        self._ring_mode_cache = None

        # ------------------------------------------------------------------
        # STATISCHE FORM, KOLBENFAKTOR UND WIRKSAME FLÄCHE
        # Alles Folgende hängt an EINER Funktion: dem statischen Profil
        # φ(u) über u = (r/a)² (s. _form). Ohne Mittenterminierung ist das
        # die Parabel 1 − u/u_w (u_w = ((a−ℓ)/a)², ohne Randschicht 1) und
        # alle Momente sind bekannte Zahlen; mit Mittenterminierung
        # dieselben Formeln, nur andere Momente. Die Normierung ist
        # φ_max = 1, damit w0 die MAXIMALE Auslenkung bleibt (bei einer
        # Ringmembran liegt sie nicht in der Mitte, sondern bei r/a ≈
        # 0.33…0.46).
        # ------------------------------------------------------------------
        self._phi_umax, self._phi_max = W["phi_umax"], W["phi_max"]
        m1, m2 = W["m1"], W["m2"]
        self._phi_m1, self._phi_m2 = m1, m2
        # wirksame Fläche: Volumenverschiebung je Maximalauslenkung
        self.S_eff_mem = self.S_mem * m1
        # ------------------------------------------------------------------
        # AKUSTISCHE MASSE DER MEMBRAN
        #     M_A = μ · rho_s / S                      [kg/m^4]
        # Ein Freiheitsgrad kann nur zwei Dinge exakt treffen. Die Kette
        # nimmt die statische Nachgiebigkeit C_T = S·a²·g/(8T) (exakt, s.
        # unten) und wählt die Masse so, dass auch die Grundresonanz der
        # Membran exakt ist, ω1² = z1²·T/(rho_s·a²):
        #     μ = 8/(z1²·g)      (ohne Pfosten und Randschicht 8/j01²
        #                         = 1.3833).
        # z1 und g sind die der wirksamen Membran in der Bezugsgröße a_mem
        # (s. _wirk_membran, _ring_modes). Der Rayleigh-Wert der statischen
        # Form, <φ²>/<φ>² (Parabel 4/3, Ring ρ = 0.1: 1.242), ist eine
        # obere Schranke der Frequenz: mit ihm lag die Resonanz 1.9 % zu
        # hoch, oder — bei vorgegebener Resonanz — die statische Nach-
        # giebigkeit 3.75 % zu hoch (+0.32 dB, Gegenprobe 55). Die Moden-
        # masse der J0-Form allein, j01²/4 = 1.446, wäre ebenso falsch: sie
        # gehört zur Modennachgiebigkeit 32/j01⁴ = 95.7 % der statischen.
        # ------------------------------------------------------------------
        self._ring_g = W["g"]
        self._mass_factor_rayleigh = m2 / m1**2
        _z1 = float(self._ring_modes()["z"][0])
        self._piston_factor = (8.0 / (_z1 ** 2 * self._ring_g)
                               if self._MASS_EXACT
                               else self._mass_factor_rayleigh)
        self.M_A_mem = self._piston_factor * rho_s / self.S_mem

        # ------------------------------------------------------------------
        # AKUSTISCHE NACHGIEBIGKEIT DER MEMBRAN (Vorspannung T [N/m],
        # Beranek):
        #        C_T = pi * a^4 / (8 * T) · g         [m^5/N = m^3/Pa]
        # (statische Durchbiegung w0 = p*a^2/(4T), Volumen = p*pi*a^4/(8T)).
        # g fasst Mittenterminierung und Randschicht zusammen: g =
        # u_w²·g(ρ_w) mit dem geschlossenen Ringfaktor g(ρ) = 1 − ρ⁴ +
        # (1−ρ²)²/ln ρ der wirksamen Ringmembran (s. _ring_compliance_
        # factor; bei ρ = 0.05 schon 33 % weniger Nachgiebigkeit) und
        # u_w² = ((a−ℓ)/a)⁴ ≈ 1 − 4λ der Randschicht. Die Biegesteifigkeit
        # steckt damit vollständig in der Randschicht; im Innern ist die
        # statische Form eine Parabel, ∇⁴w = 0.
        # Bei vorgegebener Resonanz gilt das für die Vorspannung des
        # Parameters (Diagnose f_res_from_tension) mit DEREN Randschicht.
        # ------------------------------------------------------------------
        W_T = W if self.f_res_user is None else self._wirk_membran(self.tension)
        self.C_A_phys = np.pi * a**4 * W_T["g"] / (8.0 * self.tension)
        if W_T is W:
            mu_T = self._piston_factor
        else:
            mu_T = (8.0 / (W_T["z1"] ** 2 * W_T["g"]) if self._MASS_EXACT
                    else W_T["m2"] / W_T["m1"] ** 2)

        # Aus Vorspannung/Steifigkeit resultierende Resonanz (Diagnose):
        self.f_res_from_tension = 1.0 / (
            2.0 * np.pi * np.sqrt(mu_T * rho_s / self.S_mem * self.C_A_phys)
        )
        # EXAKTE Modalfrequenz der Grundmode (Diagnose): Eigenwert der
        # eingespannten Platte unter Zug (s. _platten_verduennung), mit
        # Mittenterminierung der der Ringplatte. Mit dem Massenfaktor
        # 8/(z1²·g) trifft f_res_from_tension den Eigenwert der wirksamen
        # Membran exakt; es bleibt die Plattendispersion im Innern
        # (≈ z1²λ²/2, B&K-Nickel 1.2·10⁻⁴). Bis Gegenprobe 61 stand hier die
        # quadratische Summe aus Membran- und Platten-Eigenwert (10.2158):
        # sie erfasste nur λ²-Terme, die Resonanz lag bei vorgegebener
        # Vorspannung 0.4…0.65 % zu tief.
        f_T_ex = z1_geo / (2.0 * np.pi * a) * np.sqrt(self.tension / rho_s)
        f_x = None
        if _HAS_SCIPY:
            try:
                f_x = _platten_verduennung(z1_geo, D_plate, self.tension,
                                           rho_s, a, self.r_post, nur_f=True)
            except (ValueError, ArithmeticError):
                f_x = None
        self.f_res_modal_exact = float(
            f_T_ex * (f_x if f_x is not None else W_T["z1"] / z1_geo))

        # Ist eine Soll-Resonanzfrequenz vorgegeben, wird die Nachgiebigkeit
        # so skaliert, dass f_res exakt getroffen wird (die Vorspannung
        # bleibt als Plausibilitäts-Referenz in summary() sichtbar). Mit
        # dem Massenfaktor 8/(z1²·g) ist das die statische Nachgiebigkeit
        # der (wirksamen) Membran, deren Grundresonanz f_res ist.
        if self.f_res_user is not None:
            w0 = 2.0 * np.pi * float(self.f_res_user)
            self.C_A_mem = 1.0 / (w0**2 * self.M_A_mem)
            self.f_res = float(self.f_res_user)
        else:
            self.C_A_mem = self.C_A_phys
            self.f_res = self.f_res_from_tension

        # ------------------------------------------------------------------
        # RADIALGITTER FÜR DAS 2D-SPALTFILM-MODELL (modifizierte Reynolds-
        # Gleichung). Zellzentriertes Finite-Volumen-Gitter auf [0, a_bp];
        # die Zellzentren r_i = (i+1/2)*dr vermeiden die 1/r-Singularität
        # bei r=0. Die Löcher werden über die Elektrodenfläche homogenisiert,
        # das Membranprofil ist die Grundmode phi. (Steht VOR der Elektro-
        # statik, weil deren Porositätsprofile dieselben Dichten nutzen.)
        # ------------------------------------------------------------------
        # Mit MITTENTERMINIERUNG beginnt das Gitter am Pfostenrand: dort
        # sitzt eine Wand, kein Fluss, und das Membranprofil ist die
        # Ringform (s. _ring_static_shape). Ohne Pfosten ist r0 = 0 und
        # alles unten reduziert sich bitgleich auf den bisherigen Stand.
        N = self._FLD_N
        r0 = self.r_post
        dr = (self.a_bp - r0) / N
        r_c = r0 + (np.arange(N) + 0.5) * dr
        r_f = r0 + np.arange(N + 1) * dr
        self._fld_area = 2.0 * np.pi * r_c * dr           # Zellflächen [m^2]
        self._fld_phi = self._form(
            np.minimum((r_c / self.a_mem) ** 2, 1.0))
        self._fld_phi = np.maximum(self._fld_phi, 0.0) / self._phi_max
        self._fld_Sphi = float(np.sum(self._fld_phi * self._fld_area))
        # Geometriefaktor der lateralen Flächenleitwerte: Gface = 2*pi*r_f/dr*K
        # (Randflächen 0 = kein Fluss -> Neumann, innen die Pfostenwand)
        gg = np.zeros(N + 1)
        gg[1:N] = 2.0 * np.pi * r_f[1:N] / dr
        self._fld_gface_geom = gg
        self._fld_gedge_geom = 4.0 * np.pi * r_f[N] / dr
        self._fld_S_elec = np.pi * (self.a_bp**2 - r0**2)
        self._fld_N = N
        self._fld_r_c = r_c

        # Radiale Dichteverteilungen der Löcher (normiert: Σ dens·A = 1),
        # damit die Gesamt-Lochleitwerte erhalten bleiben. Jeder Lochkreis
        # wird als schmales Ringband um seinen Radius konzentriert (ohne
        # Lochkreis: gleichmäßig über die Elektrode) und mit seinem Anteil
        # an der Gesamt-Lochzahl gewichtet — ein einzelner Ring reproduziert
        # exakt das bisherige Ein-PCD-Verhalten.
        def _hole_density(rings, n_total, line=False):
            if n_total <= 0:
                return np.ones(N) / float(np.sum(self._fld_area))
            # line: schmalstes darstellbares Band (Liniensenke) — nur für
            # die Prüfung der Lochkreis-Darstellung (Gegenprobe 53)
            width = (1.5 * dr if line
                     else max(self._RING_BAND * self.a_bp, 1.5 * dr))
            dens = np.zeros(N)
            for cnt, r_pcd in rings:
                if cnt <= 0:
                    continue
                band = (np.ones(N) if r_pcd is None
                        else np.exp(-0.5 * ((r_c - r_pcd) / width) ** 2))
                dens += cnt * band / float(np.sum(band * self._fld_area))
            return dens / n_total

        self._fld_dens_th = _hole_density(self._th_rings, self.n_th)
        self._fld_dens_th_line = _hole_density(self._th_rings, self.n_th,
                                               line=True)
        self._fld_dens_bh = _hole_density(self._bh_rings, self.n_bh)

        # CLEARANCE-RING auf dem Feldgitter (s. __init__): Relief-Karte
        # für breite Ringe, Stub-Zelle für schmale. Die Loch-Mündungen im
        # Relief sehen dessen Spalt ÖRTLICH, je Zelle bzw. je Lochkreis
        # (s. _gap_field_2port; bis Gegenprobe 68 entlastete ein Flag
        # alle Mündungen, sobald eine im Relief lag).
        self._clr_relief, self._clr_stub_cell = self._clearance_on_grid(
            r_c, dr, r0)

        # LOCHKREISE ALS MAKROELEMENTE (Gegenprobe 60, s. _RING_MAKRO)
        self._lochband_layout(r_f, dr, r0, N)
        # RÜCKFALL (Gegenprobe 77): gibt es Lochkreise, aber kein Makro-
        # element (Mittelloch mit Pfosten, mehrere Mittellöcher, Lochkreis
        # über dem Pfosten, Band ohne Film, ohne SciPy), rechnet das 2D-Feld
        # sie als Gaußband mit Škvor-Zelle wie bis Gegenprobe 59 — das
        # überschätzte den Filmwiderstand großer Löcher um bis zu 60 %. Bis
        # hier stand der Grund nur in _fld_band_note; jetzt wird er
        # gemeldet (Code für die zweisprachige App, Text für die Warnung).
        self.band_rueckfall = None
        if (self.squeeze_model == "2d" and self._RING_MAKRO
                and self._fld_ring_groups and not self._fld_bands):
            self.band_rueckfall = self._BAND_GRUENDE.get(
                self._fld_band_note, "sonst")

        # Elektrodenrand in Modenkoordinate u = r^2/a_mem^2
        self._ub = min((self.a_bp / self.a_mem) ** 2, 1.0)

        # Porositätsprofile für die ELEKTROSTATIK auf der Modenkoordinate:
        # lokale Lochflächenanteile aus denselben radialen Dichten wie im
        # Feldmodell — damit sind Lochkreise (PCD) auch in Pull-in, Feder-
        # Erweichung, Wandlerkoeffizient und C0 konsistent berücksichtigt.
        # Ohne PCD ergeben sich exakt die bisherigen konstanten Anteile.
        # Mit Mittenterminierung beginnt die Elektrodenfläche am
        # Pfostenrand: unter dem Pfosten gibt es weder Luftspalt noch Feld.
        u_es = np.linspace(self.u_post, self._ub, 401)
        r_es = self.a_mem * np.sqrt(u_es)
        dth_es = np.interp(r_es, r_c, self._fld_dens_th)
        dbh_es = np.interp(r_es, r_c, self._fld_dens_bh)
        # Feldfreier Anteil (Durchbruch) und Blindloch-Anteil (Feldweg
        # g + Tiefe). Bei STUFENBOHRUNG zeigt die Stirnseite die WEITE
        # Senkung: nur der enge Kern ist feldfrei, der Senkungs-RING
        # wirkt wie ein Blindloch (gleiche Tiefe d_bh).
        p_th = self.n_th * np.pi * self.r_th**2 * dth_es
        p_bh = self.n_bh * np.pi * self.r_bh**2 * dbh_es
        if self.stepped:
            p_bh = p_bh + (self.n_th * np.pi
                           * (self.r_bh**2 - self.r_th**2) * dth_es)
        tot = p_th + p_bh
        scale = np.where(tot > 0.95, 0.95 / np.maximum(tot, 1e-30), 1.0)
        self._es_u = u_es
        # Modenprofil an denselben Stützstellen (Parabel bzw. Ringform der
        # wirksamen Membran), normiert auf 1 — die dynamische Modenform der
        # Kette.
        self._es_phi = self._form(u_es) / self._phi_max
        self._es_c_solid = 1.0 - tot * scale
        self._es_c_blind = p_bh * scale
        # Lochmündungen als (Feld je Loch, Lochdichte [1/m²] über u): das
        # Plattenfeld bis zum Lochgrund UND das Streufeld an der Lochkante
        # (Gegenprobe 83). Die Fläche der Öffnung fehlt in c_solid.
        arten = [(self.n_th, dth_es, dict(a=self.r_bh, d=self.d_bh,
                                          kern=self.r_th) if self.stepped
                  else dict(a=self.r_th)),
                 (self.n_bh, dbh_es, dict(a=self.r_bh, d=self.d_bh))]
        self._es_loecher = [
            (_Lochfeld(streufeld=self._STREUFELD, **mass), n * dichte * scale)
            for n, dichte, mass in arten if n > 0]
        # FREISTICH (Clearance-Ring, Mittenaussparung): dort liegt die
        # Elektrode um die Freistichtiefe t tiefer, das Feld sieht den
        # Spalt h + t (über Blindlöchern h + t + d). Bis Gegenprobe 70
        # rechnete die Elektrostatik im Freistich mit dem vollen Feld des
        # Spalts h — nur der Film sah ihn (Gegenprobe 71).
        self._es_t = self._freistich_tiefe(r_es)

        # ------------------------------------------------------------------
        # ELEKTROSTATIK: ELEKTRODENGEOMETRIE, ARBEITSPUNKT UND PULL-IN
        #
        # Die Backplate wirkt NICHT mit ihrer vollen Fläche als Elektrode:
        #   * in Bohrungen beträgt der Feldweg h + Tiefe >> h (Durchgangs-
        #     löcher: kein Boden), ihre Fläche trägt fast nichts,
        #   * aber an der Lochkante greift das Feld in die Öffnung hinein:
        #     je Loch rund ein bis zwei Spaltweiten Breite entlang des
        #     Umfangs (Streufeld, Gegenprobe 83, s. _Lochfeld).
        # Zusätzlich ist die elektrostatische Last VERTEILT und die Membran
        # am Rand eingespannt. Seit Gegenprobe 49 wird der statische
        # Arbeitspunkt als EXAKTE Randwertaufgabe gelöst (s. _static_setup):
        # konstante Spannung (der Bias-Widerstand hält U0 statisch fest;
        # das Luftpolster entweicht statisch durch die Löcher und trägt
        # NICHT),
        #     T·∇²w = (eps0 U0²/2)·∂C'/∂h,
        #     C'(h−w) = c_s/(h−w) + Σ Löcher n'·T(h−w)   [Kapazität/ε0].
        # PULL-IN ist der Faltpunkt dieses Lösungsasts. Die Feder-Erweichung
        # kommt aus dem linearisierten Operator am Arbeitspunkt; Kraft-
        # modulation und Ruhekapazität (Wandlerkoeffizient, C0) werden
        # über dem exakten Spaltprofil g(r) = h − w(r) integriert. Das
        # frühere Ein-Moden-Bild (Galerkin mit der statischen Form, k_gen =
        # S_eff²/C_A) war für kleine Lasten exakt, lag aber am Pull-in
        # Warrens Ā um +5.0 % (Kreis) bzw. +2.6 % (Ring) zu hoch.
        #
        # DUAL-BACKPLATES (Gegentakt): u_bias liegt an BEIDEN Spalten voll
        # an (Backplates auf ±U, Gesamtversorgung 2·U). Die statischen
        # Kräfte heben sich auf -> w0 = 0, die Erweichung beider Seiten
        # ADDIERT sich. Pull-in ist deshalb das Eigenwertkriterium am
        # Ruhespalt, nicht das Verschwinden eines Gleichgewichts — für die
        # volle, lochfreie Elektrode geschlossen Ā = j01²/4 = 1.4458, und
        # mit Warrens 0.789 der Einzel-Backplate
        #     U_PI(dual)/U_PI(single) = sqrt(1.4458/0.789) = 1.3537
        # (Ein-Moden-Bild: 1.3464, Gegenprobe 39). Der Gewinn kommt NICHT
        # aus einer kleineren Feldstärke, sondern allein daraus, dass die
        # Membran im Ruhepunkt bleibt.
        # ------------------------------------------------------------------
        self.phi_th = self.n_th * np.pi * self.r_th**2 / self.S_bp
        self.phi_bh = self.n_bh * np.pi * self.r_bh**2 / self.S_bp
        if self.stepped:
            # Senkungsringe der Stufenbohrungen zählen zur Blind-Stirnfläche
            self.phi_bh += (self.n_th * np.pi
                            * (self.r_bh**2 - self.r_th**2) / self.S_bp)
        if self.phi_th + self.phi_bh >= 0.9:
            raise ParameterFehler("loecher_flaeche")
        # generalisierte Steifigkeit zur Koordinate w0 (Maximalauslenkung):
        # E = (w0·S_eff)²/(2C_A)  ->  k_gen = S_eff²/C_A. Ohne Mitten-
        # terminierung ist S_eff = S/2, also S²/(4C_A). Seit Gegenprobe 49
        # trägt sie den Arbeitspunkt nicht mehr (das tut die exakte
        # Randwertaufgabe), bleibt aber die Referenz des Ein-Moden-Bilds.
        self._k_gen = self.S_eff_mem**2 / self.C_A_mem

        # EXAKTER ARBEITSPUNKT (Gegenprobe 49, s. _static_setup)
        self._static_setup()
        self._st_branch_cache = None
        st = self._st
        lam_b = EPS0 * self.u_bias**2
        if self.architecture == "dual":
            # Gegentakt: statisch symmetrisch (w0 = 0), beide Spalte
            # erweichen; Pull-in = Eigenwertkriterium am Ruhespalt
            lam_pi = self._st_dual_pullin_lambda()
            w_st = np.zeros(st["u"].size)
            soft = lam_b * 2.0 * self._es_feld(st["h0"], st)[2]
            stable = lam_b < lam_pi
        else:
            lam_pi = self._st_branch()[1]
            if lam_b <= 0.0:
                w_st = np.zeros(st["u"].size)
            else:
                w_st = self._st_equilibrium(lam_b)
            stable = w_st is not None
            soft = self._st_system(w_st, lam_b)[3] if stable else None
        self.U_pullin = (float(np.sqrt(lam_pi / EPS0))
                         if np.isfinite(lam_pi) else float("inf"))
        if not stable:
            raise ParameterFehler("pullin", u=self.U_pullin)
        self._w_static = w_st
        self._st_soft = soft
        self.w0_static = float(np.max(w_st))       # MAXIMALE Auslenkung
        self.h_min_static = self.h_gap - self.w0_static  # engster Restspalt

        # Kleinsignal-Nachgiebigkeit aus dem LINEARISIERTEN Operator. Das
        # Verhältnis zweier Lösungen desselben diskreten Systems kürzt den
        # Diskretisierungsfehler heraus: ohne Bias ist es exakt 1.
        C_st0 = self._st_compliance(np.zeros_like(soft))
        C_st1 = self._st_compliance(soft)
        if not (np.isfinite(C_st1) and C_st1 > 0.0):
            raise ParameterFehler("pullin_feder")
        self.C_A_eff = self.C_A_mem * C_st1 / C_st0
        # relative Steifigkeitsreduktion durch die Vorspannung (Diagnose)
        self.softening_ratio = 1.0 - self.C_A_mem / self.C_A_eff
        # statische Auslenkung auf dem Elektrodengitter der Integrale
        self._es_w = np.interp(self._es_u, st["u"], w_st)

        # FOLIENVERLUST (Gegenprobe 61). Die DOMINANTE Dämpfung der Membran
        # kommt aus dem Spaltfilm (Spalt-Zweitor bzw. 2D-Feld; Gegenprobe 31
        # hat die frühere Doppelzählung in der Membranimpedanz entfernt).
        # Hier bleibt der Materialverlust der Folie, s. _folienverlust:
        # wirksamer Verlustfaktor η_m je Mode, hysteretisch auf der
        # MECHANISCHEN Steifigkeit (die elektrostatische Erweichung ist
        # verlustfrei). Bis Gegenprobe 60 stand hier R = √(M/C)/Q mit
        # Q = 100 als numerischer Boden, im 3D-Löser dagegen ein mit ω
        # wachsender Massenverlust — beides ohne physikalische Grundlage.
        self._folie_eta = self._folienverlust()
        self.eta_membrane = float(self._folie_eta[0])
        # GÜLTIGKEIT DER RANDSCHICHT (Gegenprobe 62): die wirksame Membran
        # gegen den exakten Eigenwert der Platte unter Zug bei derselben
        # Spannung (aus _folienverlust). Der Rest ist die Plattendispersion
        # im Innern, ≈ z1²λ²/2; über _RAND_GRENZE ist die Folie zu
        # biegesteif für das Membranbild, und das soll man erfahren.
        # Ohne Randschicht (_RANDSCHICHT = False, nur für Vergleiche mit
        # reinen Membranmodellen) ist das die Membran gegen die Platte, also
        # ≈ −λ — bewusst gewählt, deshalb ohne Warnung.
        f_pl = float(self._platte_f[0])
        self.rand_abweichung = (
            float(self._wirk["z1"] / self._z1_geo / f_pl - 1.0)
            if np.isfinite(f_pl) else 0.0)
        if (self._RANDSCHICHT
                and abs(self.rand_abweichung) > self._RAND_GRENZE):
            lam_ph = np.sqrt(self._D_plate / self._T_mech) / self.a_mem
            warnings.warn(
                f"Biegesteife Folie: λ = √(D/(T·a²)) = {lam_ph:.3f}. Die "
                f"Membran mit Randschicht "
                f"(wirksamer Radius a − √(D/T)) verfehlt die Grundfrequenz "
                f"der eingespannten Platte unter Zug um "
                f"{100.0 * self.rand_abweichung:+.1f} %; Form, Moden und "
                f"Nachgiebigkeit sind entsprechend unsicher.",
                UserWarning, stacklevel=3)

        # ------------------------------------------------------------------
        # WANDLERKOEFFIZIENT UND RUHEKAPAZITÄT AM ARBEITSPUNKT
        # Betrieb mit konstanter Ladung (hochohmig): e = U0 * dC/C0.
        # Membranmode w = dw*phi(r) moduliert die Kapazität:
        #     dC = eps0 * I_F(w0) * dw,   I_F = Int phi/g(r)^2 dS
        # (gleiches Integral wie die Kraft). Mit dw = V_disp/S_eff
        # (S_eff = S·m1, wirksame Fläche der Mode) folgt
        #     e = Theta * V_disp,  Theta = U0 eps0 I_F / (S_eff * C0),
        # für die Parabel (m1 = 1/2) Theta = 2 U0 eps0 I_F / (S * C0). Bis
        # Gegenprobe 54 stand hier auch mit Mittenterminierung 2/S — bei
        # der Ringmembran ist m1 > 1/2 (1 mm Pfosten auf 26 mm: 0.620), die
        # Spannung lag um 2·m1 zu hoch (+1.9 dB).
        # Grenzfall w0=0, keine Löcher: Theta = U0/(h*S) * (2 - (b/a)^2) —
        # die frühere Flächengewichtung kappa. Die Lochporosität kürzt
        # sich in erster Ordnung (dC und C0 skalieren gleich), Blindlöcher
        # senken C0 geringfügig. Nur die ECHTE Dual-Backplate arbeitet im
        # Gegentakt (beide Seiten polarisiert, addiert bei w0 = 0 exakt
        # Faktor 2). Die K67-Doppelmembran (dual_diaphragm) ist im Nieren-
        # modus dagegen NUR frontseitig polarisiert — die Rückmembran liegt
        # auf Backplate-Potential und trägt weder zur Wandlung noch zur
        # Ruhekapazität bei (wie 'single'). Streu-/Kabelkapazität und
        # Verstärkerlast sind nicht modelliert (Leerlauf an der Kapsel).
        # ------------------------------------------------------------------
        theta = 0.0
        C0_rear = None
        signs = (+1.0, -1.0) if self.architecture == "dual" else (+1.0,)
        for sign in signs:
            # exaktes statisches Profil (Gegenprobe 49); bei 'dual' null
            I_F, _, I_C = self._electrode_integrals(profile=sign * self._es_w)
            C0 = EPS0 * I_C
            if C0_rear is None:
                C0_rear = C0
            theta += ((1.0 / self._phi_m1) * self.u_bias * EPS0 * I_F
                      / (self.S_mem * C0))
        self.C_elec_0 = C0_rear   # Ruhekapazität der (hinteren) Backplate
        self._theta = theta

        # ------------------------------------------------------------------
        # RÜCKWIRKUNG DES ARBEITSPUNKTS AUF DEN SPALTFILM
        # Die polarisierte (Front-)Membran ist statisch zur Backplate hin
        # durchgebogen — ihr wirksamer Filmspalt ist kleiner (flächen-
        # gemittelt über die Elektrode: <phi> = 1 - ub/2). Wegen der
        # h³-Abhängigkeit des Filmwiderstands bricht das bei der Doppel-
        # membran-Bauform die Front/Rück-Symmetrie und koppelt die
        # Polarisationsspannung in REALISTISCHEM Maß an die Richt-
        # charakteristik. Bei 'dual' (beidseitig polarisiert) ist w0 = 0.
        # Seit Gegenprobe 49 das Flächenmittel des EXAKTEN Profils.
        # ------------------------------------------------------------------
        span_es = self._es_u[-1] - self._es_u[0]
        sag = (float(np.trapezoid(self._es_w, self._es_u)) / span_es
               if span_es > 0.0 else 0.0)
        self.h_gap_front = max(self.h_gap - sag, 0.05 * self.h_gap)
        # normierte statische FORM auf dem 2D-Feldgitter (Spaltprofil der
        # polarisierten Seite, s. _gap_field_2port); ohne Bias die Mode
        if self.w0_static > 0.0:
            self._fld_sag_shape = np.interp(
                np.minimum((self._fld_r_c / self.a_mem) ** 2, 1.0),
                st["u"], w_st) / self.w0_static
        else:
            self._fld_sag_shape = self._fld_phi.copy()

        # ------------------------------------------------------------------
        # LUFTSPALT: SQUEEZE-FILM-WIDERSTAND NACH ŠKVOR
        # Die Luft im dünnen Spalt muss beim Schwingen der Membran lateral
        # zu den Durchgangslöchern strömen (Poiseuille-Strömung zwischen
        # Platten). Mit dem Lochflächenanteil q = n * r_h^2 / a_bp^2 gilt
        # (Škvor 1967, Standardformel der Mikrofon-/MEMS-Literatur):
        #     R_gap = 12*mu / (n * pi * h^3) * B(q)
        #     B(q)  = q/2 - q^2/8 - ln(q)/4 - 3/8
        # Bemerkenswert: R_gap hängt nicht vom Zellradius ab, nur von h und q.
        # Die (kleine) Masse der lateral bewegten Spaltluft wird vernachlässigt.
        # ------------------------------------------------------------------
        if self.n_th > 0:
            # ERWEITERUNG der Škvor-Formel: auch BLINDLÖCHER wirken im
            # Spaltfilm als verteilte Druck-Sammelstellen — die laterale
            # Strömung muss nur bis zur nächstgelegenen Bohrung laufen
            # (gleich welcher Art), nicht über die ganze Platte zu den
            # wenigen Durchgangslöchern. Der wirksame Squeeze-Film-
            # Widerstand wird daher mit ALLEN Bohrungen als Senken
            # gebildet (n_drain, q_drain). Ohne Blindlöcher fällt die
            # Formel auf das klassische Škvor-Ergebnis zurück.
            # Filmseitige Senkenöffnungen: bei STUFENBOHRUNG ist jede
            # Öffnung die weite Senkung (der enge Kern liegt am Grund) —
            # jede Stufenbohrung zählt als EINE Senke mit Radius r_bh.
            if self.stepped:
                q = (self.n_th + self.n_bh) * self.r_bh**2 / self.a_bp**2
            else:
                q = (self.n_th * self.r_th**2
                     + self.n_bh * self.r_bh**2) / self.a_bp**2
            if not (0.0 < q < 1.0):
                raise ParameterFehler("lochanteil", q=q)
            self._q_drain = q
            # R_A_gap ist der Škvor-Widerstand für KOLBEN-Antrieb mit allen
            # Bohrungen als Senken. Die Signalkette nutzt ihn seit
            # Gegenprobe 79 nicht mehr (1D und 2D rechnen das Spaltfeld
            # mit der Grundmode, Durchfluss und Aufnahme getrennt, und
            # mit der Randumgehung bei a_bp < a_mem); er bleibt als
            # Kennwert (Diagnose, Gegenproben 8 und 31) und für die
            # Kolben-Kette ohne SciPy (_FILM_1D_FELD).
            self.R_A_gap = self._skvor_R(self.h_gap)          # nominal
            # wirksamer Widerstand der polarisierten (Front-)Seite mit
            # statisch verkleinertem Spalt
            self.R_A_gap_front = self._skvor_R(self.h_gap_front)
            if self.ring_vent_w > 0.0:
                # Randspalt als ZUSÄTZLICHE Senke am Plattenrand: für die
                # Membran-Grundmodendämpfung liegen beide Abflusswege
                # parallel (Löcher-Škvor || Rand-Poiseuille).
                self.R_A_gap = 1.0 / (1.0 / self.R_A_gap
                                      + 1.0 / self._edge_R(self.h_gap))
                self.R_A_gap_front = 1.0 / (
                    1.0 / self.R_A_gap_front
                    + 1.0 / self._edge_R(self.h_gap_front))
        elif self.ring_vent_w > 0.0:
            # REIN RANDBELÜFTETE Platte (B&K-Bauform ohne Bohrungen):
            # die Spaltluft strömt radial zum offenen Plattenrand. Für
            # gleichförmigen Kolbenantrieb (dieselbe Konvention wie
            # Škvor) folgt aus der radialen Poiseuille-Strömung
            #     dp/dr = -12·mu·Q(r)/(2·pi·r·h³),  Q(r) = Q·r²/a²
            # das flächengemittelte Ergebnis R_edge = 3·mu/(2·pi·h³) —
            # wie bei Škvor unabhängig vom Plattenradius.
            self.R_A_gap = self._edge_R(self.h_gap)
            self.R_A_gap_front = self._edge_R(self.h_gap_front)
        else:
            # Geschlossene Backplate: es existiert kein Strömungspfad zu
            # Löchern, also auch keine laterale Škvor-Strömung (die Formel
            # divergiert für q -> 0). Das Spaltvolumen wirkt als reine
            # Nachgiebigkeit direkt an der Membran.
            self.R_A_gap = None
            self.R_A_gap_front = None

        # ------------------------------------------------------------------
        # MÜNDUNGS-WECHSELWIRKUNG IM LOCHARRAY (Fok/Melling)
        # Die Flansch-Mündungskorrektur 0.85·r gilt für die EINSAME
        # Mündung. Sitzen viele Mündungen dicht beieinander (Locharray auf
        # der Backplate/Rückplatte), überlappen ihre Nahfelder und die
        # mitschwingende Masse sinkt. Klassische Korrektur (Fok 1941;
        # Polynomform nach Melling 1973, gültig für quadratische/hexagonale
        # Gitter bis xi ~ 0.5):
        #     delta_L = 0.85·r · F(xi),   xi = r / r_Zelle,
        #     r_Zelle = sqrt(S_Platte / (n·pi))   (Fläche je Loch)
        #     F(xi) = 1 − 1.4092·xi + 0.33818·xi³ + 0.06793·xi⁵
        #             − 0.02287·xi⁶ + 0.03015·xi⁷ − 0.01641·xi⁸
        # Angewandt NUR auf die array-seitigen Mündungen der Durchgangs-
        # löcher (Portseite) und der Rückplattenlöcher — die filmseitigen
        # Mündungen behalten ihre Konvention (die Zell-/Škvor-Ausbreitung
        # deckt die laterale Zuströmung dort ab, die Umlenkung in die
        # Bohrung die Spalt-Mündung, Gegenprobe 67). Die Einlassringe der
        # Hohlraumwand bleiben unkorrigiert: für eine einzelne Lochreihe
        # auf einem Zylindermantel ist die Gitterprämisse des Fok-Polynoms
        # nicht erfüllt (dokumentierte Näherung).
        # ------------------------------------------------------------------
        def _fok_factor(r_hole, n, S_plate):
            if n < 1 or r_hole <= 0.0 or S_plate <= 0.0:
                return 1.0
            xi = min(r_hole * np.sqrt(n * np.pi / S_plate), 0.9)
            F = (1.0 - 1.4092 * xi + 0.33818 * xi**3 + 0.06793 * xi**5
                 - 0.02287 * xi**6 + 0.03015 * xi**7 - 0.01641 * xi**8)
            return float(np.clip(F, 0.3, 1.0))

        self._fok_th = _fok_factor(self.r_th, self.n_th, self.S_bp)
        self._fok_rp = _fok_factor(self.r_rp, self.n_rp, self.S_bp)

        # ------------------------------------------------------------------
        # NACHGIEBIGKEIT DES SPALTVOLUMENS
        # Der Spalt ist dünner als die thermische Grenzschicht
        # (delta_t ~ 0.1 mm bei 1 kHz) -> Kompression verläuft ISOTHERM:
        #     C_gap = V / P_atm      (statt adiabatisch V/(rho0*c^2))
        # ------------------------------------------------------------------
        V_gap = self.S_bp * self.h_gap
        self.C_A_gap = V_gap / P_ATM

        # Blindloch-Volumen: Bohrungen im mm-Maßstab sind DEUTLICH weiter
        # als die thermische Grenzschicht (~0.07 mm bei 1 kHz) — die
        # Kompression verläuft ADIABATISCH, C = V/(rho0*c^2). (Isotherm
        # wie im Membranspalt würde die Nachgiebigkeit um den Faktor
        # gamma = 1.4 überschätzen.)
        V_blind = self.n_bh * np.pi * self.r_bh**2 * self.d_bh
        self.C_A_blind = (V_blind / (RHO0 * C_AIR**2)
                          if self.n_bh > 0 else 0.0)
        # Senkungsvolumina der Stufenbohrungen (ebenfalls adiabatisch);
        # sie shunten wie Blindlöcher an der Membranseite des Spalts,
        # während der enge Kern den Serien-Durchgang bildet.
        if self.stepped:
            V_cb = self.n_th * np.pi * self.r_bh**2 * self.d_bh
            self.C_A_cb = V_cb / (RHO0 * C_AIR**2)
        else:
            self.C_A_cb = 0.0

        # ------------------------------------------------------------------
        # ZWISCHENSPALT DER K67-BAUFORM ("dual_diaphragm")
        # Dünne Luftschicht (Spacer, ~50 µm) zwischen den beiden Backplate-
        # Hälften. Die Strömung tritt durch die Kerne der einen Hälfte ein
        # und durch die der anderen aus. Den Querweg dazwischen rechnen 1D
        # und 2D seit Gegenprobe 76 aus den Kernlagen (_zwischenspalt_zellen):
        # je Hälfte die Engstelle vom Kern zum Mitteldruck,
        #     R_i = 12·mu·β_i / (n_th·pi·h_c^3),
        # dazwischen das isotherm nachgiebige Schichtvolumen. Bis dahin war
        # β die Škvor-Zelle B(q) (2D) bzw. die halbe (1D: zusammen nur
        # B(q), Faktor 2 zu wenig) — an der K67 26 bzw. 63 % unter dem
        # Querweg aus den Kernlagen.
        # ------------------------------------------------------------------
        self.zwischenspalt_befund = {}
        if (self.architecture == "dual_diaphragm" and self.n_th > 0
                and self.h_center > 0):
            b1, b2, self.zwischenspalt_befund = self._zwischenspalt_zellen()
            self._beta_center = (b1, b2)
            self.R_A_center = (12.0 * MU_AIR
                               / (self.n_th * np.pi * self.h_center**3)
                               * (b1 + b2))
            self.C_A_center = self.S_bp * self.h_center / P_ATM
        else:
            # h_center = 0: einteilige durchbohrte Mittelelektrode —
            # kein lateraler Strömungswiderstand, kein Zwischenvolumen
            self._beta_center = (0.0, 0.0)
            self.R_A_center = 0.0
            self.C_A_center = 0.0

        # ------------------------------------------------------------------
        # SPACER + MASSIVE RÜCKPLATTE (K103-BAUFORM)
        # Dünne Luftschicht (Distanzring) zwischen Backplate-Rückseite und
        # einer massiven, gelochten Rückplatte — wie beim K103 (TLM 103):
        # K87-artige Front, die Rückseite ist statt einer Rückmembran durch
        # eine Platte abgeschlossen. Die Strömung tritt durch die
        # Durchgangslöcher der Backplate in den Spacer ein und durch die
        # Löcher der Rückplatte aus. Jede Seite trägt ihre Engstelle vom
        # Loch zum Mitteldruck des Films, mit dem eigenen Lochmuster
        # (Lochzahlen/-radien beider Platten dürfen sich unterscheiden):
        #     R_Seite = 12*mu*B(q) / (n * pi * h_sp^3),  q = n*r^2/a_bp^2
        # Die Lage der Rückplattenlöcher ist nicht bekannt; die volle
        # Škvor-Zelle je Seite ist der Querweg bei UNKORRELIERTER Lage auf
        # gleichmäßigen Zellen (Gegenprobe 76: an der K103-Vorlage geben
        # Zufallslagen im Mittel 32 % mehr, versetzte Raster mehr). Bis
        # Gegenprobe 76 stand hier die HALBE Zelle — die Hälfte des
        # Ausbreitungswiderstands, den jedes Loch mindestens hat; so wenig
        # gäbe nur eine nahezu fluchtende Lage.
        # Das Schichtvolumen wirkt als (thermisch relaxierende) Shunt-
        # Nachgiebigkeit, s. _film_compliance_Y.
        # ------------------------------------------------------------------
        def _skvor_seite(n, r_hole, h_film):
            q = min(n * r_hole**2 / self.a_bp**2, 1.0) if n > 0 else 0.0
            if n == 0 or q <= 0.0 or q >= 1.0:
                return 0.0     # keine/berührende Löcher: keine Engstelle
            B_q = max(q / 2.0 - q**2 / 8.0 - np.log(q) / 4.0 - 3.0 / 8.0,
                      0.0)
            return 12.0 * MU_AIR / (n * np.pi * h_film**3) * B_q

        if self.h_sp > 0.0:
            self.R_A_sp_in = _skvor_seite(self.n_th, self.r_th, self.h_sp)
            self.R_A_sp_out = _skvor_seite(self.n_rp, self.r_rp, self.h_sp)
        else:
            self.R_A_sp_in = 0.0
            self.R_A_sp_out = 0.0

        # Ist hinter Spacer/Rückplatte nichts mehr konfiguriert, münden die
        # Rückplattenlöcher direkt ins rückwärtige Schallfeld (K103-Fall).
        self._rear_tail_empty = (self.l_delay <= 0.0 and self.l_cav <= 0.0
                                 and (self.n_ch == 0 or self.r_ch <= 0.0))
        self._plate_vents = (self.rear_network_enabled
                             and self.architecture != "dual_diaphragm"
                             and self.t_rp > 0.0 and self.n_rp > 0
                             and self._rear_tail_empty)

        # Ist die Rückseite akustisch offen (Gradientenempfänger)?
        # Durchgangslöcher UND Randspalt sind die Wege durch die Platte:
        if self.n_th == 0 and self.ring_vent_w == 0.0:
            # Backplate geschlossen -> hermetisch dicht, unabhängig von
            # allem, was dahinter montiert ist.
            self.rear_open = False
        elif self.architecture == "dual_diaphragm":
            # K67-Bauform: die passive Rückmembran überträgt rückwärtigen
            # Schall immer; Laufzeitglied/Hohlraum existieren nicht.
            self.rear_open = True
        elif not self.rear_network_enabled:
            # Keine rückwärtige Baugruppe: die Durchgangslöcher münden
            # direkt ins rückwärtige Schallfeld.
            self.rear_open = True
        elif self.t_rp > 0.0 and self.n_rp == 0:
            # Massive Rückplatte ohne Löcher: verschließt die Rückseite
            # unmittelbar hinter Backplate/Spacer — Druckempfänger.
            self.rear_open = False
        elif self._plate_vents:
            # Rückplattenlöcher münden direkt ins Schallfeld (K103-Fall).
            self.rear_open = True
        else:
            # Baugruppe vorhanden: offen nur über deren Einlasslöcher.
            self.rear_open = self.n_ch > 0 and self.r_ch > 0

        # ------------------------------------------------------------------
        # ÄUSSERE WEGDIFFERENZ FÜR DIE RICHTWIRKUNG
        # Eine ebene Welle aus Richtung theta erreicht die rückwärtigen
        # Einlasslöcher um  dt = d_ext * cos(theta) / c  später als die
        # Membranvorderseite. d_ext = axialer Abstand Vorderseite ->
        # Rückeinlass (Beugung um den Kapselkörper wird in dieser
        # 1.-Ordnung-Näherung vernachlässigt).
        # ------------------------------------------------------------------
        if self.architecture == "dual_diaphragm":
            # K67-Bauform: rückwärtiger Einlass = Rückmembran
            d_ax = 2.0 * (self.h_gap + self.t_bp) + self.h_center
        else:
            d_ax = self.h_gap + self.t_bp
            if self.rear_network_enabled:
                # Spacer + Rückplatte verschieben den Rückeinlass nach
                # hinten; münden die Plattenlöcher direkt (K103-Fall),
                # endet der Weg dort.
                d_ax += self.h_sp + self.t_rp
                if not self._plate_vents:
                    d_ax += self.l_delay
                    if self.cavity_hole_position == "circumference":
                        d_ax += self.x_ch
                    else:
                        d_ax += self.l_cav + self.t_cav_wall
        # axiale Einbautiefe der rückwärtigen Einlässe (für die Beugung)
        self.d_rear_ax = d_ax
        d = d_ax
        if self.architecture == "dual":
            # vordere Backplate verschiebt den vorderen Einlass nach vorn
            d += self.h_gap + self.t_bp
        # EXTERNE FRONT-RÜCK-DISTANZ der Doppelmembran-Scheibe
        # ----------------------------------------------------------------
        # d_ext ist die EHRLICHE GEOMETRISCHE Wegdifferenz einer ebenen
        # Welle zwischen Vorder- und Rückmembranfläche: axiale Tiefe der
        # Elektrodenbaugruppe (d_ax) plus der Rücksprung beider Membranen
        # hinter die Klemmringe (2 · clamp_ring_thickness). KEIN gefitteter
        # Beugungszuschlag. Die Nierennull entsteht, wenn die INTERNE
        # akustische Laufzeit des Phasenschieber-Netzwerks (Bohrungen,
        # Spaltfilme, Spacer — sie fällt seit der Port-Tausch-Korrektur in
        # _abcd_reverse aus den physikalischen Parametern) diese externe
        # Laufzeit d_ext/c trifft. Nur Doppelmembran-Bauform;
        # Einzel-/Dual-Backplate behalten ihren Rückeinlass.
        if self.architecture == "dual_diaphragm":
            d += 2.0 * self.clamp_ring_thickness
        self.d_ext = d
        # Auch der Rückeinlass der K67-Bauform (Rückmembran) wird in der
        # Beugungsrechnung als Ring bei seiner axialen Einbautiefe
        # modelliert: die Kapsel ist eine dünne Scheibe, deren Rückseite
        # nur d_rear_ax (~6 mm) hinter der Front liegt — eine Kalotte am
        # hinteren Kugelpol würde den effektiven Außenweg auf ~3*R_body
        # aufblähen und die Richtwirkung zerstören.

        # ------------------------------------------------------------------
        # ERSATZ-GEHÄUSE FÜR DIE BEUGUNGSRECHNUNG (starre Kugel)
        # Der Kapselkörper wird für Druckstau/Abschattung als starre Kugel
        # mit Radius R_body modelliert. Die Membran liegt als Kalotte am
        # vorderen Pol (Halbwinkel aus a_mem), die rückwärtigen Einlässe
        # als Ring beim Polarwinkel ihrer axialen Einbautiefe.
        # ------------------------------------------------------------------
        if self.body_diameter is None:
            self.R_body = 1.2 * max(self.a_mem, self.a_bp)
        else:
            self.R_body = 0.5 * self.body_diameter
            if self.R_body < max(self.a_mem, self.a_bp):
                raise ParameterFehler("gehaeuse")
        # cos des Kalotten-Halbwinkels der Membran
        self._cap_cos = float(np.cos(np.arcsin(
            min(self.a_mem / self.R_body, 1.0))))
        # cos des Ring-Polarwinkels der rückwärtigen Einlässe; liegt die
        # Einbautiefe hinter dem Kugeläquivalent, wird auf den hinteren
        # Pol geklammert.
        #
        # GEMESSEN AB DEM VORDEREN EINLASS, also ab der Kalotte am
        # vorderen Pol — und das ist d_ext, nicht d_rear_ax. Bei EINER
        # Backplate sind beide gleich (die Membran IST der vordere
        # Einlass); bei ZWEI symmetrischen Backplates liegt der vordere
        # Einlass um Spalt + Plattendicke weiter vorn, und genau darum
        # ist d_ext um diesen Betrag größer. Mit d_ext ist der Ring auch
        # mit der beugungsfreien Rechnung konsistent, die den Rückdruck
        # als exp(-j·k·d_ext·cosθ) ansetzt (Gegenprobe 44 g).
        self._ring_cos = float(np.clip(
            (self.R_body - self.d_ext) / self.R_body, -1.0, 1.0))

        # ------------------------------------------------------------------
        # KÖRPERMODELL FÜR DIE BEUGUNG
        # 'sphere' (Standard) und 'spheroid' sind Ersatzkörper für den
        # AXIALEN Front-Rück-Transfer der Doppelmembran-Bauform. 'bem'
        # rechnet dagegen die reale Kontur und liefert damit auch den
        # absoluten FRONTFAKTOR der flachen Stirnfläche — der ist auch für
        # eine Ein-Membran-Kapsel die eigentlich interessante Größe, weil
        # die Kugelkalotte dort systematisch falsch liegt
        # (s. _bem_axial_fields und Gegenprobe 41). Ist die Kapsel
        # rückseitig offen, kommt der Druck am Rückeinlass aus demselben
        # Lösungsgang (_bem_rear_inlet_weights, Gegenprobe 44).
        # Kopflänge: bei der Doppelmembran spannen die beiden Membranen
        # die Stirnflächen auf, also d_ext; sonst ist sie eine eigene
        # Geometrieangabe (body_length).
        # ------------------------------------------------------------------
        self._bem_head_len = self.d_ext
        if self.axial_body_model == "spheroid":
            if self.architecture != "dual_diaphragm":
                raise ParameterFehler("sphaeroid_bauform")
        elif self.axial_body_model == "bem":
            if self.architecture != "dual_diaphragm":
                # GRADIENTENEMPFÄNGER: der rückwärtige Einlass hat seit
                # Gegenprobe 44 einen eigenen Patch auf der Kontur
                # (Stirnfläche oder Mantel, je nach cavity_hole_position).
                # Der Fall ist damit gerechnet statt gesperrt — was bleibt,
                # ist eine Modellgrenze und deshalb eine Warnung: die
                # Kontur ist ein glatter Zylinder, sie kennt weder Korb
                # noch Kapselgitter, und der Bohrungskranz wird als
                # idealer Ring bei seiner Einbautiefe angesetzt.
                if self.body_length is None:
                    raise ParameterFehler("bem_laenge_fehlt")
                self._bem_head_len = self.body_length
                if self.rear_open:
                    # Tiefe ab der Stirnfläche = vorderer Einlass, also
                    # d_ext (s. _bem_rear_inlet_weights).
                    if self.cavity_hole_position == "end":
                        wo = "in die hintere Stirnfläche"
                        stimmig = (abs(self.d_ext - self.body_length)
                                   <= 0.25 * self.d_ext)
                        warum = ("bei 'end' münden die Löcher am "
                                 "Hohlraumende, also MUSS body_length "
                                 "ungefähr d_ext sein")
                    else:
                        wo = "als Bohrungskranz in den Mantel"
                        stimmig = self.body_length > self.d_ext
                        warum = ("bei 'circumference' münden die Löcher "
                                 "radial, also MUSS body_length größer "
                                 "als d_ext sein; sonst wird der Ring "
                                 "auf die hintere Stirnfläche geklemmt")
                    hinweis = (
                        f"axial_body_model='bem' mit offener Rückseite: der "
                        f"rückwärtige Einlass wird {wo} gelegt, "
                        f"d_ext = {self.d_ext * 1e3:.1f} mm hinter dem "
                        f"vorderen Einlass (Gegenprobe 44). Die Kontur ist "
                        f"ein glatter Zylinder — Korb, Kapselgitter und "
                        f"die endliche Lochteilung sind darin nicht "
                        f"enthalten."
                    )
                    if not stimmig:
                        hinweis += (
                            f" ACHTUNG: body_length = "
                            f"{self.body_length * 1e3:.1f} mm passt nicht "
                            f"dazu ({warum})."
                        )
                    warnings.warn(hinweis, UserWarning, stacklevel=2)
            elif self.body_length is not None:
                raise ParameterFehler("koerperlaenge_doppel")
        if self.axial_body_model == "bem" and self._bem_head_len < 2.0e-3:
            # Verrundung und Elementlänge skalieren mit dem Körper
            # (s. _bem_geometry), darunter wird die Scheibe aber so dünn,
            # dass die m=0-Kollokation auf dem Mantel entartet.
            raise ParameterFehler("bem_kontur", l=self._bem_head_len * 1e3)
        if self.axial_body_model == "spheroid":
            if 0.5 * self.d_ext >= 0.98 * self.R_body:
                raise ParameterFehler(
                    "sphaeroid_halbachse", d=0.5 * self.d_ext * 1e3,
                    r=self.R_body * 1e3)

        # 3D-Löser: Gitter-/Lochgeometrie einmalig aufbauen
        if self.squeeze_model == "3d":
            self._build_3d_geometry()
        elif self.n_th > 0 or self.ring_vent_w > 0.0:
            # HOMOGENISIERUNGSGRENZE (Gegenproben 48/53): 1D/2D verschmieren
            # die Löcher. Liegt die Grenze im Hörband, wird gerechnet,
            # aber gewarnt — der 3D-Löser löst den Fall auf.
            lim = self.homogenization_limit()
            if lim["f_limit"] < self._F_BAND_TOP and lim["cause"] == "ring":
                film = ("den Film rechnet das 2D-Feld dort exakt "
                        "(Makroelement), aber"
                        if self.squeeze_model == "2d" and self._fld_bands
                        else "das Modell fasst die Lochkreise nur pauschal, "
                        "und")
                warnings.warn(
                    f"squeeze_model='{self.squeeze_model}': die Lochkreis-"
                    f"Darstellung ist oberhalb von etwa "
                    f"{lim['f_ring'] / 1e3:.2f} kHz nicht belastbar. Um "
                    f"die Lochkreise ändert sich der Spaltdruck radial "
                    f"stark; {film} die Membran schwingt in EINER festen "
                    f"Form und folgt diesem Druckfeld nicht. Angezeigt wird "
                    f"das über die Banddarstellung: ab dort hängt sie um "
                    f"mehr als {self._RING_REPR_DB:.1f} dB von der Band"
                    f"breite ab. Gegen den 3D-Löser erreicht die Abweichung "
                    f"danach 1 dB und mehr (Gegenproben 53, 60). Für diesen "
                    f"Bereich squeeze_model='3d' verwenden.",
                    UserWarning, stacklevel=3)
            elif lim["f_hom"] < self._F_BAND_TOP:
                warnings.warn(
                    f"squeeze_model='{self.squeeze_model}': das Lochbild "
                    f"ist für die Homogenisierung zu spärlich — lochfreie "
                    f"Bereiche bis {lim['rho'] * 1e3:.1f} mm Abstand zur "
                    f"nächsten Durchgangsbohrung. Oberhalb von etwa "
                    f"{lim['f_hom'] / 1e3:.1f} kHz beult sich die Membran "
                    f"über diesen Bereichen örtlich aus, was 1D/2D nicht "
                    f"abbilden; die Abweichung gegen den 3D-Löser kann "
                    f"dort 1 dB übersteigen, bei sehr spärlichen Lochbildern "
                    f"10 dB (Gegenprobe 48). Für diesen Bereich "
                    f"squeeze_model='3d' verwenden.",
                    UserWarning, stacklevel=3)

    # ======================================================================
    # Spaltfilm-Grundgrößen
    # ======================================================================
    def _skvor_R(self, h_film):
        """Škvor-Squeeze-Film-Widerstand für die Spalthöhe ``h_film``.

        Alle Bohrungen (Durchgang + Blind) zählen als Senken; s. Kommentar
        in :meth:`_derive_parameters` (dort wird auch der Lochflächen-
        anteil q bestimmt — bei Stufenbohrung mit den weiten Senkungs-
        öffnungen). Der Spalt der polarisierten Seite ist durch die
        statische Durchbiegung kleiner -> größeres R (h³!).
        """
        n_drain = self.n_th + self.n_bh
        q = self._q_drain
        B_q = q / 2.0 - q**2 / 8.0 - np.log(q) / 4.0 - 3.0 / 8.0
        return 12.0 * MU_AIR / (n_drain * np.pi * h_film**3) * B_q

    @staticmethod
    def _edge_R(h_film):
        """Squeeze-Film-Widerstand einer RANDBELÜFTETEN Platte.

        Radiale Poiseuille-Strömung der Spaltluft zum offenen Rand bei
        gleichförmigem Kolbenantrieb (gleiche Konvention wie Škvor):
        R_edge = 3·mu/(2·pi·h³), unabhängig vom Plattenradius. Herleitung
        s. Kommentar in :meth:`_derive_parameters`; Frequenzkorrektur
        Φ(ω) wie beim Škvor-Widerstand (derselbe Schlitzfilm).
        """
        return 3.0 * MU_AIR / (2.0 * np.pi * h_film**3)

    def _slit_line_abcd(self, omega, width, breadth, length):
        """Kettenmatrix einer thermoviskosen SCHLITZLEITUNG (LRF).

        Parallelplatten-Kanal der Spaltweite ``width`` (Wandabstand),
        Breite ``breadth`` (hier: abgewickelter Umfang 2π·a_bp des
        Randspalts, width << breadth) und Lauflänge ``length``. Die
        Low-Reduced-Frequency-Lösung ist das Schlitz-Pendant der
        Zwikker–Kosten-Rohrleitung und nutzt DIESELBEN verifizierten
        Profilfunktionen wie der Spaltfilm:

            Z' = jωρ0/(S·B_v),          B_v = 1 − tanh(α_v)/α_v,
            Y' = jω·S/(n_p·P_atm),      n_p = γ/[1+(γ−1)·tanh(α_t)/α_t],
            γ_p = sqrt(Z'·Y'),          Z_c = sqrt(Z'/Y'),   S = w·b.

        Exakte Grenzfälle (Gegenprobe 29): ω→0 liefert den Poiseuille-
        Schlitzwiderstand R = 12·mu·L/(b·w³), die laterale Masse
        M = (6/5)·ρ0·L/(b·w) (kinetischer Profilfaktor 6/5 der
        Schlitzströmung) und die ISOTHERME Nachgiebigkeit V/P_atm des
        Kanalvolumens; hohe Frequenzen laufen gegen die verlustfreie
        Leitung. Mündungskorrekturen an beiden Enden entfallen bewusst:
        filmseitig löst der Film (bzw. R_edge) die Zuströmung auf,
        portseitig ist die Schlitzmündungsmasse O(ρ0·w/S) gegenüber der
        Leitungsimpedanz vernachlässigbar (w << L).
        """
        omega = np.asarray(omega, dtype=float)
        S = width * breadth
        a_v = 0.5 * width * np.sqrt(1j * omega * RHO0 / MU_AIR)
        B_v = 1.0 - np.tanh(a_v) / a_v
        a_t = a_v * np.sqrt(PRANDTL)
        n_p = GAMMA / (1.0 + (GAMMA - 1.0) * np.tanh(a_t) / a_t)
        Zs = 1j * omega * RHO0 / (S * B_v)              # Serie je Länge
        Ys = 1j * omega * S / (n_p * P_ATM)             # Shunt je Länge
        g_l = np.sqrt(Zs * Ys) * length
        # Numerischer Isolator-Grenzfall: ab Re(γL) ~ 350 ist die Leitung
        # praktisch undurchdringlich (Dämpfung e^350); Kappung verhindert
        # cosh-Überlauf bei pathologisch schmalen Spalten (w -> 0).
        g_l = np.where(np.real(g_l) > 350.0,
                       350.0 + 1j * np.imag(g_l), g_l)
        Zc = np.sqrt(Zs / Ys)
        ch, sh = np.cosh(g_l), np.sinh(g_l)
        return np.array([[ch, Zc * sh], [sh / Zc, ch]])

    @staticmethod
    def _film_R_dynamic(omega, h_film):
        """Frequenzkorrektur des lateralen Squeeze-Film-Widerstands.

        Der statische Škvor-Widerstand gilt für Poiseuille-Strömung; mit
        steigender Frequenz füllt die viskose Grenzschicht den Spalt
        nicht mehr und die TRÄGHEIT der lateral bewegten Spaltluft
        dominiert. Korrekturfaktor (Schlitz-Zwikker–Kosten, identisch
        zum Filmleitwert K_f des 2D-Feldmodells):

            Φ(ω) = (h³/12μ) / K_f(ω),
            K_f  = h/(jωρ0)·[1 − tanh(α)/α],  α = (h/2)·sqrt(jωρ0/μ)

        Φ→1 für ω→0; bei 25 kHz/60 µm beträgt der Unterschied Faktor ~4
        mit −73° Phase. Multiplikativ auf den statischen R anzuwenden —
        macht das 1D-Modell filmphysikalisch konsistent zum 2D-Modell.
        """
        omega = np.asarray(omega, dtype=float)
        a_v = 0.5 * h_film * np.sqrt(1j * omega * RHO0 / MU_AIR)
        K_f = h_film / (1j * omega * RHO0) * (1.0 - np.tanh(a_v) / a_v)
        return (h_film**3 / (12.0 * MU_AIR)) / K_f

    def _film_compliance_Y(self, omega, h_film, S):
        """Shunt-Admittanz eines dünnen Luftvolumens (Fläche S, Höhe h)
        mit THERMISCHER RELAXATION (Tijdeman/Low-Reduced-Frequency):

            Y = jω · S·h / (n_p(ω) · P_atm),
            n_p = γ / [1 + (γ−1)·tanh(α_t)/α_t],  α_t = (h/2)·sqrt(jωρ0Pr/μ)

        n_p läuft von 1 (isotherm, dünner Spalt/tiefe Frequenz) nach γ
        (adiabatisch); der komplexe Übergang enthält die thermische
        Relaxationsdämpfung.
        """
        omega = np.asarray(omega, dtype=float)
        a_t = 0.5 * h_film * np.sqrt(1j * omega * RHO0 * PRANDTL / MU_AIR)
        n_p = GAMMA / (1.0 + (GAMMA - 1.0) * np.tanh(a_t) / a_t)
        return 1j * omega * S * h_film / (n_p * P_ATM)

    # ======================================================================
    # Elektrostatik: EXAKTER statischer Arbeitspunkt (Gegenprobe 49)
    # ======================================================================
    # Die Membran unter Polarisationsspannung ist eine nichtlineare
    # Randwertaufgabe, kein Ein-Freiheitsgrad-Problem:
    #
    #     T·(4/a²)·(u·w_u)_u = −p_es(u, w),        u = r²/a_mem²,
    #     p_es = (ε0U²/2)·[c_s/(h−w)² − Σ n'·T'(h−w)]   (Elektrode,
    #     T: Lochmündungen samt Streufeld, Gegenprobe 83),
    #     w(u_w) = 0;  Kreis: u·w_u = 0 bei u = 0;  Ring: w(u_iw) = 0
    #     (wirksame Ränder der Folie, um die Randschicht √(D/T) versetzt,
    #     Gegenprobe 62; ohne Randschicht u_w = 1, u_iw = u_i).
    #
    # In der Koordinate u ist der Operator an der Achse regulär und das
    # Finite-Volumen-System tridiagonal. T ist die Spannung, die die
    # statische Nachgiebigkeit C_A_mem trägt: T = π·a⁴·g(ρ)/(8·C_A_mem).
    # Bis Gegenprobe 48 stand hier ein Ein-Moden-Galerkin mit der
    # statischen Form φ — für kleine Lasten exakt, zum Pull-in hin aber
    # zu steif: Warrens kritisches Ā (0.789 Kreis, 1.548 Ring ρ = 0.1)
    # lag um +5.0 % bzw. +2.6 % zu hoch, U_PI also um ~2.5 %/1.3 %.
    #
    # PULL-IN ist der FALTPUNKT des Lösungsasts. Der Ast wird über das
    # verdrängte Volumen V = ∫w dS parametrisiert (monoton längs des Asts,
    # auch über die Falte hinweg); λ = ε0·U² ist dann eine Unbekannte, und
    # ihr Maximum über V ist λ_PI. Die Kleinsignal-Nachgiebigkeit folgt aus
    # dem LINEARISIERTEN Operator L + λ·∂p/∂w am Arbeitspunkt (statt
    # 1/C_A − 4k_neg/S²) und divergiert genau im Faltpunkt.
    #
    # 'dual' (Gegentakt): w0 = 0, beide Spalte erweichen; Pull-in ist der
    # kleinste Eigenwert von −L·w = λ·C''(h)·w — für die
    # volle, lochfreie Elektrode geschlossen Ā = j01²/4 = 1.4458.
    _N_STATIC = 400

    def _static_setup(self):
        """Gitter, Porosität und Membranoperator der exakten Statik."""
        N = self._N_STATIC
        # Gebiet der WIRKSAMEN Membran (Randschicht, Gegenprobe 62): die
        # Einspannungen liegen um ℓ = √(D/T) nach innen versetzt; ohne
        # Randschicht bitgleich [u_post, 1].
        u = np.linspace(self._u_iw, self._u_w, N + 1)
        du = u[1] - u[0]
        vol = np.full(u.size, du)
        vol[0] *= 0.5
        vol[-1] *= 0.5
        on = u <= self._ub + 1e-12
        cs = np.where(on, np.interp(u, self._es_u, self._es_c_solid), 0.0)
        loecher = [(feld, np.where(on, np.interp(u, self._es_u, dichte), 0.0))
                   for feld, dichte in self._es_loecher]
        # örtlicher Ruhespalt der Elektrode (Freistich, Gegenprobe 71)
        h0 = self.h_gap + self._freistich_tiefe(self.a_mem * np.sqrt(u))
        tension = (np.pi * self.a_mem**4 * self._ring_g
                   / (8.0 * self.C_A_mem))
        g = (4.0 * tension / self.a_mem**2) * 0.5 * (u[:-1] + u[1:]) / du
        L = np.zeros((3, u.size))                  # solve_banded-Format
        L[0, 1:] = g                               # A[k, k+1]
        L[2, :-1] = g                              # A[k+1, k]
        L[1, :-1] -= g
        L[1, 1:] -= g
        # dynamische Modenform (die der Kette) auf demselben Gitter
        psi = self._form(u) / self._phi_max
        self._st = dict(u=u, vol=vol, cs=cs, loecher=loecher, h0=h0, L=L, g=g,
                        tension=tension, ring=self.u_post > 0.0, psi=psi,
                        S=np.pi * self.a_mem**2)

    def _es_feld(self, g, gitter=None):
        """Kapazität je Fläche und ε0 über dem örtlichen Spalt g und ihre
        Ableitungen: (C', −∂C'/∂g, ½·∂²C'/∂g²), auf ``_es_u`` oder dem
        Gitter der Statik. Sie sind die einzige Quelle für Ruhekapazität,
        Kraft, Wandlung und Federerweichung."""
        c_s = self._es_c_solid if gitter is None else gitter["cs"]
        loecher = self._es_loecher if gitter is None else gitter["loecher"]
        k = [c_s / g, c_s / g**2, c_s / g**3]
        for feld, dichte in loecher:
            k = [a + dichte * b for a, b in zip(k, feld.werte(g))]
        return k

    def _st_membran(self, w):
        """L·w als Differenz der Flüsse zwischen den Knoten: ohne die
        Auslöschung an der Diagonale (~N²·Rundung, s. _st_compliance)."""
        fluss = self._st["g"] * np.diff(w)
        return (np.concatenate([fluss, [0.0]])
                - np.concatenate([[0.0], fluss]))

    def _st_system(self, w, lam, sides=1.0):
        """Residuum F und Jacobi-Band J von L·w + λ·p̂(w)·vol = 0 samt
        Dirichlet-Zeilen; außerdem ∂F/∂λ und die örtliche Erweichung
        λ·∂p̂/∂w (sides = 2: Gegentakt bei w = 0)."""
        st = self._st
        L, vol = st["L"], st["vol"]
        _, k2, k3 = self._es_feld(st["h0"] - w, st)
        f = 0.5 * k2
        fp = sides * k3
        F = self._st_membran(w) + lam * f * vol
        J = L.copy()
        J[1] = J[1] + lam * fp * vol
        dFdl = f * vol
        # Dirichlet: Einspannung außen, Ring zusätzlich am Pfosten
        F[-1] = w[-1]
        J[1, -1], J[2, -2], J[0, -1] = 1.0, 0.0, 0.0
        dFdl[-1] = 0.0
        if st["ring"]:
            F[0] = w[0]
            J[1, 0], J[0, 1] = 1.0, 0.0
            dFdl[0] = 0.0
        return F, J, dFdl, lam * fp

    def _st_on_volume(self, V, w, lam):
        """Punkt des Lösungsasts mit vorgegebenem Volumen Σw·vol = V
        (Newton mit Randbordierung, zwei Bandlösungen je Schritt)."""
        vol = self._st["vol"]
        for _ in range(60):
            F, J, dFdl, _ = self._st_system(w, lam)
            x1 = _solve_banded((1, 1), J, -F)
            x2 = _solve_banded((1, 1), J, dFdl)
            dl = (np.dot(vol, x1) + np.dot(vol, w) - V) / np.dot(vol, x2)
            dw = x1 - dl * x2
            w = w + dw
            lam = lam + dl
            if (not np.all(np.isfinite(w))
                    or np.any(w >= 0.999 * self._st["h0"])):
                return None, None
            if np.max(np.abs(dw)) < 1e-13 * self.h_gap:
                return w, lam
        return None, None

    def _st_branch(self):
        """Stabiler Ast bis zum Faltpunkt: [(V, λ, w), ...] und λ_PI.
        Einmal je Kapsel (gecacht)."""
        cached = getattr(self, "_st_branch_cache", None)
        if cached is not None:
            return cached
        vol = self._st["vol"]
        V_full = float(np.sum(self._st["h0"] * vol))   # Spaltvolumen
        w = np.zeros(vol.size)
        lam = 0.0
        pts = [(0.0, 0.0, w.copy())]
        dV = V_full / 80.0
        V = 0.0
        while V < 0.95 * V_full:
            V += dV
            w_n, lam_n = self._st_on_volume(V, w, lam)
            if w_n is None:
                break
            w, lam = w_n, lam_n
            pts.append((V, lam, w.copy()))
            if len(pts) >= 3 and pts[-1][1] < pts[-2][1]:
                break                              # Falte überschritten
        lams = np.array([p[1] for p in pts])
        k = int(np.argmax(lams))
        lam_pi = float(lams[k])
        if 0 < k < len(pts) - 1:
            # Goldener Schnitt um das diskrete Maximum
            a_, b_ = pts[k - 1][0], pts[k + 1][0]
            wg = pts[k][2]
            gr = 0.5 * (np.sqrt(5.0) - 1.0)
            c_, d_ = b_ - gr * (b_ - a_), a_ + gr * (b_ - a_)
            wc, lc = self._st_on_volume(c_, wg, pts[k][1])
            wd, ld = self._st_on_volume(d_, wg, pts[k][1])
            for _ in range(40):
                if wc is None or wd is None:
                    break
                if lc > ld:
                    b_, d_, wd, ld = d_, c_, wc, lc
                    c_ = b_ - gr * (b_ - a_)
                    wc, lc = self._st_on_volume(c_, wd, ld)
                else:
                    a_, c_, wc, lc = c_, d_, wd, ld
                    d_ = a_ + gr * (b_ - a_)
                    wd, ld = self._st_on_volume(d_, wc, lc)
            lam_pi = max(lam_pi, *(x for x in (lc, ld) if x is not None))
        self._st_branch_cache = (pts[:k + 1], lam_pi)
        return self._st_branch_cache

    def _st_equilibrium(self, lam_t):
        """Stabiles Gleichgewicht bei λ = ε0·U² oder None (Pull-in)."""
        pts, lam_pi = self._st_branch()
        if lam_t >= lam_pi:
            return None
        lams = np.array([p[1] for p in pts])
        k = int(np.searchsorted(lams, lam_t))
        k = min(max(k, 1), len(pts) - 1)
        V0, l0, w0_ = pts[k - 1]
        V1, l1, w1_ = pts[k]
        t = (lam_t - l0) / (l1 - l0) if l1 > l0 else 0.0
        w = w0_ + t * (w1_ - w0_)
        lam = lam_t
        # Newton bei festem λ vom interpolierten Startwert
        for _ in range(60):
            F, J, _, _ = self._st_system(w, lam)
            dw = _solve_banded((1, 1), J, -F)
            w = w + dw
            if np.max(np.abs(dw)) < 1e-13 * self.h_gap:
                break
        # Sekanten-Absicherung über das Volumen, falls Newton nahe der
        # Falte abwandert (dort ist J fast singulär)
        F, _, _, _ = self._st_system(w, lam)
        if (not np.all(np.isfinite(w)) or np.max(np.abs(F[:-1])) > 1e-6
                or np.any(w >= 0.999 * self._st["h0"])):
            lo, hi = V0, V1
            wv, lv = w0_, l0
            for _ in range(80):
                Vm = 0.5 * (lo + hi)
                wm, lm = self._st_on_volume(Vm, wv, lv)
                if wm is None:
                    return None
                if lm < lam_t:
                    lo, wv, lv = Vm, wm, lm
                else:
                    hi = Vm
                if abs(lm - lam_t) < 1e-12 * lam_pi:
                    break
            w = wm
        return w

    def _st_compliance(self, soft):
        """Volumen-Nachgiebigkeit unter gleichförmigem Druck für den
        linearisierten Operator L + soft·vol (Dirichlet wie oben)."""
        st = self._st
        _, J, _, _ = self._st_system(np.zeros(st["u"].size), 0.0)
        free = np.ones(st["u"].size)               # keine Dirichlet-Zeile
        free[-1] = 0.0
        if st["ring"]:
            free[0] = 0.0
        J[1] = J[1] + soft * st["vol"] * free
        dw = free * _solve_banded((1, 1), J, -st["vol"] * free)
        # Nachbesserung mit dem Residuum in Flussform und Randwerten genau
        # null: sonst hinge die Erweichung ab der 12. Stelle von der
        # Rundung des Rechners ab
        for _ in range(2):
            rest = free * (st["vol"] + self._st_membran(dw)
                           + soft * st["vol"] * dw)
            dw = dw - free * _solve_banded((1, 1), J, rest)
        return float(np.dot(st["vol"], dw)) * st["S"]

    def _st_dual_pullin_lambda(self):
        """Gegentakt: kleinstes λ mit −L·w = λ·C''(h)·w
        (Potenziteration auf (−L)⁻¹·K̂, K̂ ≥ 0)."""
        st = self._st
        _, J, _, _ = self._st_system(np.zeros(st["u"].size), 0.0)
        Khat = 2.0 * self._es_feld(st["h0"], st)[2] * st["vol"]
        Khat[-1] = 0.0
        if st["ring"]:
            Khat[0] = 0.0
        x = st["psi"].copy()
        nu = 0.0
        for _ in range(200):
            y = _solve_banded((1, 1), -J, Khat * x)
            nu_new = float(np.dot(x, Khat * y) / np.dot(x, Khat * x))
            x = y / np.max(np.abs(y))
            if abs(nu_new - nu) < 1e-13 * abs(nu_new):
                nu = nu_new
                break
            nu = nu_new
        return 1.0 / nu if nu > 0.0 else float("inf")

    def _st_softening_density(self, r):
        """Örtliche elektrostatische Erweichung [Pa/m] am Arbeitspunkt,
        λ·∂p/∂w — für den 3D-Löser (statt einer gleichförmigen, an der
        Grundmode kalibrierten negativen Steifigkeit)."""
        u = np.minimum((np.asarray(r, float) / self.a_mem) ** 2, 1.0)
        return np.interp(u, self._st["u"], self._st_soft)

    def _electrode_integrals(self, w0=0.0, profile=None):
        """Elektrodenintegrale über dem statischen Spaltprofil.

        In Modenkoordinate u = r²/a_mem² (dS = S_mem·du, Elektrode bis
        u <= ub) mit lokalem Spalt g = h + t(u) − w(u) (t: Freistich,
        Gegenprobe 71) und der Kapazität je Fläche ε0·C'(g):
            I_F = Int −∂C'/∂g·psi dS     (Kraft-/Kapazitätsmodulation)
            I_k = Int ½∂²C'/∂g²·psi² dS  (negative Steifigkeit, Ein-Moden-
                                          Bild)
            I_C = Int C' dS              (Ruhekapazität)
        Ohne Löcher sind das ψ/g², ψ²/g³ und 1/g.
        psi ist die dynamische Modenform der Kette (statische Form, max 1).
        ``profile`` ist die statische Auslenkung auf ``_es_u`` (seit
        Gegenprobe 49 die EXAKTE Lösung, s. _static_setup); ohne Profil
        gilt das Ein-Moden-Bild w = w0·psi. Die Porosität geht als
        RADIALES Profil ein (gleiche Lochdichten wie im Feldmodell):
        solide Elektrodenfläche wiegt mit c_solid(u), die Lochmündungen
        tragen ihr eigenes Feld samt Streufeld (_Lochfeld, Gegenprobe
        83). Negative Auslenkung beschreibt die von der Platte weg
        gebogene Membran (vordere Backplate der Dual-Architektur).
        """
        u = self._es_u
        v = self._es_phi                          # Modenprofil psi (max 1)
        w = w0 * v if profile is None else np.asarray(profile, float)
        h0 = self.h_gap + self._es_t              # Ruhespalt (Freistich)
        k1, k2, k3 = self._es_feld(h0 - w)
        S = self.S_mem
        I_F = S * np.trapezoid(k2 * v, u)
        I_k = S * np.trapezoid(k3 * v**2, u)
        I_C = S * np.trapezoid(k1, u)
        return I_F, I_k, I_C

    def _output_weight_3d(self, r):
        """Θ-konsistentes Ausgangsgewicht je Fläche für den 3D-Löser
        (Gegenprobe 54).

        Die Kette wandelt die Volumenverschiebung V ihrer Grundmode mit
        e = Θ·V; Θ enthält das Elektrodenintegral über der Modenform
        (s. _derive_parameters). Der 3D-Löser hat stattdessen das volle
        Auslenkungsfeld w(r, φ), und für jede Form gilt physikalisch

            e = Σ_Seiten (U0/I_C) · ∫_El w·(−∂C'/∂g) dS

        (dasselbe Spaltprofil, dieselbe Porosität wie Θ und C0). Ausgegeben
        wird die Volumenverschiebung V_eq = e/Θ = ∫ W(r)·w dS, die mit Θ
        genau diese Spannung ergibt. Für die Grundmode ist V_eq exakt die
        Volumenverschiebung der GANZEN Membran, wie in der Kette;
        außerhalb der Elektrode ist W = 0. Bis Gegenprobe 54 gab der
        3D-Löser die Volumenverschiebung über der Elektrode aus (W = 1
        dort) und war damit bei a_bp < a_mem um u·(2 − u), u = (a_bp/a_mem)²,
        zu leise (B&K 4134: −1,08 dB).
        """
        u = np.minimum((np.asarray(r, dtype=float) / self.a_mem) ** 2, 1.0)
        inside = (u >= self._es_u[0]) & (u <= self._es_u[-1])
        signs = (+1.0, -1.0) if self.architecture == "dual" else (+1.0,)
        num = np.zeros_like(u)
        den = 0.0
        for sign in signs:
            prof = sign * self._es_w
            I_F, _, I_C = self._electrode_integrals(profile=prof)
            h0 = self.h_gap + self._es_t
            dens = self._es_feld(h0 - prof)[1]
            num += np.where(inside, np.interp(u, self._es_u, dens), 0.0) / I_C
            den += (1.0 / self._phi_m1) * I_F / (self.S_mem * I_C)
        return num / den

    def _membrane_tension_3d(self):
        """Membranspannung des 3D-Felds und der Homogenisierungsgrenze
        [N/m] (Gegenproben 54, 62).

        Die physikalische Spannung _T_mech: mit vorgegebener Vorspannung
        diese selbst, mit vorgegebener Resonanz die, deren wirksame
        Membran (Randschicht, s. _wirk_membran) f_res trifft. Die Biege-
        steifigkeit der Folie steckt seit Gegenprobe 62 in der um √(D/T)
        versetzten Einspannung, in Kette und 3D-Feld gleich. Bis dahin
        wurde die Spannung bei vorgegebener Vorspannung über die
        „exakte Modalfrequenz" (Membran- und Platten-Eigenwert quadratisch
        addiert) zurückgerechnet. Bis Gegenprobe 54 kam sie aus der
        Resonanz der Kette; die lag mit dem Kolbenfaktor 4/3 der
        statischen Form 1,9 % zu hoch, die Spannung also 3,75 % (B&K 4134:
        −0,3 dB im Tiefton). Der Schalter _TENSION_EXACT_3D = False stellt
        diesen Weg für Vergleiche nach (aus f_res der Kette über den
        Eigenwert der wirksamen Membran).
        """
        if self.f_res_user is not None or self._TENSION_EXACT_3D:
            return self._T_mech
        z1 = float(self._ring_modes()["z"][0])
        return self.sigma_mem * (2.0 * np.pi * self.f_res * self.a_mem
                                 / z1) ** 2

    def pullin_voltage(self, u_max=20000.0):
        """Maximal stabile Polarisationsspannung (Pull-in) — der Faltpunkt
        der exakten statischen Randwertaufgabe bzw. bei 'dual' das
        Eigenwertkriterium am Ruhespalt (Gegenprobe 49)."""
        return self.U_pullin if self.U_pullin <= u_max else float("inf")

    # ======================================================================
    # Elementare akustische Impedanzen
    # ======================================================================
    # ----------------------------------------------------------------------
    # MÜNDUNG SPALTFILM → BOHRUNG (Gegenprobe 67): Zusatzlängen der drei
    # Dreitor-Elemente über h/a (Blöcke) und a/δ (Spalten, δ = √(2μ/ρ0ω)).
    # Je Block sechs Zeilen: c_ff^R, c_ff^X, c_fm^R, c_fm^X, c_mm^R, c_mm^X.
    # Erzeugt mit tests/stokes_zelle.py (tabelle(), tabelle_literal());
    # Bedeutung und Herkunft s. _muendung_spalt.
    # ----------------------------------------------------------------------
    _MUENDUNG_H_A = (0.01, 0.02, 0.04, 0.07, 0.1, 0.15, 0.2, 0.3, 0.45, 0.7,
                     1.0, 1.5, 2.0)
    _MUENDUNG_A_D = (0.3, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0)
    _MUENDUNG_TAB = (
        (   # h/a = 0.01
            "0.641 0.641 0.641 0.641 0.641 0.641 0.642 0.648 0.672",
            "2.557 2.558 2.570 2.642 2.688 2.662 2.600 2.522 2.436",
            "0.527 0.525 0.501 0.367 0.218 0.120 0.064 0.036 0.022",
            "0.000 0.000 0.000 0.000 0.000 0.000 0.000 0.000 0.000",
            "1.969 1.962 1.847 1.248 0.650 0.307 0.135 0.058 0.003",
            "-0.069 -0.069 -0.064 -0.034 -0.004 0.006 0.009 0.010 0.010",
        ),
        (   # h/a = 0.02
            "0.644 0.644 0.644 0.644 0.644 0.645 0.650 0.674 0.762",
            "2.123 2.124 2.135 2.206 2.251 2.223 2.160 2.079 1.993",
            "0.524 0.522 0.497 0.363 0.215 0.119 0.066 0.040 0.029",
            "-0.001 -0.001 -0.001 0.000 0.001 0.001 0.001 0.001 0.000",
            "1.604 1.597 1.503 1.003 0.510 0.233 0.101 0.046 0.024",
            "-0.059 -0.059 -0.054 -0.024 0.006 0.016 0.019 0.020 0.020",
        ),
        (   # h/a = 0.04
            "0.650 0.650 0.650 0.650 0.650 0.655 0.677 0.763 0.923",
            "1.709 1.710 1.721 1.789 1.830 1.799 1.731 1.648 1.591",
            "0.515 0.513 0.489 0.355 0.210 0.117 0.069 0.048 0.041",
            "-0.001 -0.001 -0.001 0.001 0.002 0.002 0.002 0.001 0.001",
            "1.253 1.248 1.170 0.763 0.375 0.168 0.077 0.041 0.028",
            "-0.039 -0.039 -0.034 -0.004 0.025 0.036 0.039 0.039 0.040",
        ),
        (   # h/a = 0.07
            "0.659 0.659 0.659 0.658 0.659 0.673 0.738 0.894 0.973",
            "1.404 1.405 1.415 1.478 1.511 1.474 1.401 1.331 1.326",
            "0.501 0.499 0.475 0.343 0.202 0.117 0.077 0.062 0.057",
            "0.000 0.000 0.000 0.003 0.005 0.005 0.004 0.004 0.003",
            "0.984 0.979 0.915 0.584 0.281 0.129 0.068 0.046 0.037",
            "-0.010 -0.009 -0.005 0.026 0.055 0.065 0.068 0.069 0.069",
        ),
        (   # h/a = 0.1
            "0.666 0.666 0.666 0.665 0.668 0.697 0.810 0.939 0.993",
            "1.231 1.232 1.242 1.299 1.323 1.279 1.205 1.161 1.163",
            "0.486 0.485 0.461 0.331 0.196 0.119 0.085 0.075 0.071",
            "0.002 0.002 0.003 0.006 0.008 0.009 0.008 0.007 0.007",
            "0.823 0.819 0.764 0.481 0.231 0.114 0.070 0.055 0.047",
            "0.020 0.020 0.025 0.055 0.084 0.094 0.097 0.098 0.099",
        ),
        (   # h/a = 0.15
            "0.677 0.677 0.676 0.675 0.684 0.749 0.897 0.963 1.008",
            "1.065 1.065 1.074 1.120 1.130 1.076 1.011 0.992 0.989",
            "0.464 0.462 0.439 0.314 0.189 0.125 0.101 0.094 0.091",
            "0.009 0.009 0.010 0.014 0.017 0.017 0.016 0.015 0.015",
            "0.656 0.652 0.607 0.379 0.190 0.109 0.082 0.070 0.064",
            "0.068 0.068 0.073 0.103 0.131 0.142 0.145 0.147 0.147",
        ),
        (   # h/a = 0.2
            "0.685 0.685 0.685 0.683 0.704 0.806 0.928 0.978 1.017",
            "0.971 0.971 0.978 1.014 1.009 0.949 0.899 0.886 0.879",
            "0.445 0.443 0.420 0.301 0.187 0.134 0.117 0.112 0.110",
            "0.019 0.019 0.020 0.025 0.029 0.029 0.027 0.026 0.026",
            "0.551 0.548 0.510 0.321 0.172 0.115 0.097 0.087 0.083",
            "0.115 0.115 0.120 0.149 0.178 0.189 0.193 0.195 0.196",
        ),
        (   # h/a = 0.3
            "0.701 0.701 0.700 0.703 0.757 0.898 0.962 1.007 1.041",
            "0.880 0.881 0.885 0.900 0.870 0.808 0.777 0.763 0.756",
            "0.415 0.414 0.393 0.285 0.194 0.161 0.151 0.147 0.148",
            "0.049 0.049 0.050 0.057 0.062 0.060 0.058 0.057 0.056",
            "0.431 0.429 0.401 0.264 0.169 0.141 0.128 0.121 0.120",
            "0.206 0.206 0.211 0.240 0.270 0.282 0.287 0.289 0.291",
        ),
        (   # h/a = 0.45
            "0.731 0.732 0.733 0.754 0.872 0.980 1.034 1.075 1.114",
            "0.846 0.846 0.846 0.835 0.779 0.726 0.702 0.688 0.681",
            "0.395 0.394 0.376 0.288 0.228 0.212 0.207 0.207 0.211",
            "0.115 0.115 0.117 0.125 0.130 0.128 0.126 0.125 0.124",
            "0.353 0.351 0.332 0.244 0.198 0.184 0.175 0.172 0.174",
            "0.337 0.337 0.341 0.372 0.403 0.417 0.424 0.428 0.430",
        ),
        (   # h/a = 0.7
            "0.839 0.840 0.849 0.936 1.106 1.174 1.230 1.276 1.332",
            "0.879 0.879 0.874 0.831 0.753 0.710 0.686 0.672 0.665",
            "0.417 0.416 0.404 0.349 0.328 0.324 0.325 0.331 0.343",
            "0.278 0.278 0.279 0.290 0.295 0.294 0.293 0.293 0.292",
            "0.323 0.323 0.313 0.275 0.263 0.253 0.249 0.250 0.257",
            "0.541 0.542 0.546 0.578 0.613 0.634 0.646 0.652 0.655",
        ),
        (   # h/a = 1
            "1.103 1.105 1.134 1.323 1.445 1.514 1.570 1.629 1.706",
            "0.965 0.964 0.953 0.880 0.797 0.752 0.726 0.712 0.704",
            "0.505 0.505 0.502 0.489 0.488 0.491 0.499 0.512 0.535",
            "0.550 0.550 0.551 0.560 0.568 0.573 0.575 0.576 0.576",
            "0.340 0.340 0.339 0.337 0.329 0.323 0.323 0.328 0.340",
            "0.770 0.771 0.775 0.807 0.853 0.883 0.900 0.909 0.914",
        ),
        (   # h/a = 1.5
            "1.907 1.914 1.992 2.157 2.185 2.232 2.284 2.351 2.451",
            "1.122 1.120 1.094 0.989 0.902 0.849 0.820 0.804 0.795",
            "0.730 0.732 0.756 0.795 0.804 0.818 0.834 0.858 0.895",
            "1.166 1.166 1.159 1.160 1.191 1.211 1.223 1.228 1.231",
            "0.387 0.388 0.403 0.418 0.402 0.393 0.392 0.398 0.413",
            "1.122 1.122 1.122 1.157 1.229 1.278 1.304 1.318 1.325",
        ),
        (   # h/a = 2
            "3.156 3.165 3.205 3.073 3.032 3.044 3.086 3.161 3.282",
            "1.259 1.255 1.209 1.097 0.999 0.939 0.907 0.889 0.880",
            "0.996 1.003 1.064 1.130 1.152 1.177 1.203 1.238 1.290",
            "1.957 1.954 1.926 1.930 1.999 2.044 2.069 2.082 2.088",
            "0.426 0.431 0.454 0.428 0.379 0.347 0.332 0.331 0.341",
            "1.448 1.445 1.429 1.488 1.601 1.674 1.716 1.737 1.748",
        ),
    )
    # geparste Tabelle (h/a, 6, a/δ). Beim Laden der Klasse, nicht beim
    # ersten Aufruf: bis Gegenprobe 75 änderte das späte Setzen den Zustand
    # des 3D-Lösungsspeichers (_solve_3d_state zählt einfache Klassenwerte),
    # und die erste 3D-Lösung jedes Prozesses ging verloren.
    _MUENDUNG_ARR = np.array([[[float(v) for v in zl.split()] for zl in block]
                              for block in _MUENDUNG_TAB])

    @staticmethod
    def _lagrange4(xs, x):
        """Kubische Lagrange-Interpolation auf dem Gitter xs: Indizes und
        Gewichte (je 4, …) der vier Nachbarn jedes x (am Rand einseitig)."""
        x = np.asarray(x, dtype=float)
        n = xs.size
        s0 = np.clip(np.searchsorted(xs, x) - 2, 0, n - 4)
        idx = s0[None, ...] + np.arange(4).reshape((4,) + (1,) * x.ndim)
        xk = xs[idx]
        w = np.ones_like(xk)
        for a_ in range(4):
            for m in range(4):
                if m != a_:
                    w[a_] = w[a_] * (x - xk[m]) / (xk[a_] - xk[m])
        return idx, w

    @classmethod
    def _muendung_spalt(cls, omega, r_loch, h_film, q=0.0):
        """Mündungskorrektur Spaltfilm → Bohrung, je Bohrung (Gegenprobe 67).

        WAS FEHLTE. Reynolds-Film und Zwikker–Kosten-Rohr sind je für
        sich exakt: der Film bis an den Lochrand (dort Lochdruck), das
        Rohr voll entwickelt ab der Plattenoberfläche. Die UMLENKUNG
        dazwischen trägt keines von beiden — vor der Kante verliert der
        Film auf einer Strecke ~h die Schmierfilmform, hinter ihr ist das
        Rohr auf ~a nicht entwickelt, und die Membran über der Öffnung
        drückt unmittelbar in die Bohrung. Bis Gegenprobe 66 galt, die
        Škvor-/Zell-Ausbreitung decke die filmseitige Mündung vollständig
        ab. Das ist der Dünnspalt-Grenzfall; bei der Prüfkapsel der
        Gegenprobe 32 (h/a = 0.46) fehlten dem Lochpfad (Zellfilm plus
        Bohrung) 13 % Widerstand und 7 % Masse.

        DREITOR. Die Ecke koppelt Filmzufluss Q_f, den Fluss Q_m der
        Membran über der Öffnung und den Rohrstrom Q = Q_f + Q_m linear
        und reziprok. Für eine Zelle mit Lochflächenanteil q (Q_f = (1−q)Q)
        folgt, über die Membran projiziert,

            ΔZ = (1−q)²·z_ff + 2q(1−q)·z_fm + q²·z_mm

        (aus drei Zellgrößen bestimmt, an zwei weiteren restlos bestätigt,
        Gegenprobe 67). Jedes Element ist als WIDERSTANDS- und MASSEN-
        Zusatzlänge auf einem Belag des Modells angegeben,

            z = c^R·Re(L·Z') + j·c^X·Im(L·Z'),

        für z_ff mit L·Z' = h·Z'_f, Z'_f = 1/(2π·a·K_f(ω)) (Filmbelag am
        Lochrand je radialer Länge), für z_fm mit (a²/h)·Z'_t und für z_mm
        mit a·Z'_t, Z'_t = jωρ0/(π·a²·F_v(ω)) (Rohrbelag). c_ff^R ist also
        die Zusatzlänge des Films in Spalthöhen für die Reibung, c_ff^X die
        für die Trägheit — getrennt wie 3π/16 und 0.85 am Rohrende, und
        aus demselben Grund: viskose und träge Umlenkung sind verschiedene
        Strömungen. Beide laufen über die Frequenz glatt; die komplexe
        Gesamtzahl tut das nicht (ihr Imaginärteil wechselt im Übergang
        zäh → träge das Vorzeichen).

        ΔZ liegt in Serie zum Lochrohr, wo Film und Rohr sich treffen —
        dieselbe Stelle in 1D (Škvor), 2D (Zellterm bzw. Makroelement) und
        3D (Filmgitter): alle führen den Film bis an den Lochrand mit dem
        Lochdruck dort und lassen die Membran über der Öffnung den
        Lochdruck spüren, genau wie die Referenz.

        NÄHERUNG: die Zelle wird von der Membran getrieben. Strömt Luft
        bei ruhender Membran von hinten durch die Löcher (Rückweg der
        Gradientenkapsel), gilt streng z_ff statt der q-gewichteten
        Summe — die Abweichung ist von der Ordnung q·ΔZ.

        HERKUNFT. Referenzlöser tests/stokes_zelle.py: linearisierte,
        inkompressible, instationäre Stokes-Gleichung in der axial-
        symmetrischen Lochzelle; Film und Rohr werden auf DEMSELBEN Gitter
        abgezogen (Gitterfehler von ΔZ < 0.2 %). Tabelliert für h/a =
        0.01…2 und a/δ = 0.3…128, kubisch interpoliert in log h/a und
        log a/δ (gegen Direktlösungen zwischen den Stützstellen: höchstens
        1.2 %, im Median 0.3 % von z_ff), außen geklemmt: unter a/δ = 0.3
        ist die Strömung quasistatisch, a/δ = 128 entspricht a = 1.6 mm
        bei 20 kHz. Unter h/a = 0.01 gilt der Randwert (Dünnspalt, s. u.),
        über h/a = 2 ist der Spalt kein Film mehr (dort trägt schon der
        Reynolds-Film nicht mehr).

        GRENZFALL h/a → 0: c_ff^R → 0.637, die Eckkonstante der EBENEN
        Umlenkung Spalt → Bohrungswand unter durchgehender Deckwand —
        unabhängig mit einem kartesischen Löser gerechnet, der Hasimotos
        exakten Schlitz (Δp = 32μq'/πh²) trifft. Relativ zum Film läuft
        die Korrektur wie c_ff^R·h/(2a·B(q)) gegen null: der Škvor-
        Grenzfall bleibt exakt (die Bedingung, an der die Stokes-Zelle von
        Homentcovschi/Murray/Miles scheiterte, Gegenprobe 36).
        GRENZFALL a/δ → ∞: die Massenlängen c^X laufen gegen die der
        POTENTIALSTRÖMUNG in derselben Zelle (μ = 0) — die Mündungsmasse
        ist die kinetische Energie der wirbelfreien Umlenkung.

        ``q``: Lochflächenanteil der Zelle der Bohrung (wie im Zellterm).
        Rückgabe: komplexe Impedanz je Bohrung (Array über omega).
        """
        omega = np.atleast_1d(np.asarray(omega, dtype=float))
        if not cls._MUENDUNG or r_loch <= 0.0 or h_film <= 0.0:
            return np.zeros(omega.shape, dtype=complex)
        T = cls._MUENDUNG_ARR
        lx = np.log(np.asarray(cls._MUENDUNG_H_A))
        ly = np.log(np.asarray(cls._MUENDUNG_A_D))
        x = float(np.clip(np.log(h_film / r_loch), lx[0], lx[-1]))
        y = np.clip(np.log(r_loch * np.sqrt(RHO0 * omega / (2.0 * MU_AIR))),
                    ly[0], ly[-1])
        ix, wx = cls._lagrange4(lx, x)
        cx = np.tensordot(wx, T[ix], axes=1)                   # (6, a/δ)
        iy, wy = cls._lagrange4(ly, y)
        c = np.sum(cx[:, iy] * wy[None], axis=1)               # (6, ω)
        a_v = 0.5 * h_film * np.sqrt(1j * omega * RHO0 / MU_AIR)
        K_f = h_film / (1j * omega * RHO0) * (1.0 - np.tanh(a_v) / a_v)
        Zt1 = cls._hole_impedance(omega, r_loch, 1.0, 1,
                                  end_correction=False)
        basis = (h_film / (2.0 * np.pi * r_loch * K_f),
                 r_loch ** 2 / h_film * Zt1, r_loch * Zt1)
        z = [c[2 * k] * b.real + 1j * c[2 * k + 1] * b.imag
             for k, b in enumerate(basis)]
        q = min(max(float(q), 0.0), 1.0)
        return ((1.0 - q) ** 2 * z[0] + 2.0 * q * (1.0 - q) * z[1]
                + q ** 2 * z[2])

    @staticmethod
    def _hole_impedance(omega, radius, length, count,
                        end_correction=True, radiates=False, visc_ends=0):
        """Akustische Impedanz von ``count`` parallelen Zylinderlöchern.

        THERMOVISKOSE ROHRIMPEDANZ (Zwikker–Kosten / Crandall)
        ------------------------------------------------------
        Für ein zylindrisches Rohr (Radius r, Länge L) mit oszillierender
        Strömung lautet die exakte Lösung der linearisierten Navier-Stokes-
        Gleichung mit Haftbedingung an der Wand:

            k_v = sqrt(-j * omega * rho0 / mu)     (viskose Wellenzahl)
            F_v = 1 - 2*J1(k_v r) / (k_v r * J0(k_v r))
            Z   = j * omega * rho0 * L / (pi r^2 * F_v)

        Grenzfälle (zur Plausibilisierung, im Fallback auch verwendet):
          * omega -> 0 :  Z -> 8*mu*L/(pi r^4) + j*omega*(4/3)*rho0*L/(pi r^2)
                          (Hagen-Poiseuille-Widerstand + Masse mit
                          Profilfaktor 4/3)
          * omega -> oo:  Z -> rho0*L/(pi r^2) * [ sqrt(2*mu*omega/rho0)/r
                          + j*omega*(1 + sqrt(2*mu/(rho0*omega))/r) ]
                          (Kirchhoff-Grenzschichtverluste an der Wand)

        MÜNDUNGSKORREKTUR: an jedem offenen Ende schwingt eine zusätzliche
        Luftmasse mit; für angeflanschte Mündungen delta_L = 0.85*r pro Seite.

        VISKOSE MÜNDUNG (``visc_ends`` = Anzahl der Enden mit viskosem
        Mündungswiderstand): Die Einströmung in eine Kreisöffnung hat
        neben der Mündungsmasse auch einen REIBUNGSWIDERSTAND
        (Sampson/Roscoe-Kriechströmung; Weissberg 1962:
        R_Rohr+Enden = 8·mu·L/(pi r^4) + 3·mu/r^3). Er entspricht einer
        zusätzlichen ROHRLÄNGE von 3*pi*r/16 je offener Mündung und wird
        hier mit dem thermoviskosen Belag des Rohres selbst ausgewertet
        (nur Realteil — die Mündungsmasse steckt bereits in 0.85·r), so
        dass er bei hohen Frequenzen physikalisch mit der Grenzschicht
        ~sqrt(omega) wächst. Bei kurzen, engen Bohrungen ist dieser Term
        vergleichbar mit dem Rohrwiderstand selbst und darf nicht fehlen.
        Für Mündungen in DÜNNE Spaltfilme gilt er NICHT (dort deckt die
        Škvor-/Zell-Ausbreitung die Zuströmung ab und die Spalt-Mündung
        die Umlenkung, :meth:`_muendung_spalt`) — daher explizit je
        Aufrufstelle 0, 1 oder 2 Enden.

        STRAHLUNGSWIDERSTAND (radiates=True, Öffnung ins Freifeld):
            R_rad = rho0*c/(pi r^2) * (k r)^2 / 2    (Kolben in Schallwand,
                                                      auf rho0*c/S begrenzt)
        """
        S = np.pi * radius**2
        omega = np.asarray(omega, dtype=float)

        if _HAS_SCIPY:
            F_v, _ = MicrophoneCapsule._fv_ft(omega, radius)
            Z = 1j * omega * RHO0 * length / (S * F_v)
        else:
            # Fallback: Überblendung der beiden Grenzfälle über die
            # Schubzahl s = r * sqrt(rho0*omega/mu)
            s = radius * np.sqrt(RHO0 * omega / MU_AIR)
            Z_lo = (8.0 * MU_AIR * length / (np.pi * radius**4)
                    + 1j * omega * (4.0 / 3.0) * RHO0 * length / S)
            Z_hi = (RHO0 * length / S) * (
                np.sqrt(2.0 * MU_AIR * omega / RHO0) / radius
                + 1j * omega * (1.0 + np.sqrt(2.0 * MU_AIR / (RHO0 * omega)) / radius)
            )
            w = np.clip((s - 1.0) / 9.0, 0.0, 1.0)
            Z = (1.0 - w) * Z_lo + w * Z_hi

        if end_correction:
            Z = Z + 1j * omega * RHO0 * (2.0 * 0.85 * radius) / S

        if visc_ends:
            # viskoser Mündungswiderstand (s. Docstring): äquivalente
            # Zusatzlänge 3*pi*r/16 je Mündung, gleicher thermoviskoser
            # Belag wie das Rohr, nur der Realteil zählt.
            L_end = visc_ends * (3.0 * np.pi / 16.0) * radius
            Z_end = MicrophoneCapsule._hole_impedance(
                omega, radius, L_end, 1, end_correction=False)
            Z = Z + Z_end.real

        if radiates:
            k = omega / C_AIR
            Z = Z + (RHO0 * C_AIR / S) * np.minimum((k * radius) ** 2 / 2.0, 1.0)

        return Z / count  # parallele Löcher

    @staticmethod
    def _fv_ft(omega, radius):
        """Zwikker–Kosten-Rohrfunktionen F_v und F_t, numerisch robust.

            F_v = 1 − 2·J1(z)/(z·J0(z)),   z = sqrt(−jωρ0/μ)·r
            F_t = 2·J1(z_t)/(z_t·J0(z_t)), z_t = z·sqrt(Pr)

        Die Besselform ist EXAKT für alle Radien, überläuft aber numerisch
        für große Schubzahlen ζ = r·sqrt(ωρ0/μ) (J wächst wie e^|Im z|;
        ab ζ ~ 1000 wird e^|Im z| > 1e308). Oberhalb ζ = 600 wird deshalb
        die Grenzschicht-Asymptotik verwendet (Fehler < 0.2 % dort,
        identisch mit der Kirchhoff-Näherung weiter Rohre):

            F_v → 1 − (1−j)·δ_v/r,   δ_v = sqrt(2μ/(ρ0·ω)),
            F_t → (1−j)·δ_t/r,       δ_t = δ_v/sqrt(Pr).
        """
        omega = np.atleast_1d(np.asarray(omega, dtype=float))
        zeta = radius * np.sqrt(RHO0 * omega / MU_AIR)
        F_v = np.empty(omega.shape, dtype=complex)
        F_t = np.empty(omega.shape, dtype=complex)
        small = zeta <= 600.0
        if np.any(small):
            z = np.sqrt(-1j * omega[small] * RHO0 / MU_AIR) * radius
            F_v[small] = 1.0 - 2.0 * _besselj(1, z) / (z * _besselj(0, z))
            z_t = z * np.sqrt(PRANDTL)
            F_t[small] = (2.0 * _besselj(1, z_t)
                          / (z_t * _besselj(0, z_t)))
        big = ~small
        if np.any(big):
            d_v = np.sqrt(2.0 * MU_AIR / (RHO0 * omega[big]))
            F_v[big] = 1.0 - (1.0 - 1j) * d_v / radius
            F_t[big] = (1.0 - 1j) * d_v / (np.sqrt(PRANDTL) * radius)
        return F_v, F_t

    @staticmethod
    def _narrow_duct_propagation(omega, radius):
        """Ausbreitungskonstante/Wellenwiderstand einer Leitung (exakt).

        Volle Zwikker–Kosten-Form — gültig für ALLE Radien: vom engen
        Rohr (Grenzschichten füllen den Querschnitt: Sacklöcher,
        Senkungen) bis zur weiten Leitung (asymptotisch Kirchhoff, s.
        :meth:`_fv_ft`):

            Z' = jω·rho0 / (S·F_v)           (Impedanzbelag)
            Y' = jω·S / (n_p(ω)·P_atm)       (Admittanzbelag)
            n_p = gamma / [1 + (gamma−1)·F_t]

        n_p läuft von 1 (isotherm) nach gamma (adiabatisch) inkl.
        Relaxationsverlusten. Rückgabe: (gamma_prop, Zc). Erfordert SciPy.
        """
        omega = np.asarray(omega, dtype=float)
        S = np.pi * radius**2
        F_v, F_t = MicrophoneCapsule._fv_ft(omega, radius)
        n_p = GAMMA / (1.0 + (GAMMA - 1.0) * F_t)
        Zp = 1j * omega * RHO0 / (S * F_v)
        Yp = 1j * omega * S / (n_p * P_ATM)
        return np.sqrt(Zp * Yp), np.sqrt(Zp / Yp)

    def _closed_hole_stub(self, omega, radius, length):
        """Eingangsimpedanz EINES endseitig geschlossenen engen Rohres
        (Sackloch) als thermoviskose Leitung:

            Z_in = Zc · coth(gamma·L)

        Gegenüber dem früheren Lumped-Modell (Rohr über die halbe Tiefe
        + adiabatische Volumen-Nachgiebigkeit) ist die Reibung korrekt
        über die Tiefe VERTEILT — der LF-Grenzfall ist das Standard-
        Ergebnis der RC-Leitung, Z ≈ R_Rohr/3 + 1/(jωC) —, die
        Nachgiebigkeit wechselt konsistent isotherm→adiabatisch (mit
        Relaxationsdämpfung), und die λ/4-Resonanz des Sacklochs am
        oberen Bandende liegt an der richtigen Stelle.
        Ohne SciPy: Fallback auf das bisherige Lumped-Modell.
        """
        omega = np.asarray(omega, dtype=float)
        if not _HAS_SCIPY:
            Z_v = self._hole_impedance(omega, radius, 0.5 * length, 1,
                                       end_correction=False)
            C_ad = np.pi * radius**2 * length / (RHO0 * C_AIR**2)
            return Z_v + 1.0 / (1j * omega * C_ad)
        g, Zc = self._narrow_duct_propagation(omega, radius)
        return Zc / np.tanh(g * length)

    def _q_zelle(self, n, r):
        """Lochflächenanteil der Zelle einer von ``n`` gleichverteilten
        Senken vom Radius ``r`` — dasselbe q wie im Zellterm B(q)."""
        if n <= 0 or r <= 0.0 or self.a_bp <= 0.0:
            return 0.0
        return min(n * r * r / self.a_bp**2, 1.0)

    def _blind_hole_impedance(self, omega, count=None, h_film=None):
        """Shunt-Impedanz von Sacklochvolumina in der Backplate.

        Blindlöcher vergrößern das wirksame Luftvolumen unter der Membran
        und entlasten so den Squeeze-Film (weniger Dämpfung, klassischer
        Trick bei Großmembran-Backplates). Modell: endseitig geschlossener
        thermoviskoser Leitungsstub über die volle Tiefe
        (s. :meth:`_closed_hole_stub` — verteilte Reibung, isotherm→
        adiabatische Nachgiebigkeit, λ/4-Stub-Verhalten) plus die
        filmseitige MÜNDUNG (Spalt ``h_film``, s. :meth:`_muendung_spalt`,
        Gegenprobe 67) — dieselbe Umlenkung wie im 2D-/3D-Pfad. Bis
        Gegenprobe 66 stand hier als einziger Stelle eine Flanschmasse
        0.85·r (_MUENDUNG = False stellt das her).
        Ohne ``count`` die reinen Blindlöcher; mit ``count`` auch für
        die SENKUNGEN der Stufenbohrungen nutzbar (gleiche Geometrie
        r_bh/d_bh, eigene Anzahl).
        """
        if count is None:
            count = self.n_bh
        omega = np.asarray(omega, dtype=float)
        Z_stub = self._closed_hole_stub(omega, self.r_bh, self.d_bh)
        if self._MUENDUNG and h_film is not None:
            Z_end = self._muendung_spalt(
                omega, self.r_bh, h_film,
                self._q_zelle(self.n_th + self.n_bh, self.r_bh))
        else:
            S = np.pi * self.r_bh**2
            Z_end = 1j * omega * RHO0 * (0.85 * self.r_bh) / S
        return (Z_stub + Z_end) / count

    def _portmuendung(self, omega, vorn=False):
        """Portseitige (membranferne) Mündung EINES Durchgangslochs
        (Gegenprobe 70). Wohin die Bohrung mündet, entscheidet die Bauform:

          * großes Volumen (Hohlraum, Laufzeitglied, Gewebe) oder Freifeld
            — angeflanschte Mündung: Masse 0.85·r mit Fok-Array-Faktor und
            viskoser Mündungswiderstand (Sampson, Zusatzlänge 3πr/16);
          * dünner Spalt OHNE Membran (K67-Zwischenspalt, K103-Spacer) —
            die Spalt-Mündung (:meth:`_muendung_spalt`, q = 0: über der
            Öffnung liegt keine Membran);
          * einteilige Mittelelektrode (dual_diaphragm, center_gap = 0) —
            keine: die Bohrung läuft durch, jede Plattenhälfte trägt ihr
            Rohrstück, und die Gegenseite hat ihre eigene Spalt-Mündung.

        Bis Gegenprobe 69 stand hier immer die Flanschmündung; bei der
        einteiligen Platte saßen damit zwei Freifeld-Mündungen mitten im
        Rohr, in Zwischenspalt und Spacer Freifeld statt Film (der
        3D-Löser rechnete schon ohne sie). ``vorn``: vordere Backplate der
        'dual'-Bauform, deren Port das Schallfeld vor der Kapsel ist.
        """
        omega = np.asarray(omega, dtype=float)
        if self.architecture == "dual_diaphragm":
            if self.h_center > 0.0:
                return self._muendung_spalt(omega, self.r_th, self.h_center)
            return np.zeros(omega.shape, dtype=complex)
        if (not vorn and self.rear_network_enabled and self.h_sp > 0.0):
            return self._muendung_spalt(omega, self.r_th, self.h_sp)
        S = np.pi * self.r_th**2
        return (1j * omega * RHO0 * 0.85 * self.r_th * self._fok_th / S
                + self._hole_impedance(omega, self.r_th,
                                       (3.0 * np.pi / 16.0) * self.r_th, 1,
                                       end_correction=False).real)

    def _through_hole_impedance(self, omega, count, radiates=False,
                                vorn=False):
        """Serienimpedanz der Durchgangsbohrungen der Backplate.

        Normale Bohrung: Zwikker–Kosten-Rohr über die volle Plattendicke
        und die portseitige Mündung nach Bauform (:meth:`_portmuendung`);
        membranseitig liegt die Spalt-Mündung, die _backplate_gap_abcd
        mit dem Spalt dazusetzt (Gegenprobe 67).
        STUFENBOHRUNG: eng gebohrt ist nur die Restdicke t_bp − d_bh
        unter der Senkung; die innere Mündung öffnet in die weite Senkung
        — Mündungsmasse UND viskoser Mündungswiderstand tragen dort den
        Karal-Faktor (1 − r_th/r_bh) der Querschnittsstufe. Das
        Senkungsvolumen selbst liegt als eigenes Ketten-Element im
        Serienpfad (s. _backplate_gap_abcd).
        """
        omega = np.asarray(omega, dtype=float)
        S = np.pi * self.r_th**2
        Z_port = self._portmuendung(omega, vorn)
        if not self.stepped:
            # Mündungsmassen: NUR portseitig (mit Fok-Array-Faktor). Die
            # filmseitige Mündung öffnet in den engen Spalt, nicht in
            # einen Halbraum — dort gibt es kein halbkugeliges Nahfeld;
            # die radiale Ausbreitungsmasse steckt im Škvor-Term
            # (verifiziert: R_Škvor·rho0·h²/12mu trifft die Baird/
            # Zuckerwar-Spaltmasse exakt). Eine Freifeld-Flanschmasse
            # 0.85·r wäre Doppelzählung — dieselbe Konvention führen das
            # 2D-Feldmodell (Zell-Engstelle bzw. Makroelement) und der
            # 3D-Feldlöser (Filmfeld). Was Film und Rohr beide NICHT
            # tragen, ist die Umlenkung zwischen ihnen; sie setzt
            # _backplate_gap_abcd mit dem Spalt dazu (_muendung_spalt,
            # Gegenprobe 67).
            Z = self._hole_impedance(omega, self.r_th, self.t_bp, count,
                                     end_correction=False,
                                     radiates=radiates)
            return Z + Z_port / count
        Z = self._hole_impedance(omega, self.r_th, self.t_th_eff, count,
                                 end_correction=False, radiates=radiates)
        karal = 1.0 - self.r_th / self.r_bh
        # Stufenmündung mit Karal: Masse und viskoser Anteil
        Z_step = (1j * omega * RHO0 * 0.85 * self.r_th * karal / S
                  + self._hole_impedance(
                      omega, self.r_th, (3.0 * np.pi / 16.0) * self.r_th, 1,
                      end_correction=False).real * karal)
        return Z + (Z_port + Z_step) / count

    def _radiation_impedance_membrane(self, omega):
        """Strahlungsimpedanz der Membranaußenseite — EXAKTER Kolben.

        KOLBEN IN UNENDLICHER SCHALLWAND, geschlossene Form (Beranek):

            Z_rad = rho0*c/S * [ R1(2ka) + j*X1(2ka) ],
            R1(x) = 1 - 2*J1(x)/x,      X1(x) = 2*H1(x)/x

        mit der Besselfunktion J1 und der Struve-Funktion H1. Kein
        Fit-Koeffizient: das ist die geschlossene Lösung des
        Rayleigh-Integrals über die Kolbenfläche.

        WARUM NICHT DIE ASYMPTOTE: Bis Version <= Gegenprobe 26 stand hier
        die KLEINARGUMENT-Asymptote R ~ (ka)^2/2, X ~ 8ka/(3pi). Sie ist
        für ka -> 0 exakt (Gegenprobe 27 prüft das), divergiert aber
        oberhalb ka ~ 1 grob: die Reaktanz X1 hat ein MAXIMUM bei
        2ka ~ 2 und fällt danach wie 4/(pi*2ka) ab, während die Asymptote
        linear weiterwächst. Die mitschwingende Luftmasse
        M = X*Z0/omega ist deshalb nicht konstant, sondern verschwindet
        im Hochton:

            f (26-mm-Membran)   1k    4k    8k   12k   16k
            M_asymptote      25.0  25.0  25.0  25.0  25.0  kg/m^4
            M_exakt          24.6  19.6   8.9   2.0   0.8  kg/m^4

        Da M_A_mem der K67 nur 20.9 kg/m^4 beträgt, VERDOPPELTE die
        Asymptote die bewegte Masse über das ganze Band und drückte den
        Hochton künstlich (bei 16 kHz um ~7 dB). Die Strahlungslast ist
        also keineswegs "vernachlässigbar klein": |Z_rad| liegt in der
        Größenordnung von |Z_mem| selbst.

        GELTUNG: die unendliche Schallwand. Mit dem Körpermodell BEM
        rechnet das Modell stattdessen die Last auf dem wirklichen Körper
        (_strahlungsmatrix, Gegenprobe 87); der Kolben bleibt für das
        Kugel- und Sphäroidmodell und ohne Beugung.
        """
        omega = np.asarray(omega, dtype=float)
        Z0 = RHO0 * C_AIR / self.S_mem
        x = 2.0 * omega * self.a_mem / C_AIR              # x = 2ka
        if not _HAS_SCIPY:
            # Ohne SciPy bleibt nur die Asymptote (Gültigkeit ka < 1).
            ka = 0.5 * x
            return Z0 * (np.minimum(ka ** 2 / 2.0, 1.0)
                         + 1j * (8.0 * ka) / (3.0 * np.pi))
        from scipy.special import j1 as _bessel_j1, struve as _struve_h
        xs = np.maximum(x, 1e-30)
        R = 1.0 - 2.0 * _bessel_j1(xs) / xs
        X = 2.0 * _struve_h(1, xs) / xs
        # Kleinargument: 1 - 2*J1(x)/x löscht sich aus -> Reihe verwenden
        small = x < 1.0e-3
        if np.any(small):
            R = np.where(small, x ** 2 / 8.0, R)
            X = np.where(small, 4.0 * x / (3.0 * np.pi), X)
        return Z0 * (R + 1j * X)

    def _front_rad_on(self):
        """Liegt die Strahlungslast vor der Membran (Gegenprobe 65)?

        Im FREIFELD ja: mit Beugung, bei offener Rückseite (die Membran-
        vorderseite strahlt, auch im Modell ohne Körper) und bei der
        Doppelmembran-Bauform. Im DRUCKFELD nicht: eine dichte Kapsel
        ohne Beugung rechnet den Druckfrequenzgang, gleichförmiger Druck
        an der Membran wie in COMSOL-FEM, Kuppler und Aktuator — dort
        strahlt die Membran nicht ins freie Feld. Bis Gegenprobe 64 lag
        die Last auch dort an; die COMSOL-FEM traf der 3D-Löser damit auf
        0.098 statt 0.066 dB RMS. ``pressure_radiation_load`` schaltet
        sie im Druckfeld wieder zu.
        """
        return (self.include_diffraction or self.rear_open
                or self.architecture == "dual_diaphragm"
                or self.pressure_radiation_load)

    def _front_radiation(self, omega, druckfeld=False):
        """Strahlungsimpedanz vor der Membran, oder 0 im Druckfeld.

        ``druckfeld=True`` erzwingt den Druckgang ohne Strahlungslast
        (s. :meth:`pressure_response`), sofern nicht
        ``pressure_radiation_load`` gesetzt ist."""
        omega = np.asarray(omega, dtype=float)
        an = (self.pressure_radiation_load if druckfeld
              else self._front_rad_on())
        if an:
            return self._strahlungslast(omega)[0].reshape(omega.shape)
        return np.zeros(omega.shape, dtype=complex)

    def _strahlung_gegen(self, omega):
        """Gegenseitige Strahlungsimpedanz von Vorder- und Rückseite der
        Kapsel über die Außenluft (Gegenprobe 87); null bei dichter
        Rückseite und ohne BEM-Körper."""
        omega = np.atleast_1d(np.asarray(omega, dtype=float))
        if not (self.rear_open and self._strahlung_bem()):
            return np.zeros(omega.size, dtype=complex)
        return self._strahlungslast(omega)[2]

    def _higher_mode_branches(self):
        """Akustische (M_A, C_A) der HÖHEREN (0,m)-Membranmoden, m >= 2.

        MODALES AUFBRECHEN DER MEMBRAN (Galerkin, fit-frei)
        ---------------------------------------------------
        Das Lumped-Modell führt die Membran als EINEN Freiheitsgrad
        (Grundmode). Oberhalb weniger kHz schwingt eine reale Membran
        aber längst nicht mehr kolbenförmig: sie bildet Knotenringe. Die
        axialsymmetrischen Moden der unter Spannung stehenden
        Kreismembran sind

            psi_m(r) = J0(x_m r/a),   x_m = m-te Nullstelle von J0,
            omega_m  = omega_1 · x_m/x_1.

        Bei GLEICHFÖRMIGER Druckbelastung (die Annahme des Lumped-/
        1D-Pfads) folgt aus der modalen Zerlegung w = Σ q_m psi_m

            q_m (K_m − omega² M_m) = Δp · A_m,   A_m = ∫ psi_m dS,
            U = j omega Σ q_m A_m
            => Y_ak = Σ_m 1/Z_m  — die Moden liegen PARALLEL.

        Mit M_m^mech = sigma·pi a²·J1(x_m)² und A_m = 2 pi a² J1(x_m)/x_m
        wird die akustische Modenmasse

            M_A,m = M_m^mech / A_m² = sigma·x_m²/(4 pi a²)
                  = M_A,1 · (x_m/x_1)²,

        die Nachgiebigkeit C_A,m = 1/(omega_m² M_A,m). Die GRUNDMODE
        bleibt exakt die kalibrierte (M_A_mem, C_A_eff) — alle
        bestehenden Anker (f_res, Empfindlichkeit, Pull-in) sind
        unberührt; die höheren Moden kommen additiv hinzu.

        Wirkung: im massegesteuerten Hochton trägt Mode m den Anteil
        (x_1/x_m)² zur Volumenschnelle bei (Mode 2: 19 %, Mode 3: 7.7 %)
        — die Membran wird akustisch "weicher", die scharfe
        Einmoden-Auslöschung verschmiert.

        BEWUSSTE NÄHERUNGEN (dokumentiert, nicht angepasst):
        * omega_1 ist hier die UNGESOFTETE Spannungsresonanz
          1/sqrt(M_A_mem·C_A_mem) — die elektrostatische Feder-
          Erweichung ist auf die Grundmode kalibriert und wird auf die
          höheren Moden NICHT übertragen (sie wirkt dort schwächer).
        * Die Filmdämpfung R wird für alle Moden gleich angesetzt. Höhere
          Moden verschieben die Spaltluft über kürzere Strecken, ihr
          echter Widerstand ist kleiner — die Näherung DÄMPFT sie also
          eher zu stark (konservativ).
        Wer die Moden voll gekoppelt will, nimmt den 3D-Feldlöser: der
        führt die Membranen ohnehin als Felder ohne Modenabschneidung.
        """
        if self.membrane_modes <= 1:
            return []
        w1 = 1.0 / np.sqrt(self.M_A_mem * self.C_A_mem)
        out = []
        if self.r_post <= 0.0:
            x = self._J0_ZEROS
            for m in range(1, self.membrane_modes):
                rat = x[m] / x[0]
                M_m = self.M_A_mem * rat**2
                C_m = 1.0 / ((w1 * rat) ** 2 * M_m)
                out.append((M_m, C_m))
            return out
        # RINGMEMBRAN: das Massenverhältnis ist nicht mehr (z_m/z_1)²,
        # sondern der exakte Quotient der Modenintegrale I2/I1² — die
        # Frequenzstaffelung bleibt z_m/z_1 (s. _ring_modes).
        md = self._ring_modes()
        mu = md["I2"] / md["I1"] ** 2
        for m in range(1, self.membrane_modes):
            rat = md["z"][m] / md["z"][0]
            M_m = self.M_A_mem * float(mu[m] / mu[0])
            C_m = 1.0 / ((w1 * rat) ** 2 * M_m)
            out.append((M_m, C_m))
        return out

    def _modal_internal_Z(self, omega, h_film):
        """Innere Umverteilungsimpedanz der HÖHEREN Membranmoden.

        WAS HIER FEHLTE
        ---------------
        Das Ketten-Zweitor trägt den NETTO-Volumenfluss der Membran zu den
        Bohrungen — für die Kolbenmode ist das vollständig. Eine höhere
        Mode J0(z_m·r/a) schiebt die Spaltluft zusätzlich ZWISCHEN ihren
        Knotenringen hin und her, ohne dass dabei netto Luft die Platte
        verlässt. Diese Umverteilung ist dissipativ und träge, und sie kam
        im Modell bisher überhaupt nicht vor: die Modenzweige trugen seit
        Gegenprobe 31 nur noch die Materialdämpfung und hatten Güten um
        1e4 (Gegenprobe 34 hielt das als Grenze fest).

        HERLEITUNG (kein Fit)
        ---------------------
        Reynolds im Spalt mit der Filmleitfähigkeit K_f(ω) und der
        homogenisierten Lochadmittanz Y_h (Volumenfluss je Fläche und Pa):

            K_f·∇²p − Y_h·p = v(r),   v = v̂·ψ_m,  ∇²ψ_m = −k_m²·ψ_m
            =>  p = −v̂·ψ_m / (K_f·k_m² + Y_h)

        Die Modenimpedanz folgt aus Kraft je NETTO-Fluss, also mit
        ∫ψ_m² dA = S·J1(z_m)² und ∫ψ_m dA = S·2J1(z_m)/z_m:

            Z_m = [S·J1²/(K_f k_m² + Y_h)] / [S²·4J1²/z_m²]
                = 1 / (4π·(K_f + Y_h·a²/z_m²))          mit k_m = z_m/a.

        Bemerkenswert: OHNE Löcher ist das MODENUNABHÄNGIG — das z_m² der
        Bezugsgröße kürzt sich exakt gegen das 1/k_m² des Drucks. Mit
        K_f = (h³/12μ)/Φ(ω) ist der lochfreie Grenzfall
        Z = 3μ/(π·h³)·Φ(ω), also genau die schon verifizierte
        Frequenzkorrektur des Spaltfilms — Poiseuille bei tiefen
        Frequenzen, laterale Trägheit zu hohen hin.

        Die LOCHENTLASTUNG Y_h·a²/z_m² ist unverzichtbar: bei dicht
        gelochten Platten drainiert jede Zelle lokal, dann gibt es kaum
        modenweite Umverteilung. Sie verschwindet wie 1/z_m² — feine
        Moden „sehen" die Bohrungen nicht mehr. Der lochfreie Grenzfall
        ist also genau dort scharf, wo der Term gebraucht wird.

        NUR für m >= 2. Die Grundmode ist im Ketten-Zweitor vollständig
        enthalten (das Spaltfeld mit ihrem Profil als Quelle und Gewicht,
        1D geschlossen, 2D auf dem Gitter, Gegenprobe 79) — sie hier
        nochmals zu belasten wäre die Doppelzählung, die Gegenprobe 31
        beseitigt hat.

        Näherung, bewusst: der Modenradius ist a_mem, der Film reicht nur
        bis a_bp. Für a_bp < a_mem ist die Umverteilung damit leicht
        überschätzt.
        """
        omega = np.asarray(omega, dtype=float)
        K_f = ((h_film**3 / (12.0 * MU_AIR))
               / self._film_R_dynamic(omega, h_film))
        if self.n_th > 0 and self.S_bp > 0.0:
            Z_h = self._hole_impedance(omega, self.r_th, self.t_bp,
                                       self.n_th, end_correction=True)
            Y_h = 1.0 / (Z_h * self.S_bp)
        else:
            Y_h = 0.0
        out = []
        if self._r_iw <= 0.0:
            # Modenradius ist der wirksame (Randschicht, Gegenprobe 62)
            for m in range(1, self.membrane_modes):
                z_m = self._J0_ZEROS[m]
                out.append(1.0 / (4.0 * np.pi
                                  * (K_f + Y_h * self._a_w**2 / z_m**2)))
            return out
        # RINGMEMBRAN: allgemein Z_m = (I2/I1²)/(S·(K_f·k_m² + Y_h)); für
        # die Vollmembran ist I2/I1² = z²/4 und das reduziert sich exakt
        # auf die Zeile darüber.
        md = self._ring_modes()
        for m in range(1, self.membrane_modes):
            z_m = md["z"][m]
            fac = float(md["I2"][m] / md["I1"][m] ** 2)
            out.append(fac / (self.S_mem
                              * (K_f * (z_m / self.a_mem) ** 2 + Y_h)))
        return out

    def _modal_split_factor(self):
        """Normierung der Modenaufteilung, s_N = Σ_{j<=N} (z_1/z_j)^4.

        WARUM DAS NÖTIG IST
        -------------------
        Die statische Nachgiebigkeit einer Membran ist eine FESTE Zahl,
        πa⁴/(8T), unabhängig davon, mit wie vielen Moden man sie
        beschreibt. In der exakten Modalzerlegung verteilt sie sich als

            C_m = πa⁴/(8T) · 32/z_m⁴,   Σ_m C_m = πa⁴/(8T)

        (Rayleigh-Summe Σ 1/z_m⁴ = 1/32, s. Gegenprobe 42). Die
        Grundmode allein trägt davon nur 32/z_1⁴ = 95.68 %.

        Unser Ein-Freiheitsgrad-Modell ist aber KEINE Mode-1 dieser Reihe,
        sondern die klassische Lumped-Näherung: Nachgiebigkeit = exakter
        statischer Wert, Masse so, dass die Grundresonanz exakt ist
        (8/j01², Gegenprobe 55). Für einen Freiheitsgrad ist das richtig. Legt man die höheren
        Moden ADDITIV daneben (jede mit C_A_mem·(z_1/z_m)^4), zählt die
        Reihe die Nachgiebigkeit doppelt: gemessen +0.30/+0.35/+0.36/+0.37
        dB Tiefton bei 2/3/4/5 Moden — ein Effekt, den es nicht gibt.

        Der Ausweg ohne Sprung bei N = 1: ALLE Zweigimpedanzen mit s_N
        multiplizieren. Die Admittanzen sinken damit um 1/s_N, die Summe
        der Nachgiebigkeiten wird für JEDES N exakt die des Ein-Moden-
        Modells, und weil Masse und Nachgiebigkeit jedes Zweigs im
        gleichen Verhältnis wandern, bleiben alle Modenresonanzen
        unverändert. N = 1 -> s_1 = 1: bitgleich zum Bestand.

        Hochtongrenzwert: die exakten Modenmassen erfüllen Σ 1/M_m = S/σ —
        eine vielmodige Membran verhält sich weit oberhalb aller
        Resonanzen wie ein freier KOLBEN. Ohne Normierung liefe unsere
        Reihe über diesen Wert hinaus (5 Moden −0.31 dB, 10 Moden +0.03,
        50 Moden +0.31 — sie wird mit mehr Termen SCHLECHTER); mit
        Normierung liegt sie bei 5/10/50 Moden 0.69/0.35/0.07 dB darunter
        und konvergiert monoton EXAKT auf den Kolben: mit dem Massenfaktor
        μ = 8/j01² ist s_∞·μ = (j01⁴/32)·(8/j01²) = j01²/4, jeder Zweig
        trägt dann für N -> ∞ genau die exakte Modenmasse und
        -nachgiebigkeit (Gegenprobe 55). Mit dem früheren 4/3 lief die
        Reihe 0.32 dB ÜBER den Kolben hinaus.

        Die elektrostatische Feder-Erweichung wirkt weiterhin nur auf die
        Grundmode; durch die Normierung wird ihr Beitrag um 1/s_N
        verdünnt (bei 13.5 % Erweichung und 5 Moden 0.05 dB).
        """
        if self.membrane_modes <= 1:
            return 1.0
        if self.r_post <= 0.0:
            x = self._J0_ZEROS
            return float(sum((x[0] / x[m]) ** 4
                             for m in range(self.membrane_modes)))
        # RINGMEMBRAN: C_m ∝ I1²/(z² I2) statt 1/z⁴ (s. _ring_modes).
        md = self._ring_modes()
        c = md["I1"] ** 2 / (md["z"] ** 2 * md["I2"])
        return float(np.sum(c[:self.membrane_modes]) / c[0])

    def _modal_parallel(self, omega, Z1, R, h_film=None):
        """Grundmode Z1 mit den höheren Moden PARALLEL schalten.

        Die höheren Zweige tragen zusätzlich ihre innere Umverteilung im
        Spaltfilm (s. :meth:`_modal_internal_Z`); ohne sie wären sie
        praktisch ungedämpft. Die Aufteilung ist nachgiebigkeits-erhaltend
        normiert (s. :meth:`_modal_split_factor`).
        """
        branches = self._higher_mode_branches()
        if not branches:
            return Z1
        Z_int = (self._modal_internal_Z(omega, h_film)
                 if h_film is not None else [0.0] * len(branches))
        Y = 1.0 / Z1
        for m, ((M_m, C_m), Zi) in enumerate(zip(branches, Z_int), start=1):
            Y = Y + 1.0 / (self._folie_R(omega, C_m, m) + Zi
                           + 1j * omega * M_m + 1.0 / (1j * omega * C_m))
        return self._modal_split_factor() / Y

    def _membrane_impedance(self, omega):
        """Serienimpedanz der Membran: Z = R + j*omega*M + 1/(j*omega*C_eff).

        Der Dämpfungsterm R ist der SPALTFILM-Widerstand, den die Piston-
        Bewegung der Membran erfährt (Škvor R_A_gap_front am polarisierten
        Frontspalt, frequenzkorrigiert Φ(ω) — bei tiefen Frequenzen reiner
        Widerstand, zu hohen hin mit lateraler Filmträgheit). So bedämpft
        der Spaltfilm die Grundmode DIREKT. Dazu kommt nur der Folien-
        verlust (hysteretisch, s. :meth:`_folienverlust`).

        Mit ``membrane_modes > 1`` treten die höheren (0,m)-Bessel-Moden
        PARALLEL hinzu (s. :meth:`_higher_mode_branches`); für
        ``membrane_modes = 1`` (Voreinstellung) bleibt das Ergebnis
        bit-für-bit das bisherige.
        """
        omega = np.asarray(omega, dtype=float)
        R = self._membrane_film_damping(omega, self.h_gap_front,
                                        self.R_A_gap_front)
        Z1 = (
            R
            + 1j * omega * self.M_A_mem
            + 1.0 / (1j * omega * self.C_A_eff)
        )
        return self._modal_parallel(omega, Z1, R, self.h_gap_front)

    def _membrane_film_damping(self, omega, h_film, R_A_gap):
        """Innere Materialdämpfung der Membran — OHNE Spaltfilm.

        KEINE DOPPELZÄHLUNG DES SPALTFILMS (Gegenprobe 31)
        --------------------------------------------------
        Bis Gegenprobe 30 stand hier ``R_A_mem + R_A_gap·Φ(ω)``: die
        Spaltfilm-Dämpfung wurde zusätzlich der Membranimpedanz
        zugeschlagen. Sie steckt aber bereits VOLLSTÄNDIG im
        Backplate/Spalt-Zweitor, das in derselben Kette in Serie folgt —
        nachweisbar an dessen Eingangsimpedanz bei kurzgeschlossenem Port
        und widerstandsarmen Bohrungen:

            Z_in = T12/T22 = R_A_gap   (Kolben-Kette: Verhältnis
                                        1.0004; Spaltfeld in 1D und 2D:
                                        κ = S·∫φ²/(∫φ)², das Gewicht der
                                        Grundmode, s. Gegenprobe 79 —
                                        früher als Profilfaktor 6/5
                                        gelesen)

        Der Membranfluss sah damit 2·R_gap statt R_gap. Physikalisch ist
        es EIN Weg — die Piston-Bewegung drückt die Spaltluft lateral zu
        den Senken —, also einmal zu zählen. Hier bleibt nur die
        Eigendämpfung der Folie (Folienverlust, Gegenprobe 61).

        BELEG am DRUCKEMPFÄNGER (der einzige unverfälschte Leitfall:
        Gradientenbauformen hängen an einer Auslöschung und reagieren auf
        jede Phasenänderung überempfindlich). Empfindlichkeit bei 4 kHz
        gegen den 3D-Feldlöser, der die Löcher diskret auflöst, bei
        konstanter Lochfläche:

            n_th      12     24     48     96    192
            einfach  -5.5   -1.3   +0.4   +0.4   +2.5   dB
            doppelt -10.8   -6.5   -4.5   -3.7   -0.5   dB

        Im Gültigkeitsbereich der Homogenisierung (48-96 Bohrungen) trifft
        die einfache Zählung den Feldlöser auf 0.4 dB, die doppelte liegt
        4 dB daneben. Bei sehr spärlichen Rastern (12-24) versagen beide —
        dort ist die azimutale Auflösung des 3D-Lösers nötig.
        (Stand Gegenprobe 31, 50 V. Mit dem in Gegenprobe 48 korrigierten
        3D-Löser und dem exakten Arbeitspunkt aus Gegenprobe 49 — der
        Prüfling läuft jetzt mit 45 V, weil 50 V genau auf seinem Pull-in
        liegen — lautet die Zeile „einfach“ −5.8 / −1.2 / +0.2 / +0.3 /
        −0.5 dB. Die Entscheidung bleibt dieselbe, und bei 192 Bohrungen
        fällt die frühere Unstimmigkeit von +2.5 dB weg.)

        ``h_film``/``R_A_gap`` bleiben in der Signatur, damit die
        Aufrufstellen unverändert lesbar sind.

        FOLIENVERLUST (Gegenprobe 61): hysteretisch auf der mechanischen
        Steifigkeit, R(ω) = η_1/(ω·C_A_mem) (s. :meth:`_folienverlust`).
        """
        return self._folie_R(omega, self.C_A_mem, 0)

    def _folie_R(self, omega, C, m):
        """Akustischer Widerstand des Folienverlusts der Mode m mit der
        mechanischen Nachgiebigkeit C: η_m/(ω·C) — eine Steifigkeit
        K·(1 + j·η_m) in der Impedanz K/(jω)."""
        omega = np.maximum(np.asarray(omega, dtype=float), 1e-30)
        return self._folie_eta[m] / (omega * C)

    def _folienverlust(self):
        """Wirksame Verlustfaktoren η_m der Membranmoden (Gegenprobe 61).

        PHYSIK. Die Folie verliert Energie über den komplexen E-Modul
        E·(1 + j·η) ihres Werkstoffs (s. MATERIALS). Bei einer VORGESPANNTEN
        Folie ist das aber nur ein kleiner Teil der Modenenergie: die Arbeit
        gegen die statische Vorspannung T ist in erster Ordnung verlustfrei,
        denn die Dehnung, die die Auslenkung dabei erzeugt (w'²/2), ist
        quadratisch und die Vorspannung selbst statisch; verlustbehaftet
        ist allein die Biegeenergie (Dissipationsverdünnung; Fedorov et al.,
        Phys. Rev. B 99, 054107, 2019, Gl. 7 und 12). Damit gilt je Mode

            η_m = η · U_Biegung/U_gesamt = η · ∂ln ω_m²/∂ln D,

        ausgewertet an der exakten Eigenwertgleichung der eingespannten
        Platte unter Zug (s. _platten_verduennung). Die Biegeenergie sitzt
        vor allem in der Randschicht der Breite λ·a = √(D/T) an der
        Einspannung; ohne Pfosten ist η_m ≈ η·(λ + z_m²·λ²), λ = √(D/(T a²)),
        für reale Folien 0,1…0,7 % von η (PET 6 µm, 45 N/m: Güte rund
        13 000; B&K-Nickel: rund 150 000). Mit Pfosten kommt dessen Rand
        dazu.

        FORM. Hysteretisch, also frequenzunabhängig auf der Steifigkeit:
        2D-Kette R = η_m/(ω·C_m), 3D-Feld T·(1 + j·η_1) — in beiden
        Modellen dieselbe Zahl und dieselbe Frequenzabhängigkeit. Das 3D-
        Feld hat keinen Biegeoperator; alle seine Formen tragen deshalb den
        Verlustfaktor der Grundmode (höhere Moden real etwas mehr, s. η_m).

        Spannung T ist die physikalische der Membran (_T_mech: vorgegeben
        oder die, deren wirksame Membran f_res trifft), die Eigenwerte die
        der GEOMETRISCHEN Membran (Radius a, Pfosten r_i) — die Platten-
        gleichung enthält die Randschicht selbst. Nebenbei fällt f = ω/ω_T
        je Mode ab (_platte_f, Gültigkeit der Randschicht, Gegenprobe 62).
        Ohne Lösung der Eigenwertgleichung (sollte nicht vorkommen) die
        Randschicht-Näherung λ + z²λ² bzw. f = NaN.
        """
        n = len(self._ring_modes()["z"])
        z = (np.array(self._J0_ZEROS[:n], dtype=float) if self.r_post <= 0.0
             else np.asarray(self._ring_eigen(self.rho_post, n)["z"],
                             dtype=float))
        T = self._T_mech
        a = self.a_mem
        D = self._D_plate
        lam = np.sqrt(D / (T * a * a))
        q = np.empty(z.size)
        f = np.full(z.size, np.nan)
        for m, zm in enumerate(z):
            res = None
            if _HAS_SCIPY:
                try:
                    res = _platten_verduennung(zm, D, T, self.sigma_mem, a,
                                               self.r_post)
                except (ValueError, ArithmeticError):
                    res = None
            q[m] = res[0] if res is not None else lam + (zm * lam) ** 2
            if res is not None:
                f[m] = res[1]
        self._platte_f = f
        return self.mat_eta * q

    def _membrane_impedance_passive(self, omega):
        """Serienimpedanz der PASSIVEN Rückmembran (K67-Bauform, Niere).

        Im Nierenmodus liegt die Rückmembran auf Backplate-Potential —
        kein Feld, keine Feder-Erweichung: es gilt die unpolarisierte
        Nachgiebigkeit C_A_mem (gleiches Material/Tuning wie vorn). Die
        Dämpfung kommt wie bei der Frontmembran aus dem Spaltfilm — hier am
        NOMINALEN Rückspalt h_gap (unpolarisiert, keine Durchbiegung), also
        R_A_gap.
        """
        omega = np.asarray(omega, dtype=float)
        R = self._membrane_film_damping(omega, self.h_gap, self.R_A_gap)
        Z1 = (
            R + 1j * omega * self.M_A_mem
            + 1.0 / (1j * omega * self.C_A_mem)
        )
        return self._modal_parallel(omega, Z1, R, self.h_gap)

    # ======================================================================
    # Beugung / Druckstau am Kapselkörper
    # ======================================================================
    def _modal_source_scale(self, omega, theta, F_mode1):
        """Korrekturfaktor p_eff/p_1 des MODENABHÄNGIGEN Quelldrucks.

        Jede Membranmode wird von ihrer eigenen Galerkin-Projektion
        <p_f · psi_0m> getrieben, nicht von einem gemeinsamen Skalar
        (Šimonová/Honzík, JASA 159, 4512 (2026), Gl. 5 + 24). Im
        Kettenmodell liegen die Moden PARALLEL an demselben Spaltknoten,
        deshalb lässt sich das exakt auf eine Ersatzquelle zusammenziehen:

            Σ_m Y_m (p_m − p_gap) = (Σ_m Y_m)·(p_eff − p_gap),
            p_eff = Σ_m Y_m p_m / Σ_m Y_m.

        Das ist keine Näherung, solange alle Moden an denselben
        nachgelagerten Knoten koppeln — im 1D/2D-Pfad ist das der Fall.
        Zurückgegeben wird p_eff/p_1, weil die Kette bereits p_1 führt.

        Die Modenfaktoren p_m/p_1 kommen aus derselben Projektion wie die
        Grundmode:
          * mit Beugung aus der Kalotten-/BEM-Oberflächenmittelung mit
            dem Gewicht J0(z_0m·r/a_mem),
          * ohne Beugung (freie ebene Welle) in geschlossener Form
                D_m(u) = z_0m²·J0(u)/(z_0m² − u²),   u = k·a_mem·sin(theta),
            dem Bessel-Produktintegral (Gl. A2).

        Bei ``membrane_modes = 1`` bleibt nur die Grundmode: der Faktor ist
        dann mit Beugung exakt 1 (die Kette führt bereits die richtige
        Projektion) und ohne Beugung D_1(u) — der APERTUREFFEKT der freien
        Membran, den der Pfad ohne Körper bisher gar nicht kannte.
        """
        omega = np.atleast_1d(np.asarray(omega, dtype=float))
        theta = np.atleast_1d(np.asarray(theta, dtype=float))
        z = self._J0_ZEROS
        nm = self.membrane_modes

        # Modenfaktoren p_m/p_1, Form (nm, Nomega, Ntheta)
        if self.include_diffraction and _HAS_SCIPY:
            if nm == 1:
                return np.ones((omega.size, theta.size), dtype=complex)
            if self.axial_body_model == "bem":
                # Die Kette führt hier F_1 aus dem BEM — die Verhältnisse
                # müssen aus DEMSELBEN Körper kommen, sonst mischen sich
                # flache Stirnfläche und Kugelkalotte in einer Größe.
                # Derselbe Lösungsgang, nur andere Projektion.
                F_all, _ = self._bem_front_modes(omega, theta)
                rel = F_all / F_all[0]
            else:
                rel = [np.ones((omega.size, theta.size), dtype=complex)]
                for m in range(1, nm):
                    F_m, _ = self._diffraction_factors(omega, theta,
                                                       mode=m + 1)
                    rel.append(F_m / F_mode1)
                rel = np.array(rel)
        elif self.r_post > 0.0:
            # RINGMEMBRAN im Freifeld: dasselbe Lommel-Integral, nur mit
            # der Ringmodenform. Mit C0(z) = 0 und C1(zρ) = 2/(πzρ) ist
            #     ∫ψ_m J0(u r/a) dA / ∫ψ_m dA
            #       = 2[z·C1(z)·J0(u) − (2/π)·J0(uρ)] / ((z²−u²)·I1),
            # und der Zähler verschwindet bei u = z exakt mit dem Nenner
            # (Wronski) — die Singularität ist hebbar wie im Vollkreis.
            # (wirksame Membran: Radius a_w, Pfosten r_iw, Integrale über
            # S_w — Randschicht, Gegenprobe 62)
            md = self._ring_modes()
            rho = self._rho_w
            u = np.outer(omega / C_AIR * self._a_w, np.sin(theta))
            D = []
            for m in range(nm):
                zm = md["z_w"][m]
                C1 = (_besselj(1, zm) * _bessely(0, zm * rho)
                      - _bessely(1, zm) * _besselj(0, zm * rho))
                num = (zm * C1 * _besselj(0, u)
                       - (2.0 / np.pi) * _besselj(0, u * rho))
                den = zm**2 - u**2
                lim = ((zm * C1 * _besselj(1, zm)
                        - (2.0 * rho / np.pi) * _besselj(1, zm * rho))
                       / (2.0 * zm))
                safe = np.where(np.abs(den) < 1e-9, 1.0, den)
                Dm = np.where(np.abs(den) < 1e-9, lim, num / safe)
                D.append((2.0 * Dm / md["I1_w"][m]).astype(complex))
            rel = np.array(D)                      # absolut, wie unten
        else:
            # bewegt wird die wirksame Membran (Randschicht, Gegenprobe 62)
            u = np.outer(omega / C_AIR * self._a_w, np.sin(theta))
            D = []
            for m in range(nm):
                den = z[m] ** 2 - u**2
                # Hebbare Singularität bei u = z_0m: Grenzwert z*J1(z)/2
                safe = np.where(np.abs(den) < 1e-9, 1.0, den)
                Dm = z[m] ** 2 * _j0_mode(u) / safe
                if _HAS_SCIPY:
                    from scipy.special import j1 as _j1_ms
                    lim = 0.5 * z[m] * _j1_ms(z[m])
                    Dm = np.where(np.abs(den) < 1e-9, lim, Dm)
                D.append(Dm.astype(complex))
            # ABSOLUT, nicht auf die Grundmode normiert: der Pfad ohne
            # Beugung führt in der Kette den UNIFORMEN Druck p = 1 und
            # kennt den Aperturfaktor bisher gar nicht. Im Beugungspfad
            # ist es umgekehrt — dort trägt die Kette bereits F_1.
            rel = np.array(D)

        if nm == 1:
            return rel[0] if rel.ndim == 3 else rel

        # Modenadmittanzen Y_m(omega) — es müssen GENAU dieselben Zweige
        # sein, die _modal_parallel danach parallel schaltet, sonst
        # gewichtet die Ersatzquelle anders als das Netzwerk rechnet.
        # Insbesondere gehört die innere Umverteilung im Spaltfilm
        # (_modal_internal_Z) dazu: ohne sie sind die höheren Zweige
        # praktisch ungedämpft, ihre Admittanz schießt an der eigenen
        # Resonanz hoch und zieht p_eff dort auf p_m — im Frequenzgang
        # als scharfe Senke bei der zweiten Modenfrequenz sichtbar, die
        # es in der Messung nicht gibt (Gegenprobe 43).
        # Der gemeinsame Normierungsfaktor s_N von _modal_split_factor
        # kürzt sich hier heraus (Zähler und Nenner), deshalb steht er
        # nicht dabei.
        R = self._membrane_film_damping(omega, self.h_gap_front,
                                        self.R_A_gap_front)
        R = np.asarray(R, dtype=complex) * np.ones_like(omega, dtype=complex)
        Y = [1.0 / (R + 1j * omega * self.M_A_mem
                    + 1.0 / (1j * omega * self.C_A_eff))]
        Z_int = self._modal_internal_Z(omega, self.h_gap_front)
        for m, ((M_m, C_m), Zi) in enumerate(
                zip(self._higher_mode_branches(), Z_int), start=1):
            Y.append(1.0 / (self._folie_R(omega, C_m, m) + Zi
                            + 1j * omega * M_m + 1.0 / (1j * omega * C_m)))
        Y = np.array(Y)[:, :, None]                 # (nm, Nomega, 1)
        return np.sum(Y * rel, axis=0) / np.sum(Y, axis=0)

    def _cap_mode_quad(self, n_nodes=48, mode=1):
        """Knoten u und NORMIERTE Modengewichte der Membrankalotte.

        Der Antrieb einer Membranmode ist nicht der Flächenmittelwert des
        Frontdrucks, sondern die Galerkin-Projektion <p_f · psi> / <psi>
        (Šimonová/Honzík, JASA 159, 4512 (2026), Gl. 5; klassisch bereits
        bei Lavergne et al.). Für die Grundmode ist das Gewicht die
        Modenform selbst,

            w(r) = J0(z01 · r / a_mem),

        auf die Kalotte abgebildet über r = R_body · sin(psi), also
        w(u) = J0(z01 · sqrt(1−u²) · R_body / a_mem) mit u = cos(psi).
        Die Integration läuft über dA = 2π R² du, deshalb ist die
        Gauss–Legendre-Quadratur direkt in u exakt richtig.

        ``mode`` wählt die Bessel-Mode (1 = Grundmode); die höheren
        brauchen dasselbe Gewicht mit ihrer eigenen Nullstelle z_0m und
        werden für den modenabhängigen Quelldruck benötigt
        (s. :meth:`_modal_source_scale`).

        Rückgabe: (u, w) mit Σ w = 1, sodass <f>_Mode = Σ w_i f(u_i).
        Für eine Punktmembran (u0 → 1) leere Arrays — dort ist C_n = 1.

        Grenzfall w ≡ 1 wäre das bisherige flächengleiche Mittel; der
        Unterschied ist im Freifeld A(u) = 2J1(u)/u gegen
        D(u) = z01²J0(u)/(z01²−u²) und wird in Gegenprobe 33 geprüft.
        """
        u0 = self._cap_cos
        if (1.0 - u0) < 1e-9:
            return np.empty(0), np.empty(0)
        x, w = np.polynomial.legendre.leggauss(int(n_nodes))
        u = 0.5 * (1.0 + u0) + 0.5 * (1.0 - u0) * x        # -> [u0, 1]
        wq = 0.5 * (1.0 - u0) * w
        s = np.sqrt(np.clip(1.0 - u * u, 0.0, None))       # sin(psi)
        # Klammerung am EIGENEN Membranrand (und, bei Mitten-
        # terminierung, am Pfostenrand): dort ist die Modenform null.
        wq = wq * self._membrane_mode_weight(s * self.R_body,
                                             max(int(mode), 1))
        tot = float(np.sum(wq))
        if not np.isfinite(tot) or abs(tot) < 1e-300:
            return np.empty(0), np.empty(0)
        return u, wq / tot

    def _wirk_membran(self, T):
        """Wirksame Membran unter der Spannung T (Randschicht, Gegenprobe 62).

        Die eingespannte Folie ist am Rand eine Platte unter Zug und biegt
        sich in einer Randschicht der Breite ℓ = √(D/T) in die Einspannung
        (w = w' = 0). Außerhalb der Schicht ist sie Membran; deren Lösung
        erfüllt w = ℓ·∂w/∂n und verschwindet um ℓ vor dem Rand. In erster
        Ordnung ist die Folie deshalb eine Membran mit dem wirksamen Radius
        a_w = a − ℓ, am Pfosten r_iw = r_i + ℓ; die Volumenverschiebung in
        der Schicht selbst ist von der Ordnung λ². Mit _RANDSCHICHT = False
        ist ℓ = 0 und alles bitgleich die geometrische Membran.

        Rückgabe in der Bezugsgröße a_mem (u = (r/a_mem)², S_mem):
            ell, a_w, r_iw, u_w = (a_w/a)², u_iw = (r_iw/a)², rho_w = r_iw/a_w,
            z1  — Grundeigenwert k1·a_mem (= z1(ρ_w)·a/a_w),
            g   — Nachgiebigkeit relativ zu πa⁴/(8T) (= u_w²·g(ρ_w)),
            phi_umax, phi_max, m1, m2 — Lage und Wert des Maximums der
                  statischen Form und ihre Momente ∫φ du, ∫φ² du (φ_max = 1).
        """
        a = self.a_mem
        # Das Gatter gilt der PHYSIKALISCHEN Folie, auch ohne Randschicht
        ell_ph = float(np.sqrt(self._D_plate / T))
        if not (np.isfinite(ell_ph) and ell_ph < 0.25 * (a - self.r_post)):
            raise ParameterFehler("randschicht", ell=ell_ph * 1e6, T=T)
        ell = ell_ph if self._RANDSCHICHT else 0.0
        a_w = a - ell
        r_iw = self.r_post + ell if self.r_post > 0.0 else 0.0
        u_w = (a_w / a) ** 2
        u_iw = (r_iw / a) ** 2
        rho_w = r_iw / a_w
        if r_iw <= 0.0:
            z1w = self._J0_ZEROS[0]
            g_w = 1.0
            # Parabel: die Momente sind exakt bekannt — keine Quadratur,
            # damit der Bestand ohne Randschicht BITGLEICH bleibt.
            phi_umax, phi_max = 0.0, 1.0
            m1, m2 = 0.5 * u_w, u_w / 3.0
        else:
            z1w = float(self._ring_eigen(rho_w, 1)["z"][0])
            g_w = _ring_compliance_factor(rho_w)
            s_i = u_iw / u_w
            # Maximum in geschlossener Form: dφ/ds = −1 − (1−s_i)/(s·ln s_i)
            s_max = float(np.clip(-(1.0 - s_i) / np.log(s_i), s_i, 1.0))
            phi_max = float(_ring_static_shape(s_max, s_i))
            phi_umax = u_w * s_max
            # Momente per Gauss–Legendre (glatter Integrand auf [s_i, 1])
            _xq, _wq = np.polynomial.legendre.leggauss(512)
            _sq = 0.5 * (1.0 + s_i) + 0.5 * (1.0 - s_i) * _xq
            _wq = 0.5 * (1.0 - s_i) * _wq
            _pq = _ring_static_shape(_sq, s_i) / phi_max
            m1 = u_w * float(np.dot(_wq, _pq))
            m2 = u_w * float(np.dot(_wq, _pq**2))
        return dict(ell=ell, a_w=a_w, r_iw=r_iw, u_w=u_w, u_iw=u_iw,
                    rho_w=rho_w, z1=z1w * (a / a_w), g=u_w**2 * g_w,
                    phi_umax=phi_umax, phi_max=phi_max, m1=m1, m2=m2)

    def _form(self, u):
        """Statische Form der wirksamen Membran über u = (r/a_mem)²,
        unnormiert (Maximum _phi_max), außerhalb [u_iw, u_w] null.

        Die (Ring-)Form der Membran mit den wirksamen Rändern (s.
        _ring_static_shape, _wirk_membran) in u/u_w. Ohne Randschicht ist
        u_w = 1 und das bitgleich _ring_static_shape(u, u_post).
        """
        u = np.asarray(u, dtype=float)
        if self._u_iw <= 0.0:
            return np.maximum(1.0 - u / self._u_w, 0.0)
        return _ring_static_shape(u / self._u_w, self._u_iw / self._u_w)

    def _ring_modes(self):
        """Eigenwerte und Modenintegrale der Membran (gecacht).

        OHNE Mittenterminierung sind das die bekannten J0-Nullstellen mit
        ψ_m(r) = J0(z_m·r/a). MIT Mittenterminierung ist die Membran ein
        RING, und die Modenform ist die Zylinderfunktions-Kombination, die
        an BEIDEN Rändern verschwindet:

            ψ_m(r) = J0(k r)·Y0(k r_i) − Y0(k r)·J0(k r_i) =: C0(k r),
            Eigenwertgleichung  C0(k a) = 0.

        Zurückgegeben wird ein dict mit

            z   — z_m = k_m·a_mem,
            I1  — ∫ψ_m dA / S_mem,
            I2  — ∫ψ_m² dA / S_mem,

        beides in GESCHLOSSENER Form. Mit C1(x) = J1(x)Y0(kr_i) −
        Y1(x)J0(kr_i), C0(z) = 0 und der Wronski-Identität
        C1(z·ρ) = 2/(π·z·ρ):

            I1 = 2·[C1(z)/z − 2/(π z²)],
            I2 = C1(z)² − 4/(π² z²).

        Daraus folgen Modenmasse und -nachgiebigkeit exakt:

            M_m = ρ_s·(I2/I1²)/S,   C_m = S·I1²·a²/(T·z²·I2),

        und die Summe Σ C_m trifft die statische Nachgiebigkeit der
        Ringmembran auf acht Stellen (Gegenprobe 45) — das ist die
        Verallgemeinerung der Rayleigh-Summe Σ1/z⁴ = 1/32.
        """
        cached = getattr(self, "_ring_mode_cache", None)
        if cached is not None:
            return cached
        n = max(self.membrane_modes, len(self._J0_ZEROS))
        if self._r_iw <= 0.0:
            z = np.array(self._J0_ZEROS[:n], dtype=float)
            j1z = _j1_mode(z)
            md = dict(z=z, I1=2.0 * j1z / z, I2=j1z**2)
        else:
            md = self._ring_eigen(self._rho_w, n)
        # WIRKSAME Membran (Randschicht, Gegenprobe 62) in der Bezugsgröße
        # a_mem: k·a_mem = z_w·a/a_w, die Integrale über S_mem statt S_w.
        # Ohne Randschicht sind beide Faktoren exakt 1.
        sc, uw = self.a_mem / self._a_w, self._u_w
        self._ring_mode_cache = dict(
            z=md["z"] * sc, I1=md["I1"] * uw, I2=md["I2"] * uw,
            z_w=md["z"], I1_w=md["I1"], I2_w=md["I2"])
        return self._ring_mode_cache

    @staticmethod
    def _ring_eigen(rho, n):
        """Erste ``n`` Ringmoden zu rho = r_i/a: dict(z, I1, I2).

        Herleitung und Bedeutung s. :meth:`_ring_modes`. Als eigene
        Funktion, damit Gegenprobe 45 die Reihe über HUNDERTE Moden
        summieren kann, ohne dafür eine Kapsel bauen zu müssen.
        """
        f = (lambda x: _besselj(0, x) * _bessely(0, x * rho)
             - _bessely(0, x) * _besselj(0, x * rho))
        z, x0 = [], 1e-6
        step = 0.02 * np.pi / max(1.0 - rho, 1e-3)
        prev = f(x0)
        while len(z) < n and x0 < 1.0e5:
            x1 = x0 + step
            cur = f(x1)
            if np.isfinite(prev) and np.isfinite(cur) and prev * cur < 0:
                lo, hi = x0, x1
                for _ in range(80):              # Bisektion, robust
                    mid = 0.5 * (lo + hi)
                    if f(lo) * f(mid) <= 0.0:
                        hi = mid
                    else:
                        lo = mid
                z.append(0.5 * (lo + hi))
            x0, prev = x1, cur
        if len(z) < n:
            raise ParameterFehler("ring_eigenwerte")
        z = np.array(z, dtype=float)
        C1 = (_besselj(1, z) * _bessely(0, z * rho)
              - _bessely(1, z) * _besselj(0, z * rho))
        return dict(z=z, I1=2.0 * (C1 / z - 2.0 / (np.pi * z**2)),
                    I2=C1**2 - 4.0 / (np.pi**2 * z**2))

    def _membrane_mode_weight(self, r, mode=1):
        """Modengewicht ψ_m(r), außerhalb der Membran 0.

        Gewicht der Galerkin-Projektion des Frontdrucks auf die
        (0,m)-Membranmode (s. :meth:`_cap_mode_quad`); für Flächenstücke
        jenseits des Membranrandes — und, bei Mittenterminierung, INNERHALB
        des Pfostens — null, weil dort keine Mode sitzt. ``mode`` ist
        1-basiert, ``mode=1`` ist die Grundmode. Die Normierung ist
        beliebig: überall, wo das Gewicht auftritt, steht es in einem
        Quotienten mit seiner eigenen Summe.
        """
        # Moden der WIRKSAMEN Membran (Randschicht, Gegenprobe 62): sie
        # enden um ℓ = √(D/T) vor den Einspannungen; ohne Randschicht
        # bitgleich die geometrischen.
        r = np.asarray(r, dtype=float)
        if self._r_iw <= 0.0:
            x = self._J0_ZEROS[mode - 1] * np.clip(r / self._a_w, 0.0, 1.0)
            return _j0_mode(x)
        z = self._ring_modes()["z_w"][mode - 1]
        x = z * np.clip(r / self._a_w, self._rho_w, 1.0)
        return (_besselj(0, x) * _bessely(0, z * self._rho_w)
                - _bessely(0, x) * _besselj(0, z * self._rho_w))

    def _diffraction_factors(self, omega, theta, mode=1):
        """Druckfaktoren an Membran und Rückeinlässen inkl. Beugung.

        DRUCKSTAU UND ABSCHATTUNG AM KAPSELKÖRPER
        -----------------------------------------
        Sobald die Wellenlänge in die Größenordnung des Gehäuses kommt
        (ka >~ 1), verändert der Kapselkörper das Schallfeld: frontal
        staut sich der Druck auf (bis +6 dB an der starren Wand), seitlich
        und rückwärtig wird abgeschattet. Deshalb richtet JEDES Mikrofon —
        auch ein idealer Druckempfänger — zu hohen Frequenzen hin immer
        stärker. Grundlage ist die klassische Reihenlösung der Streuung
        einer ebenen Welle an der STARREN KUGEL (Morse, "Vibration and
        Sound"; Konvention e^{-i omega t}):

            p(a, psi)/p0 = i/(ka)^2 * Sum_n (2n+1)(-i)^n P_n(cos psi)
                                              / h'_n^(1)(ka)

        psi = Winkel zwischen Aufpunktrichtung und Einfallsrichtung
        (Vereinfachung über die Wronski-Identität j h' - j' h = i/x^2).
        Die Reihe enthält automatisch:
          * den Druckstau am vorderen Pol (|p| -> 2 fuer ka -> oo),
          * die Abschattung inkl. Antipoden-Hellfleck (kriechende Wellen),
          * die verlaengerte Beugungslaufzeit um den Koerper (fuer ka -> 0
            wird die effektive Front-Rueck-Distanz 1.5 * 2R — der bekannte
            Dipol-Streufaktor 3/2 der starren Kugel).

        APERTUREFFEKT DER MEMBRAN: die ausgedehnte Membran mittelt die
        Druckverteilung über ihre Fläche — bei schrägem Einfall löschen
        sich Beiträge hoher Frequenzen teilweise aus. Modelliert als
        gemittelte Kugelkalotte am vorderen Pol; die azimutale
        Mittelung ist über das Legendre-Additionstheorem exakt:
            <P_n(cos psi)>_Ring    = P_n(cos alpha) * P_n(cos theta)
            <P_n(cos psi)>_Kalotte = C_n * P_n(cos theta)

        Die Kalottenmittelung ist MODENGEWICHTET, nicht flächengleich
        (s. :meth:`_cap_mode_quad`): der Antrieb einer Membranmode ist die
        Galerkin-Projektion <p_f · psi> und nicht der schlichte Flächen-
        mittelwert. Für die Grundmode J0(z01·r/a) unterscheiden sich die
        beiden im Freifeld-Grenzfall als
            Flächenmittel  A(u) = 2·J1(u)/u
            Projektion     D(u) = z01²·J0(u)/(z01² − u²),   u = k·a·sin θ
        A(u) hat bei u = 3.83 eine Nullstelle, die die Grundmode gar nicht
        hat — ihre erste liegt bei u = 5.52. Das flächengleiche Mittel
        erzeugt dort also eine Auslöschung, die es physikalisch nicht
        gibt (Gegenprobe 33).

        Rückgabe: (F_front, F_rear) komplex, Form (len(omega), len(theta)),
        konjugiert in die hier verwendete e^{+j omega t}-Konvention.
        """
        omega = np.atleast_1d(np.asarray(omega, dtype=float))
        theta = np.atleast_1d(np.asarray(theta, dtype=float))
        ka = omega * self.R_body / C_AIR
        n_max = int(np.max(ka)) + 12
        ct = np.cos(theta)

        # Legendre-Polynome per Aufwärtsrekurrenz:
        # (n+1) P_{n+1}(x) = (2n+1) x P_n(x) - n P_{n-1}(x)
        def _legendre_table(x, nmax):
            x = np.atleast_1d(x)
            tab = [np.ones_like(x), x.copy()]
            for n in range(1, nmax):
                tab.append(((2 * n + 1) * x * tab[n] - n * tab[n - 1])
                           / (n + 1))
            return tab

        P_t = _legendre_table(ct, n_max + 1)                # an cos(theta)
        P_ur = _legendre_table(np.array([self._ring_cos]), n_max + 2)
        u0 = self._cap_cos
        u_q, w_q = self._cap_mode_quad(mode=mode)  # Knoten + Modengewichte
        P_q = _legendre_table(u_q, n_max + 1) if u_q.size else None

        F_f = np.zeros((omega.size, theta.size), dtype=complex)
        F_r = np.zeros_like(F_f)
        for n in range(n_max + 1):
            if n == 0 or (1.0 - u0) < 1e-9 or P_q is None:
                C_n = 1.0                     # Punktmembran -> C_n = P_n(1)
            else:
                C_n = float(np.dot(w_q, P_q[n]))
            h1p = (_sph_jn(n, ka, derivative=True)
                   + 1j * _sph_yn(n, ka, derivative=True))
            base = (2 * n + 1) * (-1j) ** n / h1p           # (N_omega,)
            F_f += np.outer(base, C_n * P_t[n])
            F_r += np.outer(base, float(P_ur[n][0]) * P_t[n])
        pref = 1j / ka**2
        F_f *= pref[:, None]
        F_r *= pref[:, None]
        # Konvention e^{-i omega t} -> e^{+j omega t}: konjugieren
        return np.conj(F_f), np.conj(F_r)

    # ------------------------------------------------------------------
    # Oblates Sphäroid (m = 0): eigene Spezialfunktionen.
    # scipy.special.obl_rad2 ist für ξ0 < 1 unbrauchbar (die Neumann-
    # Reihe der Radialfunktion 2. Art konvergiert nur für ξ > 1) —
    # deshalb: Eigenwerte/Koeffizienten aus der Flammer-Rekursion
    # (Tridiagonal-Eigenproblem, Querprobe scipy obl_cv auf 1e-14),
    # R^(3) per Hankel-Reihen-Start bei ξ_far = max(2, 40/c) (dort
    # konvergent) und Einwärts-RK4 der Radial-ODE auf log-Gitter
    # (einwärts stabil: die reguläre Beimischung fällt ab). Selbst-
    # verifikation je Mode über die Wronski-Identität
    # W{R1, R3} = i/(c(ξ²+1)) mit R1 aus der überall konvergenten
    # Besselreihe (Gegenprobe 20).
    # ------------------------------------------------------------------
    @staticmethod
    def _oblate_modes(c, n_max, K=60):
        """d_r-Vektoren (Meixner-Schäfke-Norm) + Eigenwerte, m = 0."""
        c2 = -c * c                    # oblate: c² -> -c²
        pars = []
        for par in (0, 1):
            r = par + 2 * np.arange(K)
            B = r * (r + 1) + c2 * (2 * r * (r + 1) - 1) / (
                (2 * r - 1) * (2 * r + 3))
            A = (r + 1) * (r + 2) / ((2 * r + 3) * (2 * r + 5)) * c2
            Cc = r * (r - 1) / ((2 * r - 3) * (2 * r - 1)) * c2
            M = np.diag(B) + np.diag(A[:-1], 1) + np.diag(Cc[1:], -1)
            ev, V = np.linalg.eig(M)
            idx = np.argsort(ev.real)
            pars.append((r, ev[idx].real, V[:, idx].real))
        modes = []
        for n in range(n_max + 1):
            r, ev, V = pars[n % 2]
            j = (n - n % 2) // 2
            d = V[:, j].copy()
            if d[j] < 0:
                d = -d
            modes.append({"n": n, "r": r, "d": d, "lam": float(ev[j]),
                          "N": float(np.sum(d**2 * 2.0 / (2 * r + 1)))})
        return modes

    @staticmethod
    def _oblate_S(mode, x):
        """S_0n(c, x) = Σ d_r P_r(x) (Legendre-Aufwärtsrekurrenz)."""
        x = np.atleast_1d(np.asarray(x, dtype=float))
        r_arr, d_arr = mode["r"], mode["d"]
        r_max = int(r_arr[-1])
        dmap = np.zeros(r_max + 1)
        dmap[r_arr] = d_arr
        P0, P1 = np.ones_like(x), x.copy()
        S = dmap[0] * P0 + (dmap[1] * P1 if r_max >= 1 else 0.0)
        for rr in range(1, r_max):
            P2 = ((2 * rr + 1) * x * P1 - rr * P0) / (rr + 1)
            S = S + dmap[rr + 1] * P2
            P0, P1 = P1, P2
        return S

    @staticmethod
    def _oblate_R1(mode, c, xi):
        """R1, dR1/dξ aus der Besselreihe (konvergiert für alle ξ)."""
        r, d, n = mode["r"], mode["d"], mode["n"]
        x = c * xi
        pref = 1.0 / np.sum(d)
        ph = 1j ** (r - n)
        R1 = pref * np.sum(ph * d * _sph_jn(r, x))
        dR1 = pref * np.sum(ph * d * _sph_jn(r, x, derivative=True)) * c
        return R1, dR1

    @staticmethod
    def _oblate_R3(mode, c, xi0, n_steps=1500):
        """R3, dR3/dξ: Hankel-Reihe (konvergiert für ξ > 1) — direkt,
        wenn ξ0 ≥ 1.5; sonst Reihen-Start bei ξ = 2 und Einwärts-RK4
        der Radial-ODE auf log-Gitter (kurze Spanne ln(2/ξ0), einwärts
        stabil: die reguläre Beimischung fällt ab)."""
        lam = mode["lam"]
        r, d, n = mode["r"], mode["d"], mode["n"]

        def _series(xi):
            # Der Startpunkt hält x = c·ξ >= 40 (bzw. ξ0-Kurzschluss):
            # dort bleiben die y_r gutartig und die Reihe konvergiert in
            # wenigen Termen — kleiner wählbare Startpunkte scheitern,
            # weil die Reihe dann Koeffizienten UNTER dem Eigenvektor-
            # Rauschboden bräuchte (Termabfall nur ~ ξ^{-r}, y_r-Wachstum
            # verstärkt das Rauschen katastrophal). Überlaufende Terme
            # mit vernachlässigbarem Gewicht werden genullt.
            x = c * xi
            pref = 1.0 / np.sum(d)
            ph = 1j ** (r - n)
            with np.errstate(over="ignore", invalid="ignore"):
                hr = _sph_jn(r, x) + 1j * _sph_yn(r, x)
                dhr = (_sph_jn(r, x, derivative=True)
                       + 1j * _sph_yn(r, x, derivative=True))
                t_R = ph * d * hr
                t_dR = ph * d * dhr
            bad = ~np.isfinite(t_R) | ~np.isfinite(t_dR)
            if np.any(bad & (np.abs(d) > 1e-120)):
                raise RuntimeError(
                    "Sphäroid-R3: Hankel-Reihe numerisch instabil."
                )
            t_R[bad] = 0.0
            t_dR[bad] = 0.0
            return pref * np.sum(t_R), pref * np.sum(t_dR)

        if xi0 >= 1.5 and c * xi0 >= 1e-2:
            R, dR_dx = _series(xi0)
            return R, dR_dx * c
        # Einwärts-RK4 auf log-Gitter in x = c·ξ (außen Oszillation,
        # innen Potenzverhalten — beides aufgelöst); Schrittzahl wächst
        # mit der Spanne. Einwärts stabil: die reguläre Beimischung
        # fällt einwärts ab.
        xi_far = max(2.0, 40.0 / c, 1.5 * xi0)
        x_far, x0 = c * xi_far, c * xi0
        R, dR_dx = _series(xi_far)
        span = np.log(x_far / x0)
        n_int = max(int(n_steps), int(400.0 * span))
        t, h = np.log(x_far), -span / n_int

        def deriv(t_c, y):
            x = np.exp(t_c)
            return np.array([x * y[1] / (x**2 + c**2),
                             x * (lam - x**2) * y[0]])

        y = np.array([R, (x_far**2 + c**2) * dR_dx], dtype=complex)
        for _ in range(n_int):
            k1 = deriv(t, y)
            k2 = deriv(t + h / 2, y + h / 2 * k1)
            k3 = deriv(t + h / 2, y + h / 2 * k2)
            k4 = deriv(t + h, y + h * k3)
            y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            t += h
        return y[0], y[1] / (x0**2 + c**2) * c

    def _spheroid_pole_transfer(self, omega, theta, a_maj, b_min):
        """G(θ) = p(Rückpol)/p(Frontpol) am starren oblaten Sphäroid.

        Halbachsen: a_maj radial, b_min axial (b < a). Ebene Welle unter
        θ zur Symmetrieachse; an den Polen (η = ±1) verschwinden alle
        azimutalen Ordnungen m > 0 — es bleibt die m=0-Reihe

            G(θ) = Σ b_n (−1)^n S_0n(c, cos θ) / Σ b_n S_0n(c, cos θ),
            b_n  = (−i)^n S_0n(c, 1) / (N_0n · R'^(3)_0n(c, ξ0)),

        c = k·f, f = sqrt(a² − b²), ξ0 = b/f (Konvention validiert am
        Kugel-Grenzfall gegen die Morse-Reihe). Grenzfälle (Gegen-
        probe 20): b→a reproduziert die Kugel; die dünne Scheibe liefert
        am Pol die exakte LF-Distanz 4a/π (klassisches Scheiben-
        resultat). Selbstprüfung: Wronski-Fehler je Mode
        (self._spheroid_wronski_max), Gate bei 1e-3.
        """
        omega = np.atleast_1d(np.asarray(omega, dtype=float))
        theta = np.atleast_1d(np.asarray(theta, dtype=float))
        focal = np.sqrt(a_maj**2 - b_min**2)
        xi0 = b_min / focal
        ct = np.cos(theta)
        G = np.empty((omega.size, theta.size), dtype=complex)
        w_max = 0.0
        for i, om in enumerate(omega):
            c = om / C_AIR * focal
            n_max = int(np.ceil(c)) + 10
            modes = self._oblate_modes(c, n_max)
            num = np.zeros(theta.size, dtype=complex)
            den = np.zeros(theta.size, dtype=complex)
            for m in modes:
                n = m["n"]
                R3, dR3 = self._oblate_R3(m, c, xi0)
                R1, dR1 = self._oblate_R1(m, c, xi0)
                W = R1 * dR3 - dR1 * R3
                w_err = abs(W / (1j / (c * (xi0**2 + 1.0))) - 1.0)
                w_max = max(w_max, w_err)
                S1 = self._oblate_S(m, 1.0)[0]
                St = self._oblate_S(m, ct)
                b_n = (-1j)**n * S1 / (m["N"] * dR3)
                den = den + b_n * St
                num = num + b_n * (-1.0)**n * St
            G[i] = np.conj(num / den)
        self._spheroid_wronski_max = w_max
        if w_max > 1e-3:
            raise RuntimeError(
                "Sphäroid-Transfer: Wronski-Selbstprüfung fehlgeschlagen "
                f"(max. Fehler {w_max:.2e})."
            )
        return G

    def _axial_spheroid_transfer(self, omega, theta):
        """Axialer Front-Rück-Transfer am Sphäroid mit der Kapselgeometrie:
        radiale Halbachse R_body, axiale d_ext/2 (frei stehende Scheibe).
        """
        return self._spheroid_pole_transfer(omega, theta, self.R_body,
                                            0.5 * self.d_ext)

    # ------------------------------------------------------------------
    # Axisymmetrisches Randelementverfahren (m = 0) für starre
    # Rotationskörper: direkte Kirchhoff-Helmholtz-Kollokation,
    #     u(x)/2 = p_inc(x) + PV ∮ (∂G/∂n_y) u(y) dS_y,
    # Konvention e^{-iωt}, G = e^{ikR}/(4πR), am Ende konjugiert.
    # m=0 genügt: Front-/Rückmembran-MITTELWERTE sind exakt die
    # azimutalen m=0-Projektionen (wie die Ring-/Kalottenmittelung der
    # Kugelbeugung); der m=0-Anteil der ebenen Welle unter θ ist
    #     p_inc,0(r, z) = J0(k r sinθ) · e^{-i k z cosθ}.
    # Diagonale über die statische Raumwinkel-Identität
    # Σ_j K0_ij = -1/2 (Außenraum, x auf S); irreguläre Frequenzen
    # (innere Dirichlet-Eigenfrequenzen) fängt CHIEF ab (Achsen- und
    # Innenpunkte, Least-Squares). Verrundete Kanten (Fillets) halten
    # die Fläche glatt; auf ebenen Flächenstücken verschwindet der
    # Doppelschichtkern koplanarer Paare exakt.
    # Genauigkeit: gegen ein viel feineres Netz höchstens 0,2 % des
    # Drucks bis 24 kHz (Gegenprobe 85).
    # Validiert (Gegenprobe 21): Kugelkontur trifft die Morse-Reihe und
    # Sphäroidkontur die Sphäroid-Reihe auf < 1e-3 über das Band.
    # ------------------------------------------------------------------
    _BEM_NPHI = 96
    # Netz (Gegenprobe 85): Gauß-Punkte je Abschnitt, größte Abschnitts-
    # länge [m] und relativ zum Körperradius, Wachstum neben den Kanten.
    # Als Klassenkonstanten, damit die Netzkonvergenz prüfbar ist
    # (Gegenproben 41, 44, 85).
    _BEM_P = 4
    _BEM_H_MAX = 7.0e-3
    _BEM_H_REL = 0.4
    _BEM_WACHSTUM = 2.5
    # Innenpunkte je Körper gegen die irregulären Frequenzen (CHIEF,
    # Gegenprobe 84) und ihr Gewicht in der Ausgleichsrechnung: mit
    # Gewicht 1 blieben am Körper Ø 56 mm bis 9 % Rest, mit 10 liegt der
    # Rest unter dem Netzfehler
    _BEM_CHIEF = 24
    _BEM_CHIEF_GEWICHT = 10.0
    # Interpolation der Randlösung (Gegenprobe 84): Band [Hz], Grenze der
    # Abweichung, Startfrequenzen, neue je Runde, Runden nacheinander,
    # höchstens gerechnete Frequenzen und Mindestzahl fehlender Frequenzen,
    # ab der sie sich lohnt
    _BEM_IP_BAND = (10.0, 25000.0)
    _BEM_IP_TOL = 1e-4
    _BEM_IP_START = 12
    _BEM_IP_NEU = 4
    _BEM_IP_RUNDEN = 2
    _BEM_IP_MAX = 120
    _BEM_IP_MIN = 40

    # NETZ (Gegenprobe 85). Die Kontur ist eine Liste von Stücken, von der
    # Achse (oben, größtes z) zur Achse (unten); dann zeigt die Normale
    # (−dz, dr) nach außen:
    #     ("line", p0, p1), ("arc", Mitte, Radius, a0, a1) oder
    #     ("kurve", fn, Länge) mit fn(t) = (r, z, dr/dt, dz/dt), t = 0…1.
    # Jedes Stück wird in Abschnitte geteilt, neben Bögen fein und zur
    # Mitte hin wachsend; je Abschnitt _BEM_P Gauß-Punkte. Sie sind
    # Aufpunkte und Quadraturpunkte zugleich (Nyström), der Druck ist je
    # Abschnitt ein Polynom vom Grad _BEM_P − 1 und die Geometrie exakt.
    # Bis Gegenprobe 84 waren es konstante Elemente auf einem Polygon,
    # 1 mm (Kopf) und 1,6 mm (Körper) lang.
    @staticmethod
    def _bem_stueck(stueck):
        """(fn, Länge) eines Konturstücks."""
        if stueck[0] == "line":
            (r0, z0), (r1, z1) = stueck[1], stueck[2]

            def fn(t):
                e = np.ones_like(t)
                return (r0 + (r1 - r0) * t, z0 + (z1 - z0) * t,
                        (r1 - r0) * e, (z1 - z0) * e)
            return fn, float(np.hypot(r1 - r0, z1 - z0))
        if stueck[0] == "arc":
            (rm, zm), R, a0, a1 = stueck[1:]

            def fn(t):
                a = a0 + (a1 - a0) * t
                c, s = R * np.cos(a), R * np.sin(a)
                return rm + c, zm + s, -s * (a1 - a0), c * (a1 - a0)
            return fn, float(abs(a1 - a0) * R)
        return stueck[1], float(stueck[2])

    @staticmethod
    def _bem_punkte(abschnitt, y):
        """(r, z, nr, nz, ds/dy) eines Abschnitts (fn, t0, t1) bei y."""
        fn, t0, t1 = abschnitt
        r, z, dr, dz = fn(t0 + (t1 - t0) * np.asarray(y, dtype=float))
        v = np.hypot(dr, dz)
        return r, z, -dz / v, dr / v, v * (t1 - t0)

    @staticmethod
    def _bem_lagrange(xg, y):
        """Lagrange-Polynome der Stützstellen xg an den Stellen y."""
        return np.stack([np.prod([(y - b) / (a - b) for b in xg if b != a],
                                 axis=0) for a in xg], axis=1)

    @classmethod
    def _bem_gauss(cls):
        x, w = np.polynomial.legendre.leggauss(cls._BEM_P)
        return 0.5 * (x + 1.0), 0.5 * w

    @classmethod
    def _bem_netz(cls, kontur, h):
        """Netz einer Kontur mit Abschnitten bis zur Länge ``h``: Punkte
        r, z, Normalen nr, nz, Bogengewichte ds und die Abschnitte."""
        teile = [cls._bem_stueck(x) for x in kontur]
        n_t = [max(1, int(np.ceil(L / h - 1e-9))) for _, L in teile]
        for i, x in enumerate(kontur):              # höchstens 90° je Bogen
            if x[0] == "arc":
                n_t[i] = max(n_t[i], int(np.ceil(abs(x[4] - x[3])
                                                 / (0.5 * np.pi) - 1e-9)))
        abschnitte = []
        for i, (fn, L) in enumerate(teile):
            if kontur[i][0] == "line":
                x = np.linspace(0.0, L, 2001)
                d = np.full(x.size, h)
                for q, weg in ((i - 1, x), (i + 1, L - x)):
                    if 0 <= q < len(kontur) and kontur[q][0] != "line":
                        d = np.minimum(d, teile[q][1] / n_t[q]
                                       + (cls._BEM_WACHSTUM - 1.0) * weg)
                c = np.concatenate([[0.0], np.cumsum(
                    0.5 * (1.0 / d[1:] + 1.0 / d[:-1]) * np.diff(x))])
                m = max(1, int(np.ceil(c[-1] - 1e-9)))
                t = np.interp(np.linspace(0.0, c[-1], m + 1), c, x) / L
            else:
                t = np.linspace(0.0, 1.0, n_t[i] + 1)
            abschnitte += [(fn, a, b) for a, b in zip(t[:-1], t[1:])]
        xg, wg = cls._bem_gauss()
        P = [cls._bem_punkte(a, xg) for a in abschnitte]
        r, z, nr, nz, v = np.concatenate([np.array(q) for q in P], axis=1)
        return dict(r=r, z=z, nr=nr, nz=nz, ds=v * np.tile(wg, len(P)),
                    abschnitte=abschnitte)

    @classmethod
    def _bem_nah(cls, netz, x, z, selbst):
        """Nahquadratur: für jeden Aufpunkt (x, z), der näher an einem
        Abschnitt liegt als dessen Länge, dort zum nächsten Punkt hin
        geviertelte Teilstücke statt der Netzpunkte. ``selbst``: die
        Aufpunkte sind die Netzpunkte."""
        xg, wg = cls._bem_gauss()
        p = xg.size
        zeile, spalte, start, ziel, teile, B = [], [], [], [], [], []
        n = 0
        y65 = np.linspace(0.0, 1.0, 65)
        for j, a in enumerate(netz["abschnitte"]):
            rr, zz, _, _, v = cls._bem_punkte(a, y65)
            D = np.hypot(x[:, None] - rr, z[:, None] - zz)
            abst, laenge = D.min(axis=1), float(np.mean(v))
            for i in np.nonzero(abst < laenge)[0]:
                eigen = selbst and i // p == j
                y0 = float(xg[i - j * p] if eigen
                           else y65[int(np.argmin(D[i]))])
                tiefe = 3 if eigen else int(np.clip(np.ceil(np.log2(
                    laenge / max(abst[i], 1e-12))), 1, 3))
                f = 0.25 ** np.arange(1, tiefe + 1)
                kn = np.unique(np.concatenate(
                    [[0.0, 1.0, y0], y0 * (1.0 - f), y0 + (1.0 - y0) * f]))
                b = np.diff(kn)
                y = (kn[:-1, None] + b[:, None] * xg).ravel()
                r_, z_, nr, nz, v_ = cls._bem_punkte(a, y)
                teile.append(np.array(
                    [r_, z_, nr, nz, v_ * (b[:, None] * wg).ravel()]))
                B.append(cls._bem_lagrange(xg, y))
                zeile.append(i)
                spalte.append(j * p)
                start.append(n)
                ziel.append(np.full(y.size, i))
                n += y.size
        if not zeile:
            return None
        return dict(zeile=np.array(zeile), spalte=np.array(spalte),
                    start=np.array(start), ziel=np.concatenate(ziel),
                    punkte=np.concatenate(teile, axis=1),
                    B=np.concatenate(B))

    @classmethod
    def _bem_flaeche(cls, netz, z, a, n_kopf):
        """Quadratur der ebenen Stirnfläche bei z über 0 ≤ r ≤ a:
        (r_q, W) mit ∫ψ·u dS = ψ(r_q) @ W @ u. Der Rand a schneidet
        seinen Abschnitt genau an."""
        xg, _ = cls._bem_gauss()
        x16, w16 = np.polynomial.legendre.leggauss(16)
        x16, w16 = 0.5 * (x16 + 1.0), 0.5 * w16
        p, r_q, W = xg.size, [], []
        for j, ab in enumerate(netz["abschnitte"][:n_kopf // p]):
            r01, z01 = cls._bem_punkte(ab, np.array([0.0, 1.0]))[:2]
            if np.max(np.abs(z01 - z)) > 1e-9:
                continue
            ya, yb = np.sort(np.clip((np.array([0.0, a]) - r01[0])
                                     / (r01[1] - r01[0]), 0.0, 1.0))
            if yb <= ya:
                continue
            y = ya + (yb - ya) * x16
            r, _, _, _, v = cls._bem_punkte(ab, y)
            w = np.zeros((y.size, netz["r"].size))
            w[:, j * p:(j + 1) * p] = (
                (2.0 * np.pi * r * v * (yb - ya) * w16)[:, None]
                * cls._bem_lagrange(xg, y))
            r_q.append(r)
            W.append(w)
        return np.concatenate(r_q), np.concatenate(W)

    @classmethod
    def _bem_innenpunkte(cls, R, z0, z1):
        """CHIEF-Punkte im Zylinder (Radius R, z0 < z < z1).

        Bei den Eigenfrequenzen des INNENRAUMS (Druck null am Rand) ist
        die Randintegralgleichung allein nicht eindeutig; ein Innenpunkt
        hilft nur, wenn er nicht auf einer Knotenfläche der Eigenform
        liegt. Bis Gegenprobe 84 waren es zwei Punkte im Kopf (beide in
        der Mittelebene, dem Knoten jeder zweiten Form) und drei im
        Körper: am Körper Ø 56 mm sprang der Rückdruck bei 9,78 kHz auf
        0,1 % Breite um 7 dB. Jetzt gleichmäßig gestreut (additive Folge
        ohne gemeinsame Knotenflächen), mit Abstand zum Rand."""
        i = np.arange(1, cls._BEM_CHIEF + 1)
        r = 0.8 * R * np.sqrt((0.7548776662466927 * i) % 1.0)
        z = z0 + (z1 - z0) * (0.2 + 0.6 * ((0.5698402909980532 * i) % 1.0))
        return list(zip(r.tolist(), z.tolist()))

    @classmethod
    def _bem_phi_quad(cls):
        """φ-Quadratur [0, 2π), t²-geclustert um φ = 0 (Nähe-Peak)."""
        t = (np.arange(cls._BEM_NPHI) + 0.5) / cls._BEM_NPHI
        phi = np.pi * t**2
        w = 2.0 * (2.0 * np.pi * t / cls._BEM_NPHI)
        return np.cos(phi), w

    @staticmethod
    def _bem_kern(k, x, z, r, zs, nr, nz, cphi, wphi, statisch=False):
        """Ringkern ∮ ∂G/∂n_y dφ·r vom Kontur- zum Aufpunkt; x, z
        (Aufpunkte) und r, zs, nr, nz (Konturpunkte) werden gegeneinander
        ausgebreitet. Reelle Rechnung (Sinus/Kosinus statt komplexer
        Exponentialfunktion, Gegenprobe 84)."""
        x, z, r_, zs, nr, nz = (q[..., None] for q in (x, z, r, zs, nr, nz))
        R2 = (z - zs)**2 + x**2 + r_**2 - (2.0 * x * r_) * cphi
        np.maximum(R2, 1e-30, out=R2)
        R = np.sqrt(R2)
        # n·(y − x)·w/R³
        g = nr * r_ + nz * (zs - z) - (nr * x) * cphi
        g *= wphi / (R2 * R)
        f = r / (4.0 * np.pi)
        if statisch:
            return -np.sum(g, axis=-1) * f
        # (jkR − 1)·e^{jkR}
        kR = k * R
        co, si = np.cos(kR), np.sin(kR)
        return f * (np.einsum("...l,...l->...", g, -co - kR * si)
                    + 1j * np.einsum("...l,...l->...", g, kR * co - si))

    @classmethod
    def _bem_zeilen(cls, k, x, z, netz, nah, cphi, wphi, statisch=False):
        """Zeilen des Doppelschicht-Operators für die Aufpunkte (x, z):
        (B, N), angewandt auf die Druckwerte an den Netzpunkten."""
        A = np.empty((x.size, netz["r"].size),
                     dtype=float if statisch else complex)
        quelle = [netz[q] for q in ("r", "z", "nr", "nz")]
        # kleine Blöcke bleiben im Prozessor-Cache
        for b in range(0, x.size, 4):
            A[b:b + 4] = cls._bem_kern(
                k, x[b:b + 4, None], z[b:b + 4, None],
                *(q[None] for q in quelle), cphi, wphi, statisch)
        A *= netz["ds"]
        if nah is not None:
            i, w = nah["ziel"], np.empty(nah["ziel"].size, dtype=A.dtype)
            for b in range(0, w.size, 512):
                q = slice(b, b + 512)
                w[q] = cls._bem_kern(k, x[i[q]], z[i[q]],
                                     *nah["punkte"][:4, q], cphi, wphi,
                                     statisch)
            w *= nah["punkte"][4]
            A[nah["zeile"][:, None],
              nah["spalte"][:, None] + np.arange(nah["B"].shape[1])] = \
                np.add.reduceat(w[:, None] * nah["B"], nah["start"], axis=0)
        return A

    def _bem_geometry(self):
        """Kontur Kapselkopf (+ optionaler Körperzylinder), Membranmasken,
        CHIEF-Punkte — einmalig aufgebaut und am Objekt gehalten."""
        if getattr(self, "_bem_geo", None) is not None:
            return self._bem_geo
        Rh, zf = self.R_body, 0.5 * self._bem_head_len
        zr = -zf
        # Kantenverrundung und Abschnittslänge SKALIEREN mit dem Körper,
        # damit die Kontur für jede Baugröße gültig bleibt (rf < R und
        # 2·rf < Länge sind damit automatisch erfüllt).
        rf = min(0.8e-3, 0.2 * Rh, 0.2 * self._bem_head_len)

        def _zylinder(R, oben, unten):
            return [("line", (0.0, oben), (R - rf, oben)),
                    ("arc", (R - rf, oben - rf), rf, 0.5 * np.pi, 0.0),
                    ("line", (R, oben - rf), (R, unten + rf)),
                    ("arc", (R - rf, unten + rf), rf, 0.0, -0.5 * np.pi),
                    ("line", (R - rf, unten), (0.0, unten))]

        def _laenge(R):
            return min(self._BEM_H_MAX, self._BEM_H_REL * R)
        netz = self._bem_netz(_zylinder(Rh, zf, zr), _laenge(Rh))
        n_head = netz["r"].size
        chief = self._bem_innenpunkte(Rh, zr, zf)
        if self.bem_body_diameter > 0.0:
            Rb = 0.5 * self.bem_body_diameter
            z0 = zr - self.bem_body_gap
            z1 = z0 - self.bem_body_length
            koerper = self._bem_netz(_zylinder(Rb, z0, z1), _laenge(Rb))
            netz = {q: (netz[q] + koerper[q] if q == "abschnitte"
                        else np.concatenate([netz[q], koerper[q]]))
                    for q in netz}
            chief += self._bem_innenpunkte(Rb, z1, z0)
        front = self._bem_flaeche(netz, zf, self.a_mem, n_head)
        if self.architecture == "dual_diaphragm":
            # Rückseite ist die zweite MEMBRAN: Galerkin-Projektion mit
            # demselben Modengewicht wie vorn, sonst wäre G nicht das
            # Verhältnis zweier gleichartiger Antriebe.
            r_q, W = self._bem_flaeche(netz, zr, self.a_mem, n_head)
            w_rear = self._membrane_mode_weight(r_q) @ W
        else:
            w_rear = self._bem_rear_inlet_weights(netz, n_head, zf, zr, rf)
        self._bem_geo = dict(netz=netz, chief=chief, front=front,
                             w_rear=w_rear, n_head=n_head)
        return self._bem_geo

    def _bem_rear_inlet_weights(self, netz, n_head, zf, zr, rf):
        """Gewichte des RÜCKWÄRTIGEN EINLASSES auf der Kapselkontur.

        Gegenstück zum Ring der Kugelrechnung (_diffraction_factors,
        ``_ring_cos``), aber auf der realen Kontur: bei
        ``cavity_hole_position='end'`` in der hinteren Stirnfläche, sonst
        als Bohrungskranz radial im Mantel.

        TIEFE: gemessen wird ab der STIRNFLÄCHE der Kontur, und die ist
        der vordere Schalleinlass — bei ``architecture='dual'`` also die
        Außenseite der VORDEREN Backplate, nicht die Membranebene. Der
        Abstand dorthin ist genau ``d_ext``, die äußere Wegdifferenz, mit
        der das Modell ohnehin rechnet (bei einer Backplate ist sie
        gleich ``d_rear_ax``, bei zweien um Spalt + Plattendicke größer).
        Mit ``d_rear_ax`` gerechnet läge der Ring bei der symmetrischen
        Bauform um genau diesen Betrag zu weit vorn.

        Warum ein Ring und kein Flächenmittel: die m=0-Formulierung löst
        bereits den azimutal gemittelten Oberflächendruck — genau das,
        was ein Kranz gleichmäßig verteilter Bohrungen akustisch
        abgreift. Am Mantel wird der Druck an genau dieser Tiefe aus dem
        Polynom seines Abschnitts gelesen, damit das Ergebnis nicht an
        der Teilung hängt (Gegenprobe 44). Kein Modengewicht: dort sitzt
        keine Membran, sondern Löcher.

        Rückgabe: Gewichtsvektor über ALLE Netzpunkte (Summe > 0).
        """
        z_in = zf - self.d_ext
        if self.cavity_hole_position == "end" or z_in <= zr + rf:
            # Hintere Stirnfläche: Flächenmittel über die Lochfläche.
            return np.sum(self._bem_flaeche(netz, zr, self.a_bp,
                                            n_head)[1], axis=0)
        # Mantel: der Abschnitt, in dem die Tiefe liegt
        z_in = min(z_in, zf - rf)
        w = np.zeros(netz["r"].size)
        xg, _ = self._bem_gauss()
        for j, ab in enumerate(netz["abschnitte"][:n_head // xg.size]):
            r01, z01 = self._bem_punkte(ab, np.array([0.0, 1.0]))[:2]
            if (np.max(np.abs(r01 - self.R_body)) < 1e-9
                    and z01[1] - 1e-12 <= z_in <= z01[0] + 1e-12):
                y = np.array([(z_in - z01[0]) / (z01[1] - z01[0])])
                w[j * xg.size:(j + 1) * xg.size] = \
                    self._bem_lagrange(xg, y)[0]
                break
        return w

    def _bem_bereit(self):
        """(Geometrie, Speicher der Randlösungen dieser Kontur) mit dem
        statischen Kern geo["_K0"] — beides über Kapseln hinweg
        (Gegenprobe 74, s. _bem_front_modes)."""
        geo = self._bem_geometry()
        netz = geo["netz"]
        cphi, wphi = self._bem_phi_quad()
        rand = _bem_randspeicher(
            netz, geo["chief"], cphi, wphi,
            (self.a_mem, self._STRAHLUNG_POLYNOME,
             2 if self.architecture == "dual_diaphragm" else 1))
        if "_K0" not in geo:
            if rand.k0 is None:
                x, z = netz["r"], netz["z"]
                nah = self._bem_nah(netz, x, z, True)
                summe = np.sum(self._bem_zeilen(0.0, x, z, netz, nah, cphi,
                                                wphi, True), axis=1)
                cr, cz = np.array(geo["chief"], dtype=float).T
                rand.k0 = dict(
                    summe=summe, nah=nah,
                    nah_innen=self._bem_nah(netz, cr, cz, False),
                    rest=float(np.max(np.abs(summe + 0.5))))
            geo["_K0"] = rand.k0
        self._bem_solid_angle_residual = geo["_K0"]["rest"]
        return geo, rand

    def _bem_loesen(self, geo, rand, om, theta, last=False, name=None):
        """Randlösung u (N × Nθ) EINER Frequenz rechnen und in ``rand``
        ablegen, unter (ω, θ) oder, bei nur einem Winkel, unter (ω,
        ``name``). Braucht den statischen Kern geo["_K0"]. ``last``: auch
        das von den Membranen abgestrahlte Feld (weitere rechte Seiten
        derselben Matrix, s. _strahlungsmatrix), unter (ω, "last")."""
        from scipy.special import j0 as _bessel_j0
        netz, k0 = geo["netz"], geo["_K0"]
        cphi, wphi = self._bem_phi_quad()
        x, z = netz["r"], netz["z"]
        N = x.size
        cr, cz = np.array(geo["chief"], dtype=float).T
        ct, st = np.cos(theta), np.sin(theta)
        k = om / C_AIR

        def _pinc(r, z):
            return (_bessel_j0(np.outer(st * k, r))
                    * np.exp(-1j * np.outer(ct * k, z))).T   # (Npunkte, Nθ)
        # ½ = 1 + Σ K0 (statische Raumwinkel-Identität): so heben sich die
        # Quadraturfehler des singulären Anteils auf
        A = -self._bem_zeilen(k, x, z, netz, k0["nah"], cphi, wphi)
        A[np.arange(N), np.arange(N)] += 1.0 + k0["summe"]
        w = self._BEM_CHIEF_GEWICHT
        A = np.vstack([A, -w * self._bem_zeilen(k, cr, cz, netz,
                                                k0["nah_innen"], cphi,
                                                wphi)])
        b = np.vstack([_pinc(x, z), w * _pinc(cr, cz)])
        if last:
            V, V_glatt, B = self._bem_einfachschicht(geo, rand, k)
            V[N:] *= w
            b = np.hstack([b, V])
        # LAPACK setzt auf manchen Plattformen (Apple Accelerate)
        # Gleitkomma-Flags, die numpy erst beim NÄCHSTEN ufunc meldet —
        # als "divide by zero encountered in matmul" mitten in der
        # Projektion. Deshalb hier gekapselt und das ERGEBNIS geprüft,
        # statt sich auf Warnungen zu verlassen.
        with np.errstate(all="ignore"):
            u, *_ = np.linalg.lstsq(A, b, rcond=None)
            if not np.all(np.isfinite(u)):
                raise ParameterFehler(
                    "bem_unloesbar", f=om / (2 * np.pi), n=N,
                    kond=np.linalg.cond(A))
        for j, th in enumerate(theta):
            rand.setze((float(om), float(th) if name is None else name),
                       u[:N, j].copy())
        if last:
            rand.setze((float(om), "last"), np.concatenate(
                [(u[:geo["n_head"], len(theta):] - V_glatt).ravel(),
                 B.ravel()]))
        return u[:N, :len(theta)]

    # ------------------------------------------------------------------
    # STRAHLUNGSLAST DER MEMBRAN AUF DEM KÖRPER (Gegenprobe 87)
    #
    # Schwingt die Membran mit der Normalschnelle v auf dem sonst starren
    # Körper, erfüllt der Oberflächendruck dieselbe Randintegralgleichung
    # wie bei der Beugung, nur mit anderer rechter Seite:
    #
    #     (½ − K)·p = −iωρ0·V[v],    V[v](x) = ∫ v(y)·G(x, y) dS
    #
    # (e^{−iωt}, G = e^{ikR}/4πR). Die Schnelle wird in Legendre-Polynome
    # φ_m = P_m(2(r/a)² − 1) entwickelt, orthogonal auf der Kreisscheibe
    # mit ∫φ_m² dS = πa²/(2m + 1); φ_0 = 1 ist der Kolben.
    #
    # Auf der ebenen Stirnfläche verschwindet der Doppelschichtkern: dort
    # ist p = −iωρ0·(2·V[v] + Rest), 2·V[v] das Rayleigh-Integral der
    # unendlichen Schallwand und der Rest glatt (er kommt von Kanten und
    # Mantel). Nur der Rest geht über das Netz; das Rayleigh-Integral wird
    # an eigenen Knoten über die Membran projiziert. Über das Netz allein
    # wären die Diagonalen von φ_4 und φ_5 um 10–30 % falsch: dessen
    # Abschnitte sind für den glatten Beugungsdruck bemessen.
    # ------------------------------------------------------------------
    _STRAHLUNG_POLYNOME = 6
    # Einfallender Schall in 3D mit seiner Verteilung über die Membran
    # (Gegenprobe 88, s. _antwort_3d). False: das Mittel über die
    # Grundmode, nur für den Vergleich.
    _SCHALLVERTEILUNG_3D = True

    @classmethod
    def _strahlung_polynome(cls, r, a):
        """φ_m(r), Form (M, len(r)), null außerhalb des Membranradius a."""
        r = np.asarray(r, dtype=float)
        phi = np.polynomial.legendre.legvander(
            2.0 * np.minimum(r / a, 1.0) ** 2 - 1.0,
            cls._STRAHLUNG_POLYNOME - 1).T
        return np.where(r <= a * (1.0 + 1e-9), phi, 0.0)

    def _bem_quellen(self, geo, rand):
        """Quadratur der Einfachschicht über die Membranscheiben, einmal je
        Kontur: je Scheibe Quellknoten für jeden Aufpunkt (Netz- und
        Innenpunkte, für die vordere auch Projektionsknoten auf ihr), zum Aufpunkt hin abgestuft (der Kern ist dort
        logarithmisch singulär), und der statische Anteil (vollständiges
        elliptisches Integral, exakt in φ)."""
        if rand.quellen is not None:
            return rand.quellen
        from scipy.special import ellipkm1
        a, zf = self.a_mem, 0.5 * self._bem_head_len
        cr, cz = np.array(geo["chief"], dtype=float).T
        x = np.concatenate([geo["netz"]["r"], cr])
        z = np.concatenate([geo["netz"]["z"], cz])
        xg, wg = np.polynomial.legendre.leggauss(8)
        xg, wg = 0.5 * (xg + 1.0), 0.5 * wg
        r_p, w_p = np.polynomial.legendre.leggauss(32)
        r_p, w_p = 0.5 * a * (r_p + 1.0), 0.5 * a * w_p
        x = np.concatenate([x, r_p])
        z = np.concatenate([z, np.full(r_p.size, zf)])
        M = self._STRAHLUNG_POLYNOME
        # (2i + 1)/(πa²)·φ_i·dS an den Projektionsknoten
        proj = ((2.0 * np.arange(M) + 1.0)[:, None] / a**2
                * self._strahlung_polynome(r_p, a) * 2.0 * r_p * w_p)
        n_h = geo["n_head"]
        scheiben = []
        for z0 in ((zf, -zf) if self.architecture == "dual_diaphragm"
                   else (zf,)):
            if z0 < 0.0:
                x, z = x[:-r_p.size], z[:-r_p.size]
            eben = np.abs(geo["netz"]["z"][:n_h] - z0) < 1e-9
            r_q, w_q, ziel = [], [], []
            for i in range(x.size):
                kn = list(np.linspace(0.0, a, 5))
                nahe = min(x[i], a)
                if np.hypot(x[i] - nahe, z[i] - z0) < 0.25 * a:
                    stufen = 0.25 ** np.arange(1, 9)
                    kn += [nahe, *(nahe * (1.0 - stufen)),
                           *(nahe + (a - nahe) * stufen)]
                kn = np.unique(np.round(kn, 12))
                b = np.diff(kn)
                r_q.append((kn[:-1, None] + b[:, None] * xg).ravel())
                w_q.append((b[:, None] * wg).ravel())
                ziel.append(np.full(r_q[-1].size, i))
            start = np.cumsum([0] + [q.size for q in r_q[:-1]])
            r_q, w_q, ziel = map(np.concatenate, (r_q, w_q, ziel))
            gew = (r_q * w_q)[:, None] * self._strahlung_polynome(r_q, a).T
            dz2, xz = (z[ziel] - z0) ** 2, x[ziel]
            A2 = (xz + r_q) ** 2 + dz2
            m1 = np.maximum(((xz - r_q) ** 2 + dz2) / A2, 1e-300)
            stat = np.add.reduceat(
                (ellipkm1(m1) / (np.pi * np.sqrt(A2)))[:, None] * gew,
                start, axis=0)
            scheiben.append((xz, dz2, r_q, gew, start, stat, eben))
        rand.quellen = (scheiben, proj)
        return rand.quellen

    def _bem_einfachschicht(self, geo, rand, k):
        """(V, V_g, B): V[φ_m] an Netz- und Innenpunkten, Spalten φ_0…
        φ_{M−1} der Frontmembran, bei der Doppelmembran dann die der
        Rückmembran; V_g = 2·V an den Netzpunkten des Kopfs in der Ebene
        der jeweiligen Membran (sonst 0) und B seine genaue Projektion
        (i, j) auf die Polynome."""
        # Rest e^{ikR} − 1 ist glatt: Gauß-Knoten in t mit φ = π·t²
        # (R hat bei φ = 0 nahe dem Aufpunkt einen Knick)
        t, w_t = np.polynomial.legendre.leggauss(24)
        t = 0.5 * (t + 1.0)
        cphi, wphi = np.cos(np.pi * t**2), 2.0 * np.pi * t * w_t
        spalten = []
        scheiben, proj = self._bem_quellen(geo, rand)
        for xz, dz2, r_q, gew, start, stat, _ in scheiben:
            dyn = np.empty(r_q.size, dtype=complex)
            for b in range(0, r_q.size, 512):
                q = slice(b, b + 512)
                R = np.sqrt(np.maximum(
                    (dz2[q] + xz[q] ** 2 + r_q[q] ** 2)[:, None]
                    - 2.0 * (xz[q] * r_q[q])[:, None] * cphi, 1e-30))
                # (e^{ikR} − 1)/R = 2i·sin(kR/2)/R·e^{ikR/2}
                dyn[q] = (2j * np.sin(0.5 * k * R) / R
                          * np.exp(0.5j * k * R)) @ wphi
            spalten.append(stat + np.add.reduceat(
                (dyn / (4.0 * np.pi))[:, None] * gew, start, axis=0))
        n_p = proj.shape[1]
        B = 2.0 * proj @ spalten[0][-n_p:]
        spalten[0] = spalten[0][:-n_p]
        glatt = [2.0 * np.where(sch[-1][:, None], v[:geo["n_head"]], 0.0)
                 for sch, v in zip(scheiben, spalten)]
        return np.hstack(spalten), np.hstack(glatt), B

    def _strahlung_bem(self):
        """Trägt die Membran die Strahlungslast des BEM-Körpers? Sonst
        (Kugel-/Sphäroidmodell, ohne Beugung) die des Kolbens in
        unendlicher Schallwand."""
        return bool(self.include_diffraction and _HAS_SCIPY
                    and self.axial_body_model == "bem"
                    and "n_head" in self._bem_geometry())

    def _bem_formgewichte(self, geo):
        """(w, 1/N): a = w @ u ist die Entwicklung des Drucks u am Kopf in
        die Polynome, a_i = (2i + 1)/(πa²)·∫φ_i·p dS mit v = Σ q_j·φ_j/N_j;
        Zeilen in der Reihenfolge der Anschlüsse von _strahlungsmatrix."""
        if "_last_w" not in geo:
            n_h, M = geo["n_head"], self._STRAHLUNG_POLYNOME
            zwei = self.architecture == "dual_diaphragm"
            S = np.pi * self.a_mem ** 2
            je = (2.0 * np.arange(M) + 1.0) / S                    # 1/N_m
            zf = 0.5 * self._bem_head_len
            w = []
            for z0 in ((zf, -zf) if zwei else (zf,)):
                r_q, W = self._bem_flaeche(geo["netz"], z0, self.a_mem, n_h)
                w.append(je[:, None]
                         * (self._strahlung_polynome(r_q, self.a_mem)
                            @ W)[:, :n_h])
            if not zwei and self.rear_open:
                w_r = geo["w_rear"]
                w.append((w_r / np.sum(w_r))[None, :n_h])
            geo["_last_w"] = (np.concatenate(w), np.tile(je, 1 + zwei))
        return geo["_last_w"]

    def _strahlungsmatrix(self, omega, einzeln=False):
        """Akustische Strahlungsmatrix Z (Nω × P × P, e^{+jωt}) der Membran
        auf dem BEM-Körper: Druckamplitude des Polynoms i je Volumenfluss
        q_j = ∫φ_j·v dS (auswärts), so dass p = Σ a_i·φ_i auf der Membran
        und a = Z·q. Z ist symmetrisch (Reziprozität) und Re(q^H·Z·q) die
        abgestrahlte Leistung.

        Anschlüsse: φ_0…φ_{M−1} der Frontmembran; bei der Doppelmembran
        φ_0…φ_{M−1} der Rückmembran; bei einer Ein-Membran-Kapsel mit
        offener Rückseite der Rückeinlass (nur die Kopplung zur Membran;
        seine Eigenlast steckt schon in der Rückkette).

        ``einzeln``: jede Frequenz selbst rechnen, nichts aus der
        Interpolation der Randlösung (für 3D-Lösungen: sie gelten in beiden
        Schalterstellungen als gerechnet)."""
        omega = np.atleast_1d(np.asarray(omega, dtype=float))
        geo, rand = self._bem_bereit()
        ip = None
        marke = (omega.tobytes(), bool(einzeln), self._bem_interpol_an())
        if geo.get("_last", (None,))[0] == marke:
            return geo["_last"][1]
        neu = [(i, None) for i, o in enumerate(omega)
               if (float(o), "last") not in rand]
        if not einzeln:
            ip = self._bem_interpolation(geo, rand, omega,
                                         self._BEM_IP_THETA, neu)
        n_h, M = geo["n_head"], self._STRAHLUNG_POLYNOME
        n_q = 2 * M if self.architecture == "dual_diaphragm" else M
        if ip is not None:
            L = self._bem_abstrahlung_interpoliert(ip, omega)
            for i, o in enumerate(omega):
                if (float(o), "last") in rand:
                    L[i] = rand[(float(o), "last")]
        else:
            L = np.empty((omega.size, n_h * n_q + M * M), dtype=complex)
            for i, o in enumerate(omega):
                if (float(o), "last") not in rand:
                    # der Einfall bei 0° ist eine weitere rechte Seite: die
                    # 3D-Lösung braucht ihn für die Auslenkung (s.
                    # _schall_vorn_3d)
                    self._bem_loesen(geo, rand, float(o),
                                     np.zeros(1 if einzeln else 0),
                                     last=True, name="vorn")
                    self._bem_solves = getattr(self, "_bem_solves", 0) + 1
                L[i] = rand[(float(o), "last")]
        w, je = self._bem_formgewichte(geo)
        B = L[:, n_h * n_q:].reshape(omega.size, M, M)
        L = L[:, :n_h * n_q].reshape(omega.size, n_h, n_q)
        P = w.shape[0]
        Z = np.zeros((omega.size, P, P), dtype=complex)
        Z[:, :, :n_q] = np.einsum("in,fnj->fij", w, L)
        for q in range(0, n_q, M):
            Z[:, q:q + M, q:q + M] += B
        Z = 1j * omega[:, None, None] * RHO0 * np.conj(Z)
        Z[:, :, :n_q] *= je
        if P > n_q:
            Z[:, :n_q, n_q] = Z[:, n_q, :n_q]
        Z[:, :n_q, :n_q] = 0.5 * (Z[:, :n_q, :n_q]
                                  + Z[:, :n_q, :n_q].transpose(0, 2, 1))
        geo["_last"] = (marke, Z)
        return Z

    def _strahlungslast(self, omega):
        """(Z_vorn, Z_hinten, Z_gegen) für die Kette (1D/2D): Eigenlast der
        Front- und der Rückmembran und ihre gegenseitige Impedanz. Bei
        einer Ein-Membran-Kapsel ist Z_hinten null (die Eigenlast des
        Rückeinlasses steckt in der Rückkette) und Z_gegen die Kopplung
        Membran–Rückeinlass. Ohne BEM-Körper der Kolben in der Schallwand
        für beide Membranen, ohne Kopplung.

        FORM: die Kette kennt nur den Volumenfluss, keine Verteilung; sie
        bekommt die Last des gleichförmigen Anteils φ_0 (Kolben auf dem
        wirklichen Körper). Die Grundmode als Lastform trifft nur bis in
        die Nähe der Resonanz: weit darüber schwingt die Membran fast
        gleichförmig, und die Last wird viel zu groß (an Grinnips Kapsel
        bis 5 dB über 14 kHz). Die wirkliche Form rechnet 3D
        (_strahlung_koppeln_3d, Gegenprobe 87)."""
        omega = np.atleast_1d(np.asarray(omega, dtype=float))
        null = np.zeros(omega.size, dtype=complex)
        zwei = self.architecture == "dual_diaphragm"
        if not self._strahlung_bem():
            Z = self._radiation_impedance_membrane(omega)
            return Z, (Z if zwei else null), null
        Z = self._strahlungsmatrix(omega)
        M = self._STRAHLUNG_POLYNOME
        return (Z[:, 0, 0], Z[:, M, M] if zwei else null,
                Z[:, 0, M] if zwei or self.rear_open else null)

    _BEM_IP_THETA = np.array([0.0, 0.5 * np.pi, np.pi])

    def _bem_interpolation(self, geo, rand, omega, theta, neu):
        """Interpolation der Randlösung am Kopf (Gegenprobe 84) oder None,
        wenn die Frequenzen ``neu`` einzeln zu rechnen sind.

        Der Oberflächendruck u ist eine glatte Funktion der Frequenz: die
        Resonanzen des Außenraums sind stark gedämpft. Eine gemeinsame
        rationale Funktion in jω (_aaa_anpassen) beschreibt ihn an allen
        Netzpunkten des Kopfs und für θ = 0/90/180°. Sie gehört zur KONTUR
        und zum ganzen Band, nicht zum Raster einer Kapsel: auch die
        Stellen der Modellgrenze (homogenization_limit) und der
        Rauschverfeinerung (self_noise) kommen aus ihr, und jede weitere
        Kapsel mit demselben Kopf findet sie vor.

        Interpoliert wird v = (u − 1)/(jk), nicht u: im Tiefton ist u ≈ 1,
        und eine Niere lebt von der kleinen Differenz zwischen Vorder- und
        Rückseite. Bezug der Abweichung ist das größte |v| der Frequenz.

        Wie bei interpolation_3d wird je Runde an neuen Frequenzen der
        Fehler der VORHERIGEN Anpassung gemessen (zwei, wo sich zwei
        Grade am meisten unterscheiden, zwei in den größten Lücken);
        fertig ist sie nach _BEM_IP_RUNDEN Runden nacheinander unter
        _BEM_IP_TOL. Pole dicht an der Frequenzachse könnten zwischen den
        Prüfstellen liegen; dort wird deshalb eigens geprüft."""
        f_lo, f_hi = self._BEM_IP_BAND
        if (not self._bem_interpol_an() or len(neu) == 0
                or "n_head" not in geo or rand.interpol is False
                or not np.all(np.isin(theta, self._BEM_IP_THETA))):
            return None
        f_neu = omega[[i for i, _ in neu]] / (2.0 * np.pi)
        if (f_neu.min() < f_lo * (1.0 - 1e-9)
                or f_neu.max() > f_hi * (1.0 + 1e-9)):
            return None
        if rand.interpol is None:
            if len(neu) < self._BEM_IP_MIN:
                return None
            rand.interpol = self._bem_interpolation_bauen(geo, rand)
            if rand.interpol is not False:
                rand.bytes += sum(x.nbytes for x in
                                  rand.interpol["anpassung"])
        self.bem_bericht = (None if rand.interpol is False else
                            {k: rand.interpol[k] for k in
                             ("gerechnet", "fehler", "kontrollen")})
        return rand.interpol or None

    def _bem_interpol_an(self):
        return bool(self.bem_interpolation)

    def _bem_interpolation_bauen(self, geo, rand):
        """Rechnet die Stützfrequenzen und passt an (s.
        _bem_interpolation); False, wenn _BEM_IP_MAX nicht genügt."""
        n_kopf, theta = geo["n_head"], self._BEM_IP_THETA
        f_lo, f_hi = self._BEM_IP_BAND
        skala = 2.0 * np.pi * 1.0e4
        werte = {}

        def _hole(f):
            om = float(2.0 * np.pi * f)
            if not all((om, t) in rand for t in (*map(float, theta), "last")):
                self._bem_loesen(geo, rand, om, theta, last=True)
                self._bem_solves = getattr(self, "_bem_solves", 0) + 1
            u = np.stack([rand[(om, float(t))] for t in theta], axis=1)
            # Beugung und Abstrahlung haben dieselben Pole (dieselbe
            # Matrix) und als v und V[φ] dieselbe Größenordnung [m]
            werte[float(f)] = np.concatenate(
                [((u[:n_kopf] - 1.0) / (1j * om / C_AIR)).ravel(),
                 rand[(om, "last")]])
            return werte[float(f)]
        for x in np.linspace(np.sqrt(f_lo), np.sqrt(f_hi),
                             self._BEM_IP_START):
            _hole(x**2)
        pruef = np.linspace(np.sqrt(f_lo), np.sqrt(f_hi), 400)**2
        gemessen = []
        while True:
            fs = np.array(sorted(werte))
            V = np.array([werte[f] for f in fs])
            z = 2j * np.pi * fs / skala
            norm = np.max(np.abs(V), axis=1)
            voll = _aaa_anpassen(z, V, tol=1e-7, norm=norm)
            klein = _aaa_anpassen(z, V, m_max=max(1, len(voll[0]) - 2),
                                  tol=1e-7, norm=norm)
            pol = _aaa_pole(voll) * skala / (2.0 * np.pi)
            nah = pol.imag[(np.abs(pol.real) < 0.02 * np.abs(pol.imag))
                           & (pol.imag > f_lo) & (pol.imag < f_hi)]
            stellen = np.unique(np.concatenate([pruef, nah]))
            zp = 2j * np.pi * stellen / skala
            R = _aaa_auswerten(voll, zp)
            with np.errstate(all="ignore"):
                e = (np.max(np.abs(R - _aaa_auswerten(klein, zp)), axis=1)
                     / np.max(np.abs(R), axis=1))
            e = np.where(np.isfinite(e), e, np.inf)
            e[np.isin(stellen, fs)] = 0.0
            letzte = gemessen[-self._BEM_IP_RUNDEN:]
            if (len(letzte) == self._BEM_IP_RUNDEN
                    and max(max(a, b) for a, b in letzte) < self._BEM_IP_TOL
                    and e.max() < self._BEM_IP_TOL):
                return {"anpassung": voll, "skala": skala,
                        "n_kopf": n_kopf,
                        "gerechnet": fs.size,
                        "fehler": max(a for a, _ in letzte),
                        "kontrollen": self._BEM_IP_RUNDEN
                        * self._BEM_IP_NEU}
            if fs.size + self._BEM_IP_NEU > self._BEM_IP_MAX:
                return False
            unsicher = float(e.max())
            wahl = []
            for _ in range(self._BEM_IP_NEU // 2):
                q = int(np.argmax(e))
                if e[q] <= 0.0:
                    break
                wahl.append(float(stellen[q]))
                e[np.abs(np.sqrt(stellen) - np.sqrt(stellen[q])) < 2.5] = 0.0
            while len(wahl) < self._BEM_IP_NEU:   # Mitte der größten Lücke
                x = np.sqrt(np.array(sorted(set(werte) | set(wahl))))
                q = int(np.argmax(np.diff(x)))
                wahl.append(float((0.5 * (x[q] + x[q + 1]))**2))
            R = _aaa_auswerten(voll, 2j * np.pi * np.array(wahl) / skala)
            wahr = np.array([_hole(f) for f in wahl])
            fehler = float(np.max(np.max(np.abs(R - wahr), axis=1)
                                  / np.max(np.abs(wahr), axis=1)))
            gemessen.append((fehler if np.isfinite(fehler) else np.inf,
                             unsicher))

    def _bem_interpoliert(self, ip, omega, theta, N):
        """Randlösung (Nω × N × Nθ) aus der Interpolation; jenseits des
        Kopfs (Mikrofonkörper) null — dort liest sie niemand."""
        V = _aaa_auswerten(ip["anpassung"], 1j * omega / ip["skala"])
        n_t = self._BEM_IP_THETA.size
        V = V[:, :ip["n_kopf"] * n_t].reshape(omega.size, -1, n_t)
        spalte = [int(np.argmin(np.abs(self._BEM_IP_THETA - t)))
                  for t in theta]
        u = np.zeros((omega.size, N, len(spalte)), dtype=complex)
        u[:, :V.shape[1]] = (1.0 + (1j * omega / C_AIR)[:, None, None]
                             * V[:, :, spalte])
        return u

    def _bem_abstrahlung_interpoliert(self, ip, omega):
        """Abgestrahltes Feld (Nω × Werte) aus der Interpolation, wie es
        _bem_loesen unter (ω, "last") ablegt."""
        zs, Fs, w = ip["anpassung"]
        n_u = ip["n_kopf"] * self._BEM_IP_THETA.size
        return _aaa_auswerten((zs, Fs[:, n_u:], w), 1j * omega / ip["skala"])

    def _bem_front_modes(self, omega, theta):
        """Frontfaktoren ALLER gebrauchten Membranmoden UND der Transfer.

        Aus EINEM m=0-BEM-Lösungsgang auf der Kontur Kopf + Körper:

            F_m = ⟨p⟩_Frontmembran,Mode m / p0,   Form (n_mod, Nω, Nθ)
            G   = ⟨p⟩_Rückeinlass / ⟨p⟩_Frontmembran,Mode 1,

        wobei der Rückeinlass bei der Doppelmembran-Bauform die zweite
        MEMBRAN ist und bei einer Ein-Membran-Kapsel der Bohrungskranz
        des rückwärtigen Einlasses (s. :meth:`_bem_rear_inlet_weights`).

        p0 = ungestörter Freifelddruck im Kapselzentrum (Ursprung).
        F ist damit der Beugungs-/Druckstaufaktor der REALEN FLACHEN
        Stirnfläche inkl. Apertur-Mittelung über die Membranfläche
        (das m=0-Flächenmittel ist auch bei Schrägeinfall exakt).
        Kein freier Parameter — reine Geometrie im Helmholtz-
        Randintegral. Wesentlich gegenüber der Kugelkalotten-Näherung
        (_diffraction_factors): am flachen Kopf steht die Membran
        SENKRECHT zur Einfallsrichtung — der Druckstau erreicht die
        Verdopplung (+6 dB) schon bei ka ≈ 2..4, während die um bis
        ±50° gekrümmte Kugelkalotte dort erst +3..4 dB liefert
        (validiert: Gegenprobe 26).

        MODENFAKTOREN: mit ``modal_source`` wird jede Membranmode von
        ihrer EIGENEN Galerkin-Projektion getrieben. Das Gewicht ist
        J0(z_0m·r/a_mem), die Randintegralgleichung selbst hängt davon
        nicht ab — deshalb wird EINMAL gelöst und n_mod-fach projiziert.
        Vorher kam die Grundmode aus dem BEM, die Verhältnisse p_m/p_1
        aber weiter aus der Kugelkalotte; das war die Mischung zweier
        Körpermodelle in einer Größe (s. Gegenprobe 43).

        WAS GERECHNET WIRD UND WAS NICHT (Laufzeit): teuer ist der Aufbau
        der Matrix, und der hängt NUR von ω ab — die Einfallsrichtungen
        sind bloß weitere rechte Seiten. Deshalb liegt am Geometrie-Objekt
        ein Ergebnisspeicher je (ω, θ): ein zweiter Aufruf mit denselben
        Frequenzen und einer Teilmenge der Winkel kostet nichts mehr. Das
        ist kein Luxus — der Frequenzgang läuft mit θ = 0/90/180°, das
        Eigenrauschen danach mit θ = 0° über dasselbe Frequenzraster, und
        ohne diesen Speicher rechnete der BEM alles ein zweites Mal.
        Ebenso wird der STATISCHE Kern K0 (frequenzunabhängig) einmal je
        Geometrie gebaut statt je Frequenz — das halbiert den Aufbau.

        Der letzte Satz wird zusätzlich identisch zurückgegeben, weil
        :meth:`_source_pressures` ihn zweimal braucht (Grundmode und
        Modenverhältnisse)."""
        omega = np.atleast_1d(np.asarray(omega, dtype=float))
        theta = np.atleast_1d(np.asarray(theta, dtype=float))
        key = (omega.tobytes(), theta.tobytes())
        cached = getattr(self, "_bem_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1], cached[2]
        geo, rand = self._bem_bereit()
        (r_front, W_front), w_rear = geo["front"], geo["w_rear"]
        N = geo["netz"]["r"].size

        # Die BEM-LÖSUNG hängt nicht von der Membranmode ab — nur die
        # Projektion danach. Deshalb wird einmal gelöst und auf alle
        # Moden projiziert, die dieses Objekt braucht (bei modal_source
        # sind das membrane_modes, sonst nur die Grundmode).
        n_mod = self.membrane_modes if self.modal_source else 1
        # Speicher und statischer Kern hängen am GEOMETRIE-Objekt: wer
        # eine andere Kontur injiziert (Gegenproben 21/26/44), bekommt
        # automatisch einen frischen Speicher.
        store = geo.setdefault("_cache", {})
        # Druckverteilung auf der Membran für 3D (Gegenprobe 88)
        w_form = (self._bem_formgewichte(geo)[0] if "n_head" in geo
                  else np.zeros((0, 0)))
        if len(store) > 60000:                    # Speicher begrenzen
            store.clear()
        # Welche (ω, θ) fehlen noch?
        todo = []
        for i, om in enumerate(omega):
            miss = [j for j in range(theta.size)
                    if (float(om), float(theta[j])) not in store]
            if miss:
                todo.append((i, miss))
        wf_all = [self._membrane_mode_weight(r_front, mm + 1) @ W_front
                  for mm in range(n_mod)]
        # RANDLÖSUNG ÜBER KAPSELN HINWEG (Gegenprobe 74): u(ω, θ) hängt nur
        # an der Kontur (Elemente, CHIEF-Punkte, φ-Quadratur) und k = ω/c,
        # nicht an Membran, Spalt oder Löchern. Bis hier lag sie nur am
        # Geometrie-Objekt der Kapsel; jede Parameteränderung baute eine
        # neue Kapsel und löste alles neu (~8 s je 100 Frequenzpunkte).
        # Die Projektion auf Membranmode und Rückeinlass folgt unten je
        # Kapsel aus u — mit deren eigenen Gewichten.
        neu_loesen = [(i, miss) for i, miss in todo
                      if any((float(omega[i]), float(theta[j])) not in rand
                             for j in miss)]
        # Viele neue Frequenzen: aus der Interpolation der Randlösung
        # (Gegenprobe 84), sonst jede einzeln
        ip = self._bem_interpolation(geo, rand, omega, theta, neu_loesen)
        if ip is not None:
            u_ip = self._bem_interpoliert(ip, omega, theta, N)
        self._bem_solves = (getattr(self, "_bem_solves", 0)
                            + (len(neu_loesen) if ip is None else 0))
        neu_i = {i for i, _ in neu_loesen}
        for i, miss in todo:
            if i in neu_i and ip is not None:
                u = u_ip[i][:, miss]
            else:
                if i in neu_i:
                    # 1D/2D brauchen dieselbe Matrix auch für die
                    # Strahlungslast (Gegenprobe 87): gleich mitlösen
                    self._bem_loesen(
                        geo, rand, omega[i], theta[miss],
                        last=(self.squeeze_model != "3d" and "n_head" in geo
                              and (float(omega[i]), "last") not in rand))
                # auch Frisches aus dem Speicher: gleiche Anordnung, also
                # dieselbe Rundung wie bei der nächsten Kapsel
                u = np.stack([rand[(float(omega[i]), float(theta[j]))]
                              for j in miss], axis=1)
            with np.errstate(all="ignore"):
                # FRONT: Galerkin-Projektion auf die Membranmode (Fläche ×
                # Modengewicht, s. _cap_mode_quad). RÜCK: was dort steht,
                # entscheidet die Geometrie — bei der Doppelmembran
                # dieselbe Projektion auf der zweiten Membran, bei einer
                # Ein-Membran-Kapsel der Bohrungskranz des Rückeinlasses
                # (s. _bem_rear_inlet_weights). Nur so ist G das
                # Verhältnis der beiden Antriebe, die die Kette sieht.
                p_f = np.array([(wf @ u) / np.sum(wf)
                                for wf in wf_all])         # (n_mod, n_miss)
                p_r = (w_rear @ u) / np.sum(w_rear)         # (n_miss,)
                p_a = np.conj(w_form @ u[:w_form.shape[1]])  # (P, n_miss)
            for jj, j in enumerate(miss):
                store[(float(omega[i]), float(theta[j]))] = (
                    np.conj(p_f[:, jj]), complex(np.conj(p_r[jj] / p_f[0, jj])),
                    p_a[:, jj])
        F = np.empty((n_mod, omega.size, theta.size), dtype=complex)
        G = np.empty((omega.size, theta.size), dtype=complex)
        A = np.empty((w_form.shape[0], omega.size, theta.size), dtype=complex)
        for i, om in enumerate(omega):
            for j in range(theta.size):
                F[:, i, j], G[i, j], A[:, i, j] = store[(float(om),
                                                         float(theta[j]))]
        self._bem_cache = (key, F, G, A)
        return F, G

    def _bem_druckformen(self, omega, theta):
        """Einfallender (gebeugter) Druck auf den Membranen, entwickelt in
        die Polynome der Strahlungslast (Gegenprobe 88): p = Σ a_m·φ_m,
        Form (Anschlüsse, Nω, Nθ) in der Reihenfolge von
        _strahlungsmatrix, bezogen auf den Freifelddruck. Aus derselben
        Randlösung wie die Frontfaktoren, also der über den Umfang
        gemittelte Druck: die Anteile cos(nφ) des schrägen Einfalls tragen
        bei einem rotationssymmetrischen Lochbild nichts zum Ausgang bei
        und fehlen hier."""
        self._bem_front_modes(omega, theta)
        return self._bem_cache[3]

    def beugung_vorbereiten(self, f_hz):
        """Interpolation der Beugung (BEM) für das Raster ``f_hz`` [Hz]
        bereitstellen, wenn sie eingeschaltet ist und sich lohnt: wer
        danach in kleinen Blöcken rechnet, löst nicht jede Frequenz neu.
        Ohne Interpolation ohne Wirkung."""
        if not (self.include_diffraction and self.bem_interpolation
                and self.axial_body_model == "bem"):
            return
        geo, rand = self._bem_bereit()
        om = 2.0 * np.pi * np.asarray(f_hz, dtype=float)
        neu = [(i, None) for i, o in enumerate(om)
               if any((float(o), float(t)) not in rand
                      for t in self._BEM_IP_THETA)]
        self._bem_interpolation(geo, rand, om, self._BEM_IP_THETA, neu)

    def _bem_axial_fields(self, omega, theta):
        """Frontfaktor der GRUNDMODE und Front-Rück-Transfer.

        Dünner Aufsatz auf :meth:`_bem_front_modes` — dieselbe Rückgabe
        wie bisher, damit alle bestehenden Aufrufer unverändert bleiben.
        """
        F, G = self._bem_front_modes(omega, theta)
        return F[0], G

    def _bem_axial_transfer(self, omega, theta):
        """Nur der Front-Rück-Transfer G(θ) (s. :meth:`_bem_axial_fields`)."""
        return self._bem_axial_fields(omega, theta)[1]

    def _axial_body_transfer(self, omega, theta):
        """Front-Rück-Transfer G(θ) = p_rück/p_front der Doppelmembran-Scheibe.

        BEUGUNG UM DIE AXIALE KÖRPERAUSDEHNUNG (kein Fit-Koeffizient):
        Die beiden Membranen sitzen auf den Stirnflächen eines Körpers der
        axialen Dicke d_ext. Der externe Weg des rückwärtigen Schalls zur
        Frontmembran ist LÄNGER als die nackte Geometrie d_ext·cosθ, weil
        der Schall den Körper umlaufen muss. Modelliert als Pol-zu-Pol-
        Transfer der exakten Morse-Streureihe an der starren Kugel mit
        DURCHMESSER d_ext (gleiche Reihe wie _diffraction_factors, hier
        mit der korrekten AXIALEN Ausdehnung als Körperskala):

            G(θ) = Σ b_n(ka)·(−1)^n·P_n(cosθ) / Σ b_n(ka)·P_n(cosθ),
            b_n = (2n+1)(−i)^n / h'_n(ka),   ka = ω·(d_ext/2)/c.

        Für ka → 0 liefert das automatisch den bekannten 3/2-Dipolfaktor
        der starren Kugel (effektive Distanz 1.5·d_ext) samt der
        zugehörigen kleinen Amplituden-Asymmetrie — beides zweiter
        Ordnung konsistent zur internen RC-Laufzeit. Warum nicht die
        R_body-Kugel: deren Ring-Platzierung (bei d_rear_ax) ergibt nur
        ~0.6·d_ext effektiv (zu kurz), eine Kalotte am hinteren Pol
        ~2.5·R_body (zu lang, Superniere) — die 34-mm-Breitenkugel
        überzeichnet die axiale Ausdehnung der ~12 mm dünnen Scheibe.
        Bekannte Näherungsgrenze: eine Kugel überschätzt den Umweg einer
        FLACHEN Scheibe tendenziell etwas (kanonische Ersatzkörper-
        Vergleiche); der Wert ist aber vollständig hergeleitet, nicht
        kalibriert.
        """
        omega = np.atleast_1d(np.asarray(omega, dtype=float))
        theta = np.atleast_1d(np.asarray(theta, dtype=float))
        ka = omega * (0.5 * self.d_ext) / C_AIR
        n_max = int(np.max(ka)) + 12
        ct = np.cos(theta)
        P = [np.ones_like(ct), ct.copy()]
        for n in range(1, n_max):
            P.append(((2 * n + 1) * ct * P[n] - n * P[n - 1]) / (n + 1))
        num = np.zeros((omega.size, theta.size), dtype=complex)
        den = np.zeros_like(num)
        for n in range(n_max + 1):
            h1p = (_sph_jn(n, ka, derivative=True)
                   + 1j * _sph_yn(n, ka, derivative=True))
            base = (2 * n + 1) * (-1j) ** n / h1p
            den += np.outer(base, P[n])                 # vorderer Pol
            num += np.outer(base, (-1) ** n * P[n])     # hinterer Pol
        return np.conj(num / den)

    # ======================================================================
    # 3D-(r,phi)-Feldlöser: Sandwich mit diskreten Löchern
    # ======================================================================
    def _hole_ring_layout(self, rings):
        """Lochkreisliste [(Anzahl, Radius), ...] mit aufgelösten
        Gleichverteilungen — die Lagekonvention des 3D-Lösers.

        ``(Anzahl, None)`` = gleichmäßig über die Elektrode. Das wird als
        ISOTROPES Raster aus Hilfskreisen gelegt (Gegenprobe 48): gleicher
        Ringabstand Δr, Lochzahl je Kreis proportional zu seinem Umfang,
        so dass die Teilung auf dem Kreis ≈ Δr ist. Das ist die Zelle, die
        Škvor und die 2D-Homogenisierung voraussetzen (rund, Fläche S/n).
        Bis Gegenprobe 47 lagen die Hilfskreise flächengleich mit GLEICHER
        Lochzahl — außen entstanden so Zellen von 0.9 × 10 mm, die den
        Film künstlich versteiften.
        """
        r0 = self.r_post
        out = []
        for cnt, r_pcd in rings:
            if cnt <= 0:
                continue
            if r_pcd is not None:
                out.append((cnt, r_pcd))
                continue
            span = self.a_bp - r0
            n_sub = max(1, int(round(np.sqrt(
                cnt * span / (np.pi * (self.a_bp + r0))))))
            mids = r0 + (np.arange(n_sub) + 0.5) * span / n_sub
            counts = np.maximum(np.round(cnt * mids / mids.sum()),
                                1).astype(int)
            # Rundungsdifferenz am äußersten (größten) Ring ausgleichen
            counts[-1] += cnt - int(counts.sum())
            for c_k, r_k in zip(counts, mids):
                if c_k > 0:
                    out.append((int(c_k), float(r_k)))
        return out

    def _hole_positions(self):
        """Lochmitten der (vorderen) Elektrode: {'th': [...], 'bh': [...]},
        je Eintrag (Radius [m], Winkel [°], Rückversatz [°]) — die Lage-
        konvention des 3D-Lösers. Um den Rückversatz ist die Gegen-
        elektrode kreisweise verdreht, damit die Durchgangslöcher beider
        Seiten nicht zueinander zeigen (automatische K67-Verdrehung,
        zweite Backplate bei 'dual'): auf expliziten Lochkreisen die
        halbe eigene Teilung, auf dem gemeinsamen Raster ein Platz (dann
        liegen die Durchgangslöcher der Gegenseite über den Sacklöchern)
        bzw. ein halber, wenn mehr als jeder zweite Platz durchgebohrt ist.

        * Explizite Lochkreise: gleichverteilt je Kreis, das erste Loch
          beim angegebenen Winkel (Gegenprobe 73) — sonst nach Konvention
          Durchgangskreis m um 20°·m verdreht, Sacklochkreis m um
          15° + 20°·m (die realen Azimutwinkel sind selten dokumentiert;
          bei dichten Bohrbildern überlappen so Mündungen, s.
          loch_befund).
        * GLEICHVERTEILTE Anteile beider Lochtypen bilden EIN gemeinsames
          isotropes Raster (s. _hole_ring_layout), auf dem sich Durch-
          gangs- und Sacklöcher gleichmäßig ABWECHSELN — wie an der realen
          K67 (120 Senkungen, jede zweite durchgebohrt). Bis Gegenprobe 47
          lagen beide Typen als getrennte Raster auf denselben Hilfskreisen,
          nur 15° gegeneinander verdreht: auf einem Kreis mit 26 Löchern
          (Teilung 13.8°) saß das Sackloch dann 1.2° neben dem Durchgangs-
          loch — die Mündungen überlappten (Gegenprobe 48).
        """
        cached = getattr(self, "_hole_pos_cache", None)
        if cached is not None:
            return cached
        th, bh = [], []
        # Herkunft je Loch (Lochtyp, Zeile) für die Plausibilität
        # (loch_befund); None = gleichverteiltes Raster
        z_th, z_bh = [], []
        m_th = 0
        for i, ((cnt, r_pcd), ph) in enumerate(zip(self._th_rings,
                                                   self._th_phase)):
            if cnt > 0 and r_pcd is not None:
                start = 20.0 * m_th if ph is None else ph
                for k in range(cnt):
                    th.append((r_pcd, start + 360.0 * k / cnt, 180.0 / cnt))
                    z_th.append(("th", i))
                m_th += 1
        m_bh = 0
        for i, ((cnt, r_pcd), ph) in enumerate(zip(self._bh_rings,
                                                   self._bh_phase)):
            if cnt > 0 and r_pcd is not None:
                start = 15.0 + 20.0 * m_bh if ph is None else ph
                for k in range(cnt):
                    bh.append((r_pcd, start + 360.0 * k / cnt, 180.0 / cnt))
                    z_bh.append(("bh", i))
                m_bh += 1
        u_th = sum(c for c, r in self._th_rings if r is None and c > 0)
        u_bh = sum(c for c, r in self._bh_rings if r is None and c > 0)
        n_u = u_th + u_bh
        if n_u > 0:
            rings = self._hole_ring_layout([(n_u, None)])
            # Durchgangsanteil je Kreis, Rundungsrest am größten Kreis
            t_k = [int(round(c * u_th / n_u)) for c, _ in rings]
            t_k[-1] += u_th - sum(t_k)
            for k, ((c_k, r_k), t) in enumerate(zip(rings, t_k)):
                t = min(max(t, 0), c_k)
                # Rückversatz: belegen Durchgangslöcher höchstens jeden
                # zweiten Platz, liegen nie zwei nebeneinander — dann EIN
                # Platz weiter, und die Durchgangslöcher der Gegenseite
                # sitzen über den Sacklöchern dieser Seite. Sonst (mehr als
                # die Hälfte, z. B. 2 von 3) muss irgendwo ein Paar kollidieren;
                # dann ein halber Platz, zwischen die Löcher.
                turn = 360.0 / c_k if 2 * t <= c_k else 180.0 / c_k
                for j in range(c_k):
                    deg = 20.0 * k + 360.0 * j / c_k
                    # Bresenham-Verteilung: t von c_k Plätzen gleichmäßig
                    is_th = ((j + 1) * t) // c_k - (j * t) // c_k == 1
                    (th if is_th else bh).append((r_k, deg, turn))
                    (z_th if is_th else z_bh).append(None)
        self._hole_pos_cache = {"th": th, "bh": bh,
                                "zeile_th": z_th, "zeile_bh": z_bh}
        return self._hole_pos_cache

    def _zwischenspalt_zellen(self):
        """Querweg des K67-Zwischenspalts für die 1D/2D-Kette (Gegenprobe
        76): (β_1, β_2, Befund). Die Kette rechnet je Hälfte die Engstelle
        Z_i = β_i/(π·K·n_th) zwischen den Kernen und dem Flächenmittel des
        Drucks, an dem die Nachgiebigkeit des Schichtvolumens hängt.

        Bis Gegenprobe 76 war β = B(q) die Škvor-Zelle: der Querweg vom
        Kern zum Mitteldruck, als läge die Gegenseite dort, wo das Feld der
        Kerne gerade sein Mittel hat. Versetzte Kerne liegen aber gerade am
        TIEFSTEN Punkt dieses Felds (an der K67 jeder Kern 2 mm vor vier
        Kernen der Gegenseite): das 2D-Modell lag dort 26 % unter dem
        Querweg aus den Kernlagen, der 1D-Pfad mit halben Zellen 63 %.
        Jetzt rechnen beide den Querweg aus denselben Kernlagen wie der
        3D-Löser (_feet: Rückhälfte kreisweise oder global um
        half_rotation_deg verdreht), s. _zwischenspalt_querweg.

        Befund (leer = unauffällig): 'fluchtend' = Anzahl sich
        überlappender Kernpaare beider Hälften (als sich berührend
        gerechnet), 'zellnaeherung' = Anzahl der Kerne, wenn es mehr als
        _QUERWEG_MAX sind (dann die Škvor-Zelle)."""
        hp = self._hole_positions()
        rot = None if self._half_rot_auto else self.half_rotation_deg
        r_, d_, t_ = (np.array(hp["th"], dtype=float).reshape(-1, 3).T
                      if hp["th"] else (np.zeros(0),) * 3)
        befund = {}
        n = r_.size
        if n == 0:
            return 0.0, 0.0, befund
        if 2 * n > _QUERWEG_MAX:
            q = min(n * self.r_th**2 / self.a_bp**2, 1.0)
            B = (max(q / 2 - q**2 / 8 - np.log(q) / 4 - 3.0 / 8.0, 0.0)
                 if q < 1.0 else 0.0)
            befund["zellnaeherung"] = 2 * n
            return B, B, befund
        zv = r_ * np.exp(1j * np.deg2rad(d_))
        zh = r_ * np.exp(1j * np.deg2rad(d_ + (t_ if rot is None else rot)))
        R1, R2, paare = _zwischenspalt_querweg(zv, self.r_th, zh, self.r_th,
                                               self.a_bp, self.r_post)
        if paare:
            befund["fluchtend"] = paare
        # β so, dass β/(π·K·n_th) genau R/K ist
        return np.pi * self.n_th * R1, np.pi * self.n_th * R2, befund

    def _loch_befund(self):
        """Plausibilität der Lochlage (Gegenprobe 73), Lage wie im 3D-Löser
        (_hole_positions) auf beiden Elektroden: Mündungen, die eine
        Mündung einer ANDEREN Zeile schneiden (die Löcher einer Zeile
        dürfen sich zum Ringschlitz schließen, Gegenprobe 60), über den
        Plattenrand oder unter den Mittenpfosten reichen. Das Modell
        rechnet solche Löcher weiter — sich schneidende als getrennte
        Mündungen, überstehende nur mit dem Teil auf der Platte —, meldet
        es aber. Rückgabe: dict (leer = unauffällig) mit
          'ueberlappung': (Paare, größte Überdeckung [m]),
          'rand': (Mündungen, größter Überstand [m]),
          'pfosten': (Mündungen, größter Überstand [m])."""
        hp = self._hole_positions()
        r_m = {"th": self.r_bh if self.stepped else self.r_th,
               "bh": self.r_bh}
        # Rückseite wie im 3D-Löser (_feet): K67 mit Zwischenspalt dreht
        # beide Lochtypen (kreisweise oder global um half_rotation_deg),
        # 'dual' beide kreisweise; die einteilige Platte trägt hinten
        # dasselbe Bild wie vorn, 'single' hat keine Rückseite
        rot = None
        if self.architecture == "dual_diaphragm" and self.h_center > 0.0:
            rueck = ("th", "bh")
            rot = None if self._half_rot_auto else self.half_rotation_deg
        elif self.architecture == "dual":
            rueck = ("th", "bh")
        else:
            rueck = None
        seiten = [{}] + ([{t: True for t in rueck}] if rueck else [])
        befund = {}
        ueb, tief = 0, 0.0
        tol = 1e-9
        for gedreht in seiten:
            R, x, y, r, z = [], [], [], [], []
            for typ in ("th", "bh"):
                for (rr, deg, turn), zeile in zip(hp[typ], hp["zeile_" + typ]):
                    if gedreht.get(typ):
                        deg = deg + (turn if rot is None else rot)
                    a = np.deg2rad(deg)
                    R.append(rr)
                    x.append(rr * np.cos(a))
                    y.append(rr * np.sin(a))
                    r.append(r_m[typ])
                    z.append(zeile)
            if not R:
                continue
            x, y, r = np.array(x), np.array(y), np.array(r)
            ids = np.array([-1 if q is None else
                            (0 if q[0] == "th" else 1) * 100000 + q[1]
                            for q in z])
            # Kandidaten: Paare näher als zwei größte Radien (k-d-Baum,
            # O(N log N) — die GUI erlaubt bis 2·32·2000 Löcher)
            if _HAS_SCIPY:
                from scipy.spatial import cKDTree
                paare = cKDTree(np.column_stack([x, y])).query_pairs(
                    2.0 * float(r.max()) + tol, output_type="ndarray")
                ia, ib = paare[:, 0], paare[:, 1]
            else:
                ia, ib = np.triu_indices(x.size, 1)
            if ia.size:
                d = np.hypot(x[ia] - x[ib], y[ia] - y[ib]) - r[ia] - r[ib]
                gleich = (ids[ia] == ids[ib]) & (ids[ia] >= 0)
                m = ~gleich & (d < -tol)
                ueb += int(m.sum())
                if m.any():
                    tief = max(tief, float(-d[m].min()))
            if gedreht:
                continue                  # Rand und Pfosten: Radien gleich
            R = np.array(R)
            raus = R + r - self.a_bp
            if np.any(raus > tol):
                befund["rand"] = (int(np.sum(raus > tol)), float(raus.max()))
            if self.r_post > 0.0:
                rein = np.where(R > 0.0, self.r_post - (R - r), -np.inf)
                if np.any(rein > tol):
                    befund["pfosten"] = (int(np.sum(rein > tol)),
                                         float(rein.max()))
        if ueb:
            befund["ueberlappung"] = (ueb, tief)
        return befund

    def _loch_befund_text(self):
        """Warnungstext zu loch_befund (deutsch wie alle Modellwarnungen;
        die App zeigt eigene, zweisprachige Texte)."""
        b, teile = self.loch_befund, []
        if "ueberlappung" in b:
            n, t = b["ueberlappung"]
            teile.append(f"{n} Mündungspaare verschiedener Lochkreise "
                         f"überlappen (bis {1e3 * t:.3f} mm); das Modell "
                         f"rechnet sie als getrennte Mündungen.")
        if "rand" in b:
            n, t = b["rand"]
            teile.append(f"{n} Mündungen reichen bis {1e3 * t:.3f} mm über "
                         f"den Plattenrand; gerechnet wird nur der Teil auf "
                         f"der Platte.")
        if "pfosten" in b:
            n, t = b["pfosten"]
            teile.append(f"{n} Mündungen reichen bis {1e3 * t:.3f} mm unter "
                         f"den Mittenpfosten; gerechnet wird nur der Teil "
                         f"außerhalb.")
        return "Lochlage: " + " ".join(teile)

    def _zwischenspalt_text(self):
        """Warnungstext zu zwischenspalt_befund (Gegenprobe 76)."""
        b, teile = self.zwischenspalt_befund, []
        sm = self.squeeze_model.upper()
        if "fluchtend" in b:
            teile.append(f"{b['fluchtend']} Kernpaare beider Hälften "
                         f"überlappen; {sm} rechnet sie als sich berührend "
                         f"(obere Schranke des Querwegs), den direkten "
                         f"Durchtritt löst nur der 3D-Löser.")
        if "zellnaeherung" in b:
            teile.append(f"{b['zellnaeherung']} Kerne sind zu viele für die "
                         f"Lagerechnung (höchstens {_QUERWEG_MAX}); {sm} "
                         f"rechnet mit der Škvor-Zelle, die den Querweg "
                         f"versetzter Kerne unterschätzt (K67: 26 %).")
        return "Zwischenspalt: " + " ".join(teile)

    def _drain_coverage_radius(self):
        """Überdeckungsradius der Durchgangslöcher [m]: der größte Abstand,
        den ein Punkt der Elektrode (r_post … a_bp) bis zur NÄCHSTEN
        Durchgangsbohrung hat — Lage wie im 3D-Löser (Ring m um 20°·m
        verdreht, Gleichverteilungen als isotropes Raster). Ein offener
        Randspalt zählt als Senke am Plattenrand.

        Das ist die Größe, an der die Homogenisierung der 1D/2D-Modelle
        scheitert (Gegenprobe 48): beide zwingen der Membran über jeder
        Lochzelle die GLOBALE Modenform auf. Reicht der lochfreie Bereich
        weit, verformt sich die gespannte Membran dort örtlich (sie weicht
        dem gestauten Film aus) — das kann nur der 3D-Löser. Bei
        gleichverteilten Löchern ist der Radius ≈ 1.3·a_bp/√n (Quadrat-
        raster: √(π/2) = 1.25), bei einem einzelnen Lochkreis der Abstand
        zur Mitte oder zum Rand.
        """
        cached = getattr(self, "_rho_cov", None)
        if cached is not None:
            return cached
        r0 = self.r_post
        if self.n_th == 0:
            if self.ring_vent_w > 0.0:
                self._rho_cov = self.a_bp - r0
            else:
                self._rho_cov = float("inf")
            return self._rho_cov
        pos = np.array([(r, d) for r, d, _ in self._hole_positions()["th"]])
        hx = pos[:, 0] * np.cos(np.deg2rad(pos[:, 1]))
        hy = pos[:, 0] * np.sin(np.deg2rad(pos[:, 1]))
        # Abtastung der Elektrode (Randpunkte eingeschlossen: dort liegt
        # das Maximum bei einzelnen Lochkreisen)
        rs = np.linspace(r0, self.a_bp, 121)
        ph = np.linspace(0.0, 2.0 * np.pi, 361)[:-1]
        best = 0.0
        # sehr viele Bohrungen: nächste Nachbarn über einen k-d-Baum statt
        # aller Paare (64 000 Bohrungen: 21 s); bis 4000 wie bisher
        baum = None
        if hx.size > 4000 and _HAS_SCIPY:
            from scipy.spatial import cKDTree
            baum = cKDTree(np.column_stack([hx, hy]))
        for r_s in rs:
            px = r_s * np.cos(ph)
            py = r_s * np.sin(ph)
            if baum is not None:
                dmin = baum.query(np.column_stack([px, py]))[0]
            else:
                d2 = ((px[:, None] - hx[None, :]) ** 2
                      + (py[:, None] - hy[None, :]) ** 2)
                dmin = np.sqrt(np.min(d2, axis=1))
            if self.ring_vent_w > 0.0:
                dmin = np.minimum(dmin, self.a_bp - r_s)
            best = max(best, float(np.max(dmin)))
        self._rho_cov = best
        return best

    def _polarized_gap_profile(self, r):
        """Örtlicher Spalt der polarisierten Seite h(r) = h − w(r) mit der
        EXAKTEN statischen Auslenkung (Gegenprobe 49) — dieselbe, die das
        2D-Feld über _fld_sag_shape benutzt. Ohne Boden; den setzt der
        Aufrufer."""
        u = np.minimum((np.asarray(r, float) / self.a_mem) ** 2, 1.0)
        return self.h_gap - np.interp(u, self._st["u"], self._w_static)

    def homogenization_limit(self):
        """Obere Frequenz, bis zu der die Loch-Homogenisierung der 1D/2D-
        Modelle gegen den 3D-Löser abgesichert ist (Gegenproben 48/53).

        PHYSIK. 1D und 2D verschmieren die Bohrungen zu einer Senken-
        dichte und zwingen der Membran über jeder Lochzelle die GLOBALE
        Modenform auf. Über einem lochfreien Bereich vom Radius ρ (der
        Überdeckungsradius, s. _drain_coverage_radius) staut sich aber
        der Film, und die gespannte Membran weicht ihm örtlich aus — sie
        beult sich zwischen den Löchern. Maßgeblich ist das Verhältnis der
        Filmkraft zur Steifigkeit der Beule auf dieser Skala (k = j01/ρ):

            Π(ω) = j01² · (ω / (|K(ω)|·k²)) / |T·k² − ω²·σ|.

        K(ω) ist die volle Filmleitfähigkeit (Reibung UND Trägheit der
        Spaltluft, dieselbe wie im Feld- und 3D-Modell), σ die Flächen-
        masse der Membran. Im Tiefton bleibt die bisherige Form

            Π = ω · 12μ·ρ⁴ / (h³ · T · j01²);

        beim weiten Spalt wächst |K0/K| mit der Schubzahl (die Luft im
        Spalt wird träge), und nahe der Beulresonanz

            f_ρ = (j01/(2π·ρ)) · √(T/σ)   (= f_res · (j01/z1) · a_mem/ρ)

        verschwindet die Steifigkeit der Beule — dort reicht jede Film-
        kraft (steife ½"-Kapsel, 65 µm, 16 Löcher: 2D weicht ab etwa
        19 kHz um mehr als 1 dB ab, f_ρ = 25,9 kHz; die rein viskose
        Grenze lag bei 107 kHz, die neue bei 17,6 kHz).
        Der Atmosphärendruck kürzt sich heraus; die Kompressibilität senkt
        die Filmkraft und bleibt deshalb auf der sicheren Seite weg. f_hom
        ist die Frequenz mit Π = _PI_HOM (10, vorsichtiger Rand, s. dort);
        Π wächst unterhalb f_ρ monoton, die Grenze ist eindeutig.

        LOCHKREISE: zusätzlich die Grenze der Lochkreis-Darstellung
        (s. _ring_repr_limit); ``f_limit`` ist die kleinere der beiden.

        GEPRÜFT UND VERWORFEN: (a) die Kompressibilität INNERHALB der
        Škvor-Zelle — die exakte Lösung (modifizierte Besselfunktionen)
        ändert B bis zur Zell-Squeeze-Zahl 1 um < 1 %; (b) Modenabbruch
        der Membran — membrane_modes = 3 ändert die 2D-Rechnung um
        < 0.01 dB; (c) Sacklöcher als Entlastung — 36 tiefe Sacklöcher
        zwischen 12 Durchgangslöchern senken die Abweichung nur von 10
        auf 7.6 dB. Es zählen deshalb nur die Durchgangslöcher.

        T ist die Membranspannung des 3D-Felds (s. _membrane_tension_3d),
        h der wirksame Frontspalt.

        Rückgabe: dict mit ``rho`` [m], ``tension`` [N/m],
        ``pi_per_omega`` [s] (Tieftonform Π/ω), ``f_rho`` [Hz]
        (Beulresonanz), ``f_hom`` [Hz] (lokale Grenze), ``f_ring`` [Hz]
        (Lochkreis-Darstellung), ``f_limit`` [Hz] (die kleinere) und
        ``cause`` ('local' oder 'ring'); inf, wo nichts die Grenze setzt.
        """
        rho = self._drain_coverage_radius()
        tension = self._membrane_tension_3d()
        f_ring = self._ring_repr_limit()
        inf = float("inf")
        if not np.isfinite(rho) or rho <= 0.0:
            return dict(rho=rho, tension=tension, pi_per_omega=0.0,
                        f_rho=inf, f_hom=inf, f_ring=f_ring,
                        f_limit=f_ring,
                        cause="ring" if np.isfinite(f_ring) else "local")
        h = self.h_gap_front
        j01 = 2.404825557695773
        coef = 12.0 * MU_AIR * rho ** 4 / (h ** 3 * tension * j01 ** 2)
        # Beulresonanz aus derselben Spannung und Flächenmasse
        sigma = self.sigma_mem
        f_rho = j01 / (2.0 * np.pi * rho) * np.sqrt(tension / sigma)

        def _pi(f):
            om = 2.0 * np.pi * f
            a_v = 0.5 * h * np.sqrt(1j * om * RHO0 / MU_AIR)
            K = h / (1j * om * RHO0) * (1.0 - np.tanh(a_v) / a_v)
            k_rel = (h ** 3 / (12.0 * MU_AIR)) / abs(K)
            return om * coef * k_rel / abs(1.0 - (f / f_rho) ** 2)

        # Klammer: die rein viskose Grenze ist eine obere Schranke
        # (|K| ≤ K0, Beulfaktor ≥ 1 unterhalb f_ρ), f_ρ ebenso
        f_hi = min(self._PI_HOM / (2.0 * np.pi * coef),
                   f_rho * (1.0 - 1e-9))
        while _pi(f_hi) < self._PI_HOM and f_hi < f_rho * (1.0 - 1e-6):
            f_hi = min(2.0 * f_hi, f_rho * (1.0 - 1e-9))
        f_lo = 1e-6 * f_hi
        for _ in range(80):                      # Bisektion in log f
            f_mid = np.sqrt(f_lo * f_hi)
            if _pi(f_mid) < self._PI_HOM:
                f_lo = f_mid
            else:
                f_hi = f_mid
        f_hom = float(f_hi)
        return dict(rho=rho, tension=tension, pi_per_omega=coef,
                    f_rho=float(f_rho), f_hom=f_hom, f_ring=f_ring,
                    f_limit=min(f_hom, f_ring),
                    cause="ring" if f_ring < f_hom else "local")

    def _ring_repr_limit(self):
        """Grenze der LOCHKREIS-Darstellung der 1D/2D-Modelle [Hz]
        (Gegenprobe 53).

        Das Radialfeld verschmiert jeden Lochkreis zu einem Gaußband der
        Breite _RING_BAND·a_bp. Der reale Kreis aus vielen Löchern wirkt
        aber als Liniensenke; die Bandbreite ist eine Darstellungswahl
        ohne eindeutigen Wert, und bei Kreisen mit vielen Löchern hängt
        das Ergebnis davon um mehrere dB ab — genau dort weicht es auch
        vom 3D-Löser ab (Formanpassung an das radial stark gegliederte
        Druckfeld; der Filmwiderstand bei erzwungener Form stimmt dagegen
        auf 3 %). Geprüft wird die Selbstkonsistenz: der Membran-Volumen-
        fluss auf Achse (Quelldrücke wie in transfer_function) mit dem
        Standardband gegen das schmalste darstellbare Band (1,5 Zellen,
        Liniensenke); die Grenze ist die erste Frequenz mit einer Spanne
        über _RING_REPR_DB. Immer über das 2D-Feld — auch für 1D, das
        die Lochkreise noch gröber zusammenfasst.

        inf ohne explizite Lochkreise (gleichverteilte Löcher) und im 3D.
        """
        cached = getattr(self, "_f_ring_cache", None)
        if cached is not None:
            return cached
        f_ring = float("inf")
        if (self.squeeze_model != "3d" and self.n_th > 0
                and any(c > 0 and r is not None for c, r in self._th_rings)):
            ff = np.logspace(np.log10(20.0), np.log10(self._F_BAND_TOP), 64)
            om = 2.0 * np.pi * ff
            p_f, p_r = self._source_pressures(om, np.array([0.0]))
            keep = (self.squeeze_model, self._fld_dens_th)
            q = []
            try:
                # Indikator in der Banddarstellung (Gegenprobe 53): wie
                # stark das Ergebnis an der Bandbreite hängt, zeigt an, wo
                # das radial stark gegliederte Druckfeld eine Formanpassung
                # der Membran verlangt — unabhängig davon, wie der Film die
                # Lochkreise anschließt (Makroelement, Gegenprobe 60)
                self._RING_MAKRO = False
                self.squeeze_model = "2d"
                for dens in (keep[1], self._fld_dens_th_line):
                    self._fld_dens_th = dens
                    T_total, T_rear = self._assemble_network(om)
                    q.append(self._membrane_volume_velocity(
                        om, T_total, T_rear, p_f[:, 0], p_r[:, 0]))
            finally:
                self.squeeze_model, self._fld_dens_th = keep
                del self._RING_MAKRO
            d = np.abs(20.0 * np.log10(np.abs(q[0] / q[1])))
            over = np.nonzero(d > self._RING_REPR_DB)[0]
            if over.size:
                k = over[0]
                if k == 0:
                    f_ring = float(ff[0])
                else:
                    x0, x1 = d[k - 1], d[k]
                    f_ring = float(ff[k - 1] * (ff[k] / ff[k - 1]) ** (
                        (self._RING_REPR_DB - x0) / (x1 - x0)))
        self._f_ring_cache = f_ring
        return f_ring

    def _grid_3d_mouths(self):
        """(kleinster Mündungsradius, größter Lochmitten-Radius) der
        Mündungen, die ein 3D-Film sieht — oder None ohne Löcher.
        Membranseitig mündet die weite Senkung (Stufenbohrung) bzw. das
        Loch selbst, dazu die Sacklöcher; im K67-Zwischenspalt der enge
        Kern."""
        radii = []
        if self.n_th > 0:
            radii.append(self.r_bh if self.stepped else self.r_th)
            if self.architecture == "dual_diaphragm" and self.h_center > 0.0:
                radii.append(self.r_th)
        if self.n_bh > 0:
            radii.append(self.r_bh)
        hp = self._hole_positions()
        centers = [p[0] for p in hp["th"] + hp["bh"]]
        if not radii or not centers:
            return None
        return min(radii), max(centers)

    def _grid_3d_size(self):
        """(Nr, Np) des 3D-Gitters: radiale Zellen über der Elektrode,
        azimutale Zellen je Umlauf. ``_n_r_3d``/``_n_phi_3d`` > 0 setzen
        die Werte direkt (Konvergenzprüfungen)."""
        # GROB (Standard): radial das 2D-Feldgitter (60). Azimutal
        # 96 Zellen; mit center_gap > 0 (K67-Modus — und bei single/dual,
        # deren center_gap-Standardwert ebenfalls > 0 ist) 4 Zellen je
        # Durchgangsloch, 96…320: der Lochabstand UND der Verdrehungs-
        # Versatz der Hälften im Zwischenspalt müssen aufgelöst werden.
        Nr = self._fld_N
        if self.h_center > 0.0:
            Np = int(max(96, min(4 * max(self.n_th, 1), 320)))
        else:
            Np = 96
        if self.grid_3d == "fine":
            # FEIN (Gegenprobe 50): Der Gitterfehler sitzt an den
            # Mündungen; mit konturtreuen Randflächen (Gegenprobe 51)
            # fällt er quadratisch mit der Zellweite, eine Mündung kleiner
            # als eine Zelle bleibt aber unkorrigiert. Welche Richtung
            # zählt, hängt von der Bauform ab (K67: radial, 96er-Umfangs-
            # raster: azimutal) — deshalb nach dem kleinsten Mündungs-
            # radius r_m statt mit festem Faktor: Zellweite radial und
            # azimutal (am äußersten Lochmittenkreis) höchstens r_m/2,
            # dazu mindestens 1.5-mal feiner als grob. Obergrenze
            # _GRID_FINE_MAX Zellen je Feld (Speicher, Rechenzeit) —
            # greift sie, warnt _build_3d_geometry.
            Nr_c, Np_c = Nr, Np
            Nr = int(np.ceil(1.5 * Nr_c))
            Np = 2 * int(np.ceil(0.75 * Np_c))
            m = self._grid_3d_mouths()
            if m is not None:
                r_m, R = m
                k = self._GRID_FINE_CELLS
                Nr = max(Nr, int(np.ceil(k * (self.a_bp - self.r_post)
                                         / r_m)))
                Np = max(Np, 2 * int(np.ceil(k * np.pi * R / r_m)))
            if Nr * Np > self._GRID_FINE_MAX:
                s = np.sqrt(self._GRID_FINE_MAX / float(Nr * Np))
                Nr = max(Nr_c, int(Nr * s))
                Np = max(Np_c, 2 * int(0.5 * Np * s))
        n_r = int(getattr(self, "_n_r_3d", 0))
        n_p = int(getattr(self, "_n_phi_3d", 0))
        return (n_r if n_r > 0 else Nr), (n_p if n_p > 0 else Np)

    def _freistich_tiefe(self, r):
        """Zusatztiefe des Clearance-Rings (Freistich) am Radius ``r``
        [m] aus der exakten Ringgeometrie — für die Elektrostatik, die den
        örtlichen Spalt h + Tiefe sieht (Gegenprobe 71); unabhängig vom
        Feldgitter, also auch für schmale Ringe, die der Film als
        Schlitz-Stub rechnet. Außerhalb des Rings 0."""
        r = np.asarray(r, dtype=float)
        if not (self.clearance_ring_width > 0.0
                and self.clearance_ring_depth > 0.0
                and self.clearance_ring_diameter > 0.0):
            return np.zeros(r.shape)
        r_ring = 0.5 * self.clearance_ring_diameter
        return np.where(np.abs(r - r_ring)
                        <= 0.5 * self.clearance_ring_width,
                        self.clearance_ring_depth, 0.0)

    def _clearance_on_grid(self, r_c, dr, r0):
        """Clearance-Ring auf einem Radialgitter (Zellmitten r_c, Zell-
        breite dr, Gitterbeginn r0): Relief-Karte (Zusatztiefe je Zelle),
        wenn der Ring mindestens eine Zelle breit ist, sonst die Zelle
        des Schlitz-Stubs. Gemeinsam für das 2D-Feld und das 3D-Gitter,
        das mit ``grid_3d='fine'`` eigene Zellbreiten hat."""
        relief = np.zeros(r_c.size)
        stub = None
        if (self.clearance_ring_width > 0.0
                and self.clearance_ring_depth > 0.0
                and self.clearance_ring_diameter > 0.0):
            r_ring = 0.5 * self.clearance_ring_diameter
            if self.clearance_ring_width >= dr:
                relief[np.abs(r_c - r_ring)
                       <= 0.5 * self.clearance_ring_width] = \
                    self.clearance_ring_depth
            else:
                # Zelle, die den Ringradius enthält — gezählt ab r0 (mit
                # Mittenterminierung beginnt das Gitter am Pfostenrand;
                # bis Gegenprobe 50 wurde ab 0 gezählt)
                stub = int(np.clip((r_ring - r0) / dr, 0, r_c.size - 1))
        return relief, stub

    def _lochband_layout(self, r_f, dr, r0, N):
        """Lochbänder des 2D-Felds (Gegenprobe 60, s. _lochband_makro).

        Je expliziter Lochkreis eine Gruppe, Lage wie im 3D-Löser (das
        erste Loch beim angegebenen Winkel, Gegenprobe 73, sonst
        Durchgangskreis m um 20°·m, Sacklochkreis m um 15° + 20°·m
        verdreht; filmseitig zählt bei Stufenbohrung die weite Senkung);
        ein Kreis mit R < r ist ein Mittelloch. Kreise, deren Lochspannen
        [R − r, R + r] sich berühren, teilen sich ein Band. Jedes Band
        reicht um _RING_MARGIN Abklinglängen der Lochharmonischen (Faktor
        e^(±c/g), g = ggT der Lochzahlen) über die Spanne hinaus, höchstens
        bis zur logarithmischen Mitte zum Nachbarband und bis an die
        Plattenränder; stoßen zwei Bänder auf dem Gitter zusammen, werden
        sie vereinigt. Freistich-Zellen gehen mit dem statischen
        Leitfähigkeitsverhältnis ((h + t)/h)³ ein (oberhalb einiger kHz
        nähert das die Trägheit im Freistich-Anteil des Bandes nur).

        Setzt _fld_bands (leer: Gaußband-Darstellung), _fld_ring_groups,
        _fld_area_film (Filmfläche je Zelle), _fld_area_hole (je Gruppe
        und Zelle), _fld_cell_merged (Zelle ganz im Mittelloch -> Gruppe,
        sonst −1) und _fld_band_note (Grund, falls keine Bänder).
        """
        import math
        grp = []
        rw_th = self.r_bh if self.stepped else self.r_th
        m = 0
        for (cnt, R), ph in zip(self._th_rings, self._th_phase):
            if cnt > 0 and R is not None:
                grp.append(dict(typ="th", n=int(cnt), R=float(R), r=rw_th,
                                phase=math.radians(20.0 * m if ph is None
                                                   else ph)))
                m += 1
        m = 0
        for (cnt, R), ph in zip(self._bh_rings, self._bh_phase):
            if cnt > 0 and R is not None:
                grp.append(dict(typ="bh", n=int(cnt), R=float(R),
                                r=self.r_bh,
                                phase=math.radians(15.0 + 20.0 * m
                                                   if ph is None else ph)))
                m += 1
        for G in grp:
            G["mitte"] = G["R"] - G["r"] < 0.5 * dr
        self._fld_ring_groups = grp
        self._fld_bands = []
        self._fld_area_film = self._fld_area.copy()
        self._fld_area_hole = np.zeros((len(grp), N))
        self._fld_cell_merged = -np.ones(N, dtype=int)
        self._fld_band_note = None
        if not grp:
            return
        if not _HAS_SCIPY:
            self._fld_band_note = "ohne SciPy"
            return
        mid = [i for i, G in enumerate(grp) if G["mitte"]]
        if mid and (r0 > 0.0 or len(mid) > 1):
            self._fld_band_note = ("Mittelloch mit Pfosten" if r0 > 0.0
                                   else "mehrere Mittellöcher")
            return
        if any(G["R"] - G["r"] < r0 for G in grp if not G["mitte"]):
            self._fld_band_note = "Lochkreis über dem Pfosten"
            return

        # Loch- und Filmflächen je Zelle (Kreis-Kreis-Schnitt, exakt)
        A_hole = np.zeros((len(grp), N))
        for gi, G in enumerate(grp):
            R_g = 0.0 if G["mitte"] else G["R"]
            n_g = 1 if G["mitte"] else G["n"]
            lens = np.array([n_g * _linsen_flaeche(rf, R_g, G["r"])
                             for rf in r_f])
            A_hole[gi] = np.maximum(np.diff(lens), 0.0)
        A_film = np.maximum(self._fld_area - A_hole.sum(axis=0), 0.0)
        merged = -np.ones(N, dtype=int)
        if mid:
            full = A_film <= 1e-9 * self._fld_area
            k = 0
            while k < N and full[k]:
                merged[k] = mid[0]
                k += 1

        # Cluster sich berührender Lochspannen, dann Bänder auf dem Gitter
        def _span(i):
            G = grp[i]
            return (r0 if G["mitte"] else G["R"] - G["r"]), G["R"] + G["r"]

        cls = []
        for i in sorted(range(len(grp)), key=lambda i: _span(i)[0]):
            lo, hi = _span(i)
            if cls and lo <= cls[-1]["hi"] + dr:
                cls[-1]["ids"].append(i)
                cls[-1]["hi"] = max(cls[-1]["hi"], hi)
            else:
                cls.append(dict(ids=[i], lo=lo, hi=hi))

        def _snap(j):
            c = cls[j]
            ns = [grp[i]["n"] for i in c["ids"] if not grp[i]["mitte"]]
            gc = reduce(math.gcd, ns) if ns else 0
            has_mid = any(grp[i]["mitte"] for i in c["ids"])
            lo, hi = c["lo"], c["hi"]
            lo_m = lo * math.exp(-self._RING_MARGIN / gc) if gc else lo
            hi_m = hi * math.exp(self._RING_MARGIN / gc) if gc else hi
            if j > 0:
                lo_m = max(lo_m, math.sqrt(cls[j - 1]["hi"] * lo))
            if j + 1 < len(cls):
                hi_m = min(hi_m, math.sqrt(hi * cls[j + 1]["lo"]))
            if has_mid:
                f1 = 0
            else:
                f1 = int(np.clip(min(math.floor((lo_m - r0) / dr + 1e-9),
                                     math.floor((lo - r0) / dr + 1e-9)),
                                 0, N - 1))
            f2 = int(np.clip(max(math.ceil((hi_m - r0) / dr - 1e-9),
                                 math.ceil((hi - r0) / dr - 1e-9)),
                             f1 + 1, N))
            if has_mid:
                first = int(np.sum(merged >= 0))
                f2 = max(f2, first + 1)
            return f1, f2

        def _ggt(ids):
            ns = [grp[i]["n"] for i in ids if not grp[i]["mitte"]]
            return reduce(math.gcd, ns) if ns else 0

        def _knoten(ids, lo, hi):
            """Größe des Sektorgitters, wenn diese Kreise ein Band teilen."""
            gc = _ggt(ids)
            gr = [(grp[i]["n"], grp[i]["R"], grp[i]["r"], grp[i]["phase"])
                  for i in ids if not grp[i]["mitte"]]
            if not gr:
                return 0
            f1 = int(np.clip(math.floor(
                (lo * math.exp(-self._RING_MARGIN / gc) - r0) / dr), 1, N - 1))
            f2 = int(np.clip(math.ceil(
                (hi * math.exp(self._RING_MARGIN / gc) - r0) / dr), f1 + 1, N))
            return _lochband_makro(gr, r_f[f1:f2 + 1], None, None,
                                   nur_knoten=True)

        while True:
            snaps = [list(_snap(j)) for j in range(len(cls))]
            vereinigen = None
            for j in range(len(cls) - 1):
                # Klingen die Lochharmonischen bis zur gemeinsamen Grenze
                # (logarithmische Mitte) nicht ab, teilen sich die Kreise
                # ein Band — sofern das Sektorgitter tragbar bleibt
                # (_MAKRO_KNOTEN); sonst bleibt die Trennung eine Näherung
                mid_jj = math.sqrt(cls[j]["hi"] * cls[j + 1]["lo"])
                gA, gB = _ggt(cls[j]["ids"]), _ggt(cls[j + 1]["ids"])
                q = min(gA * math.log(mid_jj / cls[j]["hi"]) if gA
                        else np.inf,
                        gB * math.log(cls[j + 1]["lo"] / mid_jj) if gB
                        else np.inf)
                if (q < self._RING_MARGIN
                        and _knoten(cls[j]["ids"] + cls[j + 1]["ids"],
                                    cls[j]["lo"], cls[j + 1]["hi"])
                        <= self._MAKRO_KNOTEN):
                    vereinigen = j
                    break
                if snaps[j + 1][0] > snaps[j][1]:
                    continue
                # getrennt: die Nachbarbänder teilen sich eine Randzelle d
                # (links endet das Band an Fläche d, rechts beginnt es an
                # d + 1), wenn die Lochspannen das zulassen
                kand = [d for d in range(snaps[j][0] + 1,
                                         snaps[j + 1][1] - 1)
                        if r_f[d] >= cls[j]["hi"] - 1e-12
                        and r_f[d + 1] <= cls[j + 1]["lo"] + 1e-12]
                if kand:
                    d = min(kand, key=lambda d: abs(r0 + (d + 0.5) * dr
                                                    - mid_jj))
                    snaps[j][1] = min(snaps[j][1], d)
                    snaps[j + 1][0] = max(snaps[j + 1][0], d + 1)
                    continue
                vereinigen = j
                break
            if vereinigen is None:
                break
            j = vereinigen
            cls[j]["ids"] += cls[j + 1]["ids"]
            cls[j]["lo"] = min(cls[j]["lo"], cls[j + 1]["lo"])
            cls[j]["hi"] = max(cls[j]["hi"], cls[j + 1]["hi"])
            del cls[j + 1]

        h = self.h_gap
        kap_cell = ((h + self._clr_relief) / h) ** 3
        r_c = r0 + (np.arange(N) + 0.5) * dr
        ring_open = self.ring_vent_w > 0.0
        G_tot = len(grp)
        bands = []
        try:
            for c, (f1, f2) in zip(cls, snaps):
                has_mid = any(grp[i]["mitte"] for i in c["ids"])
                cells = [k for k in range(f1, f2) if merged[k] < 0]
                k0 = cells[0]
                gruppen = [(1 if grp[i]["mitte"] else grp[i]["n"],
                            0.0 if grp[i]["mitte"] else grp[i]["R"],
                            grp[i]["r"], grp[i]["phase"]) for i in c["ids"]]
                knoten = []
                if has_mid:
                    innen = None
                elif f1 > 0:
                    innen = float(r_c[f1 - 1])
                    knoten.append(f1 - 1)
                else:
                    innen = None
                rand = False
                if f2 < N:
                    aussen = float(r_c[f2])
                    knoten.append(f2)
                elif ring_open:
                    aussen = float(r_f[N])
                    knoten.append(N + G_tot)          # Randknoten
                    rand = True
                else:
                    aussen = None
                knoten += [N + i for i in c["ids"]]
                kap = np.concatenate((
                    [kap_cell[f1 - 1] if f1 > 0 else kap_cell[k0]],
                    kap_cell[cells],
                    [kap_cell[f2] if f2 < N else kap_cell[N - 1]]))
                Y, _, keep = _lochband_makro(gruppen, r_f[k0:f2 + 1],
                                             innen, aussen, kappa=kap)
                # Zellen ohne Film (geschlossener Ringschlitz aus sich
                # überlappenden Löchern) hängen am Lochknoten der Gruppe
                # mit der größten Lochfläche dort
                for k in np.asarray(cells)[~keep]:
                    gi = max(c["ids"], key=lambda i: A_hole[i, k])
                    merged[k] = gi
                    A_hole[gi, k] += A_film[k]
                    A_film[k] = 0.0
                cells = list(np.asarray(cells)[keep])
                bands.append(dict(knoten=np.array(cells + knoten), Y=Y,
                                  cells=np.array(cells),
                                  w=A_film[cells], kappa=kap_cell[cells],
                                  faces=(f1, f2), rand=rand,
                                  ids=list(c["ids"])))
        except ParameterFehler:              # Gitter zu groß: melden
            raise
        except ValueError as exc:            # Band ganz ohne Film
            self._fld_band_note = str(exc)
            return
        self._fld_bands = bands
        self._fld_area_film = A_film
        self._fld_area_hole = A_hole
        self._fld_cell_merged = merged

    def _build_3d_geometry(self):
        """Einmalige Gitter-/Lochgeometrie für ``squeeze_model='3d'``.

        Das 3D-Modell löst das komplette Sandwich der durchbohrten
        Elektrode(n) als EIN gekoppeltes Feldproblem auf einem
        (r, phi)-Gitter. Bauformen der Doppelmembran-Architektur:

        * ``center_gap = 0`` (einteilig, Debenham-Typ, 2 Filme):

              p_front(r,phi), p_rear(r,phi)  — Reynolds-Filme beider Spalte
              w_front(r,phi), w_rear(r,phi)  — Membranen als FD-FELDER
                                               (Spannungsoperator, am Rand
                                               eingespannt; KEINE Moden-
                                               abschneidung)

          Jedes Durchgangsloch verbindet die beiden Filme direkt
          (Lochpaar-Leitwert über die volle Elektrodendicke).

        * ``center_gap > 0`` (zweiteilig, K67-Typ, 3 Filme): zusätzlich
          p_center(r,phi) als dritter Reynolds-Film im Zwischenspalt.
          Jede Elektrodenhälfte trägt ihr EIGENES Lochbild; die
          Durchgangslöcher verbinden Membranfilm <-> Zwischenspalt als
          Zweitor-Kette (bei Stufenbohrung: weite Senkung als
          Leitungsstück + Karal-Stufe + enger Kern). Die Hälften sind
          um ``half_rotation_deg`` gegeneinander VERDREHT (Standard:
          eine halbe Teilung 180°/n_th, wie an der realen K67, deren
          Bohrungen nicht zueinander zeigen) — ausgerichtete Löcher
          (0°) kurzschließen den Phasenschieber durch den Spalt,
          s. Gegenprobe 22.

        SINGLE/DUAL (Gegenprobe 23): EIN Membranfeld; je Backplate ein
        Film, dessen Durchgangslöcher als Zweitor-Ketten in einen
        SAMMELKNOTEN münden. Die Knoten-Abschlüsse sind die baugleichen
        Lumped-Ketten des 1D/2D-Pfads: hinten die rückwärtige Baugruppe
        (_rear_chain_mats: Spacer/Rückplatte, Gewebe, Laufzeitglied,
        Hohlraum, Einlasslöcher), vorn Strahlung + Gewebe vor der
        Membran (single: Frontknoten über der Membranfläche, Grenzfall
        Z -> 0 = direkter Quelldruck; dual: vor der vorderen Backplate).
        Die 3D-Ausgänge folgen der Ketten-Flussrichtung (Vorzeichen wie
        1D/2D, s. _solve_3d) — H ist über alle Modelle phasengleich.

        Gegenüber dem axialsymmetrischen 2D-Modell fällt damit die
        Homogenisierung der Löcher weg: Durchgangs- und Sacklöcher sitzen
        DISKRET an ihren (r, phi)-Positionen, die azimutale Zuströmung
        durch den Film, die dadurch teilentkoppelten Sacklöcher und die
        örtliche Verformung der Membran zwischen den Löchern werden
        aufgelöst — das bedämpft insbesondere die interne Helmholtz-
        Resonanz realistisch und ist die Referenz für die Homogenisierungs-
        grenze der 1D/2D-Modelle (Gegenprobe 48).
        MÜNDUNGEN (Gegenprobe 48): Fußabdruck = alle Zellen, deren Mitte
        in der Mündung liegt (exakter Abstand, Fenster nach Lochgröße),
        über G_s·(I − 11ᵀ/k) zur Äquipotentialfläche kurzgeschlossen —
        über dem Lochquerschnitt gibt es keinen Film. KONTURTREU
        (Shortley–Weller, Gegenprobe 51): die Filmflächen am Mündungsrand
        rechnen mit dem wahren Abstand zur Kreiskontur statt zur Mitte
        der Randzelle; damit konvergiert der Löser quadratisch statt
        linear-unregelmäßig (grobes Gitter ~0.1 dB statt ~1 dB neben dem
        Grenzwert). Mündungen kleiner als eine Zelle bleiben unkorrigiert.
        Da die realen Azimutwinkel der Bohrbilder nicht dokumentiert
        sind, gilt eine feste KONVENTION (s. _hole_positions): explizite
        Lochkreise gleichverteilt, Durchgangskreis m um 20°·m, Sack-
        lochkreis m um 15° + 20°·m verdreht; gleichverteilte Anteile
        beider Typen bilden EIN isotropes Raster, auf dem sie sich
        abwechseln. Die Gegenelektrode (zweite Backplate, K67-Rückhälfte)
        ist kreisweise um die halbe Durchgangsteilung verdreht, im K67-
        Modus mit vorgegebenem half_rotation_deg global um diesen Winkel.
        Membran-Elektrostatik: Feder-Erweichung als verteilte negative
        Steifigkeit, an der Grundmode kalibriert (C_A_eff); der Film der
        polarisierten Seite sieht das örtliche Spaltprofil h − w0·φ(r)
        wie im 2D-Modell. Strahlungsimpedanz und Gewebe vor den
        Membranaußenseiten tragen die Sammelknoten (seit Gegenprobe 27).
        RANDUMGEHUNG (Gegenprobe 52): der Membranring außerhalb der
        Backplate (a_bp < a_mem) liegt über dem Ringraum, spürt dessen
        Druck und speist dort ein — mit Randspalt über einen eigenen
        Ringknoten, sonst in die äußerste Filmzelle (bis Gegenprobe 51
        war er hinten unbelastet). Gegen einen unabhängigen axial-
        symmetrischen Löser auf 0.001 dB.
        HOCHTON (Gegenprobe 52): oberhalb der Membranresonanz liegt der
        3D-Löser über dem 2D-Modell — kein Fehler: die Membran weicht dem
        Filmdruck aus (das Einmodenbild kann das nicht); den Film am
        Lochkreis rechnet das 2D-Feld seit Gegenprobe 60 exakt (vorher
        überschätzte es ihn), der 3D-Löser trifft ihn auf 0.1–0.5 %
        (Gegenprobe 68).
        OFFENER PUNKT: an der gemessenen B&K 4134 (Gegenprobe 38) liegt
        der 3D-Löser bei 13…20 kHz 2.2…3.5 dB über der Messung, das 2D-
        Modell höchstens 0.6 dB — die reale Kapsel dämpft also stärker
        als der Reynolds-Film. Die Aktuatormessung erklärt es nicht: ihre
        Zusatzlast hebt die 4134 um höchstens 0.6 dB an (Gegenprobe 52 d).
        Das Gitter ist es auch nicht (grid_3d='fine' ändert höchstens
        0.2 dB).
        AUSGANG UND SPANNUNG (Gegenprobe 54): die Spannung entsteht aus dem
        Auslenkungsfeld über dasselbe Elektrodenintegral wie Θ der Kette
        (s. _output_weight_3d; 'weight'), und die Membranspannung ist bei
        vorgegebener Vorspannung die physikalische (s. _membrane_tension_3d)
        — vorher lag 3D an der B&K 4134 statisch 1.38 dB unter 2D.
        GITTER (Gegenprobe 50): _grid_3d_size — grob (Standard) oder fein
        (≥ 2 Zellen je kleinstem Mündungsradius); der Membranring außerhalb
        der Elektrode hat eine eigene Zellweite, damit die Einspannung auf
        jedem Gitter exakt liegt — seit Gegenprobe 62 an der wirksamen
        Membran, um die Randschicht √(D/T) vor a_mem; liegt sie im
        Elektrodengitter oder am Pfosten, als Schnittzelle.
        """
        Nr, Np_ = self._grid_3d_size()
        # MITTENTERMINIERUNG: beide Gitter beginnen am Pfostenrand r0.
        # Film und Membran teilen sich dr und den Startradius, weil die
        # ersten Nr Membranzellen mit den Filmzellen gekoppelt werden.
        # r0 = 0 liefert bitgleich den bisherigen Stand.
        r0 = self.r_post
        dr = (self.a_bp - r0) / Nr
        q0 = r0 / dr                      # Pfostenrand in Zellbreiten
        r_f = r0 + (np.arange(Nr) + 0.5) * dr
        # MEMBRANRING außerhalb der Elektrode (a_bp … a_mem) mit EIGENER
        # Zellbreite dr_o ≈ dr, damit die Einspannung GENAU bei a_mem
        # liegt. Bis Gegenprobe 50 lief das Elektrodengitter einfach
        # weiter, und die Einspannung rastete auf das nächste Vielfache
        # von dr ein (mit a_bp = a_mem sogar eine ganze Zelle zu weit):
        # die Membran war je nach Gitter zu groß oder zu klein, ihre
        # Nachgiebigkeit (∝ a⁴) sprang mit der Auflösung — bei der K67
        # zwischen 60 und 90 Radialzellen um 4 %. Ohne Überstand (a_bp
        # >= a_mem) endet die Membran am Elektrodenrand.
        # RANDSCHICHT (Gegenprobe 62): die Einspannungen liegen bei der
        # wirksamen Membran, um ℓ = √(D/T) nach innen (am Pfosten nach
        # außen) versetzt — dieselbe Membran wie in der Kette. Liegt die
        # äußere Einspannung über der Elektrode (a − ℓ <= a_bp), sitzt sie
        # im Filmgitter: die letzte freie Zelle bekommt den wahren Abstand
        # zur Einspannung (Shortley–Weller, mindestens eine Viertelzelle),
        # dahinter liegende Zellen werden festgehalten. Ebenso am Pfosten.
        # Ohne Randschicht (ℓ = 0) bitgleich der bisherige Stand.
        a_c = self._a_w
        rand = self._ell > 0.0
        a_out = max(a_c - self.a_bp, 0.0)
        n_out = (max(1, int(round(a_out / dr)))
                 if a_out > 1e-9 * self.a_mem else 0)
        dr_o = a_out / n_out if n_out else dr
        Nr_m = Nr + n_out
        drm = np.concatenate([np.full(Nr, dr), np.full(n_out, dr_o)])
        r_m = np.concatenate([r_f, self.a_bp + (np.arange(n_out) + 0.5)
                              * dr_o])
        # Freie Membranringe i_lo … i_hi; davor/dahinter festgehalten.
        # d_aus/d_ein: Abstand der Randzellmitte zur Einspannung, None =
        # bisherige Halbzelle (Ring außerhalb der Elektrode bzw. Pfosten
        # ohne Randschicht).
        i_lo, i_hi = 0, Nr_m - 1
        d_aus = d_ein = None
        if rand and n_out == 0:
            d_c = a_c - r_f
            i_hi = int(np.max(np.nonzero(d_c >= dr / self._SW_CAP)[0]))
            d_aus = float(d_c[i_hi])
        if rand and r0 > 0.0:
            d_c = r_f - self._r_iw
            i_lo = int(np.min(np.nonzero(d_c >= dr / self._SW_CAP)[0]))
            d_ein = float(d_c[i_lo])
        if i_hi <= i_lo:
            raise ParameterFehler("gitter_grob")
        dphi = 2.0 * np.pi / Np_
        A_f = r_f * dr * dphi                       # Zellfläche je Ring
        A_m = r_m * drm * dphi
        # BEWEGTE Membranfläche je Zelle (Randschicht, Gegenprobe 62): die
        # Randzelle an einer Einspannung im Gitter ist eine Schnittzelle,
        # sie reicht genau bis zur Einspannung (Masse, Antrieb, Erweichung,
        # Filmkopplung, Ausgang); festgehaltene Zellen bewegen nichts.
        # Ohne Randschicht bitgleich A_m bzw. A_f.
        A_mw = A_m.copy()
        if d_aus is not None:
            rL, h_, d_ = r_m[i_hi], drm[i_hi], d_aus
            A_mw[i_hi] = (rL * (h_ + d_) / 2.0 + (d_**2 - h_**2) / 6.0) * dphi
        if d_ein is not None:
            rF, h_, d_ = r_m[i_lo], drm[i_lo], d_ein
            A_mw[i_lo] = (rF * (h_ + d_) / 2.0 + (h_**2 - d_**2) / 6.0) * dphi
        A_mw[:i_lo] = 0.0
        A_mw[i_hi + 1:] = 0.0
        A_fw = A_mw[:Nr].copy()
        NF = Nr * Np_
        NM = Nr_m * Np_
        # Clearance-Ring auf DIESEM Gitter (fein: eigene Zellbreite)
        relief, stub_cell = self._clearance_on_grid(r_f, dr, r0)
        # Auflösung der kleinsten Mündung in Zellen je Radius (die gröbere
        # Richtung zählt, azimutal am äußersten Lochmittenkreis)
        mouth = self._grid_3d_mouths()
        # (nur ein Mittelloch, R = 0: die Zellen um die Achse sind azimutal
        # beliebig schmal, es zählt nur die radiale Richtung)
        cells_rm = (None if mouth is None
                    else min(mouth[0] / dr,
                             mouth[0] / (mouth[1] * dphi) if mouth[1] > 0.0
                             else np.inf))
        fine_capped = (self.grid_3d == "fine" and cells_rm is not None
                       and cells_rm < self._GRID_FINE_CELLS * (1.0 - 1e-9))
        if fine_capped:
            warnings.warn(
                f"grid_3d='fine': Obergrenze von {self._GRID_FINE_MAX} "
                f"Zellen je Feld erreicht — die kleinste Mündung "
                f"(r = {mouth[0] * 1e3:.2f} mm) ist nur mit "
                f"{cells_rm:.1f} statt {self._GRID_FINE_CELLS:.0f} Zellen "
                f"je Radius aufgelöst.", UserWarning, stacklevel=3)

        # Membrankonstanten: Flächendichte, Spannung (s. _membrane_tension_
        # 3d: aus f_res, wenn vorgegeben, sonst die physikalische). Mit
        # Mittenterminierung sind Eigenwert und Modenform die der
        # RINGmembran (s. _ring_modes).
        sigma = self.sigma_mem
        T_mem = self._membrane_tension_3d()
        # Feder-Erweichung ÖRTLICH aus dem exakten Arbeitspunkt (λ·∂p/∂w
        # über dem Spaltprofil, Gegenprobe 49). Bis dahin eine über die
        # Elektrode gleichförmige negative Steifigkeit, an der Grundmode
        # auf C_A_eff kalibriert — das Feld sah damit weder, dass die
        # Erweichung in der Mitte (engster Spalt) am größten ist, noch
        # die Porosität.
        kappa = self._st_softening_density(r_f)

        # Loch-Fußabdrücke: Zellen, deren Zentrum in der Mündung liegt
        # (EXAKTER kartesischer Abstand Zellmitte–Lochmitte). Bis
        # Gegenprobe 47 war das Suchfenster fest ±4 Zellen breit: sobald
        # die Mündung mehr als vier Zellen überdeckte — bei feinem Gitter
        # oder azimutal auf inneren Lochkreisen, wo die Zellen schmal
        # sind —, wurde sie abgeschnitten. Die Löcher waren dann kleiner
        # als eingegeben (12 × Ø1.4 mm auf 3 mm Radius: wirksam Ø0.8 mm),
        # und das Ergebnis wanderte mit der Gitterfeinheit statt zu
        # konvergieren (Gegenprobe 48).
        def _foot(radius, n, off_deg, r_hole):
            out = []
            i_lo = max(0, int(np.floor((radius - r_hole - r0) / dr)) - 1)
            i_hi = min(Nr - 1, int(np.floor((radius + r_hole - r0) / dr)) + 1)
            for k in range(max(n, 0)):
                ph0 = np.deg2rad(off_deg) + 2.0 * np.pi * k / max(n, 1)
                j0 = int(np.floor(ph0 / dphi))
                # die Zelle, die die Lochmitte enthält, gehört immer dazu
                # (Mündung kleiner als eine Zelle: dann ist sie es allein)
                i0 = int(np.clip((radius - r0) / dr, 0, Nr - 1))
                cells = [i0 * Np_ + j0 % Np_]
                for i in range(i_lo, i_hi + 1):
                    ri = r_f[i]
                    # Suchfenster aus dem EXAKTEN halben Öffnungswinkel der
                    # Mündung auf dem Ring r_i: cos Δ = (r_i² + R² − r²)/
                    # (2·r_i·R). Bis hier stand r/r_i — richtig nur für
                    # Löcher fern der Achse; ein Mittelloch (oder eins, das
                    # die Achse überdeckt) umfasst auf seinen äußeren
                    # Ringen den ganzen Umfang, und das Fenster schnitt es
                    # zum Keil zu (Filmwiderstand +6…55 % bei r/a =
                    # 0.06…0.28, B&K 4146; Gegenprobe 68).
                    den = 2.0 * ri * radius
                    c_half = ((ri**2 + radius**2 - r_hole**2) / den
                              if den > 0.0 else -1.0)
                    half = float(np.arccos(np.clip(c_half, -1.0, 1.0)))
                    dj = min(Np_ // 2, int(np.ceil(half / dphi)) + 1)
                    jj = np.arange(j0 - dj, j0 + dj + 1)
                    d2 = (ri**2 + radius**2 - 2.0 * ri * radius
                          * np.cos((jj + 0.5) * dphi - ph0))
                    sel = jj[d2 <= r_hole**2 * (1.0 + 1e-12)]
                    cells.extend((i * Np_ + sel % Np_).tolist())
                out.append(np.array(sorted(set(cells)), dtype=int))
            return out

        # Architektur-Layout des DOF-Vektors:
        #   [Filme n_films·NF][Membranfelder n_mem·NM][Sammelknoten]
        # dual_diaphragm: 2 Membranen, 2 Filme (einteilig) bzw. 3 (K67:
        #   Zwischenspalt), keine Knoten — Quellen wirken auf die Membranen.
        # single: 1 Membran, 1 Film; Knoten 0 = Frontvolumen (Strahlung +
        #   Gewebe vor der Membran), Knoten 1 = Sammelknoten hinter den
        #   Durchgangslöchern (Abschluss: _rear_chain_mats).
        # dual: 1 Membran zwischen 2 Filmen; Knoten 0 = Frontknoten hinter
        #   der vorderen Backplate (Gewebe + Strahlung -> p_front),
        #   Knoten 1 = Sammelknoten hinter der hinteren Backplate.
        arch = self.architecture
        if arch == "dual_diaphragm":
            n_films = 3 if self.h_center > 0.0 else 2
            # Zwei Sammelknoten VOR den Membranaußenseiten: sie tragen
            # Strahlungsimpedanz und Gewebe (bis Gegenprobe 26 fehlten sie
            # hier — Gewebe blieb im 3D-Modus wirkungslos, s. Gegenprobe 27)
            n_mem, n_nodes = 2, 2
        elif arch == "dual":
            n_films, n_mem, n_nodes = 2, 1, 2
        else:                                        # single
            n_films, n_mem, n_nodes = 1, 1, 2
        rot = self.half_rotation_deg
        # Membranseitige Mündung: bei Stufenbohrung die WEITE Senkung
        r_mouth = self.r_bh if self.stepped else self.r_th
        hp = self._hole_positions()

        mouth_geo = {}                   # id(Fußabdruck) -> (R, φ, r_m)

        def _feet(plist, r_hole, rear=False, turn=None):
            # Fußabdrücke an den Lochmitten. rear: Gegenelektrode, um den
            # kreisweisen Rückversatz (halbe Durchgangsteilung) verdreht —
            # oder, wenn turn gesetzt ist, global um turn Grad (K67 mit
            # vorgegebenem half_rotation_deg). Die Kreiskontur jeder
            # Mündung wird für die konturtreuen Randflächen gemerkt.
            out = []
            for rr, deg, ring_turn in plist:
                if rear:
                    deg = deg + (ring_turn if turn is None else turn)
                cells = _foot(rr, 1, deg, r_hole)[0]
                mouth_geo[id(cells)] = (rr, np.deg2rad(deg), r_hole)
                out.append(cells)
            return out

        k67_turn = None if self._half_rot_auto else rot

        th_cells = None
        th_f = th_r = th_cf = th_cr = None
        if arch == "dual_diaphragm" and n_films == 2:
            # Einteilige Platte: Durchgangsloch verbindet beide Filme an
            # DENSELBEN Zellen; die Rück-Sacklöcher liegen deckungsgleich
            # mit den vorderen (dasselbe Lochmuster je Seite, wie in der
            # Debenham-Zeichnung). Bis Gegenprobe 73 waren sie um eine
            # halbe Sacklochteilung versetzt (Konvention) — auf Kreisen,
            # die Durchgangs- und Sacklöcher teilen, saßen sie so
            # konzentrisch auf Durchgangslöchern (Debenham: 9 der 46).
            th_cells = _feet(hp["th"], self.r_th)
            bhr_cells = _feet(hp["bh"], self.r_bh)
        elif arch == "dual_diaphragm":
            # K67: je Hälfte ein eigenes Lochbild; die Rückhälfte ist
            # verdreht (automatisch kreisweise um die halbe Durchgangs-
            # teilung, sonst global um half_rotation_deg). Membranseitig
            # mündet (bei Stufenbohrung) die WEITE Senkung, zwischen-
            # spaltseitig der enge Kern.
            th_f = _feet(hp["th"], r_mouth)
            th_cf = _feet(hp["th"], self.r_th)
            th_r = _feet(hp["th"], r_mouth, rear=True, turn=k67_turn)
            th_cr = _feet(hp["th"], self.r_th, rear=True, turn=k67_turn)
            bhr_cells = _feet(hp["bh"], self.r_bh, rear=True, turn=k67_turn)
        elif arch == "dual":
            # zwei getrennte Platten: eigene Lochbilder, hinten um eine
            # halbe Teilung versetzt (keine direkte Kopplung der Filme,
            # der Versatz ist nur Konvention)
            th_f = _feet(hp["th"], r_mouth)
            th_r = _feet(hp["th"], r_mouth, rear=True)
            bhr_cells = _feet(hp["bh"], self.r_bh, rear=True)
        else:                                        # single
            th_f = _feet(hp["th"], r_mouth)
            bhr_cells = []
        bhf_cells = _feet(hp["bh"], self.r_bh)

        # Statische COO-Anteile: Membran-Spannungsoperator (eingespannter
        # Rand) + Feder-Erweichung (polarisierte Membran, Elektroden-
        # bereich) + Druckkopplungen. Alle übrigen Einträge sind
        # frequenzabhängig.
        rows = []
        cols = []
        vals = []

        def _lap(base_off, Tfac):
            # Radialer Flächenleitwert einer Fläche bei r: T·r·dphi/dr.
            # Ohne Mittenterminierung ist r0 = 0, die innerste Fläche hat
            # den Radius 0 und trägt nichts — genau die Achsenbedingung.
            # MIT Pfosten ist dieselbe Fläche eine EINGESPANNTE Wand: sie
            # liegt eine halbe Zelle vor der ersten Zellmitte, also mit
            # dem doppelten Leitwert auf der Diagonalen. Beide Fälle
            # fallen aus derselben Formel. Außerhalb der Elektrode haben
            # die Ringe die Breite dr_o: Fläche bei r_i + drm_i/2, Abstand
            # der Zellmitten r_{i+1} − r_i, Einspannung eine halbe
            # Randzelle hinter der letzten Mitte (= a_mem).
            # RANDSCHICHT (Gegenprobe 62): Ringe außerhalb i_lo … i_hi
            # liegen zwischen wirksamer und geometrischer Einspannung und
            # werden festgehalten (großer Diagonaleintrag, w ≈ 0); die
            # Randzellen bekommen den wahren Abstand d_aus/d_ein.
            G_fix = Tfac * 1e10 * dphi
            for i in range(Nr_m):
                if i < i_lo or i > i_hi:
                    for j in range(Np_):
                        k1_ = base_off + i * Np_ + j
                        rows.append(k1_)
                        cols.append(k1_)
                        vals.append(G_fix)
                    continue
                if i < i_hi:
                    G = (Tfac * (r_m[i] + 0.5 * drm[i]) * dphi
                         / (r_m[i + 1] - r_m[i]))
                    for j in range(Np_):
                        k1_ = base_off + i * Np_ + j
                        k2_ = base_off + (i + 1) * Np_ + j
                        rows.extend((k1_, k2_, k1_, k2_))
                        cols.extend((k2_, k1_, k1_, k2_))
                        vals.extend((-G, -G, G, G))
                else:
                    G = (Tfac * (r_m[i] + 0.5 * drm[i]) * dphi
                         / (0.5 * drm[i]) if d_aus is None
                         else Tfac * dphi / np.log(a_c / r_m[i]))
                    for j in range(Np_):                # geklemmter Rand
                        k1_ = base_off + i * Np_ + j
                        rows.append(k1_)
                        cols.append(k1_)
                        vals.append(G)
                if i == i_lo and q0 > 0.0:              # Pfostenrand
                    G = (Tfac * q0 * dphi * 2.0 if d_ein is None
                         else Tfac * dphi / np.log(r_m[i] / self._r_iw))
                    for j in range(Np_):
                        k1_ = base_off + i * Np_ + j
                        rows.append(k1_)
                        cols.append(k1_)
                        vals.append(G)
                Gp = Tfac * drm[i] / (r_m[i] * dphi)
                for j in range(Np_):
                    k1_ = base_off + i * Np_ + j
                    k2_ = base_off + i * Np_ + (j + 1) % Np_
                    rows.extend((k1_, k2_, k1_, k2_))
                    cols.extend((k2_, k1_, k1_, k2_))
                    vals.extend((-Gp, -Gp, Gp, Gp))

        off_wf = n_films * NF
        off_wr = n_films * NF + NM                   # nur n_mem = 2
        off_n = n_films * NF + n_mem * NM            # Sammelknoten
        # Folienverlust (Gegenprobe 61): hysteretisch auf der Spannung,
        # T·(1 + j·η_1) — derselbe Verlustfaktor wie in der 2D-Kette und
        # frequenzunabhängig, gehört also in den statischen Anteil
        T_c = T_mem * (1.0 + 1j * self.eta_membrane)
        _lap(off_wf, T_c)
        if n_mem == 2:
            _lap(off_wr, T_c)
        for i in range(Nr):        # Erweichung: polarisierte (Front-)Membran
            for j in range(Np_):
                k1_ = off_wf + i * Np_ + j
                rows.append(k1_)
                cols.append(k1_)
                vals.append(-kappa[i] * A_mw[i])
        # Druckkopplung Membranzeilen (omega-unabhängig)
        if arch == "dual_diaphragm":
            # Frontmembran: -p_film0; Rückmembran: +p_film1
            for i in range(Nr):
                for j in range(Np_):
                    rows.append(off_wf + i * Np_ + j)
                    cols.append(i * Np_ + j)
                    vals.append(-A_fw[i])
                    rows.append(off_wr + i * Np_ + j)
                    cols.append(NF + i * Np_ + j)
                    vals.append(+A_fw[i])
            # Außenseiten über die Sammelknoten (Strahlung + Gewebe) statt
            # direkt aus der Quelle — Vorzeichen wie beim bisherigen
            # Direktantrieb (rhs -A_m vorn / +A_m hinten). Grenzfall
            # Z_außen -> 0: p_knoten = p_außen reproduziert den
            # Direktantrieb exakt (Gegenprobe 27).
            for i in range(Nr_m):
                for j in range(Np_):
                    rows.append(off_wf + i * Np_ + j)
                    cols.append(off_n + 0)
                    vals.append(+A_mw[i])
                    rows.append(off_wr + i * Np_ + j)
                    cols.append(off_n + 1)
                    vals.append(-A_mw[i])
        elif arch == "dual":
            # Mittelmembran zwischen den Filmen, w positiv = nach VORN
            # (Film 0 liegt VOR der Membran und drückt sie nach hinten,
            # Film 1 dahinter nach vorn) — Vorzeichen gespiegelt zur
            # Frontmembran der Doppelmembran-Bauform, deren Film HINTER
            # ihr liegt. Kraft ~ (p_film0 − p_film1) in Rückrichtung.
            for i in range(Nr):
                for j in range(Np_):
                    rows.append(off_wf + i * Np_ + j)
                    cols.append(i * Np_ + j)
                    vals.append(+A_fw[i])
                    rows.append(off_wf + i * Np_ + j)
                    cols.append(NF + i * Np_ + j)
                    vals.append(-A_fw[i])
        else:                                        # single
            # Film hinter der Membran: -p_film0; Vorderseite sieht den
            # FRONTKNOTEN (Strahlung + Gewebe -> p_front): +p_node über die
            # GESAMTE Membranfläche (Grenzfall Z_front -> 0: p_node = p_front
            # reproduziert exakt den direkten Quelldruck).
            for i in range(Nr):
                for j in range(Np_):
                    rows.append(off_wf + i * Np_ + j)
                    cols.append(i * Np_ + j)
                    vals.append(-A_fw[i])
            for i in range(Nr_m):
                for j in range(Np_):
                    rows.append(off_wf + i * Np_ + j)
                    cols.append(off_n + 0)
                    vals.append(+A_mw[i])

        # ÄQUIPOTENTIALE MÜNDUNGEN (Gegenprobe 48). Über dem Lochquerschnitt
        # gibt es keinen Spaltfilm, sondern das offene Loch: der Druck ist
        # dort (bis auf den vernachlässigbaren Eigenwiderstand der Mündung)
        # EINHEITLICH. Bis Gegenprobe 47 blieben die Fußabdruck-Zellen
        # gewöhnliche Filmzellen mit gleichverteiltem Zufluss — die Luft
        # musste dann auch INNERHALB der Mündung lateral durch einen Film
        # strömen, der dort gar nicht existiert. Das ist der Unterschied
        # zwischen einer Scheibe mit gleichverteilter Quelle und einer
        # Äquipotentialscheibe, in Škvor-Einheiten +1/8 auf B (bei q = 0.04
        # rund +28 % Zellwiderstand). Hier wird jede Mündung über
        # G_s·(I − 11ᵀ/k) kurzgeschlossen: das zieht alle k Zellen auf
        # ihren gemeinsamen Mittelwert, ohne Nettofluss einzuspeisen.
        # G_s liegt 10⁴-fach über dem größten Flächenleitwert des Gitters
        # (statisch — der dynamische Filmleitwert ist betragsmäßig
        # kleiner), der Restwiderstand 2/G_s ist also vernachlässigbar.
        #
        # KONTURTREUE MÜNDUNGEN (Shortley–Weller, Gegenprobe 51). Eine
        # Zelle gehört zur Mündung, wenn ihre Mitte darin liegt — die
        # Mündung ist damit eine Treppe, deren wirksamer Rand um einen
        # Bruchteil der Zellweite neben der Kreiskontur liegt. Der Fehler
        # fiel nur linear und unregelmäßig mit dem Gitter (Gegenprobe 50).
        # Korrektur: auf jeder Filmfläche zwischen einer Mündungszelle
        # und einer Filmzelle strömt die Luft nicht über den vollen
        # Mittenabstand Δ durch Film, sondern nur über das Stück ℓ
        # außerhalb der Kontur (Schnittpunkt radial auf dem Strahl,
        # azimutal auf dem Bogen); die Mündungszelle liegt auf dem
        # Mündungsdruck. Der Flächenleitwert wird mit Δ/ℓ skaliert
        # (zwei Mündungen beiderseits einer Fläche: ℓ = Steg dazwischen).
        # Ohne Kontur in der Fläche bleibt der Faktor exakt 1.
        film_mouths = [[] for _ in range(n_films)]

        def _reg(cells_list, film):
            for cells in (cells_list or []):
                film_mouths[film].append((cells,) + mouth_geo[id(cells)])

        if th_cells is not None:
            _reg(th_cells, 0)
            _reg(th_cells, 1)
        else:
            _reg(th_f, 0)
            if arch != "single":
                _reg(th_r, 1)
            if n_films == 3:
                _reg(th_cf, 2)
                _reg(th_cr, 2)
        _reg(bhf_cells, 0)
        if arch != "single":
            _reg(bhr_cells, 1)

        def _sw_factors(mouths):
            # b_*: Mündungsanteil des Mittenabstands, von der Zelle der
            # jeweiligen Seite aus gemessen (radial: Fläche i|i+1,
            # azimutal: Fläche j|j+1)
            b_rlo = np.zeros((Nr - 1, Np_))
            b_rhi = np.zeros((Nr - 1, Np_))
            b_alo = np.zeros((Nr, Np_))
            b_ahi = np.zeros((Nr, Np_))
            owner = np.full(NF, -1)
            for m, mo in enumerate(mouths):
                owner[mo[0]] = m
            for m, (cells, R, ph, rm) in enumerate(mouths):
                i = cells // Np_
                j = cells % Np_
                ri = r_f[i]
                a = (j + 0.5) * dphi - ph
                ins = ri**2 + R**2 - 2.0 * ri * R * np.cos(a) < rm**2
                i, j, ri, a = i[ins], j[ins], ri[ins], a[ins]
                if i.size == 0:
                    continue             # Mündung kleiner als eine Zelle
                sq = np.sqrt(np.maximum(rm**2 - (R * np.sin(a))**2, 0.0))
                # radial nach außen / innen
                o = i + 1 < Nr
                o &= owner[np.minimum(i + 1, Nr - 1) * Np_ + j] != m
                np.maximum.at(b_rlo, (i[o], j[o]), np.clip(
                    R * np.cos(a[o]) + sq[o] - ri[o], 0.0, dr))
                o = i >= 1
                o &= owner[np.maximum(i - 1, 0) * Np_ + j] != m
                np.maximum.at(b_rhi, (i[o] - 1, j[o]), np.clip(
                    ri[o] - (R * np.cos(a[o]) - sq[o]), 0.0, dr))
                # azimutal: halber Öffnungswinkel der Kontur auf r_i
                den = 2.0 * ri * R
                ca = np.where(den > 0.0, (ri**2 + R**2 - rm**2)
                              / np.where(den > 0.0, den, 1.0), -1.0)
                half = np.arccos(np.clip(ca, -1.0, 1.0))
                jn = (j + 1) % Np_
                o = owner[i * Np_ + jn] != m
                t = np.mod(half - a, 2.0 * np.pi)
                np.maximum.at(b_alo, (i[o], j[o]),
                              np.clip(t[o], 0.0, dphi) * ri[o])
                jp = (j - 1) % Np_
                o = owner[i * Np_ + jp] != m
                t = np.mod(a + half, 2.0 * np.pi)
                np.maximum.at(b_ahi, (i[o], jp[o]),
                              np.clip(t[o], 0.0, dphi) * ri[o])
            cap = self._SW_CAP
            f_r = dr / np.maximum(dr - b_rlo - b_rhi, dr / cap)
            da = (r_f * dphi)[:, None]
            f_a = da / np.maximum(da - b_alo - b_ahi, da / cap)
            return f_r, f_a

        def _mund_gewichte(mouths):
            # Spalt-Mündung auf den FILMFLÄCHEN einer Mündung (Gegenprobe
            # 70, membranloser Zwischenspalt): jede Fläche zwischen
            # Mündungs- und Filmzelle bekommt die Zusatzlänge Δ der Mündung
            # in Serie, gewichtet mit W/(2π·r) — W ist die Summe der
            # Flächenbreiten um die Mündung (Treppe), so dass die Flächen
            # zusammen genau z_ff = Δ/(2π·r·K) tragen. Rückgabe: Gewichte
            # der radialen (i|i+1) und azimutalen (j|j+1) Flächen.
            owner = np.full(NF, -1)
            for m, mo in enumerate(mouths):
                owner[mo[0]] = m
            own = owner.reshape(Nr, Np_)
            paare = ((own[:-1, :], own[1:, :],
                      (r_f[:-1] + 0.5 * dr)[:, None] * dphi
                      * np.ones((1, Np_))),
                     (own, np.roll(own, -1, axis=1),
                      np.full((Nr, Np_), dr)))
            W = np.zeros(len(mouths))
            for o1, o2, w in paare:
                for oo in (o1, o2):
                    sel = (o1 != o2) & (oo >= 0)
                    np.add.at(W, oo[sel], w[sel])
            rm = np.array([mo[3] for mo in mouths])
            fak = np.where(W > 0.0, W / (2.0 * np.pi * rm), 0.0)
            out = []
            for o1, o2, _w in paare:
                gw = np.zeros(o1.shape)
                for oo in (o1, o2):
                    sel = (o1 != o2) & (oo >= 0)
                    gw[sel] += fak[oo[sel]]
                out.append(gw)
            return tuple(out)

        mund_c = _mund_gewichte(film_mouths[2]) if n_films == 3 else None

        if self._SHORTLEY_WELLER:
            sw = [_sw_factors(film_mouths[fi]) for fi in range(n_films)]
        else:
            sw = [(np.ones((Nr - 1, Np_)), np.ones((Nr, Np_)))
                  for _ in range(n_films)]
        sw_max = max(max(float(fr_.max(initial=1.0)),
                         float(fa_.max(initial=1.0))) for fr_, fa_ in sw)

        h_ref = max(self.h_gap, self.h_gap_front) + float(np.max(relief))
        if n_films == 3:
            h_ref = max(h_ref, self.h_center)
        # (mit dem größten Konturfaktor: der Kurzschluss bleibt 10⁴-fach
        # über jedem Flächenleitwert)
        g_geo = max((q0 + Nr) * dphi, 1.0 / ((q0 + 0.5) * dphi)) * sw_max
        G_s = self._EQUI_SHORT * g_geo * h_ref ** 3 / (12.0 * MU_AIR)
        eq_r, eq_c, eq_v = [], [], []
        kond = bool(self._MUENDUNG_KONDENSIERT)

        def _short(cells_list, film):
            for cells in (cells_list or []):
                if kond:
                    continue
                k = cells.size
                if k < 2:
                    continue
                aa = film * NF + cells
                rr_ = np.repeat(aa, k)
                cc_ = np.tile(aa, k)
                vv_ = np.full(k * k, -G_s / k, dtype=complex)
                vv_[rr_ == cc_] += G_s
                eq_r.append(rr_)
                eq_c.append(cc_)
                eq_v.append(vv_)

        if th_cells is not None:                 # einteilig: beide Filme
            _short(th_cells, 0)
            _short(th_cells, 1)
        else:
            _short(th_f, 0)
            if arch != "single":
                _short(th_r, 1)
            if n_films == 3:
                _short(th_cf, 2)
                _short(th_cr, 2)
        _short(bhf_cells, 0)
        if arch != "single":
            _short(bhr_cells, 1)

        # EINE UNBEKANNTE JE MÜNDUNG (Gegenprobe 81): dof ordnet jeder Zelle
        # (Film-, Membranzellen, Knoten) ihre Unbekannte zu; die Zellen
        # einer Mündung teilen sich eine, Mündungen mit gemeinsamen Zellen
        # (überlappende Löcher) ebenso — wie bisher der Kurzschluss. Das
        # System wird zu Pᵀ·S·P mit x = P·y (Zellwert = Wert seiner
        # Unbekannten). Hinten Platz für die zwei Ringraumknoten.
        dof = None
        if kond:
            from scipy.sparse import coo_matrix
            from scipy.sparse.csgraph import connected_components
            n_ges = off_n + n_nodes + 2
            von, nach = [], []
            for fi, mouths in enumerate(film_mouths):
                for mo in mouths:
                    aa = fi * NF + mo[0]
                    von.append(np.full(aa.size, aa[0]))
                    nach.append(aa)
            von = np.concatenate(von) if von else np.zeros(0, dtype=int)
            nach = np.concatenate(nach) if nach else np.zeros(0, dtype=int)
            _, marke = connected_components(
                coo_matrix((np.ones(von.size), (von, nach)),
                           shape=(n_ges, n_ges)), directed=False)
            # aufsteigend nach der ersten Zelle: Filme, Membranen, Knoten
            # bleiben in ihrer Reihenfolge
            _, erste, zu = np.unique(marke, return_index=True,
                                     return_inverse=True)
            rang = np.empty(erste.size, dtype=int)
            rang[np.argsort(erste)] = np.arange(erste.size)
            dof = rang[zu]

        self._g3d = dict(
            dof=dof, Np=Np_, Nr=Nr, Nr_m=Nr_m, dr=dr, drm=drm, dphi=dphi,
            r_f=r_f, r_m=r_m, A_f=A_f, A_m=A_m, A_fw=A_fw, A_mw=A_mw,
            i_frei=(i_lo, i_hi), a_c=a_c, NF=NF, NM=NM, q0=q0,
            arch=arch, n_films=n_films, n_mem=n_mem, n_nodes=n_nodes,
            sigma=sigma, T_mem=T_mem, eta_mem=self.eta_membrane,
            kappa=kappa,
            th_cells=th_cells, bhf_cells=bhf_cells, bhr_cells=bhr_cells,
            th_f=th_f, th_cf=th_cf, th_r=th_r, th_cr=th_cr, G_s=G_s,
            relief=relief, stub_cell=stub_cell, cells_rm=cells_rm,
            fine_capped=fine_capped, sw=sw, mund_c=mund_c,
            static=(np.concatenate([np.array(rows, dtype=int)] + eq_r),
                    np.concatenate([np.array(cols, dtype=int)] + eq_c),
                    np.concatenate([np.array(vals, dtype=complex)]
                                   + eq_v)),
        )

    def _solve_3d_state(self):
        """Alles, was die 3D-Lösung außer Geometrie und Frequenz bestimmt
        und sich nach dem Bau einer Kapsel noch ändern kann (Gegenprobe
        56): die Schalter und Methoden der Klasse samt Basisklassen
        (Gegenproben tauschen z. B. die Strahlungsimpedanz aus oder
        schalten Vergleichsmodelle), auf der Instanz ersetzte Methoden und
        die Stoffwerte der Luft. Die übrigen Parameter der Kapsel liegen
        mit dem Bau fest — nachträglich geändert würden auch ihre
        abgeleiteten Größen (_derive_parameters) nicht nachgeführt."""
        einfach = (bool, int, float, complex, str, type(None),
                   types.FunctionType, staticmethod, classmethod, property)
        teile = [(klass.__qualname__, k, v)
                 for klass in type(self).__mro__ if klass is not object
                 for k, v in vars(klass).items()
                 if not k.startswith("__") and isinstance(v, einfach)]
        teile += [("Instanz", k, v) for k, v in vars(self).items()
                  if callable(v)]
        teile.append(("Luft", RHO0, C_AIR, MU_AIR, P_ATM, GAMMA, PRANDTL))
        return tuple(teile)

    def _solve_3d_cache(self):
        """Lösungsspeicher der 3D-Feldlösung {ω: Ausgaben} (Gegenprobe 56).

        Er hängt an der Geometrie (_g3d): ein neu gebautes Gitter bringt
        einen leeren Speicher mit. Ändert sich der Zustand aus
        _solve_3d_state, wird er verworfen. Gespeichert sind je Frequenz
        nur die Ausgaben für alle Gewichte, die Reziprozitäts-Diagnose
        und die Verluste für das Eigenrauschen, nicht die Feldvektoren
        (die wären bei 150 Frequenzen über 100 MB)."""
        if not self._REUSE_3D:
            return None
        zustand = self._solve_3d_state()
        eintrag = self._g3d.get("_loesungen")
        if eintrag is None or eintrag[0] != zustand:
            eintrag = (zustand, {})
            self._g3d["_loesungen"] = eintrag
        return eintrag[1]

    def loesungen_3d(self):
        """Der Lösungsspeicher der 3D-Feldlösung als Kopie {ω: Ausgaben}
        (Gegenprobe 75): je gelöster Kreisfrequenz die Ausgaben aller
        Gewichte, die Reziprozitäts-Diagnose und die Knotengrößen, ~1 kB.
        Leer ohne 3D-Modell oder ohne Wiederverwendung."""
        if self.squeeze_model != "3d":
            return {}
        speicher = self._solve_3d_cache()
        return dict(speicher) if speicher else {}

    def loesungen_3d_einsetzen(self, loesungen):
        """Gespeicherte 3D-Lösungen {ω: Ausgaben} in den Lösungsspeicher
        übernehmen (Gegenprobe 75) — etwa aus Arbeiterprozessen
        (_arbeiter_loese_3d) oder aus der gespeicherten Voreinstellung der
        App. Gültig NUR für eine Kapsel mit denselben Bauparametern und
        demselben Modellstand; das prüft der Aufrufer (die App über den
        Fingerabdruck von Modellquelle und Baufunktionen). Schon gelöste
        Frequenzen bleiben unberührt. Rückgabe: Zahl der neuen Einträge."""
        if self.squeeze_model != "3d":
            return 0
        speicher = self._solve_3d_cache()
        if speicher is None:
            return 0
        neu = 0
        for om, e in loesungen.items():
            om = float(om)
            if om in speicher:
                continue
            speicher[om] = {
                k: (None if v is None else tuple(complex(x) for x in v))
                for k, v in e.items()}
            neu += 1
        return neu

    def _interpolation_3d_speicher(self):
        """Interpolierte 3D-Ausgaben {ω: Ausgaben} zum aktuellen Zustand
        (Gegenprobe 82), None ohne. GETRENNT vom Lösungsspeicher, damit
        ein interpolierter Wert nie als gerechneter weitergereicht wird
        (loesungen_3d, gespeicherte Voreinstellung, andere Sitzungen)."""
        eintrag = self._g3d.get("_interpolation")
        if eintrag is None or eintrag[0] != self._solve_3d_state():
            return None
        return eintrag[1]

    def interpolation_3d_verwerfen(self):
        """Interpolierte 3D-Ausgaben löschen; danach rechnet _solve_3d
        jede noch nicht gerechnete Frequenz selbst."""
        if self.squeeze_model == "3d":
            self._g3d.pop("_interpolation", None)

    def interpolation_3d(self, f_hz, rechnen=None, fortschritt=None):
        """3D-Ausgaben auf dem Frequenzplan ``f_hz`` [Hz] aus wenigen
        gerechneten Frequenzen (Gegenprobe 82).

        Die Ausgaben des Feldlösers sind glatte Funktionen der Frequenz
        mit wenigen Resonanzen. Eine gemeinsame rationale Funktion in jω
        (mengenwertiges AAA, s. _aaa_anpassen) beschreibt sie alle.
        Welche Frequenzen gerechnet werden, entscheidet sich unterwegs:

        1. Start mit _INTERPOL_START logarithmisch verteilten Frequenzen;
           schon gerechnete des Plans zählen mit.
        2. Jede Runde rechnet vier neue: zwei, wo sich zwei Anpassungen
           verschiedenen Grades am meisten unterscheiden, zwei in den
           größten Lücken. An ihnen ist der Fehler der VORHERIGEN
           Anpassung GEMESSEN, nicht geschätzt.
        3. Fertig ist die Interpolation erst, wenn gemessener Fehler und
           Schätzung in _INTERPOL_RUNDEN Runden nacheinander unter
           _INTERPOL_TOL liegen. Der Schätzer allein spart rund ein
           Drittel, hält die Grenze aber nicht immer ein: an 63
           ausgedünnten Plänen von sieben Kapseln lag die wahre
           Abweichung bis zum 3,7-Fachen darüber, mit den Kontroll-
           frequenzen immer darunter (höchstens 0,55-fach).

        Gelingt das nicht, wird jede Frequenz des Plans gerechnet.
        Interpoliert wird nur zwischen Planfrequenzen, nie über sie
        hinaus, und an gerechneten gilt der gerechnete Wert.

        ``rechnen(liste)`` rechnet die Frequenzen [Hz] in diese Kapsel
        (die App: in Arbeiterprozessen); ohne Angabe _solve_3d.
        ``fortschritt(gerechnet, abweichung)`` nach jeder Runde.
        Rückgabe {'plan', 'gerechnet', 'interpoliert': Zahl der
        Frequenzen; 'fehler': größte gemessene Abweichung an den
        Kontrollfrequenzen der letzten Runden, relativ (None ohne
        Interpolation); 'kontrollen': ihre Zahl; 'erreicht': bool;
        'versucht': bool — mindestens eine Runde gerechnet}."""
        self.interpolation_3d_verwerfen()
        f = np.unique(np.asarray(f_hz, dtype=float))
        om = 2.0 * np.pi * f
        n = f.size
        if rechnen is None:
            def rechnen(liste):
                self._solve_3d(2.0 * np.pi * np.asarray(liste, dtype=float))

        def _hole(idx):
            """Fehlende Frequenzen rechnen; False, wenn eine ausbleibt."""
            fehlt = [i for i in idx if float(om[i]) not in loes]
            if fehlt:
                rechnen([float(f[i]) for i in fehlt])
                loes.update(self.loesungen_3d())
            return all(float(om[i]) in loes for i in idx)

        gemessen, gemessen_v, gemessen_f, gemessen_a = [], [], [], []

        def _bericht(fehler=None, kontrollen=0, erreicht=False):
            da = sum(1 for o in om if float(o) in loes)
            return {"plan": n, "gerechnet": da, "interpoliert": n - da,
                    "fehler": fehler, "kontrollen": kontrollen,
                    "erreicht": erreicht, "versucht": bool(gemessen)}

        loes = self.loesungen_3d()
        fehlend = [i for i in range(n) if float(om[i]) not in loes]
        if (n < self._INTERPOL_MIN or not fehlend or not self._REUSE_3D
                or f[0] <= 0.0):
            _hole(fehlend)
            return _bericht()
        lf = np.log(f)
        z = 1j * om
        sperre = max(2, n // 60)
        ziele = np.linspace(lf[0], lf[-1], self._INTERPOL_START)
        neu = sorted({int(np.argmin(np.abs(lf - x))) for x in ziele})
        # 1 kHz, der Bezug der Kennwerte, wird immer gerechnet: der größte
        # Wert der Auslenkung gilt nur an gerechneten Frequenzen
        # (Gegenprobe 89)
        bezug = np.flatnonzero(f == 1000.0)
        if bezug.size and int(bezug[0]) not in neu:
            q = int(np.argmin(np.abs(lf[neu[1:-1]] - lf[bezug[0]]))) + 1
            neu[q] = int(bezug[0])
            neu.sort()
        if not _hole(neu):
            return _bericht()
        while True:
            idx = [i for i in range(n) if float(om[i]) in loes]
            if len(idx) >= self._INTERPOL_MAX or len(idx) >= n - 4:
                _hole(range(n))
                return _bericht()
            X = np.array([_ausgaben_3d(loes[float(om[i])]) for i in idx])
            spalten = _spalten_3d(X)
            if spalten is None:             # Nullstelle auf der jω-Achse
                _hole(range(n))
                return _bericht()
            R, schaetz = _aaa_zwei_grade(z, idx, X[:, spalten])
            letzte = gemessen[-self._INTERPOL_RUNDEN:]
            # eine Runde zählt nur, wenn auch der Schätzer zustimmt
            gut = (len(gemessen) >= self._INTERPOL_RUNDEN
                   and max(max(e, u) for e, u, _ in letzte)
                   < self._INTERPOL_TOL)
            # Verluste für das Eigenrauschen (Gegenprobe 86): eigene
            # Anpassung mit eigener Grenze, damit die der Übertragung
            # und ihre Frequenzen bleiben, wie sie sind
            R_v, schaetz_v = self._verluste_anpassen(z, idx, loes, om,
                                                     X[:, spalten])
            gut_v = R_v is None or (
                len(gemessen_v) >= self._INTERPOL_RUNDEN
                and max([schaetz_v.max()]
                        + gemessen_v[-self._INTERPOL_RUNDEN:])
                < self._INTERPOL_TOL_VERLUST)
            # ebenso die Antworten auf die Druckformen (Gegenprobe 88)
            R_f, schaetz_f = self._formen_anpassen(z, idx, loes, om,
                                                   X[:, spalten], R)
            gut_f = R_f is None or (
                len(gemessen_f) >= self._INTERPOL_RUNDEN
                and max([schaetz_f.max()]
                        + gemessen_f[-self._INTERPOL_RUNDEN:])
                < self._INTERPOL_TOL)
            # und das Flächenmittel der Auslenkung (Gegenprobe 89)
            R_a, schaetz_a = self._auslenkung_anpassen(z, idx, loes, om,
                                                       X[:, spalten])
            gut_a = R_a is None or (
                len(gemessen_a) >= self._INTERPOL_RUNDEN
                and max([schaetz_a.max()]
                        + gemessen_a[-self._INTERPOL_RUNDEN:])
                < self._INTERPOL_TOL)
            if gut and schaetz.max() < self._INTERPOL_TOL:
                if gut_v and gut_f and gut_a:
                    break
                schaetz = (schaetz_v if not gut_v else
                           schaetz_f if not gut_f else schaetz_a)
            wahl = []
            s_ = schaetz.copy()
            for _ in range(2):              # wo die Anpassung unsicher ist
                q = int(np.argmax(s_))
                if s_[q] <= 0.0:
                    break
                wahl.append(q)
                s_[max(0, q - sperre):q + sperre + 1] = 0.0
            besetzt = sorted(set(idx) | set(wahl))
            while len(wahl) < 4:            # Mitte der größten Lücke
                l_ = np.array([lf[b] - lf[a] if b > a + 1 else 0.0
                               for a, b in zip(besetzt[:-1], besetzt[1:])])
                q = int(np.argmax(l_))
                if l_[q] <= 0.0:
                    break
                a, b = besetzt[q], besetzt[q + 1]
                m = a + 1 + int(np.argmin(np.abs(
                    lf[a + 1:b] - 0.5 * (lf[a] + lf[b]))))
                wahl.append(m)
                besetzt = sorted(besetzt + [m])
            unsicher = float(schaetz.max())
            if not _hole(wahl):
                return _bericht()
            wahr = np.array([_ausgaben_3d(loes[float(om[i])])
                             for i in wahl])[:, spalten]
            fehler = float(np.max(np.abs(R[wahl] - wahr) / np.abs(wahr)))
            fehler = fehler if np.isfinite(fehler) else np.inf
            gemessen.append((fehler, unsicher, len(wahl)))
            if R_v is not None:
                wahr_v = np.array([_verluste_3d(loes[float(om[i])])
                                   for i in wahl])
                fehler_v = float(np.max(np.abs(R_v[wahl] - wahr_v)
                                        / np.sum(wahr_v, axis=1)[:, None]))
                gemessen_v.append(fehler_v if np.isfinite(fehler_v)
                                  else np.inf)
            if R_f is not None:
                wahr_f = np.array([_formen_3d(loes[float(om[i])])
                                   for i in wahl])
                fehler_f = float(np.max(np.abs(R_f[wahl] - wahr_f)
                                        / np.abs(wahr[:, :1]),
                                        initial=0.0))   # auch ohne Formen
                gemessen_f.append(fehler_f if np.isfinite(fehler_f)
                                  else np.inf)
            if R_a is not None:
                wahr_a = np.array([np.ravel(_auslenkung_3d(
                    loes[float(om[i])])[0]) for i in wahl])
                fehler_a = float(np.max(
                    np.abs(R_a[wahl] - wahr_a) / np.abs(wahr_a[:, :1])))
                gemessen_a.append(fehler_a if np.isfinite(fehler_a)
                                  else np.inf)
            if fortschritt is not None:
                fortschritt(len(idx) + len(wahl), max(fehler, unsicher))
        voll = np.zeros((n, X.shape[1]), dtype=complex)
        voll[:, spalten] = R
        # doppelte Spalten (Ein-Membran-Bauformen: B = X) von ihrem Original
        for q, von in _doppelte_3d(X):
            voll[:, q] = voll[:, von]
        muster = loes[float(om[idx[0]])]
        self._g3d["_interpolation"] = (self._solve_3d_state(), {
            float(om[i]): dict(
                _eintrag_3d(voll[i], muster),
                verlust=None if R_v is None else tuple(
                    complex(v) for v in R_v[i]),
                formen=None if R_f is None else tuple(
                    complex(v) for v in R_f[i]),
                mittel=None if R_a is None else tuple(
                    complex(v) for v in R_a[i]),
                groesster=(complex(np.nan),)
                * len(muster.get("groesster") or ()))
            for i in range(n) if float(om[i]) not in loes})
        return _bericht(max(e for e, _, _ in letzte),
                        sum(k for _, _, k in letzte), True)

    def _verluste_anpassen(self, z, idx, loes, om, X):
        """Verluste (vorn, Folie, hinten) auf dem ganzen Plan aus den
        gerechneten Stellen ``idx`` (Gegenprobe 86): (Werte (n, 3),
        Fehlerschätzung je Stelle), (None, None) ohne gespeicherte
        Verluste. Auch der Verlust ist auf der Frequenzachse eine glatte
        Funktion von ω, mit denselben Resonanzen; deshalb gehen die
        Übertragungen X mit in die Anpassung ein. Bezug des Fehlers ist
        der Gesamtverlust: ein Pfad, der nichts beiträgt, braucht keine
        eigene Genauigkeit."""
        V = [_verluste_3d(loes[float(om[i])]) for i in idx]
        if any(v is None for v in V):
            return None, None
        V = np.array(V)
        sp = _spalten_3d(V)
        if sp is None:
            return None, None
        aus = np.zeros((z.size, 3))
        if not sp:
            return aus, np.zeros(z.size)
        R, K = (np.real(q) for q in _aaa_mit_leitspalten(z, idx, X,
                                                         V[:, sp]))
        gesamt = np.sum(R, axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            e = np.max(np.abs(R - K), axis=1) / np.abs(gesamt)
        e = np.where(np.isfinite(e) & (gesamt > 0.0), e, np.inf)
        e[idx] = 0.0
        for q, k in enumerate(sp):
            aus[:, k] = R[:, q]
        return aus, e

    def _formen_anpassen(self, z, idx, loes, om, X, R_x):
        """Antworten auf die Druckformen φ_1, φ_2, … (Gegenprobe 88) auf dem
        ganzen Plan, wie _verluste_anpassen; (None, None) ohne sie. Bezug
        des Fehlers ist die Antwort X_f auf gleichförmigen Druck (erste
        Spalte von ``X`` und ihrer Anpassung ``R_x``): die hohen Formen
        tragen wenig bei und gehen durch null. Gibt es keine Druckformen
        (zwei Backplates), ist auch das Ergebnis leer, Form (n, 0), und
        ohne Fehler; mit None löste _solve_3d jede Frequenz neu."""
        V = [_formen_3d(loes[float(om[i])]) for i in idx]
        if any(v is None for v in V):
            return None, None
        V = np.array(V)
        if V.shape[1] == 0:
            return np.zeros((z.size, 0), dtype=complex), np.zeros(z.size)
        R, K = _aaa_mit_leitspalten(z, idx, X, V)
        with np.errstate(divide="ignore", invalid="ignore"):
            e = np.max(np.abs(R - K), axis=1) / np.abs(R_x[:, 0])
        e = np.where(np.isfinite(e), e, np.inf)
        e[idx] = 0.0
        return R, e

    def _auslenkung_anpassen(self, z, idx, loes, om, X):
        """Flächenmittel der Membranauslenkung je Lösungsspalte
        (Gegenprobe 89) auf dem ganzen Plan, wie _verluste_anpassen; (None,
        None) ohne sie. Bezug des Fehlers ist das Mittel der Frontmembran
        bei gleichförmigem Druck vorn (erste Spalte).

        Angepasst werden die Spalten, nicht ihre Summe für den Schall von
        vorn: die enthielte Beugung und Laufzeit um den Körper und brauchte
        bis zur doppelten Zahl an Frequenzen.

        Der GRÖSSTE Wert auf der Membran wird nicht interpoliert: über etwa
        10 kHz hat er schmale örtliche Eigenschwingungen, die Ausgang und
        Mittel kaum zeigen. Zwischen den Stützstellen lag eine
        Interpolation dort um 100 % und mehr daneben, auch aus dem ganzen
        Feld, und die Kontrollfrequenzen verrieten es nicht. An
        interpolierten Frequenzen bleibt er deshalb offen (NaN)."""
        W = [_auslenkung_3d(loes[float(om[i])]) for i in idx]
        if any(v is None for v in W):
            return None, None
        W = np.array([v[0].ravel() for v in W])
        sp = np.flatnonzero(np.any(W != 0.0, axis=0))
        aus = np.zeros((z.size, W.shape[1]), dtype=complex)
        R, K = _aaa_mit_leitspalten(z, idx, X, W[:, sp])
        aus[:, sp] = R
        with np.errstate(divide="ignore", invalid="ignore"):
            e = np.max(np.abs(R - K), axis=1) / np.abs(R[:, 0])
        e = np.where(np.isfinite(e), e, np.inf)
        e[idx] = 0.0
        return aus, e

    def _triplets_3d_vorab(self):
        """(Unbekannte, Triplets) des 3D-Systems je Frequenz, gezählt aus
        dem Gitter vor dem ersten Aufbau (Gegenprobe 80): die statischen
        Einträge, Film, Membran, Lochstubs und die Lochzweitore (je Loch
        vier Einträge, mit dem alten Kurzschluss ein voller Block). Eine
        obere Schranke: im Druckfeld fällt die Zeile des Frontknotens
        weg, das zählt hier nicht."""
        g = self._g3d
        nf, NF = g["n_films"], g["NF"]
        # + die Ringraumknoten des Randspalts (höchstens zwei)
        N = nf * NF + g["n_mem"] * g["NM"] + g["n_nodes"] + 2
        NM, Np_, n_mem = g["NM"], g["Np"], g["n_mem"]
        # je Film radiale und azimutale Flächen (je vier) und Speicherung,
        # je Membranseite Quelle im Film und Stub-Ring, dazu der Membran-
        # ring über dem Ringraum
        n_seiten = n_mem if g["arch"] == "dual_diaphragm" else nf
        t = (len(g["static"][0]) + nf * (9 * NF - 4 * Np_)
             + n_seiten * NF + n_mem * NM + g["n_nodes"])
        if NM > NF and self._ANNULUS_COUPLED:
            t += 2 * n_seiten * (NM - NF)
        if g["stub_cell"] is not None:
            t += n_seiten * Np_
        if g["arch"] != "dual":                 # Membranfluss am Knoten
            t += n_mem * NM
        for k in (("bhf_cells",) if g["arch"] == "single"
                  else ("bhf_cells", "bhr_cells")):
            t += sum(c.size for c in g[k] or [])
        kond = g["dof"] is not None             # eine Unbekannte je Mündung
        if kond:
            N = int(g["dof"][-1]) + 1
        if g["th_cells"] is not None:           # einteilig: Film 0 ↔ 1
            t += sum(4 * c.size for c in g["th_cells"])
        elif g["th_cf"] is not None:            # K67: Film 0/1 ↔ 2
            t += sum(4 if kond else (a.size + b.size) ** 2
                     for a, b in (*zip(g["th_f"], g["th_cf"]),
                                  *zip(g["th_r"], g["th_cr"])))
        else:                                   # Loch ↔ Sammelknoten
            for cells in (g["th_f"] or []) + (g["th_r"] or []):
                t += 4 if kond else (cells.size + 1) ** 2
        return N, float(t)

    def _speicher_loesung_3d(self, n, t, n_s, n_lu):
        """Spitzenspeicher einer 3D-Frequenz über dem Stand nach dem Bau
        [Byte] aus Unbekannten ``n``, Triplets ``t``, Einträgen von S
        ``n_s`` und von L+U ``n_lu`` (Gegenproben 80/81): der größere von
        Aufbau und Zerlegung."""
        zerlegung = (self._SPEICHER_S * t + self._SPEICHER_UM * n_s
                     + self._SPEICHER_LU * n_lu + self._SPEICHER_UNB * n
                     + self._SPEICHER_FEST)
        return float(max(self._SPEICHER_AUFBAU * t, zerlegung))

    def speicher_3d(self):
        """Arbeitsspeicher des 3D-Modells (Gegenprobe 80), None ohne 3D.

        Rückgabe {'kapsel': Byte der 3D-Geometrie (Gitter, Fußabdrücke,
        statische Einträge) — so viel hält jeder Prozess, der die Kapsel
        baut; 'loesung': (untere, obere) Schätzung des zusätzlichen
        Spitzenspeichers EINER Frequenz [Byte]; 'gezaehlt': ob die
        Einträge aus einer schon gerechneten Zerlegung stammen}.

        Den Spitzenspeicher bestimmt die LU-Zerlegung. Nach der ersten
        Frequenz sind ihre Einträge gezählt (_lu_3d_groesse) und die
        Bilanz trifft die gemessene Spitze auf wenige Prozent (untere =
        obere Schätzung). Davor stehen die Triplets aus dem Gitter fest,
        die Auffüllung der Zerlegung nur über das Füllgesetz
        (_FUELL_K): die Spanne ist dann rund einen Faktor 2 breit."""
        if self.squeeze_model != "3d":
            return None

        def _nbytes(x):
            if isinstance(x, np.ndarray):
                return x.nbytes
            if isinstance(x, (list, tuple)):
                return sum(_nbytes(v) for v in x)
            if isinstance(x, dict):
                return sum(_nbytes(v) for v in x.values())
            return 0

        kapsel = float(_nbytes(self._g3d))
        groesse = getattr(self, "_lu_3d_groesse", None)
        t = getattr(self, "_roh_3d", None)
        if groesse is not None and t is not None:
            n, n_s, n_lu = groesse
            m = self._speicher_loesung_3d(n, t, n_s, n_lu)
            return {"kapsel": kapsel, "loesung": (m, m), "gezaehlt": True}
        N, t = self._triplets_3d_vorab()
        lo, hi = (self._speicher_loesung_3d(
            N, t, t, k * np.sqrt(t * N) * np.log2(N)) for k in self._FUELL_K)
        return {"kapsel": kapsel, "loesung": (lo, hi), "gezaehlt": False}

    def _ordnung_3d(self, S):
        """Füllungsarme Ordnung p der Unbekannten von S (S[p][:, p] wird
        zerlegt), einmal je Muster gerechnet (Gegenprobe 81).

        Das Muster des 3D-Systems hängt nicht von der Frequenz ab; bis
        Gegenprobe 80 ordnete SuperLU es trotzdem bei jeder neu. Mit
        pymetis ist es die geschachtelte Zerlegung von METIS (an der
        Voreinstellung fein ~1,3 s je Kapsel, danach rund die halbe
        Rechenzeit je Frequenz), sonst die bisherige Ordnung MMD auf
        A+Aᵀ. SciPy gibt sie nur zusammen mit einer Zerlegung heraus;
        eine unvollständige, die außer der Diagonale alles verwirft,
        liefert dieselbe Ordnung in einem Bruchteil der Zeit.
        ``_ordnung_art`` nennt das benutzte Verfahren, ``_ordnung_zeit``
        seine Dauer [s]."""
        alt = getattr(self, "_ordnung_3d_merk", None)
        if (alt is not None and alt[0] == self._LU_ORDNUNG
                and np.array_equal(alt[1], S.indptr)
                and np.array_equal(alt[2], S.indices)):
            return alt[3]
        t0 = _time.perf_counter()
        n = S.shape[0]
        spalte = np.repeat(np.arange(n), np.diff(S.indptr))
        p, art = None, "mmd"
        if self._LU_ORDNUNG == "auto" and n > 1000:
            try:
                import pymetis
                from scipy.sparse import csr_matrix
                neben = S.indices != spalte
                A = csr_matrix((np.ones(int(neben.sum()), dtype=np.int8),
                                (S.indices[neben], spalte[neben])),
                               shape=S.shape)
                A = (A + A.T).tocsr()
                A.sort_indices()
                p = np.asarray(pymetis.nested_dissection(
                    pymetis.CSRAdjacency(A.indptr, A.indices))[0], dtype=int)
                art = "metis"
                if not np.array_equal(np.sort(p), np.arange(n)):
                    p, art = None, "mmd"
            except Exception:        # Paket fehlt oder scheitert: SciPy
                p, art = None, "mmd"
        if p is None:
            from scipy.sparse import csc_matrix
            from scipy.sparse.linalg import spilu
            M = csc_matrix((np.where(S.indices == spalte, 1.0, 1e-12),
                            S.indices, S.indptr), shape=S.shape)
            p = np.argsort(spilu(
                M, drop_tol=0.5, fill_factor=1.0,
                permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                options=dict(SymmetricMode=True)).perm_c)
        self._ordnung_3d_merk = (self._LU_ORDNUNG, S.indptr.copy(),
                                 S.indices.copy(), p)
        self._ordnung_art = art
        self._ordnung_zeit = _time.perf_counter() - t0
        return p

    def _strahlung_koppeln_3d(self, last, x, om, phi_m, A_w, off_w, n_poly,
                              enden, fluss_vorn=None):
        """Strahlungslast des BEM-Körpers in die 3D-Lösung (Gegenprobe 87).

        ``last``: Strahlungsmatrix Z (_strahlungsmatrix). Der Druck auf der
        Membran ist Σ a_i·φ_i mit a = Z·q, q_i = ∫φ_i·v dS der auswärts
        gerichteten Schnelle. Der Anteil a_0 durch q_0 derselben Membran
        steckt schon als Knotenimpedanz im System; den Rest trägt eine
        Korrektur kleinen Rangs: ``x`` enthält in den Spalten 0/1 die
        Antwort auf gleichförmigen Außendruck vorn/hinten (die Quellen)
        und ab Spalte 3 die auf φ_1, φ_2, … je Membran. Mit den Flüssen Q
        dieser Antworten gilt a = Z'·(q + Q·a), ein System mit höchstens
        2·M Unbekannten statt einer dichten Kopplung aller Membranzellen.

        ``enden``: je Seite (vorn, hinten) (Knoten, A, B) der Kette vom
        Knoten zum Außenfeld, p_K = A·p + B·q; hinten None ohne offenes
        Ende. ``fluss_vorn(y)``: Fluss aus der Frontplatte (zwei
        Backplates) statt der Membran.

        Rückgabe: (x mit Last für die Spalten 0…2, was die Verlustbilanz
        des Systems an der Ausgangskraft nicht enthält (vorn, 0, hinten),
        Flüsse q je Anschluss für die Spalten 0…2, alle Spalten mit Last
        auf den Membranzellen (Gegenprobe 89))."""
        zwei = self.architecture == "dual_diaphragm"
        M, NM = phi_m.shape[0], phi_m.shape[1]
        # Anschlüsse (Zeile in Z, Spalte in x): Druckverlauf mit Amplitude 1
        ansch = [(0, 0)] + [(m, 2 + m) for m in range(1, n_poly + 1)]
        if zwei:
            ansch += [(M, 1)] + [(M + m, 2 + n_poly + m)
                                 for m in range(1, n_poly + 1)]
        elif enden[1] is not None:
            ansch += [(M, 1)]
        zeile, spalte = np.array(ansch).T
        Z = last[np.ix_(zeile, zeile)]
        for i, z in enumerate(zeile):        # Eigenlast der Knoten
            if z == 0 or (zwei and z == M):
                Z[i, i] = 0.0
        q = []
        for z in zeile:
            if not zwei and z == M:          # Rückeinlass
                k, A, B = enden[1]
                q.append((x[k] - A * (np.arange(x.shape[1]) == 1)) / B)
            elif fluss_vorn is not None:
                q.append(np.array([fluss_vorn(x[:, j])
                                   for j in range(x.shape[1])]))
            else:                            # w zählt nach vorn positiv
                h, m = divmod(z, M)
                w = x[off_w + h * NM:off_w + (h + 1) * NM]
                q.append((-1.0 if h else 1.0) * 1j * om
                         * ((A_w * phi_m[m]) @ w))
        q = np.array(q)
        K = np.eye(zeile.size) - Z @ q[:, spalte]
        a = np.linalg.solve(K, Z @ q[:, :3])
        y = x[:, :3] + x[:, spalte] @ a
        w = x[off_w:off_w + (2 if zwei else 1) * NM]
        w = w + w[:, spalte] @ np.linalg.solve(K, Z @ q)
        q = q[:, :3] + q[:, spalte] @ a
        P = np.real(np.conj(q[:, 2]) * (Z.real @ q[:, 2]))
        vorn = zeile < M
        P = np.array([np.sum(P[vorn]), 0.0, np.sum(P[~vorn])])
        # Die Verlustbilanz nimmt außen p = 0 an; mit Außendruck p an der
        # Kette ist ihr Verlust Re(p_K*·q_K) − Re(p*·q)
        for i, (z, ende) in enumerate(((0, enden[0]), (M, enden[1]))):
            if ende is not None:
                k, A, B = ende
                p, p_k = a[zeile == z, 2][0], y[k, 2]
                P[2 * i] += (abs(p) ** 2 * (A / B).real
                             - 2.0 * (np.conj(p_k) * p).real * (1.0 / B).real)
        return y, P, q, w

    def _schall_vorn_3d(self, omega, n_poly, einzeln=False):
        """Gewichte der 3D-Lösungsspalten für Freifeldschall von 1 Pa bei
        0°, Form (Nω, Spalten): Außendruck vorn und hinten, dann die
        ``n_poly`` Druckformen φ_1, φ_2, … je Membran — dieselben Drücke
        wie in :meth:`_antwort_3d`, hier als Verteilung statt als
        Ersatzdruck, weil die Auslenkung das ganze Feld braucht
        (Gegenprobe 89).

        ``einzeln``: aus einer eigenen Randlösung je Frequenz statt aus der
        Interpolation der Beugung (Gegenprobe 84). So hängt eine 3D-Lösung
        nicht davon ab, was vorher gerechnet wurde. Sie liegt im
        Randspeicher unter (ω, "vorn"), nicht unter (ω, 0°): dort fände sie
        der Frequenzgang und wiche an diesen Frequenzen von dem aus der
        Interpolation ab."""
        omega, th = np.atleast_1d(np.asarray(omega, dtype=float)), np.zeros(1)
        zwei = self.architecture == "dual_diaphragm"
        aus = np.zeros((omega.size, 2 + n_poly * (2 if zwei else 1)),
                       dtype=complex)
        if not (self._SCHALLVERTEILUNG_3D and self._front_rad_on()
                and self._strahlung_bem()):
            aus[:, :2] = np.array([p[:, 0] for p in
                                   self._source_pressures(omega, th)]).T
            return aus
        if einzeln:
            geo, rand = self._bem_bereit()
            w = self._bem_formgewichte(geo)[0]
            A = np.empty((w.shape[0], omega.size), dtype=complex)
            for i, o in enumerate(map(float, omega)):
                if (o, "vorn") not in rand and (o, 0.0) not in rand:
                    self._bem_loesen(geo, rand, o, th, name="vorn")
                    self._bem_solves = getattr(self, "_bem_solves", 0) + 1
                u = rand[(o, "vorn" if (o, "vorn") in rand else 0.0)]
                A[:, i] = np.conj(w @ u[:w.shape[1]])
        else:
            A = self._bem_druckformen(omega, th)[:, :, 0]
        M = self._STRAHLUNG_POLYNOME
        aus[:, 0] = A[0]
        if A.shape[0] > M:              # Rückmembran oder offener Einlass
            aus[:, 1] = A[M]
        aus[:, 2:2 + n_poly] = A[1:1 + n_poly].T
        if zwei:
            aus[:, 2 + n_poly:] = A[M + 1:M + 1 + n_poly].T
        return aus

    def _verlustbilanz_3d(self, S, x, om):
        """Verlustleistung des 3D-Felds (doppelter Zeitmittelwert) je
        Kraftquadrat [m³/(Pa·s)], wenn eine Kraft mit der Verteilung des
        Ausgangsgewichts W(r) die Frontmembran treibt: (vorn, Folie der
        Frontmembran, hinten). Grundlage des Eigenrauschens in 3D
        (Gegenprobe 86).

        Fluktuations-Dissipations-Theorem: die Ausgangsgröße
        V = ∫W·w dS schwankt thermisch mit

            S_VV(ω) = −(4·k_B·T/ω)·Im χ = 4·k_B·T·D/ω²,  D = −ω·Im χ,

        χ = V/F die Nachgiebigkeit für genau diese Kraft. D ist die
        Summe aller örtlichen Verluste. Sie wird hier aus dem Feld selbst
        gebildet, nicht aus Im χ: im Tiefton ist χ fast reell und die
        kleine Differenz ginge in der Rundung verloren. Aus dem System S
        (Druckzeilen: Flussbilanz, Membranzeilen: Kraftbilanz):

            Luft:   Re(p^H·S_pp·p)      Folie: ω·Im(w^H·S_ww·w)

        Die Kopplungen Druck–Membran leisten zusammen nichts. Die drei
        Anteile sind dieselben Pfade wie in der Kette
        (_membrane_port_impedance): vorn Strahlung und Frontgewebe, bei
        zwei Backplates auch der vordere Film samt Löchern; hinten alles
        hinter der Frontmembran samt passiver Rückmembran."""
        g = self._g3d
        NF, NM = g["NF"], g["NM"]
        off_w = g["n_films"] * NF
        off_n = off_w + g["n_mem"] * NM
        art = np.full(x.size, 2)
        art[off_w:off_w + NM] = 1
        art[off_w + NM:off_n] = 3
        art[off_n] = 0
        if g["arch"] == "dual":
            art[:NF] = 0
            if self.ring_vent_w > 0.0:      # vorderer Ringraum
                art[off_n + g["n_nodes"]] = 0
        if g["dof"] is not None:            # je Unbekannte eine Zelle
            y = np.empty(S.shape[0], dtype=complex)
            art_k = np.empty(S.shape[0], dtype=int)
            d = g["dof"][:x.size]
            y[d], art_k[d] = x, art
            x, art = y, art_k

        def _form(q):
            v = np.where(art == q, x, 0.0)
            return complex(np.vdot(v, S @ v))
        hinten = _form(2).real
        if g["n_mem"] == 2:
            hinten += om * _form(3).imag
        return _form(0).real, om * _form(1).imag, hinten

    def _lu_solve_3d(self, S, rhs):
        """Löst das 3D-System S·x = rhs (Gegenprobe 57).

        Das System ist strukturell symmetrisch (Film-, Membran- und
        Knotenkopplungen wirken wechselseitig). SuperLU zerlegt es
        deshalb mit symmetrischer Ordnung (_ordnung_3d, einmal je
        Kapsel) und Diagonal-Pivots. Die übliche pivotisierende Zerlegung (COLAMD mit
        Zeilentausch nach Betrag) tauschte Zeilen und zerstörte damit die
        füllungsarme Ordnung: an der Doppel-Backplate 101 statt 8,6 Mio.
        Einträge in L+U und 137 statt 1,4 s je Frequenz.

        Diagonal-Pivots sind nur so stabil wie die Diagonale. Deshalb
        wird jede Lösung am komponentenweisen Rückwärtsfehler (Oettli–
        Prager) max|S·x − b| / (|S|·|x| + |b|) geprüft. Liegt er über
        _LU_BERR_MAX oder scheitert die Zerlegung (Null auf der
        Diagonale), wird pivotisierend neu gerechnet (_lu_3d_fallback
        zählt das). Gemessen lag die symmetrische Zerlegung an allen
        Bauformen bei 10⁻¹⁵…10⁻¹⁴, die pivotisierende bei 10⁻¹²…10⁻¹⁰.
        ``_lu_3d_info`` hält Art, Rückwärtsfehler und Einträge der letzten
        Zerlegung fest — die Einträge, die SuperLU für L und U speichert
        (``SuperLU.nnz``). Bis Gegenprobe 80 wurden sie über ``lu.L`` und
        ``lu.U`` gezählt; das legt beide Faktoren als Kopie an und hob den
        Spitzenspeicher je Frequenz um die Hälfte (an `opti` fein +2 GB).
        ``_lu_3d_groesse`` hält (Unbekannte, Einträge von S, Einträge von
        L+U) für die Speicherbilanz (speicher_3d).
        """
        from scipy.sparse.linalg import splu
        self._lu_3d_count = getattr(self, "_lu_3d_count", 0) + 1

        def _berr(x):
            r = np.abs(S @ x - rhs)
            den = abs(S) @ np.abs(x) + np.abs(rhs)
            with np.errstate(invalid="ignore", divide="ignore"):
                q = np.where(den > 0.0, r / den,
                             np.where(r > 0.0, np.inf, 0.0))
            return float(np.max(q))

        if self._LU_SYMMETRIC:
            try:
                p = self._ordnung_3d(S)
                S_um = S[p][:, p].tocsc()
                _speicher_zurueckgeben()
                lu = splu(S_um, permc_spec="NATURAL",
                          diag_pivot_thresh=0.0,
                          options=dict(SymmetricMode=True))
                del S_um
                x = np.empty(rhs.shape, dtype=complex)
                x[p] = lu.solve(rhs[p])
                berr = _berr(x)
                if np.all(np.isfinite(x)) and berr <= self._LU_BERR_MAX:
                    self._lu_3d_info = ("symmetrisch", berr, int(lu.nnz))
                    self._lu_3d_groesse = (S.shape[0], S.nnz, int(lu.nnz))
                    return x
            except RuntimeError:             # Null auf der Diagonale
                pass
            # die verworfene Zerlegung vor der neuen freigeben (sonst lägen
            # beide gleichzeitig im Speicher)
            lu = None
            self._lu_3d_fallback = getattr(self, "_lu_3d_fallback", 0) + 1
        lu = splu(S)
        x = lu.solve(rhs)
        self._lu_3d_info = ("pivotisiert", _berr(x), int(lu.nnz))
        self._lu_3d_groesse = (S.shape[0], S.nnz, int(lu.nnz))
        return x

    def _solve_3d(self, omega, want_rear=False, weight="output",
                  want_node=False, want_loss=False, want_forms=False,
                  want_disp=False):
        """3D-Sandwich-Lösung: Ausgangs-Volumenverschiebung je Einheits-
        Außendruck, U_front = X_f·p_front + X_r·p_rear.

        ``weight``: 'output' (Standard) gibt die Θ-konsistente Volumen-
        verschiebung aus, die mit dem Wandlerkoeffizienten der Kette die
        Spannung ergibt (s. _output_weight_3d, Gegenprobe 54); 'volume'
        die reine Volumenverschiebung über der Elektrode (für Validierungen
        gegen geschlossene Formen und Reziprozität); 'membrane' die der
        GANZEN Membran (auch außerhalb der Elektrode) — die Größe, die die
        Kette als V = e/Θ führt und gegen die akustische Impedanzen wie
        p/(jωV) zu bilden sind (Gegenprobe 68).

        Rückgabe: (X_f, X_r) je Frequenz [m³/Pa]; mit ``want_rear``
        zusätzlich die Rückmembran-Antworten (B_f, B_r) für
        Reziprozitätsprüfungen; mit ``want_node`` (nur single/dual)
        stattdessen (X_f, X_r, P_n, Q_n): Frontknotendruck und Fluss von
        der Quelle ins Netzwerk bei p_front = 1 (s. pressure_response); mit
        ``want_loss`` nur die Verluste (nf, 3) für das Eigenrauschen
        (s. _verlustbilanz_3d); mit ``want_forms`` (X_f, X_r, X_m): dazu die
        Antworten (nf, n) auf die Druckformen φ_1, φ_2, … der Front- und
        dann der Rückmembran (s. _antwort_3d); mit ``want_disp`` nur die
        Auslenkung: Flächenmittel (nf, Membranen, Spalten) und größter
        Betrag (nf, Membranen), s. _auslenkung_3d, membrane_displacement. Je Frequenz wird das
        dünn besetzte Gesamtsystem (einteilig: 2 Filme + 2 Membranfelder, ~24k
        Unbekannte; K67-Modus mit Zwischenspalt: 3 Filme, ~30k; fein
        ein Mehrfaches) einmal LU-faktorisiert — das 3D-Modell ist damit
        DEUTLICH langsamer als 1D/2D (grob ~0,1–1 s, fein bis ~3 s je
        Frequenz). Für lange Frequenzpläne füllt interpolation_3d den
        Lösungsspeicher mit wenigen gerechneten Frequenzen (Gegenprobe
        82); die Werte liegen getrennt von den gerechneten.

        WIEDERVERWENDUNG (Gegenprobe 56): eine schon gelöste Frequenz wird
        nicht erneut faktorisiert, sondern aus dem Lösungsspeicher
        (_solve_3d_cache) bedient — bitgleich, für alle Gewichte und mit
        denselben Rückmembran-Antworten. ``_lu_3d_count`` zählt die
        tatsächlichen Faktorisierungen; wie zerlegt wird, s. _lu_solve_3d
        (Gegenprobe 57).
        """
        from scipy.sparse import coo_matrix
        g = self._g3d
        Np_, Nr, Nr_m = g["Np"], g["Nr"], g["Nr_m"]
        NF, NM = g["NF"], g["NM"]
        dr, dphi = g["dr"], g["dphi"]
        r_f, A_f = g["r_f"], g["A_f"]
        # bewegte Flächen (Schnittzellen an den Einspannungen, Gegenprobe 62)
        A_fw, A_mw = g["A_fw"], g["A_mw"]
        omega = np.atleast_1d(np.asarray(omega, dtype=float))
        Xf = np.empty(omega.size, dtype=complex)
        Xr = np.empty_like(Xf)
        Bf = np.empty_like(Xf)
        Br = np.empty_like(Xf)
        Pn = np.full_like(Xf, np.nan)
        Qn = np.full_like(Xf, np.nan)
        verlust = np.zeros((omega.size, 3))
        formen, auslenkung = [], []

        def _film_props(h_loc, om):
            a_v = 0.5 * h_loc * np.sqrt(1j * om * RHO0 / MU_AIR)
            K = h_loc / (1j * om * RHO0) * (1.0 - np.tanh(a_v) / a_v)
            a_t = a_v * np.sqrt(PRANDTL)
            n_poly = GAMMA / (1.0 + (GAMMA - 1.0) * np.tanh(a_t) / a_t)
            return K, h_loc / (n_poly * P_ATM)

        idx_all = np.arange(NF)
        i_of = idx_all // Np_
        srows, scols, svals = g["static"]
        dof = g["dof"]
        arch = g["arch"]
        n_films, n_mem, n_nodes = g["n_films"], g["n_mem"], g["n_nodes"]
        off_w = n_films * NF
        off_n = off_w + n_mem * NM
        # RINGRAUM (Gegenprobe 52): mit Randspalt je Filmseite ein eigener
        # Knoten p_ring zwischen Filmrand und Schlitzleitung (nur single/
        # dual; die Doppelmembran hat keinen Randspalt)
        ring_sides = []
        if self.ring_vent_w > 0.0 and arch != "dual_diaphragm":
            ring_sides = ([(0, off_n + 1)] if arch == "single"
                          else [(0, off_n + 0), (1, off_n + 1)])
        off_ring = off_n + n_nodes
        ring_of = {s_: off_ring + k_ for k_, (s_, _) in enumerate(ring_sides)}
        N_tot = off_ring + len(ring_sides)
        # Ausgangs- (Elektrodenbereich) und Anregungs-Gewichte (Vollfläche).
        # Vorzeichen: die interne w-Konvention (positiv = von der Elektrode
        # weg) ist der 1D/2D-Flussrichtung (q_mem front -> rück) entgegen-
        # gesetzt; das Minus richtet die 3D-Ausgänge an der Kettenkonvention
        # aus, sodass H über alle Modelle phasengleich ist (Beträge und das
        # Verhältnis D_r = −X_f/X_r sind davon unberührt).
        if weight not in ("output", "volume", "membrane"):
            raise ValueError("weight muss 'output', 'volume' oder "
                             "'membrane' sein.")
        # alle Gewichte je Lösung, damit der Speicher jede spätere
        # Anfrage bedienen kann; 'membrane' läuft über alle Membranzellen
        w_vol = -np.repeat(A_fw, Np_)
        rhs_w = np.repeat(A_mw, Np_)
        w_outs = {"volume": w_vol,
                  "output": (-np.repeat(A_fw * self._output_weight_3d(r_f),
                                        Np_)
                             if self._OUTPUT_EXACT_3D else w_vol),
                  "membrane": -rhs_w}
        speicher = self._solve_3d_cache()
        interpoliert = self._interpolation_3d_speicher()
        # Strahlungslast des BEM-Körpers (Gegenprobe 87), sonst der Kolben
        last_an = self._front_rad_on() and self._strahlung_bem()
        phi_m = (np.repeat(self._strahlung_polynome(g["r_m"], self.a_mem),
                           Np_, axis=1) if last_an else None)

        def _two_port_stamp(rows, cols, vals, ca, offa, cb, offb,
                            Y11, Y12, Y22):
            """Reziprokes Zweitor zwischen zwei Zellgruppen (Port-Druck =
            Gruppenmittel, Fluss gleichverteilt): äußere Produkte der
            Fußabdrücke. Mit einer Unbekannten je Mündung genügt je
            Gruppe EINE Zelle (Pᵀ·S·P fasst den Block ohnehin zusammen)."""
            if dof is not None:
                ca, cb = ca[:1], cb[:1]
            na, nb = ca.size, cb.size
            aa = offa + ca
            bb = offb + cb
            rows.append(np.repeat(aa, na))
            cols.append(np.tile(aa, na))
            vals.append(np.full(na * na, Y11 / (na * na), dtype=complex))
            rows.append(np.repeat(bb, nb))
            cols.append(np.tile(bb, nb))
            vals.append(np.full(nb * nb, Y22 / (nb * nb), dtype=complex))
            rows.append(np.repeat(aa, nb))
            cols.append(np.tile(bb, na))
            vals.append(np.full(na * nb, Y12 / (na * nb), dtype=complex))
            rows.append(np.repeat(bb, na))
            cols.append(np.tile(aa, nb))
            vals.append(np.full(na * nb, Y12 / (na * nb), dtype=complex))

        # Filmliste: (Filmindex, Spalthöhe, Membran-Offset|None, Vorzeichen
        # der Membranquelle im Filmring). dual_diaphragm: Film 0/1 gehören
        # zu Front-/Rückmembran, Film 2 (K67) ist der membranlose
        # Zwischenspalt. single/dual: alle Filme koppeln an DIE Membran
        # (off_w) — bei 'dual' mit entgegengesetztem Vorzeichen beidseits.
        # ÖRTLICHES Spaltprofil der polarisierten Seite, wie im 2D-Feld
        # (s. _gap_field_2port): h(r) = h − w0·φ(r) statt des Flächen-
        # mittels h_gap_front. Der Filmleitwert geht mit h³ — das Mittel
        # des Spalts ist nicht das Mittel des Leitwerts, und die Strömung
        # zu einem Lochkreis muss gerade durch die engste Stelle (Mitte).
        # Bis Gegenprobe 47 rechnete der 3D-Löser mit dem Flächenmittel
        # und war damit nahe am Pull-in systematisch zu wenig bedämpft
        # (Gegenprobe 48). Bei 'dual' ist w0 = 0 -> h_gap wie bisher.
        h_pol = self._polarized_gap_profile(r_f)
        if arch == "dual_diaphragm":
            sides = [(0, h_pol, off_w, +1.0),
                     (1, self.h_gap, off_w + NM, -1.0)]
            if n_films == 3:
                sides.append((2, self.h_center, None, 0.0))
        elif arch == "dual":
            # w positiv = nach vorn: komprimiert den VORDEREN Film (−jw
            # analog zur Rückmembran der K67-Bauform), dehnt den hinteren
            sides = [(0, h_pol, off_w, -1.0),
                     (1, h_pol, off_w, +1.0)]
        else:                                        # single
            sides = [(0, h_pol, off_w, +1.0)]

        for fidx, om in enumerate(omega):
            treffer = (speicher.get(float(om)) if speicher is not None
                       else None)
            if treffer is None and interpoliert is not None:
                treffer = interpoliert.get(float(om))
            if (want_loss and treffer is not None
                    and _verluste_3d(treffer) is None):
                treffer = None              # Eintrag ohne Verluste
            if (want_forms and treffer is not None
                    and _formen_3d(treffer) is None):
                treffer = None              # Eintrag ohne Druckformen
            if (want_disp and treffer is not None
                    and _auslenkung_3d(treffer) is None):
                treffer = None              # Eintrag ohne Auslenkung
            if treffer is not None:
                if want_disp:
                    auslenkung.append(_auslenkung_3d(treffer))
                if want_forms:
                    formen.append(_formen_3d(treffer))
                if want_loss:
                    verlust[fidx] = _verluste_3d(treffer)
                Xf[fidx], Xr[fidx], Bf[fidx], Br[fidx] = treffer[weight]
                if treffer["recip"] is not None:
                    self._recip_3d = treffer["recip"]
                if treffer["knoten"] is not None:
                    Pn[fidx], Qn[fidx] = treffer["knoten"]
                continue
            last = (self._strahlungsmatrix(np.array([om]), einzeln=True)[0]
                    if last_an else None)
            rows = [srows]
            cols = [scols]
            vals = [svals]
            K_edge_side = {}
            h_side = {}
            om_a_film = np.array([om])
            # Filmringe (Membranseiten ggf. mit Clearance-Relief; der
            # Zwischenspalt ist eben und hat weder Relief noch Membran)
            for side, h0, mem_off, sgn in sides:
                off = side * NF
                mem_side = mem_off is not None
                h_ring = h0 + (g["relief"] if mem_side else 0.0)
                if mem_side:
                    h_ring = np.maximum(h_ring, 0.05 * self.h_gap)
                h_ring = np.broadcast_to(h_ring, (Nr,))
                h_side[side] = h_ring
                K = np.empty(Nr, dtype=complex)
                cg = np.empty(Nr, dtype=complex)
                for hh in np.unique(h_ring):
                    msk = h_ring == hh
                    Kh, ch = _film_props(hh, om)
                    K[msk] = Kh
                    cg[msk] = ch
                K_edge_side[side] = K[Nr - 1]
                # konturtreue Randflächen der Mündungen (Faktor Δ/ℓ,
                # s. _build_3d_geometry; sonst exakt 1)
                sw_r, sw_a = g["sw"][side]
                # radiale Faces
                Kmid = 0.5 * (K[:-1] + K[1:])
                Gr = ((g["q0"] + np.arange(1, Nr)) * dphi) * Kmid
                k1_ = off + idx_all[:(Nr - 1) * Np_]
                k2_ = k1_ + Np_
                Gv = np.repeat(Gr, Np_) * sw_r.ravel()
                # Zwischenspalt (K67): Spalt-Mündung auf den Filmflächen
                # der Mündungen, Zusatzlänge Δ = z_ff/Z'_f (s.
                # _mund_gewichte, Gegenprobe 70)
                mund = (g["mund_c"] if side == 2 and self._MUENDUNG
                        and not self._MUENDUNG_ZWISCHEN_SERIE else None)
                if mund is not None:
                    a_c = 0.5 * h0 * np.sqrt(1j * om * RHO0 / MU_AIR)
                    K_c = h0 / (1j * om * RHO0) * (1.0 - np.tanh(a_c) / a_c)
                    Delta = complex(self._muendung_spalt(
                        om_a_film, self.r_th, h0)[0]
                        * 2.0 * np.pi * self.r_th * K_c)
                    Gv = Gv / (1.0 + mund[0].ravel() * Delta
                               * sw_r.ravel() / dr)
                rows += [k1_, k2_, k1_, k2_]
                cols += [k2_, k1_, k1_, k2_]
                vals += [-Gv, -Gv, Gv, Gv]
                # azimutale Faces
                Ga = np.repeat(dr / (r_f * dphi) * K, Np_) * sw_a.ravel()
                if mund is not None:
                    Ga = Ga / (1.0 + mund[1].ravel() * Delta * sw_a.ravel()
                               / np.repeat(r_f * dphi, Np_))
                k1_ = off + idx_all
                k2_ = off + i_of * Np_ + (idx_all % Np_ + 1) % Np_
                rows += [k1_, k2_, k1_, k2_]
                cols += [k2_, k1_, k1_, k2_]
                vals += [-Ga, -Ga, Ga, Ga]
                # Speicherung
                rows += [off + idx_all]
                cols += [off + idx_all]
                vals += [1j * om * np.repeat(cg * A_f, Np_)]
                if not mem_side:
                    continue
                # Membranquelle im Filmring
                rows += [off + idx_all]
                cols += [mem_off + idx_all]
                vals += [sgn * 1j * om * np.repeat(A_fw, Np_)]
                # MEMBRANRING außerhalb der Platte (a_bp < r < a_mem,
                # Gegenprobe 52): er liegt über dem tiefen Ringraum
                # zwischen Plattenrand und Einspannung, dessen Druck der
                # Randdruck ist — er spürt diesen Druck und speist seinen
                # Volumenfluss dort ein (wie die RANDUMGEHUNG des 2D-Felds,
                # Gegenprobe 37). Mit Randspalt ist das der Ringknoten,
                # sonst die äußerste Filmzelle desselben Winkels (der
                # Ringraum ist dann eine Sackgasse, die über den Filmrand
                # entleert). Bis hier war die Ringrückseite UNBELASTET —
                # als läge Vakuum hinter ihr.
                if Nr_m > Nr and self._ANNULUS_COUPLED:
                    I_, J_ = np.meshgrid(np.arange(Nr, Nr_m), np.arange(Np_),
                                         indexing="ij")
                    I_, J_ = I_.ravel(), J_.ravel()
                    tgt = (np.full(I_.size, ring_of[side]) if side in ring_of
                           else off + (Nr - 1) * Np_ + J_)
                    mw = mem_off + I_ * Np_ + J_
                    rows += [tgt, mw]
                    cols += [mw, tgt]
                    vals += [sgn * 1j * om * A_mw[I_].astype(complex),
                             -sgn * A_mw[I_].astype(complex)]
                # Clearance-Ring als Schlitz-Stub (schmaler Ring)
                if g["stub_cell"] is not None:
                    r_cst = 0.5 * self.clearance_ring_diameter
                    C_st = (2.0 * np.pi * r_cst * self.clearance_ring_width
                            * self.clearance_ring_depth / (GAMMA * P_ATM))
                    R_st = (12.0 * MU_AIR * self.clearance_ring_depth
                            / (2.0 * np.pi * r_cst
                               * self.clearance_ring_width ** 3) / 3.0)
                    y_st = 1.0 / (R_st + 1.0 / (1j * om * C_st)) / Np_
                    cells = g["stub_cell"] * Np_ + np.arange(Np_)
                    rows += [off + cells]
                    cols += [off + cells]
                    vals += [np.full(Np_, y_st, dtype=complex)]
            om_a = np.array([om])

            def _mund(cells, side, r_m, q_m):
                # Spalt-Mündung (Gegenprobe 67) EINER Bohrung am örtlichen
                # Spalt ihres Fußabdrucks (Mittel über dessen Zellen)
                h_m = float(np.mean(h_side[side][cells // Np_]))
                return complex(self._muendung_spalt(om_a, r_m, h_m, q_m)[0])

            def _y_mund(A1, B1, C1, D1, dZ):
                # Zweitor mit der Mündung in Serie auf der Filmseite:
                # [[1, dZ], [0, 1]]·T, reziprok wie T (det = 1)
                A_, B_ = A1 + dZ * C1, B1 + dZ * D1
                return D1 / B_, -1.0 / B_, A_ / B_
            r_mouth3 = self.r_bh if self.stepped else self.r_th
            q_th3 = self._q_zelle(self.n_th, r_mouth3)
            if arch != "dual_diaphragm":
                # ---- single/dual: Löcher in die Sammelknoten, Knoten-
                # Abschlüsse aus den Lumped-Ketten -----------------------
                # Loch-Zweitor Membranfilm -> Knoten. Membranseitig die
                # Spalt-Mündung (s. _y_mund), knotenseitig die Mündung nach
                # Bauform (_portmuendung, Gegenprobe 70) — wie im 1D-Pfad
                # (_through_hole_impedance). Bei 'dual' ist der Port der
                # vorderen Backplate das Schallfeld vor der Kapsel.
                S_th = np.pi * self.r_th ** 2
                vents_directly = not self.rear_network_enabled

                def _kette(vorn_):
                    Z_port = complex(self._portmuendung(om_a, vorn_)[0])
                    if self.stepped:
                        gcb, Zccb = self._narrow_duct_propagation(
                            om_a, self.r_bh)
                        gl = gcb[0] * self.d_bh
                        ch, sh = np.cosh(gl), np.sinh(gl)
                        A2, B2 = ch, Zccb[0] * sh
                        C2, D2 = sh / Zccb[0], ch
                        karal = 1.0 - self.r_th / self.r_bh
                        Z_step = (1j * om * RHO0 * 0.85 * self.r_th * karal
                                  / S_th
                                  + self._hole_impedance(
                                      om_a, self.r_th,
                                      (3.0 * np.pi / 16.0) * self.r_th, 1,
                                      end_correction=False)[0].real * karal)
                        Z_core = self._hole_impedance(
                            om_a, self.r_th, self.t_th_eff, 1,
                            end_correction=False)[0]
                        Zs = Z_step + Z_core + Z_port
                        return A2, A2 * Zs + B2, C2, C2 * Zs + D2
                    Zs = (self._hole_impedance(om_a, self.r_th, self.t_bp,
                                               1, end_correction=False)[0]
                          + Z_port)
                    return 1.0, Zs, 0.0, 1.0
                kette_hinten = _kette(False)
                kette_vorn = _kette(True) if arch == "dual" else kette_hinten
                node1 = np.array([0])
                # single: Film 0 -> Knoten 1 (Rückseite); dual: Film 0 ->
                # Knoten 0 (Front), Film 1 -> Knoten 1 (Rückseite). Je Loch
                # die Spalt-Mündung am örtlichen Spalt (Gegenprobe 67).
                if arch == "single":
                    for cf in g["th_f"]:
                        Y11, Y12, Y22 = _y_mund(
                            *kette_hinten, _mund(cf, 0, r_mouth3, q_th3))
                        _two_port_stamp(rows, cols, vals, cf, 0,
                                        node1, off_n + 1, Y11, Y12, Y22)
                else:
                    for cf in g["th_f"]:
                        Y11, Y12, Y22 = _y_mund(
                            *kette_vorn, _mund(cf, 0, r_mouth3, q_th3))
                        _two_port_stamp(rows, cols, vals, cf, 0,
                                        node1, off_n + 0, Y11, Y12, Y22)
                    for cr_ in g["th_r"]:
                        Y11, Y12, Y22 = _y_mund(
                            *kette_hinten, _mund(cr_, 1, r_mouth3, q_th3))
                        _two_port_stamp(rows, cols, vals, cr_, NF,
                                        node1, off_n + 1, Y11, Y12, Y22)
                if ring_sides:
                    T_l3 = self._slit_line_abcd(
                        om_a, self.ring_vent_w, 2.0 * np.pi * self.a_bp,
                        self.ring_vent_L)
                    A_l3 = complex(T_l3[0, 0][0]); B_l3 = complex(T_l3[0, 1][0])
                    D_l3 = complex(T_l3[1, 1][0])
                    edge_cells = (Nr - 1) * Np_ + np.arange(Np_)
                    for side3, node_off3 in ring_sides:
                        # Filmrand -> Ringknoten: je Randzelle die halbe
                        # Randzelle bei r = a_bp = (q0 + Nr)·dr (Summe wie
                        # _fld_gedge_geom im 2D-Feld); der Ringraum ist
                        # druckgleich. Ringknoten -> Sammelknoten: die
                        # Schlitzleitung (reziprokes Zweitor, det T = 1).
                        kr = np.array([ring_of[side3]])
                        ke = side3 * NF + edge_cells
                        Ge = np.full(Np_, 2.0 * (g["q0"] + Nr) * dphi
                                     * K_edge_side[side3], dtype=complex)
                        krr = np.full(Np_, kr[0])
                        rows += [ke, krr, ke, krr]
                        cols += [krr, ke, ke, krr]
                        vals += [-Ge, -Ge, Ge, Ge]
                        rows += [kr, kr, np.array([node_off3]),
                                 np.array([node_off3])]
                        cols += [kr, np.array([node_off3]), kr,
                                 np.array([node_off3])]
                        vals += [np.array([D_l3 / B_l3]),
                                 np.array([-1.0 / B_l3]),
                                 np.array([-1.0 / B_l3]),
                                 np.array([A_l3 / B_l3])]
                # Frontknoten-Abschluss: single = Strahlung + Gewebe VOR
                # der Membran (Grenzfall Z -> 0: p_node = p_front); dual =
                # dieselbe Kette vor der vorderen Backplate. Im Druckfeld
                # ohne Strahlung (Gegenprobe 65); ist Z_fr dann null, wird
                # der Knoten unten auf den Quelldruck gesetzt (Dirichlet).
                # Den Quellleitwert 1/Z_fr setzt erst der Systemaufbau.
                # Auf dem BEM-Körper trägt der Knoten die Last des GLEICH-
                # FÖRMIGEN Anteils φ_0; die übrigen Druckverläufe kommen
                # nach dem Lösen hinzu (_strahlung_koppeln_3d).
                Z_fr = complex((self._front_radiation(om_a)[0]
                                if last is None else last[0, 0])
                               + self.rayl_front / self.S_mem)
                if arch == "single":
                    # Membran-Volumenfluss zieht am Frontknoten
                    midx_n = off_w + np.arange(NM)
                    rows += [np.full(NM, off_n + 0)]
                    cols += [midx_n]
                    vals += [-1j * om * rhs_w.astype(complex)]
                # Rückknoten-Abschluss: Lumped-Kette hinter den Löchern
                # (baugleich zum 1D/2D-Pfad); mündet die Platte direkt ins
                # Schallfeld, kommt die Array-Strahlung der Lochmündungen
                # als Serie hinzu (im 1D-Pfad steckt sie je Loch in
                # _through_hole_impedance).
                mats = self._rear_chain_mats(om_a)
                if vents_directly and self.n_th > 0:
                    S_holes = self.n_th * S_th
                    Z_rad_h = (RHO0 * C_AIR / S_holes) * min(
                        (om / C_AIR * self.r_th) ** 2 / 2.0, 1.0)
                    mats = [self._abcd_series(
                        np.full(1, Z_rad_h, dtype=complex), om_a)] + mats
                if mats:
                    T_b = reduce(self._mmul, mats)
                    Ab, Bb = complex(T_b[0, 0][0]), complex(T_b[0, 1][0])
                    Cb, Db = complex(T_b[1, 0][0]), complex(T_b[1, 1][0])
                else:
                    Ab, Bb, Cb, Db = 1.0, 0.0, 0.0, 1.0
                if self.rear_open and abs(Bb) > 0.0:
                    y_bk, src_bk = Db / Bb, 1.0 / Bb
                elif self.rear_open:
                    # leere Kette: Knoten liegt direkt am Schallfeld
                    y_bk, src_bk = 1e12, 1e12
                else:
                    y_bk, src_bk = Cb / Ab, 0.0
                rows += [np.array([off_n + 1])]
                cols += [np.array([off_n + 1])]
                vals += [np.array([y_bk], dtype=complex)]
            elif n_films == 2:
                # Einteilige Platte: Rohr durch die volle Dicke verbindet
                # beide Filme an denselben Fußabdruck-Zellen.
                Zth = self._hole_impedance(om_a, self.r_th,
                                           2.0 * self.t_bp, 1,
                                           end_correction=False)[0]
                q_e3 = self._q_zelle(self.n_th, self.r_th)
                for cells in g["th_cells"]:
                    # beide Enden münden in einen Membranfilm
                    gth = 1.0 / (Zth + _mund(cells, 0, self.r_th, q_e3)
                                 + _mund(cells, 1, self.r_th, q_e3))
                    gv = gth / cells.size
                    kf = cells
                    kr = NF + cells
                    gvv = np.full(cells.size, gv, dtype=complex)
                    rows += [kf, kr, kf, kr]
                    cols += [kf, kr, kr, kf]
                    vals += [gvv, gvv, -gvv, -gvv]
            else:
                # K67: je Loch die Zweitor-Kette seiner Halbplatte
                # (membranseitiger Film -> Zwischenspalt). Stufenbohrung:
                # weites Senkungssegment als thermoviskose Leitung +
                # Karal-Stufe + enger Kern; sonst das schlichte Rohr.
                if self.stepped:
                    gcb, Zccb = self._narrow_duct_propagation(om_a,
                                                              self.r_bh)
                    gl = gcb[0] * self.d_bh
                    ch, sh = np.cosh(gl), np.sinh(gl)
                    A2, B2 = ch, Zccb[0] * sh
                    C2, D2 = sh / Zccb[0], ch
                    S_th = np.pi * self.r_th**2
                    karal = 1.0 - self.r_th / self.r_bh
                    Z_step = (1j * om * RHO0 * 0.85 * self.r_th * karal
                              / S_th
                              + self._hole_impedance(
                                  om_a, self.r_th,
                                  (3.0 * np.pi / 16.0) * self.r_th, 1,
                                  end_correction=False)[0].real * karal)
                    Z_core = self._hole_impedance(om_a, self.r_th,
                                                  self.t_th_eff, 1,
                                                  end_correction=False)[0]
                    # Kette: Senkungsleitung · Serie(Z_step + Z_core)
                    Zs = Z_step + Z_core
                    A1, B1 = A2, A2 * Zs + B2
                    C1, D1 = C2, C2 * Zs + D2
                else:
                    Zs = self._hole_impedance(om_a, self.r_th, self.t_bp,
                                              1, end_correction=False)[0]
                    A1, B1, C1, D1 = 1.0, Zs, 0.0, 1.0
                # Zwischenspaltseitig KEINE Mündung in Serie: der Film
                # ist hier aufgelöst, und bei fluchtenden Kernen strömt die
                # Luft von Loch zu Loch, ohne durch den Film umzulenken —
                # die Spalt-Mündung gilt nur dem Filmzufluss und sitzt
                # deshalb auf den Filmflächen der Mündungen (_mund_gewichte,
                # Gegenprobe 70; der 1D/2D-Pfad setzt versetzte Lochbilder
                # voraus und trägt sie in Serie). Membranseitig wie überall
                # (Gegenprobe 67).
                if self._MUENDUNG_ZWISCHEN_SERIE:
                    dZc = complex(self._muendung_spalt(
                        om_a, self.r_th, self.h_center)[0])
                    # Serie am Ausgang: T·[[1, dZ], [0, 1]]
                    B1, D1 = B1 + dZc * A1, D1 + dZc * C1
                for cf, cc in zip(g["th_f"], g["th_cf"]):
                    Y11, Y12, Y22 = _y_mund(
                        A1, B1, C1, D1, _mund(cf, 0, r_mouth3, q_th3))
                    _two_port_stamp(rows, cols, vals, cf, 0, cc, 2 * NF,
                                    Y11, Y12, Y22)
                for cr_, cc in zip(g["th_r"], g["th_cr"]):
                    Y11, Y12, Y22 = _y_mund(
                        A1, B1, C1, D1, _mund(cr_, 1, r_mouth3, q_th3))
                    _two_port_stamp(rows, cols, vals, cr_, NF, cc, 2 * NF,
                                    Y11, Y12, Y22)
            if arch == "dual_diaphragm":
                # ---- Außenknoten beider Membranen: Strahlung + Gewebe ----
                # Baugleich zum 1D/2D-Pfad (_assemble_parts: vorn
                # Z_rad + rayl_front/S_mem, hinten rayl_rear/S_mem + Z_rad).
                # Flussbilanz: w ist global nach VORN positiv, die
                # Frontmembran schiebt also IN den Frontknoten (-jw A),
                # die Rückmembran vom Rückknoten WEG (+jw A).
                if last is None:
                    Z_rad_f = Z_rad_r = self._radiation_impedance_membrane(
                        om_a)[0]
                else:                       # gleichförmiger Anteil φ_0
                    Z_rad_f = last[0, 0]
                    Z_rad_r = last[last.shape[0] // 2, last.shape[0] // 2]
                Z_ext_f = Z_rad_f + self.rayl_front / self.S_mem
                Z_ext_r = Z_rad_r + self.rayl_rear / self.S_mem
                rows += [np.array([off_n + 0]), np.array([off_n + 1])]
                cols += [np.array([off_n + 0]), np.array([off_n + 1])]
                vals += [np.array([1.0 / Z_ext_f], dtype=complex),
                         np.array([1.0 / Z_ext_r], dtype=complex)]
                midx_n = off_w + np.arange(NM)
                rows += [np.full(NM, off_n + 0), np.full(NM, off_n + 1)]
                cols += [midx_n, midx_n + NM]
                vals += [-1j * om * rhs_w.astype(complex),
                         +1j * om * rhs_w.astype(complex)]
            # Sacklöcher: geschlossene Stubs an ihren Zellen
            if self.n_bh > 0:
                Zbh = self._closed_hole_stub(om_a, self.r_bh, self.d_bh)[0]
                q_bh3 = self._q_zelle(self.n_th + self.n_bh, self.r_bh)
                bh_sides = (((0, g["bhf_cells"]),) if arch == "single"
                            else ((0, g["bhf_cells"]), (1, g["bhr_cells"])))
                for side, bl in bh_sides:
                    off = side * NF
                    for cells in bl:
                        ybh = 1.0 / (Zbh + _mund(cells, side, self.r_bh,
                                                 q_bh3))
                        yv = np.full(cells.size, ybh / cells.size,
                                     dtype=complex)
                        rows += [off + cells]
                        cols += [off + cells]
                        vals += [yv]
            # Membran-Massenterme (verlustfrei; der Folienverlust sitzt
            # hysteretisch in der Spannung, s. _lap, Gegenprobe 61)
            mterm = -om ** 2 * g["sigma"]
            midx = np.arange(NM)
            for m_i in range(n_mem):
                woff = off_w + m_i * NM
                rows += [woff + midx]
                cols += [woff + midx]
                vals += [mterm * rhs_w]
            # SPEICHER (Gegenprobe 80): Teillisten, Triplets und Filter-
            # kopien werden freigegeben, sobald sie verbraucht sind — bis
            # hier lagen sie während der ganzen LU-Zerlegung im Speicher
            # (~95 Byte je Matrixeintrag, an `opti` fein 1,8 GB). Reihen-
            # folge der Einträge und damit S bleiben bitgleich.
            R_ = np.concatenate(rows)
            C_ = np.concatenate(cols)
            V_ = np.concatenate(vals)
            del rows, cols, vals
            if arch != "dual_diaphragm":
                # Frontknoten-Zeile OHNE den Quellleitwert: ihr Produkt mit
                # der Lösung ist der Fluss von der Quelle ins Netzwerk
                # (Druckgang, Reziprozität). Mit Z_fr = 0 (Druckfeld ohne
                # Gewebe) gilt am Knoten p = p_front: Zeile ersetzt.
                i_n = R_ == off_n + 0
                zeile_n = (C_[i_n], V_[i_n])
                if Z_fr != 0.0:
                    d_n = 1.0 / Z_fr
                else:
                    i_n = ~i_n
                    R_ = R_[i_n]
                    C_ = C_[i_n]
                    V_ = V_[i_n]
                    d_n = 1.0
                del i_n
                R_ = np.append(R_, off_n + 0)
                C_ = np.append(C_, off_n + 0)
                V_ = np.append(V_, complex(d_n))
            n_unb = N_tot
            if dof is not None:             # eine Unbekannte je Mündung
                R_, C_ = dof[R_], dof[C_]
                n_unb = int(dof[N_tot - 1]) + 1
            S = coo_matrix((V_, (R_, C_)), shape=(n_unb, n_unb)).tocsc()
            self._roh_3d = R_.size          # Triplets vor dem Summieren
            del R_, C_, V_
            # dritte Spalte: Kraft mit dem Ausgangsgewicht auf die Front-
            # membran (Eigenrauschen, s. _verlustbilanz_3d)
            # weitere Spalten: Außendruck φ_1…φ_{M−1} auf jede Membran
            # (Strahlungslast auf dem BEM-Körper, Gegenprobe 87)
            n_poly = (0 if last is None or arch == "dual"
                      else phi_m.shape[0] - 1)
            rhs = np.zeros((N_tot, 3 + n_poly * n_mem), dtype=complex)
            rhs[off_w:off_w + NF, 2] = -w_outs["output"]
            for m_i in range(n_mem if n_poly else 0):
                rhs[off_w + m_i * NM:off_w + (m_i + 1) * NM,
                    3 + m_i * n_poly:3 + (m_i + 1) * n_poly] = (
                        (1.0 if m_i else -1.0) * rhs_w * phi_m[1:]).T
            if arch == "dual_diaphragm":
                rhs[off_n + 0, 0] = 1.0 / Z_ext_f    # p_front am Frontknoten
                rhs[off_n + 1, 1] = 1.0 / Z_ext_r    # p_rear am Rückknoten
            elif arch == "dual":
                rhs[off_n + 0, 0] = d_n              # p_front am Frontknoten
                rhs[off_n + 1, 1] = src_bk           # p_rear an der Kette
            else:                                    # single
                rhs[off_n + 0, 0] = d_n              # p_front am Frontknoten
                rhs[off_n + 1, 1] = src_bk           # p_rear an der Kette
            if dof is None:
                x = self._lu_solve_3d(S, rhs)
            else:
                # die Quellen sitzen nur an den Knoten und der Front-
                # membran (Pᵀ·rhs, dort je Zelle eine Unbekannte), jede
                # Zelle bekommt den Wert ihrer Unbekannten (x = P·y)
                kn = np.arange(off_w, N_tot)
                rhs_k = np.zeros((n_unb, rhs.shape[1]), dtype=complex)
                rhs_k[dof[kn]] = rhs[kn]
                x = self._lu_solve_3d(S, rhs_k)[dof[:N_tot]]
            V_verlust = np.zeros(3)
            w_feld = x[off_w:off_w + n_mem * NM]
            if last is not None:
                if arch != "dual_diaphragm":
                    # Druckfeld-Größen am Knoten: vor der Kopplung, dort
                    # sieht die Membran nur den Knotendruck
                    roh_n = (x[off_n + 0, 0], zeile_n[1] @ x[zeile_n[0], 0],
                             np.sum(w_outs["output"] * x[off_w:off_w + NF, 0]))
                    enden = ((off_n + 0, 1.0, Z_fr),
                             (off_n + 1, Ab, Bb)
                             if self.rear_open and abs(Bb) > 0.0 else None)
                    fluss_v = ((lambda y: -(zeile_n[1] @ y[zeile_n[0]]))
                               if arch == "dual" else None)
                else:
                    enden = ((off_n + 0, 1.0, Z_ext_f),
                             (off_n + 1, 1.0, Z_ext_r))
                    fluss_v = None
                x, V_verlust, q_last, w_feld = self._strahlung_koppeln_3d(
                    last, x, om, phi_m, rhs_w, off_w, n_poly, enden, fluss_v)
            # Auslenkung im ganzen Feld (ohne die Ausgangskraft): das
            # Maximum liegt örtlich, bei großen Löchern weit über dem
            # Mittel über den Umfang (Gegenprobe 89). Vorzeichen: nach
            # hinten positiv, wie w_outs.
            w_feld = -np.delete(w_feld, 2, axis=1).reshape(n_mem, NM, -1)
            schall = self._schall_vorn_3d(om, n_poly, einzeln=True)[0]
            # Antwort auf den Außendruck φ_m aus der Reziprozität: der Fluss
            # q_m, den die Ausgangskraft bei φ_m erzeugt, über jω
            # (Gegenprobe 88)
            neu = {"recip": None, "knoten": None,
                   "formen": None if last is None else tuple(
                       complex(v) for v in np.delete(
                           q_last[:(n_poly + 1) * n_mem, 2],
                           np.arange(n_mem) * (n_poly + 1)) / (1j * om)),
                   "verlust": tuple(complex(v) for v in np.add(
                       self._verlustbilanz_3d(S, x[:, 2], om), V_verlust)),
                   "mittel": tuple(complex(v) for v in np.ravel(
                       np.einsum("k,mkj->mj", rhs_w, w_feld) / self.S_mem)),
                   "groesster": tuple(complex(v) for v in np.max(
                       np.abs(w_feld @ schall), axis=1))}
            verlust[fidx] = _verluste_3d(neu)
            if want_forms:
                formen.append(_formen_3d(neu))
            if want_disp:
                auslenkung.append(_auslenkung_3d(neu))
            for w_name, w_v in w_outs.items():
                # Elektrodenbereich (die ersten NF Membranzellen) bzw. die
                # ganze Membran (NM Zellen)
                nw = w_v.size
                wf = x[off_w:off_w + nw, :]
                wr = (x[off_w + NM:off_w + NM + nw, :]
                      if arch == "dual_diaphragm" else None)
                xf_ = np.sum(w_v[:, None] * wf, axis=0)
                if wr is not None:
                    bf_ = np.sum(w_v[:, None] * wr, axis=0)
                    neu[w_name] = (xf_[0], xf_[1], bf_[0], bf_[1])
                else:
                    neu[w_name] = (xf_[0], xf_[1], xf_[0], xf_[1])
            if arch != "dual_diaphragm":
                # Reziprozitäts-Diagnose der akustischen Zweitor-Ports
                # (Flüsse IN das Netzwerk an den Quell-Terminals):
                # Y21 = q_rück(p_front = 1) = −q_port = −p_knoten/B und
                # Y12 = q_front(p_rück = 1) = (0 − p_node)/Z_front
                # müssen übereinstimmen. Der Frontfluss kommt aus der
                # Knotenzeile ohne Quellleitwert (gilt auch für Z_fr = 0).
                p_n = x[off_n + 0, :]
                p_m = x[off_n + 1, :]
                q_n = zeile_n[1] @ x[zeile_n[0], :]
                q_rear_pf = -p_m[0] / Bb if abs(Bb) > 0 else 0.0
                if last is not None and enden[1] is not None:
                    q_rear_pf = -q_last[-1, 0]
                q_front_pr = q_n[1]
                self._recip_3d = (complex(q_rear_pf), complex(q_front_pr))
                neu["recip"] = self._recip_3d
                # Knotendruck und Fluss ins Netzwerk bei p_front = 1
                # (Druckgang aus derselben Lösung, s. pressure_response)
                neu["knoten"] = (complex(p_n[0]), complex(q_n[0]))
                if last is not None:
                    # Mit verteilter Last ist die Membran nicht mehr nur vom
                    # Knotendruck getrieben. Der Druckgang braucht X/p und
                    # q/p OHNE sie: auf das gekoppelte X bezogen ablegen.
                    f_k = np.sum(w_outs["output"]
                                 * x[off_w:off_w + NF, 0]) / roh_n[2]
                    neu["knoten"] = (complex(roh_n[0] * f_k),
                                     complex(roh_n[1] * f_k))
            Xf[fidx], Xr[fidx], Bf[fidx], Br[fidx] = neu[weight]
            if neu["knoten"] is not None:
                Pn[fidx], Qn[fidx] = neu["knoten"]
            if speicher is not None:
                speicher[float(om)] = neu
        if want_loss:
            return verlust
        if want_disp:
            return tuple(np.array(v) for v in zip(*auslenkung))
        if want_forms:
            return Xf, Xr, np.array(formen)
        if want_node:
            return Xf, Xr, Pn, Qn
        if want_rear:
            return Xf, Xr, Bf, Br
        return Xf, Xr

    def _antwort_3d(self, omega, theta):
        """(X_f, X_r, p_front, p_rear) mit der Ausgangsverschiebung
        X_f·p_front + X_r·p_rear: X je (Nω,), p je (Nω, Nθ).

        Mit dem Körpermodell BEM trifft der Schall die Membran in 3D mit
        seiner wirklichen Verteilung (Gegenprobe 88). Der Druck
        Σ a_m·φ_m (_bem_druckformen) gibt die Verschiebung Σ a_m·X_m mit
        den Antworten X_m auf die einzelnen Druckformen, einschließlich
        der Strahlungslast. Zusammengefasst je Seite als Ersatzdruck

            p = a_0 + Σ_{m≥1} a_m·X_m / X_0,

        also dem gleichförmigen Druck mit derselben Wirkung; damit gelten
        D_r = −X_f/X_r und G = p_rear/p_front weiter (die Auslöschung liegt
        bei D_r = G). Vor einer Frontplatte (zwei Backplates) zählt das
        Flächenmittel a_0, passend zu ihrer Strahlungslast. Der Rück-
        einlass einer Ein-Membran-Kapsel bleibt sein Mittelwert.

        Sonst (Kugel-/Sphäroidmodell, ohne Beugung) die Mittel über die
        Grundmode (_source_pressures) wie in der Kette."""
        if not (self._SCHALLVERTEILUNG_3D and self._front_rad_on()
                and self._strahlung_bem()):
            p_f, p_r = self._source_pressures(omega, theta)
            return (*self._solve_3d(omega), p_f, p_r)
        A = self._bem_druckformen(omega, theta)
        _, p_r = self._source_pressures_fundamental(omega, theta)
        Xf, Xr, X_m = self._solve_3d(omega, want_forms=True)
        M = self._STRAHLUNG_POLYNOME
        zwei = self.architecture == "dual_diaphragm"
        p_f = A[0].copy()
        if X_m.shape[1]:
            p_f += np.einsum("mft,fm->ft", A[1:M],
                             X_m[:, :M - 1] / Xf[:, None])
        if zwei:
            p_r = A[M] + np.einsum("mft,fm->ft", A[M + 1:],
                                   X_m[:, M - 1:] / Xr[:, None])
        return Xf, Xr, p_f, p_r

    def _source_pressures(self, omega, theta):
        """Quelldrücke p_front/p_rear, optional MODENABHÄNGIG.

        Ohne ``modal_source`` (Voreinstellung 0) exakt
        :meth:`_source_pressures_fundamental` — bit-für-bit das bisherige
        Verhalten. Mit ``modal_source = 1`` wird der Antrieb jeder
        Membranmode einzeln projiziert und über die Modenadmittanzen zu
        einer Ersatzquelle zusammengezogen (s. :meth:`_modal_source_scale`).

        Der Faktor wirkt auf BEIDE Membranen der Doppelmembran-Bauform:
        sie sind gleich groß, tragen dieselben Modenformen, und der
        Unterschied ihrer Oberflächenfelder steckt bereits im Transfer
        G_ax bzw. im rückseitigen BEM-Mittel. Beim Einzelmembran-Pfad
        bleibt p_rear unberührt — dort ist es ein EINLASSPORT ohne
        Membranmode.
        """
        p_f, p_r = self._source_pressures_fundamental(omega, theta)
        if not self.modal_source:
            return p_f, p_r
        scale = self._modal_source_scale(omega, theta, p_f)
        if self.architecture == "dual_diaphragm":
            return p_f * scale, p_r * scale
        return p_f * scale, p_r

    def _source_pressures_fundamental(self, omega, theta):
        """Effektive Quelldrücke p_front/p_rear für Einfallswinkel theta.

        Mit Beugung: Kugelstreufaktoren (s. :meth:`_diffraction_factors`).
        Ohne (include_diffraction=False oder kein SciPy): ebene Welle mit
        geometrischer Wegdifferenz d_ext (Verhalten der Vorversionen).
        Rückgabeform jeweils (len(omega), len(theta)).
        """
        omega = np.atleast_1d(np.asarray(omega, dtype=float))
        theta = np.atleast_1d(np.asarray(theta, dtype=float))
        k = omega / C_AIR
        if self.include_diffraction and _HAS_SCIPY:
            if self.architecture == "dual_diaphragm":
                # DÜNNE-SCHEIBE-BAUFORM (K67): Druckstau/Bündelung (F_f)
                # und Front-Rück-Gradient (G_ax) getrennt, beides aus
                # exakten Streulösungen ohne Fit-Koeffizient.
                if self.axial_body_model == "bem":
                    # BEM: EIN Lösungsgang liefert den absoluten
                    # Frontfaktor der realen FLACHEN Stirnfläche UND den
                    # Transfer. Die Kugelkalotte (±50° Krümmung bei der
                    # K67) unterschätzt den frontalen Druckstau der
                    # flachen Stirnfläche im Band ka ≈ 2..5 um ~3 dB —
                    # die Ursache der künstlichen 7-kHz-Senke des
                    # Kalottenmodells (s. Gegenprobe 26).
                    F_bem, G_ax = self._bem_axial_fields(omega, theta)
                    return F_bem, F_bem * G_ax
                # Kugel-/Sphäroidmodus: die R_body-Kugel liefert die
                # GEMEINSAME Bündelung/Druckstau (Kopf-/Bodyskala, HF-
                # Richtwirkung); der Front-Rück-Gradient kommt aus dem
                # Pol-zu-Pol-Transfer der Kugel mit der korrekten AXIALEN
                # Ausdehnung d_ext (s. _axial_body_transfer) bzw. dem
                # Sphäroid: geometrische Laufzeit + Beugungsumweg +
                # Amplituden-Asymmetrie aus der exakten Streureihe.
                F_f, _ = self._diffraction_factors(omega, theta)
                if self.axial_body_model == "spheroid":
                    G_ax = self._axial_spheroid_transfer(omega, theta)
                else:
                    G_ax = self._axial_body_transfer(omega, theta)
                return F_f, F_f * G_ax
            if self.axial_body_model == "bem":
                # EIN-MEMBRAN-KAPSEL: der Frontfaktor kommt aus derselben
                # BEM-Lösung, jetzt aber auf der REALEN flachen
                # Stirnfläche statt auf einer Kugelkalotte. Bei DICHTER
                # Rückseite liest _membrane_volume_velocity p_rear gar
                # nicht; dort wird derselbe Faktor zurückgegeben, damit
                # keine stille Mischung zweier Körpermodelle entsteht.
                # Bei OFFENER Rückseite (Gradientenempfänger) kommt der
                # rückwärtige Druck aus demselben Lösungsgang — der
                # Bohrungskranz liegt als Ring auf der Kontur
                # (s. _bem_rear_inlet_weights, Gegenprobe 44).
                F_bem, G_bem = self._bem_axial_fields(omega, theta)
                if self.rear_open:
                    return F_bem, F_bem * G_bem
                return F_bem, F_bem
            return self._diffraction_factors(omega, theta)
        p_front = np.ones((omega.size, theta.size), dtype=complex)
        p_rear = np.exp(-1j * np.outer(k * self.d_ext, np.cos(theta)))
        return p_front, p_rear

    # ======================================================================
    # ABCD-Zweitor-Bausteine (vektorisiert über omega, Form (2, 2, N))
    # ======================================================================
    @staticmethod
    def _abcd_series(Z, omega):
        one = np.ones_like(omega, dtype=complex)
        return np.array([[one, Z * one], [np.zeros_like(one), one]])

    @staticmethod
    def _abcd_shunt(Y, omega):
        one = np.ones_like(omega, dtype=complex)
        return np.array([[one, np.zeros_like(one)], [Y * one, one]])

    @staticmethod
    def _mmul(A, B):
        """Produkt zweier (2,2,N)-Kettenmatrizen."""
        return np.array([
            [A[0, 0] * B[0, 0] + A[0, 1] * B[1, 0],
             A[0, 0] * B[0, 1] + A[0, 1] * B[1, 1]],
            [A[1, 0] * B[0, 0] + A[1, 1] * B[1, 0],
             A[1, 0] * B[0, 1] + A[1, 1] * B[1, 1]],
        ])

    def _duct_propagation(self, omega, radius_duct):
        """Ausbreitungskonstante und Wellenwiderstand einer Leitung.

        Mit SciPy: EXAKTE Zwikker–Kosten-Form (s.
        :meth:`_narrow_duct_propagation`) — sie gilt für ALLE Radien und
        geht für weite Rohre asymptotisch in die Kirchhoff-Grenzschicht-
        näherung über. Damit rechnen alle Leitungselemente (Laufzeitglied,
        Hohlraum, Reststücke, Senkungssegmente, Stubs) mit derselben
        Theorie; gerade bei Zwischenradien (r von der Größenordnung
        weniger Grenzschichtdicken) ist die Asymptotik sonst grob.

        Ohne SciPy der bisherige Kirchhoff-Fallback (weites Rohr):
            gamma = alpha + j*k,   k = omega/c,   Zc = rho0*c/S
            alpha = sqrt(mu*omega/(2*rho0)) * (1 + (gamma_ad - 1)/sqrt(Pr))
                    / (r * c)
        Der Dämpfungsbelag alpha erfasst viskose UND thermische Grenz-
        schichtverluste an der Rohrwand und verhindert zugleich unphysika-
        lisch scharfe Stehwellenresonanzen des Hohlraums im Modell.
        """
        omega = np.asarray(omega, dtype=float)
        if _HAS_SCIPY:
            return self._narrow_duct_propagation(omega, radius_duct)
        k = omega / C_AIR
        alpha = (
            np.sqrt(MU_AIR * omega / (2.0 * RHO0))
            * (1.0 + (GAMMA - 1.0) / np.sqrt(PRANDTL))
            / (radius_duct * C_AIR)
        )
        Zc = RHO0 * C_AIR / (np.pi * radius_duct**2)
        return alpha + 1j * k, Zc

    def _abcd_line(self, omega, length, radius_duct):
        """Kettenmatrix einer akustischen Leitung (Laufzeitglied/Hohlraum).

        Die Leitung wirkt als Laufzeitglied (tau = L/c) und bildet zugleich
        Nachgiebigkeit + Masse der eingeschlossenen Luft sowie Stehwellen
        oberhalb der Lumped-Grenze korrekt ab:
            T = [[cosh(gL), Zc*sinh(gL)], [sinh(gL)/Zc, cosh(gL)]]
        """
        g, Zc = self._duct_propagation(omega, radius_duct)
        gl = g * length
        ch, sh = np.cosh(gl), np.sinh(gl)
        return np.array([[ch, Zc * sh], [sh / Zc, ch]])

    def _closed_stub_impedance(self, omega, length, radius_duct):
        """Eingangsimpedanz eines hart abgeschlossenen Leitungsstücks.

            Z_in = Zc * coth(gamma * L)
        (verlustfrei: -j*Zc*cot(kL); bei tiefen Frequenzen die reine
        Volumen-Nachgiebigkeit 1/(j*omega*V/(rho0 c^2)) des Reststücks).
        """
        g, Zc = self._duct_propagation(omega, radius_duct)
        gl = g * length
        return Zc * np.cosh(gl) / np.sinh(gl)

    # ======================================================================
    # Netzwerk-Zusammenbau
    # ======================================================================
    @staticmethod
    def _abcd_reverse(T):
        """Kettenmatrix für den RÜCKWÄRTS-Durchlauf eines reziproken
        (2,2,N)-Zweitors (det = 1): der Port-Tausch [[D, B], [C, A]].

        NICHT die Matrix-Inverse [[D, -B], [-C, A]] verwenden: deren
        negative Elemente wirken als AKTIVE Bauteile (negativer Widerstand,
        negative Nachgiebigkeit) und löschen in einer Kaskade
        T_hin · T_rück Laufzeit UND Dämpfung des Hinwegs exakt aus —
        bei der Doppelmembran-Bauform kollabierte dadurch die interne
        Phasenschieber-Laufzeit (Acht statt Niere) und der Rückzweig
        verlor seine Dämpfung (ungedämpfte Resonanzüberhöhung). Der
        Port-Tausch ist für Elementketten identisch mit der umgekehrten
        Elementreihenfolge (``mats[::-1]``), die der 1D-Pfad verwendet —
        beide Pfade sind damit konsistent."""
        return np.array([[T[1, 1], T[0, 1]], [T[1, 0], T[0, 0]]])

    def _zell_B(self, n_sinks, r_hole):
        """Škvor-Zellfunktion B(q) für ``n_sinks`` gleichverteilte Senken
        des Radius ``r_hole`` auf der Platte, q = n·r²/a_bp² (q ≥ 1: die
        Löcher berühren sich, keine Engstelle mehr)."""
        if n_sinks <= 0:
            return 0.0
        q_c = min(n_sinks * r_hole**2 / self.a_bp**2, 1.0)
        if q_c >= 1.0:
            return 0.0
        return max(q_c / 2.0 - q_c**2 / 8.0
                   - np.log(q_c) / 4.0 - 3.0 / 8.0, 0.0)

    def _lochzweige(self, omega, vorn=False):
        """Impedanzen EINER Bohrung hinter ihrer filmseitigen Mündung, wie
        sie das Spaltfeld (2D und, seit Gegenprobe 79, 1D) an seine
        Lochleitwerte hängt: (Z_core, Z_stub).

        Z_core: Durchgangsbohrung bis zum Port (None ohne Bohrungen). Die
        filmseitige Ausbreitung übernimmt der Zellterm, deshalb keine
        Flanschmasse auf der Filmseite; portseitig nach Bauform
        (_portmuendung, Gegenprobe 70). STUFENBOHRUNG: enges Rohr nur über
        die Restdicke, davor das weite Senkungssegment in Serie und die
        Karal-Stufenmündung (Masse und viskoser Anteil).
        Z_stub: geschlossener thermoviskoser Stub eines Sacklochs bzw. des
        Senkungsvolumens (None, wenn es keines gibt)."""
        Z_core = (self._hole_impedance(omega, self.r_th, self.t_th_eff, 1,
                                       end_correction=False)
                  + self._portmuendung(omega, vorn)
                  ) if self.n_th > 0 else None
        if self.stepped and Z_core is not None:
            S_th = np.pi * self.r_th**2
            karal = 1.0 - self.r_th / self.r_bh
            Z_core = (Z_core
                      + self._hole_impedance(omega, self.r_bh, self.d_bh, 1,
                                             end_correction=False)
                      + 1j * omega * RHO0 * 0.85 * self.r_th * karal / S_th
                      + self._hole_impedance(
                          omega, self.r_th,
                          (3.0 * np.pi / 16.0) * self.r_th, 1,
                          end_correction=False).real * karal)
        Z_stub = (self._closed_hole_stub(omega, self.r_bh, self.d_bh)
                  if (self.n_bh > 0 or self.stepped) else None)
        return Z_core, Z_stub

    # Der 1D-Pfad löst seit Gegenprobe 79 das Spaltfeld bei gleich-
    # verteilten Löchern geschlossen (_gap_feld_1d). False stellt die
    # Kolben-Kette mit Škvor-Widerstand her (Vergleiche, Gegenprobe 79).
    _FILM_1D_FELD = True
    # Radialzellen des 2D-Spaltfelds (Gegenprobe 79 prüft die Gitter-
    # konvergenz gegen die geschlossene Lösung)
    _FLD_N = 60

    def _membran_form_stuecke(self):
        """Grundmodenform φ auf der Elektrode [r_post, a_bp] als Stücke
        (r_a, r_b, d0, d1, d2) mit φ = d0 + d1·r² + d2·ln r, normiert wie
        das 2D-Feld (Maximum 1; außerhalb der wirksamen Membran null).

        Die Form ist die statische Lösung von T·∇²w = −p (Parabel, mit
        Mittenterminierung plus Logarithmus, s. _ring_static_shape) auf
        der wirksamen Membran [r_iw, r_w] (Randschicht, Gegenprobe 62);
        Bruchstellen liegen bei r_iw und r_w, falls sie auf der Elektrode
        liegen."""
        a2 = self.a_mem**2
        r_w = self.a_mem * np.sqrt(self._u_w)
        r_iw = self.a_mem * np.sqrt(max(self._u_iw, 0.0))
        pm = self._phi_max
        d1 = -1.0 / (a2 * self._u_w * pm)
        if self._u_iw <= 0.0:
            d0, d2 = 1.0 / pm, 0.0
        else:
            rho2 = self._u_iw / self._u_w
            L = np.log(rho2)
            d2 = -2.0 * (1.0 - rho2) / L / pm
            d0 = (1.0 + (1.0 - rho2) * np.log(a2 * self._u_w) / L) / pm
        r0, a = self.r_post, self.a_bp
        knoten = sorted({r0, a} | {r for r in (r_iw, r_w) if r0 < r < a})
        stuecke = []
        for ra, rb in zip(knoten[:-1], knoten[1:]):
            rm = 0.5 * (ra + rb)
            if r_iw <= rm <= r_w:
                stuecke.append((ra, rb, d0, d1, d2))
            else:
                stuecke.append((ra, rb, 0.0, 0.0, 0.0))
        return stuecke

    @staticmethod
    def _form_integrale(ra, rb, d0, d1, d2):
        """∫φ dA und ∫φ² dA über den Kreisring [ra, rb] für
        φ = d0 + d1·r² + d2·ln r (geschlossen; r²·ln r → 0 bei r = 0)."""
        def F(r):
            if r <= 0.0:
                return 0.0, 0.0
            L = np.log(r)
            r2, r4 = r * r, r**4
            i1 = (d0 * r2 / 2.0 + d1 * r4 / 4.0
                  + d2 * (r2 / 2.0 * L - r2 / 4.0))
            i2 = (d0 * d0 * r2 / 2.0 + d0 * d1 * r4 / 2.0
                  + d1 * d1 * r**6 / 6.0
                  + 2.0 * d0 * d2 * (r2 / 2.0 * L - r2 / 4.0)
                  + 2.0 * d1 * d2 * (r4 / 4.0 * L - r4 / 16.0)
                  + d2 * d2 * r2 / 2.0 * (L * L - L + 0.5))
            return i1, i2
        (a1, a2_), (b1, b2_) = F(ra), F(rb)
        return 2.0 * np.pi * (b1 - a1), 2.0 * np.pi * (b2_ - a2_)

    def _gap_feld_1d(self, omega, h_film, vorn=False):
        """Zweitor des Luftspalts im 1D-Pfad: das Spaltfeld des 2D-Modells
        bei GLEICHVERTEILTEN Löchern und gleichförmigem Spalt, GESCHLOSSEN
        gelöst (Gegenprobe 79).

        WARUM. Bis Gegenprobe 79 rechnete der 1D-Pfad den Spaltfilm als
        Kolben: Škvor-Widerstand mit ALLEN Bohrungen als Senken vor den
        Shunts. Zwei Fehler steckten darin. (1) Antriebskonvention: Škvor
        gilt für gleichförmige Geschwindigkeit; die Membran schwingt aber
        in ihrer Grundmode, und der Druck wirkt auf sie mit dem Gewicht φ
        (Faktor S·∫φ²/(∫φ)², Parabel 4/3; dazu die Randumgehung bei
        a_bp < a_mem). (2) Durchfluss gegen Aufnahme: zum Port führen nur
        die Durchgangslöcher, Sacklöcher sind Sackgassen. Das 2D-Feld
        trennt beides seit Gegenprobe 29/30, der 1D-Pfad nicht — an der K67
        war sein Filmwiderstand dadurch um den Faktor 3,2 zu klein, die
        interne Laufzeit 16 % zu kurz.

        GLEICHUNG (wie _gap_field_2port, homogen):
            K·∇²p − y·p = −v(r) − g·p_rück,  r_post < r < a_bp,
        K = Filmleitwert K_f(ω), y = jω·c_Spalt + y_Sack + g (je Fläche),
        g = n_th/S_el/(Z_core + B(q_th)/(πK) + ΔZ) zum Port, y_Sack mit
        der Aufnahmezelle aller Senken; v = φ·U/∫φ dA (Grundmode).
        Ränder: Pfostenwand flussfrei (r_post > 0) bzw. regulär; am
        Plattenrand dicht mit dem Umgehungsfluss (1 − f_in)·U oder, mit
        Randspalt, der Randknoten an der Schlitzleitung.

        LÖSUNG je Formstück (φ = d0 + d1·r² + d2·ln r):
            p = P0 + P1·r² + P2·ln r + A·I0(λr) + B·K0(λr),  λ² = y/K,
        P1 = c1/y, P2 = c2/y, P0 = (c0 + 4K·P1 + g·p_rück)/y; A, B aus
        Rand- und Stetigkeitsbedingungen. Die Projektionen ∫p dA und
        ∫p·φ dA folgen ohne Quadratur aus der Gleichung selbst und der
        Greenschen Identität (∇²φ = 4·d1):
            y·∫p dA   = K·2π[r·p'] + ∫v dA + g·p_rück·S,
            y·∫pφ dA  = K·(2π[r(φp' − pφ')] + 4d1·∫p dA) + ∫vφ dA
                        + g·p_rück·∫φ dA.
        Extraktion (α, β, γ, δ) und Kettenmatrix wie im 2D-Feld.

        GRENZEN. Lochlage (Lochkreise, Raster), örtlicher Spalt
        (statische Durchbiegung, Freistich) und Mittelloch kennt nur das
        2D-Feld; hier zählen Anzahl, Durchmesser und Tiefe der Bohrungen.
        Mit 2D bei gleichverteilten Löchern und Spalt h (ohne Durch-
        biegung und Freistich) stimmt diese Lösung bis auf den Gitter-
        fehler O(dr²) überein (Gegenprobe 79).

        Rückgabe: (2,2,N)-Kettenmatrix Membran -> Port wie
        _gap_field_2port. Ohne Durchgangslöcher und Randspalt ist der Port
        blockiert: dann ein Shunt mit der Eingangsimpedanz α."""
        from scipy.special import ive, kve
        omega = np.atleast_1d(np.asarray(omega, dtype=float))
        Nf = omega.size
        h = float(h_film)
        r0, a = self.r_post, self.a_bp
        S_el = np.pi * (a * a - r0 * r0)

        a_v = 0.5 * h * np.sqrt(1j * omega * RHO0 / MU_AIR)
        K = h / (1j * omega * RHO0) * (1.0 - np.tanh(a_v) / a_v)
        a_t = a_v * np.sqrt(PRANDTL)
        n_poly = GAMMA / (1.0 + (GAMMA - 1.0) * np.tanh(a_t) / a_t)
        y = 1j * omega * h / (n_poly * P_ATM)

        # Lochleitwerte je Fläche (Formeln des 2D-Felds bei Dichte 1/S_el)
        n_wells = self.n_th + self.n_bh
        r_well_th = self.r_bh if self.stepped else self.r_th
        Z_core, Z_stub = self._lochzweige(omega, vorn)
        g = np.zeros(Nf, dtype=complex)
        if self.n_th > 0:
            dZ_th = self._muendung_spalt(
                omega, r_well_th, h, self._q_zelle(self.n_th, r_well_th))
            g = (self.n_th / S_el
                 / (Z_core + self._zell_B(self.n_th, r_well_th)
                    / (np.pi * K) + dZ_th))
            if self.stepped:
                y = y + (self.n_th / S_el
                         / (Z_stub + self._zell_B(n_wells, self.r_bh)
                            / (np.pi * K) + dZ_th))
        if self.n_bh > 0:
            dZ_bh = self._muendung_spalt(
                omega, self.r_bh, h, self._q_zelle(n_wells, self.r_bh))
            y = y + (self.n_bh / S_el
                     / (Z_stub + self._zell_B(n_wells, self.r_bh)
                        / (np.pi * K) + dZ_bh))
        y = y + g

        ring_open = self.ring_vent_w > 0.0
        if ring_open:
            T_line = self._slit_line_abcd(
                omega, self.ring_vent_w, 2.0 * np.pi * a, self.ring_vent_L)
            A_l, B_l, D_l = T_line[0, 0], T_line[0, 1], T_line[1, 1]

        stuecke = self._membran_form_stuecke()
        integ = [self._form_integrale(*s) for s in stuecke]
        S_phi = float(sum(i1 for i1, _ in integ))
        S_phi_tot = max(self.S_eff_mem, S_phi)
        S_out = S_phi_tot - S_phi
        q_by = 1.0 - S_phi / S_phi_tot
        M = len(stuecke)
        lam = np.sqrt(y / K)
        lam = np.where(lam.real < 0.0, -lam, lam)

        def basis(r, ra, rb):
            """Î, Î', K̂, K̂' bei r (Î = I0(λr)/I0(λ·rb), K̂ = K0(λr)/
            K0(λ·ra); K̂ ≡ 0, wenn das Stück bei r = 0 beginnt)."""
            z, zb = lam * r, lam * rb
            e = np.exp(lam.real * (r - rb))
            I0 = ive(0, z) / ive(0, zb) * e
            I1 = lam * ive(1, z) / ive(0, zb) * e
            if ra <= 0.0:
                zero = np.zeros_like(I0)
                return I0, I1, zero, zero
            za = lam * ra
            ek = np.exp(-lam * (r - ra))
            K0 = kve(0, z) / kve(0, za) * ek
            K1 = -lam * kve(1, z) / kve(0, za) * ek
            return I0, I1, K0, K1

        werte = {}
        for ra, rb, *_ in stuecke:
            for r in (ra, rb):
                werte[(ra, rb, r)] = basis(r, ra, rb)

        def loesen(U, p_r):
            """Koeffizienten (A_j, B_j) und Partikulärteile je Stück für
            Membranfluss U und Portdruck p_r (je Frequenz)."""
            sig = U / S_phi_tot
            part = []
            for ra, rb, d0, d1, d2 in stuecke:
                c0, c1, c2 = sig * d0, sig * d1, sig * d2
                P1 = c1 / y
                P2 = c2 / y * np.ones(Nf)
                P0 = (c0 + 4.0 * K * P1 + g * p_r) / y
                part.append((P0, P1, P2))

            def pp(j, r):
                """Partikulärer Druck und Ableitung im Stück j bei r."""
                P0, P1, P2 = part[j]
                if r <= 0.0:
                    return P0, 0.0 * P0
                return (P0 + P1 * r * r + P2 * np.log(r),
                        2.0 * P1 * r + P2 / r)

            n = 2 * M
            Mat = np.zeros((Nf, n, n), dtype=complex)
            rhs = np.zeros((Nf, n), dtype=complex)
            zeile = 0
            ra0, rb0 = stuecke[0][:2]
            if ra0 <= 0.0:
                Mat[:, zeile, 1] = 1.0                    # kein K0 bei r = 0
            else:
                I0, I1, K0, K1 = werte[(ra0, rb0, ra0)]
                Mat[:, zeile, 0], Mat[:, zeile, 1] = I1, K1
                rhs[:, zeile] = -pp(0, ra0)[1]            # flussfreie Wand
            zeile += 1
            for j in range(M - 1):
                ra, rb = stuecke[j][:2]
                ra2, rb2 = stuecke[j + 1][:2]
                Ia = werte[(ra, rb, rb)]
                Ib = werte[(ra2, rb2, ra2)]
                p_a, dp_a = pp(j, rb)
                p_b, dp_b = pp(j + 1, ra2)
                # Stetigkeit von p (Î, K̂) und p' (Î', K̂')
                for k, (s_a, s_b) in enumerate(((p_a, p_b), (dp_a, dp_b))):
                    Mat[:, zeile, 2 * j] = Ia[k]
                    Mat[:, zeile, 2 * j + 1] = Ia[k + 2]
                    Mat[:, zeile, 2 * j + 2] = -Ib[k]
                    Mat[:, zeile, 2 * j + 3] = -Ib[k + 2]
                    rhs[:, zeile] = s_b - s_a
                    zeile += 1
            raM, rbM = stuecke[-1][:2]
            I0, I1, K0, K1 = werte[(raM, rbM, rbM)]
            pM, dpM = pp(M - 1, rbM)
            if not ring_open:
                # dichter Rand: K·p'(a)·2πa = Umgehungsfluss (Zustrom)
                Mat[:, zeile, n - 2] = K * I1
                Mat[:, zeile, n - 1] = K * K1
                rhs[:, zeile] = q_by * U / (2.0 * np.pi * a) - K * dpM
            else:
                # Randknoten: Filmabfluss + Umgehung = Leitungszufluss
                #   −2πa·K·p'(a) + q_by·U = (D/B)·p(a) − p_r/B
                w = 2.0 * np.pi * a * K
                Mat[:, zeile, n - 2] = -w * I1 - D_l / B_l * I0
                Mat[:, zeile, n - 1] = -w * K1 - D_l / B_l * K0
                rhs[:, zeile] = (w * dpM + D_l / B_l * pM - q_by * U
                                 - p_r / B_l)
            x = np.linalg.solve(Mat, rhs[..., None])[..., 0]

            # Projektionen über die Greensche Identität
            int_p = np.zeros(Nf, dtype=complex)
            int_pphi = np.zeros(Nf, dtype=complex)
            for j, ((ra, rb, d0, d1, d2), (i1, i2)) in enumerate(
                    zip(stuecke, integ)):
                A_j, B_j = x[:, 2 * j], x[:, 2 * j + 1]
                rand = {}
                for r in (ra, rb):
                    I0, I1, K0, K1 = werte[(ra, rb, r)]
                    p_p, dp_p = pp(j, r)
                    p = p_p + A_j * I0 + B_j * K0
                    dp = dp_p + A_j * I1 + B_j * K1
                    if r <= 0.0:
                        phi, dphi = d0, 0.0
                    else:
                        phi = d0 + d1 * r * r + d2 * np.log(r)
                        dphi = 2.0 * d1 * r + d2 / r
                    rand[r] = (p, r * dp, r * (phi * dp - p * dphi))
                S_j = np.pi * (rb * rb - ra * ra)
                ip = (K * 2.0 * np.pi * (rand[rb][1] - rand[ra][1])
                      + sig * i1 + g * p_r * S_j) / y
                ipf = (K * (2.0 * np.pi * (rand[rb][2] - rand[ra][2])
                            + 4.0 * d1 * ip)
                       + sig * i2 + g * p_r * i1) / y
                int_p = int_p + ip
                int_pphi = int_pphi + ipf
            p_rand = rand[rb][0]
            return int_p, int_pphi, p_rand

        ip_a, ipf_a, pe_a = loesen(np.ones(Nf), np.zeros(Nf))
        alpha = (ipf_a + S_out * pe_a) / S_phi_tot
        if self.n_th == 0 and not ring_open:
            # Port blockiert: nur die Eingangsimpedanz zählt
            T = np.zeros((2, 2, Nf), dtype=complex)
            T[0, 0] = T[1, 1] = 1.0
            T[1, 0] = 1.0 / alpha
            return T
        ip_b, ipf_b, pe_b = loesen(np.zeros(Nf), np.ones(Nf))
        beta = (ipf_b + S_out * pe_b) / S_phi_tot
        gamma = g * ip_a
        delta = g * (ip_b - S_el)
        if ring_open:
            gamma = gamma + pe_a / B_l
            delta = delta + pe_b / B_l - A_l / B_l
        T = np.empty((2, 2, Nf), dtype=complex)
        T[0, 0] = beta - alpha * delta / gamma
        T[0, 1] = alpha / gamma
        T[1, 0] = -delta / gamma
        T[1, 1] = 1.0 / gamma
        return T

    def _gap_field_2port(self, omega, h_film=None, sag_w0=0.0, vorn=False):
        """Zweitor des Luftspalts aus der modifizierten Reynolds-Gleichung.

        ``h_film``: nominelle Spalthöhe (Standard: Luftspalt h_gap).
        ``sag_w0``: statische Mittendurchbiegung der polarisierten
        Membran. Der Film sieht dann das ÖRTLICHE Spaltprofil
        h(r) = h_film − sag_w0·φ(r) statt des Flächenmittels — wegen der
        h³-Abhängigkeit wirkt die zentrale Verengung überproportional,
        die Bias-Kopplung an die Richtcharakteristik wird damit
        quantitativ statt gemittelt. sag_w0 = 0 reproduziert exakt den
        Bestand (unpolarisierte Seite / Dual-Architektur mit w0 = 0).

        MODIFIZIERTE REYNOLDS-GLEICHUNG (2D-Feldmodell)
        -----------------------------------------------
        Statt eines einzelnen Lumped-Widerstands wird das Druckfeld p(r)
        im dünnen Spalt als Feldgleichung gelöst (Homentcovschi & Miles,
        JASA 116, 2004; Bao et al.). Axialsymmetrisch, mit über die
        Elektrode homogenisierten Löchern:

            ∇·[(h³/12μ) ∇p] - Y(r)·p = -v(r) + g_h(r)·p_rear

        Bilanz je Ringzelle (Finite-Volumen):
          * laterale Filmströmung: frequenzabhängiger Leitwert je Breite
                K_f(ω) = h/(jωρ0) · [1 − tanh(α_v)/α_v],
                α_v = (h/2)·sqrt(jωρ0/μ)
            (Schlitz-Pendant der Zwikker–Kosten-Lösung: für ω→0 die
            Poiseuille-Leitung h³/(12μ), bei hohen Frequenzen dominiert
            die TRÄGHEIT der Spaltluft — bei 25 kHz/60 µm beträgt der
            Unterschied Faktor ~4 mit −73° Phase)
          * Speicherung im Spaltvolumen mit thermischer Relaxation:
                c_gap(ω) = h/(n_p(ω)·P_atm),
                n_p = γ / [1 + (γ−1)·tanh(α_t)/α_t],  α_t = α_v·sqrt(Pr)
            (polytroper Übergang isotherm -> adiabatisch, Tijdeman/LRF)
          * Blindlöcher: LOKALE Admittanz y_bh (Rohr + adiab. Nachgiebig-
            keit), koppeln NICHT zur Rückseite
          * Durchgangslöcher: Admittanz g_h, koppeln zum rückwärtigen Port
            (Druckdifferenz p - p_rear)
          * Membran treibt mit der Modenform v(r) = φ(r)·U/∫φ dA, wobei
            ∫φ dA über die GANZE Membran läuft — der außerhalb der Platte
            erzeugte Anteil umgeht den Film über den Rand (s. u.,
            RANDUMGEHUNG)

        ZELL-ENGSTELLENWIDERSTAND: die axialsymmetrische Homogenisierung
        kann die azimutale Strömungskonvergenz zu den DISKRETEN Löchern
        nicht auflösen (Validierung: ohne Korrektur fehlen ~99 % des
        Škvor-Widerstands im Grenzfall dichter Löcher). Nach dem Zellen-
        ansatz der modifizierten Reynolds-Gleichung (Bao; Homentcovschi &
        Miles) erhält deshalb jede Bohrung den Engstellenwiderstand ihrer
        Zelle in Serie:
                R_cell(ω) = B(q_c) / (π·K_f(ω)),
                q_c = (n_th + n_bh)·r_loch² / a_bp²
        (B = Škvor-Zellfunktion; alle Bohrungen teilen sich die Zellen).
        Damit reproduziert das Feldmodell im Grenzfall dichter, gleich-
        verteilter Löcher exakt das Škvor-Ergebnis, und bei spärlichen
        oder ringförmig sitzenden Löchern kommt die im Gitter aufgelöste
        plattenweite Ausbreitung additiv hinzu.

        LOCHKREISE (Gegenprobe 60): explizite Lochkreise laufen seitdem
        nicht mehr über Gaußband und Zellterm — das überschätzte den
        Filmwiderstand großer Löcher um bis zu 70 % —, sondern als exakte
        Makroelemente mit eigenen Lochknoten (s. _lochband_makro,
        _gap_field_makro); Dichte und Zellterm gelten dann nur noch für
        die gleichverteilten Anteile. _RING_MAKRO = False stellt den
        alten Weg her.

        Der entscheidende Fortschritt gegenüber dem 1D-Modell: der
        Nachgiebigkeits-Rückweg (Spaltvolumen + Blindlöcher, überall lokal)
        und der Rückkopplungsweg (nur durch die wenigen Durchgangslöcher)
        sehen UNTERSCHIEDLICHE Widerstände — im 1D-Lumped teilen sie sich
        einen einzigen R_gap. Bei wenigen, engen Durchgangslöchern
        (Braunmühl-Weber-Platten) überschätzt 1D deshalb die interne
        Übertragung; das Feldmodell erfasst zudem den radialen Druckaufbau.

        Das Zweitor wird durch zwei Feldlösungen extrahiert (Membran treibt
        bei kurzgeschlossenem Rückport / Rückport treibt bei ruhender
        Membran) und ist per Konstruktion reziprok (det T = 1). Rückgabe
        als (2,2,N)-Kettenmatrix in Richtung Membran -> Außen, gleiche
        Konvention wie :meth:`_backplate_gap_abcd`.
        """
        omega = np.atleast_1d(np.asarray(omega, dtype=float))
        Nf = omega.size
        S_el = self._fld_S_elec

        A = self._fld_area                               # (N,)
        phi = self._fld_phi
        Sphi = self._fld_Sphi
        N = self._fld_N
        dens_th = self._fld_dens_th                       # Σ dens·A = 1
        dens_bh = self._fld_dens_bh

        # Filmleitwert mit viskoser Trägheit und polytrope Kompressibilität
        # (s. Docstring); beide sind komplex und frequenzabhängig.
        # CLEARANCE-RING: Zellen im Freistich haben lokal den tieferen
        # Spalt h + Tiefe -> zellweise Leitwerte/Nachgiebigkeiten; liegen
        # Loch-Mündungen im Relief, wird deren Zell-Engstelle mit dem
        # dortigen (größeren) Filmleitwert gerechnet.
        h = self.h_gap if h_film is None else h_film

        def _film_props(h_loc):
            a_v = 0.5 * h_loc * np.sqrt(1j * omega * RHO0 / MU_AIR)
            K = h_loc / (1j * omega * RHO0) * (1.0 - np.tanh(a_v) / a_v)
            a_t = a_v * np.sqrt(PRANDTL)
            n_poly = GAMMA / (1.0 + (GAMMA - 1.0) * np.tanh(a_t) / a_t)
            return K, h_loc / (n_poly * P_ATM)

        K_f, c_gap = _film_props(h)                      # (Nf,) nominal
        # Örtliches Spaltprofil: statische Durchbiegung (h³-Wirkung!)
        # plus Clearance-Ring-Relief; sag_w0 = 0 und Relief 0 -> Bestand.
        # (Form der statischen Auslenkung: seit Gegenprobe 49 die EXAKTE
        # Lösung, auf ihr Maximum normiert; sag_w0 skaliert sie)
        shape = self._fld_sag_shape
        h_cell = np.maximum(h - sag_w0 * shape + self._clr_relief, 0.05 * h)
        if sag_w0 > 0.0 or np.any(self._clr_relief > 0.0):
            sq = np.sqrt(1j * omega * RHO0 / MU_AIR)
            a_v2 = 0.5 * h_cell[None, :] * sq[:, None]          # (Nf, N)
            K_cell = (h_cell[None, :] / (1j * omega[:, None] * RHO0)
                      * (1.0 - np.tanh(a_v2) / a_v2))
            a_t2 = a_v2 * np.sqrt(PRANDTL)
            n_p2 = GAMMA / (1.0 + (GAMMA - 1.0) * np.tanh(a_t2) / a_t2)
            c_cell = h_cell[None, :] / (n_p2 * P_ATM)
            K_face = np.empty((Nf, N + 1), dtype=complex)
            K_face[:, 0] = K_cell[:, 0]
            K_face[:, N] = K_cell[:, -1]
            K_face[:, 1:N] = 0.5 * (K_cell[:, :-1] + K_cell[:, 1:])
            # Loch-Eintritts-Engstellen am ÖRTLICHEN Spalt der Mündungen:
            # der Freistich je Zelle (Gegenprobe 69 — bis dahin entlastete
            # ein Flag ALLE Mündungen, sobald eine im Relief lag), dazu die
            # statische Durchbiegung am dichte-gewichteten Lochort.
            def _mean_phi(dens):
                w = dens * A
                s = float(np.sum(w))
                return float(np.sum(shape * w)) / s if s > 0.0 else 0.0

            h_e_th = np.maximum(h - sag_w0 * _mean_phi(dens_th)
                                + self._clr_relief, 0.05 * h)
            h_e_bh = np.maximum(h - sag_w0 * _mean_phi(dens_bh)
                                + self._clr_relief, 0.05 * h)

            def _K_zellen(h_arr):
                a_ = 0.5 * h_arr[None, :] * sq[:, None]
                return (h_arr[None, :] / (1j * omega[:, None] * RHO0)
                        * (1.0 - np.tanh(a_) / a_))
            K_entry_th = _K_zellen(h_e_th)                  # (Nf, N)
            K_entry_bh = _K_zellen(h_e_bh)
            # Lochkreise (Makroelement): Spalt am Ort des Kreises
            h_ring = np.maximum(h - sag_w0 * shape + self._clr_relief,
                                0.05 * h)
        else:
            K_cell = np.broadcast_to(K_f[:, None], (Nf, N))
            c_cell = np.broadcast_to(c_gap[:, None], (Nf, N))
            K_face = np.broadcast_to(K_f[:, None], (Nf, N + 1))
            K_entry_th = K_entry_bh = K_cell
            h_e_th = h_e_bh = h_ring = np.full(N, h)
        y_ring = np.zeros(Nf, dtype=complex)
        if self._clr_stub_cell is not None:
            r_cst = 0.5 * self.clearance_ring_diameter
            C_st = (2.0 * np.pi * r_cst * self.clearance_ring_width
                    * self.clearance_ring_depth / (GAMMA * P_ATM))
            R_st = (12.0 * MU_AIR * self.clearance_ring_depth
                    / (2.0 * np.pi * r_cst
                       * self.clearance_ring_width**3) / 3.0)
            y_ring = 1.0 / (R_st + 1.0 / (1j * omega * C_st))

        # Zell-Engstellenwiderstand je Bohrung (Škvor-Zellfunktion, alle
        # Bohrungen teilen sich die Zellen; q_c >= 1 -> Löcher berühren
        # sich, keine Engstelle mehr)
        n_wells = self.n_th + self.n_bh
        _B_of = self._zell_B

        def _cell_B(r_hole):
            """AUFNAHME (Verdrängungsströmung): ALLE Bohrungen sind Senken
            — die Spaltluft läuft zur nächstgelegenen, gleich welcher Art.
            Gilt für die Blindloch- und Senkungs-Shunts."""
            return _B_of(n_wells, r_hole)

        def _cell_B_flow(r_hole):
            """DURCHFLUSS zur Rückseite: nur die DURCHGANGSLÖCHER zählen.

            Blindlöcher sind SACKGASSEN — sie nehmen Luft auf (Nachgiebig-
            keit), bieten aber keinen Weg nach hinten. Die azimutale
            Zuströmung zum nächsten DURCHGANGSloch läuft deshalb über
            deutlich größere Zellen als die Verdrängungsströmung: die
            Zellfunktion des Durchflusses ist mit ``n_th`` zu bilden, nicht
            mit ``n_th + n_bh``. Bis Gegenprobe 29 galt hier derselbe
            B-Wert wie für die Aufnahme, wodurch der Zugang zur Rückseite
            zu leicht war und die interne Laufzeit des Nieren-Phasen-
            schiebers zu kurz ausfiel (Gegenprobe 30).

            Die Škvor-DÄMPFUNG (``R_A_gap``) bleibt unverändert über alle
            Senken gebildet — dort ist jede Bohrung ein gültiges Ziel.
            """
            return _B_of(self.n_th, r_hole)

        # pro-Loch-Impedanzen (vektorisiert über omega); die Lochleitwerte
        # werden über die radialen Dichten dens_th/dens_bh verteilt.
        # Mündungskorrekturen: die filmseitige Ausbreitung übernimmt der
        # Zell-Engstellenwiderstand R_cell — die Flansch-Mündungsmasse
        # 0.85·r wird deshalb nur EINSEITIG (Portseite) angesetzt; für
        # Blindlöcher (Öffnung nur zum Film) entfällt sie ganz.
        # STUFENBOHRUNG: enges Rohr nur über die Restdicke, innere Mündung
        # mit Karal-Stufenfaktor; die filmseitige Zelle sieht die WEITE
        # Senkungsöffnung, deren Volumen zusätzlich (auf der Durchgangs-
        # dichte) wie ein Blindloch shuntet.
        r_well_th = self.r_bh if self.stepped else self.r_th
        Z_core, Z_stub1 = self._lochzweige(omega, vorn)
        # SPALT-MÜNDUNG (Gegenprobe 67): die Umlenkung Film -> Bohrung am
        # örtlichen Spalt der Mündungen, in Serie zu jedem Lochzweig (wie
        # der Zellterm; die Stufenbohrung trägt sie, wie ihn, in beiden
        # Zweigen der weiten Senkungsöffnung). Zelle wie im Zellterm:
        # Durchfluss mit den Durchgangslöchern, Aufnahme mit allen Senken.
        # Je Zelle (gleichverteilte Löcher, örtlicher Spalt) und je
        # Lochkreis (Makroelement, Spalt am Kreis).
        def _dZ_zellen(r_m, h_arr, q):
            out = np.empty((Nf, N), dtype=complex)
            for hv in np.unique(h_arr):
                out[:, h_arr == hv] = self._muendung_spalt(
                    omega, r_m, float(hv), q)[:, None]
            return out

        q_th = self._q_zelle(self.n_th, r_well_th)
        q_bh = self._q_zelle(n_wells, self.r_bh)
        Zc_ = Z_core[:, None] if Z_core is not None else None
        Zs_ = Z_stub1[:, None] if Z_stub1 is not None else None
        makro = self._RING_MAKRO and bool(self._fld_bands)
        if makro:
            # LOCHKREISE ALS MAKROELEMENTE (Gegenprobe 60): die Lochkreise
            # hängen mit eigenen Lochknoten an ihren Bändern (s. unten);
            # als Senkendichte bleiben nur die gleichverteilten Anteile,
            # mit der Škvor-Zelle IHRER Anzahl — ohne Lochkreise wäre das
            # exakt die bisherige Form.
            n_uni_th = sum(c for c, r in self._th_rings
                           if r is None and c > 0)
            n_uni_bh = sum(c for c, r in self._bh_rings
                           if r is None and c > 0)
            # (Zellen ganz im Mittelloch tragen keine Senken)
            live = (self._fld_cell_merged < 0).astype(float)
            dens_u = live / float(np.sum(live * A))
            g_u = np.zeros(Nf, dtype=complex)
            y_u = np.zeros(Nf, dtype=complex)
            g_u = np.zeros((Nf, N), dtype=complex)
            y_u = np.zeros((Nf, N), dtype=complex)
            if n_uni_th > 0:
                dZ_th = _dZ_zellen(r_well_th, h_e_th, q_th)
                g_u = n_uni_th / (Zc_ + _B_of(n_uni_th, r_well_th)
                                  / (np.pi * K_entry_th) + dZ_th)
                if self.stepped:
                    y_u = y_u + n_uni_th / (
                        Zs_ + _B_of(n_uni_th + n_uni_bh, self.r_bh)
                        / (np.pi * K_entry_th) + dZ_th)
            if n_uni_bh > 0:
                dZ_bh = _dZ_zellen(self.r_bh, h_e_bh, q_bh)
                y_u = y_u + n_uni_bh / (
                    Zs_ + _B_of(n_uni_th + n_uni_bh, self.r_bh)
                    / (np.pi * K_entry_bh) + dZ_bh)
            G_h = g_u * dens_u[None, :]
            Y_bh = y_u * dens_u[None, :]
        else:
            # Leitwerte je Zelle (örtlicher Spalt der Mündungen)
            dZ_th = (_dZ_zellen(r_well_th, h_e_th, q_th)
                     if self.n_th > 0 else 0.0)
            dZ_bh = (_dZ_zellen(self.r_bh, h_e_bh, q_bh)
                     if self.n_bh > 0 else 0.0)
            G_h = (self.n_th * dens_th[None, :]
                   / (Zc_ + _cell_B_flow(r_well_th) / (np.pi * K_entry_th)
                      + dZ_th)
                   if self.n_th > 0 else np.zeros((Nf, N), dtype=complex))
            Y_bh = np.zeros((Nf, N), dtype=complex)
            if self.n_bh > 0:
                Y_bh = Y_bh + self.n_bh * dens_bh[None, :] / (
                    Zs_ + _cell_B(self.r_bh) / (np.pi * K_entry_bh) + dZ_bh)
            if self.stepped:
                # Senkungsvolumina der Stufenbohrungen (sitzen auf dens_th)
                Y_bh = Y_bh + self.n_th * dens_th[None, :] / (
                    Zs_ + _cell_B(self.r_bh) / (np.pi * K_entry_th) + dZ_th)

        # RANDSPALT (B&K): der Filmrand bei r = a_bp ist nicht mehr dicht.
        # Eine ZUSÄTZLICHE Unbekannte p_rand (Randdruck am Plattenumfang)
        # hängt tridiagonal an der äußersten Zelle: Randflächen-Leitwert
        #     G_rand = K_rand · (2π·a_bp)/(dr/2) = 4π·N·K_rand
        # (Umfang durch halbe Zellbreite), und von dort führt die
        # Schlitzleitung des Ringkanals zum SELBEN rückwärtigen Port wie
        # die Durchgangslöcher (Y-Parameter der Leitung, det T = 1). Die
        # Bandstruktur (1,1) bleibt erhalten.
        ring_open = self.ring_vent_w > 0.0
        if ring_open:
            T_line = self._slit_line_abcd(
                omega, self.ring_vent_w, 2.0 * np.pi * self.a_bp,
                self.ring_vent_L)
            A_l, B_l = T_line[0, 0], T_line[0, 1]
            D_l = T_line[1, 1]
        # ------------------------------------------------------------------
        # RANDUMGEHUNG (a_bp < a_mem): die Membran erzeugt ihren Volumenfluss
        # über ihrer GANZEN Fläche, der Quetschfilm liegt aber nur unter der
        # Backplate. Der außerhalb erzeugte Anteil läuft NICHT unter die
        # Platte — er tritt über den Ringraum zwischen Plattenrand und
        # Membraneinspannung ein, der um die Absatztiefe (B&K: 0.3 mm gegen
        # 21 µm Spalt) tiefer ist und dessen Schmierwiderstand deshalb um
        # (h/h_ring)³ ~ 1e-4 kleiner ist. Er wird am FILMRAND eingespeist;
        # umgekehrt sieht die Membran dort den Randdruck statt des
        # Filmdrucks. Mit φ = 1 − r²/a_mem² ist der Flussanteil ÜBER der
        # Platte geschlossen bekannt:
        #     f_in = ∫_0^a_bp φ dA / ∫_0^a_mem φ dA = u·(2 − u),
        #     u = (a_bp/a_mem)²,
        # und für einen quasi drucklosen Rand skaliert die Filmimpedanz
        # exakt mit f_in² (Quelle UND Projektion schrumpfen). Gegenprobe 37
        # hält die lochfreie Platte gegen die geschlossene Form, Gegenprobe
        # 38 die ganze Kette gegen zwei gemessene B&K-Kapseln.
        # a_bp >= a_mem -> f_in = 1, q_by = 0: Bestand.
        Sphi_tot = max(self.S_eff_mem, Sphi)
        f_in = Sphi / Sphi_tot
        q_by = 1.0 - f_in                                 # Umgehungsfluss
        S_out = Sphi_tot - Sphi                           # Modengewicht außen
        src_a = phi * A / Sphi_tot                        # Membran treibt (U=1)
        if makro:
            return self._gap_field_makro(
                omega, K_cell, K_face, c_cell, G_h, Y_bh, y_ring,
                Z_core, Z_stub1, [
                    self._muendung_spalt(
                        omega, G["r"],
                        float(h_ring[int(np.argmin(np.abs(
                            self._fld_r_c - (0.0 if G["mitte"]
                                             else G["R"]))))]),
                        q_th if G["typ"] == "th" else q_bh)
                    for G in self._fld_ring_groups],
                Sphi_tot, S_out, q_by,
                (A_l, B_l, D_l) if ring_open else None)
        # Randdruck aus der äußersten Zellmitte: p(a) = p_N + p'(a)·dr/2
        rand_dp = (self.a_bp - self._fld_r_c[-1]) / (2.0 * np.pi * self.a_bp)
        T = np.empty((2, 2, Nf), dtype=complex)
        M_sys = N + 1 if ring_open else N
        ab = np.zeros((3, M_sys), dtype=complex)
        gg = self._fld_gface_geom
        for f in range(Nf):
            Gface = gg * K_face[f]                        # (N+1,) komplex
            ab[0, 1:N] = -Gface[1:N]                      # Superdiagonale
            ab[2, :N - 1] = -Gface[1:N]                   # Subdiagonale
            g_h = G_h[f]                                  # (N,) verteilt
            y_bh = Y_bh[f]
            Y = 1j * omega[f] * c_cell[f] + y_bh + g_h
            if self._clr_stub_cell is not None:
                Y[self._clr_stub_cell] += (y_ring[f]
                                           / A[self._clr_stub_cell])
            ab[1, :N] = Gface[:N] + Gface[1:N + 1] + Y * A
            rhs = np.zeros((M_sys, 2), dtype=complex)
            rhs[:N, 0] = src_a
            rhs[:N, 1] = g_h * A
            if q_by > 0.0 and not ring_open:
                # kein Randspalt: der Ringraum ist eine Sackgasse, die nur
                # über den Filmrand entleert -> Eintritt in die äußerste Zelle
                rhs[N - 1, 0] += q_by
            if ring_open:
                G_edge = self._fld_gedge_geom * K_face[f, N]
                ab[1, N - 1] += G_edge
                ab[0, N] = -G_edge                        # Zelle N-1 <-> Rand
                ab[2, N - 1] = -G_edge
                # Randknoten: Filmzustrom + Leitungs-Y11 (= D/B)
                ab[1, N] = G_edge + D_l[f] / B_l[f]
                # Rückport treibt (Fall b): -Y12·p_rück = +1/B
                rhs[N, 1] = 1.0 / B_l[f]
                rhs[N, 0] = q_by              # Umgehung in den Randknoten
            sol = _solve_banded((1, 1), ab, rhs)
            p_a, p_b = sol[:N, 0], sol[:N, 1]
            # Druck im Ringraum außerhalb der Platte = Randdruck. Ohne
            # Randspalt liegt er eine halbe Zelle hinter der äußersten
            # Zellmitte; der Umgehungsfluss setzt dort den Gradienten
            # K·p'(a) = q_by/(2π·a_bp). Bis Gegenprobe 79 stand hier der
            # Druck der Zellmitte — ein Fehler erster Ordnung in dr, bei
            # kleiner Platte (a_bp/a_mem = 0,6) 10 % in α bei N = 60.
            p_out_a = (sol[N, 0] if ring_open
                       else p_a[-1] + rand_dp * q_by / K_face[f, N])
            p_out_b = sol[N, 1] if ring_open else p_b[-1]
            alpha = (np.sum(p_a * phi * A) + S_out * p_out_a) / Sphi_tot
            beta = (np.sum(p_b * phi * A) + S_out * p_out_b) / Sphi_tot
            gamma = np.sum(g_h * A * p_a)
            delta = np.sum(g_h * A * (p_b - 1.0))
            if ring_open:
                # Ringfluss zum Rückport: q = p_rand/B − (A/B)·p_rück
                gamma = gamma + sol[N, 0] / B_l[f]
                delta = delta + sol[N, 1] / B_l[f] - A_l[f] / B_l[f]
            T[0, 0, f] = beta - alpha * delta / gamma
            T[0, 1, f] = alpha / gamma
            T[1, 0, f] = -delta / gamma
            T[1, 1, f] = 1.0 / gamma
        return T

    def _gap_field_makro(self, omega, K_cell, K_face, c_cell, G_h, Y_bh,
                         y_ring, Z_core, Z_stub1, dZ_grp, Sphi_tot, S_out,
                         q_by, line):
        """Zweitor des Spaltfilms mit Lochkreis-MAKROELEMENTEN (Gegenprobe
        60); Filmphysik, Randspalt, Randumgehung und Extraktion wie in
        :meth:`_gap_field_2port`.

        Knoten: die N Zellen, je Lochgruppe ein Lochknoten, mit Randspalt
        der Randknoten. Außerhalb der Bänder bleiben die FV-Flächen; in
        jedem Band ersetzt das Makroelement (s. _lochband_makro) alle
        Flächen, skaliert mit der Filmleitfähigkeit des Bandes
            K_b(ω) = Σ w_k·K_k(ω)/κ_k / Σ w_k
        (w = Filmfläche, κ = statisches Freistich-Verhältnis; ohne
        Freistich und Durchbiegung exakt K(ω)). Speicherung und Membran-
        quelle der Zellen laufen über ihre FILMfläche; die Membran über den
        Mündungen pumpt direkt in den Lochknoten und spürt dessen Druck.
        Durchgangslöcher führen mit n/Z_core zum Rückport (Stufenbohrung:
        Senkungsvolumen n/Z_stub als Nebenschluss), Sacklöcher mit n/Z_stub
        gegen Masse; dazu je Lochgruppe die Spalt-Mündung ihrer Öffnung
        am Spalt des Kreises (dZ_grp, Gegenproben 67, 69). Zellen ganz im Mittelloch sind an den Lochknoten
        gebunden. Dicht gelöst, blockweise über die Frequenzen.
        """
        N = self._fld_N
        A = self._fld_area
        A_f = self._fld_area_film
        phi = self._fld_phi
        grp = self._fld_ring_groups
        bands = self._fld_bands
        nG = len(grp)
        Nf = omega.size
        ring_open = line is not None
        E = N + nG                                       # Randknoten
        rand_dp = (self.a_bp - self._fld_r_c[-1]) / (2.0 * np.pi * self.a_bp)
        M = E + (1 if ring_open else 0)
        im_band = np.zeros(N + 1, dtype=bool)
        for b in bands:
            f1, f2 = b["faces"]
            im_band[f1:f2 + 1] = True
        fv = np.nonzero(~im_band[1:N])[0] + 1             # FV-Flächen
        edge_fv = ring_open and not any(b["rand"] for b in bands)
        merged = self._fld_cell_merged
        tot = np.nonzero(merged >= 0)[0]
        # Quelle = Projektion (reziprok): Filmfläche der Zellen, Lochfläche
        # der Gruppen, Ringraum außerhalb der Platte
        w_cell = phi * A_f / Sphi_tot
        w_grp = (self._fld_area_hole * phi[None, :]).sum(axis=1) / Sphi_tot
        y_rear = np.zeros((Nf, nG), dtype=complex)
        y_gnd = np.zeros((Nf, nG), dtype=complex)
        for gi, G in enumerate(grp):
            if G["typ"] == "th":
                y_rear[:, gi] = G["n"] / (Z_core + dZ_grp[gi])
                if self.stepped:
                    y_gnd[:, gi] = G["n"] / (Z_stub1 + dZ_grp[gi])
            else:
                y_gnd[:, gi] = G["n"] / (Z_stub1 + dZ_grp[gi])
        gidx = N + np.arange(nG)
        iz = np.arange(N)
        gg = self._fld_gface_geom
        T = np.empty((2, 2, Nf), dtype=complex)
        for s0 in range(0, Nf, 64):
            sl = slice(s0, min(s0 + 64, Nf))
            nc = sl.stop - s0
            om = omega[sl]
            Am = np.zeros((nc, M, M), dtype=complex)
            rhs = np.zeros((nc, M, 2), dtype=complex)
            Gf = gg[None, :] * K_face[sl]
            Am[:, fv - 1, fv - 1] += Gf[:, fv]
            Am[:, fv, fv] += Gf[:, fv]
            Am[:, fv - 1, fv] -= Gf[:, fv]
            Am[:, fv, fv - 1] -= Gf[:, fv]
            Yc = (1j * om[:, None] * c_cell[sl] * A_f[None, :]
                  + (G_h[sl] + Y_bh[sl]) * A[None, :])
            if self._clr_stub_cell is not None:
                Yc[:, self._clr_stub_cell] += y_ring[sl]
            Am[:, iz, iz] += Yc
            for b in bands:
                w = b["w"]
                Kb = ((K_cell[sl][:, b["cells"]] * (w / b["kappa"])[None, :])
                      .sum(axis=1) / float(np.sum(w)))
                kn = b["knoten"]
                Am[:, kn[:, None], kn[None, :]] += (Kb[:, None, None]
                                                    * b["Y"][None, :, :])
            Am[:, gidx, gidx] += y_rear[sl] + y_gnd[sl]
            if ring_open:
                A_l, B_l, D_l = (v[sl] for v in line)
                if edge_fv:
                    Ge = self._fld_gedge_geom * K_face[sl, N]
                    Am[:, N - 1, N - 1] += Ge
                    Am[:, N - 1, E] -= Ge
                    Am[:, E, N - 1] -= Ge
                    Am[:, E, E] += Ge
                Am[:, E, E] += D_l / B_l
                rhs[:, E, 1] = 1.0 / B_l
                rhs[:, E, 0] = q_by
            elif q_by > 0.0:
                rhs[:, N - 1, 0] += q_by
            for k in tot:                                # p_Zelle = p_Loch
                Am[:, k, :] = 0.0
                Am[:, k, k] = 1.0
                Am[:, k, N + merged[k]] = -1.0
            rhs[:, :N, 0] += w_cell
            rhs[:, gidx, 0] += w_grp
            rhs[:, :N, 1] += G_h[sl] * A[None, :]
            rhs[:, gidx, 1] += y_rear[sl]
            sol = np.linalg.solve(Am, rhs)
            pa, pb = sol[..., 0], sol[..., 1]
            # Randdruck: halbe Zelle hinter der Zellmitte (s. _gap_field_2port)
            p_out_a = (pa[:, E] if ring_open
                       else pa[:, N - 1] + rand_dp * q_by / K_face[sl, N])
            p_out_b = pb[:, E] if ring_open else pb[:, N - 1]
            alpha = (pa[:, :N] @ w_cell + pa[:, gidx] @ w_grp
                     + S_out * p_out_a / Sphi_tot)
            beta = (pb[:, :N] @ w_cell + pb[:, gidx] @ w_grp
                    + S_out * p_out_b / Sphi_tot)
            gamma = ((G_h[sl] * A[None, :] * pa[:, :N]).sum(axis=1)
                     + (y_rear[sl] * pa[:, gidx]).sum(axis=1))
            delta = ((G_h[sl] * A[None, :] * (pb[:, :N] - 1.0)).sum(axis=1)
                     + (y_rear[sl] * (pb[:, gidx] - 1.0)).sum(axis=1))
            if ring_open:
                gamma = gamma + pa[:, E] / B_l
                delta = delta + pb[:, E] / B_l - A_l / B_l
            T[0, 0, sl] = beta - alpha * delta / gamma
            T[0, 1, sl] = alpha / gamma
            T[1, 0, sl] = -delta / gamma
            T[1, 1, sl] = 1.0 / gamma
        return T

    def _backplate_gap_abcd(self, omega, outside_to_membrane,
                            holes_radiate=False, polarized=False):
        """Kettenmatrix des Backplate/Luftspalt-Netzwerks.

        Topologie von der Membran aus gesehen:
            Membran --[Shunt: Blindlöcher]--[Serie: R_gap (Škvor)]--
            --[Shunt: C_gap]--[Serie: Durchgangslöcher]-- außen
        ``outside_to_membrane=True`` liefert die umgekehrte Kettenrichtung
        (für die vordere Backplate der Dual-Architektur).
        ``holes_radiate=True``: die Durchgangslöcher münden direkt ins
        Freifeld (keine rückwärtige Baugruppe) -> Strahlungswiderstand.
        ``polarized=True``: dieser Spalt gehört zur polarisierten Membran
        — es gilt der statisch verkleinerte Spalt h_gap_front (größerer
        Filmwiderstand, h³). Die Spalt-Nachgiebigkeit wird polytrop
        (isotherm -> adiabatisch) gerechnet, s. _film_compliance_Y.

        Sonderfall geschlossene Backplate (n_th = 0): kein Strömungspfad
        durch die Platte und keine laterale Škvor-Strömung — Spaltvolumen
        und Blindlöcher wirken als reine Shunt-Nachgiebigkeiten an der
        Membran; die Kette endet dahinter blockiert.
        """
        h_eff = self.h_gap_front if polarized else self.h_gap
        # vordere Backplate der 'dual'-Bauform: ihr Port ist das Schallfeld
        # vor der Kapsel (s. _portmuendung)
        vorn = self.architecture == "dual" and outside_to_membrane

        # 2D-Feldmodell: das komplette Spalt-/Lochnetzwerk kommt aus der
        # Reynolds-Feldlösung (sinnvoll, sobald es einen Durchflussweg
        # gibt: Löcher oder Randspalt). Die polarisierte Seite übergibt
        # Basis-Spalt + statische Mittendurchbiegung — das Feld sieht das
        # ÖRTLICHE Profil h(r) = h − w0·φ(r) statt des Flächenmittels.
        if self.squeeze_model == "2d" and (self.n_th > 0
                                           or self.ring_vent_w > 0.0):
            T = self._gap_field_2port(
                omega, h_film=self.h_gap,
                sag_w0=(self.w0_static if polarized else 0.0), vorn=vorn)
            if holes_radiate and self.n_th > 0:
                k = np.asarray(omega, float) / C_AIR
                S_holes = self.n_th * np.pi * self.r_th**2
                Z_rad = (RHO0 * C_AIR / S_holes) * np.minimum(
                    (k * self.r_th) ** 2 / 2.0, 1.0)
                T = self._mmul(T, self._abcd_series(Z_rad, omega))
            if outside_to_membrane:
                # Rückwärts-Durchlauf = Port-Tausch (s. _abcd_reverse) —
                # analog zu mats[::-1] im 1D-Pfad, NICHT die Inverse.
                T = self._abcd_reverse(T)
            return T

        # 1D-Pfad (und die geschlossene Platte beider Kettenmodelle): das
        # Spaltfeld bei gleichverteilten Löchern, geschlossen gelöst
        # (Gegenprobe 79). Abstrahlung der Bohrungen und Port-Tausch wie
        # beim 2D-Feld; ohne Port ist das Zweitor ein Shunt.
        if self._FILM_1D_FELD and _HAS_SCIPY:
            T = self._gap_feld_1d(omega, h_eff, vorn=vorn)
            if holes_radiate and self.n_th > 0:
                k = np.asarray(omega, float) / C_AIR
                S_holes = self.n_th * np.pi * self.r_th**2
                Z_rad = (RHO0 * C_AIR / S_holes) * np.minimum(
                    (k * self.r_th) ** 2 / 2.0, 1.0)
                T = self._mmul(T, self._abcd_series(Z_rad, omega))
            if outside_to_membrane:
                T = self._abcd_reverse(T)
            return T

        # Kolben-Kette mit Škvor-Widerstand (bis Gegenprobe 79; ohne SciPy
        # und für Vergleiche über _FILM_1D_FELD = False)
        Y_gap = self._film_compliance_Y(omega, h_eff, self.S_bp)
        mats = []  # Reihenfolge: Membranseite -> Außenseite
        if self.n_th == 0 and self.ring_vent_w > 0.0:
            # REIN RANDBELÜFTETE Platte (1D, B&K-Bauform): Blindloch-
            # Shunts an der Membran, Rand-Poiseuille R_edge·Φ(ω) als
            # Serienweg zum Rand, Spaltvolumen-Shunt, dann die
            # Schlitzleitung des Randspalts zum rückwärtigen Port.
            # (Löcher UND Randspalt zugleich gatet der Konstruktor auf
            # das 2D-/3D-Feldmodell.)
            if self.n_bh > 0:
                mats.append(self._abcd_shunt(
                    1.0 / self._blind_hole_impedance(omega, h_film=h_eff),
                    omega))
            mats.append(self._abcd_series(
                self._edge_R(h_eff) * self._film_R_dynamic(omega, h_eff),
                omega))
            mats.append(self._abcd_shunt(Y_gap, omega))
            mats.append(self._slit_line_abcd(
                omega, self.ring_vent_w, 2.0 * np.pi * self.a_bp,
                self.ring_vent_L))
            if outside_to_membrane:
                mats = mats[::-1]
            return reduce(self._mmul, mats)
        if self.n_th == 0:
            if self.n_bh > 0:
                mats.append(self._abcd_shunt(
                    1.0 / self._blind_hole_impedance(omega, h_film=h_eff),
                    omega))
            mats.append(self._abcd_shunt(Y_gap, omega))
            return reduce(self._mmul, mats)
        Z_holes = self._through_hole_impedance(omega, self.n_th,
                                               radiates=holes_radiate,
                                               vorn=vorn)
        # Spalt-Mündung (Gegenprobe 67) an der filmseitigen Öffnung: bei
        # Stufenbohrung die weite Senkung (vor deren Leitung), sonst die
        # Bohrung selbst; Zelle mit allen Senken wie Škvor
        r_mund = self.r_bh if self.stepped else self.r_th
        Z_mund = self._muendung_spalt(
            omega, r_mund, h_eff,
            self._q_zelle(self.n_th + self.n_bh, r_mund)) / self.n_th
        if not self.stepped:
            Z_holes = Z_holes + Z_mund
        # statischer Škvor-R mit Frequenzkorrektur (laterale Filmträgheit)
        mats.append(self._abcd_series(
            self._skvor_R(h_eff) * self._film_R_dynamic(omega, h_eff),
            omega))
        # ALLE Senken liegen HINTER dem Filmwiderstand: Škvors Formel
        # beschreibt die laterale Strömung von der Membranfläche ZU den
        # Senken — auch die Blindloch-Stubs werden erst durch den Film
        # erreicht. (Sie vor R_gap zu shunten, ließe die Rückmembran-
        # Polstermode der Doppelmembran-Bauform ungedämpft und erzeugte
        # eine unphysikalisch scharfe Absorber-Kerbe im Frequenzgang.)
        mats.append(self._abcd_shunt(Y_gap, omega))
        if self.n_bh > 0:
            mats.append(self._abcd_shunt(
                1.0 / self._blind_hole_impedance(omega, h_film=h_eff),
                omega))
        if self.stepped:
            # Senkungssegment der Stufenbohrungen in SERIE: spaltseitige
            # Mündungsmasse, dann das weite Rohr als thermoviskose
            # LEITUNG (verteilte Reibung + isotherm→adiabatische
            # Nachgiebigkeit), bevor der enge Kern (Z_holes) folgt.
            # Grenzfall Senkung -> 0 reproduziert die normale Bohrung.
            # KEINE spaltseitige Flanschmasse an der Senkungsmündung: sie
            # öffnet in den engen Spalt, dessen Ausbreitungsmasse der
            # Škvor-Term bereits trägt (Konvention wie 2D/3D, s.
            # _through_hole_impedance) — wohl aber die Spalt-Mündung
            # (Umlenkung, Gegenprobe 67). Dann folgt das Senkungsrohr.
            mats.append(self._abcd_series(Z_mund, omega))
            if _HAS_SCIPY:
                g_cb, Zc_cb = self._narrow_duct_propagation(omega, self.r_bh)
                gl = g_cb * self.d_bh
                ch, sh = np.cosh(gl), np.sinh(gl)
                # Leitung aus n_th parallelen Rohren: Z skaliert 1/n
                mats.append(np.array([[ch, Zc_cb * sh / self.n_th],
                                      [self.n_th * sh / Zc_cb, ch]]))
            else:
                Z_wide = self._hole_impedance(omega, self.r_bh, self.d_bh,
                                              self.n_th,
                                              end_correction=False)
                mats.append(self._abcd_series(Z_wide, omega))
                mats.append(self._abcd_shunt(1j * omega * self.C_A_cb,
                                             omega))
        mats.append(self._abcd_series(Z_holes, omega))
        if outside_to_membrane:
            mats = mats[::-1]
        return reduce(self._mmul, mats)

    def _assemble_network(self, omega, druckfeld=False):
        """Baut die Kettenmatrizen des Gesamtnetzwerks für alle omega auf.

        Rückgabe:
            T_total : Kettenmatrix vom vorderen Einlass zum rückwärtigen Port
            T_rear  : Kettenmatrix von der Membran-Rückseite zum Port
                      (Zeile [1,:] liefert daraus den Membran-Volumenfluss)
        ``druckfeld``: s. :meth:`_front_radiation`.
        """
        T_front, T_mem, T_rear = self._assemble_parts(omega, druckfeld)
        T_total = self._mmul(self._mmul(T_front, T_mem), T_rear)
        return T_total, T_rear

    def _assemble_parts(self, omega, druckfeld=False):
        """Wie :meth:`_assemble_network`, aber liefert die drei Teilketten
        (T_front, T_mem, T_rear) getrennt — für die Rausch-Port-Impedanz
        am Membranzweig (s. :meth:`_membrane_port_impedance`). Die
        Signalkette bleibt bit-für-bit identisch (Gegenprobe 25 prüft
        T_front·T_mem·T_rear == _assemble_network)."""
        omega = np.asarray(omega, dtype=float)

        # Kopplung über die Außenluft (Gegenprobe 87): der Druck vorn ist
        # p_v − Z_v·q_v + Z_g·q_h, hinten p_h + Z_h·q_h − Z_g·q_v. Das ist
        # dasselbe wie die Eigenlasten Z_v − Z_g und Z_h − Z_g und ein
        # beiden Seiten gemeinsamer Druck −Z_g·(q_v − q_h); ihn trägt
        # _membrane_volume_velocity (Signal) bzw. _membrane_port_impedance
        # (Rauschen) nach.
        Z_gegen = self._strahlung_gegen(omega).reshape(omega.shape)
        # ---------------- vorderer Zweig: Quelle -> Membran ----------------
        front = [
            # Strahlungsimpedanz der Membran-/Einlassöffnung — im Druckfeld
            # null (Gegenprobe 65, s. _front_rad_on)
            self._abcd_series(self._front_radiation(omega, druckfeld)
                              - Z_gegen, omega),
            # Gewebe vor der Membran: Z = Rayl-Wert / durchströmte Fläche
            self._abcd_series(self.rayl_front / self.S_mem, omega),
        ]
        if self.architecture == "dual":
            # vordere Backplate (identisch zur hinteren, gespiegelt; beide
            # Seiten polarisiert, aber w0 = 0 -> h_eff = h)
            front.append(self._backplate_gap_abcd(
                omega, outside_to_membrane=True, polarized=True))
        T_front = reduce(self._mmul, front)

        # ---------------------------- Membran ------------------------------
        T_mem = self._abcd_series(self._membrane_impedance(omega), omega)

        # ------------- hinterer Zweig: Membran -> rückwärtiger Port --------
        if self.architecture == "dual_diaphragm":
            # K67-BAUFORM: vordere Membran -> vorderer Spalt/Backplate ->
            # Zwischenspalt (Spacer) -> hintere Backplate/Spalt -> PASSIVE
            # Rückmembran -> Gewebe -> Abstrahlung -> rückwärtiges Feld.
            # Die Rückmembran ersetzt Laufzeitglied und Hohlraum: ihre
            # Nachgiebigkeit bildet mit den Spalt-/Lochwiderständen das
            # Phasenschiebernetzwerk der Niere.
            # Frontspalt: polarisierte Seite (statisch verkleinerter Spalt
            # -> Symmetriebruch, realistische Bias-Wirkung aufs Pattern)
            rear = [self._backplate_gap_abcd(omega, outside_to_membrane=False,
                                             polarized=True)]
            if self.n_th > 0:
                b1, b2 = self._beta_center
                if self.squeeze_model == "2d" and self.h_center > 0:
                    # Zwischenspalt feldkonsistent: Querweg je Hälfte vom
                    # Kern zum Mitteldruck aus den Kernlagen (Gegenprobe
                    # 76) mit dem frequenzabhängigen Filmleitwert K_f des
                    # Spacers + polytrope Nachgiebigkeit des Schichtvolumens.
                    hc = self.h_center
                    a_v = 0.5 * hc * np.sqrt(1j * omega * RHO0 / MU_AIR)
                    K_fc = hc / (1j * omega * RHO0) * (1 - np.tanh(a_v) / a_v)
                    Y_c = self._film_compliance_Y(omega, hc, self.S_bp)
                    center = [self._abcd_series(
                                  b1 / (np.pi * K_fc) / self.n_th, omega),
                              self._abcd_shunt(Y_c, omega),
                              self._abcd_series(
                                  b2 / (np.pi * K_fc) / self.n_th, omega)]
                else:
                    # dieselben Engstellen mit Frequenzkorrektur (laterale
                    # Trägheit der Schichtluft, wie im Membranspalt)
                    if self.h_center > 0 and b1 + b2 > 0.0:
                        phi_c = self._film_R_dynamic(omega, self.h_center)
                        R_c1 = self.R_A_center * b1 / (b1 + b2) * phi_c
                        R_c2 = self.R_A_center * b2 / (b1 + b2) * phi_c
                    else:
                        R_c1 = R_c2 = 0.0
                    center = [
                        self._abcd_series(R_c1, omega),
                        self._abcd_shunt(self._film_compliance_Y(
                            omega, self.h_center, self.S_bp)
                            if self.h_center > 0 else 0.0, omega),
                        self._abcd_series(R_c2, omega),
                    ]
                rear += center + [
                    self._backplate_gap_abcd(omega, outside_to_membrane=True,
                                             polarized=False),
                    self._abcd_series(self._membrane_impedance_passive(omega),
                                      omega),
                    self._abcd_series(self.rayl_rear / self.S_mem, omega),
                    self._abcd_series(
                        self._strahlungslast(omega)[1].reshape(omega.shape)
                        - Z_gegen, omega),
                ]
            T_rear = reduce(self._mmul, rear)
            return T_front, T_mem, T_rear

        # Die Durchgangslöcher der Backplate sind der Zugang zur Rückseite.
        # Drei Fälle:
        #   n_th = 0                  -> hermetisch dicht direkt am Spalt
        #   keine rückwärtige Baugruppe -> Löcher münden (durchs Gewebe)
        #                                direkt ins rückwärtige Schallfeld
        #   Baugruppe vorhanden       -> Gewebe -> Laufzeitglied -> Hohlraum
        vents_directly = ((self.n_th > 0 or self.ring_vent_w > 0.0)
                          and not self.rear_network_enabled)
        # Einzel-Backplate: der (einzige) Spalt gehört zur polarisierten
        # Membran -> statisch verkleinerter effektiver Spalt
        rear = [self._backplate_gap_abcd(omega, outside_to_membrane=False,
                                         holes_radiate=vents_directly,
                                         polarized=True)]
        # geschlossene Backplate (n_th = 0): Port unmittelbar blockiert —
        # _rear_chain_mats liefert dann eine leere Liste
        rear += self._rear_chain_mats(omega)
        if self.rear_open and np.any(Z_gegen):
            rear.append(self._abcd_series(-Z_gegen, omega))
        T_rear = reduce(self._mmul, rear)
        return T_front, T_mem, T_rear

    def _rear_chain_mats(self, omega):
        """Ketten-Elemente HINTER den Backplate-Durchgangslöchern.

        Alles vom Loch-Austritt bis zum rückwärtigen Port: Spacer +
        Rückplatte (K103), Gewebe, Laufzeitglied, Hohlraum, Einlass-
        löcher. Geteilt zwischen dem 1D/2D-Kettenpfad
        (:meth:`_assemble_network`) und dem 3D-Löser, der diese Kette
        als Lumped-Abschluss an seinem SAMMELKNOTEN hinter den diskreten
        Löchern nutzt — so bleiben beide Pfade baugleich. In den
        "blockiert"-Fällen (geschlossene Backplate, Rückplatte ohne
        Löcher, geschlossene Rückseite) endet die Liste einfach früher;
        die Abschlussbedingung (q_port = 0) trägt ``rear_open``.
        """
        mats = []
        # "inlet": Gewebe außen ÜBER den Einlassöffnungen statt im
        # Zylinder an der Backplate — wirksame Durchströmfläche ist die
        # LOCHFLÄCHE des jeweiligen Ports, und der Widerstand liegt
        # hinter den Shunt-Volumina (s. Konstruktor-Kommentar).
        at_inlet = self.fabric_rear_position == "inlet"
        if self.n_th == 0 and self.ring_vent_w == 0.0:
            # geschlossene Backplate: Gewebe/Laufzeitglied/Hohlraum sind
            # akustisch unerreichbar
            return mats

        if not self.rear_network_enabled:
            # kein Laufzeitglied/Hohlraum: Gewebe liegt über den Öffnungen,
            # Port = rückwärtiges Schallfeld. "inlet": das Tuch sitzt AUF
            # den Öffnungs-Mündungen (Lochfläche + Randspalt-Ringfläche).
            S_f = (self.n_th * np.pi * self.r_th**2
                   + 2.0 * np.pi * self.a_bp * self.ring_vent_w
                   if at_inlet else self.S_bp)
            mats.append(self._abcd_series(self.rayl_rear / S_f, omega))
            return mats

        # ------- Spacer + massive Rückplatte (K103-Bauform) ----------------
        # Dünner Distanzspalt hinter der Backplate; die Strömung tritt über
        # die Backplate-Durchgangslöcher ein und die Rückplattenlöcher aus
        # (je halbe Škvor-Zelle mit dem eigenen Lochmuster, s.
        # _derive_parameters), das Schichtvolumen shuntet dazwischen.
        plate = self.t_rp > 0.0
        if self.h_sp > 0.0:
            Y_sp = self._film_compliance_Y(omega, self.h_sp, self.S_bp)
            phi_sp = self._film_R_dynamic(omega, self.h_sp)
            if plate and self.n_rp > 0:
                mats.append(self._abcd_series(self.R_A_sp_in * phi_sp,
                                              omega))
                mats.append(self._abcd_shunt(Y_sp, omega))
                mats.append(self._abcd_series(self.R_A_sp_out * phi_sp,
                                              omega))
            else:
                # ohne (gelochte) Rückplatte wirkt der Spacer nur als
                # zusätzliches Luftvolumen (axialer Durchtritt, kein
                # nennenswerter lateraler Widerstand)
                mats.append(self._abcd_shunt(Y_sp, omega))
        if plate:
            if self.n_rp == 0:
                # Rückplatte ohne Löcher: Rückseite hier verschlossen —
                # alles Dahinterliegende ist akustisch unerreichbar
                # (rear_open=False blockiert den Port).
                return mats
            # Durchgangslöcher der Rückplatte: thermoviskoses Rohr über
            # die Plattendicke; münden sie direkt ins Schallfeld
            # (K103-Fall), kommt die Strahlungsimpedanz hinzu. Die äußere
            # Mündung öffnet in Freifeld/Baugruppe -> viskoser Mündungs-
            # widerstand und Fok-Array-Wechselwirkung; die innere liegt
            # im Spacer-Film (Škvor-Halbzelle für die Ausbreitung, die
            # Umlenkung s. unten).
            Z_rp = self._hole_impedance(omega, self.r_rp, self.t_rp,
                                        self.n_rp, end_correction=False,
                                        radiates=self._plate_vents,
                                        visc_ends=1)
            S_rp = np.pi * self.r_rp**2
            # äußere Mündung angeflanscht (Fok); die innere liegt im
            # Spacer-Film: dort die Spalt-Mündung ohne Membran (q = 0,
            # Gegenprobe 70; bis dahin eine Freifeld-Flanschmasse 0.85·r)
            Z_innen = (self._muendung_spalt(omega, self.r_rp, self.h_sp)
                       if self.h_sp > 0.0 else
                       1j * omega * RHO0 * 0.85 * self.r_rp / S_rp)
            Z_rp = Z_rp + (1j * omega * RHO0 * 0.85 * self.r_rp
                           * self._fok_rp / S_rp + Z_innen) / self.n_rp
            mats.append(self._abcd_series(Z_rp, omega))

        # Gewebe hinter der Backplate/Rückplatte (überspannt die Fläche);
        # bei "inlet" wandert es stattdessen ans Ende der Kette
        if not at_inlet:
            mats.append(self._abcd_series(self.rayl_rear / self.S_bp,
                                          omega))

        if self._plate_vents:
            # K103-Fall: hinter der Rückplatte folgt nichts mehr —
            # Port = rückwärtiges Schallfeld an den Plattenlöchern.
            # "inlet": Tuch auf den Rückplatten-Lochmündungen.
            if at_inlet:
                S_f = self.n_rp * np.pi * self.r_rp**2
                mats.append(self._abcd_series(self.rayl_rear / S_f, omega))
            return mats

        # Laufzeitglied als akustische Leitung (tau = L/c)
        if self.l_delay > 0.0:
            mats.append(self._abcd_line(omega, self.l_delay, self.a_bp))

        if self.rear_open:
            if self.cavity_hole_position == "circumference":
                # Leitung bis zur axialen Lochposition ...
                if self.x_ch > 0.0:
                    mats.append(self._abcd_line(omega, self.x_ch, self.a_bp))
                # ... dahinter wirkt das geschlossene Reststück als Shunt
                l_rest = self.l_cav - self.x_ch
                if l_rest > 1e-9:
                    Z_stub = self._closed_stub_impedance(omega, l_rest,
                                                         self.a_bp)
                    mats.append(self._abcd_shunt(1.0 / Z_stub, omega))
                hole_len = self.t_cav_wall  # radiale Löcher durch die Wand
            else:  # "end": Löcher in der hinteren Stirnfläche
                mats.append(self._abcd_line(omega, self.l_cav, self.a_bp))
                hole_len = self.t_cav_wall
            # Einlasslöcher: thermoviskoses Rohr + Strahlung ins Freifeld;
            # beide Mündungen öffnen in große Volumina (Hohlraum/Freifeld)
            # -> beidseitiger viskoser Mündungswiderstand (Sampson)
            Z_ch = self._hole_impedance(
                omega, self.r_ch, hole_len, self.n_ch,
                end_correction=True, radiates=True, visc_ends=2,
            )
            mats.append(self._abcd_series(Z_ch, omega))
            # "inlet": um den Zylinder gewickeltes Tuch über den
            # Einlasslöchern — in Serie mit deren Lochmasse, wirksame
            # Fläche = Gesamt-Lochfläche (rear_open garantiert n_ch,
            # r_ch > 0)
            if at_inlet:
                S_f = self.n_ch * np.pi * self.r_ch**2
                mats.append(self._abcd_series(self.rayl_rear / S_f, omega))
        else:
            # geschlossene Rückseite: gesamter Hohlraum, Port ist
            # "blockiert" — es gibt keinen Einlass, über dem ein
            # "inlet"-Gewebe liegen könnte (es entfällt wirkungslos)
            mats.append(self._abcd_line(omega, self.l_cav, self.a_bp))

        return mats

    def _membrane_volume_velocity(self, omega, T_total, T_rear, p_front, p_rear):
        """Löst das Netzwerk für den Volumenfluss der Membran.

        Kettengleichung: [p_front; q_front] = T_total * [p_rear; q_rear]
          * offene Rückseite:  p_front, p_rear bekannt ->
                q_rear = (p_front - A*p_rear) / B
          * geschlossene Rückseite: q_rear = 0, Druck am Abschluss unbekannt ->
                p_end = p_front / A
        Der Membran-Volumenfluss ist der Eingangsstrom der hinteren Kette:
            q_mem = T_rear[1,0]*p_port + T_rear[1,1]*q_port
        (Serien-Zweitore ändern den Strom nicht, daher gilt q durch die
        Membran = q am Eingang von T_rear.)
        """
        A, B = T_total[0, 0], T_total[0, 1]
        if self.rear_open:
            Z_g = self._strahlung_gegen(omega)
            if np.any(Z_g):
                # gemeinsamer Druck p_c = −Z_g·(q_v − q_h) auf beiden Seiten
                # (s. _assemble_parts); q_v − q_h ist linear in den Quellen
                def _netto(p_v, p_h):
                    q_h = (p_v - A * p_h) / B
                    return T_total[1, 0] * p_h + (T_total[1, 1] - 1.0) * q_h
                p_c = (-Z_g * _netto(p_front, p_rear)
                       / (1.0 + Z_g * _netto(1.0, 1.0)))
                p_front, p_rear = p_front + p_c, p_rear + p_c
            q_rear = (p_front - A * p_rear) / B
            q_mem = T_rear[1, 0] * p_rear + T_rear[1, 1] * q_rear
        else:
            p_end = p_front / A
            q_mem = T_rear[1, 0] * p_end
        return q_mem

    def _membrane_port_impedance(self, omega):
        """Treibpunkt-Impedanz Z_tot(ω) über dem Membran-Serienzweig plus
        ihre Zerlegung in Front-, Membranfilm- und Rückpfad-Anteil.

        Grundlage der Rauschrechnung: das verallgemeinerte Nyquist-/
        Fluktuations-Dissipations-Theorem (Twiss 1955). Die Kurzschluss-
        Rauschstromdichte am Membranzweig eines PASSIVEN Netzwerks bei
        Temperatur T ist

            S_qq(ω) = 4 k_B T · Re{Z_tot} / |Z_tot|²  = 4 k_B T · Re{1/Z_tot},

        und dieses eine Ergebnis wichtet JEDEN dissipativen Widerstand des
        Netzwerks (Spaltfilm, Bohrungen, Gewebe, Strahlung) automatisch
        korrekt — inklusive der Strom-Aufteilung an allen Shunt-Zweigen.
        Kein Fit-Koeffizient: die Widerstände sind dieselben, die auch den
        Frequenzgang und die Nierennull bestimmen.

        Der Membranzweig ist ein SERIEN-Element der ABCD-Kette; die
        Impedanz über seinen Klemmen ist die Serien-Summe
            Z_tot = Z_front + Z_mem + Z_rear
        mit dem Ausgangswiderstand der vorderen Kette (Quelle
        EMK-frei = kurzgeschlossen -> B_f/A_f), der Membran-
        Serienimpedanz selbst und der Eingangsimpedanz der Rückkette
        (offener Port EMK-frei -> B_r/D_r; blockiert -> A_r/C_r). Weil
        die drei Anteile in Serie denselben Rauschstrom führen, ist der
        Rauschbeitrag jedes Pfads proportional zu seinem Re{Z_i} — das
        liefert die Pfad-Zerlegung (Front-/Membran-/Rückpfad) gratis.

        Nur für die ABCD-Modelle 1D/2D. Der 3D-Feldlöser hat keinen
        konzentrierten Membranzweig; dort liefert die Verlustbilanz des
        Felds dieselbe Größe (_verlustbilanz_3d, Gegenprobe 86).

        Rückgabe: (Z_tot, Z_front, Z_mem, Z_rear), je (len(omega),).
        """
        if self.squeeze_model == "3d":
            raise ValueError(
                "Membran-Portimpedanz nur für squeeze_model '1d'/'2d' — der "
                "3D-Feldlöser hat keinen konzentrierten Membranzweig; das "
                "Eigenrauschen rechnet dort _verlustbilanz_3d.")
        omega = np.atleast_1d(np.asarray(omega, dtype=float))
        T_front, T_mem, T_rear = self._assemble_parts(omega)
        A_f, B_f = T_front[0, 0], T_front[0, 1]
        Z_mem = T_mem[0, 1]                       # T_mem = [[1, Z_mem],[0,1]]
        A_r, B_r = T_rear[0, 0], T_rear[0, 1]
        C_r, D_r = T_rear[1, 0], T_rear[1, 1]
        Z_front = B_f / A_f                       # Quelle kurzgeschlossen
        Z_rear = (B_r / D_r) if self.rear_open else (A_r / C_r)
        Z_g = self._strahlung_gegen(omega)
        if np.any(Z_g):
            # Kopplung über die Außenluft (Gegenprobe 87): gemeinsamer
            # Druck p_c je Membranfluss, dazu die Flüsse an beiden Enden.
            # Die Strahlungsleistung der Kopplung −2·Re(Z_g)·Re(q_v*·q_h)
            # teilen sich Vorder- und Rückseite je zur Hälfte.
            C_f = T_front[1, 0]
            t = 1.0 / D_r - 1.0 / A_f
            p_c = Z_g * t / (1.0 + Z_g * (C_f / A_f + C_r / D_r))
            q_v = (1.0 + C_f * p_c) / A_f
            q_h = (1.0 - C_r * p_c) / D_r
            tausch = Z_g.imag * np.imag(np.conj(q_v) * q_h)
            Z_front = Z_front - p_c / A_f - tausch
            Z_rear = Z_rear + p_c / D_r + tausch
        return Z_front + Z_mem + Z_rear, Z_front, Z_mem, Z_rear

    @staticmethod
    def _a_weighting(f):
        """Lineares A-Bewertungsgewicht W(f) = R_A(f)/R_A(1 kHz) nach
        IEC 61672-1 (0 dB bei 1 kHz)."""
        f = np.asarray(f, dtype=float)
        f2 = f * f

        def _ra(x2):
            return (12194.0 ** 2 * x2 * x2) / (
                (x2 + 20.6 ** 2) * (x2 + 12194.0 ** 2)
                * np.sqrt((x2 + 107.7 ** 2) * (x2 + 737.9 ** 2)))

        return _ra(f2) / _ra(np.array(1000.0 ** 2))

    def noise_spectrum(self, frequencies_hz):
        """Thermisch-akustisches Eigenrauschen der Kapsel (fit-frei).

        Über das Fluktuations-Dissipations-Theorem (s.
        :meth:`_membrane_port_impedance`) erzeugt jeder akustische
        Widerstand bei 20 °C ein Rauschen; auf den freien Feld-Schalldruck
        zurückgerechnet ergibt sich die ÄQUIVALENTE Eingangs-Druckrausch-
        dichte

            S_p,eq(f) = S_v,out(f) / |H(f)|²,
            S_v,out   = (Θ/ω)² · S_qq,   H = e/p0 (frontal, mit Beugung),

        in der sich Θ und ω herauskürzen — das Eingangsrauschen ist eine
        rein akustische Größe. Die Beugungsverstärkung von H senkt das
        Eingangsrauschen zu hohen Frequenzen hin (das Mikrofon ist dort
        empfindlicher), wie in der Realität.

        Im 3D-Modell steht an der Stelle von S_qq/ω² die Schwankung der
        Ausgangsverschiebung aus den örtlichen Verlusten des Felds,
        4·k_B·T·D/ω² (s. _verlustbilanz_3d, Gegenprobe 86) — aus derselben
        Lösung wie die Übertragung H.

        Rückgabe: dict
            'frequency_hz'
            'psd_pa2_hz'   — S_p,eq [Pa²/Hz]
            'asd_pa_shz'   — sqrt(S_p,eq) [Pa/√Hz]
            'psd_v2_hz'    — Ausgangs-Spannungsrauschdichte [V²/Hz]
            'frac_front' / 'frac_mem' / 'frac_rear' — Rauschanteil je Pfad
                             (Re{Z_i}/Re{Z_tot}); Summe = 1
        """
        f = np.atleast_1d(np.asarray(frequencies_hz, dtype=float))
        omega = 2.0 * np.pi * f
        if self.squeeze_model == "3d":
            D = self._solve_3d(omega, want_loss=True)     # (nf, 3)
            D_tot = np.sum(D, axis=1)
            H = self.transfer_function(f, angle_deg=0.0)
            S_v = (self._theta / omega) ** 2 * (
                4.0 * K_BOLTZ * T_KELVIN * D_tot)
            S_p = S_v / np.maximum(np.abs(H) ** 2, 1e-300)
            anteil = D / np.where(D_tot > 0.0, D_tot, np.nan)[:, None]
            return {
                "frequency_hz": f, "psd_pa2_hz": S_p,
                "asd_pa_shz": np.sqrt(S_p), "psd_v2_hz": S_v,
                "frac_front": anteil[:, 0], "frac_mem": anteil[:, 1],
                "frac_rear": anteil[:, 2]}
        Z_tot, Z_f, Z_m, Z_r = self._membrane_port_impedance(omega)
        reZ = np.real(Z_tot)
        # Kurzschluss-Volumenfluss-Rauschdichte am Membranzweig
        S_qq = (4.0 * K_BOLTZ * T_KELVIN * reZ
                / np.maximum(np.abs(Z_tot) ** 2, 1e-300))
        H = self.transfer_function(f, angle_deg=0.0)         # e/p0 [V/Pa]
        S_v = (self._theta / omega) ** 2 * S_qq              # [V²/Hz]
        S_p = S_v / np.maximum(np.abs(H) ** 2, 1e-300)       # [Pa²/Hz]
        reZ_safe = np.where(reZ > 0.0, reZ, np.nan)
        return {
            "frequency_hz": f,
            "psd_pa2_hz": S_p,
            "asd_pa_shz": np.sqrt(S_p),
            "psd_v2_hz": S_v,
            "frac_front": np.real(Z_f) / reZ_safe,
            "frac_mem": np.real(Z_m) / reZ_safe,
            "frac_rear": np.real(Z_r) / reZ_safe,
        }

    def self_noise(self, f_min=20.0, f_max=20000.0, n_points=None,
                   spectrum=None, refine=None):
        """A- und Z-bewerteter Ersatzgeräuschpegel (Eigenrauschen) [dB SPL].

        Integriert die äquivalente Eingangs-Druckrauschdichte über das
        Hörband und bezieht sie auf 20 µPa. ``spl_a_db`` ist der übliche
        A-bewertete Ersatzgeräuschpegel eines Mikrofons (Datenblatt-
        Kennzahl); ``spl_z_db`` der lineare (unbewertete) Wert. Die drei
        ``*_a_*``-Pfadwerte zerlegen den A-bewerteten Pegel in Front-,
        Membranfilm- und Rückpfad-Anteil (energetisch, Summe der
        Leistungen = Gesamtpegel).

        Reines thermisch-akustisches Kapselrauschen ohne Verstärker/
        Elektronik — die physikalische Untergrenze dieser Geometrie.

        ``spectrum``: ein bereits gerechnetes :meth:`noise_spectrum`. Dann
        wird dessen Frequenzraster benutzt (auf [f_min, f_max] beschnitten)
        statt ein eigenes mit ``n_points`` aufzubauen. Das ist keine
        Bequemlichkeit, sondern Laufzeit: ``noise_spectrum`` ruft
        ``transfer_function`` auf, und mit ``axial_body_model='bem'``
        steckt darin je Frequenz ein Randelementsystem. Ein zweites
        Raster verdoppelt die Rechenzeit für nichts.

        ``refine``: eine lokale NACHVERFEINERUNG um das Maximum des
        gewichteten Integranden. Sie ist nötig, weil der Integrand
        S_p = S_v/|H|² genau dort Spitzen hat, wo die Kapsel TAUB ist —
        an einer Antiresonanz von |H|. Die Beispielkapsel hat eine bei
        11.2 kHz mit 30 Hz Halbwertsbreite (Q ≈ 375); ein logarithmisches
        Raster über drei Dekaden trifft die nicht. Ohne Verfeinerung lag
        der A-Pegel mit 1200 Punkten 0.53 dB zu tief (0.21 statt 0.74 dB);
        mit einer einzigen Runde von 129 Punkten über ±4 % bleiben 0.05 dB
        (Gegenprobe 46). Abschalten nur, um genau das zu zeigen.

        3D: jede zusätzliche Frequenz ist dort eine Feldlösung. Vorgabe
        sind deshalb 200 statt 1200 Frequenzen und keine Nachverfeinerung.
        Ob das Raster reicht, sagt ``raster_db``: um so viel ändert sich
        der A-Pegel, wenn nur jede zweite Stützstelle zählt. Der wahre
        Rasterfehler ist bei glattem Verlauf rund ein Drittel davon.
        """
        feld = self.squeeze_model == "3d"
        n_points = (200 if feld else 1200) if n_points is None else n_points
        refine = (not feld) if refine is None else refine
        if spectrum is None:
            f = np.logspace(np.log10(f_min), np.log10(f_max), int(n_points))
            sp = self.noise_spectrum(f)
        else:
            f0 = np.asarray(spectrum["frequency_hz"], dtype=float)
            m = (f0 >= f_min) & (f0 <= f_max)
            if int(np.sum(m)) < 50:
                raise ValueError(
                    f"self_noise: das übergebene Spektrum hat im Band "
                    f"{f_min:.0f}…{f_max:.0f} Hz nur {int(np.sum(m))} "
                    "Stützstellen.")
            f = f0[m]
            sp = {k: (v[m] if isinstance(v, np.ndarray) and v.shape == f0.shape
                      else v) for k, v in spectrum.items()}
        _kk = ("psd_pa2_hz", "frac_front", "frac_mem", "frac_rear")
        if refine and f.size >= 8:
            fp = float(f[int(np.argmax(sp["psd_pa2_hz"]
                                       * self._a_weighting(f) ** 2))])
            f_ref = np.logspace(np.log10(max(fp / 1.04, f_min)),
                                np.log10(min(fp * 1.04, f_max)), 129)
            sp_ref = self.noise_spectrum(f_ref)
            f = np.concatenate([f, f_ref])
            sp = {k: np.concatenate([sp[k], sp_ref[k]]) for k in _kk}
            o = np.argsort(f)
            f = f[o]
            sp = {k: v[o] for k, v in sp.items()}
            f, uq = np.unique(f, return_index=True)
            sp = {k: v[uq] for k, v in sp.items()}
        S = sp["psd_pa2_hz"]
        w_a = self._a_weighting(f)

        def _pegel(p2):
            return 20.0 * np.log10(np.sqrt(max(p2, 1e-300)) / P_REF)

        def _spl(weight, frac=None):
            integ = S * weight ** 2
            if frac is not None:
                integ = integ * np.nan_to_num(frac, nan=0.0)
            return _pegel(float(_trapz(integ, f)))

        ones = np.ones_like(f)
        # jede zweite Stützstelle, die Ränder bleiben
        halb = np.unique(np.append(np.arange(0, f.size, 2), f.size - 1))
        grob = _pegel(float(_trapz((S * w_a ** 2)[halb], f[halb])))
        return {
            "spl_a_db": _spl(w_a),
            "spl_z_db": _spl(ones),
            "spl_a_front_db": _spl(w_a, sp["frac_front"]),
            "spl_a_mem_db": _spl(w_a, sp["frac_mem"]),
            "spl_a_rear_db": _spl(w_a, sp["frac_rear"]),
            "raster_db": abs(grob - _spl(w_a)),
            "f_min_hz": float(f_min),
            "f_max_hz": float(f_max),
        }

    def _output_voltage(self, omega, q_mem):
        """Elektrostatische Wandlung: Volumenfluss -> Leerlaufspannung.

        e = Theta * V_disp mit dem in _derive_parameters am statischen
        Arbeitspunkt berechneten Wandlerkoeffizienten Theta (Herleitung
        dort: e = U0*dC/C0 bei konstanter Ladung, dC über das Membran-
        profil und die poröse Elektrode integriert; Dual-Backplates im
        Gegentakt). V_disp = q_mem/(j*omega) ist die Volumenverschiebung.
        """
        v_disp = q_mem / (1j * np.asarray(omega, dtype=float))
        return self._theta * v_disp

    # ======================================================================
    # Öffentliche Auswertemethoden
    # ======================================================================
    def transfer_function(self, frequencies_hz, angle_deg=0.0):
        """Komplexe Übertragungsfunktion e/p0 [V/Pa] für gegebene Frequenzen.

        angle_deg: Schalleinfallswinkel (0° = frontal). Referenz ist der
        ungestörte Freifelddruck p0 = 1 Pa; mit aktiver Beugung ist das
        Ergebnis also die FREIFELD-Übertragungsfunktion inkl. Druckstau.
        """
        f = np.atleast_1d(np.asarray(frequencies_hz, dtype=float))
        omega = 2.0 * np.pi * f
        theta = np.array([np.deg2rad(angle_deg)])
        if self.squeeze_model == "3d":
            # 3D-Sandwich: Volumenverschiebung direkt aus dem Feldlöser
            Xf, Xr, p_f, p_r = self._antwort_3d(omega, theta)
            q_mem = 1j * omega * (Xf * p_f[:, 0] + Xr * p_r[:, 0])
            return self._output_voltage(omega, q_mem)
        p_f, p_r = self._source_pressures(omega, theta)
        T_total, T_rear = self._assemble_network(omega)
        q_mem = self._membrane_volume_velocity(omega, T_total, T_rear,
                                               p_f[:, 0], p_r[:, 0])
        return self._output_voltage(omega, q_mem)

    def membrane_displacement(self, frequencies_hz, sensitivity=None):
        """Membranauslenkung je Pascal Freifeldschall von vorn (0°) [m/Pa]
        (Gegenprobe 89): die dynamische Bewegung um die Ruhelage, die der
        Schall erzeugt; die statische Durchbiegung durch die Vorspannung
        (``w0_static``) ist nicht enthalten.

        Zwei Größen je Membran:

        * das FLÄCHENMITTEL (Betrag), Volumenverschiebung durch
          Membranfläche — in allen Modellen aus der Lösung selbst;
        * der GRÖSSTE WERT irgendwo auf der Membran. In 3D der größte
          Betrag des Felds w(r, φ): über einem Loch bremst kein Spaltfilm,
          dort schwingt die Membran örtlich weiter aus als daneben (K67:
          über 10 kHz das 1,5- bis 3,5-Fache des größten Mittels über den
          Umfang). 1D/2D kennen nur den Volumenfluss; dort ist er eine
          SCHÄTZUNG mit der Form der Grundmode (``max_estimated``). An
          interpolierten 3D-Frequenzen (interpolation_3d) ist er NaN, das
          Flächenmittel nicht (s. _auslenkung_anpassen).

        Rückgabe: dict mit 'frequency_hz', 'front_max_m_pa',
        'front_mean_m_pa', 'rear_max_m_pa' und 'rear_mean_m_pa' (None ohne
        zweite Membran und in 1D/2D) sowie 'max_estimated'.

        ``sensitivity``: schon gerechnete Übertragung bei 0° auf denselben
        Frequenzen; erspart 1D/2D den zweiten Netzwerkaufbau."""
        f = np.atleast_1d(np.asarray(frequencies_hz, dtype=float))
        omega = 2.0 * np.pi * f
        aus = {"frequency_hz": f, "rear_max_m_pa": None,
               "rear_mean_m_pa": None,
               "max_estimated": self.squeeze_model != "3d"}
        if self.squeeze_model == "3d":
            W, g = self._solve_3d(omega, want_disp=True)
            n_mem = g.shape[1]
            schall = self._schall_vorn_3d(omega, (W.shape[2] - 2) // n_mem)
            W = np.abs(np.einsum("imj,ij->im", W, schall))
            for q, seite in enumerate(("front", "rear")[:n_mem]):
                aus[f"{seite}_mean_m_pa"] = W[:, q]
                aus[f"{seite}_max_m_pa"] = g[:, q]
            return aus
        if sensitivity is not None and self._theta:
            v_disp = np.abs(sensitivity) / abs(self._theta)
        else:                           # auch ohne Vorspannung (Θ = 0)
            p_f, p_r = self._source_pressures(omega, np.zeros(1))
            v_disp = np.abs(self._membrane_volume_velocity(
                omega, *self._assemble_network(omega), p_f[:, 0],
                p_r[:, 0])) / omega
        # Verhältnis Maximum zu Flächenmittel der Grundmode, die auf der
        # wirksamen Membran endet (Randschicht, Mittenpfosten)
        r = np.linspace(0.0, self.a_mem, 4001)
        psi = np.abs(np.where((r >= self._r_iw) & (r <= self._a_w),
                              self._membrane_mode_weight(r), 0.0))
        mittel = 2.0 * _trapz(psi * r, r) / self.a_mem ** 2
        aus["front_mean_m_pa"] = v_disp / self.S_mem
        aus["front_max_m_pa"] = (aus["front_mean_m_pa"]
                                 * float(np.max(psi)) / mittel)
        return aus

    def pressure_response(self, frequencies_hz):
        """DRUCKFREQUENZGANG e/p [V/Pa] einer dichten Kapsel (Gegenprobe 65).

        Gleichförmiger Druck p außen an der Kapsel — an der Membran bzw.
        vor dem Frontgewebe —, ohne Körper und ohne Strahlungslast (außer
        mit ``pressure_radiation_load``). Das ist die Größe der COMSOL-
        FEM, des Kupplers und des Aktuators; mit Beugung liefert
        :meth:`transfer_function` den Freifeldgang, der Abstand beider ist
        die Freifeldkorrektur (Gegenprobe 64). Ohne Beugung ist das
        Ergebnis :meth:`transfer_function` selbst.

        Im 3D-Modell aus DERSELBEN Feldlösung: dort hängt die Membran an
        einem Frontknoten, dessen Druck p_n und Netzwerkfluss q_n die
        Lösung mitliefert. Ausgang je Knotendruck X_f/p_n und Netzwerk-
        admittanz q_n/p_n sind lastunabhängig; davor liegt im Druckgang
        nur das Gewebe Z_g:  X_p = (X_f/p_n) / (1 + Z_g·q_n/p_n).
        Bei offener Rückseite ist ein Druckgang nicht definiert (ValueError).
        """
        if self.rear_open:
            raise ValueError(
                "Druckfrequenzgang nur bei dichter Rückseite: bei offener "
                "Rückseite wirkt der Druck auf beide Seiten der Membran.")
        f = np.atleast_1d(np.asarray(frequencies_hz, dtype=float))
        omega = 2.0 * np.pi * f
        if self.squeeze_model == "3d":
            Xf, _, Pn, Qn = self._solve_3d(omega, want_node=True)
            Z_g = (self.rayl_front / self.S_mem
                   + self._front_radiation(omega, druckfeld=True))
            V_p = (Xf / Pn) / (1.0 + Z_g * Qn / Pn)
            return self._output_voltage(omega, 1j * omega * V_p)
        T_total, T_rear = self._assemble_network(omega, druckfeld=True)
        eins = np.ones(omega.size, dtype=complex)
        q_mem = self._membrane_volume_velocity(omega, T_total, T_rear,
                                               eins, 0.0 * eins)
        return self._output_voltage(omega, q_mem)

    def frequency_response(self, f_min=10.0, f_max=25000.0, n_points=500,
                           angle_deg=0.0):
        """Frequenzgang (Amplitude und Phase) der Kapsel.

        Rückgabe: dict mit NumPy-Arrays
            'frequency_hz'        — Frequenzachse (logarithmisch)
            'sensitivity_v_pa'    — komplexe Empfindlichkeit e/p0 [V/Pa]
            'amplitude_db'        — 20*log10(|e/p0|)  [dB re 1 V/Pa]
            'amplitude_db_norm'   — auf den Wert bei 1 kHz normiert [dB]
            'phase_deg'           — Phase, über der Frequenz entrollt [Grad]
        """
        f = np.logspace(np.log10(f_min), np.log10(f_max), int(n_points))
        H = self.transfer_function(f, angle_deg=angle_deg)
        amp_db = 20.0 * np.log10(np.maximum(np.abs(H), 1e-30))
        # Normierung auf 1 kHz (Interpolation auf der log-Achse)
        ref_db = np.interp(np.log10(1000.0), np.log10(f), amp_db)
        phase = np.rad2deg(np.unwrap(np.angle(H)))
        return {
            "frequency_hz": f,
            "sensitivity_v_pa": H,
            "amplitude_db": amp_db,
            "amplitude_db_norm": amp_db - ref_db,
            "phase_deg": phase,
        }

    def directivity(self, frequencies_hz=(100.0, 1000.0, 5000.0, 10000.0),
                    n_angles=361):
        """Richtdiagramm für die angegebenen Frequenzen.

        Für jede Frequenz wird das Netzwerk einmal aufgebaut; die
        winkelabhängigen Quelldrücke an Membran und Rückeinlässen liefert
        :meth:`_source_pressures` — mit aktiver Beugung inklusive
        Druckstau/Abschattung am Kapselkörper und Apertureffekt der
        Membran, wodurch auch ein Druckempfänger zu hohen Frequenzen hin
        richtet.

        Rückgabe: dict
            'angles_deg' — Winkelachse 0..360°
            'patterns'   — {f: {'linear': |e(theta)|/|e(0)|,
                                'db': 20*log10(...), auf -40 dB begrenzt}}
        """
        angles = np.linspace(0.0, 360.0, int(n_angles))
        theta = np.deg2rad(angles)
        patterns = {}
        for f in frequencies_hz:
            omega = np.array([2.0 * np.pi * float(f)])
            if self.squeeze_model == "3d":
                # 3D-Sandwich: EINE Feldlösung je Frequenz; die Winkel-
                # abhängigkeit steckt allein in den Quelldrücken
                Xf3, Xr3, p_f2, p_r2 = self._antwort_3d(omega, theta)
                q_mem = 1j * omega[0] * (Xf3[0] * p_f2[0]
                                         + Xr3[0] * p_r2[0])
            else:
                p_f2, p_r2 = self._source_pressures(omega, theta)
                p_front, p_rear = p_f2[0], p_r2[0]
                T_total, T_rear = self._assemble_network(omega)
                # Druckempfänger: winkelabhängig nur über den Druckstau an
                # der Membran (ohne Beugung: exakte Kugel)
                q_mem = self._membrane_volume_velocity(
                    omega, T_total, T_rear, p_front, p_rear)
            e = self._output_voltage(np.full_like(theta, omega[0]), q_mem)
            mag = np.abs(e)
            ref = mag[0] if mag[0] > 0 else np.max(mag)
            lin = mag / ref
            db = np.maximum(20.0 * np.log10(np.maximum(lin, 1e-30)), -40.0)
            patterns[float(f)] = {"linear": lin, "db": db}
        return {"angles_deg": angles, "patterns": patterns}

    def delay_diagnostics(self, f_probe_hz=1000.0):
        """Interne vs. externe Laufzeit des Nieren-Phasenschiebers.

        Die 180°-Auslöschung entsteht, wenn die INTERNE Rück-Übertragung
        des Netzwerks D_r = −a/b (mit q_mem = a·p_front + b·p_rück) die
        EXTERNE Front-Rück-Übertragung G(180°) = p_rück/p_front trifft.
        Beide werden als äquivalente Laufzeit aus der Phase bei der
        Sondenfrequenz ``f_probe_hz`` ausgewertet:

            tau = arg(·) / omega.

        Die INTERNE Laufzeit ist frequenzabhängig (RC-Phasenschieber mit
        Filmträgheit und interner Helmholtz-Resonanz — kein reines
        Laufzeitglied); die Voreinstellung 1 kHz bewertet die Anpassung
        dort, wo die Nierenwirkung im Mittenband zählt. Deutung des
        Verhältnisses (numerisch verifiziert, Gegenprobe 17):
          ~1   — Laufzeiten angepasst: tiefste Auslöschung bei 180°.
          < 1  — interne Laufzeit zu kurz: das Pattern-Minimum wandert
                 VOR 180° (Richtung Hyperniere), 180° bleibt flacher.
          > 1  — interne Laufzeit zu lang: das Minimum bleibt bei 180°
                 GEPINNT (kein Außenwinkel bietet mehr Phase), die
                 Auslöschung wird aber flacher, je größer der Überschuss.

        Rückgabe: dict mit
            'tau_int_s' / 'tau_ext_s'   — Laufzeiten [s]
            'dist_int_m' / 'dist_ext_m' — äquivalente Wegstrecken c·tau
            'ratio'                     — tau_int / tau_ext
            'f_probe_hz'                — Sondenfrequenz
        oder ``None`` für reine Druckempfänger (Rückseite geschlossen —
        es gibt keinen internen Pfad und keine Laufzeit-Anpassung).
        """
        if not self.rear_open:
            return None
        omega = np.array([2.0 * np.pi * float(f_probe_hz)])
        if self.squeeze_model == "3d":
            # 3D-Sandwich: q = jω(X_f·p_f + X_r·p_r) -> D_r = −X_f/X_r
            Xf, Xr, p_f, p_r = self._antwort_3d(omega, np.array([np.pi]))
            D_r = -Xf[0] / Xr[0]
        else:
            p_f, p_r = self._source_pressures(omega, np.array([np.pi]))
            T_tot, T_rear = self._assemble_network(omega)
            one, zero = np.ones(1), np.zeros(1)
            a = self._membrane_volume_velocity(omega, T_tot, T_rear,
                                               one, zero)
            b = self._membrane_volume_velocity(omega, T_tot, T_rear,
                                               zero, one)
            D_r = (-a / b)[0]
        G180 = (p_r[0, 0] / p_f[0, 0]) if p_f[0, 0] != 0 else np.nan
        w = omega[0]
        tau_int = float(np.angle(D_r) / w)
        tau_ext = float(np.angle(G180) / w)
        return {
            "tau_int_s": tau_int,
            "tau_ext_s": tau_ext,
            "dist_int_m": tau_int * C_AIR,
            "dist_ext_m": tau_ext * C_AIR,
            "ratio": tau_int / tau_ext if tau_ext != 0.0 else float("nan"),
            "f_probe_hz": float(f_probe_hz),
        }

    def angle_responses(self, frequencies_hz, angles_deg=(0.0, 90.0, 180.0)):
        """Winkel-Frequenzgänge und Rück-Übertragung D_r in EINEM Durchlauf.

        Der Membran-Volumenfluss ist linear in den beiden Quelldrücken
        (Superposition):

            q(θ, ω) = a(ω)·p_front(θ) + b(ω)·p_rück(θ),

        mit winkelUNabhängigen Koeffizienten a, b. Ein einziger Netzwerk-
        bzw. Feldaufbau je Frequenz liefert deshalb gleichzeitig die
        Frequenzgänge ALLER gewünschten Winkel, die intern geforderte
        Rück-Übertragung D_r = −a/b und die externe Front-Rück-
        Übertragung G(180°) = p_rück/p_front — beim 3D-Modell spart das
        die sonst je Winkel wiederholte LU-Faktorisierung.

        Rückgabe: dict
            'frequency_hz' — Frequenzachse
            'H'            — {winkel_deg: komplexe Übertragung e/p0 [V/Pa]}
            'D_r'          — Rück-Übertragung −a/b des internen
                             Phasenschiebers (None bei geschlossener
                             Rückseite: kein interner Pfad)
            'G180'         — externe Front-Rück-Übertragung bei 180°
        """
        f = np.atleast_1d(np.asarray(frequencies_hz, dtype=float))
        omega = 2.0 * np.pi * f
        ang = [float(x) for x in angles_deg]
        th_list = ang + ([] if 180.0 in ang else [180.0])
        theta = np.deg2rad(np.asarray(th_list))
        if self.squeeze_model == "3d":
            Xf, Xr, p_f, p_r = self._antwort_3d(omega, theta)
            a = 1j * omega * Xf
            b = 1j * omega * Xr
        else:
            p_f, p_r = self._source_pressures(omega, theta)
            T_tot, T_rear = self._assemble_network(omega)
            one, zero = np.ones_like(omega), np.zeros_like(omega)
            a = self._membrane_volume_velocity(omega, T_tot, T_rear,
                                               one, zero)
            b = self._membrane_volume_velocity(omega, T_tot, T_rear,
                                               zero, one)
        H = {angle: self._output_voltage(omega,
                                         a * p_f[:, i] + b * p_r[:, i])
             for i, angle in enumerate(ang)}
        i180 = th_list.index(180.0)
        G180 = p_r[:, i180] / p_f[:, i180]
        D_r = (-a / b) if self.rear_open else None
        return {"frequency_hz": f, "H": H, "D_r": D_r, "G180": G180}

    @staticmethod
    def helmholtz_resonance_hz(frequency_hz, D_r):
        """Interne Helmholtz-Resonanz aus der D_r-Kurve.

        Unterhalb der Resonanz hat die Rück-Übertragung die Form
        D_r ≈ (1 − (ω/ω_H)²) + jω·RC (Durchgangsloch-Trägheit gegen die
        innere Nachgiebigkeit aus Spalt + Blindlöchern): der REALTEIL
        wechselt bei ω_H das Vorzeichen, die (entrollte) Phase kreuzt
        90°. Diese Kreuzung wird log-frequenzlinear interpoliert.

        Rückgabe: Frequenz [Hz] der ersten 90°-Kreuzung oder ``None``,
        wenn keine im übergebenen Bereich liegt (Resonanz oberhalb des
        Bandes — der gesunde Fall) oder ``D_r`` None ist.
        """
        if D_r is None:
            return None
        f = np.asarray(frequency_hz, dtype=float)
        ph = np.degrees(np.unwrap(np.angle(np.asarray(D_r))))
        below = ph < 90.0
        idx = np.nonzero(below[:-1] & ~below[1:])[0]
        if idx.size == 0:
            return None
        i = int(idx[0])
        t = (90.0 - ph[i]) / (ph[i + 1] - ph[i])
        lf = np.log10(f[i]) + t * (np.log10(f[i + 1]) - np.log10(f[i]))
        return float(10.0 ** lf)

    # ======================================================================
    # Diagnose
    # ======================================================================
    @staticmethod
    def _ring_note(rings, lang="de"):
        """Kurzform eines Lochmusters für summary(): Anzahl je Lochkreis
        (Zeilen auf demselben Kreis — etwa Lochpaare mit eigenem Winkel,
        Gegenprobe 73 — zusammengefasst)."""
        en = str(lang).strip().lower() == "en"
        je_kreis = {}
        for cnt, r in rings:
            if cnt > 0:
                k = None if r is None else round(r, 10)
                je_kreis[k] = je_kreis.get(k, 0) + cnt
        parts = [((f"{cnt} even" if en else f"{cnt} gleichmäßig") if r is None
                  else (f"{cnt} on PCD ⌀{2e3 * r:.1f} mm" if en
                        else f"{cnt} auf LK ⌀{2e3 * r:.1f} mm"))
                 for r, cnt in je_kreis.items()]
        return "; ".join(parts) if parts else ("none" if en else "keine")

    def _homogenization_note(self, lang="de"):
        """summary()-Zeile zur Homogenisierungsgrenze (Gegenprobe 48)."""
        en = str(lang).strip().lower() == "en"
        if self.squeeze_model == "3d":
            return ("— (3D resolves the holes)" if en
                    else "— (3D löst die Löcher auf)")
        if self.n_th == 0 and self.ring_vent_w <= 0.0:
            return ("— (closed backplate)" if en
                    else "— (Backplate geschlossen)")
        lim = self.homogenization_limit()
        f_txt = (f"{lim['f_limit'] / 1e3:9.1f} kHz"
                 if np.isfinite(lim["f_limit"]) else "        ∞")
        if lim["cause"] == "ring":
            note = (f"{f_txt} (hole-circle representation, local limit "
                    f"{lim['f_hom'] / 1e3:.1f} kHz)" if en
                    else f"{f_txt} (Lochkreis-Darstellung, lokale Grenze "
                    f"{lim['f_hom'] / 1e3:.1f} kHz)")
        else:
            note = (f"{f_txt} (ρ_hole {lim['rho'] * 1e3:.2f} mm, "
                    f"T {lim['tension']:.0f} N/m)" if en
                    else f"{f_txt} (ρ_Loch {lim['rho'] * 1e3:.2f} mm, "
                    f"T {lim['tension']:.0f} N/m)")
        if lim["f_limit"] < self._F_BAND_TOP:
            note += (" — ABOVE: use 3D" if en else " — DARÜBER: 3D nehmen")
        return note

    def summary(self, lang="de"):
        """Mehrzeilige Übersicht der abgeleiteten Modellparameter.

        ``lang`` schaltet die Sprache um ("de" Standard, "en" Englisch);
        die Zahlenformate bleiben identisch. Der Standard "de" hält die
        Gegenproben im Testlauf unverändert.
        """
        en = str(lang).strip().lower() == "en"

        def _t(de_txt, en_txt):
            return en_txt if en else de_txt

        def _row(label, value):
            # Label linksbündig auf feste Spaltenbreite, Wert schließt an
            return f"{label:<30}{value}"

        sens = self.transfer_function(1000.0)[0]
        arch_note = {
            "single": _t("1 Backplate", "1 backplate"),
            "dual": _t("2 Backplates, Gegentakt", "2 backplates, push-pull"),
            "dual_diaphragm": _t("K67-Bauform, passive Rückmembran",
                                 "K67 design, passive rear membrane"),
        }[self.architecture]
        sm_note = {
            "1d": _t("(Lumped-Element)", "(lumped element)"),
            "2d": _t("(modifizierte Reynolds-Feldlösung)",
                     "(modified Reynolds field solution)"),
            "3d": _t("((r,phi)-Sandwich, diskrete Löcher)",
                     "((r,phi) sandwich, discrete holes)"),
        }[self.squeeze_model]
        if self.squeeze_model == "3d":
            g_nr, g_np = self._g3d["Nr"], self._g3d["Np"]
            sm_note = sm_note[:-1] + _t(
                f"; Gitter {'fein' if self.grid_3d == 'fine' else 'grob'} "
                f"{g_nr} × {g_np})",
                f"; {self.grid_3d} grid {g_nr} × {g_np})")
        lines = [
            _t("MicrophoneCapsule — abgeleitete Parameter",
               "MicrophoneCapsule — derived parameters"),
            "-" * 55,
            _row(_t("Architektur:", "Architecture:"),
                 f"{self.architecture} ({arch_note})"),
            _row(_t("Spaltfilm-Modell:", "Gap-film model:"),
                 f"{self.squeeze_model} " + sm_note),
            _row(_t("Membranfläche:", "Membrane area:"),
                 f"{self.S_mem * 1e6:9.2f} mm²"),
            _row(_t("akust. Masse Membran M_A:", "acoust. membrane mass M_A:"),
                 f"{self.M_A_mem:9.2f} kg/m⁴"),
            _row(_t("Massenfaktor 8/(z₁²·g):", "Mass factor 8/(z₁²·g):"),
                 f"{self._piston_factor:9.4f}"),
            _row(_t("akust. Nachgiebigkeit C_A:", "acoust. compliance C_A:"),
                 f"{self.C_A_mem:9.3e} m³/Pa"),
            _row(_t("  dto. effektiv (mit Bias):", "  same, effective (bias):"),
                 f"{self.C_A_eff:9.3e} m³/Pa"),
            _row(_t("Feder-Erweichung durch Bias:", "Spring softening (bias):"),
                 f"{self.softening_ratio * 100:9.2f} %"),
            _row(_t("statische Durchbiegung w0:", "static deflection w0:"),
                 f"{self.w0_static * 1e6:9.2f} µm "
                 + _t(f"(Restspalt Mitte {self.h_min_static * 1e6:.1f} µm)",
                      f"(residual center gap {self.h_min_static * 1e6:.1f} "
                      "µm)")),
        ]
        if self.r_post > 0.0:
            # Ringmembran: die drei Zahlen, die den Unterschied ausmachen.
            _md = self._ring_modes()
            lines += [
                _row(_t("Mittenterminierung r_i/a:",
                        "Center termination r_i/a:"),
                     f"{self.rho_post:9.4f} "
                     + _t(f"(⌀{2e3 * self.r_post:.2f} mm — Ringmembran)",
                          f"(⌀{2e3 * self.r_post:.2f} mm — annular)")),
                _row(_t("  Nachgiebigkeitsfaktor g:",
                        "  compliance factor g:"),
                     f"{self._ring_g:9.4f} "
                     + _t("(1 = Kreismembran ohne Randschicht)",
                          "(1 = circular, no boundary layer)")),
                _row(_t("  Eigenwert z_1 / Maximum:",
                        "  eigenvalue z_1 / maximum:"),
                     f"{float(_md['z'][0]):9.4f}"
                     + _t(f" (Kreis 2.4048), w_max bei r/a = "
                          f"{np.sqrt(self._phi_umax):.3f}",
                          f" (circular 2.4048), w_max at r/a = "
                          f"{np.sqrt(self._phi_umax):.3f}")),
            ]
        lines += [
            _row(_t("wirksamer Frontspalt h_eff:", "effective front gap "
                    "h_eff:"),
                 f"{self.h_gap_front * 1e6:9.2f} µm "
                 f"(nominal {self.h_gap * 1e6:.1f} µm)"),
            _row(_t("Pull-in-Spannung U_PI:", "Pull-in voltage U_PI:"),
                 (f"{self.U_pullin:9.1f} V" if np.isfinite(self.U_pullin)
                  else "     > 20 kV")),
            _row(_t("Elektroden-Porosität:", "Electrode porosity:"),
                 f"{100 * (self.phi_th + self.phi_bh):9.1f} % "
                 + _t(f"(Durchgang {100 * self.phi_th:.1f} %, Blind "
                      f"{100 * self.phi_bh:.1f} %)",
                      f"(through {100 * self.phi_th:.1f} %, blind "
                      f"{100 * self.phi_bh:.1f} %)")),
            _row(_t("Lochmuster Durchgang:", "Hole pattern through:"),
                 f"{self.n_th:6d} × ⌀{2e3 * self.r_th:.2f} mm "
                 f"({self._ring_note(self._th_rings, lang)})"
                 + (_t(f" — Stufenbohrung: Kern {self.t_th_eff * 1e3:.2f} mm "
                       f"unter ⌀{2e3 * self.r_bh:.2f}-mm-Senkung",
                       f" — stepped bore: core {self.t_th_eff * 1e3:.2f} mm "
                       f"below ⌀{2e3 * self.r_bh:.2f} mm counterbore")
                    if self.stepped else "")),
            _row(_t("Lochmuster Blind:", "Hole pattern blind:"),
                 f"{self.n_bh:6d} × ⌀{2e3 * self.r_bh:.2f} mm "
                 f"({self._ring_note(self._bh_rings, lang)})"
                 + (_t(f" [+ {self.n_th} durchgebohrte Senkungen = "
                       f"{self.n_bh + self.n_th} gesamt]",
                       f" [+ {self.n_th} drilled-through counterbores = "
                       f"{self.n_bh + self.n_th} total]")
                    if self.stepped else "")),
            _row(_t("Loch-Homogenisierung bis:",
                    "Hole homogenization up to:"),
                 self._homogenization_note(lang)),
            _row(_t("Resonanz (Modell):", "Resonance (model):"),
                 f"{self.f_res:9.1f} Hz"),
            _row(_t("Resonanz aus Vorspannung/E:", "Resonance from "
                    "tension/E:"),
                 f"{self.f_res_from_tension:9.1f} Hz"),
            _t(f"  (exakte Modalfrequenz:      {self.f_res_modal_exact:9.1f} "
               f"Hz — Abweichung der Kette "
               f"{100.0 * (self.f_res_from_tension / self.f_res_modal_exact - 1.0):+.2f} %, "
               "Plattendispersion im Innern)",
               f"  (exact modal frequency:     {self.f_res_modal_exact:9.1f} "
               f"Hz — lumped model deviates "
               f"{100.0 * (self.f_res_from_tension / self.f_res_modal_exact - 1.0):+.2f} %, "
               "interior plate dispersion)"),
            _row(_t("Randschicht √(D/T):", "Boundary layer √(D/T):"),
                 f"{self._ell * 1e6:9.1f} µm "
                 + _t(f"(λ = {self._ell / self.a_mem:.4f}, wirksamer Radius "
                      f"{self._a_w * 1e3:.4f} mm, Spannung "
                      f"{self._T_mech:.4g} N/m)",
                      f"(λ = {self._ell / self.a_mem:.4f}, effective radius "
                      f"{self._a_w * 1e3:.4f} mm, tension "
                      f"{self._T_mech:.4g} N/m)")),
            _row(_t("Ruhekapazität C0 (je BP):", "Static capacitance C0/BP:"),
                 f"{self.C_elec_0 * 1e12:9.2f} pF"),
            _row(_t("Squeeze-Film-Widerst. R_gap:", "Squeeze-film res. "
                    "R_gap:"),
                 (f"{self.R_A_gap:9.3e} Pa·s/m³" if self.R_A_gap is not None
                  else _t("        — (Backplate geschlossen)",
                          "        — (backplate closed)"))),
            _row(_t("Nachgiebigkeit Spalt C_gap:", "Compliance gap C_gap:"),
                 f"{self.C_A_gap:9.3e} m³/Pa"),
            _row(_t("Nachgiebigkeit Blindl. C_bh:", "Compliance blind C_bh:"),
                 f"{self.C_A_blind:9.3e} m³/Pa"),
            _row(_t("rückwärtige Baugruppe:", "rear assembly:"),
                 f"{self.rear_network_enabled}"),
            _row(_t("Rückseite offen (Gradient):", "rear open (gradient):"),
                 f"{self.rear_open}"),
            _row(_t("äußere Wegdifferenz d_ext:", "outer path diff. d_ext:"),
                 f"{self.d_ext * 1e3:9.2f} mm"),
            _row(_t("Beugung am Gehäuse:", "Diffraction at body:"),
                 f"{self.include_diffraction and _HAS_SCIPY}"),
        ]
        if (self.include_diffraction and _HAS_SCIPY
                and self.axial_body_model == "bem"
                and self.architecture != "dual_diaphragm"
                and self.rear_open):
            # Wo der BEM den Rückeinlass auf die Kontur legt
            # (s. _bem_rear_inlet_weights, Gegenprobe 44).
            wo = (_t("hintere Stirnfläche", "rear end face")
                  if self.cavity_hole_position == "end"
                  else _t("Bohrungskranz im Mantel",
                          "ring of holes in side wall"))
            eng = self.body_length is not None and (
                abs(self.d_ext - self.body_length) > 0.25 * self.d_ext
                if self.cavity_hole_position == "end"
                else self.body_length <= self.d_ext)
            lines.append(_row(
                _t("BEM-Rückeinlass:", "BEM rear inlet:"),
                f"{wo}, {self.d_ext * 1e3:.2f} mm"
                + (_t("  ← passt nicht zu body_length",
                      "  <- inconsistent with body_length") if eng else "")))
        if (self.architecture != "dual_diaphragm"
                and self.rear_network_enabled
                and (self.h_sp > 0.0 or self.t_rp > 0.0)):
            sp = (f"Spacer {self.h_sp * 1e6:.0f} µm" if self.h_sp > 0
                  else _t("kein Spacer", "no spacer"))
            if self.t_rp > 0:
                rp = _t(f"Rückplatte {self.t_rp * 1e3:.2f} mm",
                        f"Rear plate {self.t_rp * 1e3:.2f} mm")
                rp += (f", {self.n_rp} × ⌀{2e3 * self.r_rp:.2f} mm"
                       if self.n_rp > 0
                       else _t(", ohne Löcher (dicht)",
                               ", without holes (sealed)"))
                if self._plate_vents:
                    rp += _t(" → Schallfeld", " → sound field")
            else:
                rp = _t("keine Rückplatte", "no rear plate")
            lines.append(_row(_t("Spacer/Rückplatte (K103):",
                                 "Spacer/rear plate (K103):"), f"{sp}; {rp}"))
        if (self.architecture != "dual_diaphragm"
                and self.rear_network_enabled
                and (self.l_delay > 0.0 or self.l_cav > 0.0)):
            # GÜLTIGKEITS-GATTER: Laufzeitglied/Hohlraum werden als
            # 1D-Leitungen gerechnet. Die erste azimutale Quermode eines
            # Zylinderrohres liegt bei k·R = 1.8412 — darüber können
            # (v. a. seitlich angeregte) Quermoden das 1D-Bild verfälschen.
            f_quer = 1.8412 * C_AIR / (2.0 * np.pi * self.a_bp)
            lines.append(_row(
                _t("1D-Leitungsgrenze (Quermode):", "1D line limit "
                   "(transv.):"),
                f"{f_quer:9.1f} Hz "
                + _t("(erste azimutale Hohlraum-Mode)",
                     "(first azimuthal cavity mode)")))
        if self.architecture == "dual_diaphragm":
            # Druckleck der Doppelmembran-Bauform: die Rückmembran liegt
            # als Nachgiebigkeit in SERIE im rückwärtigen Pfad; das innere
            # Luftpolster (Spalte, Blindlöcher, Zwischenspalt) zweigt den
            # frequenzunabhängigen Anteil δ = C_int/C_mem des Flusses ab.
            # Unterhalb von f_δ (wo 1.5·k·d_ext = δ) dominiert das Leck
            # und die Richtwirkung geht in Richtung Kugel.
            C_int = (2.0 * self.C_A_gap
                     + 2.0 * (self.C_A_blind + self.C_A_cb)
                     + self.C_A_center)
            delta = C_int / self.C_A_mem
            f_floor = delta * C_AIR / (2.0 * np.pi * 1.5 * self.d_ext)
            lines += [
                _row(_t("Druckleck δ = C_int/C_mem:", "Pressure leak "
                        "δ=C_int/C_mem:"), f"{delta:9.4f}"),
                _row(_t("Pattern-Untergrenze f_δ:", "Pattern lower limit "
                        "f_δ:"),
                     f"{f_floor:9.1f} Hz "
                     + _t("(darunter -> Kugel)", "(below -> omni)")),
            ]
        lines += [
            _row(_t("Ersatz-Gehäuseradius R_body:", "Equiv. body radius "
                    "R_body:"),
                 f"{self.R_body * 1e3:9.2f} mm "
                 + _t(f"(ka=1 bei {C_AIR / (2 * np.pi * self.R_body):.0f} Hz)",
                      f"(ka=1 at {C_AIR / (2 * np.pi * self.R_body):.0f} Hz)")),
            _row(_t("Empfindlichkeit @ 1 kHz:", "Sensitivity @ 1 kHz:"),
                 f"{abs(sens) * 1e3:9.2f} mV/Pa "
                 f"({20 * np.log10(abs(sens)):.1f} dB re 1 V/Pa)"),
        ]
        return "\n".join(lines)


# ===========================================================================
# 3D-Frequenzen in Arbeiterprozessen (Gegenprobe 75)
# ===========================================================================
# Jede Frequenz der 3D-Feldlösung ist ein eigenes, unabhängiges System
# (Aufbau + LU-Zerlegung, beim feinen K67-Gitter ~2 s und ~0,5 GB). Ein
# Arbeiterprozess baut die Kapsel EINMAL aus ihren Bauparametern und löst
# die ihm zugeteilten Frequenzen; zurück gehen nur die Einträge des
# Lösungsspeichers (~1 kB je Frequenz), die der Aufrufer mit
# loesungen_3d_einsetzen übernimmt. Gleiche Bauparameter und gleicher
# Modellstand ergeben dasselbe System; die Arbeiter rechnen mit einem
# BLAS-Faden (sonst überbuchen sie die Kerne), was die Ergebnisse gegen
# eine Rechnung mit vier Fäden um ~1e-8 relativ verschiebt (Kondition
# ~1e8, s. Gegenprobe 63 f).
_ARBEITER_KAPSEL = {}


def _arbeiter_init():
    """Initialisierer der Arbeiterprozesse: ein BLAS-Faden je Prozess."""
    try:
        import threadpoolctl
        threadpoolctl.threadpool_limits(limits=1)
    except Exception:              # ohne threadpoolctl: Fäden wie vorgegeben
        pass


def _arbeiter_loese_3d(bau_json, f_hz):
    """Arbeiter: 3D-Lösungen der Frequenzen ``f_hz`` [Hz] für die Kapsel mit
    den Bauparametern ``bau_json`` (JSON der Konstruktor-Argumente).
    Rückgabe: {ω: Eintrag des Lösungsspeichers}. Die Kreisfrequenz wird
    wie in allen Methoden als 2.0·π·f gebildet, damit die Schlüssel denen
    der späteren Aufrufe bitgleich entsprechen."""
    import json as _json
    kapsel = _ARBEITER_KAPSEL.get(bau_json)
    if kapsel is None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            kapsel = MicrophoneCapsule(**_json.loads(bau_json))
        _ARBEITER_KAPSEL.clear()
        _ARBEITER_KAPSEL[bau_json] = kapsel
    omega = 2.0 * np.pi * np.asarray(f_hz, dtype=float)
    kapsel._solve_3d(omega)
    alle = kapsel.loesungen_3d()
    return {float(om): alle[float(om)] for om in omega}


# ===========================================================================
# Selbsttest: startet die Gegenproben in tests/ (pytest)
# ===========================================================================
if __name__ == "__main__":
    # Selbsttest: die Gegenproben liegen in tests/ und laufen mit pytest,
    # parallel über alle Kerne, wenn pytest-xdist installiert ist.
    # Weitere Argumente gehen an pytest, z. B.:
    #     python microphone_capsule.py -m "not slow"   # schnelle Stufe
    #     python microphone_capsule.py -k gp48         # eine Gegenprobe
    #     python microphone_capsule.py --lf            # nur die zuletzt
    #                                                  # gescheiterten
    import importlib.util
    import os
    import sys
    from pathlib import Path

    try:
        import pytest
    except ImportError:
        sys.exit("Der Selbsttest braucht pytest: "
                 "pip install -r requirements-dev.txt")
    _args = sys.argv[1:]
    # xdist nur nachsehen, nicht importieren (pytest will es selbst laden).
    # worksteal: ein freier Worker übernimmt wartende Tests eines belegten.
    if importlib.util.find_spec("xdist") is not None:
        if not any(a.startswith(("-n", "--numprocesses")) for a in _args):
            _args = ["-n", "auto", *_args]
        if not any(a.startswith(("--dist", "-d")) for a in _args):
            _args = ["--dist", "worksteal", *_args]
    # testpaths greift nur im Projektverzeichnis
    os.chdir(Path(__file__).resolve().parent)
    sys.exit(pytest.main(_args))
