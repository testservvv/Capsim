"""Eigenständiger Gegenlöser für das Streufeld einer Lochmündung
(Gegenprobe 83): finite Volumen auf einem zur Kante verdichteten Gitter,
rund oder eben. Teilt keinen Code mit dem Modell (dort Modenreihen)."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve


def _kanten(a, b, h0, h1, seiten):
    """Gitterkanten von a nach b; feinste Zelle h0 an ``seiten`` ('a',
    'b', 'ab'), Wachstum 1,25 je Zelle bis h1."""
    def halb(L):
        s, h = [0.0], h0
        while s[-1] < L:
            s.append(s[-1] + h)
            h = min(1.25 * h, h1)
        s = np.array(s)
        return s * (L / s[-1])
    if seiten == "a":
        return a + halb(b - a)
    if seiten == "b":
        return b - halb(b - a)[::-1]
    m = 0.5 * (a + b)
    return np.concatenate([a + halb(m - a), (b - halb(b - m)[::-1])[1:]])


def kapazitaet(g, a, d, kern=0.0, d_kern=0.0, eben=False, rand=12.0,
               fein=1.0):
    """C/ε0 einer Zelle: Membran (z = 0) auf 1; Platte ab z = g für r > a,
    Lochwand und Boden (z = g + d) auf 0; im Boden wahlweise ein Kern der
    Tiefe d_kern. Außen (r = a + rand·g) und auf der Achse feldfrei quer.
    ``eben``: Schlitz der halben Breite a statt Rundloch, je Meter Länge.
    Rückgabe: (C/ε0, Außenradius)."""
    h0, h1 = g / 40.0 / fein, g / 6.0 / fein
    hr = max(h1, a / 60.0 / fein)
    R = a + rand * g
    if kern > 0.0:
        r = np.concatenate([_kanten(0, kern, h0, hr, "b"),
                            _kanten(kern, a, h0, hr, "ab")[1:]])
    else:
        r = _kanten(0, a, h0, hr, "b")
    r = np.concatenate([r, _kanten(a, R, h0, hr, "a")[1:]])
    z = np.concatenate([_kanten(0, g, h0, h1, "b"),
                        _kanten(g, g + d, h0, max(h1, d / 40.0 / fein),
                                "ab")[1:]])
    if kern > 0.0:
        z = np.concatenate([z, _kanten(g + d, g + d + d_kern, h0,
                                       max(h1, d_kern / 20.0 / fein),
                                       "a")[1:]])
    rc, zc = 0.5 * (r[1:] + r[:-1]), 0.5 * (z[1:] + z[:-1])
    dr, dz = np.diff(r), np.diff(z)
    luft = np.ones((rc.size, zc.size), bool)
    luft[np.ix_(rc > a, zc > g)] = False
    if kern > 0.0:
        luft[np.ix_(rc > kern, zc > g + d)] = False
    nr = np.full(luft.shape, -1)
    nr[luft] = np.arange(luft.sum())
    n = int(luft.sum())
    deckel = dr if eben else np.pi * np.diff(r**2)
    mantel = np.ones(r.size) if eben else 2.0 * np.pi * r
    diag, rhs = np.zeros(n), np.zeros(n)
    I, J, V = [], [], []

    def _flaechen(i, k, leit, halb_i, halb_k):
        beide = (i >= 0) & (k >= 0)
        I.extend((i[beide], k[beide]))
        J.extend((k[beide], i[beide]))
        V.extend((-leit[beide],) * 2)
        for x, y, wand in ((i, k, halb_i), (k, i, halb_k)):
            np.add.at(diag, x[beide], leit[beide])
            w = (x >= 0) & (y < 0)               # Leiter auf 0
            np.add.at(diag, x[w], wand[w])
    f = mantel[1:-1, None] * dz[None, :]
    _flaechen(nr[:-1], nr[1:], f / (0.5 * (dr[:-1] + dr[1:]))[:, None],
              f / (0.5 * dr[:-1])[:, None], f / (0.5 * dr[1:])[:, None])
    f = np.broadcast_to(deckel[:, None], (rc.size, zc.size - 1))
    _flaechen(nr[:, :-1], nr[:, 1:], f / (0.5 * (dz[:-1] + dz[1:])),
              f / (0.5 * dz[:-1]), f / (0.5 * dz[1:]))
    membran = deckel / (0.5 * dz[0])
    np.add.at(diag, nr[:, 0], membran)
    rhs[nr[:, 0]] += membran
    unten = nr[:, -1] >= 0
    np.add.at(diag, nr[unten, -1], (deckel / (0.5 * dz[-1]))[unten])
    I.append(np.arange(n))
    J.append(np.arange(n))
    V.append(diag)
    K = coo_matrix((np.concatenate(V), (np.concatenate(I),
                                        np.concatenate(J))), (n, n))
    u = spsolve(K.tocsc(), rhs)
    return float(np.sum(membran * (1.0 - u[nr[:, 0]]))), R


def carter(s, g):
    """Exakte Zusatzkapazität/ε0 je Kante eines tiefen ebenen Schlitzes
    der halben Breite s (Carter 1901, konforme Abbildung)."""
    u = s / g
    return u - (2.0 / np.pi) * (u * np.arctan(u) - 0.5 * np.log1p(u * u))
