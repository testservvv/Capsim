"""Unabhängiger Gegenlöser für den Querweg im Zwischenspalt (Gegenprobe 76).

Kartesische Finite Differenzen (Fünf-Punkte-Stern) für den statischen
Reynolds-Film der Leitfähigkeit K = 1 auf dem Kreisring b ≤ r ≤ R. Mit
dem Modell (_zwischenspalt_querweg: Punktquellen, Neumann-Funktion der
Kreisscheibe, Laurent-Reihe am Pfosten) teilt er nur die Aufgabe:

* Außenrand und Pfosten dicht, als Treppe der Gitterpunkte (ohne Fluss
  über die Kante);
* Kerne als Kreise festen Drucks (+1 vorn, −1 hinten) mit Shortley–
  Weller-Abständen: eine Gitterkante, die in einen Kern führt, endet am
  wahren Schnittpunkt mit der Kreiskontur (Leitwert 1/θ, θ·h der Abstand);
* Fluss Q = Summe der Kantenflüsse aus den vorderen Kernen.

Rückgabe wie im Modell: (R_ges, R_1, R_2) in Einheiten von 1/K, mit dem
Mitteldruck über die Filmpunkte.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from scipy.spatial import cKDTree


def querweg_fd(zv, av, zh, ah, R, b, h):
    zv = np.asarray(zv, dtype=complex).ravel()
    zh = np.asarray(zh, dtype=complex).ravel()
    cx = np.concatenate([zv.real, zh.real])
    cy = np.concatenate([zv.imag, zh.imag])
    ca = np.concatenate([np.full(zv.size, float(av)),
                         np.full(zh.size, float(ah))])
    cv = np.concatenate([np.ones(zv.size), -np.ones(zh.size)])
    n = int(np.ceil(R / h)) + 2
    g = np.arange(-n, n + 1) * h
    X, Y = np.meshgrid(g, g, indexing="ij")
    rr = np.hypot(X, Y)
    gebiet = (rr <= R) & (rr >= b)
    baum = cKDTree(np.column_stack([cx, cy]))
    d, k = baum.query(np.column_stack([X.ravel(), Y.ravel()]))
    kern = (d <= ca[k]).reshape(X.shape)
    film = gebiet & ~kern
    nummer = -np.ones(X.shape, dtype=np.int64)
    nummer[film] = np.arange(int(film.sum()))
    N = int(film.sum())
    I, J = np.nonzero(film)
    k0 = nummer[I, J]
    zeilen, spalten, werte = [], [], []
    diag = np.zeros(N)
    rechts = np.zeros(N)
    kanten = []                       # (Knoten, Kerndruck, θ) je Kernkante
    for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        I2, J2 = I + di, J + dj
        m = film[I2, J2]
        zeilen.append(k0[m])
        spalten.append(nummer[I2[m], J2[m]])
        werte.append(-np.ones(int(m.sum())))
        diag[k0[m]] += 1.0
        m = gebiet[I2, J2] & kern[I2, J2]
        if not m.any():
            continue
        px, py = X[I[m], J[m]], Y[I[m], J[m]]
        qx, qy = X[I2[m], J2[m]], Y[I2[m], J2[m]]
        _, ik = baum.query(np.column_stack([qx, qy]))
        dx, dy = qx - px, qy - py
        fx, fy = px - cx[ik], py - cy[ik]
        a2 = dx * dx + dy * dy
        b2 = 2.0 * (fx * dx + fy * dy)
        c2 = fx * fx + fy * fy - ca[ik] ** 2
        theta = (-b2 - np.sqrt(np.maximum(b2 * b2 - 4 * a2 * c2, 0.0))) \
            / (2.0 * a2)
        theta = np.clip(theta, 0.05, 1.0)
        diag[k0[m]] += 1.0 / theta
        rechts[k0[m]] += cv[ik] / theta
        kanten.append((k0[m], cv[ik], theta))
    zeilen.append(np.arange(N))
    spalten.append(np.arange(N))
    werte.append(diag)
    A = sp.csc_matrix((np.concatenate(werte), (np.concatenate(zeilen),
                       np.concatenate(spalten))), shape=(N, N))
    p = sla.spsolve(A, rechts)
    Q = 0.0
    for knoten, v, theta in kanten:
        fluss = (v - p[knoten]) / theta
        Q += float(fluss[v > 0].sum())
    p_mittel = float(p.mean())
    return 2.0 / Q, (1.0 - p_mittel) / Q, (p_mittel + 1.0) / Q
