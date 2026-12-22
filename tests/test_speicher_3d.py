"""Gegenprobe 80: Arbeitsspeicher des 3D-Modells — Bilanz gegen die
gemessene Spitze in eigenen Prozessen, wie die Arbeiter der App."""
import json
import logging
import os
import subprocess
import sys
import warnings

import numpy as np
import pytest

from basis import *  # noqa: F401,F403

_WURZEL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Ein frischer Prozess wie ein Arbeiter der App (ein BLAS-Faden): Kapsel
# bauen, Hochwassermarke zurücksetzen, EINE Frequenz lösen; gemessen wird
# die Spitze über dem Stand nach dem Bau.
_MESSUNG = r"""
import json, resource, sys, warnings
sys.path.insert(0, sys.argv[1])
import numpy as np
import microphone_capsule as M
M._arbeiter_init()

def status(feld):
    with open("/proc/self/status") as fh:
        for z in fh:
            if z.startswith(feld + ":"):
                return int(z.split()[1]) * 1024

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    k = M.MicrophoneCapsule(**json.loads(sys.argv[2]))
vorab = k.speicher_3d()
T_vorab = k._triplets_3d_vorab()[1]
bau = status("VmRSS")
try:                       # Hochwassermarke auf den Stand jetzt
    with open("/proc/self/clear_refs", "w") as fh:
        fh.write("5")
    neu = True
except OSError:
    neu = False
k._solve_3d(np.array([2.0 * np.pi * 1000.0]))
spitze = (status("VmHWM") if neu else
          resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
print(json.dumps(dict(vorab=vorab, nach=k.speicher_3d(), bau=bau,
                      spitze=spitze, roh=k._roh_3d, T_vorab=T_vorab,
                      zurueckgesetzt=neu)))
"""

# Bauformen mit kleinster und größter Auffüllung der Zerlegung (B&K 4134:
# Löcher am Sammelknoten; `opti`: dichte Mündungsblöcke über 27 % der
# Filmzellen), dazu die einteilige Doppel-Backplate und die K67-Bauform
_FAELLE = (("bk4134_zuckerwar_1978", True),
           ("debenham_stereo_condenser", True),
           ("k103_bauform_demo", True),
           ("cardiodtest", False),
           ("opti", False))


def _app():
    logging.disable(logging.CRITICAL)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            import app as A
    finally:
        logging.disable(logging.NOTSET)
    return A


def _messen(A, name, fein):
    with open(os.path.join(_WURZEL, "examples", name + ".json"),
              encoding="utf-8") as fh:
        p = A._projekt_params(json.load(fh))[0]
    p.update(squeeze_3d=True, grid_3d_fine=fein)
    kw = json.dumps(A._capsule_kwargs(p), sort_keys=True)
    erg = subprocess.run([sys.executable, "-c", _MESSUNG, _WURZEL, kw],
                         capture_output=True, text=True, check=True,
                         timeout=900)
    return json.loads(erg.stdout.strip().splitlines()[-1])


@pytest.mark.slow
@pytest.mark.feld3d
@pytest.mark.skipif(not _HAS_SCIPY, reason="SciPy fehlt (3D-Feldlöser)")
@pytest.mark.skipif(not sys.platform.startswith("linux"),
                    reason="Spitzenspeicher aus /proc (Linux)")
def test_gp80a_speicherbilanz_gegen_gemessene_spitze():
    """Gegenprobe 80 a: Speicherbilanz einer 3D-Frequenz.

    Die App plante je Arbeiterprozess fest 2,5 GB (fein) bzw. 1,2 GB
    (grob), gemessen an der K67. `opti` fein brauchte 6,5 GB: vier
    Arbeiter auf 16 GB hätten den Rechner überlaufen lassen, und in der
    Streamlit Cloud (2,7 GB) hätte schon eine Frequenz die App beendet.
    Zwei Drittel davon waren vermeidbar: die Teillisten und Triplets des
    Matrixaufbaus lagen während der ganzen Zerlegung im Speicher, und
    das Zählen der Einträge über ``lu.L``/``lu.U`` legte beide Faktoren
    als Kopie an (danach 3,4 statt 6,5 GB). Seit Gegenprobe 81 (eine
    Unbekannte je Mündung, Ordnung vorab) sind es ~0,4 GB; die Schranken
    unten sind unverändert.

    a) GEZÄHLT: nach der ersten Frequenz trifft die Bilanz aus Triplets,
       Einträgen von S und von L+U (Byte je Eintrag aus den
       Speicherformaten) die gemessene Spitze auf −3…+15 % (unter 0,1 GB
       auf 50 MB).
    b) VORAB: die Spanne aus dem Füllgesetz enthält die gemessene Spitze;
       die Triplets aus dem Gitter liegen 0…6 % über den gezählten (obere
       Schranke).
    c) ARBEITER: Grund + Gitter + Spitze (wie _prozesse_3d plant) deckt
       den ganzen Prozess."""
    A = _app()
    zeilen = []
    for name, fein in _FAELLE:
        d = _messen(A, name, fein)
        g = d["spitze"] - d["bau"]
        m = d["nach"]["loesung"][1]
        lo, hi = d["vorab"]["loesung"]
        was = f"{name} {'fein' if fein else 'grob'}"
        assert d["nach"]["gezaehlt"] and not d["vorab"]["gezaehlt"], was
        # a)
        if g > 0.1e9:
            assert 0.97 <= m / g <= 1.15, \
                f"a) {was}: Bilanz {m / 1e9:.3f} gegen {g / 1e9:.3f} GB"
        else:
            assert abs(m - g) <= 0.05e9, \
                f"a) {was}: Bilanz {m / 1e9:.3f} gegen {g / 1e9:.3f} GB"
        # b)
        assert lo <= 1.05 * g and hi >= g, \
            (f"b) {was}: vorab {lo / 1e9:.3f}–{hi / 1e9:.3f} GB, gemessen "
             f"{g / 1e9:.3f} GB")
        assert 1.0 <= d["T_vorab"] / d["roh"] <= 1.06, \
            f"b) {was}: Triplets vorab/gezählt {d['T_vorab'] / d['roh']:.3f}"
        # c)
        je = A._ARBEITER_GRUND + d["nach"]["kapsel"] + m
        assert d["spitze"] <= je, \
            (f"c) {was}: Arbeiter {d['spitze'] / 1e9:.3f} GB, geplant "
             f"{je / 1e9:.3f} GB")
        zeilen.append(f"{was} {g / 1e9:.2f} GB (Bilanz {m / g:.2f}, vorab "
                      f"{lo / 1e9:.2f}–{hi / 1e9:.2f})")
    print("Speicher je 3D-Frequenz: " + "; ".join(zeilen) + "  OK")
