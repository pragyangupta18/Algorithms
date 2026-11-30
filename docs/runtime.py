"""Runs inside Pyodide (web worker) after prelude.py. Captures every figure shown by plt.show()."""
import base64
import io

import matplotlib.pyplot as plt

_algolab_images = []


def _algolab_capture():
    for num in plt.get_fignums():
        fig = plt.figure(num)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=110, facecolor="white")
        _algolab_images.append(base64.b64encode(buf.getvalue()).decode())
    plt.close("all")


def _algolab_show(*args, **kwargs):
    _algolab_capture()


plt.show = _algolab_show


def _algolab_flush():
    _algolab_capture()  # figures the user forgot to show()
    out = list(_algolab_images)
    _algolab_images.clear()
    return out
