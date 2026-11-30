# title: Fast Fourier Transform & Signal Filtering
# family: Signal processing
# level: Intermediate
# summary: See a signal as a sum of frequencies, then filter noise away in the frequency domain.
# idea: The DFT expresses a signal as a sum of sines. The FFT computes it in O(n log n) by splitting the transform into even and odd halves recursively. Zeroing out noisy frequencies and inverting gives a clean signal. The spectrogram shows how frequency content changes over time.
# pros: Turns convolution into multiplication | Universal in audio, images, communications
# cons: Assumes stationarity | Spectral leakage without windowing
# complexity: O(n log n)
# tags: FFT, frequency, spectrum, filter
import time
import numpy as np
import matplotlib.pyplot as plt


def fft(x):
    n = len(x)
    if n == 1:
        return x
    even, odd = fft(x[::2]), fft(x[1::2])
    w = np.exp(-2j * np.pi * np.arange(n // 2) / n)
    return np.concatenate([even + w * odd, even - w * odd])


rng = np.random.default_rng(0)
fs = 512
t = np.arange(fs * 2) / fs
clean = np.sin(2 * np.pi * 5 * t) + 0.6 * np.sin(2 * np.pi * 23 * t)
noisy = clean + rng.normal(0, 1.2, len(t))
F = fft(noisy.astype(complex))
assert np.allclose(F, np.fft.fft(noisy))
freqs = np.fft.fftfreq(len(t), 1 / fs)
mask = np.abs(freqs) < 30
filt = np.fft.ifft(F * mask).real
print(
    f"noise level (RMSE vs clean): before {np.sqrt(((noisy - clean) ** 2).mean()):.3f} -> after low-pass {np.sqrt(((filt - clean) ** 2).mean()):.3f}"
)
n = 2**11
x = rng.random(n)
xc = x.astype(complex)
t0 = time.perf_counter()
[np.exp(-2j * np.pi * np.outer(np.arange(n), np.arange(n)) / n) @ xc]
t_dft = time.perf_counter() - t0
t0 = time.perf_counter()
fft(xc)
t_fft = time.perf_counter() - t0
print(f"naive DFT matrix (n={n}): {t_dft * 1000:.0f} ms | recursive FFT: {t_fft * 1000:.0f} ms")
fig, ax = plt.subplots(2, 2, figsize=(13, 6.4))
ax[0, 0].plot(t[:300], noisy[:300], color="#9aa0a6", lw=0.8, label="noisy")
ax[0, 0].plot(t[:300], clean[:300], "g", label="clean")
ax[0, 0].legend()
ax[0, 0].set_title("Time domain")
half = len(t) // 2
ax[0, 1].plot(freqs[:half][:200], np.abs(F[:half][:200]) / half)
ax[0, 1].set(title="Spectrum: peaks at 5 Hz and 23 Hz", xlabel="Hz")
ax[1, 0].plot(t[:300], filt[:300], "r", label="filtered")
ax[1, 0].plot(t[:300], clean[:300], "g--", label="clean")
ax[1, 0].legend()
ax[1, 0].set_title("After low-pass filter")
chirp = np.sin(2 * np.pi * (10 + 40 * t / 2) * t)
ax[1, 1].specgram(chirp, NFFT=128, Fs=fs, noverlap=96, cmap="magma")
ax[1, 1].set(title="Spectrogram of a rising chirp", xlabel="time (s)", ylabel="Hz")
ax[1, 1].grid(False)
plt.tight_layout()
plt.show()
