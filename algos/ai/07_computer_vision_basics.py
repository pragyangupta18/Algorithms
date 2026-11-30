# title: Computer Vision Basics: Filters, Edges & Hough Lines
# family: Computer vision
# level: Intermediate
# summary: Convolve an image to blur and find edges, then vote in Hough space to detect straight lines.
# idea: A filter slides a small kernel over the image, replacing each pixel by a weighted sum of its neighbours: a Gaussian kernel blurs, Sobel kernels measure horizontal and vertical brightness change. The gradient magnitude highlights edges. The Hough transform lets every edge pixel vote for all lines (ρ, θ) passing through it; true lines collect many votes and show up as peaks. CNNs learn these kernels instead of hand-designing them.
# pros: Fast, no training | Interpretable | Hough is robust to gaps and noise
# cons: Hand-tuned thresholds | Fails on complex textures | Only finds simple shapes
# complexity: Convolution O(N k^2) per image of N pixels
# tags: convolution, Sobel, edge detection, Hough transform, image processing
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import convolve2d

rng = np.random.default_rng(0)
N = 120
img = np.zeros((N, N))
img[30:90, 25:60] = 0.6  # a rectangle
yy, xx = np.mgrid[0:N, 0:N]
img[(yy - 60) ** 2 + (xx - 90) ** 2 < 18**2] = 1.0  # a disc
for i in range(N):  # one diagonal line, 3 pixels thick
    img[i, max(0, 118 - i) : max(0, 121 - i)] = 1.0
noisy = img + rng.normal(0, 0.12, img.shape)


def gaussian(k=7, s=1.4):
    a = np.arange(k) - k // 2
    g = np.exp(-(a[:, None] ** 2 + a[None] ** 2) / (2 * s * s))
    return g / g.sum()


blur = convolve2d(noisy, gaussian(), mode="same", boundary="symm")
Sx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
gx = convolve2d(blur, Sx, mode="same", boundary="symm")
gy = convolve2d(blur, Sx.T, mode="same", boundary="symm")
mag = np.hypot(gx, gy)
edges = mag > 0.45 * mag.max()
raw_mag = np.hypot(convolve2d(noisy, Sx, mode="same"), convolve2d(noisy, Sx.T, mode="same"))
print(f"noise level: raw image std of flat area = {noisy[5:20, 5:20].std():.3f}, after blur = {blur[5:20, 5:20].std():.3f}")
print(f"edge pixels found: {edges.sum()} | edge strength on true edge vs flat area: {mag[60, 59]:.2f} vs {mag[10, 10]:.2f}")

# Hough transform for lines
thetas = np.deg2rad(np.arange(0, 180))
diag = int(np.ceil(np.hypot(N, N)))
acc = np.zeros((2 * diag, len(thetas)))
ys, xs = np.nonzero(edges)
for t_i, th in enumerate(thetas):
    rho = np.round(xs * np.cos(th) + ys * np.sin(th)).astype(int) + diag
    np.add.at(acc, (rho, t_i), 1)
flat = np.argsort(acc.ravel())[::-1]
peaks = []


def same_line(r1, t1, r2, t2):
    """(rho, theta) and (-rho, theta - 180) describe the same line, so compare with wrap-around."""
    if abs(t1 - t2) <= 8 and abs(r1 - r2) <= 6:
        return True
    return abs(t1 - t2) >= 172 and abs((r1 - diag) + (r2 - diag)) <= 6


for idx in flat:
    r_i, t_i = divmod(idx, len(thetas))
    if not any(same_line(r_i, t_i, p[0], p[1]) for p in peaks):
        peaks.append((r_i, t_i, acc[r_i, t_i]))
    if len(peaks) == 6:
        break
print("strongest Hough lines (rho, angle, votes):", [(p[0] - diag, int(np.rad2deg(thetas[p[1]])), int(p[2])) for p in peaks])

fig, ax = plt.subplots(2, 3, figsize=(13, 8))
for a_, im, t in zip(ax.ravel()[:4], [noisy, blur, mag, edges], ["Noisy image", "Gaussian blur", "Sobel gradient magnitude", "Edges (threshold)"]):
    a_.imshow(im, cmap="gray")
    a_.set_title(t)
    a_.grid(False)
    a_.axis("off")
ax[1, 1].imshow(acc, aspect="auto", cmap="magma", extent=[0, 180, diag, -diag])
ax[1, 1].scatter([np.rad2deg(thetas[p[1]]) for p in peaks], [p[0] - diag for p in peaks], s=50, facecolors="none", edgecolors="c")
ax[1, 1].set(title="Hough space (bright peaks = lines)", xlabel="angle θ°", ylabel="ρ")
ax[1, 2].imshow(img, cmap="gray")
for r_i, t_i, _ in peaks[:3]:
    rho, th = r_i - diag, thetas[t_i]
    ts = np.linspace(-200, 200, 2)
    ax[1, 2].plot(rho * np.cos(th) - ts * np.sin(th), rho * np.sin(th) + ts * np.cos(th), "r", lw=1.5)
ax[1, 2].set(xlim=(0, N), ylim=(N, 0), title="Detected lines (red)")
ax[1, 2].grid(False)
plt.tight_layout()
plt.show()
