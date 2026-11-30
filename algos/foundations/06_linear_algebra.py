# title: Linear Algebra for ML
# family: Mathematics
# level: Intermediate
# summary: Vectors, matrix transforms, eigenvectors, SVD and least squares, seen geometrically.
# idea: A matrix is a linear transformation: it stretches and rotates space. Eigenvectors are the directions it only stretches (by the eigenvalue). SVD splits any matrix into rotate-scale-rotate and gives the best low-rank approximation. Least squares projects a target vector onto the column space of the data. PCA, linear regression and embeddings are all this.
# pros: Unifies PCA, regression, embeddings | Fast numeric libraries
# cons: Hard to visualise beyond 3-D | Ill-conditioned matrices amplify error
# complexity: O(n^3) for decomposition of an n x n matrix
# tags: eigenvectors, SVD, projection, least squares, low-rank
import numpy as np
import matplotlib.pyplot as plt

A = np.array([[2.0, 1.0], [1.0, 1.5]])
vals, vecs = np.linalg.eigh(A)
print("eigenvalues:", vals.round(3))
print("check A v = lambda v:", np.allclose(A @ vecs[:, 1], vals[1] * vecs[:, 1]))

# unit circle mapped by A becomes an ellipse whose axes are the eigenvectors
th = np.linspace(0, 2 * np.pi, 200)
circle = np.vstack([np.cos(th), np.sin(th)])
ell = A @ circle

# least squares as projection: fit y = a + b x
rng = np.random.default_rng(0)
x = rng.uniform(0, 10, 40)
y = 1.5 + 0.8 * x + rng.normal(0, 1, 40)
X = np.column_stack([np.ones_like(x), x])
beta = np.linalg.solve(X.T @ X, X.T @ y)  # normal equations
print("least-squares coefficients:", beta.round(3), "(true 1.5, 0.8)")
resid = y - X @ beta
print("residual is orthogonal to columns of X:", np.allclose(X.T @ resid, 0, atol=1e-8))

# SVD low-rank approximation of an image-like matrix
yy, xx = np.mgrid[-1:1:80j, -1:1:80j]
img = np.sin(6 * xx) * np.cos(4 * yy) + (xx**2 + yy**2 < 0.3) + rng.normal(0, 0.05, xx.shape)
U, s, Vt = np.linalg.svd(img, full_matrices=False)
ranks = [1, 3, 8]
approx = {r: (U[:, :r] * s[:r]) @ Vt[:r] for r in ranks}
for r in ranks:
    print(f"rank {r}: relative error {np.linalg.norm(img - approx[r]) / np.linalg.norm(img):.3f}")

fig, ax = plt.subplots(2, 3, figsize=(13, 7.5))
ax[0, 0].plot(*circle, label="unit circle")
ax[0, 0].plot(*ell, label="after A")
for i in range(2):
    v = vecs[:, i] * vals[i]
    ax[0, 0].arrow(0, 0, v[0], v[1], head_width=0.08, color="C3")
ax[0, 0].set_aspect("equal")
ax[0, 0].legend()
ax[0, 0].set_title("A stretches along eigenvectors (red)")
ax[0, 1].scatter(x, y, s=14)
ax[0, 1].plot([0, 10], [beta[0], beta[0] + 10 * beta[1]], "C3")
ax[0, 1].set_title("Least squares fit")
ax[0, 2].semilogy(s, "o-")
ax[0, 2].set(title="Singular values of the image", xlabel="index")
ax[1, 0].imshow(img, cmap="gray")
ax[1, 0].set_title("original")
for a_, r in zip(ax[1, 1:], ranks[1:]):
    a_.imshow(approx[r], cmap="gray")
    a_.set_title(f"rank-{r} SVD approximation")
plt.tight_layout()
plt.show()
