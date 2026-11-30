# AlgoLab

An interactive library of algorithms. Read the idea, edit the code, press **Run**, and see the graphs and
output, all inside your browser. Python runs locally through WebAssembly ([Pyodide](https://pyodide.org)), so there is
no server, no sign-up, and nothing you type leaves your machine.

Includes a **10-stage Data Science & ML Roadmap** with milestone-by-milestone progress tracking saved to your browser.

**106 algorithms in 15 topics**

| Topic | What is inside |
|---|---|
| **Foundations** | NumPy essentials, Pandas essentials, SQLite basics & window functions, probability distributions & CLT, conditional probability & Bayes, linear algebra (SVD/projection), calculus & gradients, information theory (entropy/KL) |
| **Generative AI & LLMs** | BPE tokeniser, N-gram LM with perplexity, decoding strategies (temperature/top-k/top-p/beam), Tiny GPT trained from scratch, RAG retrieval (TF-IDF + recall@k), vector search (LSH & IVF), DDPM diffusion, LoRA low-rank fine-tuning, RLHF alignment, 8-bit & 4-bit quantisation |
| **Classical AI** | Minimax & alpha-beta pruning (Tic-Tac-Toe), constraint satisfaction (Sudoku & map colouring), A* planning (8-Puzzle heuristics), DPLL SAT solver (N-Queens), Bayesian network (explaining away), fuzzy logic controller, classical computer vision (filters, Sobel, Hough lines) |
| **Regression** | Linear, polynomial, ridge/lasso/elastic net, SVR, tree & KNN, gradient descent from scratch |
| **Classification** | Logistic, KNN, naive Bayes, SVM, decision tree, perceptron, LDA/QDA, 8-model showdown |
| **Ensemble** | Bagging, random forest, AdaBoost, gradient boosting, hist-GB/extra trees, stacking & voting |
| **Clustering** | K-Means (+variants), hierarchical (agglomerative and divisive), DBSCAN, OPTICS/HDBSCAN, GMM, spectral, mean-shift/affinity/BIRCH, comparison grid |
| **Dimensionality reduction** | PCA, kernel PCA/SVD/random projection, t-SNE, Isomap/LLE/MDS, LDA/ICA/NMF, autoencoder |
| **Anomaly detection** | Isolation forest, LOF, one-class SVM, statistical methods |
| **Data science** | Evaluation, learning curves & tuning, EDA, hypothesis testing, time series, recommenders, text mining, association rules, class imbalance (SMOTE/weights/thresholds), explainability (SHAP/PDP/permutation), drift detection (KS/PSI/domain classifier) |
| **Deep learning** | MLP backprop, optimisers, dropout & activations, CNN, RNN, LSTM, attention/Transformer, GAN, VAE, word embeddings, SOM & Hopfield |
| **Reinforcement learning** | Bandits, Q-learning, SARSA vs Q, REINFORCE & DQN |
| **Probabilistic** | Bayesian inference, MCMC, Gaussian processes, HMM, Kalman filter |
| **Optimisation** | Gradient descent, Newton/BFGS, genetic algorithm, annealing & PSO, linear programming |
| **Classic** | Sorting, graph search, dynamic programming, MST, FFT, hashing, Monte Carlo & Game of Life |

Deep-learning and generative-AI models are written in plain NumPy so every gradient is visible, and so they can run inside the browser without PyTorch or TensorFlow.

## Run locally

```bash
cd algolab
python3 build.py              # generates site/catalog.json from algos/
python3 -m http.server 8000 -d site
# open http://localhost:8000
```

The first Run downloads the Python runtime (~30 MB, then cached by the browser). It needs internet to reach the CDN.

## 10-Stage Data Science Roadmap

The interactive roadmap (`/#/roadmap`) organises the 106 topics into a complete learning path:

1. **Python & data tools** (NumPy, Pandas, SQL, sorting, hashing)
2. **Maths for ML** (Distributions, Bayes, linear algebra, calculus, information theory)
3. **Statistics & exploring data** (EDA, hypothesis tests, evaluation, Bayesian inference)
4. **Core machine learning** (Regression, classification, bias-variance, class imbalance)
5. **Ensembles & unsupervised learning** (Random forest, boosting, clustering, PCA, t-SNE, anomaly)
6. **Applied data science** (Time series, recommenders, text mining, explainability, drift detection)
7. **Deep learning** (MLP, optimisers, CNN, RNN, LSTM, attention, autoencoders, VAE, GAN)
8. **Generative AI & LLMs** (BPE, LM, decoding, Tiny GPT, RAG, vector search, LoRA, RLHF, quantisation, diffusion)
9. **Decision-making & classical AI** (Minimax, A* planning, CSP, SAT, Bayesian networks, fuzzy, RL)
10. **Going deeper** (Optimisation, Markov chains, Gaussian processes, HMM, classic CS algorithms)

You can mark topics completed directly on the roadmap or on each algorithm's page; your progress is saved to `localStorage`.

## Add an algorithm

Create `algos/<category>/NN_name.py` starting with a metadata header, then the runnable code:

```python
# title: My Algorithm
# family: Some family
# level: Beginner            # Beginner | Intermediate | Advanced
# summary: One line.
# idea: Two or three sentences on how it works.
# pros: first | second
# cons: first | second
# complexity: O(n log n)
# tags: a, b, c
import numpy as np
import matplotlib.pyplot as plt
...
plt.show()
```

Then `python3 build.py`. New categories go in `algos/categories.json`.

## Test

```bash
python3 tests/run_all.py           # every algorithm headlessly with CPython (fast)
python3 tests/ui_test.py           # UI end-to-end in Chrome (needs: pip install playwright)
python3 tests/browser_all.py       # every algorithm inside Pyodide in Chrome
```

## Deploy

The site is static, so any static host works. The output folder is `site/`, built by `python3 build.py`.

**GitHub Pages (free link: `https://<you>.github.io/<repo>/`)**

```bash
cd algolab
git init -b main && git add . && git commit -m "AlgoLab"
gh repo create algolab --public --source=. --push     # or create the repo on github.com and push
```

Then in the repo go to *Settings → Pages → Source: GitHub Actions*. [`.github/workflows/pages.yml`](.github/workflows/pages.yml)
builds and publishes on every push to `main`.

**Netlify / Vercel**: import the repo (root directory `algolab` if it lives inside a bigger repo). `netlify.toml` / `vercel.json` do the rest.

## Layout

```
algos/<category>/*.py   algorithm source + metadata header (single source of truth)
algos/categories.json   topic list
algos/roadmap.json      10-stage roadmap curriculum
build.py                bundles everything into site/catalog.json
site/                   the static web app (index.html, css/, js/, prelude.py, runtime.py)
tests/                  headless, UI and in-browser test runners
```
