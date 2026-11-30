# title: Multimodal AI: CLIP Contrastive Learning
# family: Multimodal models
# level: Advanced
# summary: Bridge text and images in a shared embedding space for zero-shot visual classification and cross-modal search.
# idea: CLIP (Contrastive Language-Image Pre-training) trains an Image Encoder and a Text Encoder simultaneously on (image, text) pairs. In a batch of N pairs, the model computes an N x N cosine similarity matrix S = (I_emb @ T_emb^T) / τ. Training maximizes similarity of the N correct (I_i, T_i) pairs while penalizing the N^2 - N incorrect combinations using a symmetric cross-entropy InfoNCE loss. At inference, zero-shot classification scores an image against text prompts like 'a photo of a [class]'.
# pros: High accuracy zero-shot transfer without task-specific retraining | Powers Stable Diffusion and DALL-E text conditioning
# cons: Needs massive paired datasets | Poor performance on fine-grained counting or spatial reasoning
# complexity: O(N^2 x d) per batch
# tags: CLIP, multimodal, contrastive learning, zero shot, vision language, OpenAI
import numpy as np
import matplotlib.pyplot as plt

# Simulate 4 visual concepts: [Cat, Dog, Car, Plane]
# Generate synthetic image representations (D_img = 16) and text representations (D_txt = 16)
rng = np.random.default_rng(42)
classes = ["cat", "dog", "car", "airplane"]
num_classes = len(classes)
N_samples_per_class = 20
N_total = num_classes * N_samples_per_class
d_shared = 8  # joint embedding dimension

# Ground truth concept prototypes in latent space
prototypes = rng.normal(0, 1, (num_classes, d_shared))
prototypes /= np.linalg.norm(prototypes, axis=1, keepdims=True)

# Generate image and text feature embeddings around prototypes
y_true = np.repeat(np.arange(num_classes), N_samples_per_class)
I_features = np.vstack([prototypes[c] + rng.normal(0, 0.25, (N_samples_per_class, d_shared)) for c in range(num_classes)])
T_features = np.vstack([prototypes[c] + rng.normal(0, 0.25, (N_samples_per_class, d_shared)) for c in range(num_classes)])

# Projection weights to joint multimodal space
W_i = rng.normal(0, 0.4, (d_shared, d_shared))
W_t = rng.normal(0, 0.4, (d_shared, d_shared))
temperature = 0.1  # softmax temperature tau
lr = 0.05

clip_loss_hist = []

# Contrastive Training Loop (Symmetric InfoNCE Loss)
for epoch in range(1, 121):
    # Linear projection + L2 normalization
    I_emb = I_features @ W_i
    I_emb /= np.linalg.norm(I_emb, axis=1, keepdims=True)

    T_emb = T_features @ W_t
    T_emb /= np.linalg.norm(T_emb, axis=1, keepdims=True)

    # N x N similarity matrix
    logits = (I_emb @ T_emb.T) / temperature
    labels = np.arange(N_total)

    # Image-to-text cross entropy loss
    exp_i = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    p_i = exp_i / np.sum(exp_i, axis=1, keepdims=True)
    loss_i = -np.mean(np.log(p_i[np.arange(N_total), labels] + 1e-8))

    # Text-to-image cross entropy loss
    exp_t = np.exp(logits.T - np.max(logits.T, axis=1, keepdims=True))
    p_t = exp_t / np.sum(exp_t, axis=1, keepdims=True)
    loss_t = -np.mean(np.log(p_t[np.arange(N_total), labels] + 1e-8))

    total_loss = (loss_i + loss_t) / 2.0
    clip_loss_hist.append(total_loss)

    # Backpropagation gradients
    d_logits = (p_i + p_t.T - 2.0 * np.eye(N_total)) / (2.0 * N_total * temperature)
    dW_i = I_features.T @ (d_logits @ T_emb)
    dW_t = T_features.T @ (d_logits.T @ I_emb)

    W_i -= lr * dW_i
    W_t -= lr * dW_t

# 2. Zero-Shot Classification Test
# Create 4 candidate text prompts: "a photo of a {class}"
candidate_texts = np.vstack([prototypes[c] + rng.normal(0, 0.1, d_shared) for c in range(num_classes)])
T_cand_emb = candidate_texts @ W_t
T_cand_emb /= np.linalg.norm(T_cand_emb, axis=1, keepdims=True)

# Test on 40 held-out images
test_y = rng.choice(num_classes, 40)
test_imgs = np.vstack([prototypes[c] + rng.normal(0, 0.3, d_shared) for c in test_y])
I_test_emb = test_imgs @ W_i
I_test_emb /= np.linalg.norm(I_test_emb, axis=1, keepdims=True)

# Zero-shot prediction by cosine similarity
zero_shot_logits = I_test_emb @ T_cand_emb.T
pred_y = np.argmax(zero_shot_logits, axis=1)
zero_shot_acc = (pred_y == test_y).mean()

print(f"CLIP Contrastive Training Loss: {clip_loss_hist[0]:.4f} -> {clip_loss_hist[-1]:.4f}")
print(f"Zero-Shot Classification Accuracy across 4 classes: {zero_shot_acc*100:.1f}%")

# Visualisation
fig, ax = plt.subplots(1, 2, figsize=(14, 5))

# Contrastive Loss Curve
ax[0].plot(clip_loss_hist, color="#1a73e8", lw=2)
ax[0].set_xlabel("Epoch")
ax[0].set_ylabel("Symmetric InfoNCE Loss")
ax[0].set_title("CLIP Contrastive Learning Convergence")
ax[0].grid(True, alpha=0.3)

# Similarity Matrix Heatmap between Images and Candidate Text Prompts
im = ax[1].imshow(zero_shot_logits[:16], aspect="auto", cmap="viridis")
ax[1].set_xticks(range(num_classes))
ax[1].set_xticklabels([f"prompt:\n'photo of {c}'" for c in classes], fontsize=8)
ax[1].set_yticks(range(16))
ax[1].set_yticklabels([f"Img #{i} ({classes[test_y[i]]})" for i in range(16)], fontsize=7)
ax[1].set_title(f"Zero-Shot Prediction Heatmap ({zero_shot_acc*100:.0f}% Acc)")
plt.colorbar(im, ax=ax[1], label="Cosine Similarity")

plt.tight_layout()
plt.show()
