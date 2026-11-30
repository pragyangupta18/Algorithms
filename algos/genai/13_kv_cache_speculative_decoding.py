# title: LLM Serving: KV Cache & Speculative Decoding
# family: Efficient inference
# level: Advanced
# summary: Speed up autoregressive text generation 2-4x by caching keys/values and verifying fast speculative draft tokens.
# idea: Autoregressive decoding generates one token at a time. Without caching, the model re-computes Key and Value matrices for all past tokens at every step O(T^2). KV Caching stores previous K and V states so each step only computes attention for the single new token O(T). Speculative Decoding takes this further: a tiny fast 'Draft Model' generates K draft tokens cheaply, and the large 'Target Model' verifies all K tokens in parallel in a single forward pass, accepting matches with zero degradation in distribution fidelity.
# pros: 2x - 4x end-to-end latency reduction | Zero loss in text quality | KV Cache converts quadratic compute to linear
# cons: KV Cache consumes substantial GPU VRAM | Draft model must be well-aligned with target model distribution
# complexity: KV Cache step: O(T x d) vs full recompute O(T^2 x d)
# tags: KV Cache, speculative decoding, LLM serving, inference acceleration, vLLM
import numpy as np
import matplotlib.pyplot as plt

# Simulate Autoregressive Attention with and without KV Cache
T_max = 60
d = 32
rng = np.random.default_rng(42)

W_q = rng.normal(0, 0.2, (d, d))
W_k = rng.normal(0, 0.2, (d, d))
W_v = rng.normal(0, 0.2, (d, d))

# Track computational FLOPs / operations per generated token
flops_no_cache = []
flops_kv_cache = []

# Cumulative generation steps
for t in range(1, T_max + 1):
    # Without KV Cache: recompute Q, K, V for all t tokens + t x t attention matrix
    flops_no_cache.append(3 * (t * d * d) + (t * t * d))
    # With KV Cache: compute Q, K, V for only 1 new token + 1 x t attention against cached K
    flops_kv_cache.append(3 * (1 * d * d) + (1 * t * d))

print(f"KV Cache Compute Efficiency ({T_max} generated tokens):")
print(f"  Total operations without cache : {sum(flops_no_cache):,}")
print(f"  Total operations with KV cache : {sum(flops_kv_cache):,}")
print(f"  Speedup Factor                 : {sum(flops_no_cache) / sum(flops_kv_cache):.1f}x reduction in attention FLOPs!")

# 2. Speculative Decoding Simulation
# Target Model distribution P(x) and Fast Draft Model distribution Q(x)
vocab_size = 20
K_spec = 4  # draft lookahead length
num_tokens_to_generate = 40

# Simulate acceptance rate of draft model predictions
draft_acceptance_history = []
target_forward_passes = 0
tokens_generated = 0

while tokens_generated < num_tokens_to_generate:
    target_forward_passes += 1
    # Draft model generates K_spec tokens quickly
    accepted_in_this_pass = 0
    for _ in range(K_spec):
        # acceptance probability ~ 75% for a well-aligned draft model
        if rng.random() < 0.75 and (tokens_generated + accepted_in_this_pass) < num_tokens_to_generate:
            accepted_in_this_pass += 1
        else:
            break
    # Target model verifies all draft tokens in parallel and generates 1 bonus token
    total_new = accepted_in_this_pass + 1
    tokens_generated += total_new
    draft_acceptance_history.append(accepted_in_this_pass)

avg_tokens_per_step = tokens_generated / target_forward_passes
print(f"\nSpeculative Decoding Simulation:")
print(f"  Target model forward passes needed : {target_forward_passes}")
print(f"  Total tokens generated             : {tokens_generated}")
print(f"  Tokens generated per target pass   : {avg_tokens_per_step:.2f}x speedup over standard autoregressive!")

# Visualisation
fig, ax = plt.subplots(1, 2, figsize=(14, 5))

# FLOPs comparison curve: Quadratic vs Linear
steps = np.arange(1, T_max + 1)
ax[0].plot(steps, flops_no_cache, "r-", lw=2, label="Without Cache (O(T²) recomputation)")
ax[0].plot(steps, flops_kv_cache, "g-", lw=2, label="With KV Cache (O(T) linear)")
ax[0].set_xlabel("Generation Step (Context Length T)")
ax[0].set_ylabel("FLOPs per Generated Token")
ax[0].set_title("KV Cache: Eliminating Attention Redundancy")
ax[0].legend()
ax[0].grid(True, alpha=0.3)

# Speculative Decoding: Tokens accepted per verification pass
passes = np.arange(1, len(draft_acceptance_history) + 1)
ax[1].bar(passes, [a + 1 for a in draft_acceptance_history], color="#1a73e8", width=0.6, label="Accepted Draft + Target Token")
ax[1].axhline(1.0, color="#d93025", linestyle="--", lw=1.5, label="Standard Autoregressive (1 token/pass)")
ax[1].set_xlabel("Target Model Verification Forward Pass")
ax[1].set_ylabel("Tokens Emitted")
ax[1].set_title(f"Speculative Decoding ({avg_tokens_per_step:.2f} Tokens / Target Pass)")
ax[1].legend()
ax[1].grid(True, alpha=0.3, axis="y")

plt.tight_layout()
plt.show()
