# GNN Architecture Analysis & Enhancement Plan

## Current Architecture Summary

The project implements a **Clifford-Aware GNN for NGSIM US-101 Trajectory Prediction**. Here is a deep analysis of the current pipeline:

```mermaid
graph TD
    A["NGSIM Raw Data"] --> B["Parse + Clean + Feet→Metres"]
    B --> C["Kinematic Feature Construction<br/>(x, y, vx, vy, ax, ay)"]
    C --> D["Feature Normalization<br/>(zero-mean, unit-variance)"]
    D --> E["Scene Graph Construction<br/>(proximity edges, max 8 neighbours, 50m radius)"]
    E --> F["History Encoder<br/>LSTM(6→128, 2 layers)"]
    F --> G["Social GNN<br/>3× GATConv(128→128, 4 heads)<br/>+ Residual + LayerNorm"]
    G --> H["Trajectory Decoder<br/>MLP(128→256→128→50)"]
    H --> I["Multi-Horizon Eval<br/>(1s, 2s, 3s, 4s, 5s)"]
```

### Architecture Details

| Component | Current Implementation | Parameters |
|---|---|---|
| **History Encoder** | 2-layer LSTM, input=6, hidden=128, batch_first, dropout=0.1, LayerNorm output | ~135K |
| **Social GNN (Baseline)** | 3× GATConv(128, 32, heads=4), concat=True, edge_dim=128, dropout=0.1 + residual + LayerNorm | ~200K |
| **Clifford Edge Lift** | Linear(6→128) → SiLU → Linear(128→512) → chunk into 4 multivector channels → geometric mixing → LayerNorm | ~130K extra |
| **Trajectory Decoder** | Linear(128→256) → ReLU → Dropout(0.1) → Linear(256→128) → ReLU → Linear(128→50) | ~41K |
| **Total (baseline)** | ~375K parameters | — |

### Current Metrics (Smoke Test)

- **Smoke-test loss**: 5.79 (on CPU, 5 optimizer steps, 380 scenes)
- **Val ADE** (best after 10 epochs): 0.7019m
- **Val FDE** (best after 10 epochs): 1.4918m
- **Status**: Pipeline validated, full multi-seed training pending

---

## First-Principles Analysis: Strengths & Weaknesses

### ✅ What the Architecture Gets Right

1. **Residual connections + LayerNorm** per GAT layer — prevents gradient vanishing in the 3-layer GAT stack
2. **Relative targets** (Δx, Δy from current position) — eliminates absolute position bias
3. **Feature normalization** from training split only — prevents data leakage
4. **Edge features** include relative position, velocity, distance, and same-lane flag — good interaction encoding
5. **Clifford edge lift** decomposes edge features into multivector-like channels (scalar, e1, e2, bivector) — geometrically motivated

### ⚠️ Architectural Weaknesses Identified

#### 1. **LSTM History Encoder: Temporal Bottleneck**
The 2-layer LSTM compresses 30 timesteps × 6 features into a single 128-d vector via the final hidden state `h_n[-1]`. This is a severe information bottleneck:
- Only the **last** hidden state is used, discarding rich temporal context from all 30 steps
- LSTMs struggle with long-range dependencies even at 30 steps (3 seconds at 10Hz)
- **First-principles fix**: Replace with a Temporal Transformer encoder or use all hidden states with temporal attention pooling

#### 2. **Static Graph Construction**
Edges are built once per scene anchor frame using fixed distance threshold (50m) and max-neighbours (8). This means:
- The interaction graph doesn't evolve over the history window — vehicles that were far apart 3 seconds ago but are now close share no edge history
- **First-principles fix**: Temporal graph construction (per-timestep graphs or dynamic edge updates)

#### 3. **Decoder is Too Simple**
The MLP decoder (`128→256→128→50`) outputs all 50 future coordinates (25 steps × 2) in one shot. This:
- Cannot model sequential dependencies in the predicted trajectory
- Produces independent (x,y) pairs rather than a coherent path
- Has no notion of kinematic feasibility (e.g., continuity, acceleration bounds)
- **First-principles fix**: Autoregressive decoder or CVAE-based multi-modal decoder

#### 4. **Single-Mode Prediction**
The model outputs exactly one future trajectory. Real driving scenarios are inherently **multi-modal** — a vehicle might continue straight, change lanes, or brake. Single-mode prediction:
- Penalizes the model for choosing any one of multiple valid futures
- Inflates ADE/FDE when the ground truth picks the less likely mode
- **First-principles fix**: Gaussian Mixture or CVAE decoder for K best trajectories

#### 5. **Loss Function: Raw MSE on Flattened Output**
The decoder output (dim=50) is actually 25 (x,y) pairs, but the loss treats them as a flat 50-d vector. This:
- Gives equal weight to near-term and far-term predictions
- Doesn't account for the geometric structure of trajectories
- **First-principles fix**: Horizon-weighted loss (higher weight on near-term), or separate ADE-style loss per timestep

#### 6. **Clifford Lift: Pseudo-Geometric**
The current `CliffordEdgeLift` uses learned linear projections + tanh mixing to simulate multivector algebra. It doesn't implement true geometric products — the "scalar, e1, e2, bivector" split is heuristic, not algebraically grounded. While creative, this limits the geometric invariance guarantees.

---

## Proposed Enhancements (Priority-Ordered)

### Enhancement 1: Temporal Attention History Encoder ⭐⭐⭐
**Impact: HIGH | Complexity: MEDIUM**

Replace the LSTM with a lightweight Transformer encoder over the history sequence, followed by a learned temporal pooling.

```
Input: (N, 30, 6)  →  Linear(6→128)  →  PositionalEncoding(128)
→  2× TransformerEncoderLayer(d_model=128, nhead=4, dim_ff=256)
→  Temporal Attention Pooling  →  Output: (N, 128)
```

**Why**: Transformers capture long-range temporal dependencies without the sequential bottleneck of LSTMs. Temporal attention pooling aggregates all 30 timesteps instead of discarding them.

---

### Enhancement 2: Horizon-Weighted Loss ⭐⭐⭐
**Impact: HIGH | Complexity: LOW**

Apply linearly decaying weights across prediction horizons — near-term predictions get higher weight since they're more important for safety-critical applications.

```python
weights = torch.linspace(1.0, 0.5, FUTURE_STEPS).to(device)  # shape (50,)
# Or per-point: reshape pred & target to (N, 25, 2), compute per-step L2
per_step_loss = ((pred_xy - target_xy)**2).sum(dim=-1)  # (N, 25)
weighted_loss = (per_step_loss * weights[:25]).mean()
```

**Why**: Early trajectory errors propagate — getting the first 1-2 seconds right is more critical than second 5. This also naturally reduces the variance of the loss signal.

---

### Enhancement 3: Multi-Modal Decoder (K=6 Trajectories) ⭐⭐
**Impact: HIGH | Complexity: HIGH**

Replace the single-trajectory MLP decoder with a multi-modal head that outputs K candidate trajectories with associated probabilities:

```
h → Linear(128→K×256) → reshape → K parallel decoders → K trajectories
h → Linear(128→K) → Softmax → K probabilities
```

Use **Winner-Takes-All (WTA)** or **minADE** loss: only backpropagate through the best-matching trajectory.

**Why**: This is the single biggest architectural change that would make the model competitive with modern methods (Social GAN, LaneGCN, etc.). Multi-modal prediction is essentially required for NGSIM lane-change scenarios.

---

### Enhancement 4: GATv2 Upgrade ⭐⭐
**Impact: MEDIUM | Complexity: LOW**

Replace `GATConv` with `GATv2Conv` from PyG. GATv2 fixes a fundamental expressiveness limitation in the original GAT where the ranking of attention coefficients is **static** — i.e., the attention doesn't truly depend on the query node. GATv2 uses dynamic attention via:

```
a(Wh_i || Wh_j)  →  a(W[h_i || h_j])
```

This is a drop-in replacement with identical API.

---

### Enhancement 5: Autoregressive Refinement Stage ⭐
**Impact: MEDIUM | Complexity: MEDIUM**

Add a lightweight GRU that takes the initial MLP-decoded trajectory and refines it step-by-step, ensuring temporal coherence:

```
Initial: MLP decoder → (N, 25, 2) raw prediction
Refinement: GRU(input_size=2, hidden_size=64) → Linear(64→2)
  for t in range(25):
    h_t, hidden = GRU(raw_pred[:, t, :], hidden)
    refined[:, t, :] = raw_pred[:, t, :] + Linear(h_t)
```

**Why**: This adds sequential inductive bias to the output, ensuring kinematic plausibility without the computational cost of a full autoregressive decoder.

---

## Open Questions

> [!IMPORTANT]
> **Q1**: Should we pursue the full multi-modal decoder (Enhancement 3) now, or defer it to a later phase? It's the highest-impact change but requires significant refactoring of the training loop, loss function, and evaluation metrics (minADE/minFDE vs ADE/FDE).

> [!IMPORTANT]
> **Q2**: The current environment is **CPU-only locally** (PyTorch 2.8.0+cpu) with an A100 available remotely via SSH (but currently with permission issues). Which enhancements should we prototype locally on CPU vs. defer to GPU training? The Transformer encoder will be significantly more expensive on CPU.

> [!IMPORTANT]
> **Q3**: Do you want me to implement enhancements **in the existing notebook** (`GNN.ipynb`), or create a new **modular Python package** with separate files for models, data, training, and evaluation? The notebook is already 2700+ lines and becoming unwieldy.

---

## Verification Plan

### Automated Tests
1. **Smoke test**: Run 5-epoch training with each enhancement individually, verify loss convergence
2. **A/B comparison**: Train baseline vs. enhanced model with same seed, compare ADE/FDE at all 5 horizons
3. **Parameter count**: Verify each enhancement's parameter overhead stays within budget

### Manual Verification
1. Qualitative trajectory plots: overlay predicted vs. ground-truth for lane-change, free-flow, congestion scenarios
2. Timing benchmarks: measure per-batch inference time for each variant

---

## Summary

The current architecture is a solid foundation — the Clifford-aware GAT with residual connections and proper normalization is well-engineered. The primary bottlenecks are:

1. **The LSTM temporal encoder** (information bottleneck)
2. **Single-mode prediction** (can't handle multi-modal futures)
3. **Flat MSE loss** (no horizon awareness)
4. **Original GAT** (static attention ranking)

Enhancements 1-4 above, applied incrementally, should yield meaningful ADE/FDE improvements while keeping the architecture tractable for your research goals.
