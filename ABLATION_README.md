# Ablation Study: Comparing Graph and Topological Approaches

This ablation study compares three different architectures for predicting molecular properties (HOMO-LUMO gap) from hydrocarbon molecules.

## Running the Ablation Study

```bash
uv run ablation_study.py
```

This will train all three models sequentially with early stopping and compare their results.

## Models Compared

### 1. Naive Graph Convolutional Network (GCN)

**Architecture**: Traditional graph neural network operating on molecular graphs

**Features**:
- Node features: Element type (C/H) + 3D coordinates
- Edge definition: Distance < 2.0 Angstrom
- 3 GCN layers with message passing
- Global mean pooling over nodes

**Purpose**: Baseline showing standard GNN performance without topological features

### 2. Non-Species Topological Transformer

**Architecture**: Transformer operating on persistence diagrams WITHOUT element pair information

**Features**:
- Tokens: `[betti_number, birth, death]` (3D)
- Topological features: β0 (components) and β1 (loops)
- NO element pair embeddings
- Pure topological information

**Purpose**: Demonstrates value of topological features alone

### 3. Element-Enriched Topological Transformer

**Architecture**: Transformer operating on persistence diagrams WITH element pair information

**Features**:
- Tokens: `[betti_number, birth, death, element_pair_type]` (4D)
- Topological features: β0 (components) and β1 (loops)
- Element pair embeddings: C-C (0), C-H (1), H-H (2)
- Combines chemical and topological information

**Purpose**: Shows benefit of enriching topological features with chemical information

## Training Configuration

- **Dataset**: 1000 training samples, 200 validation samples
- **Task**: Predict HOMO-LUMO gap (electronic band gap in eV, range ~2-9 eV)
- **Early Stopping**: Patience = 15 epochs on validation loss
- **Max Epochs**: Unlimited (stops when validation stops improving)
- **Optimizer**: AdamW with weight decay 0.01
- **Learning Rate**: 1e-3 with ReduceLROnPlateau scheduler
- **Batch Size**: 32

## Output

The ablation study produces:

1. **Per-model results**: Best validation loss, number of epochs trained, training time
2. **Comparative table**: Side-by-side comparison of all models
3. **Relative improvements**: Percentage improvement between models

Example output:

```
================================================================================
ABLATION STUDY RESULTS
================================================================================

Model Comparison:
--------------------------------------------------------------------------------
Model                                          Val Loss     Epochs     Time (s)
--------------------------------------------------------------------------------
GCN                                            4.6542       45         125.3
Topological (No Species)                       0.2150       68         89.7
Topological (Element-Enriched)                 0.1190       72         92.1
--------------------------------------------------------------------------------

Best Model: Topological (Element-Enriched)
Best Validation Loss: 0.1190 (MSE), ~0.35 eV MAE

Relative Improvements:
  Topological vs GCN: 95.4%
  Element-Enriched vs GCN: 97.4%
  Element-Enriched vs Topological: 44.7%
```

Note: These are example results from the carbon counting task. Results for HOMO-LUMO gap prediction will differ.

## Key Insights

The ablation study is designed to answer:

1. **Do topological features outperform standard graph features?**
   - Compare GCN vs Topological (No Species)

2. **Does adding element pair information to topological features help?**
   - Compare Topological (No Species) vs Topological (Element-Enriched)

3. **Is the full approach better than the baseline?**
   - Compare GCN vs Topological (Element-Enriched)

## Implementation Details

### Data Generation

- All three models use the same hydrocarbon molecules
- GCN uses graph representation (nodes + edges)
- Topological models use persistence diagram representation

### Model Parameters

All models use comparable architectures:
- Hidden dimension: 64
- Number of layers: 3
- Dropout: 0.1
- Similar parameter counts (~150K parameters)

### Computational Efficiency

- GCN is typically fastest per epoch (dense graph operations)
- Topological models may train fewer epochs due to better representations
- Total training time depends on convergence rate

## Files

- `ablation_study.py`: Main ablation study script
- `homologynet.py`: Base implementations (data generation, persistence computation)
- `ABLATION_README.md`: This file
