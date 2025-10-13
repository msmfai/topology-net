# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

HomologyNet is a PyTorch Lightning implementation of a transformer-based neural network that operates on persistent homology features to predict molecular properties. The project uses topological data analysis (TDA) to extract features from hydrocarbon molecules.

## Running the Code

**Run training:**
```bash
uv run homologynet.py
```

This will:
1. Generate synthetic hydrocarbon dataset (1000 train, 200 validation samples)
2. Compute persistent homology features (β0 and β1)
3. Train transformer model for 50 epochs
4. Display test predictions on validation samples

## Architecture Overview

### Data Pipeline (Lines 160-273)

**HydrocarbonDataset**: Generates random hydrocarbon molecules with 3-12 carbon atoms
- Creates 3D coordinates for both carbon and hydrogen atoms
- Each carbon gets 2-3 hydrogen atoms at ~1.1 Angstrom distance
- Tracks element types for all atoms ('C' or 'H')
- Computes distance matrices and element pair matrices
- Extracts persistent homology features with element pair information

**collate_persistence_batch**: Custom collator that handles variable-length persistence diagrams
- Pads sequences to batch max length
- Returns tokens in format: `[betti_number, birth, death, element_pair_type]`
- Creates attention masks for padded positions

### Persistent Homology (Lines 14-154)

**Key Components:**
- `compute_distance_matrix`: Pairwise distances between all atoms
- `compute_element_pair_matrix`: Encodes atom pair types (C-C=0, C-H=1, H-H=2)
- `simple_persistent_homology_0d`: Union-Find algorithm tracking connected components (β0)
  - Returns: (birth, death, element_pair_type) for each feature
  - Element pair type corresponds to the edge that caused the merge
- `simple_persistent_homology_1d`: Triangle-based loop detection (β1)
  - Returns: (birth, death, dominant_element_pair_type) for each loop
  - Dominant pair is the edge that forms last (at birth time)

**Note**: The 1D homology is a heuristic approximation, not a full Rips complex computation.

### Model Architecture (Lines 279-405)

**PersistenceTransformer**: Pure transformer with NO positional encoding
- Birth/death values inherently encode position in scale-space
- **Token embedding combines 5 components**:
  - Betti number (β0 or β1) as categorical embedding (2 classes)
  - Birth time, death time, and persistence (death-birth) as continuous projections
  - **Element pair type (C-C, C-H, H-H) as categorical embedding (3 classes)**
- All embeddings are added together to form the final token representation
- 3 transformer encoder layers with pre-norm (norm_first=True)
- Mean pooling aggregation over non-padded tokens
- Regression head predicts number of carbon atoms

**Critical Detail**: Attention mask is inverted for PyTorch transformer (True = padding, False = attend)

### Training Configuration

- **Optimizer**: AdamW with 0.01 weight decay
- **Scheduler**: ReduceLROnPlateau monitoring val_loss (factor=0.5, patience=10)
- **Loss**: MSE for regression
- **Metrics**: MAE (mean absolute error)

## Important Implementation Notes

### PyTorch Version Compatibility
- `ReduceLROnPlateau` does not accept `verbose` parameter in newer PyTorch versions (2.8+)
- Use `mode='min'`, `factor=0.5`, `patience=10` without verbose flag

### Mask Convention

- Data mask: True = real token, False = padding
- Transformer mask: Inverted before passing to transformer (True = should NOT attend)
- See line 360: `attn_mask = ~mask`

### Token Format

Each persistence feature becomes a token: `[betti_number, birth, death, element_pair_type]`

- betti_number: 0 (connected components) or 1 (loops)
- birth: scale at which feature appears
- death: scale at which feature disappears
- element_pair_type: 0 (C-C), 1 (C-H), or 2 (H-H)

## Development Environment

- **Python**: 3.12+
- **Package Manager**: uv
- **Framework**: PyTorch Lightning 2.5.5+
- **Dependencies**: torch 2.8.0+, pytorch-lightning 2.5.5+
