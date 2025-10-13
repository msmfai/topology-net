# Model 4: Hierarchical Set-Based Topological Transformer

## Concept: "Set of Sets" Representation

This model treats molecular topology as a **set of topological features**, where each topological feature contains a **set of atoms**.

### Representation Structure

```
Molecule
  └─ Set of Topological Features (β0, β1)
       └─ Each Feature contains:
            - Birth/Death times
            - Betti number
            - SET of atom indices involved
```

## Key Innovation

Previous models (1-3) tagged each topological feature with a single element pair type (C-C, C-H, H-H). This was overly reductive because:

- A β0 feature (component merge) involves **many atoms**, not just 2
- A β1 feature (loop) involves **at least 3 atoms** in a cycle
- Reducing an entire atom set to one pair loses critical information

## Architecture: Hierarchical Attention

### Three-Level Information Flow

The model alternates between three types of operations across multiple layers:

#### 1. **Intra-Topological Attention** (Atoms → Topology)
- **Purpose**: Aggregate atom information within each topological feature
- **Mechanism**: Use attention to pool atom embeddings into a summary for each topology feature
- **Direction**: Bottom-up (atoms to topology)

#### 2. **Inter-Topological Attention** (Topology ↔ Topology)
- **Purpose**: Allow topological features to communicate with each other
- **Mechanism**: Standard self-attention between topology feature embeddings
- **Direction**: Lateral (topology to topology)

#### 3. **Broadcasting** (Topology → Atoms)
- **Purpose**: Send learned topological patterns back to individual atoms
- **Mechanism**: Attention where atoms query their associated topological features
- **Direction**: Top-down (topology to atoms)

### Multi-Layer Iteration

These three operations repeat for N layers (default 3), allowing information to flow:
```
Layer 1: Atoms → Topo → Atoms
Layer 2: Atoms → Topo → Atoms
Layer 3: Atoms → Topo → Atoms
```

Each iteration refines both atomic and topological representations.

## Implementation Details

### Atom Set Tracking

Modified persistence homology computation to track complete atom sets:

```python
# β0 features track all atoms in merged components
persistent_homology_0d_with_atoms()
  → Returns: [(birth, death, {atom_idx_1, atom_idx_2, ...}), ...]

# β1 features track all atoms in detected loops
persistent_homology_1d_with_atoms()
  → Returns: [(birth, death, {atom_idx_i, atom_idx_j, atom_idx_k}), ...]
```

### Embeddings

**Atom Embeddings**:
- Input: `[is_carbon, is_hydrogen]` (2D one-hot)
- Projected to d_model dimensional space

**Topological Embeddings**:
- Betti number (categorical: β0 or β1)
- Birth time (continuous)
- Death time (continuous)
- Persistence (death - birth)
- All combined additively

### Attention Mechanisms

**Intra-topological**:
```python
# For each topology feature, aggregate its atom set
atoms_in_feature = atom_embeddings[atom_set]
summary = MultiHeadAttention(
    query=topo_embedding,
    key=atoms_in_feature,
    value=atoms_in_feature
)
```

**Inter-topological**:
```python
# Standard self-attention between all topology features
topo_updated = SelfAttention(topo_embeddings)
```

**Broadcasting**:
```python
# For each atom, gather info from its associated topology features
for atom in atoms:
    relevant_topos = [topo for topo in topos if atom in topo.atom_set]
    atom_update = MultiHeadAttention(
        query=atom_embedding,
        key=relevant_topos,
        value=relevant_topos
    )
```

### Handling Multi-membership

Atoms can belong to multiple topological features (e.g., an atom in multiple loops). The model:
1. Accumulates updates from all relevant topology features
2. Averages updates by the number of features the atom belongs to

## Comparison to Previous Models

| Model | Representation | Element Info |
|-------|---------------|-------------|
| Model 1 (GCN) | Graph nodes/edges | Element type per node |
| Model 2 (Topo) | Persistence tokens | None |
| Model 3 (Element-Enriched) | Persistence tokens | **Single pair per token** |
| **Model 4 (Hierarchical)** | **Set of Sets** | **Complete atom sets** |

## Expected Benefits

1. **Richer representation**: Full atom sets vs single pairs
2. **Bidirectional flow**: Information moves both up and down the hierarchy
3. **Adaptive aggregation**: Attention learns how to weight atoms within features
4. **Cross-feature reasoning**: Topological features can share information

## Running the Model

```bash
uv run test_hierarchical.py
```

This will train Model 4 with early stopping and report performance metrics.

## Hypothesis

We expect Model 4 to outperform Model 3 (element-enriched) because:
- It captures complete atomic context within each topological feature
- It enables multi-level reasoning through hierarchical attention
- It maintains atomic-level granularity while leveraging topological structure

The ablation study will determine if this added complexity translates to improved predictive performance.
