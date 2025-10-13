import torch
import torch.nn as nn
import pytorch_lightning as pl
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import List, Tuple, Optional, Dict, Set
import warnings
warnings.filterwarnings('ignore')

from homologynet import (
    compute_distance_matrix,
    HydrocarbonDataset,
)

# ============================================================================
# ENHANCED PERSISTENCE COMPUTATION WITH ATOM SETS
# ============================================================================

def compute_element_features(elements: List[str]) -> np.ndarray:
    """
    Convert element list to feature matrix.
    Returns: (n_atoms, n_features) where features = [is_carbon, is_hydrogen]
    """
    n = len(elements)
    features = np.zeros((n, 2), dtype=np.float32)

    for i, elem in enumerate(elements):
        if elem == 'C':
            features[i, 0] = 1.0  # is_carbon
        else:  # 'H'
            features[i, 1] = 1.0  # is_hydrogen

    return features

def persistent_homology_0d_with_atoms(distances: np.ndarray, elements: List[str],
                                       max_scale: float = 10.0) -> List[Dict]:
    """
    0D persistent homology that tracks ALL atoms involved in each feature.

    Returns: List of dicts with:
        - 'birth': float
        - 'death': float
        - 'atom_set': set of atom indices involved in this component merge
        - 'betti': 0
    """
    n = len(distances)

    # Get all edges sorted by distance
    edges = []
    for i in range(n):
        for j in range(i+1, n):
            edges.append((distances[i, j], i, j))
    edges.sort()

    # Union-Find with component tracking
    parent = list(range(n))
    birth_time = [0.0] * n
    component_members = {i: {i} for i in range(n)}  # Track all atoms in each component

    def find(x):
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]

    persistence_features = []

    for dist, i, j in edges:
        if dist > max_scale:
            break

        root_i = find(i)
        root_j = find(j)

        if root_i != root_j:
            # Merge components - the younger one dies
            if birth_time[root_i] < birth_time[root_j]:
                older, younger = root_i, root_j
            else:
                older, younger = root_j, root_i

            # Get all atoms involved in this merge (union of both components)
            atom_set = component_members[older] | component_members[younger]

            # Record death of younger component with all involved atoms
            persistence_features.append({
                'birth': birth_time[younger],
                'death': dist,
                'atom_set': atom_set,
                'betti': 0
            })

            # Merge components
            parent[younger] = older
            component_members[older] = atom_set

    # The oldest component never dies
    oldest = find(0)
    persistence_features.append({
        'birth': birth_time[oldest],
        'death': max_scale,
        'atom_set': component_members[oldest],
        'betti': 0
    })

    return persistence_features

def persistent_homology_1d_with_atoms(distances: np.ndarray, elements: List[str],
                                       max_scale: float = 10.0) -> List[Dict]:
    """
    1D persistent homology that tracks ALL atoms involved in each loop.

    Returns: List of dicts with:
        - 'birth': float
        - 'death': float
        - 'atom_set': set of atom indices forming the loop
        - 'betti': 1
    """
    n = len(distances)
    persistence_features = []

    # Look for triangles (simplest loops)
    for i in range(n):
        for j in range(i+1, n):
            for k in range(j+1, n):
                # Triangle edges
                d_ij = distances[i, j]
                d_jk = distances[j, k]
                d_ki = distances[k, i]

                birth = max(d_ij, d_jk, d_ki)
                death = min(birth * 1.5, max_scale)

                if birth < max_scale and death - birth > 0.1:
                    # All three atoms form this loop
                    atom_set = {i, j, k}

                    persistence_features.append({
                        'birth': birth,
                        'death': death,
                        'atom_set': atom_set,
                        'betti': 1
                    })

    # Deduplicate and sort
    seen = set()
    unique_features = []
    for feat in persistence_features:
        # Create hashable key
        key = (feat['birth'], feat['death'], frozenset(feat['atom_set']))
        if key not in seen:
            seen.add(key)
            unique_features.append(feat)

    unique_features.sort(key=lambda x: x['birth'])

    return unique_features[:20]  # Limit to top 20

# ============================================================================
# DATASET WITH ATOM SETS
# ============================================================================

class HydrocarbonDatasetWithAtomSets(Dataset):
    """
    Generate hydrocarbon molecules with atom-set-based persistence features.
    Each topological feature tracks the set of atoms involved.
    Task: Predict HOMO-LUMO gap (electronic band gap in eV)
    """

    def __init__(self, num_samples: int = 500, max_carbons: int = 10, seed: int = 42):
        np.random.seed(seed)
        self.samples = []

        for _ in range(num_samples):
            n_carbons = np.random.randint(3, max_carbons + 1)

            # Generate carbon coordinates
            carbon_coords = []
            for i in range(n_carbons):
                if i == 0:
                    pos = np.array([0.0, 0.0, 0.0])
                else:
                    direction = np.random.randn(3)
                    direction = direction / np.linalg.norm(direction)
                    pos = carbon_coords[-1] + 1.5 * direction + np.random.randn(3) * 0.3
                carbon_coords.append(pos)

            # Add hydrogens
            all_coords = []
            elements = []

            for c_pos in carbon_coords:
                all_coords.append(c_pos)
                elements.append('C')

                n_hydrogens = np.random.randint(2, 4)
                for _ in range(n_hydrogens):
                    h_direction = np.random.randn(3)
                    h_direction = h_direction / np.linalg.norm(h_direction)
                    h_pos = c_pos + 1.1 * h_direction
                    all_coords.append(h_pos)
                    elements.append('H')

            all_coords = np.array(all_coords)

            # Compute element features for all atoms
            element_features = compute_element_features(elements)

            # Compute persistence with atom sets
            distances = compute_distance_matrix(all_coords)
            pers_0 = persistent_homology_0d_with_atoms(distances, elements, max_scale=10.0)
            pers_1 = persistent_homology_1d_with_atoms(distances, elements, max_scale=10.0)

            # Combine all features
            all_pers_features = pers_0 + pers_1

            # Compute approximate HOMO-LUMO gap (eV)
            base_gap = 9.0  # eV for methane-like
            conjugation_effect = -0.25 * n_carbons  # Longer chains -> lower gap
            ring_effect = -1.2 * len(pers_1)  # Rings/loops -> conjugation -> lower gap
            noise = np.random.randn() * 0.3  # Experimental uncertainty
            homo_lumo_gap = max(2.0, base_gap + conjugation_effect + ring_effect + noise)

            self.samples.append({
                'persistence_features': all_pers_features,
                'element_features': element_features,  # (n_atoms, 2)
                'n_atoms': len(elements),
                'label': homo_lumo_gap
            })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]

def collate_hierarchical_batch(batch: List[dict]) -> Tuple[torch.Tensor, torch.Tensor,
                                                            torch.Tensor, torch.Tensor,
                                                            List[List[List[int]]], torch.Tensor]:
    """
    Collate batch for hierarchical attention model.

    Returns:
        topo_features: (batch, max_topo, 3) - [betti, birth, death]
        topo_mask: (batch, max_topo) - mask for topological features
        atom_features: (batch, max_atoms, 2) - [is_C, is_H]
        atom_mask: (batch, max_atoms) - mask for atoms
        atom_sets: List[List[List[int]]] - atom_sets[batch_idx][topo_idx] = list of atom indices
        labels: (batch,) - targets
    """
    batch_size = len(batch)

    # Find max dimensions
    max_topo = max(len(sample['persistence_features']) for sample in batch)
    max_atoms = max(sample['n_atoms'] for sample in batch)

    # Initialize tensors
    topo_features = torch.zeros(batch_size, max_topo, 3)
    topo_mask = torch.zeros(batch_size, max_topo, dtype=torch.bool)
    atom_features = torch.zeros(batch_size, max_atoms, 2)
    atom_mask = torch.zeros(batch_size, max_atoms, dtype=torch.bool)
    labels = torch.zeros(batch_size)
    atom_sets = []

    for i, sample in enumerate(batch):
        # Topological features
        n_topo = len(sample['persistence_features'])
        batch_atom_sets = []

        for j, feat in enumerate(sample['persistence_features']):
            topo_features[i, j] = torch.tensor([
                feat['betti'],
                feat['birth'],
                feat['death']
            ], dtype=torch.float32)
            topo_mask[i, j] = True

            # Convert atom set to sorted list
            batch_atom_sets.append(sorted(list(feat['atom_set'])))

        atom_sets.append(batch_atom_sets)

        # Atom features
        n_atoms = sample['n_atoms']
        atom_features[i, :n_atoms] = torch.tensor(sample['element_features'], dtype=torch.float32)
        atom_mask[i, :n_atoms] = True

        labels[i] = sample['label']

    return topo_features, topo_mask, atom_features, atom_mask, atom_sets, labels

# ============================================================================
# HIERARCHICAL SET-BASED ATTENTION TRANSFORMER
# ============================================================================

class SetAttention(nn.Module):
    """Attention over a set of elements."""

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            d_model, n_heads, batch_first=True
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        x: (batch, seq_len, d_model)
        mask: (batch, seq_len) - True for valid elements
        """
        # Convert mask for attention (True = should NOT attend)
        if mask is not None:
            attn_mask = ~mask
        else:
            attn_mask = None

        attn_out, _ = self.attention(x, x, x, key_padding_mask=attn_mask)
        return self.norm(x + attn_out)

class HierarchicalAttentionLayer(nn.Module):
    """
    One layer of hierarchical attention:
    1. Intra-topological: aggregate atoms within each topological feature
    2. Inter-topological: attention between topological features
    3. Broadcast: send topological info back to atoms
    """

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__()

        # Intra-topological aggregation
        self.atom_to_topo = nn.MultiheadAttention(d_model, n_heads, batch_first=True)

        # Inter-topological attention
        self.topo_attention = SetAttention(d_model, n_heads)

        # Broadcast back to atoms
        self.topo_to_atom = nn.MultiheadAttention(d_model, n_heads, batch_first=True)

        # Feed-forward networks
        self.topo_ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.ReLU(),
            nn.Linear(d_model * 4, d_model)
        )

        self.atom_ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.ReLU(),
            nn.Linear(d_model * 4, d_model)
        )

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.norm4 = nn.LayerNorm(d_model)

    def forward(self, atom_emb: torch.Tensor, topo_emb: torch.Tensor,
                atom_mask: torch.Tensor, topo_mask: torch.Tensor,
                atom_sets: List[List[List[int]]]) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            atom_emb: (batch, max_atoms, d_model)
            topo_emb: (batch, max_topo, d_model)
            atom_mask: (batch, max_atoms)
            topo_mask: (batch, max_topo)
            atom_sets: List[List[List[int]]] - atom indices for each topo feature

        Returns:
            updated_atom_emb, updated_topo_emb
        """
        batch_size, max_topo, d_model = topo_emb.shape
        max_atoms = atom_emb.shape[1]

        # 1. INTRA-TOPOLOGICAL: Aggregate atoms into topological features
        topo_summaries = []

        for b in range(batch_size):
            batch_summaries = []
            for t in range(max_topo):
                if not topo_mask[b, t]:
                    # Padding - use zeros
                    batch_summaries.append(torch.zeros(d_model, device=atom_emb.device))
                    continue

                # Get atoms for this topological feature
                if t < len(atom_sets[b]):
                    atom_indices = atom_sets[b][t]
                    if len(atom_indices) > 0:
                        # Gather atom embeddings
                        atom_indices_t = torch.tensor(atom_indices, device=atom_emb.device)
                        atoms_in_topo = atom_emb[b, atom_indices_t].unsqueeze(0)  # (1, n_atoms_in_set, d_model)

                        # Use attention to aggregate (query = current topo, key/value = atoms)
                        topo_query = topo_emb[b, t:t+1].unsqueeze(0)  # (1, 1, d_model)
                        agg, _ = self.atom_to_topo(topo_query, atoms_in_topo, atoms_in_topo)
                        batch_summaries.append(agg.squeeze(0).squeeze(0))
                    else:
                        batch_summaries.append(topo_emb[b, t])
                else:
                    batch_summaries.append(topo_emb[b, t])

            topo_summaries.append(torch.stack(batch_summaries))

        topo_summaries = torch.stack(topo_summaries)  # (batch, max_topo, d_model)
        topo_emb = self.norm1(topo_emb + topo_summaries)

        # 2. INTER-TOPOLOGICAL: Attention between topological features
        topo_emb_updated = self.topo_attention(topo_emb, topo_mask)
        topo_emb = self.norm2(topo_emb + self.topo_ffn(topo_emb_updated))

        # 3. BROADCAST: Send topological info back to atoms
        atom_updates = torch.zeros_like(atom_emb)
        atom_update_counts = torch.zeros(batch_size, max_atoms, 1, device=atom_emb.device)

        for b in range(batch_size):
            for t in range(max_topo):
                if not topo_mask[b, t]:
                    continue

                if t < len(atom_sets[b]):
                    atom_indices = atom_sets[b][t]
                    if len(atom_indices) > 0:
                        # Broadcast this topological feature to its atoms
                        topo_info = topo_emb[b, t:t+1].unsqueeze(0)  # (1, 1, d_model)
                        atom_indices_t = torch.tensor(atom_indices, device=atom_emb.device)
                        atom_queries = atom_emb[b, atom_indices_t].unsqueeze(0)  # (1, n_atoms, d_model)

                        updates, _ = self.topo_to_atom(atom_queries, topo_info, topo_info)
                        updates = updates.squeeze(0)  # (n_atoms, d_model)

                        # Accumulate updates
                        for idx, atom_idx in enumerate(atom_indices):
                            atom_updates[b, atom_idx] += updates[idx]
                            atom_update_counts[b, atom_idx] += 1

        # Average updates (atoms can be in multiple topological features)
        atom_update_counts = atom_update_counts.clamp(min=1)
        atom_updates = atom_updates / atom_update_counts

        atom_emb = self.norm3(atom_emb + atom_updates)
        atom_emb = self.norm4(atom_emb + self.atom_ffn(atom_emb))

        return atom_emb, topo_emb

class HierarchicalTopologicalTransformer(pl.LightningModule):
    """
    Hierarchical transformer with set-of-sets representation.

    Architecture:
    - Atoms are embedded with element features
    - Topological features are embedded with (betti, birth, death)
    - Multiple layers alternate between:
      1. Atoms → Topological aggregation
      2. Topological ↔ Topological attention
      3. Topological → Atoms broadcasting
    """

    def __init__(
        self,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 3,
        dropout: float = 0.1,
        lr: float = 1e-3,
    ):
        super().__init__()
        self.save_hyperparameters()

        # Atom embedding
        self.atom_proj = nn.Linear(2, d_model)  # [is_C, is_H] -> d_model

        # Topological feature embedding
        self.betti_embedding = nn.Embedding(2, d_model)  # β0, β1
        self.birth_proj = nn.Linear(1, d_model)
        self.death_proj = nn.Linear(1, d_model)
        self.persistence_proj = nn.Linear(1, d_model)

        # Hierarchical attention layers
        self.hier_layers = nn.ModuleList([
            HierarchicalAttentionLayer(d_model, n_heads)
            for _ in range(n_layers)
        ])

        self.dropout = nn.Dropout(dropout)

        # Prediction head (operates on topological features)
        self.predictor = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1)
        )

        self.lr = lr

    def forward(self, topo_features: torch.Tensor, topo_mask: torch.Tensor,
                atom_features: torch.Tensor, atom_mask: torch.Tensor,
                atom_sets: List[List[List[int]]]) -> torch.Tensor:
        """
        Args:
            topo_features: (batch, max_topo, 3) - [betti, birth, death]
            topo_mask: (batch, max_topo)
            atom_features: (batch, max_atoms, 2) - [is_C, is_H]
            atom_mask: (batch, max_atoms)
            atom_sets: atom indices for each topological feature
        """
        batch_size = topo_features.shape[0]

        # Embed atoms
        atom_emb = self.atom_proj(atom_features)  # (batch, max_atoms, d_model)
        atom_emb = self.dropout(atom_emb)

        # Embed topological features
        betti_idx = topo_features[:, :, 0].long()
        birth = topo_features[:, :, 1:2]
        death = topo_features[:, :, 2:3]
        persistence = death - birth

        betti_emb = self.betti_embedding(betti_idx)
        birth_emb = self.birth_proj(birth)
        death_emb = self.death_proj(death)
        pers_emb = self.persistence_proj(persistence)

        topo_emb = betti_emb + birth_emb + death_emb + pers_emb
        topo_emb = self.dropout(topo_emb)

        # Hierarchical attention layers
        for layer in self.hier_layers:
            atom_emb, topo_emb = layer(atom_emb, topo_emb, atom_mask, topo_mask, atom_sets)

        # Aggregate topological features (mean pooling)
        topo_mask_expanded = topo_mask.unsqueeze(-1).float()
        topo_sum = (topo_emb * topo_mask_expanded).sum(dim=1)
        topo_mean = topo_sum / topo_mask_expanded.sum(dim=1).clamp(min=1)

        # Predict
        out = self.predictor(topo_mean).squeeze(-1)

        return out

    def training_step(self, batch, batch_idx):
        topo_features, topo_mask, atom_features, atom_mask, atom_sets, labels = batch
        preds = self(topo_features, topo_mask, atom_features, atom_mask, atom_sets)
        loss = nn.functional.mse_loss(preds, labels)

        self.log('train_loss', loss, prog_bar=True)
        self.log('train_mae', (preds - labels).abs().mean(), prog_bar=True)

        return loss

    def validation_step(self, batch, batch_idx):
        topo_features, topo_mask, atom_features, atom_mask, atom_sets, labels = batch
        preds = self(topo_features, topo_mask, atom_features, atom_mask, atom_sets)
        loss = nn.functional.mse_loss(preds, labels)
        mae = (preds - labels).abs().mean()

        self.log('val_loss', loss, prog_bar=True)
        self.log('val_mae', mae, prog_bar=True)

        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.lr, weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=10
        )
        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'monitor': 'val_loss'
            }
        }
