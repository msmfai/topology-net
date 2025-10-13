import torch
import torch.nn as nn
import pytorch_lightning as pl
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

try:
    import pandas as pd
    from rdkit import Chem
    from rdkit.Chem import AllChem
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False

# ============================================================================
# PERSISTENCE HOMOLOGY COMPUTATION (Simplified)
# ============================================================================

def compute_distance_matrix(coords: np.ndarray) -> np.ndarray:
    """Compute pairwise distance matrix for atoms."""
    n = len(coords)
    dist = np.zeros((n, n))
    for i in range(n):
        for j in range(i+1, n):
            d = np.linalg.norm(coords[i] - coords[j])
            dist[i, j] = d
            dist[j, i] = d
    return dist

def compute_element_onehot(elements: List[str]) -> np.ndarray:
    """
    Compute one-hot encodings for atoms.
    Returns (n_atoms, 2) where [1,0]=Carbon, [0,1]=Hydrogen
    """
    n = len(elements)
    onehot = np.zeros((n, 2), dtype=np.float32)

    for i in range(n):
        if elements[i] == 'C':
            onehot[i] = [1.0, 0.0]
        else:  # 'H'
            onehot[i] = [0.0, 1.0]

    return onehot

def simple_persistent_homology_0d(distances: np.ndarray, onehot: np.ndarray, max_scale: float = 10.0) -> List[Tuple[float, float, np.ndarray]]:
    """
    Simplified 0-dimensional persistent homology (connected components).
    Uses Union-Find to track component merging.

    Returns: List of (birth, death, onehot_avg) tuples for β0 features.
    onehot_avg is the average of the two atoms' one-hot encodings.
    """
    n = len(distances)

    # Get all edges sorted by distance
    edges = []
    for i in range(n):
        for j in range(i+1, n):
            # Average one-hot for the pair
            avg_onehot = (onehot[i] + onehot[j]) / 2.0
            edges.append((distances[i, j], i, j, avg_onehot))
    edges.sort(key=lambda x: x[0])

    # Union-Find
    parent = list(range(n))
    birth_time = [0.0] * n  # All components born at t=0

    def find(x):
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]

    persistence_pairs = []

    for dist, i, j, avg_onehot in edges:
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

            # Record death of younger component with average one-hot
            persistence_pairs.append((birth_time[younger], dist, avg_onehot))

            # Merge
            parent[younger] = older

    # The oldest component never dies (infinite persistence)
    # Use average of all atoms for the infinite component
    oldest = find(0)
    avg_all = np.mean(onehot, axis=0).astype(np.float32)
    persistence_pairs.append((birth_time[oldest], max_scale, avg_all))

    return persistence_pairs

def simple_persistent_homology_1d(distances: np.ndarray, onehot: np.ndarray, max_scale: float = 10.0) -> List[Tuple[float, float, np.ndarray]]:
    """
    Ultra-simplified 1D persistent homology (loops).
    This is a heuristic approximation - real PH would use Rips complex.

    For a cycle to form, we need at least 3 nodes connected in a ring.
    We'll detect simple triangles and their birth/death.

    Returns: List of (birth, death, onehot_avg) tuples for β1 features.
    onehot_avg is the average of the three atoms' one-hot encodings.
    """
    n = len(distances)
    persistence_pairs = []

    # Look for triangles
    for i in range(n):
        for j in range(i+1, n):
            for k in range(j+1, n):
                # Triangle edges
                d_ij = distances[i, j]
                d_jk = distances[j, k]
                d_ki = distances[k, i]

                # Birth: when all three edges exist
                birth = max(d_ij, d_jk, d_ki)

                # Death: approximate as when triangle becomes "filled"
                # In real PH, this is when a 2-simplex forms
                # Here we use circumradius as a proxy
                death = min(birth * 1.5, max_scale)

                if birth < max_scale and death - birth > 0.1:
                    # Average one-hot for the three atoms
                    avg_onehot = (onehot[i] + onehot[j] + onehot[k]) / 3.0
                    persistence_pairs.append((birth, death, tuple(avg_onehot)))

    # Deduplicate and sort
    persistence_pairs = list(set(persistence_pairs))
    persistence_pairs.sort()

    # Convert back to arrays
    persistence_pairs = [(b, d, np.array(oh, dtype=np.float32)) for b, d, oh in persistence_pairs]

    return persistence_pairs[:20]  # Limit to top 20 features


def compute_all_persistent_homology(distances: np.ndarray, onehot: np.ndarray,
                                     max_scale: float = 10.0, max_betti_dim: int = 5) -> List[List[Tuple[float, float, np.ndarray]]]:
    """
    Compute persistent homology for all dimensions up to max_betti_dim.

    Args:
        distances: Distance matrix
        onehot: One-hot element encodings
        max_scale: Maximum scale for persistence computation
        max_betti_dim: Maximum Betti number to compute (default 5 means β0 through β4)

    Returns: List of persistence diagrams, one per dimension.
             result[k] = list of (birth, death, onehot_avg) for βk features
    """
    n = len(distances)
    all_pers = []

    # β0: connected components
    pers_0 = simple_persistent_homology_0d(distances, onehot, max_scale)
    all_pers.append(pers_0)

    # β1: 1-cycles (triangles)
    pers_1 = simple_persistent_homology_1d(distances, onehot, max_scale)
    all_pers.append(pers_1)

    # Higher dimensions: βk for k >= 2
    # For a k-simplex, we need k+1 vertices
    # Limit to smaller dimensions for computational efficiency
    max_dim = min(n, max_betti_dim)  # Limit by max_betti_dim parameter
    for dim in range(2, max_dim):
        # Skip if molecule is too small for this dimension
        if n < dim + 1:
            break
        pers_k = compute_persistent_homology_k(distances, onehot, dim, max_scale, max_features=10)
        if len(pers_k) > 0:
            all_pers.append(pers_k)
        else:
            break  # No more higher-dimensional features

    return all_pers


def compute_persistent_homology_k(distances: np.ndarray, onehot: np.ndarray,
                                   k: int, max_scale: float = 10.0,
                                   max_features: int = 20) -> List[Tuple[float, float, np.ndarray]]:
    """
    Compute k-dimensional persistent homology (βk features).

    For βk, we look for (k+1)-simplices (e.g., tetrahedra for k=2).
    This is a simplified heuristic approximation.

    Args:
        distances: Distance matrix
        onehot: One-hot encodings for atoms
        k: Dimension (k=2 for cavities/voids, k=3 for 3D voids, etc.)
        max_scale: Maximum filtration scale
        max_features: Maximum number of features to return

    Returns:
        List of (birth, death, onehot_avg) tuples for βk features
    """
    n = len(distances)
    persistence_pairs = []

    # For βk, we need simplices with k+1 vertices
    simplex_size = k + 1

    if n < simplex_size:
        return []  # Not enough atoms for this dimension

    # Generate all combinations of simplex_size vertices
    from itertools import combinations

    for vertices in combinations(range(n), simplex_size):
        # Compute all pairwise distances in this simplex
        simplex_distances = []
        for i in range(len(vertices)):
            for j in range(i+1, len(vertices)):
                simplex_distances.append(distances[vertices[i], vertices[j]])

        # Birth: when all edges exist (max distance)
        birth = max(simplex_distances)

        # Death: approximate (in real PH, this is when the k-simplex gets filled by a (k+1)-simplex)
        # Use a heuristic: death ≈ birth * (1 + 0.3/k)
        death = min(birth * (1.0 + 0.3 / k), max_scale)

        # Only keep significant features
        if birth < max_scale and death - birth > 0.05:
            # Average one-hot for all vertices in the simplex
            avg_onehot = np.mean([onehot[v] for v in vertices], axis=0)
            persistence_pairs.append((birth, death, tuple(avg_onehot)))

    # Deduplicate and sort
    persistence_pairs = list(set(persistence_pairs))
    persistence_pairs.sort()

    # Convert back to arrays
    persistence_pairs = [(b, d, np.array(oh, dtype=np.float32)) for b, d, oh in persistence_pairs]

    return persistence_pairs[:max_features]

# ============================================================================
# DATASET: Simple Hydrocarbons
# ============================================================================

class HydrocarbonDataset(Dataset):
    """
    Generate simple hydrocarbon molecules and compute their persistence.
    Now includes both carbon and hydrogen atoms with element pair embeddings.

    Task: Predict HOMO-LUMO gap (electronic band gap in eV).
    """

    def __init__(self, num_samples: int = 500, max_carbons: int = 10, seed: int = 42):
        np.random.seed(seed)
        self.samples = []

        for _ in range(num_samples):
            # Random number of carbons (3 to max_carbons)
            n_carbons = np.random.randint(3, max_carbons + 1)

            # Generate random 3D coordinates for carbon atoms
            # Simulate a chain-like structure with some randomness
            carbon_coords = []
            for i in range(n_carbons):
                if i == 0:
                    pos = np.array([0.0, 0.0, 0.0])
                else:
                    # Next carbon roughly 1.5 Angstroms away with random direction
                    direction = np.random.randn(3)
                    direction = direction / np.linalg.norm(direction)
                    pos = carbon_coords[-1] + 1.5 * direction + np.random.randn(3) * 0.3
                carbon_coords.append(pos)

            # Add hydrogen atoms
            # For simplicity: each carbon gets 2-3 hydrogens at ~1.1 Angstrom distance
            all_coords = []
            elements = []

            for c_pos in carbon_coords:
                all_coords.append(c_pos)
                elements.append('C')

                # Add 2-3 hydrogens around this carbon
                n_hydrogens = np.random.randint(2, 4)
                for _ in range(n_hydrogens):
                    # Random direction for H atom
                    h_direction = np.random.randn(3)
                    h_direction = h_direction / np.linalg.norm(h_direction)
                    h_pos = c_pos + 1.1 * h_direction
                    all_coords.append(h_pos)
                    elements.append('H')

            all_coords = np.array(all_coords)

            # Compute persistence with one-hot element encodings (all dimensions)
            distances = compute_distance_matrix(all_coords)
            onehot = compute_element_onehot(elements)
            all_pers = compute_all_persistent_homology(distances, onehot, max_scale=10.0)

            # Compute approximate HOMO-LUMO gap (eV)
            # Physical heuristic based on molecular structure:
            # - Base gap ~9 eV (typical for small alkanes)
            # - Conjugation (chains) lowers gap: -0.3 eV per carbon
            # - Rings (beta_1 features) lower gap significantly: -1.0 eV per ring
            # - Add noise to simulate variation

            base_gap = 9.0  # eV for methane-like
            conjugation_effect = -0.25 * n_carbons  # Longer chains -> lower gap
            # Ring effect based on β1 features if they exist
            ring_effect = -1.2 * len(all_pers[1]) if len(all_pers) > 1 else 0.0
            noise = np.random.randn() * 0.3  # Experimental uncertainty

            homo_lumo_gap = max(2.0, base_gap + conjugation_effect + ring_effect + noise)

            self.samples.append({
                'persistence': all_pers,  # List of persistence diagrams for all dimensions
                'n_carbons': n_carbons,
                'homo_lumo_gap': homo_lumo_gap,
                'label': homo_lumo_gap  # Target is now HOMO-LUMO gap
            })
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        return self.samples[idx]

def collate_persistence_batch(batch: List[dict]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Collate persistence diagrams into a batch.
    Handles variable Betti dimensions (β0, β1, β2, ..., βk).

    Returns:
        tokens: (batch_size, max_tokens, 5) - [betti_number, birth, lifetime, onehot_c, onehot_h]
        mask: (batch_size, max_tokens) - padding mask
        labels: (batch_size,) - regression targets
    """
    max_tokens = 0

    # First pass: find max number of tokens across all dimensions
    for sample in batch:
        total_tokens = sum(len(pers_k) for pers_k in sample['persistence'])
        max_tokens = max(max_tokens, total_tokens)

    batch_size = len(batch)
    tokens = torch.zeros(batch_size, max_tokens, 5)  # 5D: betti, birth, lifetime, onehot[0], onehot[1]
    mask = torch.zeros(batch_size, max_tokens, dtype=torch.bool)
    labels = torch.zeros(batch_size)

    for i, sample in enumerate(batch):
        # Combine all Betti dimensions
        token_list = []

        # Iterate through all dimensions (β0, β1, β2, ...)
        for betti_dim, pers_k in enumerate(sample['persistence']):
            for birth, death, onehot_avg in pers_k:
                lifetime = death - birth
                token_list.append([betti_dim, birth, lifetime, onehot_avg[0], onehot_avg[1]])

        n_tokens = len(token_list)

        if n_tokens > 0:
            tokens[i, :n_tokens] = torch.tensor(token_list, dtype=torch.float32)
            mask[i, :n_tokens] = True

        labels[i] = sample['label']

    return tokens, mask, labels

# ============================================================================
# MODEL: Persistence Transformer
# ============================================================================

class PersistenceTransformer(pl.LightningModule):
    """
    Pure transformer operating on persistence diagram tokens.

    Tokens: (betti_number, birth, lifetime, onehot_c, onehot_h)
    NO positional encoding - birth/lifetime encode position in scale-space.

    Combines topological features (Betti numbers) with chemical features (one-hot encodings).
    Supports variable Betti dimensions (β0, β1, β2, ..., βk).
    """

    def __init__(
        self,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 3,
        dropout: float = 0.1,
        lr: float = 1e-3,
        max_betti_dim: int = 10,  # Support up to β9
    ):
        super().__init__()
        self.save_hyperparameters()

        # Token embedding components
        self.betti_embedding = nn.Embedding(max_betti_dim, d_model)  # β0, β1, ..., β9
        self.birth_proj = nn.Linear(1, d_model)
        self.lifetime_proj = nn.Linear(1, d_model)  # lifetime = death - birth

        # Element one-hot projection: 2D one-hot -> d_model
        self.element_onehot_proj = nn.Linear(2, d_model)
        
        # Transformer encoder (no positional encoding!)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True  # Pre-norm for stability
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        
        # Prediction head
        self.predictor = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1)
        )
        
        self.lr = lr
    
    def forward(self, tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            tokens: (batch, num_tokens, 5) - [betti_number, birth, lifetime, onehot_c, onehot_h]
            mask: (batch, num_tokens) - True for real tokens, False for padding

        Returns:
            predictions: (batch,) - predicted HOMO-LUMO gap
        """
        batch_size, num_tokens, _ = tokens.shape

        # Extract components
        betti_idx = tokens[:, :, 0].long()  # (batch, num_tokens)
        birth = tokens[:, :, 1:2]  # (batch, num_tokens, 1)
        lifetime = tokens[:, :, 2:3]  # (batch, num_tokens, 1)
        element_onehot = tokens[:, :, 3:5]  # (batch, num_tokens, 2)

        # Embed each component
        betti_emb = self.betti_embedding(betti_idx)  # (batch, num_tokens, d_model)
        birth_emb = self.birth_proj(birth)
        lifetime_emb = self.lifetime_proj(lifetime)
        element_emb = self.element_onehot_proj(element_onehot)  # (batch, num_tokens, d_model)

        # Combine embeddings (additive)
        x = betti_emb + birth_emb + lifetime_emb + element_emb  # (batch, num_tokens, d_model)
        
        # Create attention mask (transformer expects inverted mask)
        # True = should NOT attend, False = should attend
        attn_mask = ~mask  # Invert: True for padding
        
        # Transformer
        x = self.transformer(x, src_key_padding_mask=attn_mask)
        
        # Aggregate across tokens (mean pooling over non-padding tokens)
        mask_expanded = mask.unsqueeze(-1).float()  # (batch, num_tokens, 1)
        x_sum = (x * mask_expanded).sum(dim=1)  # (batch, d_model)
        x_mean = x_sum / mask_expanded.sum(dim=1).clamp(min=1)  # (batch, d_model)
        
        # Predict
        out = self.predictor(x_mean).squeeze(-1)  # (batch,)
        
        return out
    
    def training_step(self, batch, batch_idx):
        tokens, mask, labels = batch
        preds = self(tokens, mask)
        loss = nn.functional.mse_loss(preds, labels)
        
        self.log('train_loss', loss, prog_bar=True)
        self.log('train_mae', (preds - labels).abs().mean(), prog_bar=True)
        
        return loss
    
    def validation_step(self, batch, batch_idx):
        tokens, mask, labels = batch
        preds = self(tokens, mask)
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

# ============================================================================
# TRAINING SCRIPT
# ============================================================================

def main():
    # Hyperparameters
    BATCH_SIZE = 32
    TRAIN_SAMPLES = 1000
    VAL_SAMPLES = 200
    NUM_EPOCHS = 50

    print("Loading QM9 hydrocarbon dataset with precomputed persistent homology...")

    # Create QM9 datasets using precomputed homology (much faster than on-the-fly computation)
    train_dataset = QM9HydrocarbonDatasetCached(
        h5_path='qm9_hydrocarbons_homology.h5',
        max_samples=TRAIN_SAMPLES,
        seed=42
    )
    val_dataset = QM9HydrocarbonDatasetCached(
        h5_path='qm9_hydrocarbons_homology.h5',
        max_samples=VAL_SAMPLES,
        seed=1042  # Different seed for validation
    )

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_persistence_batch,
        num_workers=0
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_persistence_batch,
        num_workers=0
    )

    print(f"\nDataset created: {len(train_dataset)} train, {len(val_dataset)} val")
    print(f"Task: Predict HOMO-LUMO gap (eV) for real hydrocarbon molecules")
    print(f"Data source: QM9 dataset with DFT-calculated properties")
    print(f"Features: All Betti numbers (β0, β1, β2, ...) with element encodings\n")

    # Create model
    model = PersistenceTransformer(
        d_model=64,
        n_heads=4,
        n_layers=3,
        dropout=0.1,
        lr=1e-3
    )

    print("Model architecture:")
    print(f"   - Token format: [betti_number, birth, lifetime, onehot_c, onehot_h]")
    print(f"   - Betti numbers: β0 (components), β1 (loops), β2 (voids), ... up to β9")
    print(f"   - Element encoding: One-hot averaged over simplex atoms")
    print(f"   - NO positional encoding (birth/lifetime encode scale)")
    print(f"   - {model.hparams.n_layers} transformer layers")
    print(f"   - {model.hparams.n_heads} attention heads")
    print(f"   - {model.hparams.d_model} embedding dim\n")
    
    # Trainer
    trainer = pl.Trainer(
        max_epochs=NUM_EPOCHS,
        accelerator='auto',
        devices=1,
        log_every_n_steps=5,
        enable_progress_bar=True,
        enable_model_summary=True,
    )
    
    print("Starting training...")
    print("=" * 60)
    
    # Train
    trainer.fit(model, train_loader, val_loader)
    
    print("\n" + "=" * 60)
    print("Training complete!")

    # Test on a few examples
    print("\nTesting on validation examples:")
    model.eval()
    with torch.no_grad():
        for i, batch in enumerate(val_loader):
            if i >= 3:  # Just show 3 batches
                break
            tokens, mask, labels = batch
            preds = model(tokens, mask)

            print(f"\nBatch {i+1}:")
            for j in range(min(5, len(labels))):  # Show 5 samples per batch
                true_val = labels[j].item()
                pred_val = preds[j].item()
                n_tokens = mask[j].sum().item()
                print(f"  Sample {j+1}: True={true_val:.2f} eV, "
                      f"Pred={pred_val:.2f} eV, "
                      f"Error={abs(true_val-pred_val):.3f} eV, "
                      f"Tokens={int(n_tokens)}")

# ============================================================================
# QM9 DATASET (Real DFT-Calculated HOMO-LUMO Gaps)
# ============================================================================

class QM9HydrocarbonDataset(Dataset):
    """
    QM9 dataset filtered for hydrocarbons only (C and H).
    Uses real DFT-calculated HOMO-LUMO gaps from quantum chemistry calculations.

    Requires pandas and rdkit to be installed:
        uv add pandas rdkit
    """

    def __init__(self, csv_path: str = 'qm9.csv', max_samples: int = None, seed: int = 42):
        """
        Args:
            csv_path: Path to qm9.csv file
            max_samples: Maximum number of samples to load (None for all)
            seed: Random seed for reproducibility
        """
        if not RDKIT_AVAILABLE:
            raise ImportError("QM9HydrocarbonDataset requires pandas and rdkit. Install with: uv add pandas rdkit")

        np.random.seed(seed)

        # Load QM9 dataset
        print(f"Loading QM9 dataset from {csv_path}...")
        df = pd.read_csv(csv_path)

        # Filter for hydrocarbons only (no N, O, F)
        def is_hydrocarbon(smiles):
            allowed = set('CHch0123456789()[]=#-+@.')
            return (all(c in allowed for c in smiles) and
                    'N' not in smiles and 'O' not in smiles and 'F' not in smiles)

        hydrocarbons = df[df['smiles'].apply(is_hydrocarbon)].copy()

        # Convert gap from Hartree to eV
        hydrocarbons['gap_eV'] = hydrocarbons['gap'] * 27.211

        print(f"Found {len(hydrocarbons)} hydrocarbons in QM9")

        # Sample if requested
        if max_samples is not None and len(hydrocarbons) > max_samples:
            hydrocarbons = hydrocarbons.sample(n=max_samples, random_state=seed)
            print(f"Sampled {max_samples} molecules")

        # Process molecules
        self.samples = []
        skipped = 0

        for idx, row in hydrocarbons.iterrows():
            smiles = row['smiles']
            gap_eV = row['gap_eV']

            try:
                # Parse SMILES and generate 3D coordinates
                mol = Chem.MolFromSmiles(smiles)
                if mol is None:
                    skipped += 1
                    continue

                # Add hydrogens
                mol = Chem.AddHs(mol)

                # Generate 3D coordinates
                AllChem.EmbedMolecule(mol, randomSeed=seed)
                AllChem.MMFFOptimizeMolecule(mol)

                # Extract atom coordinates and elements
                conf = mol.GetConformer()
                coords = []
                elements = []

                for atom in mol.GetAtoms():
                    pos = conf.GetAtomPosition(atom.GetIdx())
                    coords.append([pos.x, pos.y, pos.z])
                    elements.append(atom.GetSymbol())

                coords = np.array(coords)

                # Skip if too few atoms
                if len(coords) < 3:
                    skipped += 1
                    continue

                # Compute persistence with one-hot encodings (all dimensions)
                distances = compute_distance_matrix(coords)
                onehot = compute_element_onehot(elements)
                all_pers = compute_all_persistent_homology(distances, onehot, max_scale=10.0)

                self.samples.append({
                    'smiles': smiles,
                    'persistence': all_pers,  # List of persistence diagrams for all dimensions
                    'gap_eV': gap_eV,
                    'label': gap_eV
                })

            except Exception as e:
                skipped += 1
                continue

        print(f"Successfully processed {len(self.samples)} molecules")
        if skipped > 0:
            print(f"Skipped {skipped} molecules due to errors")

        # Print statistics
        if len(self.samples) > 0:
            gaps = [s['gap_eV'] for s in self.samples]
            print(f"\nHOMO-LUMO gap statistics:")
            print(f"  Min: {np.min(gaps):.3f} eV")
            print(f"  Max: {np.max(gaps):.3f} eV")
            print(f"  Mean: {np.mean(gaps):.3f} eV")
            print(f"  Std: {np.std(gaps):.3f} eV")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


# ============================================================================
# HDF5-CACHED QM9 DATASET (Fast Loading)
# ============================================================================

class QM9HydrocarbonDatasetCached(Dataset):
    """
    QM9 hydrocarbon dataset that loads precomputed persistence homology from HDF5.
    Much faster than computing on-the-fly.

    Requires h5py to be installed:
        uv add h5py

    First run: uv run precompute_qm9_homology.py
    """

    def __init__(self, h5_path: str = 'qm9_hydrocarbons_homology.h5',
                 max_samples: int = None, seed: int = 42):
        """
        Args:
            h5_path: Path to precomputed HDF5 file
            max_samples: Maximum number of samples to load (None for all)
            seed: Random seed for sampling
        """
        try:
            import h5py
        except ImportError:
            raise ImportError("QM9HydrocarbonDatasetCached requires h5py. Install with: uv add h5py")

        np.random.seed(seed)

        print(f"Loading precomputed homology from {h5_path}...")

        with h5py.File(h5_path, 'r') as h5f:
            mol_group = h5f['molecules']
            mol_ids = list(mol_group.keys())

            # Sample if requested
            if max_samples is not None and len(mol_ids) > max_samples:
                mol_ids = np.random.choice(mol_ids, size=max_samples, replace=False).tolist()
                print(f"Sampled {max_samples} molecules")

            # Load all samples into memory
            self.samples = []
            for mol_id in mol_ids:
                mol = mol_group[mol_id]

                # Load all Betti dimensions
                persistence = []
                for betti_dim in range(mol.attrs['n_betti_dims']):
                    key = f'betti_{betti_dim}'
                    if key in mol:
                        pers_data = mol[key][:]
                        # Convert structured array back to list of tuples
                        pers_k = [
                            (float(birth), float(death), np.array([float(onehot_c), float(onehot_h)], dtype=np.float32))
                            for birth, death, onehot_c, onehot_h in pers_data
                        ]
                        persistence.append(pers_k)
                    else:
                        persistence.append([])

                self.samples.append({
                    'smiles': mol.attrs['smiles'],
                    'persistence': persistence,
                    'gap_eV': mol.attrs['gap_eV'],
                    'label': mol.attrs['gap_eV']
                })

        print(f"Loaded {len(self.samples)} molecules")

        # Print statistics
        if len(self.samples) > 0:
            gaps = [s['gap_eV'] for s in self.samples]
            print(f"\nHOMO-LUMO gap statistics:")
            print(f"  Min: {np.min(gaps):.3f} eV")
            print(f"  Max: {np.max(gaps):.3f} eV")
            print(f"  Mean: {np.mean(gaps):.3f} eV")
            print(f"  Std: {np.std(gaps):.3f} eV")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


if __name__ == "__main__":
    main()