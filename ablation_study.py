import torch
import torch.nn as nn
import pytorch_lightning as pl
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import List, Tuple, Optional, Dict
import warnings
import time
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
warnings.filterwarnings('ignore')

# Import components from main file
from homologynet import (
    compute_distance_matrix,
    compute_element_onehot,
    simple_persistent_homology_0d,
    simple_persistent_homology_1d,
    QM9HydrocarbonDatasetCached,
    collate_persistence_batch
)

# ============================================================================
# MODEL 1: NAIVE GRAPH CONVOLUTIONAL NETWORK (GCN)
# ============================================================================

class MolecularGraphDataset(Dataset):
    """
    QM9 molecules formatted as graphs for GCN.
    Nodes: atoms with element types and 3D coordinates
    Edges: bonds (distances < threshold)
    Task: Predict HOMO-LUMO gap (electronic band gap in eV)
    """

    def __init__(self, h5_path: str = 'qm9_hydrocarbons_homology.h5',
                 max_samples: int = None, seed: int = 42):
        import h5py
        import pandas as pd
        from rdkit import Chem
        from rdkit.Chem import AllChem

        np.random.seed(seed)
        self.samples = []

        # Load QM9 data
        df = pd.read_csv('qm9.csv')

        # Filter for hydrocarbons
        def is_hydrocarbon(smiles):
            allowed = set('CHch0123456789()[]=#-+@.')
            return (all(c in allowed for c in smiles) and
                    'N' not in smiles and 'O' not in smiles and 'F' not in smiles)

        hydrocarbons = df[df['smiles'].apply(is_hydrocarbon)].copy()
        hydrocarbons['gap_eV'] = hydrocarbons['gap'] * 27.211

        # Sample if needed
        if max_samples is not None and len(hydrocarbons) > max_samples:
            hydrocarbons = hydrocarbons.sample(n=max_samples, random_state=seed)

        # Process each molecule
        for _, row in hydrocarbons.iterrows():
            try:
                smiles = row['smiles']
                gap_eV = row['gap_eV']

                # Parse SMILES and generate 3D coordinates
                mol = Chem.MolFromSmiles(smiles)
                if mol is None:
                    continue

                mol = Chem.AddHs(mol)
                result = AllChem.EmbedMolecule(mol, randomSeed=seed)
                if result != 0:
                    continue

                AllChem.MMFFOptimizeMolecule(mol)

                # Extract coordinates and elements
                conf = mol.GetConformer()
                all_coords = []
                elements = []

                for atom in mol.GetAtoms():
                    pos = conf.GetAtomPosition(atom.GetIdx())
                    all_coords.append([pos.x, pos.y, pos.z])
                    # Map C=0, H=1
                    elements.append(0 if atom.GetSymbol() == 'C' else 1)

                all_coords = np.array(all_coords, dtype=np.float32)
                elements = np.array(elements, dtype=np.int64)

                if len(all_coords) < 3:
                    continue

                # Compute distance matrix
                distances = compute_distance_matrix(all_coords)

                # Create adjacency matrix (edges for distances < 2.0 Angstrom)
                edge_threshold = 2.0
                adj_matrix = (distances < edge_threshold) & (distances > 0)

                self.samples.append({
                    'coords': all_coords,
                    'elements': elements,
                    'adj_matrix': adj_matrix,
                    'label': gap_eV
                })

            except Exception:
                continue

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]

def collate_graph_batch(batch: List[dict]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Collate graphs into batch with padding."""
    max_nodes = max(len(sample['elements']) for sample in batch)
    batch_size = len(batch)

    coords = torch.zeros(batch_size, max_nodes, 3)
    elements = torch.zeros(batch_size, max_nodes, dtype=torch.long)
    adj_matrix = torch.zeros(batch_size, max_nodes, max_nodes)
    mask = torch.zeros(batch_size, max_nodes, dtype=torch.bool)
    labels = torch.zeros(batch_size)

    for i, sample in enumerate(batch):
        n_nodes = len(sample['elements'])
        coords[i, :n_nodes] = torch.tensor(sample['coords'], dtype=torch.float32)
        elements[i, :n_nodes] = torch.tensor(sample['elements'], dtype=torch.long)
        adj_matrix[i, :n_nodes, :n_nodes] = torch.tensor(sample['adj_matrix'], dtype=torch.float32)
        mask[i, :n_nodes] = True
        labels[i] = sample['label']

    return coords, elements, adj_matrix, mask, labels

class MultiScaleGCNLayer(nn.Module):
    """
    Multi-scale graph convolutional layer with edge attention.
    Addresses SE(3) invariance and multi-scale reasoning.
    """

    def __init__(self, in_features: int, out_features: int, num_scales: int = 4):
        super().__init__()
        self.num_scales = num_scales

        # Separate transformations for each scale
        self.scale_linears = nn.ModuleList([
            nn.Linear(in_features, out_features) for _ in range(num_scales)
        ])

        # Edge feature projection (distance-based, SE(3) invariant)
        self.edge_proj = nn.Sequential(
            nn.Linear(1, out_features),
            nn.ReLU(),
            nn.Linear(out_features, num_scales)  # Attention weights for each scale
        )

        # Combine multi-scale features
        self.combine = nn.Sequential(
            nn.Linear(out_features * num_scales, out_features),
            nn.ReLU()
        )

    def forward(self, x: torch.Tensor, distances: torch.Tensor,
                scale_thresholds: List[float]) -> torch.Tensor:
        """
        Args:
            x: (batch, num_nodes, in_features)
            distances: (batch, num_nodes, num_nodes) - pairwise distances
            scale_thresholds: List of distance thresholds for multi-scale edges
        """
        batch_size, num_nodes, _ = x.shape
        device = x.device

        # Compute edge attention from distances (SE(3) invariant)
        # Reshape for edge projection: (batch, num_nodes, num_nodes, 1)
        dist_expanded = distances.unsqueeze(-1)
        edge_attention = self.edge_proj(dist_expanded)  # (batch, num_nodes, num_nodes, num_scales)
        edge_attention = torch.softmax(edge_attention, dim=-1)

        # Multi-scale message passing
        scale_outputs = []

        for scale_idx, threshold in enumerate(scale_thresholds):
            # Create adjacency at this scale
            adj = (distances < threshold) & (distances > 0)
            adj = adj.float()

            # Add self-loops
            adj = adj + torch.eye(num_nodes, device=device).unsqueeze(0)

            # Weight edges by learned attention for this scale
            adj_weighted = adj * edge_attention[:, :, :, scale_idx]

            # Degree normalization
            degree = adj_weighted.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            adj_norm = adj_weighted / degree

            # Message passing
            x_agg = torch.bmm(adj_norm, x)

            # Transform for this scale
            x_scale = self.scale_linears[scale_idx](x_agg)
            scale_outputs.append(x_scale)

        # Combine all scales
        x_multiscale = torch.cat(scale_outputs, dim=-1)
        x_out = self.combine(x_multiscale)

        return x_out

class NaiveGCN(pl.LightningModule):
    """
    Improved GCN with multi-scale reasoning and SE(3) invariant features.
    Addresses the limitations identified in the analysis.
    """

    def __init__(
        self,
        hidden_dim: int = 64,
        n_layers: int = 3,
        dropout: float = 0.1,
        lr: float = 1e-3,
        num_scales: int = 4,
    ):
        super().__init__()
        self.save_hyperparameters()

        # Multi-scale distance thresholds (mimic persistence scales)
        self.scale_thresholds = [2.0, 4.0, 6.0, 8.0]  # Match persistence range

        # Element embedding
        self.element_embedding = nn.Embedding(2, hidden_dim)  # C, H

        # SE(3) invariant node features (pairwise distances to neighbors)
        # Instead of raw coordinates, use distance-based features
        self.distance_encoder = nn.Sequential(
            nn.Linear(10, hidden_dim),  # Encode top-10 nearest neighbor distances
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # Multi-scale GCN layers
        self.gcn_layers = nn.ModuleList([
            MultiScaleGCNLayer(hidden_dim, hidden_dim, num_scales=num_scales)
            for _ in range(n_layers)
        ])

        self.dropout = nn.Dropout(dropout)

        # Prediction head
        self.predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )

        self.lr = lr

    def compute_distance_features(self, coords: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Compute SE(3) invariant distance-based node features.
        For each node, encode distances to its k nearest neighbors.
        """
        batch_size, num_nodes, _ = coords.shape

        # Compute pairwise distances
        coords_expanded_i = coords.unsqueeze(2)  # (batch, num_nodes, 1, 3)
        coords_expanded_j = coords.unsqueeze(1)  # (batch, 1, num_nodes, 3)
        distances = torch.sqrt(((coords_expanded_i - coords_expanded_j) ** 2).sum(-1) + 1e-8)

        # Mask out invalid nodes
        mask_2d = mask.unsqueeze(1) & mask.unsqueeze(2)
        distances = distances.masked_fill(~mask_2d, float('inf'))

        # Get top-10 nearest neighbor distances for each node (SE(3) invariant)
        k = min(10, num_nodes)
        nearest_dists, _ = torch.topk(distances, k=k, dim=-1, largest=False)

        # Pad if needed
        if k < 10:
            padding = torch.full((batch_size, num_nodes, 10 - k), 10.0, device=coords.device)
            nearest_dists = torch.cat([nearest_dists, padding], dim=-1)

        return nearest_dists

    def forward(self, coords: torch.Tensor, elements: torch.Tensor,
                adj: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            coords: (batch, num_nodes, 3)
            elements: (batch, num_nodes)
            adj: (batch, num_nodes, num_nodes) - not used, we compute distances
            mask: (batch, num_nodes)
        """
        batch_size, num_nodes, _ = coords.shape

        # Compute SE(3) invariant distance features
        distance_features = self.compute_distance_features(coords, mask)
        distance_emb = self.distance_encoder(distance_features)

        # Element embedding
        elem_emb = self.element_embedding(elements)

        # Combine features (both SE(3) invariant)
        x = elem_emb + distance_emb

        # Compute full distance matrix for multi-scale GCN
        coords_expanded_i = coords.unsqueeze(2)
        coords_expanded_j = coords.unsqueeze(1)
        distances = torch.sqrt(((coords_expanded_i - coords_expanded_j) ** 2).sum(-1) + 1e-8)

        # Apply multi-scale GCN layers
        for gcn in self.gcn_layers:
            x = gcn(x, distances, self.scale_thresholds)
            x = self.dropout(x)

        # Global mean pooling over nodes
        mask_expanded = mask.unsqueeze(-1).float()
        x_sum = (x * mask_expanded).sum(dim=1)
        x_mean = x_sum / mask_expanded.sum(dim=1).clamp(min=1)

        # Predict
        out = self.predictor(x_mean).squeeze(-1)

        return out

    def training_step(self, batch, batch_idx):
        coords, elements, adj, mask, labels = batch
        preds = self(coords, elements, adj, mask)
        loss = nn.functional.mse_loss(preds, labels)

        self.log('train_loss', loss, prog_bar=True)
        self.log('train_mae', (preds - labels).abs().mean(), prog_bar=True)

        return loss

    def validation_step(self, batch, batch_idx):
        coords, elements, adj, mask, labels = batch
        preds = self(coords, elements, adj, mask)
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
# MODEL 2: NON-SPECIES TOPOLOGICAL TRANSFORMER (Original)
# ============================================================================

def collate_persistence_batch_no_species(batch: List[dict]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Collate persistence diagrams without element information.
    Returns tokens in 3D format: [betti_number, birth, lifetime]
    Handles variable Betti dimensions from precomputed data.
    """
    max_tokens = 0

    for sample in batch:
        # Count total tokens across all Betti dimensions
        total_tokens = sum(len(pers_k) for pers_k in sample['persistence'])
        max_tokens = max(max_tokens, total_tokens)

    batch_size = len(batch)
    tokens = torch.zeros(batch_size, max_tokens, 3)  # 3D: no element info
    mask = torch.zeros(batch_size, max_tokens, dtype=torch.bool)
    labels = torch.zeros(batch_size)

    for i, sample in enumerate(batch):
        token_list = []

        # Iterate through all Betti dimensions
        for betti_dim, pers_k in enumerate(sample['persistence']):
            for birth, death, _ in pers_k:  # Ignore onehot element info
                lifetime = death - birth
                token_list.append([betti_dim, birth, lifetime])

        n_tokens = len(token_list)

        if n_tokens > 0:
            tokens[i, :n_tokens] = torch.tensor(token_list, dtype=torch.float32)
            mask[i, :n_tokens] = True

        labels[i] = sample['label']

    return tokens, mask, labels

class TopologicalTransformer(pl.LightningModule):
    """
    Non-species augmented topological transformer.
    Tokens: (betti_number, birth, lifetime) - NO element info
    """

    def __init__(
        self,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 3,
        dropout: float = 0.1,
        lr: float = 1e-3,
        max_betti_dim: int = 10,
    ):
        super().__init__()
        self.save_hyperparameters()

        # Token embedding components (no element info)
        self.betti_embedding = nn.Embedding(max_betti_dim, d_model)  # Support multiple Betti dims
        self.birth_proj = nn.Linear(1, d_model)
        self.lifetime_proj = nn.Linear(1, d_model)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True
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
            tokens: (batch, num_tokens, 3) - [betti_number, birth, lifetime]
            mask: (batch, num_tokens)
        """
        betti_idx = tokens[:, :, 0].long()
        birth = tokens[:, :, 1:2]
        lifetime = tokens[:, :, 2:3]

        # Embed components (no element pair)
        betti_emb = self.betti_embedding(betti_idx)
        birth_emb = self.birth_proj(birth)
        lifetime_emb = self.lifetime_proj(lifetime)

        # Combine embeddings
        x = betti_emb + birth_emb + lifetime_emb

        # Transformer
        attn_mask = ~mask
        x = self.transformer(x, src_key_padding_mask=attn_mask)

        # Mean pooling
        mask_expanded = mask.unsqueeze(-1).float()
        x_sum = (x * mask_expanded).sum(dim=1)
        x_mean = x_sum / mask_expanded.sum(dim=1).clamp(min=1)

        # Predict
        out = self.predictor(x_mean).squeeze(-1)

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
# MODEL 3: ELEMENT-ENRICHED TOPOLOGICAL TRANSFORMER (Current)
# ============================================================================

class ElementEnrichedTransformer(pl.LightningModule):
    """
    Element-enriched topological transformer.
    Tokens: (betti_number, birth, lifetime, onehot_c, onehot_h)
    """

    def __init__(
        self,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 3,
        dropout: float = 0.1,
        lr: float = 1e-3,
        max_betti_dim: int = 10,
    ):
        super().__init__()
        self.save_hyperparameters()

        # Token embedding components
        self.betti_embedding = nn.Embedding(max_betti_dim, d_model)  # Support multiple Betti dims
        self.birth_proj = nn.Linear(1, d_model)
        self.lifetime_proj = nn.Linear(1, d_model)
        self.element_onehot_proj = nn.Linear(2, d_model)  # one-hot [C, H]

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True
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
            mask: (batch, num_tokens)
        """
        betti_idx = tokens[:, :, 0].long()
        birth = tokens[:, :, 1:2]
        lifetime = tokens[:, :, 2:3]
        element_onehot = tokens[:, :, 3:5]

        # Embed components
        betti_emb = self.betti_embedding(betti_idx)
        birth_emb = self.birth_proj(birth)
        lifetime_emb = self.lifetime_proj(lifetime)
        element_emb = self.element_onehot_proj(element_onehot)

        # Combine embeddings
        x = betti_emb + birth_emb + lifetime_emb + element_emb

        # Transformer
        attn_mask = ~mask
        x = self.transformer(x, src_key_padding_mask=attn_mask)

        # Mean pooling
        mask_expanded = mask.unsqueeze(-1).float()
        x_sum = (x * mask_expanded).sum(dim=1)
        x_mean = x_sum / mask_expanded.sum(dim=1).clamp(min=1)

        # Predict
        out = self.predictor(x_mean).squeeze(-1)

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
# ABLATION STUDY RUNNER
# ============================================================================

def run_ablation_study():
    """Run all three models and compare results."""

    # Hyperparameters
    BATCH_SIZE = 32
    TRAIN_SAMPLES = 1000
    VAL_SAMPLES = 200
    PATIENCE = 15  # Early stopping patience

    print("="*80)
    print("ABLATION STUDY: Comparing Three Architectures")
    print("="*80)
    print(f"\nDataset: QM9 Hydrocarbons (real DFT-calculated HOMO-LUMO gaps)")
    print(f"Samples: {TRAIN_SAMPLES} train, {VAL_SAMPLES} validation")
    print(f"Task: Predict HOMO-LUMO gap (eV)")
    print(f"Early stopping: patience={PATIENCE}, unlimited epochs\n")

    results = {}

    # ========================================================================
    # MODEL 1: NAIVE GCN
    # ========================================================================

    print("\n" + "="*80)
    print("MODEL 1: IMPROVED MULTI-SCALE GCN")
    print("="*80)
    print("Architecture: Multi-scale GCN with SE(3) invariant features")
    print("Node features: element type (C/H) + k-nearest neighbor distances")
    print("Edges: 4 scales [2.0, 4.0, 6.0, 8.0]Å with learned attention")
    print("Key improvements: SE(3) invariance, multi-scale reasoning")

    # Create graph datasets
    print("\nLoading QM9 molecules for graph representation...")
    graph_train = MolecularGraphDataset(max_samples=TRAIN_SAMPLES, seed=42)
    graph_val = MolecularGraphDataset(max_samples=VAL_SAMPLES, seed=1042)

    graph_train_loader = DataLoader(
        graph_train, batch_size=BATCH_SIZE, shuffle=True,
        collate_fn=collate_graph_batch, num_workers=0
    )
    graph_val_loader = DataLoader(
        graph_val, batch_size=BATCH_SIZE, shuffle=False,
        collate_fn=collate_graph_batch, num_workers=0
    )

    # Create model
    gcn_model = NaiveGCN(hidden_dim=64, n_layers=3, dropout=0.1, lr=1e-3)

    # Callbacks
    early_stop_gcn = EarlyStopping(
        monitor='val_loss',
        patience=PATIENCE,
        mode='min',
        verbose=True
    )

    # Trainer
    gcn_trainer = pl.Trainer(
        max_epochs=-1,  # Unlimited epochs
        accelerator='auto',
        devices=1,
        callbacks=[early_stop_gcn],
        enable_progress_bar=True,
        enable_model_summary=True,
    )

    print("\nTraining GCN...")
    start_time = time.time()
    gcn_trainer.fit(gcn_model, graph_train_loader, graph_val_loader)
    gcn_time = time.time() - start_time

    # Get best metrics
    results['GCN'] = {
        'best_val_loss': early_stop_gcn.best_score.item(),
        'epochs': gcn_trainer.current_epoch,
        'time': gcn_time
    }

    print(f"\nGCN Results:")
    print(f"  Best val_loss: {results['GCN']['best_val_loss']:.4f}")
    print(f"  Epochs trained: {results['GCN']['epochs']}")
    print(f"  Training time: {gcn_time:.1f}s")

    # ========================================================================
    # MODEL 2: NON-SPECIES TOPOLOGICAL TRANSFORMER
    # ========================================================================

    print("\n" + "="*80)
    print("MODEL 2: NON-SPECIES TOPOLOGICAL TRANSFORMER")
    print("="*80)
    print("Architecture: Transformer on persistence diagrams")
    print("Tokens: [betti_number, birth, lifetime]")
    print("NO element embeddings")

    # Create persistence datasets
    print("\nLoading QM9 molecules with precomputed persistence...")
    pers_train = QM9HydrocarbonDatasetCached(max_samples=TRAIN_SAMPLES, seed=42)
    pers_val = QM9HydrocarbonDatasetCached(max_samples=VAL_SAMPLES, seed=1042)

    topo_train_loader = DataLoader(
        pers_train, batch_size=BATCH_SIZE, shuffle=True,
        collate_fn=collate_persistence_batch_no_species, num_workers=0
    )
    topo_val_loader = DataLoader(
        pers_val, batch_size=BATCH_SIZE, shuffle=False,
        collate_fn=collate_persistence_batch_no_species, num_workers=0
    )

    # Create model
    topo_model = TopologicalTransformer(d_model=64, n_heads=4, n_layers=3, dropout=0.1, lr=1e-3)

    # Callbacks
    early_stop_topo = EarlyStopping(
        monitor='val_loss',
        patience=PATIENCE,
        mode='min',
        verbose=True
    )

    # Trainer
    topo_trainer = pl.Trainer(
        max_epochs=-1,
        accelerator='auto',
        devices=1,
        callbacks=[early_stop_topo],
        enable_progress_bar=True,
        enable_model_summary=True,
    )

    print("\nTraining Non-Species Topological Transformer...")
    start_time = time.time()
    topo_trainer.fit(topo_model, topo_train_loader, topo_val_loader)
    topo_time = time.time() - start_time

    # Get best metrics
    results['Topological (No Species)'] = {
        'best_val_loss': early_stop_topo.best_score.item(),
        'epochs': topo_trainer.current_epoch,
        'time': topo_time
    }

    print(f"\nTopological Transformer (No Species) Results:")
    print(f"  Best val_loss: {results['Topological (No Species)']['best_val_loss']:.4f}")
    print(f"  Epochs trained: {results['Topological (No Species)']['epochs']}")
    print(f"  Training time: {topo_time:.1f}s")

    # ========================================================================
    # MODEL 3: ELEMENT-ENRICHED TOPOLOGICAL TRANSFORMER
    # ========================================================================

    print("\n" + "="*80)
    print("MODEL 3: ELEMENT-ENRICHED TOPOLOGICAL TRANSFORMER")
    print("="*80)
    print("Architecture: Transformer on persistence diagrams")
    print("Tokens: [betti_number, birth, lifetime, onehot_c, onehot_h]")
    print("WITH element one-hot embeddings (averaged over simplices)")

    # Reuse persistence datasets but with element-aware collation
    enriched_train_loader = DataLoader(
        pers_train, batch_size=BATCH_SIZE, shuffle=True,
        collate_fn=collate_persistence_batch, num_workers=0
    )
    enriched_val_loader = DataLoader(
        pers_val, batch_size=BATCH_SIZE, shuffle=False,
        collate_fn=collate_persistence_batch, num_workers=0
    )

    # Create model
    enriched_model = ElementEnrichedTransformer(d_model=64, n_heads=4, n_layers=3, dropout=0.1, lr=1e-3)

    # Callbacks
    early_stop_enriched = EarlyStopping(
        monitor='val_loss',
        patience=PATIENCE,
        mode='min',
        verbose=True
    )

    # Trainer
    enriched_trainer = pl.Trainer(
        max_epochs=-1,
        accelerator='auto',
        devices=1,
        callbacks=[early_stop_enriched],
        enable_progress_bar=True,
        enable_model_summary=True,
    )

    print("\nTraining Element-Enriched Topological Transformer...")
    start_time = time.time()
    enriched_trainer.fit(enriched_model, enriched_train_loader, enriched_val_loader)
    enriched_time = time.time() - start_time

    # Get best metrics
    results['Topological (Element-Enriched)'] = {
        'best_val_loss': early_stop_enriched.best_score.item(),
        'epochs': enriched_trainer.current_epoch,
        'time': enriched_time
    }

    print(f"\nElement-Enriched Topological Transformer Results:")
    print(f"  Best val_loss: {results['Topological (Element-Enriched)']['best_val_loss']:.4f}")
    print(f"  Epochs trained: {results['Topological (Element-Enriched)']['epochs']}")
    print(f"  Training time: {enriched_time:.1f}s")

    # ========================================================================
    # FINAL COMPARISON
    # ========================================================================

    print("\n" + "="*80)
    print("ABLATION STUDY RESULTS")
    print("="*80)
    print("\nModel Comparison:")
    print("-" * 80)
    print(f"{'Model':<45} {'Val Loss':<12} {'Epochs':<10} {'Time (s)'}")
    print("-" * 80)

    for model_name, metrics in results.items():
        print(f"{model_name:<45} {metrics['best_val_loss']:<12.4f} {metrics['epochs']:<10} {metrics['time']:.1f}")

    # Find best model
    best_model = min(results.items(), key=lambda x: x[1]['best_val_loss'])

    print("-" * 80)
    print(f"\nBest Model: {best_model[0]}")
    print(f"Best Validation Loss: {best_model[1]['best_val_loss']:.4f}")

    # Compute improvements
    gcn_loss = results['GCN']['best_val_loss']
    topo_loss = results['Topological (No Species)']['best_val_loss']
    enriched_loss = results['Topological (Element-Enriched)']['best_val_loss']

    print("\nRelative Improvements:")
    print(f"  Topological vs GCN: {((gcn_loss - topo_loss) / gcn_loss * 100):.1f}%")
    print(f"  Element-Enriched vs GCN: {((gcn_loss - enriched_loss) / gcn_loss * 100):.1f}%")
    print(f"  Element-Enriched vs Topological: {((topo_loss - enriched_loss) / topo_loss * 100):.1f}%")

    print("\n" + "="*80)
    print("Ablation study complete!")
    print("="*80)

    return results

if __name__ == "__main__":
    run_ablation_study()
