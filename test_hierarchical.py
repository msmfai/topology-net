"""
Test script for Model 4: Hierarchical Set-Based Topological Transformer
"""

import torch
import pytorch_lightning as pl
from torch.utils.data import DataLoader
from pytorch_lightning.callbacks import EarlyStopping
import time

from hierarchical_model import (
    HydrocarbonDatasetWithAtomSets,
    collate_hierarchical_batch,
    HierarchicalTopologicalTransformer
)

def main():
    print("="*80)
    print("MODEL 4: HIERARCHICAL SET-BASED TOPOLOGICAL TRANSFORMER")
    print("="*80)
    print("\nArchitecture:")
    print("  - Representation: Set (topology) of Sets (atoms)")
    print("  - Intra-topological attention: Atoms -> Topology summary")
    print("  - Inter-topological attention: Topology <-> Topology")
    print("  - Broadcasting: Topology -> Atoms")
    print("  - Iterative information flow across 3 hierarchical layers\n")

    # Hyperparameters
    BATCH_SIZE = 32
    NUM_SAMPLES = 1000
    MAX_CARBONS = 12
    PATIENCE = 15

    print("Generating dataset with atom sets...")
    train_dataset = HydrocarbonDatasetWithAtomSets(NUM_SAMPLES, MAX_CARBONS, seed=42)
    val_dataset = HydrocarbonDatasetWithAtomSets(200, MAX_CARBONS, seed=123)

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True,
        collate_fn=collate_hierarchical_batch, num_workers=0
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False,
        collate_fn=collate_hierarchical_batch, num_workers=0
    )

    print(f"Dataset: {len(train_dataset)} train, {len(val_dataset)} val")
    print(f"Task: Predict HOMO-LUMO gap (electronic band gap in eV)\n")

    # Create model
    model = HierarchicalTopologicalTransformer(
        d_model=64,
        n_heads=4,
        n_layers=3,
        dropout=0.1,
        lr=1e-3
    )

    print("Model parameters:")
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Total parameters: {total_params:,}\n")

    # Early stopping
    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=PATIENCE,
        mode='min',
        verbose=True
    )

    # Trainer
    trainer = pl.Trainer(
        max_epochs=-1,  # Unlimited
        accelerator='auto',
        devices=1,
        callbacks=[early_stop],
        enable_progress_bar=True,
        enable_model_summary=True,
    )

    print("Training hierarchical model...")
    print("="*80)
    start_time = time.time()
    trainer.fit(model, train_loader, val_loader)
    training_time = time.time() - start_time

    print("\n" + "="*80)
    print("HIERARCHICAL MODEL RESULTS")
    print("="*80)
    print(f"Best val_loss: {early_stop.best_score.item():.4f}")
    print(f"Epochs trained: {trainer.current_epoch}")
    print(f"Training time: {training_time:.1f}s")
    print(f"Approximate val_MAE: {torch.sqrt(torch.tensor(early_stop.best_score.item())):.4f}")

    # Test predictions
    print("\nSample predictions:")
    model.eval()
    with torch.no_grad():
        for i, batch in enumerate(val_loader):
            if i >= 1:
                break
            topo_features, topo_mask, atom_features, atom_mask, atom_sets, labels = batch
            preds = model(topo_features, topo_mask, atom_features, atom_mask, atom_sets)

            print(f"\nBatch {i+1}:")
            for j in range(min(5, len(labels))):
                true_val = labels[j].item()
                pred_val = preds[j].item()
                n_topo = topo_mask[j].sum().item()
                n_atoms = atom_mask[j].sum().item()
                print(f"  True={true_val:.2f} eV, Pred={pred_val:.2f} eV, "
                      f"Error={abs(true_val-pred_val):.2f} eV, "
                      f"#Topo={int(n_topo)}, #Atoms={int(n_atoms)}")

    print("\n" + "="*80)

if __name__ == "__main__":
    main()
