"""
QM9 Hydrocarbon Dataset with Real HOMO-LUMO Gaps

This module loads hydrocarbon molecules from the QM9 dataset with
DFT-calculated HOMO-LUMO gaps.
"""

import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from torch.utils.data import Dataset
from typing import List, Tuple
import warnings
warnings.filterwarnings('ignore')

from homologynet import (
    compute_distance_matrix,
    compute_element_onehot,
    simple_persistent_homology_0d,
    simple_persistent_homology_1d
)


class QM9HydrocarbonDataset(Dataset):
    """
    QM9 dataset filtered for hydrocarbons only (C and H).
    Uses real DFT-calculated HOMO-LUMO gaps.
    """

    def __init__(self, csv_path: str = 'qm9.csv', max_samples: int = None, seed: int = 42):
        """
        Args:
            csv_path: Path to qm9.csv file
            max_samples: Maximum number of samples to load (None for all)
            seed: Random seed for reproducibility
        """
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

                # Compute persistence with one-hot encodings
                distances = compute_distance_matrix(coords)
                onehot = compute_element_onehot(elements)
                pers_0 = simple_persistent_homology_0d(distances, onehot, max_scale=10.0)
                pers_1 = simple_persistent_homology_1d(distances, onehot, max_scale=10.0)

                self.samples.append({
                    'smiles': smiles,
                    'pers_0': pers_0,
                    'pers_1': pers_1,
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


def create_qm9_dataloaders(train_size: int = 1000, val_size: int = 200,
                           batch_size: int = 32, seed: int = 42):
    """
    Create train and validation dataloaders from QM9 hydrocarbons.

    Args:
        train_size: Number of training samples
        val_size: Number of validation samples
        batch_size: Batch size
        seed: Random seed

    Returns:
        train_loader, val_loader
    """
    from torch.utils.data import DataLoader
    from homologynet import collate_persistence_batch

    # Create datasets with different seeds for train/val
    train_dataset = QM9HydrocarbonDataset(
        max_samples=train_size,
        seed=seed
    )

    val_dataset = QM9HydrocarbonDataset(
        max_samples=val_size,
        seed=seed + 1000  # Different seed for validation
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_persistence_batch,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_persistence_batch,
        num_workers=0
    )

    return train_loader, val_loader
