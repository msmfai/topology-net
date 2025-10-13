"""
Precompute persistent homology for all QM9 hydrocarbons and save to HDF5.

This script processes the entire QM9 hydrocarbon dataset, computes all
persistent homology features (β0, β1, β2, ...), and saves them to an
HDF5 file for fast loading during training.

Usage:
    uv run precompute_qm9_homology.py

Output:
    qm9_hydrocarbons_homology.h5 - HDF5 file containing precomputed features
"""

import pandas as pd
import numpy as np
import h5py
from rdkit import Chem
from rdkit.Chem import AllChem
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

from homologynet import (
    compute_distance_matrix,
    compute_element_onehot,
    compute_all_persistent_homology
)


def precompute_qm9_homology(csv_path='qm9.csv', output_path='qm9_hydrocarbons_homology.h5'):
    """
    Precompute persistent homology for all QM9 hydrocarbons.

    Args:
        csv_path: Path to qm9.csv file
        output_path: Path to output HDF5 file
    """
    print("="*80)
    print("QM9 HYDROCARBON HOMOLOGY PREPROCESSING")
    print("="*80)
    print(f"\nInput: {csv_path}")
    print(f"Output: {output_path}\n")

    # Load QM9 dataset
    print("Loading QM9 dataset...")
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
    print(f"HOMO-LUMO gap range: {hydrocarbons['gap_eV'].min():.2f} - {hydrocarbons['gap_eV'].max():.2f} eV")

    # Create HDF5 file
    print(f"\nCreating HDF5 file: {output_path}")
    with h5py.File(output_path, 'w') as h5f:
        # Create datasets with appropriate dtypes
        # We'll store variable-length data using groups

        # Metadata group
        meta_group = h5f.create_group('metadata')
        meta_group.attrs['n_molecules'] = len(hydrocarbons)
        meta_group.attrs['description'] = 'Precomputed persistent homology for QM9 hydrocarbons'
        meta_group.attrs['max_betti_dim'] = 3  # β0 through β2 (capped at 3 dimensions)

        # Create molecule group to store each molecule's data
        mol_group = h5f.create_group('molecules')

        # Process each molecule
        print("\nProcessing molecules...")
        skipped = 0
        processed = 0

        for idx, row in tqdm(hydrocarbons.iterrows(), total=len(hydrocarbons), desc="Computing homology"):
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
                result = AllChem.EmbedMolecule(mol, randomSeed=42)
                if result != 0:  # Embedding failed
                    skipped += 1
                    continue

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

                # Compute persistence with one-hot encodings (capped at β0, β1, β2)
                distances = compute_distance_matrix(coords)
                onehot = compute_element_onehot(elements)
                all_pers = compute_all_persistent_homology(distances, onehot, max_scale=10.0, max_betti_dim=3)

                # Create a group for this molecule
                mol_id = f"mol_{processed:06d}"
                mol_subgroup = mol_group.create_group(mol_id)

                # Store metadata
                mol_subgroup.attrs['smiles'] = smiles
                mol_subgroup.attrs['gap_eV'] = gap_eV
                mol_subgroup.attrs['n_atoms'] = len(coords)
                mol_subgroup.attrs['n_betti_dims'] = len(all_pers)

                # Store persistence diagrams for each Betti dimension
                for betti_dim, pers_k in enumerate(all_pers):
                    if len(pers_k) > 0:
                        # Convert to structured array for efficient storage
                        # Each feature: (birth, death, onehot_c, onehot_h)
                        pers_array = np.array([
                            (birth, death, oh[0], oh[1])
                            for birth, death, oh in pers_k
                        ], dtype=[('birth', 'f4'), ('death', 'f4'), ('onehot_c', 'f4'), ('onehot_h', 'f4')])

                        mol_subgroup.create_dataset(f'betti_{betti_dim}', data=pers_array)

                processed += 1

            except Exception as e:
                skipped += 1
                continue

        print(f"\n{'='*80}")
        print(f"Processing complete!")
        print(f"  Successfully processed: {processed} molecules")
        print(f"  Skipped: {skipped} molecules")
        print(f"  Output file: {output_path}")
        print(f"{'='*80}\n")


def inspect_h5_file(h5_path='qm9_hydrocarbons_homology.h5'):
    """
    Inspect the contents of the HDF5 file.

    Args:
        h5_path: Path to HDF5 file
    """
    print(f"Inspecting {h5_path}...")
    print("="*80)

    with h5py.File(h5_path, 'r') as h5f:
        # Print metadata
        print("\nMetadata:")
        for key, val in h5f['metadata'].attrs.items():
            print(f"  {key}: {val}")

        # Print sample molecules
        print("\nFirst 5 molecules:")
        mol_group = h5f['molecules']
        for i, mol_id in enumerate(list(mol_group.keys())[:5]):
            mol = mol_group[mol_id]
            print(f"\n  {mol_id}:")
            print(f"    SMILES: {mol.attrs['smiles']}")
            print(f"    Gap: {mol.attrs['gap_eV']:.3f} eV")
            print(f"    Atoms: {mol.attrs['n_atoms']}")
            print(f"    Betti dimensions: {mol.attrs['n_betti_dims']}")

            for betti_dim in range(mol.attrs['n_betti_dims']):
                key = f'betti_{betti_dim}'
                if key in mol:
                    data = mol[key][:]
                    print(f"      β{betti_dim}: {len(data)} features")

    print("\n" + "="*80)


if __name__ == "__main__":
    # Precompute homology
    precompute_qm9_homology()

    # Inspect the output
    print("\n")
    inspect_h5_file()
