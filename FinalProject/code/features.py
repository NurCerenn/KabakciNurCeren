# purpose of this script is to turn a peptide sequence into a row of numbers that a model can learn from.
# 35 features per peptide:
#   10  global physicochemical  (size, charge, hydrophobicity, amphipathicity)
#    5  grouped composition     (fraction cationic, anionic, ...)
#   20  amino acid composition  (percentage of each residue)

# Depends only on numpy and pandas.


#%% packages
import numpy as np
import pandas as pd

from amp_utils import AMINO_ACIDS

# %% Kyte & Doolittle (1982) hydropathy. 
# Positive = water-avoiding. The mean of
# these over a sequence is called GRAVY (GRand AVerage of hYdropathy).
KYTE_DOOLITTLE = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5,
    "Q": -3.5, "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5,
    "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6,
    "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}
# %% Eisenberg et al. (1984) consensus scale.
#  Used for the hydrophobic moment because that is the scale the moment was defined on.
EISENBERG = {
    "A": 0.62, "R": -2.53, "N": -0.78, "D": -0.90, "C": 0.29,
    "Q": -0.85, "E": -0.74, "G": 0.48, "H": -0.40, "I": 1.38,
    "L": 1.06, "K": -1.50, "M": 0.64, "F": 1.19, "P": 0.12,
    "S": -0.18, "T": -0.05, "W": 0.81, "Y": 0.26, "V": 1.08,
}


# %% Radzicka & Wolfenden (1988) free energy of transfer from cyclohexane to
# water, kcal/mol. Averaged over a sequence this is the Boman index, an
# estimate of how readily a peptide binds other proteins and membranes.
BOMAN = {
    "L": -4.92, "I": -4.92, "V": -4.04, "F": -2.98, "M": -2.35,
    "W": -2.33, "A": -1.81, "C": -1.28, "G": -0.94, "Y": 0.14,
    "T": 2.57, "S": 3.40, "H": 4.66, "Q": 5.54, "K": 5.55,
    "N": 6.64, "E": 6.81, "D": 8.72, "R": 14.92, "P": 0.00,
}


# %% Average residue masses in daltons (the mass of a free amino acid minus the
# water lost in forming the peptide bond).
RESIDUE_MASS = {
    "G": 57.0519, "A": 71.0788, "S": 87.0782, "P": 97.1167, "V": 99.1326,
    "T": 101.1051, "C": 103.1388, "L": 113.1594, "I": 113.1594,
    "N": 114.1038, "D": 115.0886, "Q": 128.1307, "K": 128.1741,
    "E": 129.1155, "M": 131.1926, "H": 137.1411, "F": 147.1766,
    "R": 156.1875, "Y": 163.1760, "W": 186.2132,
}
WATER_MASS = 18.0153

# %% Acid dissociation constants.
#  A group with pKa p is half ionised at pH = p.
# Used for both net charge and isoelectric point, so those two features are
# guaranteed to agree with each other.
PKA_SIDE_POSITIVE = {"K": 10.53, "R": 12.48, "H": 6.00}
PKA_SIDE_NEGATIVE = {"D": 3.65, "E": 4.25, "C": 8.18, "Y": 10.07}
PKA_N_TERMINUS = 9.69
PKA_C_TERMINUS = 2.34

# %%
# Chemical groupings used for the five grouped-composition features. A residue
# may belong to more than one group; these are descriptive, not a partition.
GROUPS = {
    "cationic": "KRH",       # positively charged near neutral pH
    "anionic": "DE",         # negatively charged near neutral pH
    "polar": "STNQCY",       # uncharged but water-friendly
    "hydrophobic": "AVLIMFW",
    "tiny": "AGCST",         # small side chains, flexible backbone
}
# %% net charge
def net_charge(sequence, ph=7.0):
    """Net electrical charge of the peptide at a given pH.
    The Henderson-Hasselbalch equation gives that fraction:

        positive group:  1 / (1 + 10^(pH - pKa))
        negative group: -1 / (1 + 10^(pKa - pH))
    """
    charge = 1.0 / (1.0 + 10 ** (ph - PKA_N_TERMINUS))          # N terminus
    charge += -1.0 / (1.0 + 10 ** (PKA_C_TERMINUS - ph))        # C terminus
    for residue, pka in PKA_SIDE_POSITIVE.items():
        charge += sequence.count(residue) / (1.0 + 10 ** (ph - pka))
    for residue, pka in PKA_SIDE_NEGATIVE.items():
        charge -= sequence.count(residue) / (1.0 + 10 ** (pka - ph))
    return charge
# %%
# pI
def isoelectric_point(sequence, low=0.0, high=14.0, tolerance=0.01):
    """The pH at which the peptide carries no net charge.

    There is no formula the net_charge(), it is a smooth, strictly
    decreasing function of pH, so find the pH where it crosses zero by
    bisection. Each step halves the interval that must contain the answer, so
    about 11 steps reach 0.01 pH units.

    defining net_charge() here, rather than an outside library, means pI
    and net charge can never disagree.
    """
    for _ in range(100):
        middle = (low + high) / 2.0
        if high - low < tolerance:
            return middle
        if net_charge(sequence, middle) > 0:
            low = middle        # still positive: the crossing is at higher pH
        else:
            high = middle
    return (low + high) / 2.0

# %%
#grayv score
def gravy(sequence):
    """Mean Kyte-Doolittle hydropathy. Positive = overall water-avoiding."""
    return float(np.mean([KYTE_DOOLITTLE[r] for r in sequence]))
# %%
#Amphipathicity 

def hydrophobic_moment(sequence, window=11, angle_degrees=100.0):
    """Amphipathicity: how one-sided the peptide's hydrophobicity is.

        high moment -> one face is greasy, the other is charged. 
        low moment  -> hydrophobic residues are scattered, the faces are alike.

    The moment is computed in a sliding window, because only part of a long
    peptide may be helical, and the largest window value is returned. For
    peptides shorter than the window the whole sequence is used.

    Dividing by the window length keeps the value comparable between peptides
    of different size.
    """
    angles = np.deg2rad(angle_degrees) * np.arange(len(sequence))
    values = np.array([EISENBERG[r] for r in sequence])
    width = min(window, len(sequence))

    best = 0.0
    for start in range(0, len(sequence) - width + 1):
        slice_values = values[start:start + width]
        slice_angles = angles[start:start + width]
        horizontal = np.sum(slice_values * np.cos(slice_angles))
        vertical = np.sum(slice_values * np.sin(slice_angles))
        best = max(best, np.hypot(horizontal, vertical) / width)
    return float(best)

# %%
def aliphatic_index(sequence):
    """Relative volume taken up by aliphatic side chains (A, V, I, L).

    Ikai (1980). The coefficients 2.9 and 3.9 are the side chain volumes
    relative to alanine. Associated with how thermally stable a protein is,
    and here a convenient summary of bulky-greasy content.
    """
    length = len(sequence)
    mole_percent = {r: 100.0 * sequence.count(r) / length for r in "AVIL"}
    return (mole_percent["A"]
            + 2.9 * mole_percent["V"]
            + 3.9 * (mole_percent["I"] + mole_percent["L"]))


# %%
def boman_index(sequence):
    """Protein-binding potential, kcal/mol per residue.

    Above about 2.48 a peptide is considered likely to bind other proteins,
    which for an AMP can mean either a useful target or unwanted toxicity.
    """
    return float(np.mean([BOMAN[r] for r in sequence]))
# %%
def aromaticity(sequence):
    """Fraction of residues that are F, W or Y."""
    return sum(sequence.count(r) for r in "FWY") / len(sequence)


# %%
def molecular_weight(sequence):
    """Mass in daltons: the residues plus the one water molecule at the ends."""
    return sum(RESIDUE_MASS[r] for r in sequence) + WATER_MASS
# %%
def group_fraction(sequence, residues):
    """Fraction of the sequence made up of the given set of residues."""
    return sum(sequence.count(r) for r in residues) / len(sequence)


# %%

def peptide_features(sequence):
    """All 35 features for one peptide, as an ordered dictionary."""
    length = len(sequence)
    charge = net_charge(sequence)

    row = {
        # --- global physicochemical ---
        "length": float(length),
        "molecular_weight": molecular_weight(sequence),
        "net_charge": charge,
        "charge_per_residue": charge / length,
        "isoelectric_point": isoelectric_point(sequence),
        "gravy": gravy(sequence),
        "hydrophobic_moment": hydrophobic_moment(sequence),
        "aliphatic_index": aliphatic_index(sequence),
        "boman_index": boman_index(sequence),
        "aromaticity": aromaticity(sequence),
    }

    # --- grouped composition ---
    for name, residues in GROUPS.items():
        row[f"frac_{name}"] = group_fraction(sequence, residues)

    # --- single amino acid composition, as a percentage ---
    for residue in AMINO_ACIDS:
        row[f"pct_{residue}"] = 100.0 * sequence.count(residue) / length

    return row
# %%
GLOBAL_FEATURES = [
    "length", "molecular_weight", "net_charge", "charge_per_residue",
    "isoelectric_point", "gravy", "hydrophobic_moment", "aliphatic_index",
    "boman_index", "aromaticity",
]
GROUP_FEATURES = [f"frac_{name}" for name in GROUPS]
COMPOSITION_FEATURES = [f"pct_{residue}" for residue in AMINO_ACIDS]
ALL_FEATURES = GLOBAL_FEATURES + GROUP_FEATURES + COMPOSITION_FEATURES
# %%
def feature_table(sequences):
    """Features for many peptides, as a DataFrame with one row per sequence.
    Results are cached per distinct sequence."""
    cache = {}
    rows = []
    for sequence in sequences:
        if sequence not in cache:
            cache[sequence] = peptide_features(sequence)
        rows.append(cache[sequence])
    return pd.DataFrame(rows, columns=ALL_FEATURES).reset_index(drop=True)


# %%
def build_lookup(benchmark, methods):
    """Feature table for every sequence used by the given methods."""
    wanted = benchmark[benchmark["method"].isin(["positive"] + list(methods))]
    unique_sequences = pd.unique(wanted["sequence"])
    lookup = feature_table(unique_sequences)
    lookup.index = unique_sequences
    return lookup
# %%
