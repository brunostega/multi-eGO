import pandas as pd
import os
from .model_config import config

mg_OO_c12_rep = 7.5e-7
mg_OMOM_c12_rep = 2.5e-6  # This might be shifted down looking at ATDhisto
mg_HH_c12_rep = 1.2e-8
mg_ON_c12_rep = 7.5e-7
mg_NN_c12_rep = 2.5e-5

mg_HO_sigma = 0.169500
mg_eps_HO = 0.15


eps_O = 0.085
eps_OM = 0.085
eps_OA = 0.085
eps_N = 0.085
eps_NT = 0.085
eps_NL = 0.085
eps_NR = 0.085
eps_NZ = 0.085
eps_NE = 0.085
eps_C = 0.085
eps_CZ = 0.085
eps_CH = 0.15
eps_CH1 = 0.07
eps_CH1t = 0.085
eps_CAH = 0.085
eps_CH2 = 0.13
eps_CAH2 = 0.15
eps_CH3 = 0.13
eps_CH2r = 0.085
eps_S = 0.085
eps_SH = 0.085
eps_CH3p = 0.00
eps_P = 0.00
eps_OE = 0.00
eps_CR1 = 0.00
eps_H = 0.00
eps_C0 = 0.00

# Dataframe with atom types and associated parameters
gromos_atp = pd.DataFrame(
    {
        "name": [
            "O",
            "OS",
            "OM",
            "OA",
            "OAr",
            "N",
            "NT",
            "NL",
            "NR",
            "NRd",
            "NZ",
            "NE",
            "C",
            "CR",
            "CS",
            "CZ",
            "CH",
            "CH1",
            "CH1b",
            "CH1t",
            "CAH",
            "CH2",
            "CH2b",
            "CH2t",
            "CAH2",
            "CH3",
            "CH3t",
            "CH3b",
            "CH2r",
            "S",
            "SM",
            "SH",
            "CH3p",
            "P",
            "OE",
            "CR1",
            "H",
            "C0",
        ],
        "at.num": [8, 8, 8, 8, 8, 7, 7, 7, 7, 7, 7, 7, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6,  6, 6, 6, 6, 6, 6, 16, 16, 16, 6, 15, 8, 6, 1, 20],
        "rc_c12": [
            2.5 * 0.262134**12,  # "O",   2.631580e-07
            2.5 * 0.262134**12,  # "OS",   2.631580e-07
            2.5 * 0.253061**12,  # "OM",  1.724403e-07
            2.5 * 0.276621**12,  # "OA",  5.018430e-07
            2.5 * 0.276621**12,  # "OAr",  5.018430e-07
            2.5 * 0.289746**12,  # "N",   8.752940e-07
            2.5 * 0.317224**12,  # "NT",  2.596154e-06
            2.5 * 0.289746**12,  # "NL",  8.752940e-07
            2.5 * 0.303155**12,  # "NR",  1.506347e-06
            2.5 * 0.303155**12,  # "NRd",  1.506347e-06
            2.5 * 0.289746**12,  # "NZ",  8.752940e-07
            2.5 * 0.289746**12,  # "NE",  8.752940e-07
            2.5 * 0.317248**12,  # "C",   2.598570e-06
            2.5 * 0.317248**12,  # "CR",   2.598570e-06
            2.5 * 0.317248**12,  # "CS",   2.598570e-06
            2.5 * 0.317248**12,  # "CZ",   2.598570e-06
            2.5 * 0.317248**12,  # "CH",  2.598570e-06
            2.5 * 0.415167**12,  # "CH1", 6.555574e-05
            2.5 * 0.415167**12,  # "CH1b", 6.555574e-05
            2.5 * 0.415167**12,  # "CH1t", 6.555574e-05
            2.5 * 0.415167**12,  # "CAH", 6.555574e-05
            2.5 * 0.368035**12,  # "CH2", 1.543890e-05
            2.5 * 0.368035**12,  # "CH2b", 1.543890e-05
            2.5 * 0.368035**12,  # "CAH2",1.543890e-05
            2.5 * 0.350505**12,  # "CH3", 8.595562e-06
            2.5 * 0.350505**12,  # "CH3t", 8.595562e-06
            2.5 * 0.350505**12,  # "CH3b", 8.595562e-06
            2.5 * 0.368035**12,  # "CH2t",1.543890e-05
            2.5 * 0.360236**12,  # "CH2r",1.193966e-05
            2.5 * 0.318498**12,  # "S",   2.724050e-06
            2.5 * 0.318498**12,  # "SM",   2.724050e-06
            2.5 * 0.318498**12,  # "SH",   2.724050e-06
            2.5 * 0.350981**12,  # "CH3p",8.736473e-06
            2.5 * 0.328121**12,  # "P",   3.893600e-06
            2.5 * 0.268811**12,  # "OE",  3.558824e-07
            2.5 * 0.341540**12,  # "CR1", 6.298560e-06
            2.5 * 0.163538**12,  # "H",   9.148590e-10
            2.5 * 0.262363**12,  # "C0",  2.659360e-07
        ],
        # all to ch2 except ch e ch3
        "mg_c12": [
            4.0 * 0.27601**12 * eps_O,  # "O",  sig=0.27601
            4.0 * 0.27601**12 * eps_O,  # "OS",  sig=0.27601
            4.0 * 0.26259**12 * eps_OM,  # "OM", sig=0.26259
            4.0 * 0.29548**12 * eps_OA,  # "OA", sig=0.29548
            4.0 * 0.29548**12 * eps_OA,  # "OA", sig=0.29548
            4.0 * 0.31365**12 * eps_N,  # "N",  sig=0.31365
            4.0 * 0.35722**12 * eps_NT,  # "NT", sig=0.35722
            4.0 * 0.31365**12 * eps_NL,  # "NL", sig=0.31365
            4.0 * 0.33411**12 * eps_NR,  # "NR", sig=0.33411
            4.0 * 0.33411**12 * eps_NR,  # "NR", sig=0.33411
            4.0 * 0.31365**12 * eps_NZ,  # "NZ", sig=0.31365
            4.0 * 0.31365**12 * eps_NE,  # "NE", sig=0.31365
            4.0 * 0.35812**12 * eps_C,  # "C",  sig=0.35812
            4.0 * 0.35812**12 * eps_C,  # "CR",  sig=0.35812
            4.0 * 0.35812**12 * eps_C,  # "CS",  sig=0.35812
            4.0 * 0.35812**12 * eps_CZ,  # "CZ",  sig=0.35812
            4.0 * 0.35812**12 * eps_CH,  # "CH", sig=0.35812
            4.0 * 0.44592**12 * eps_CH1,  # "CH1",  sig=0.50192
            4.0 * 0.44592**12 * eps_CH1,  # "CH1b",  sig=0.50192
            4.0 * 0.44592**12 * eps_CH1t,  # "CH1t",  sig=0.50192
            4.0 * 0.44592**12 * eps_CAH,  # "CAH",  sig=0.50192
            4.0 * 0.40704**12 * eps_CH2,  # "CH2",  sig=0.40704
            4.0 * 0.40704**12 * eps_CH2,  # "CH2b",  sig=0.40704
            4.0 * 0.40704**12 * eps_CH2,  # "CH2t",  sig=0.40704
            4.0 * 0.40704**12 * eps_CAH2,  # "CAH2", sig=0.40704
            4.0 * 0.37479**12 * eps_CH3,  # "CH3",  sig=0.37479
            4.0 * 0.37479**12 * eps_CH3,  # "CH3t",  sig=0.37479
            4.0 * 0.37479**12 * eps_CH3,  # "CH3b",  sig=0.37479
            4.0 * 0.39547**12 * eps_CH2r,  # "CH2r", sig=0.39547
            4.0 * 0.33077**12 * eps_S,  # "S",    sig=0.33077
            4.0 * 0.33077**12 * eps_S,  # "S",    sig=0.33077
            4.0 * 0.33077**12 * eps_SH,  # "SH",    sig=0.33077
            4.0 * 0.37479**12 * eps_CH3p,  # "CH3p", sig=0.37479
            4.0 * 0.33856**12 * eps_P,  # "P",    sig=0.33856
            4.0 * 0.28492**12 * eps_OE,  # "OE",   sig=0.28492
            4.0 * 0.37412**12 * eps_CR1,  # "CR1",  sig=0.37412
            4.0 * 0.000000000 * eps_H,  # "H",
            4.0 * 0.000000000 * eps_C0,  # "C0",
        ],
        "mg_c6": [
            4.0 * 0.27601**6 * eps_O,  # "O",
            4.0 * 0.27601**6 * eps_O,  # "OS",
            4.0 * 0.26259**6 * eps_OM,  # "OM",
            4.0 * 0.29548**6 * eps_OA,  # "OA",
            4.0 * 0.29548**6 * eps_OA,  # "OA",
            4.0 * 0.31365**6 * eps_N,  # "N",
            4.0 * 0.35722**6 * eps_NT,  # "NT",
            4.0 * 0.31365**6 * eps_NL,  # "NL",
            4.0 * 0.33411**6 * eps_NR,  # "NR",
            4.0 * 0.33411**6 * eps_NR,  # "NR",
            4.0 * 0.31365**6 * eps_NZ,  # "NZ",
            4.0 * 0.31365**6 * eps_NE,  # "NE",
            4.0 * 0.35812**6 * eps_C,  # "C",
            4.0 * 0.35812**6 * eps_C,  # "CR",
            4.0 * 0.35812**6 * eps_C,  # "CS",
            4.0 * 0.35812**6 * eps_CZ,  # "CZ",
            4.0 * 0.35812**6 * eps_CH,  # "CH"
            4.0 * 0.44592**6 * eps_CH1,  # "CH1"
            4.0 * 0.44592**6 * eps_CH1,  # "CH1b"
            4.0 * 0.44592**6 * eps_CH1t,  # "CH1t"
            4.0 * 0.44592**6 * eps_CAH,  # "CAH"
            4.0 * 0.40704**6 * eps_CH2,  # "CH2"
            4.0 * 0.40704**6 * eps_CH2,  # "CH2b"
            4.0 * 0.40704**6 * eps_CH2,  # "CH2t"
            4.0 * 0.40704**6 * eps_CAH2,  # "CAH2"
            4.0 * 0.37479**6 * eps_CH3,  # "CH3"
            4.0 * 0.37479**6 * eps_CH3,  # "CH3t"
            4.0 * 0.37479**6 * eps_CH3,  # "CH3b"
            4.0 * 0.39547**6 * eps_CH2r,  # "CH2r"
            4.0 * 0.33077**6 * eps_S,  # "S",
            4.0 * 0.33077**6 * eps_S,  # "S",
            4.0 * 0.33077**6 * eps_SH,  # "SH",
            4.0 * 0.37479**6 * eps_CH3p,  # "CH3p"
            4.0 * 0.33856**6 * eps_P,  # "P",
            4.0 * 0.28492**6 * eps_OE,  # "OE",
            4.0 * 0.37412**6 * eps_CR1,  # "CR1",
            4.0 * 0.00000000 * eps_H,  # "H",
            4.0 * 0.00000000 * eps_C0,  # "C0",
        ],
    }
)

# Dictionary mapping atom types from a force field to multiego representation
from_ff_to_multiego = {
    "HN": "H",
    "OC1": "O1",
    "OC2": "O2",
    "OT1": "O1",
    "OT2": "O2",
    "Ca+2": "Cal",
}


# Special local repulsion which can be asymmetric
# List of atom type combinations for LJ14 pairs
atom_type_combinations = [
    # Tuple of atom type combinations for LJ14 pairs
    ("backbone_nitrogen", "sidechain_cb", None, 5.0e-7, -1),
    ("first_backbone_nitrogen", "backbone_nitrogen", None, 4.0e-6, 1),
]

# Special non-local interactions different from basic mg combination rules
# PROTEIN
# special_non_local = [
#     {
#         "atomtypes": (["O"], ["O", "OM"]),  # charged oxygen-oxygen repulsion
#         "interaction": "rep",
#         "sigma": None,  # not needed for repulsion
#         "epsilon": mg_OO_c12_rep,
#     },
#     {
#         "atomtypes": (["OM"], ["OM"]),  # charged oxygen-oxygen repulsion
#         "interaction": "rep",
#         "sigma": None,  # not needed for repulsion
#         "epsilon": mg_OMOM_c12_rep,
#     },
#     {
#         "atomtypes": (["NL", "NZ"], ["NL"]),  # charged nitrogen-nitrogen repulsion
#         "interaction": "rep",
#         "sigma": None,  # not needed for repulsion
#         "epsilon": mg_NN_c12_rep,
#     },
#     {
#         "atomtypes": (["NZ"], ["NZ"]),  # less repulsive to allow ARG-ARG pi stacking
#         "interaction": "rep",
#         "sigma": None,  # not needed for repulsion
#         "epsilon": None,
#     },
#     {
#         "atomtypes": (["H"], ["H"]),  # hydrogen-hydrogen repulsion
#         "interaction": "rep",
#         "sigma": None,  # not needed for repulsion
#         "epsilon": mg_HH_c12_rep,
#     },
#     {
#         "atomtypes": (["O", "OM", "OA"], ["H"]),  # hydrogen bond attraction
#         "interaction": "att",
#         "sigma": mg_HO_sigma,
#         "epsilon": mg_eps_HO,
#     },
#     {
#         "atomtypes": (
#             ["NZ"],
#             ["N", "NT", "NR", "C", "CH1", "CAH", "CH2", "CH3"],
#         ),  # Repulsion of charged N with all but CH, CH2r (aromatic) and CZ, NE (for ARG-ARG interactions)
#         "interaction": "rep",
#         "sigma": None,
#         "epsilon": None,
#     },
#     {
#         "atomtypes": (
#             ["NL"],
#             ["N", "NT", "NR", "C", "NE", "CZ", "CH1", "CAH", "CH2", "CH3", "CH2r"],
#         ),  # Repulsion of charged N with all but CH (interacts less then NZ to make ARG stickier than LYS)
#         "interaction": "rep",
#         "sigma": None,
#         "epsilon": None,
#     },
#     {
#         "atomtypes": (
#             ["NL", "NZ"],
#             ["CAH2", "CH1t"],
#         ),  # Weak interaction of charged N based on hyd of CAH2  from local fingerprint Parrinello and ATDhisto contact probability
#         "interaction": "att",
#         "sigma": None,
#         "epsilon": 0.085,
#     },
#     {
#         "atomtypes": (["OM"], ["CH", "CH1", "CAH", "CH3", "CH2r", "S"]),  # repulsion of charged O with hydrophobic
#         "interaction": "rep",
#         "sigma": None,
#         "epsilon": None,
#     },
#     {
#         "atomtypes": (
#             ["OM"],
#             ["CAH2", "CH2", "CH1t"],
#         ),  # Weak interaction of OM based on hyd of CAH2 and CH2 (Not sure about CH2) from local fingerprint Parrinello and ATDhisto contact probability
#         "interaction": "att",
#         "sigma": None,
#         "epsilon": 0.085,
#     },
#     {
#         "atomtypes": (["NZ", "CZ", "NE"], ["CH"]),  # cation-pi generic
#         "interaction": "att",
#         "sigma": None,
#         "epsilon": 0.13,
#     },
#     {
#         "atomtypes": (["NL"], ["CH"]),  # cation-pi generic
#         "interaction": "att",
#         "sigma": None,
#         "epsilon": 0.10,
#     },
#     {
#         "atomtypes": (["NT", "N"], ["CH", "CH2", "CH3", "CH1", "CH2r"]),  # weak interactions of polar N
#         "interaction": "att",
#         "sigma": None,
#         "epsilon": 0.07,
#     },
#     {
#         "atomtypes": (["NR"], ["CH"]),  # weak cation-pi
#         "interaction": "att",
#         "sigma": None,
#         "epsilon": 0.085,
#     },
#     {
#         "atomtypes": (["CZ", "C", "NE", "NR"], ["CH2", "CH3", "CH1", "CH2r"]),  # polar-hyd weak interactions but not CH
#         "interaction": "att",
#         "sigma": None,
#         "epsilon": 0.07,
#     },
#     {
#         "atomtypes": (["OA", "SH"], ["CH"]),  # weaker OA-CH  and SH-CH cation-pi interaction
#         "interaction": "att",
#         "sigma": None,
#         "epsilon": 0.10,
#     },
#     {
#         "atomtypes": (
#             ["OA"],
#             ["NR", "NT", "NE", "S", "O", "OA", "OM", "NZ", "NL", "CH1t"],
#         ),  # H-bond of OA with polar and charged
#         "interaction": "att",
#         "sigma": None,
#         "epsilon": mg_eps_HO,
#     },
#     {
#         "atomtypes": (["OA"], ["CH2", "CH3", "CAH2"]),  # H-bond of OA with polar and charged
#         "interaction": "att",
#         "sigma": None,
#         "epsilon": 0.085,
#     },
#     {
#         "atomtypes": (["CH1t"], ["CH2", "CH3", "CAH2", "CH1", "CH"]),  # H-bond of OA with polar and charged
#         "interaction": "att",
#         "sigma": None,
#         "epsilon": 0.085,
#     },
#     {
#         "atomtypes": (["OM"], ["NL", "NZ", "NE"]),  # salt bridges
#         "interaction": "att",
#         "sigma": None,
#         "epsilon": 0.15,
#     },
# ]

# from .atdhist_matrix import special_nonlocal as special_non_local 
from .interaction_matrix import InteractionMatrix

_this_dir = os.path.dirname(os.path.abspath(__file__))
_csv_path = os.path.join(_this_dir, "Minimum_CUTOFF_Manual_modif.csv")
# _csv_path = os.path.join(_this_dir, "Merged_c12_sigma.csv")

# Fallback: older layout had the CSV in src/multiego relative to project root
if not os.path.exists(_csv_path):
    _csv_path = os.path.join(_this_dir, "..", "src", "multiego", "Minimum_CUTOFF_Manual_modif.csv")
try:
    _c12_df = pd.read_csv(_csv_path, sep=r'\s+')

except Exception:
    # If file not found or parsing fails, expose an empty list so other code
    # can import the module without crashing.
    raise RuntimeError(
        f"Failed to load Minimum_CUTOFF_Manual_modif.csv from {_csv_path}. "
        "Please ensure the file exists and is formatted correctly."
    )

# Energies of atomtype interaction matrix
SCALE = 1
EMAX = 0.20 * SCALE
EMAX_SC_BKBN = 0.84 * SCALE
EMAX_BKBN = 0.125 * SCALE
# Threshold probability for contact matrix, they define the energy scaling and rep vs attraction atomtype itneraction
P_TH = 0.54/2
P_TH_SC_BKBN = 0.018
P_TH_BKBN = 0.4/2
# OM atomtype scaling factor. Probability is reduced by a factor to account for the protonation simmetry-breaking that can be found in protein cores 
OM_SCALEDOWN = 1

SHOW = False

PKL = "atdhisto.pkl"
# PKL = "atdhisto_nosimm.pkl"

#PKL_SB     = "sb_atdhisto_3res.pkl"
PKL_SB = "atdhisto.pkl"
# R2_CORR_SB_= "scbk_correction_3res.csv" # Correction for sc-bkbn interactions # TODO merge the r2 in pkl file or viceversa
# PKL_SB = None#"atdhisto_sb.pkl" 
# ---------------------------------------------------------------------------------------------------------------------
# From mg-matrix-rules (C. Camilloni, 11 Dec 2026), openmm2 subset: the quantile normalisation of the matrix energies
# and the side-chain H-bond pairs (as Lennard-Jones pairs). Not taken: the backbone H-bond pairs (H-O 3.45, N-O 1.725,
# C-H 1.725; openmm2 has --hbond, and without it keeps the probability-derived backbone pairs), the Gly CA rules,
# ATT_SIGMA "rrep" and EMAX_HB.
#
# Q_NORM: per-class normalisation of the probability -> epsilon map (InteractionMatrix q_norm). 0.95: the 95 % quantile
# of log(p/P_TH) over the written attractive pairs of a class (PAIR_EPS pairs and H with non-acceptors excluded) maps to
# EMAX and the top 5 % saturate there. With the old rule one sc-sc pair, SH-SH, set the scale; with 0.95 the attractive
# sc-sc sum rises x1.25 (30.8 -> 38.4 kJ/mol over the 321 sc-sc pairs; mg-matrix-rules: x1.24).
Q_NORM = 0.95
# EMAX_SC_BKBN / EMAX_BKBN re-fitted for Q_NORM so that the written sc-bkbn and bkbn-bkbn energies stay as they were with
# the old rule (least squares over the written pairs that are not side-chain H-bond pairs): 0.16 -> 0.143 and
# 0.17 -> 0.153 (max deviation 0.006 sc-bkbn; bkbn-bkbn 0.017, all of it H-O, which with the old rule was the class
# maximum and got EMAX_BKBN; with --hbond H-O and N-O are replaced by the directional term anyway), as mg-matrix-rules did
# for its own classes (0.096 -> 0.084, 0.17 -> 0.125).
EMAX_SC_BKBN = 0.143 * SCALE
EMAX_BKBN = 0.153 * SCALE
#
# Side-chain H-bonds, Lennard-Jones pairs with their own epsilon and minimum (PAIR_EPS / PAIR_RMIN of InteractionMatrix).
# They involve at least one side-chain atom, so --hbond (backbone N-H...O=C only, by backbone role) leaves them alone.
# Values of mg-matrix-rules 20be39b0 (step-3 reduced set; the starting values 1.7 / 0.85 made IDPs too compact).
# - backbone H and N with side-chain acceptors; minima from the modes of the matrix contact distributions
SC_HB_ACCEPTORS_H = ("OA", "OS", "OM", "OAr")
SC_HB_ACCEPTORS_N = ("OA", "OS", "OM")  # N-OAr: no H-bond peak
EPS_SC_HB_H, RMIN_SC_HB_H = 0.5, 0.192
EPS_SC_HB_N, RMIN_SC_HB_N = 0.25, 0.290
# - heavy-atom side-chain donors with backbone O, and side chain-side chain donor-acceptor pairs, kept only where the
#   matrix contact-distance KDE has an H-bond peak (mode <= 0.30 nm, >= 45 % of the density below 0.32 nm); r_min = mode
SC_HB_BBO = {("O", "OA"): 0.272, ("O", "OAr"): 0.264, ("O", "NT"): 0.292, ("O", "NL"): 0.282, ("O", "NZ"): 0.287,
             ("O", "NRd"): 0.287}
SC_HB_SCSC = {("OA", "OA"): 0.272, ("OA", "OAr"): 0.269, ("OA", "OS"): 0.269, ("OA", "OM"): 0.262, ("OA", "NR"): 0.274,
              ("OAr", "OAr"): 0.267, ("OAr", "OS"): 0.262, ("OAr", "OM"): 0.257, ("OAr", "NR"): 0.267,
              ("NT", "OA"): 0.294, ("NT", "OS"): 0.292, ("NT", "OM"): 0.289,
              ("NL", "OA"): 0.284, ("NL", "OS"): 0.282, ("NL", "OM"): 0.277,
              ("NZ", "OA"): 0.292, ("NZ", "OS"): 0.287, ("NZ", "OM"): 0.284, ("NE", "OM"): 0.282,
              ("NRd", "OA"): 0.289, ("NRd", "OAr"): 0.294, ("NRd", "OS"): 0.284, ("NRd", "OM"): 0.284, ("NR", "OM"): 0.272}
EPS_SC_HB_BBO = 0.25
EPS_SC_HB_SCSC = 0.25
PAIR_EPS = {}
PAIR_RMIN = {}
PAIR_EPS.update({("H", t): EPS_SC_HB_H for t in SC_HB_ACCEPTORS_H})
PAIR_EPS.update({("N", t): EPS_SC_HB_N for t in SC_HB_ACCEPTORS_N})
PAIR_RMIN.update({("H", t): RMIN_SC_HB_H for t in SC_HB_ACCEPTORS_H})
PAIR_RMIN.update({("N", t): RMIN_SC_HB_N for t in SC_HB_ACCEPTORS_N})
PAIR_EPS.update({p: EPS_SC_HB_BBO for p in SC_HB_BBO})
PAIR_EPS.update({p: EPS_SC_HB_SCSC for p in SC_HB_SCSC})
PAIR_RMIN.update(SC_HB_BBO)
PAIR_RMIN.update(SC_HB_SCSC)

matrix = InteractionMatrix(pkl_file=PKL, emax = EMAX, c12_rep_df = _c12_df, pth=P_TH, pth_bkbn=P_TH_BKBN, show=SHOW, emax_bkbn=EMAX_BKBN, pth_sc_bkbn=P_TH_SC_BKBN, emax_sc_bkbn=EMAX_SC_BKBN, om_scaledown=OM_SCALEDOWN, pkl_file2=PKL_SB, pair_rmin=PAIR_RMIN, pair_eps=PAIR_EPS, q_norm=Q_NORM)#, r2_corr_sb=R2_CORR_SB_)
special_non_local = matrix.special_nonlocal_dict

# Verify that every attractive special interaction carries an epsilon at least
# as large as the global minimum.  A violation here means the entry was
# mis-typed and would silently produce interactions weaker than the threshold
# used elsewhere in the pipeline.
assert all(
    entry["epsilon"] >= config.epsilon_min
    for entry in special_non_local
    if entry["interaction"] == "att" and entry["epsilon"] is not None
), (
    "special_non_local contains an attractive interaction with epsilon below "
    f"epsilon_min ({config.epsilon_min} kJ/mol): "
    + str(
        [
            entry
            for entry in special_non_local
            if entry["interaction"] == "att" and entry["epsilon"] is not None and entry["epsilon"] < config.epsilon_min
        ]
    )
)

# Verify that the mg self-pair epsilon for every atom type with mg_c6 > 0 is
# at least epsilon_min.  Self-pair epsilon = mg_c6² / (4 · mg_c12).
# Cross-pair epsilons are geometric means and are automatically bounded if all
# individual atoms satisfy this constraint.
_atp_with_c6 = gromos_atp[gromos_atp["mg_c6"] > 0].copy()
_atp_with_c6["_mg_epsilon_self"] = _atp_with_c6["mg_c6"] ** 2 / (4.0 * _atp_with_c6["mg_c12"])
_violating = _atp_with_c6[_atp_with_c6["_mg_epsilon_self"] < config.epsilon_min]
assert (
    _violating.empty
), "gromos_atp contains atom type(s) whose mg self-pair epsilon is below " f"epsilon_min ({config.epsilon_min} kJ/mol):\n" + _violating[
    ["name", "_mg_epsilon_self"]
].to_string(
    index=False
)
del _atp_with_c6, _violating

# The following lines are the special repulsive rule to be applied
# in pairs.py to apply the nth-bond rule, that is that within n-bonds
# all interactions in the molten globule are repulsive, and can have
# special values

# Atom types allowed to pair with H in nth-bond repulsions.
# H-X pairs where X is NOT in this set are skipped entirely.
# H_ALLOWED_PARTNERS = H_interactions#{"H", "O", "OM", "OA", "OS"}

# Data-driven c12 overrides for nth-bond repulsive pairs (egos == "mg").
# Each entry: (types_ai, types_aj, c12_value)
# Rules are applied symmetrically: (A, B) also matches (B, A).
# Order matters — later entries override earlier ones for the same pair.

# temporary override of the above hard-coded values with a data-driven approach
# TODO make a rc_12 not merged with 4-5 bond df
# this must then be used as a substitute of rc_12

# Load data-driven c12 overrides for nth-bond repulsive pairs from the
# Minimum_CUTOFF_Manual_modif.csv file located next to this module. This makes
# NTHBOND_C12_OVERRIDES available automatically when the module is imported
# import pandas as pd

NTHBOND_C12_OVERRIDES = [
    ({str(row["atp1"]).strip()}, {str(row["atp2"]).strip()}, float(row["c12"])) for _, row in _c12_df.iterrows()
]

NTHBOND_C12_OVERRIDES_4_5 = NTHBOND_C12_OVERRIDES.copy()  # Use the same overrides for 4-5 pairs for now
# Later should become this and use the 4-5 c12 when is much smaller than the >6 bond c12
# NTHBOND_C12_OVERRIDES_1_5 = [
#     ({str(row["atp1"]).strip()}, {str(row["atp2"]).strip()}, float(row["c12.2"])) if float(row["c12.2"])*5 < float(row["c12.1"]) else 
#      ({str(row["atp1"]).strip()}, {str(row["atp2"]).strip()}, float(row["c12.1"])) for _, row in _c12_df.iterrows()
# ]

# NTHBOND_C12_OVERRIDES = [
#     ({"O", "OM"}, {"O", "OM"}, mg_OO_c12_rep),
#     ({"OM"}, {"OM"}, mg_OMOM_c12_rep),
#     ({"H"}, {"H"}, mg_HH_c12_rep),
#     ({"NL"}, {"NL", "NZ"}, mg_NN_c12_rep),
#     ({"O"}, {"N"}, mg_ON_c12_rep),
# ]

# List of amino acids and nucleic acids
aminoacids_list = [
    "VAL",
    "ILE",
    "LEU",
    "GLU",
    "GLN",
    "ASP",
    "ASN",
    "HIS",
    "TRP",
    "PHE",
    "TYR",
    "ARG",
    "LYS",
    "SER",
    "THR",
    "MET",
    "ALA",
    "GLY",
    "PRO",
    "CYS",
    "ACE",
    "NME",
]
# TODO to check
nucleic_acid_list = ["A", "C", "G", "T"]
