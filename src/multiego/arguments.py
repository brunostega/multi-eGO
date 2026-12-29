import os
import yaml
import argparse
from . import fileio as io
from .model_config import config

# Arguments shared between the single-reference CLI mode and the config-file (global) mode.
# Add any new global argument here only — args_dict and args_dict_global are derived from this.
_args_dict_shared = {
    "--system": {
        "type": str,
        "help": "Name of the system corresponding to system input folder.",
    },
    "--egos": {
        "type": str,
        "choices": ["mg", "production"],
        "help": "mg: creates a force-field for molten globule simulations. "
        "production: creates a force-field combining reference simulations and training simulations.",
    },
    "--force_split": {
        "default": False,
        "action": "store_true",
        "help": "Split inter and intra-molecular interactions in the ffnonbonded and topology files.",
    },
    "--custom_dict": {
        "type": str,
        "help": "Custom dictionary for special molecules",
    },
    "--custom_c12": {
        "type": str,
        "help": "Custom dictionary of c12 for special molecules",
    },
    "--no_header": {
        "default": False,
        "action": "store_true",
        "help": "Removes headers from the output files when set",
    },
    "--symmetry": {
        "default": [],
        "type": list,
        "help": "Symmetry list for the system",
    },
    "--symmetry_file": {
        "default": "",
        "type": str,
        "help": "Symmetry file for the system",
    },
    "--explicit_name": {
        "default": "",
        "type": str,
        "help": "Explicit name for the output directory stored in outputs/system",
    },
    "--config": {
        "default": "",
        "type": str,
        "help": "Configuration file for the system",
    },
    "--scale": {
        "type": str,
        "default": "epsilon0",
        "choices": ["epsilon0", "epsilon0_minus_min", "temperature"],
        "help": "Energy scale E of the reweighting: the energy added on top of the prior is "
        "E * ln(p_MD / P) / |ln p_floor|, so the largest addition is E. 'epsilon0' (default): E = epsilon. "
        "'epsilon0_minus_min': the previous rule, E = epsilon - epsilon_min. 'temperature': E = kB T / n_eff "
        "per contact, with T the temperature (K) of the training (per reference, key temperature) and n_eff "
        "the mean number of atom contacts formed when the residue pair is in contact; epsilon is then not "
        "needed. epsilon_min remains the smallest attractive epsilon in all.",
    },
    "--train_cap": {
        "default": False,
        "action": "store_true",
        "help": "Cap a learned attractive epsilon at the training-only energy "
        "epsilon_min + E + s * ln(p_MD) (E the energy scale, s = E / |ln p_floor|), unless the prior is "
        "already above it. Off by default.",
    },
    "--logit": {
        "default": False,
        "action": "store_true",
        "help": "Use the change of contact log-odds instead of the log ratio: "
        "logit(p_MD*) - logit(p_RC*), with p* = max(p, t) * (1 - t), t = t_MD (training probability threshold) "
        "for the training and t_RC (reference probability threshold, see p_rc_th) for the reference, normalised by "
        "|logit(t_RC)|. Off by default.",
    },
    "--p_rc_th": {
        "default": False,
        "action": "store_true",
        "help": "Give the reference its own probability threshold t_RC, defined as md_threshold but from the "
        "cumulative distribution of the reference probabilities (capped at p_floor_max; md_threshold if they are "
        "all 0). t_RC floors the reference probability and sets the normalisation (|ln t_RC|, or |logit(t_RC)| "
        "with logit). Off by default: t_RC = t_MD, the training threshold.",
    },
    "--distance_mode": {
        "default": "softmin",
        "type": str,
        "choices": ["softmin", "pmf", "pmf_window"],
        "help": "Training distance used for the sigma of attractive pairs. softmin (default): make_mat's distance, "
        "an exponential soft-minimum of the in-contact distances (close to their 5th percentile). pmf: the minimum "
        "of the in-contact potential of mean force (maximum of the smoothed p(r)/r^2), make_mat column "
        "distance_pmf. pmf_window: the same, searched within [softmin, softmin + 0.03 nm] so a population further "
        "out does not take it, column distance_pmf_window. The pmf modes need matrices written by make_mat from "
        "this version; walls keep the soft-min reference distance.",
    },
    "--hbond_learn": {
        "type": str,
        "default": "learn",
        "choices": ["learn", "fixed"],
        "help": "Distance of the backbone H-bond triplet pairs (H-O, N-O, C-H) when learned as attractive. 'learn' "
        "(default): sigma from the training distance, as for every pair. 'fixed': sigma of the prior (or of the "
        "mg prior if the reference prior is not attractive), so the H-bond geometry does not change; epsilon is "
        "learned as usual.",
    },
    "--n_eff_floor": {
        "default": "none",
        "type": str,
        "choices": ["none", "bond"],
        "help": "Floor of n_eff (scale temperature only). none (default): n_eff floored at 1, as before. bond: for "
        "each enriched residue contact, the main atom contact (a, b) (largest training probability) defines the "
        "patch N(a) x N(b), N(x) = x and the heavy atoms bonded to it; if n_eff is below the patch size "
        "(O-O 4, N-CA 12, CA-CA 16), n_eff is set to the patch size and the patch pairs below md_threshold are "
        "learned with the main contact's change (energy only, sigma of the prior), so the residue contact "
        "keeps its total energy but spreads it over the atoms that are close whenever (a, b) is.",
    },
    "--n_eff_weight": {
        "default": "none",
        "type": str,
        "choices": ["none", "energy"],
        "help": "How the correction of a residue contact is shared among its atom pairs (scale temperature only). "
        "none (default): equally, E = kB T / n_eff. energy: in proportion to the energy each pair carries in the "
        "prior, w_k = max(epsilon_prior, 0) + epsilon_min, i.e. a per-pair n_eff_k = sum_l w_l q_l / w_k "
        "(q = p / max p in the residue pair, floored at 1), so the pairs that hold a contact's energy (e.g. the "
        "backbone H-bond triplet H-O, N-O, C-H) take most of its correction. With n_eff_floor bond the floor "
        "scales the residue pair's total and keeps the shares.",
    },
    "--sigma_rule": {
        "default": "absolute",
        "type": str,
        "choices": ["absolute", "gated", "damped", "resolved"],
        "help": "Sigma of learned attractive pairs. absolute (default): sigma = sigma_train = d_train / 2^(1/6). "
        "gated: if the reference probability is above its threshold t_RC and the prior is attractive, the prior "
        "sigma is pulled towards sigma_train by the fraction of the probability change, "
        "sigma = sigma_prior + a * (sigma_train - sigma_prior), a = min(1, |change| / N), with change and N the "
        "probability change and normalisation of the energy step (log-odds and |logit(t_RC)| with logit, else log "
        "ratio and |ln t_RC|); otherwise sigma_train. Equal probabilities keep the prior sigma, and sigma always "
        "stays between the prior and the training value. damped: sigma = clip(sigma_prior + lambda (sigma_train - "
        "sigma_ref); sigma_train +- max(W, |sigma_prior - sigma_train|)), lambda = (1 - t_MD/p_MD)(1 - t_RC/p_RC), sigma_ref from the reference distance "
        "in the same distance_mode, W = |mean b| + sd b of the reference's estimator bias b = sigma_ref - sigma_prior "
        "in the pair's class (pair type x prior-epsilon bin); applied to pairs whose prior epsilon is at least one "
        "share of a residue contact (E, e.g. kB T / n_eff), the others keep the prior sigma; with the reference below "
        "t_RC or no attractive prior, sigma_train. Training equal to reference returns the prior sigma, and the "
        "fixed point under iteration is d_ref = d_train. resolved: sigma = sigma_train where the training and "
        "reference distances (same distance_mode) differ by more than c times the pooled spread of the in-contact "
        "distance, |d_train - d_ref| > c sqrt((s_train^2 + s_ref^2)/2), s = d_pmf - d_softmin of each matrix "
        "(floored at 0.01 nm); otherwise sigma_prior; c from --sigma_resolve_c. Pairs without a reference distance "
        "(reference below t_RC) or without an attractive prior take sigma_train. Training equal to reference returns "
        "the prior sigma. Needs matrices with the distance_pmf column. Pairs below md_threshold keep the prior as before.",
    },
    "--sigma_resolve_c": {
        "default": 1.0,
        "type": float,
        "help": "sigma_rule resolved: a pair learns the training sigma when |d_train - d_ref| exceeds this many pooled "
        "spreads of its in-contact distance (default 1: the two peaks are separated by more than their width, about "
        "62 percent overlap for two equal Gaussian peaks; 0.5 about 80 percent, 2 about 32 percent).",
    },
    "--learn_local_pairs": {
        "default": "all",
        "type": str,
        "choices": ["all", "no_phipsi", "none", "torsion"],
        "help": "Which local intramolecular pairs are learned. all (default): every local pair is learned "
        "(current behaviour); no_phipsi: not the local pairs (4-5 bonds apart, written in [ pairs ]) whose distance "
        "depends on a backbone phi/psi torsion (the backbone Ramachandran distribution is left to the dihedrals / "
        "CMAPs); none: no local pair (4-5 bonds) is learned. torsion: pairs at any bond distance are classified by "
        "the torsions that set their distance (bonded.torsion_pair_classes): rigid (no free torsion) and A (the "
        "torsions of one residue, both atoms within that residue +- 1: a single-residue CMAP / side-chain term) are "
        "not learned; B (the torsions of 2 to local_torsion_span = 3 consecutive residues: turns, helix "
        "nucleation, side chain - neighbour backbone) are learned with the energy only (sigma of the prior) and "
        "one correction shared over the pairs of the same torsion window; C (everything else) is learned as "
        "usual. Pairs that are not learned keep the mg prior.",
    },
    "--band_promotion": {
        "default": False,
        "action": "store_true",
        "help": "Promote learned contacts with 0 < epsilon <= epsilon_min to epsilon_min instead of leaving them "
        "at the prior (or the bare wall): those above a threshold eps_t are promoted, with eps_t chosen so that "
        "the p_MD-weighted attraction of the whole band is kept. Off by default.",
    },
    "--no_coil_cmap": {
        "default": False,
        "action": "store_true",
        "help": "Do not assign the coil CMAP backbone term: keep the backbone dihedrals of the input topology as they "
        "are (for topologies made with a force field that still defines backbone phi/psi dihedrals).",
    },
    "--outputs_dir": {
        "default": None,
        "type": str,
        "help": "Directory under which the system output folder will be created. "
        "Defaults to <root>/outputs when not specified.",
    },
}

# Single-reference CLI mode: extends the shared base with the per-reference arguments
# that can be provided directly on the command line.
args_dict = {
    **_args_dict_shared,
    "--inputs_dir": {
        "default": None,
        "type": str,
        "help": "Directory containing the system input folders. "
        "Defaults to <root>/inputs when not specified. "
        "Not available in YAML config files.",
    },
    "--reference": {
        "type": lambda x: x.split(","),
        "default": [],
        "help": "The folder including all the reference information needed to setup multi-eGO, "
        "corresponding to the subfolder to process.",
    },
    "--train": {
        "type": lambda x: x.split(","),
        "default": [],
        "help": "A list of the training simulations to be included in multi-eGO, "
        "corresponding to the subfolders to process and where the contacts are learned.",
    },
    "--epsilon": {
        "type": float,
        "help": "Maximum interaction energy per contact (scales epsilon0 and epsilon0_minus_min).",
    },
    "--temperature": {
        "type": float,
        "help": "Temperature (K) of the training simulation (scale temperature).",
    },
}

# Config-file (global) mode: the shared base only.
# Per-reference arguments (--reference, --train, --epsilon) are supplied inside
# each entry of args_dict_single_reference instead.
args_dict_global = _args_dict_shared

# Arguments needed in each reference group to define reference, trainings,
# specify the matrix, and other per-reference variables.
args_dict_single_reference = {
    "--reference": {
        "type": str,
        "default": "",
        "help": "The folder including all the reference information needed to setup multi-eGO, "
        "corresponding to the subfolder to process.",
        "required": True,
    },
    "--train": {
        "type": lambda x: x.split(","),
        "default": [],
        "help": "A list of the training simulations to be included in multi-eGO, "
        "corresponding to the subfolders to process and where the contacts are learned.",
        "required": True,
    },
    "--matrix": {
        "type": str,
        "help": "Matrix name",
        "required": True,
    },
    "--epsilon": {
        "type": float,
        "help": "Maximum interaction energy per contact (scales epsilon0 and epsilon0_minus_min).",
        "required": False,
    },
    "--temperature": {
        "type": float,
        "help": "Temperature (K) of the training simulation (scale temperature).",
        "required": False,
    },
}


def build_parser():
    """
    Constructs and returns the argument parser for multi-eGO, registering
    all arguments from args_dict.

    Returns
    -------
    argparse.ArgumentParser
    """
    parser = argparse.ArgumentParser(
        prog="multiego.py",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="""\
Generates a multi-eGO model based on one or more training simulations
and their corresponding reference simulations. In most cases one single
parameter is required, --epsilon, that sets the maximum interaction energy
for a contact pair (or, with --scale temperature, --temperature, the
temperature in K of the training simulation).
""",
        epilog="""\
  example usage:

  1) generate a molten-globule prior model (reference data for intramolecular interactions)
     > python multiego.py --system GB1 --egos mg

  2) generate a production force-field using the reference data in the reference folder and
     the training data in the md_monomer folder; interaction energy is set to 0.3 kJ/mol
     > python multiego.py --system GB1 --egos production --train md_monomer --epsilon 0.3
""",
    )

    for arg, arg_spec in args_dict.items():
        # boolean flags must not carry a 'type' key when action is store_true/store_false
        spec = arg_spec.copy()
        if spec.get("action") in ("store_true", "store_false"):
            spec.pop("type", None)
        parser.add_argument(arg, **spec)

    return parser


def read_arguments(args, args_dict, args_dict_global, args_dict_single_reference):
    """
    Resolve final argument values from either a YAML config file or the
    command line, and normalise them into the ``input_refs`` list format
    expected by the rest of the pipeline.

    If ``args.config`` is set the YAML file takes precedence for any argument
    that was not explicitly overridden on the command line; otherwise the
    command-line values are converted into the same ``input_refs`` structure.

    Parameters
    ----------
    args : argparse.Namespace
        Arguments as returned by ``build_parser().parse_args()``.
    args_dict : dict
        Full argument specification (single-reference CLI mode).
    args_dict_global : dict
        Argument specification for global (config-file) mode.
    args_dict_single_reference : dict
        Argument specification for per-reference blocks.

    Returns
    -------
    argparse.Namespace
        Resolved arguments with ``input_refs`` populated.
    """

    if args.config:

        config_yaml = read_config(args.config, args_dict)
        # check if yaml file is empty
        if not config_yaml:
            print("WARNING: Configuration file was parsed, but the dictionary is empty")
        else:
            args = combine_configurations(config_yaml, args, args_dict_global)
            # input_refs is a YAML-only block not handled by combine_configurations,
            # so we extract it directly from the raw YAML before passing to read_new_input
            args.input_refs = next(
                (e["input_refs"] for e in config_yaml if isinstance(e, dict) and "input_refs" in e),
                [],
            )
            args = read_new_input(args, args_dict_single_reference)

    # if config does not exist convert command line to input_ref dictionary format
    else:
        args.input_refs = []

        if args.egos == "production" and not args.reference:
            args.reference = ["reference"]

        args = convert_command_line_to_new_input(args, args_dict_single_reference)

    return args


def validate_args(args):
    """
    Validates parsed and fully resolved arguments. Should be called after read_arguments.

    Parameters
    ----------
    args : argparse.Namespace
        Arguments as returned by read_arguments.

    Raises
    ------
    ValueError
        On any invalid or missing argument.
    """
    if not args.system:
        raise ValueError("No system name found! Please provide a system name.")
    if not args.egos:
        raise ValueError("No egos mode found! Please provide an egos mode.")

    for ref in args.input_refs:
        scale = getattr(args, "scale", "epsilon0")
        # energy scale: epsilon for epsilon0 / epsilon0_minus_min, the training temperature for temperature
        scale_key = "temperature" if scale == "temperature" else "epsilon"
        required_keys = {"matrix", "train", "reference", scale_key}
        missing_keys = required_keys - set(ref)
        if missing_keys:
            raise ValueError(f"Missing required keys in {ref}:\n{missing_keys}")

        empty_required_keys = [key for key in required_keys if ref[key] is None or ref[key] == "" or ref[key] == []]
        if empty_required_keys:
            if "train" in empty_required_keys:
                raise ValueError("No training simulations found! Please provide a list of training simulations.")
            if "epsilon" in empty_required_keys:
                raise ValueError("No epsilon value found! Please provide an epsilon value.")
            if "temperature" in empty_required_keys:
                raise ValueError(
                    "No temperature value found! With scale temperature please provide the temperature (K) "
                    "of the training simulation."
                )
            raise ValueError(f"Empty values for required keys in {ref}.\nMissing {empty_required_keys}")

        if scale == "temperature":
            if ref["temperature"] <= 0:
                raise ValueError(f"--temperature ({ref['temperature']}) must be positive (K)")
        else:
            if scale == "epsilon0_minus_min" and ref["epsilon"] < config.epsilon_min:
                raise ValueError(
                    f"--epsilon ({ref['epsilon']}) must be greater-equal than epsilon_min ({config.epsilon_min}) "
                    "with scale epsilon0_minus_min"
                )
            if ref["epsilon"] <= 0:
                raise ValueError(f"--epsilon ({ref['epsilon']}) must be positive")

    scale = getattr(args, "scale", "epsilon0")
    if scale not in args_dict["--scale"]["choices"]:
        raise ValueError(f"--scale ({scale}) must be one of {args_dict['--scale']['choices']}")
    learn_local = getattr(args, "learn_local_pairs", "all")
    if learn_local not in args_dict["--learn_local_pairs"]["choices"]:
        raise ValueError(
            f"--learn_local_pairs ({learn_local}) must be one of {args_dict['--learn_local_pairs']['choices']}"
        )
    n_eff_weight = getattr(args, "n_eff_weight", "none")
    if n_eff_weight not in args_dict["--n_eff_weight"]["choices"]:
        raise ValueError(f"--n_eff_weight ({n_eff_weight}) must be one of {args_dict['--n_eff_weight']['choices']}")
    sigma_rule = getattr(args, "sigma_rule", "absolute")
    if sigma_rule not in args_dict["--sigma_rule"]["choices"]:
        raise ValueError(f"--sigma_rule ({sigma_rule}) must be one of {args_dict['--sigma_rule']['choices']}")
    if float(getattr(args, "sigma_resolve_c", 1.0)) <= 0:
        raise ValueError("--sigma_resolve_c must be positive")
    n_eff_floor = getattr(args, "n_eff_floor", "none")
    if n_eff_floor not in args_dict["--n_eff_floor"]["choices"]:
        raise ValueError(f"--n_eff_floor ({n_eff_floor}) must be one of {args_dict['--n_eff_floor']['choices']}")
    distance_mode = getattr(args, "distance_mode", "softmin")
    if distance_mode not in args_dict["--distance_mode"]["choices"]:
        raise ValueError(f"--distance_mode ({distance_mode}) must be one of {args_dict['--distance_mode']['choices']}")
    hbond_learn = getattr(args, "hbond_learn", "learn")
    if hbond_learn not in args_dict["--hbond_learn"]["choices"]:
        raise ValueError(f"--hbond_learn ({hbond_learn}) must be one of {args_dict['--hbond_learn']['choices']}")

    if args.symmetry_file and args.symmetry:
        raise ValueError("Both symmetry file and symmetry list provided. Please provide only one.")

    if args.custom_c12 is not None:
        custom_c12_dict = io.read_custom_c12_parameters(args.custom_c12)
        if custom_c12_dict is None or custom_c12_dict.empty:
            raise ValueError("Custom c12 parameter file was parsed, but the dictionary is empty")


def read_config(file, args_dict):
    """
    Reads a YAML file and returns its content as a dictionary.

    Parameters
    ----------
    file : str
        The path to the YAML file

    Returns
    -------
    list
        The parsed YAML content as a list of entries (scalars or single-key
        dicts), ready to be consumed by ``combine_configurations`` and
        ``read_new_input``.
    """
    with open(file, "r") as f:
        yml = yaml.safe_load(f)
    # check if the keys in the yaml file are valid
    # input_refs is a YAML-only key assembled by read_new_input, not an argparse argument
    yaml_only_keys = {"input_refs"}
    for element in yml:
        if not isinstance(element, dict):
            key = element
        else:
            key = list(element.keys())[0]
        if key in yaml_only_keys:
            continue
        if f"--{key}" not in args_dict:
            raise ValueError(f"ERROR: {key} in {file} is not a valid argument.")
    return yml


def read_new_input(args, args_dict_single_input):
    """
    Validate and normalise the ``input_refs`` list parsed from a YAML config.

    Each entry in ``args.input_refs`` is checked for unexpected keys and then
    merged with per-reference defaults from ``args_dict_single_input``.  Type
    coercion is applied to every value using the type callable from the spec.

    Parameters
    ----------
    args : argparse.Namespace
        Arguments with ``args.input_refs`` populated from the YAML file.
        ``args.egos`` must be ``"production"``.
    args_dict_single_input : dict
        Per-reference argument specification (keys, types, and defaults).

    Returns
    -------
    argparse.Namespace
        The same ``args`` object with ``input_refs`` replaced by the
        validated and type-coerced list of per-reference dicts.
    """

    if args.egos != "production":
        raise ValueError("You should use 'input_refs' only with egos 'production'")

    # Check for invalid keys in input_dict
    input_refs = []
    valid_keys = {key.lstrip("--") for key in args_dict_single_input.keys()}
    for ref in args.input_refs:

        input_keys = set(ref.keys())

        # Raise an error if there are any unexpected keys
        unexpected_keys = input_keys - valid_keys
        if unexpected_keys:
            raise ValueError(f"Unexpected keys in {ref}: \n{unexpected_keys}")

        # Combine dictionaries with defaults
        combined_dict = {}
        for key, metadata in args_dict_single_input.items():
            stripped_key = key.lstrip("--")
            value = ref.get(stripped_key, metadata.get("default"))

            expected_type = metadata["type"]
            try:
                if value is not None:
                    value = expected_type(value)
                    ref[stripped_key] = value
            except (ValueError, TypeError):
                raise ValueError(
                    f"Invalid type for key '{stripped_key}'. Expected {expected_type}, got {type(value).__name__}."
                )

            combined_dict[stripped_key] = ref.get(stripped_key, metadata.get("default"))

        input_refs.append(combined_dict)

    args.input_refs = input_refs

    return args


def convert_command_line_to_new_input(args, args_dict_single_input):
    """
    Convert flat command-line arguments into the ``input_refs`` list format.

    Iterates over every reference folder in ``args.reference`` and every
    matrix file found inside it, building one per-reference dict per matrix.
    The result is stored in ``args.input_refs`` so the rest of the pipeline
    can treat CLI-mode and config-file-mode identically.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed command-line arguments.  Must have ``system``, ``reference``,
        ``train``, ``epsilon``, and ``root_dir`` set.
    args_dict_single_input : dict
        Per-reference argument specification used to copy any additional
        per-reference keys from ``args`` into each entry.

    Returns
    -------
    argparse.Namespace
        The same ``args`` object with ``input_refs`` populated.
    """
    dict_input_ref = []
    appo = 0
    for reference in args.reference:

        matrices_intra = [m for m in os.listdir(f"{args.inputs_dir}/{args.system}/{reference}") if "intramat" in m]
        matrices_inter = [m for m in os.listdir(f"{args.inputs_dir}/{args.system}/{reference}") if "intermat" in m]
        matrices = matrices_intra + matrices_inter
        # check that in reference folder only 1 matrix of the same pair is present
        mat_type = [m.split(".ndx")[0] for m in matrices]
        if len(set(mat_type)) != len(mat_type):
            raise ValueError("In the reference folder, only one matrix of the same pair is allowed")

        for mat in mat_type:
            dict_input_ref.append(
                {
                    "reference": reference,
                    "train": args.train,
                    "matrix": mat,
                    "epsilon": args.epsilon,
                    "temperature": getattr(args, "temperature", None),
                }
            )
            for var in vars(args):
                if var in [key.lstrip("--") for key, _ in args_dict_single_input.items()]:
                    if var not in ["reference", "train", "epsilon", "temperature"]:
                        dict_input_ref[appo].update({var: getattr(args, var)})
            appo += 1
    args.input_refs = dict_input_ref
    return args


def combine_configurations(yml, args, args_dict):
    """
    Combines the configuration from a YAML file with the command-line arguments. By overwriting
    values from the YAML configuration with the command-line arguments, the function ensures that
    the command-line arguments take precedence over the configuration file. Overwriting is done
    directly on the args namespace.

    Parameters
    ----------
    yml : dict
        The configuration from the YAML file
    args : dict
        The command-line arguments

    Returns
    -------
    dict
        The combined configuration
    """
    yaml_only_keys = {"input_refs"}
    for element in yml:
        if isinstance(element, dict):
            key, value = list(element.items())[0]
            if key in yaml_only_keys:
                continue
            value = args_dict[f"--{key}"]["type"](value)
            parse_key = f"--{key}"
            default_value = args_dict[parse_key]["default"] if "default" in args_dict[parse_key] else None

            if hasattr(args, key) and getattr(args, key) == default_value:
                setattr(args, key, value)
        else:
            if hasattr(args, element):
                setattr(args, element, True)

    return args
