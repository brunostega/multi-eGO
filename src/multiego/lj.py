from . import type_definitions
from . import mg
from . import bonded
from . import _term
from .model_config import config
from . import fileio

import numpy as np
import pandas as pd
import itertools
import time

# Boltzmann constant in kJ/(mol K), for the temperature scale of the reweighting
KB_KJ_MOL_K = 0.0083144626


def create_linearized_mask(
    set1,
    set2,
    types,
    symmetrize=False,
    inner_op=lambda x, y: x == y,
    outer_op=lambda x, y: x * y,
):
    """
    Creates a linearized boolean mask based on comparison operations between two sets.

    For each ``(type1, type2)`` pair in ``types``, ``inner_op`` is applied
    element-wise to each set and the results are combined with ``outer_op``.
    The final mask is the logical OR across all type pairs.  When
    ``symmetrize=True`` each ``(type1, type2)`` entry is automatically
    complemented by ``(type2, type1)``.

    Parameters
    ----------
    set1 : numpy.ndarray
        First 1-D array of values (e.g. atom-type labels).
    set2 : numpy.ndarray
        Second 1-D array of values, same length as ``set1``.
    types : list of tuple
        Pairs ``(type1, type2)`` used for element-wise comparisons.
    symmetrize : bool, optional
        If ``True``, automatically add the reversed pair ``(type2, type1)``
        for every entry in ``types`` (default ``False``).
    inner_op : callable, optional
        Element-wise comparison applied to each array against a type value
        (default ``lambda x, y: x == y``).
    outer_op : callable, optional
        Combines the two per-set results into a single boolean array
        (default ``lambda x, y: x * y``, i.e. logical AND).

    Returns
    -------
    numpy.ndarray
        1-D boolean mask of length ``set1.shape[0]``.
    """
    if symmetrize:
        types = list(set(types + [(t[1], t[0]) for t in types]))

    mask = np.full(set1.shape[0], False)
    for type1, type2 in types:
        mask |= outer_op(inner_op(set1, type1), inner_op(set2, type2))

    return mask


def compute_n_eff(train_dataset, group_keys=None, weights=None):
    """
    Mean number of atom contacts formed when a residue pair is in contact (nesting assumption).

    For each residue pair R (one training matrix: same source, reference, intra/inter flag and
    molecules) and each simulation X (training: ``probability``, reference: ``rc_probability``)

        p_R^X   = max_{k in R} p_k^X
        n_eff^X = sum_{k in R, learned} p_k^X / p_R^X

    where "learned" are the atom pairs that receive a correction (``learned`` and
    ``probability >= md_threshold``). The two are averaged with weights p_R^X, i.e. how often
    each simulation forms the residue contact:

        n_eff = (p_R^RC n_eff^RC + p_R^MD n_eff^MD) / (p_R^RC + p_R^MD).

    The correction of a residue contact is then shared among its atom pairs, each receiving
    kB T / n_eff (scale temperature, see set_sig_epsilon).

    With ``group_keys`` the atom pairs are grouped by these keys instead of by residue pair (still within
    one training matrix): used by learn_local_pairs torsion, where the class B pairs of one torsion window
    share one correction (see ``local_torsion_classes``).

    Parameters
    ----------
    train_dataset : pd.DataFrame
        Columns ai, aj (sbtype names ending in _<resnum>), molecule_name_ai, molecule_name_aj,
        same_chain, source, reference, probability, rc_probability, md_threshold, learned.
    group_keys : array-like, optional
        One hashable key per row replacing the residue pair.
    weights : array-like, optional
        n_eff_weight energy: one positive weight w_k per row (see ``n_eff_energy_weights``). The correction of a
        residue contact is then shared in proportion to w_k instead of equally, giving a per-pair

            n_eff_k^X = sum_{l in R, learned} w_l p_l^X / (p_R^X w_k),

        averaged over the two simulations as above. Equal weights give the unweighted n_eff.

    Returns
    -------
    np.ndarray
        n_eff per row (NaN where neither simulation forms the residue contact).
    """
    if train_dataset.empty:
        return np.array([], dtype=float)
    keys = [
        train_dataset["source"].astype(str).to_numpy(),
        train_dataset["reference"].astype(str).to_numpy(),
        train_dataset["same_chain"].fillna(False).astype(bool).to_numpy(),
        train_dataset["molecule_name_ai"].astype(str).to_numpy(),
        train_dataset["molecule_name_aj"].astype(str).to_numpy(),
    ]
    if group_keys is None:
        keys.append(train_dataset["ai"].astype(str).str.rsplit("_", n=1).str[1].astype(int).to_numpy())
        keys.append(train_dataset["aj"].astype(str).str.rsplit("_", n=1).str[1].astype(int).to_numpy())
    else:
        keys.append(pd.Series(list(group_keys), index=train_dataset.index).astype(str).to_numpy())
    group = pd.Series(pd.MultiIndex.from_arrays(keys).factorize()[0])

    p_md = train_dataset["probability"].fillna(0.0).to_numpy(dtype=float)
    p_rc = train_dataset["rc_probability"].fillna(0.0).to_numpy(dtype=float)
    learnable = train_dataset["learned"].fillna(False).astype(bool).to_numpy() & (
        p_md >= train_dataset["md_threshold"].to_numpy(dtype=float)
    )

    w = np.ones(len(group)) if weights is None else np.asarray(weights, dtype=float)

    weight, weighted_n = np.zeros(len(group)), np.zeros(len(group))
    for p in (p_rc, p_md):
        p_R = pd.Series(p).groupby(group).transform("max").to_numpy()
        s_learn = pd.Series(p * learnable * w).groupby(group).transform("sum").to_numpy()
        with np.errstate(divide="ignore", invalid="ignore"):
            n_x = np.where(p_R > 0, s_learn / (p_R * w), 0.0)
        weight += p_R
        weighted_n += p_R * n_x
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(weight > 0, weighted_n / weight, np.nan)


def n_eff_energy_weights(train_dataset):
    """
    n_eff_weight energy: weight of each atom pair in the sharing of its residue contact's correction,

        w_k = max(epsilon_prior_k, 0) + epsilon_min,

    the attractive energy the pair carries in the prior (the force field of the reference simulation) plus
    ``config.epsilon_min``, so that pairs with no or a repulsive prior stay learnable. Equal weights give the
    unweighted n_eff.
    """
    eps = train_dataset["epsilon_prior"].fillna(0.0).to_numpy(dtype=float)
    return np.maximum(eps, 0.0) + config.epsilon_min


def logit(q):
    """Log-odds ln(q / (1 - q))."""
    return np.log(q / (1.0 - q))


def logit_change(p_md, p_rc, t_md, t_rc):
    """
    Change of contact log-odds from the reference to the training, with thresholded probabilities.

        p*      = max(p, t) * (1 - t)       (t = t_md for the training, t_rc for the reference)
        change  = logit(p*_MD) - logit(p*_RC)

    The floor max(p, t) removes p = 0 (logit -> -inf), the factor (1 - t) removes p = 1 (logit -> +inf).
    For p << 1 the factor cancels and logit(p) ~ ln p, so for rare contacts the change equals the log
    ratio ln(p_MD / max(p_RC, t_rc)) (for t_md = t_rc); the (1 - p) terms only change frequent contacts.

    Parameters
    ----------
    p_md, p_rc : array-like
        Training and reference probabilities.
    t_md, t_rc : array-like
        Probability thresholds of the training and of the reference.

    Returns
    -------
    array-like
        The log-odds change, same shape as the inputs.
    """
    pm = np.maximum(p_md, t_md) * (1.0 - t_md)
    pr = np.maximum(p_rc, t_rc) * (1.0 - t_rc)
    return logit(pm) - logit(pr)


# backbone H-bond triplet: H...O, N...O and C...H (atom names; O1/O2 are the C-terminal oxygens)
HBOND_ACCEPTORS = ("O", "O1", "O2")
HBOND_TRIPLET = [("H", HBOND_ACCEPTORS), ("N", HBOND_ACCEPTORS), ("C", ("H",))]


def hbond_triplet_mask(meGO_LJ):
    """
    Rows that are backbone H-bond triplet pairs: H-O, N-O or C-H, in either order (atom names from ai / aj).

    Parameters
    ----------
    meGO_LJ : pd.DataFrame
        Columns ai, aj (sbtype names <atom name>_<molecule>_<residue>).

    Returns
    -------
    pd.Series
        Boolean mask aligned with meGO_LJ.
    """
    n_i = meGO_LJ["ai"].astype(str).str.split("_", n=1).str[0]
    n_j = meGO_LJ["aj"].astype(str).str.split("_", n=1).str[0]
    mask = pd.Series(False, index=meGO_LJ.index)
    for a, partners in HBOND_TRIPLET:
        mask |= ((n_i == a) & n_j.isin(partners)) | ((n_j == a) & n_i.isin(partners))
    return mask


BACKBONE_ATOMS = {"N", "H", "CA", "C", "O", "O1", "O2", "OXT", "OT1", "OT2"}
DAMPED_EPS_BINS = [-np.inf, 0.1, 0.3, 1.0, np.inf]
SPREAD_FLOOR = 0.01  # nm, the smoothing width of the PMF estimator


def sigma_bias_class(meGO_LJ):
    """
    Class of each pair for the estimator bias of sigma_rule damped: pair type (H-bond triplet, backbone-backbone,
    backbone-side chain, side chain-side chain) times a bin of the prior epsilon (< 0.1, 0.1-0.3, 0.3-1, > 1 kJ/mol).
    """
    n_i = meGO_LJ["ai"].astype(str).str.split("_", n=1).str[0]
    n_j = meGO_LJ["aj"].astype(str).str.split("_", n=1).str[0]
    bb_i, bb_j = n_i.isin(BACKBONE_ATOMS), n_j.isin(BACKBONE_ATOMS)
    kind = np.where(bb_i & bb_j, "bb-bb", np.where(bb_i | bb_j, "bb-sc", "sc-sc"))
    kind = pd.Series(kind, index=meGO_LJ.index).where(~hbond_triplet_mask(meGO_LJ), "hbond")
    eps_bin = pd.cut(meGO_LJ["epsilon_prior"], DAMPED_EPS_BINS, labels=False).fillna(-1).astype(int)
    return kind + ":" + eps_bin.astype(str)


def set_sig_epsilon(meGO_LJ, parameters):
    """
    Set sigma and epsilon for all LJ interactions from the training and reference probabilities.

    Prior-anchored, single-scale rule. With eps_p = max(0, epsilon_prior),

        E       = epsilon_0                                     (scale "epsilon0", default), or
        E       = epsilon_0 - epsilon_min                       (scale "epsilon0_minus_min", previous rule), or
        E       = kB T / max(n_eff, 1)                          (scale "temperature", per pair)
        s       = E / |ln t_RC|                                 (energy per e-fold)
        P       = max(rc_probability, t_RC)                     (reference probability, floored)
        eps_lin = eps_p + s * ln(probability / P)
        eps_train = epsilon_min + E + s * ln(probability)       (training-only energy; train_cap only;
                                                                 = epsilon_0 + s * ln(probability) for epsilon0_minus_min)

    The largest energy added on top of the prior is E (probability = 1, P = p_floor). epsilon_min is the
    smallest attractive epsilon and the threshold of the repulsive cases, not part of the scale (default).

    Thresholds: t_MD = p_floor (training) and t_RC = p_floor_rc (reference). t_RC = t_MD unless p_rc_th,
    in which case t_RC comes from the cumulative distribution of the reference probabilities.

    Logit rule (logit only): the log ratio is replaced by the change of log-odds and the normalisation by
    the reference threshold,

        change  = logit(p*_MD) - logit(p*_RC),   p* = max(p, t) * (1 - t)   (``logit_change``;
                                                 t = t_MD for the training, t_RC for the reference)
        s       = E / |logit(t_RC)|
        eps_lin = eps_p + s * change

    For rare contacts this equals the log-ratio rule; frequent contacts get the (1 - p) terms. A contact
    going from p_RC = 0.5 to p_MD = 1 gains about E, one going from never to always about 2E. The repulsive
    case 3 uses dE = -s * change; train_cap and band_promotion act on this eps_lin.

    Temperature scale: T is the training temperature (K) and n_eff (``compute_n_eff``) the mean number
    of atom contacts formed when the residue pair is in contact, so the free-energy change of a residue
    contact (at most kB T per e-fold of |ln p_floor|) is shared among its atom pairs. n_eff is floored at 1,
    so no atom pair gains more than kB T. Everything else (log ratio, P, thresholds, walls, train_cap,
    band_promotion) is the same as for the epsilon scales.

    learn_local_pairs torsion, class B pairs (column ``local_class``): E is shared over the torsion window
    instead of the residue pair, E_B = kB T / max(n_eff_window, 1) (temperature) or
    E * max(n_eff, 1) / max(n_eff_window, 1) (epsilon scales), and only the energy is learned (sigma of
    the prior). Class rigid / A pairs are not passed here (they keep the mg prior).

    n_eff_floor bond (columns ``patch_p_md``, ``patch_p_rc``, set by ``n_eff_bond_floor``): the bonded
    neighbourhood pairs of a floored residue contact that are below md_threshold use the main contact's
    probabilities in place of their own, and are learned as attractive with the energy only: not being
    measured, they start from the energy they would otherwise keep, epsilon = base + s * change with base the
    attractive prior, else the attractive mg prior (sigma likewise). They are never walls or band-promoted.

    Only contacts with probability >= md_threshold are learned; the others keep the prior.

    1. Attractive, eps_lin > epsilon_min:
           epsilon = eps_lin                                (default)
           epsilon = min(eps_lin, max(eps_p, eps_train))    (train_cap)
           sigma = distance / 2^(1/6)
           (hbond_learn fixed: backbone H-O, N-O and C-H keep sigma_prior, or mg_sigma if the prior is not
            attractive, or distance / 2^(1/6) if neither is attractive; the same for the class B pairs of
            learn_local_pairs torsion)
    2. Prior attractive (epsilon_prior > 0) depleted to eps_lin <= epsilon_min:
           bare wall, c12 = rep
    3. Prior repulsive (epsilon_prior <= 0) depleted by dE = s * ln(P / probability) > epsilon_min:
           harder wall, c12 = rep + dE * rc_distance^12
    4. Anything else keeps the prior.

    Properties:
    - Sign: p_floor <= md_threshold <= probability, so probability > rc_probability always gives
      epsilon >= epsilon_prior (and a depletion never gives more attraction). With p_rc_th this holds
      for t_RC <= t_MD; for t_RC > t_MD a contact with rc_probability < probability < t_RC can lose energy.
    - Training cap (train_cap only): an enrichment gives at most eps_train, the energy the training probability alone
      earns on the absolute scale (epsilon_min at p_floor, epsilon_0 at probability 1), unless the prior
      is already above it, in which case the prior is kept. The cap binds only for prior-attractive
      pairs with eps_p > epsilon_0 + s * ln(P), i.e. a prior stronger than its own reference
      probability implies on the same scale (mostly nonlocal pairs unresolved in the reference).
      Prior-repulsive pairs and depleted pairs (probability < P) are unaffected. Since
      eps_train <= epsilon_0, epsilon_0 remains the largest learned epsilon (a prior above
      epsilon_0 is never lowered by an enrichment).
    - Window: a prior-repulsive contact becomes attractive only for probability / P > exp(epsilon_min / s).
    - Band promotion (band_promotion only): learned contacts with 0 < eps_lin <= epsilon_min (the band) are
      sorted by eps_lin; those with eps_lin >= eps_t become attractive with epsilon_min, the others keep
      cases 2-4. eps_t is the largest value for which the promoted p_MD-weighted energy,
      sum p_MD * epsilon_min, reaches the p_MD-weighted energy of the whole band, sum p_MD * eps_lin
      (as on the openmm2 branch). LJ is not used below epsilon_min, so the band's attraction is kept by
      promoting its strongest contacts instead of being dropped.
    - Limit: E -> 0 gives s -> 0 and every contact returns to its prior (epsilon_0 -> 0 for the default
      scale, epsilon_0 -> epsilon_min for epsilon0_minus_min, T -> 0 for temperature).

    Repulsive entries are stored as epsilon = -c12, with sigma = c12^(1/12) / 2^(1/6).

    Parameters
    ----------
    meGO_LJ : pd.DataFrame
        DataFrame with probability, rc_probability, md_threshold, p_floor, epsilon_0,
        epsilon_prior, sigma_prior, distance, rc_distance and rep; temperature and n_eff for the
        temperature scale; p_floor_rc for the logit rule.
    parameters : argparse.Namespace
        Parsed arguments: ``scale`` ("epsilon0", "epsilon0_minus_min" or "temperature", default "epsilon0"),
        ``logit`` (default False), ``p_rc_th`` (used in contacts), ``train_cap`` (default False) and
        ``band_promotion`` (default False), ``hbond_learn`` ("learn" or "fixed", default "learn");
        ``epsilon_min`` is read from ``config``.

    Returns
    -------
    pd.DataFrame
        Updated DataFrame with epsilon, sigma and learned set; rows with epsilon == 0 are dropped.
    """
    # first: all contacts are set as for the prior model
    # these contacts are not considered as learned so can be overriden
    meGO_LJ["learned"] = 0
    meGO_LJ["epsilon"] = meGO_LJ["epsilon_prior"]
    meGO_LJ["sigma"] = meGO_LJ["sigma_prior"]

    eps_min = config.epsilon_min
    eps_p = np.maximum(0.0, meGO_LJ["epsilon_prior"])
    eps_0 = meGO_LJ["epsilon_0"]
    scale = getattr(parameters, "scale", "epsilon0")
    train_cap = getattr(parameters, "train_cap", False)
    if scale == "epsilon0_minus_min":
        E = eps_0 - eps_min
        eps_top = eps_0  # training-only energy at probability 1
    elif scale == "epsilon0":
        E = eps_0
        eps_top = eps_min + eps_0
    elif scale == "temperature":
        E = KB_KJ_MOL_K * meGO_LJ["temperature"] / np.maximum(meGO_LJ["n_eff"], 1.0)
        eps_top = eps_min + E
    else:
        raise ValueError(f"Unknown reweighting scale: {scale}")
    # learn_local_pairs torsion, class B: the correction is shared over the pairs of the torsion window
    local_b = (
        meGO_LJ["local_class"].eq("B") if "local_class" in meGO_LJ.columns else pd.Series(False, index=meGO_LJ.index)
    )
    if local_b.any():
        n_w = np.fmax(meGO_LJ["n_eff_window"], 1.0)
        if scale == "temperature":
            E_b = KB_KJ_MOL_K * meGO_LJ["temperature"] / n_w
        else:
            E_b = E * np.fmax(meGO_LJ["n_eff"], 1.0) / n_w
        E = pd.Series(E, index=meGO_LJ.index).where(~local_b, E_b)
        eps_top = eps_min + E
    above_md = meGO_LJ["probability"] >= meGO_LJ["md_threshold"]
    # n_eff_floor bond: neighbourhood pairs of a floored residue contact take the main contact's probabilities
    patch = (
        meGO_LJ["patch_p_md"].notna() & ~above_md
        if "patch_p_md" in meGO_LJ.columns
        else pd.Series(False, index=meGO_LJ.index)
    )
    p_md = meGO_LJ["probability"].where(~patch, meGO_LJ.get("patch_p_md"))
    p_rc = meGO_LJ["rc_probability"].where(~patch, meGO_LJ.get("patch_p_rc"))
    # thresholds: t_MD for the training probability, t_RC for the reference probability and the normalisation
    # (t_RC = t_MD unless p_rc_th, see contacts.initialize_molecular_contacts)
    t_md = meGO_LJ["p_floor"]
    t_rc = meGO_LJ["p_floor_rc"] if "p_floor_rc" in meGO_LJ.columns else t_md
    if getattr(parameters, "logit", False):
        change = logit_change(p_md, p_rc, t_md, t_rc)
        s = E / np.abs(logit(t_rc))
    else:
        P = np.maximum(p_rc, t_rc)
        with np.errstate(divide="ignore", invalid="ignore"):
            change = np.log(p_md / P)
        s = E / np.abs(np.log(t_rc))
    eps_lin = eps_p + s * change

    # band (0, epsilon_min]: promote the strongest contacts to epsilon_min, keeping the p_MD-weighted
    # attraction of the whole band (LJ is not used below epsilon_min)
    if getattr(parameters, "band_promotion", False):
        band = above_md & (eps_lin > 0) & (eps_lin <= eps_min)
        if band.any():
            e_b = eps_lin[band].to_numpy()
            w_b = meGO_LJ.loc[band, "probability"].to_numpy()
            order = np.argsort(-e_b)
            cum = np.cumsum(w_b[order] * eps_min)
            k = min(np.searchsorted(cum, (w_b * e_b).sum()), len(e_b) - 1)
            eps_t = e_b[order][k]
            promote = band & (eps_lin >= eps_t)
            eps_lin = eps_lin.where(~promote, eps_min * (1 + 1e-9))  # just above epsilon_min -> attractive
            _term.note(
                f"band (0, epsilon_min]: eps_t = {eps_t:.4f}, {int(promote.sum())} of {int(band.sum())} promoted"
            )

    # absolute (training-only) energy on the same scale: epsilon_min at p_floor, eps_top at probability 1
    with np.errstate(divide="ignore"):
        eps_train = eps_top + s * np.log(p_md)
    prior_att = meGO_LJ["epsilon_prior"] > 0

    # 1. attractive: eps_lin, or with train_cap never more than eps_train (an enrichment never lowers the prior)
    att = above_md & (eps_lin > eps_min)
    eps_att = np.minimum(eps_lin, np.maximum(eps_p, eps_train)) if train_cap else eps_lin
    meGO_LJ.loc[att, "epsilon"] = eps_att[att]
    sigma_att = meGO_LJ["distance"] / 2.0 ** (1.0 / 6.0)
    if getattr(parameters, "sigma_rule", "absolute") == "gated":
        # P1: pull the prior sigma towards the training sigma by the fraction of the probability change,
        #     sigma = sigma_prior + a * (sigma_train - sigma_prior),
        #     a = min(1, |change| / N) (N the normalisation of the energy step), a = 1 if the reference is below t_RC
        #     or the prior is not attractive. A convex combination: sigma stays between the prior and the training
        #     value; equal probabilities keep the prior sigma, a contact absent from the reference takes sigma_train.
        norm = np.abs(logit(t_rc)) if getattr(parameters, "logit", False) else np.abs(np.log(t_rc))
        with np.errstate(divide="ignore", invalid="ignore"):
            a = np.minimum(1.0, np.abs(change) / norm)
        a = pd.Series(a, index=meGO_LJ.index).fillna(1.0)
        gate = (p_rc >= t_rc) & (meGO_LJ["epsilon_prior"] > 0) & meGO_LJ["sigma_prior"].notna()
        a = a.where(gate, 1.0)
        sig_gated = meGO_LJ["sigma_prior"] + a * (sigma_att - meGO_LJ["sigma_prior"])
        sigma_att = sigma_att.where(~gate, sig_gated)
        n_att = int(att.sum())
        if n_att:
            ag = a[att & gate]
            _term.note(
                f"sigma_rule gated: {int((att & gate).sum())} of {n_att} attractive pairs pulled from the prior sigma "
                f"(mean fraction {ag.mean() if len(ag) else 0:.3f}), {n_att - int((att & gate).sum())} set to the "
                f"training sigma"
            )
    if getattr(parameters, "sigma_rule", "absolute") == "damped" and "rc_distance_sigma" in meGO_LJ.columns:
        # damped correction on identifiable pairs:
        #   sigma = clip(sigma_prior + lam * (sigma_train - sigma_ref); sigma_train +- max(W_c, |sigma_prior - sigma_train|))
        #   lam = (1 - t_MD / p_MD)(1 - t_RC / p_RC), W_c = |mean_c b| + sd_c b, b = sigma_ref - sigma_prior
        #   (estimator bias of the reference, by class: pair type x prior-epsilon bin)
        # eligible (reference above t_RC, attractive prior, reference distance): identifiable pairs (prior epsilon of
        # at least one share E) are corrected, the others keep the prior sigma; not eligible: sigma_train.
        r6 = 2.0 ** (1.0 / 6.0)
        sig_ref = meGO_LJ["rc_distance_sigma"] / r6
        elig = (
            (p_rc >= t_rc)
            & (meGO_LJ["epsilon_prior"] > 0)
            & meGO_LJ["sigma_prior"].notna()
            & meGO_LJ["rc_distance_sigma"].notna()
            & (meGO_LJ["rc_distance_sigma"] > 0)
        )
        bias = (sig_ref - meGO_LJ["sigma_prior"]).where(elig)
        cls = sigma_bias_class(meGO_LJ)
        grp = bias.groupby(cls)
        b_mean, b_sd, b_n = cls.map(grp.mean()), cls.map(grp.std()), cls.map(grp.count())
        few = b_n.fillna(0) < 10  # small classes: the bias over all eligible pairs
        b_mean = b_mean.where(~few, bias.mean())
        b_sd = b_sd.where(~few, bias.std())
        width = (b_mean.abs() + b_sd.fillna(0.0)).fillna(0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            lam = ((1.0 - t_md / p_md) * (1.0 - t_rc / p_rc)).clip(0.0, 1.0).fillna(0.0)
        ident = elig & (meGO_LJ["epsilon_prior"] >= E)
        sig_d = meGO_LJ["sigma_prior"] + lam * (sigma_att - sig_ref)
        # bound: never further from sigma_train than the class width or the current distance, whichever is larger
        # (a pair already outside the window can only stay or approach sigma_train; no change keeps the prior)
        half = np.maximum(width, (meGO_LJ["sigma_prior"] - sigma_att).abs())
        sig_d = sig_d.clip(lower=sigma_att - half, upper=sigma_att + half)
        sig_new = sigma_att.where(~elig, meGO_LJ["sigma_prior"])
        sig_new = sig_new.where(~ident, sig_d)
        sigma_att = sig_new.where(sig_new > 0, sigma_att)
        n_att = int(att.sum())
        if n_att:
            n_id, n_el = int((att & ident).sum()), int((att & elig).sum())
            _term.note(
                f"sigma_rule damped: {n_id} of {n_att} attractive pairs corrected (mean lambda "
                f"{lam[att & ident].mean() if n_id else 0:.3f}), {n_el - n_id} below one share keep the prior "
                f"sigma, {n_att - n_el} set to the training sigma"
            )
    if getattr(parameters, "sigma_rule", "absolute") == "resolved":
        # learn the distance only where it has moved by more than its own spread:
        #   sigma = sigma_train if |d_train - d_ref| > c * s,  s = sqrt((s_train^2 + s_ref^2) / 2),
        #   s = d_pmf - d_softmin of each matrix (floored at SPREAD_FLOOR); otherwise sigma_prior.
        # pairs without a reference distance (reference below t_RC) or without an attractive prior: sigma_train.
        # training equal to reference gives d_train = d_ref, so the prior sigma is returned for every pair.
        if "rc_distance_sigma" not in meGO_LJ.columns or "train_spread" not in meGO_LJ.columns:
            raise ValueError("sigma_rule resolved needs the reference distance and the distance spread columns")
        c_res = float(getattr(parameters, "sigma_resolve_c", 1.0))
        d_ref = meGO_LJ["rc_distance_sigma"]
        s_tr = meGO_LJ["train_spread"].clip(lower=SPREAD_FLOOR).fillna(SPREAD_FLOOR)
        s_rc = meGO_LJ.get("rc_spread", pd.Series(np.nan, index=meGO_LJ.index)).clip(lower=SPREAD_FLOOR)
        s_rc = s_rc.fillna(SPREAD_FLOOR)
        spread = np.sqrt((s_tr**2 + s_rc**2) / 2.0)
        elig = (
            (p_rc >= t_rc)
            & (meGO_LJ["epsilon_prior"] > 0)
            & meGO_LJ["sigma_prior"].notna()
            & d_ref.notna()
            & (d_ref > 0)
        )
        moved = (meGO_LJ["distance"] - d_ref).abs() > c_res * spread
        keep = elig & ~moved
        sigma_att = sigma_att.where(~keep, meGO_LJ["sigma_prior"])
        n_att = int(att.sum())
        if n_att:
            n_el, n_keep = int((att & elig).sum()), int((att & keep).sum())
            _term.note(
                f"sigma_rule resolved (c = {c_res:g}): {n_el - n_keep} of {n_att} attractive pairs moved by more than "
                f"c x spread take the training sigma, {n_keep} keep the prior sigma, {n_att - n_el} without a "
                f"reference distance take the training sigma"
            )
    if getattr(parameters, "hbond_learn", "learn") == "fixed":
        # H-bond triplet keeps the prior geometry: sigma of the prior, or of the mg prior if the prior is not attractive
        tri = hbond_triplet_mask(meGO_LJ)
        sig_mg = meGO_LJ["mg_sigma"].where(meGO_LJ["mg_epsilon"] > 0)
        sig_fix = meGO_LJ["sigma_prior"].where(meGO_LJ["epsilon_prior"] > 0, sig_mg)
        use = att & tri & sig_fix.notna()
        sigma_att = sigma_att.where(~use, sig_fix)
        n_tri = int((att & tri).sum())
        if n_tri:
            n_prior = int((use & (meGO_LJ["epsilon_prior"] > 0)).sum())
            _term.note(
                f"hbond_learn fixed: {n_tri} attractive H-bond triplet pairs, sigma from the prior for {n_prior}, "
                f"from the mg prior for {int(use.sum()) - n_prior}, from the training for {n_tri - int(use.sum())}"
            )
    if local_b.any():
        # learn_local_pairs torsion, class B: energy only, sigma of the prior (or of the mg prior)
        sig_mg = meGO_LJ["mg_sigma"].where(meGO_LJ["mg_epsilon"] > 0)
        sig_fix = meGO_LJ["sigma_prior"].where(meGO_LJ["epsilon_prior"] > 0, sig_mg)
        use = att & local_b & sig_fix.notna()
        sigma_att = sigma_att.where(~use, sig_fix)
        n_b = int((att & local_b).sum())
        if n_b:
            _term.note(
                f"learn_local_pairs torsion: {n_b} attractive class B pairs, sigma of the (mg) prior for "
                f"{int(use.sum())}, from the training for {n_b - int(use.sum())} (no attractive prior)"
            )
    meGO_LJ.loc[att, "sigma"] = sigma_att[att]
    meGO_LJ.loc[att, "learned"] = 1

    # n_eff_floor bond: neighbourhood pairs below md_threshold, energy only. They are not measured, so they start
    # from the energy they would otherwise keep: the attractive prior, else the attractive mg prior (sigma likewise)
    if patch.any():
        prior_ok = meGO_LJ["epsilon_prior"] > 0
        base = meGO_LJ["epsilon_prior"].where(prior_ok, np.maximum(meGO_LJ["mg_epsilon"], 0.0))
        sig_patch = meGO_LJ["sigma_prior"].where(prior_ok, meGO_LJ["mg_sigma"])
        eps_patch = base + s * change
        if train_cap:
            eps_patch = np.minimum(eps_patch, np.maximum(base, eps_train))
        att_patch = patch & (eps_patch > eps_min) & (s * change > 0)
        meGO_LJ.loc[att_patch, "epsilon"] = eps_patch[att_patch]
        meGO_LJ.loc[att_patch, "sigma"] = sig_patch[att_patch]
        meGO_LJ.loc[att_patch, "learned"] = 1

    # 2. prior attractive depleted below epsilon_min: bare wall
    wall = above_md & prior_att & (eps_lin <= eps_min)
    meGO_LJ.loc[wall, "epsilon"] = -meGO_LJ.loc[wall, "rep"]
    meGO_LJ.loc[wall, "learned"] = 1

    # 3. prior repulsive depleted on the same scale: wall raised by dE at the reference contact distance
    dE = -s * change
    dep = above_md & ~prior_att & (dE > eps_min)
    meGO_LJ.loc[dep, "epsilon"] = -(meGO_LJ["rep"] + dE * meGO_LJ["rc_distance"] ** 12)[dep]
    meGO_LJ.loc[dep, "learned"] = 1

    # for repulsive interactions reset sigma to its effective value for consistent merging
    meGO_LJ.loc[(meGO_LJ["epsilon"] < 0.0), "sigma"] = (-meGO_LJ["epsilon"]) ** (1.0 / 12.0) / (2.0 ** (1.0 / 6.0))

    meGO_LJ.dropna(subset=["epsilon"], inplace=True)
    meGO_LJ = meGO_LJ[meGO_LJ.epsilon != 0]

    return meGO_LJ


def apply_symmetries(meGO_ensemble, meGO_input, symmetry):
    """
    Apply symmetries to the molecular ensemble.

    Parameters
    ----------
    meGO_ensemble : dict
        A dictionary containing relevant meGO data.
    meGO_input : pd.DataFrame
        Input DataFrame containing molecular ensemble data.
    symmetry : list
        List of symmetry definitions parsed from arguments.

    Returns
    -------
    pd.DataFrame
        DataFrame with applied symmetries.
    """
    if meGO_input.empty:
        return pd.DataFrame(columns=meGO_input.columns)

    if not symmetry:
        return pd.DataFrame(columns=meGO_input.columns)

    topology_df = meGO_ensemble.topology_dataframe
    dict_sbtype_to_resname = topology_df.set_index("sb_type")["resname"].to_dict()

    # Pre-compute sb_types that belong to C-terminal (CTER) and N-terminal (NTER)
    # residues — the last and first residue of each molecule respectively.
    cter_sbtypes: set = set()
    nter_sbtypes: set = set()
    topology_df["_resnum_int"] = topology_df["resnum"].astype(int)
    for _, mol_group in topology_df.groupby("molecule_name"):
        resnums = mol_group["_resnum_int"]
        cter_sbtypes |= set(mol_group.loc[resnums == resnums.max(), "sb_type"])
        nter_sbtypes |= set(mol_group.loc[resnums == resnums.min(), "sb_type"])
    topology_df.drop(columns=["_resnum_int"], inplace=True)

    def _filter_and_masks(df, ai_col, aj_col, sym0):
        """Return (filtered_df, ai_mask, aj_mask) for a given residue specifier."""
        if sym0 == "CTER":
            terminal = cter_sbtypes
            ai_mask = df[ai_col].isin(terminal)
            aj_mask = df[aj_col].isin(terminal)
        elif sym0 == "NTER":
            terminal = nter_sbtypes
            ai_mask = df[ai_col].isin(terminal)
            aj_mask = df[aj_col].isin(terminal)
        else:
            resn_ai = df[ai_col].map(dict_sbtype_to_resname)
            resn_aj = df[aj_col].map(dict_sbtype_to_resname)
            ai_mask = resn_ai == sym0
            aj_mask = resn_aj == sym0
        return df[ai_mask | aj_mask], ai_mask, aj_mask

    df_list = []

    for sym in symmetry:
        if not sym:
            continue
        meGO_filtered, mgf_mask_ai, mgf_mask_aj = _filter_and_masks(meGO_input, "ai", "aj", sym[0])
        # Reindex masks to match the filtered frame
        mgf_mask_ai = mgf_mask_ai.reindex(meGO_filtered.index)
        mgf_mask_aj = mgf_mask_aj.reindex(meGO_filtered.index)
        for atypes in itertools.permutations(sym[1:]):
            t_df_ai = meGO_filtered[meGO_filtered["ai"].str.startswith(f"{atypes[0]}_") & mgf_mask_ai]
            t_df_aj = meGO_filtered[meGO_filtered["aj"].str.startswith(f"{atypes[0]}_") & mgf_mask_aj]
            t_df_ai.loc[:, "ai"] = t_df_ai["ai"].str.replace(r"^(.*?)_", atypes[1] + "_", regex=True)
            t_df_aj.loc[:, "aj"] = t_df_aj["aj"].str.replace(r"^(.*?)_", atypes[1] + "_", regex=True)
            df_list.extend([t_df_ai, t_df_aj])

    df_tmp = pd.concat(df_list, ignore_index=True)
    df_list = []
    df_tmp.drop_duplicates(inplace=True)

    for sym in symmetry:
        if not sym:
            continue
        df_tmp_filt, df_mask_ai, df_mask_aj = _filter_and_masks(df_tmp, "ai", "aj", sym[0])
        df_mask_ai = df_mask_ai.reindex(df_tmp_filt.index)
        df_mask_aj = df_mask_aj.reindex(df_tmp_filt.index)
        for atypes in itertools.permutations(sym[1:]):
            t_df_ai = df_tmp_filt[df_tmp_filt["ai"].str.startswith(f"{atypes[0]}_") & df_mask_ai]
            t_df_aj = df_tmp_filt[df_tmp_filt["aj"].str.startswith(f"{atypes[0]}_") & df_mask_aj]
            t_df_ai.loc[:, "ai"] = t_df_ai["ai"].str.replace(r"^(.*?)_", atypes[1] + "_", regex=True)
            t_df_aj.loc[:, "aj"] = t_df_aj["aj"].str.replace(r"^(.*?)_", atypes[1] + "_", regex=True)
            df_list.extend([t_df_ai, t_df_aj])

    tmp_df = pd.concat(df_list + [df_tmp], ignore_index=True)
    tmp_df.drop_duplicates(inplace=True)

    return tmp_df


def init_LJ_datasets(meGO_ensemble, matrices, args):
    """
    Assembles the full training dataset by merging train/reference contact matrices
    with 1-4 pair data and computing default repulsive and MG sigma/epsilon values.

    Parameters
    ----------
    meGO_ensemble : dict
        The initialized meGO ensemble.
    matrices : dict
        Contains 'reference_matrices' and 'train_matrices'.
    args : argparse.Namespace
        Parsed command-line arguments.

    Returns
    -------
    train_dataset : pd.DataFrame
        Fully assembled and annotated training dataset ready for generate_LJ.
    """
    td_fields = [
        "molecule_name_ai",
        "ai",
        "molecule_name_aj",
        "aj",
        "distance",
        "probability",
        "cutoff",
        "same_chain",
        "source",
        "reference",
        "epsilon_0",
        "temperature",
        "epsilon_prior",
        "sigma_prior",
        "md_threshold",
        "p_floor",
        "p_floor_rc",
        "rc_distance",
        "rc_distance_sigma",
        "rc_spread",
        "train_spread",
        "rc_probability",
        "learned",
    ]

    chunks = []
    for name, ref_name in meGO_ensemble.train_matrix_tuples:
        if ref_name not in matrices["reference_matrices"]:
            raise RuntimeError(
                f'Encountered error while trying to find {ref_name} in reference matrices {matrices["reference_matrices"].keys()}'
            )

        temp_merged = pd.merge(
            matrices["train_matrices"][name],
            matrices["reference_matrices"][ref_name],
            left_index=True,
            right_index=True,
            how="outer",
        )

        if (np.abs(temp_merged["rc_cutoff"] - temp_merged["cutoff"])).max() > 0:
            detail = (
                temp_merged[["ai", "aj", "rc_ai", "rc_aj", "source", "rc_source", "cutoff", "rc_cutoff", "same_chain"]]
                .loc[(np.abs(temp_merged["rc_cutoff"] - temp_merged["cutoff"]) > 0)]
                .to_string()
            )
            raise RuntimeError(
                f"Inconsistent cutoff values between the TRAINING and corresponding REFERENCE input data\n{detail}"
            )

        # Restrict the check to contacts that appear in both matrices: the outer
        # merge leaves rc_same_chain = NaN for training contacts that have no
        # counterpart in the reference, and those rows must not trigger the error.
        # Cast to bool before comparing: after an outer join, boolean columns that
        # receive any NaN are upcast to object dtype, and Series.equals() is
        # dtype-sensitive, so object([True]) != bool([True]) even though the
        # values are identical. A plain != on bool-cast values avoids this.
        both_present = temp_merged["same_chain"].notna() & temp_merged["rc_same_chain"].notna()
        mismatched = both_present & (
            temp_merged["same_chain"].astype(bool) != temp_merged["rc_same_chain"].astype(bool)
        )
        if mismatched.any():
            diff_indices = temp_merged.index[mismatched].tolist()
            raise RuntimeError(
                f"You are pairing intra and inter molecular training and reference data\n"
                f"Mismatched indices: {diff_indices}"
            )

        chunks.append(temp_merged[td_fields])

    train_dataset = (
        pd.concat(chunks, axis=0, sort=False, ignore_index=True) if chunks else pd.DataFrame(columns=td_fields)
    )

    train_dataset["molecule_name_ai"] = train_dataset["molecule_name_ai"].astype("category")
    train_dataset["molecule_name_aj"] = train_dataset["molecule_name_aj"].astype("category")
    train_dataset["source"] = train_dataset["source"].astype("category")

    all_bd = bonded.generate_bond_distance_data(meGO_ensemble)

    train_dataset = pd.merge(
        train_dataset,
        all_bd[["ai", "aj", "bond_distance"]],
        how="left",
        on=["ai", "aj"],
    )
    train_dataset["bond_distance"] = train_dataset["bond_distance"].fillna(config.max_bond_separation + 1).astype(int)

    train_dataset["ai"] = train_dataset["ai"].astype("category")
    train_dataset["aj"] = train_dataset["aj"].astype("category")

    # Remove 0_1_2_3 intramolecular interactions
    train_dataset = train_dataset[
        ~((train_dataset["same_chain"]) & (train_dataset["bond_distance"] <= config.bond14_separation))
    ]
    train_dataset.reset_index(inplace=True)

    # default repulsive C12
    train_dataset["rep"] = np.sqrt(
        train_dataset["ai"].map(meGO_ensemble.sbtype_c12_dict) * train_dataset["aj"].map(meGO_ensemble.sbtype_c12_dict)
    )
    train_dataset["type_pair"] = (
        train_dataset["ai"].map(meGO_ensemble.sbtype_type_dict)
        + "_"
        + train_dataset["aj"].map(meGO_ensemble.sbtype_type_dict)
    )

    # Build a lookup that covers both "atp1_atp2" and "atp2_atp1" orderings
    c12_lookup = pd.concat(
        [
            type_definitions._c12_df.set_index(
                type_definitions._c12_df["atp1"] + "_" + type_definitions._c12_df["atp2"]
            )["c12"],
            type_definitions._c12_df.set_index(
                type_definitions._c12_df["atp2"] + "_" + type_definitions._c12_df["atp1"]
            )["c12"],
        ]
    )
    # if a pair appears in both directions with different values, keep one consistently
    c12_lookup = c12_lookup[~c12_lookup.index.duplicated(keep="first")]

    # vectorized replace: use matched c12 where found, else keep existing rep
    train_dataset["rep"] = train_dataset["type_pair"].map(c12_lookup).fillna(0)

    # Local protein rules (type_definitions.atom_type_combinations) replace the type-table c12 for
    # specific same-chain pairs. make_mat uses them for the intramolecular cutoffs and pairs.py writes
    # them as pairs, so rep must follow them too. Pairs at <= 3 bonds were already removed above; this
    # matters for the 1-5 backbone rules, e.g. O(i)-C(i+1) and C(i)-N(i+2).
    pairs14 = bonded.generate_14_data(meGO_ensemble)
    if not pairs14.empty:
        mol_names = pairs14["molecule_name_ai"].astype(str).str.split("_", n=1).str[1]
        pairs14 = pairs14.loc[mol_names.map(meGO_ensemble.molecule_type_dict).eq("protein").to_numpy()]
    if not pairs14.empty:
        # later rules override earlier ones for the same pair, as in make_mat.generate_c12_values
        local_c12 = pairs14.assign(ai=pairs14["ai"].astype(str), aj=pairs14["aj"].astype(str))
        local_c12 = local_c12.drop_duplicates(subset=["ai", "aj"], keep="last").set_index(["ai", "aj"])["c12"]
        key = pd.MultiIndex.from_arrays([train_dataset["ai"].astype(str), train_dataset["aj"].astype(str)])
        local_rep = local_c12.reindex(key).to_numpy(dtype=float)
        is_local = train_dataset["same_chain"].fillna(False).astype(bool).to_numpy() & ~np.isnan(local_rep)
        train_dataset["rep"] = np.where(is_local, local_rep, train_dataset["rep"].to_numpy(dtype=float))

    # default (mg) sigma
    pairwise_mg_sigma = (
        train_dataset["ai"].map(meGO_ensemble.sbtype_mg_c12_dict)
        * train_dataset["aj"].map(meGO_ensemble.sbtype_mg_c12_dict)
        / (
            train_dataset["ai"].map(meGO_ensemble.sbtype_mg_c6_dict)
            * train_dataset["aj"].map(meGO_ensemble.sbtype_mg_c6_dict)
        )
    ) ** (1 / 12)
    train_dataset["mg_sigma"] = pairwise_mg_sigma

    # default (mg) epsilon
    pairwise_mg_epsilon = (
        train_dataset["ai"].map(meGO_ensemble.sbtype_mg_c6_dict)
        * train_dataset["aj"].map(meGO_ensemble.sbtype_mg_c6_dict)
    ) / (
        4
        * np.sqrt(
            train_dataset["ai"].map(meGO_ensemble.sbtype_mg_c12_dict)
            * train_dataset["aj"].map(meGO_ensemble.sbtype_mg_c12_dict)
        )
    )
    train_dataset["mg_epsilon"] = pairwise_mg_epsilon

    # Apply special non-local interaction rules from type_definitions.
    #
    # The naive approach iterates over every rule, computes a boolean mask by
    # scanning type_ai/type_aj for each (type_i, type_j) pair (186 scans total),
    # then writes results with .loc — slow for large datasets.
    #
    # Instead we build two tiny 2D lookup tables indexed by integer atom-type
    # codes, do a single vectorised fancy-index to get the per-row rule outcome,
    # then apply all updates with np.where on bare numpy arrays.

    # --- Step 1: assign a small integer code to every atom type in the rules ---
    # Types absent from the rules get code 0 ("no rule applies").
    all_rule_types = sorted(
        {atomtype for rule in type_definitions.special_non_local for side in rule["atomtypes"] for atomtype in side}
    )
    type_to_code = {atomtype: code for code, atomtype in enumerate(all_rule_types, start=1)}
    n_codes = len(all_rule_types) + 1  # +1 for the 0 sentinel

    # Rule-outcome codes (int8 to keep the tables tiny):
    #   1 = repulsive with a fixed epsilon value
    #   2 = repulsive, derive mg parameters from the existing rep (epsilon=None)
    #   3 = attractive
    REP_FIXED, REP_NONE, ATT = np.int8(1), np.int8(2), np.int8(3)

    # --- Step 2: fill the lookup tables (one entry per ordered type pair) ---
    lut_outcome = np.zeros((n_codes, n_codes), dtype=np.int8)
    lut_epsilon = np.full((n_codes, n_codes), np.nan)
    lut_sigma = np.full((n_codes, n_codes), np.nan)

    for rule in type_definitions.special_non_local:
        types_i, types_j = rule["atomtypes"]
        epsilon = rule["epsilon"]
        sigma = rule.get("sigma")
        if rule["interaction"] == "rep":
            outcome = REP_FIXED if epsilon is not None else REP_NONE
        else:
            outcome = ATT
        for ti in types_i:
            for tj in types_j:
                for ci, cj in ((type_to_code[ti], type_to_code[tj]), (type_to_code[tj], type_to_code[ti])):
                    lut_outcome[ci, cj] = outcome
                    lut_epsilon[ci, cj] = epsilon if epsilon is not None else np.nan
                    lut_sigma[ci, cj] = sigma if sigma is not None else np.nan

    # --- Step 3: encode every row's ai/aj type string as an integer code ---
    # Two chained pandas .map() calls; no Python loop over rows.
    ai_codes = (
        train_dataset["ai"].map(meGO_ensemble.sbtype_type_dict).map(type_to_code).fillna(0).to_numpy(dtype=np.intp)
    )
    aj_codes = (
        train_dataset["aj"].map(meGO_ensemble.sbtype_type_dict).map(type_to_code).fillna(0).to_numpy(dtype=np.intp)
    )

    # --- Step 4: single vectorised lookup — one numpy fancy-index per table ---
    row_outcome = lut_outcome[ai_codes, aj_codes]
    row_epsilon = lut_epsilon[ai_codes, aj_codes]
    row_sigma = lut_sigma[ai_codes, aj_codes]

    # --- Step 5: apply all rule outcomes in one pass with np.where on numpy arrays ---
    # Working on raw arrays avoids the per-call pandas alignment overhead of .loc.
    rep = train_dataset["rep"].to_numpy(dtype=float)
    mg_epsilon = train_dataset["mg_epsilon"].to_numpy(dtype=float)
    mg_sigma = train_dataset["mg_sigma"].to_numpy(dtype=float)

    is_rep_fixed = row_outcome == REP_FIXED
    is_rep_none = row_outcome == REP_NONE
    is_att = row_outcome == ATT

    # repulsive, fixed epsilon: override rep, mg_epsilon, and mg_sigma
    rep = np.where(is_rep_fixed, row_epsilon, rep)
    mg_epsilon = np.where(is_rep_fixed, -row_epsilon, mg_epsilon)
    mg_sigma = np.where(is_rep_fixed, row_epsilon ** (1 / 12) / 2 ** (1 / 6), mg_sigma)

    # repulsive, epsilon=None: derive mg_epsilon and mg_sigma from the existing rep
    mg_epsilon = np.where(is_rep_none, -rep, mg_epsilon)
    mg_sigma = np.where(is_rep_none, rep ** (1 / 12) / 2 ** (1 / 6), mg_sigma)

    # attractive: override mg_epsilon and/or mg_sigma where the rule specifies them
    mg_epsilon = np.where(is_att & ~np.isnan(row_epsilon), row_epsilon, mg_epsilon)
    mg_sigma = np.where(is_att & ~np.isnan(row_sigma), row_sigma, mg_sigma)

    train_dataset["rep"] = rep
    train_dataset["mg_epsilon"] = mg_epsilon
    train_dataset["mg_sigma"] = mg_sigma

    train_dataset.dropna(subset=["mg_sigma"], inplace=True)
    train_dataset = train_dataset.loc[train_dataset["rep"] > 0.0].copy()

    # mean number of atom contacts per residue contact (scale temperature)
    weights = None
    if getattr(args, "n_eff_weight", "none") == "energy":
        weights = n_eff_energy_weights(train_dataset)
    train_dataset["n_eff"] = compute_n_eff(train_dataset, weights=weights)
    # unweighted n_eff of the residue pair (used by n_eff_floor bond when n_eff is energy-weighted)
    train_dataset["n_eff_res"] = train_dataset["n_eff"] if weights is None else compute_n_eff(train_dataset)

    if (np.abs(train_dataset["cutoff"] - 1.45 * train_dataset["rep"] ** (1 / 12))).max() > 1e-5:
        detail = (
            train_dataset[["ai", "aj", "source", "same_chain", "cutoff", "rep"]]
            .loc[(np.abs(train_dataset["cutoff"] - 1.45 * train_dataset["rep"] ** (1 / 12)) > 1e-5)]
            .to_string()
        )
        raise RuntimeError(f"Inconsistent cutoff and C12 repulsive values\n{detail}")

    return train_dataset


def _add_c6_c12(df):
    """Compute c6/c12 columns in-place from epsilon and sigma."""
    df["c6"] = np.where(df["epsilon"] < 0.0, 0.0, 4 * df["epsilon"] * df["sigma"] ** 6)
    df["c12"] = np.where(df["epsilon"] < 0.0, -df["epsilon"], 4 * df["epsilon"] * df["sigma"] ** 12)


def local_frozen_mask(meGO_LJ, meGO_ensemble, mode):
    """
    Local intramolecular pairs (bond_distance <= max_bond_separation) that are not learned.

    mode "none": every local pair; "no_phipsi": the local pairs whose distance depends on a backbone phi/psi
    torsion (``bonded.phipsi_dependent_pairs``); "all": none. ("torsion" is handled by
    ``local_torsion_classes``.) Rows removed from the learned set keep the mg prior
    (the mg [ pairs ] have the lowest priority in ``pairs.make_pairs_exclusion_topology``).

    Parameters
    ----------
    meGO_LJ : pd.DataFrame
        Columns ai, aj, same_chain, bond_distance.
    meGO_ensemble : MeGOEnsemble
        Used for the bond graph (no_phipsi).
    mode : str
        "all", "no_phipsi" or "none".

    Returns
    -------
    np.ndarray
        Boolean mask aligned with meGO_LJ.
    """
    local = (meGO_LJ["same_chain"].astype(bool) & (meGO_LJ["bond_distance"] <= config.max_bond_separation)).to_numpy()
    if mode == "all":
        return np.zeros(len(meGO_LJ), dtype=bool)
    if mode == "none":
        return local
    frozen_pairs = bonded.phipsi_dependent_pairs(meGO_ensemble)
    keys = zip(meGO_LJ["ai"].astype(str), meGO_LJ["aj"].astype(str))
    return local & np.fromiter((k in frozen_pairs for k in keys), dtype=bool, count=len(meGO_LJ))


def local_torsion_classes(meGO_LJ, meGO_ensemble):
    """
    learn_local_pairs torsion: classify the intramolecular pairs by the torsions that set their distance.

    Classes from ``bonded.torsion_pair_classes`` (at any bond distance):

    * rigid and A (distance fixed, or set by the torsions of one residue within its CMAP window): not
      learned, they keep the mg prior (removed from the learned set);
    * B (set by the torsions of 2..``config.local_torsion_span`` consecutive residues): learned with the
      energy only (sigma of the prior, see ``set_sig_epsilon``), the correction shared over the pairs of
      the same torsion window: column ``n_eff_window`` (``compute_n_eff`` grouped by window);
    * C: learned as any other contact.

    Parameters
    ----------
    meGO_LJ : pd.DataFrame
        Rows to be learned (ai, aj, same_chain, bond_distance, source, reference, probability,
        rc_probability, md_threshold, learned, molecule names).
    meGO_ensemble : MeGOEnsemble
        Topology and bond graph.

    Returns
    -------
    (pd.DataFrame, str)
        Rows still learned, with ``local_class`` ("B", "C") and ``n_eff_window`` (class B only), and a
        summary for the terminal and meGO.log.
    """
    classes = bonded.torsion_pair_classes(meGO_ensemble)
    same = meGO_LJ["same_chain"].astype(bool).to_numpy()
    keys = list(zip(meGO_LJ["ai"].astype(str), meGO_LJ["aj"].astype(str)))
    cls = np.array([classes.get(k, ("C", None))[0] if sc else "C" for k, sc in zip(keys, same)], dtype=object)
    mol = meGO_LJ["molecule_name_ai"].astype(str).to_numpy()
    window = np.array(
        [
            f"{m}:{w[0]}-{w[1]}" if (sc and (w := classes.get(k, ("C", None))[1]) is not None) else ""
            for k, sc, m in zip(keys, same, mol)
        ],
        dtype=object,
    )
    local = (same & (meGO_LJ["bond_distance"] <= config.max_bond_separation)).to_numpy()

    counts = {c: (int(((cls == c) & local).sum()), int(((cls == c) & ~local).sum())) for c in ("rigid", "A", "B", "C")}
    frozen = (cls == "rigid") | (cls == "A")
    meGO_LJ = meGO_LJ.copy()
    meGO_LJ["local_class"] = cls
    meGO_LJ["n_eff_window"] = np.nan
    is_b = cls == "B"
    if is_b.any():
        meGO_LJ.loc[is_b, "n_eff_window"] = compute_n_eff(meGO_LJ.loc[is_b], group_keys=window[is_b])
    meGO_LJ = meGO_LJ.loc[~frozen]

    b = meGO_LJ.loc[meGO_LJ["local_class"] == "B"]
    n_win = len(set(window[is_b]))
    note = (
        f" - learn_local_pairs torsion (span <= {config.local_torsion_span} residues), pairs at <= "
        f"{config.max_bond_separation} / > {config.max_bond_separation} bonds: "
        f"rigid {counts['rigid'][0]} / {counts['rigid'][1]} and A {counts['A'][0]} / {counts['A'][1]} keep the mg "
        f"prior; B {counts['B'][0]} / {counts['B'][1]} learned (energy only, {n_win} torsion windows, "
        f"mean n_eff window {np.nanmean(np.fmax(b['n_eff_window'], 1.0)) if len(b) else float('nan'):.2f} vs "
        f"residue pair {np.nanmean(np.fmax(b['n_eff'], 1.0)) if len(b) and 'n_eff' in b else float('nan'):.2f}); "
        f"C {counts['C'][0]} / {counts['C'][1]} learned normally\n"
    )
    return meGO_LJ, note


N_EFF_FLOOR_MIN_SEP = 3  # n_eff_floor bond: smallest |i - j| of an intramolecular residue pair that is floored


def n_eff_bond_floor(meGO_LJ, meGO_ensemble):
    """
    n_eff_floor bond: floor n_eff at the bonded neighbourhood of the main atom contact, and spread the energy
    of a floored residue contact over that neighbourhood (scale temperature).

    For each residue pair (grouped as in ``compute_n_eff``; class B pairs of learn_local_pairs torsion are
    left out, they are shared per torsion window; intramolecular residue pairs closer than
    ``N_EFF_FLOOR_MIN_SEP`` residues are left to the local rules):

    1. main contact (a, b): the learnable atom pair (probability >= md_threshold) with the largest training
       probability (ties: the first pair name, the same for both orders of the residue pair); nothing is
       done unless it is enriched (probability > rc_probability);
    2. patch N(a) x N(b), N(x) = x and the heavy atoms bonded to it (``bonded.bonded_heavy_neighbours``),
       floor = |N(a)| |N(b)| (O-O 4, N-CA 12, CA-CA 16 for an amino acid with CB);
    3. if max(n_eff, 1) >= floor nothing changes; otherwise n_eff = floor for every atom pair of the residue
       pair, and the patch pairs below md_threshold and not depleted (probability >= rc_probability: not
       measured either way) are learned with the main contact's
       probabilities (columns ``patch_p_md``, ``patch_p_rc``): same change as the main contact, energy only,
       added to the energy the pair would otherwise keep (attractive prior, else attractive mg prior; sigma
       likewise, see ``set_sig_epsilon``). Patch pairs above md_threshold keep their own change.

    The residue contact then still receives about kB T times its enrichment in total (floor pairs of
    kB T x / floor), spread over the atom pairs that are necessarily close whenever (a, b) is in contact,
    instead of all of it on (a, b) when the contact cutoffs leave a single atom pair (e.g. two carbonyl O).

    Parameters
    ----------
    meGO_LJ : pd.DataFrame
        Rows to be learned (ai, aj, molecule names, same_chain, source, reference, probability,
        rc_probability, md_threshold, n_eff; ``local_class`` if learn_local_pairs torsion).
    meGO_ensemble : MeGOEnsemble
        For the bond graph.

    Returns
    -------
    (pd.DataFrame, str)
        meGO_LJ with n_eff floored and ``patch_p_md`` / ``patch_p_rc`` set on the patch pairs, and a note.
    """
    meGO_LJ = meGO_LJ.copy()
    meGO_LJ["patch_p_md"] = np.nan
    meGO_LJ["patch_p_rc"] = np.nan
    if meGO_LJ.empty:
        return meGO_LJ, ""
    nbr = bonded.bonded_heavy_neighbours(meGO_ensemble)
    not_b = ~meGO_LJ["local_class"].eq("B") if "local_class" in meGO_LJ.columns else pd.Series(True, meGO_LJ.index)
    keys = [
        meGO_LJ["source"].astype(str),
        meGO_LJ["reference"].astype(str),
        meGO_LJ["same_chain"].fillna(False).astype(bool),
        meGO_LJ["molecule_name_ai"].astype(str),
        meGO_LJ["molecule_name_aj"].astype(str),
        meGO_LJ["ai"].astype(str).str.rsplit("_", n=1).str[1],
        meGO_LJ["aj"].astype(str).str.rsplit("_", n=1).str[1],
    ]
    group = pd.Series(pd.MultiIndex.from_arrays(keys).factorize()[0], index=meGO_LJ.index)
    p_md = meGO_LJ["probability"].fillna(0.0)
    p_rc = meGO_LJ["rc_probability"].fillna(0.0)
    # local residue pairs (same chain, |i - j| < N_EFF_FLOOR_MIN_SEP) are left to the local rules
    sep = (keys[5].astype(int) - keys[6].astype(int)).abs()
    nonlocal_rp = ~keys[2] | (keys[3] != keys[4]) | (sep >= N_EFF_FLOOR_MIN_SEP)
    above = not_b & nonlocal_rp & (p_md >= meGO_LJ["md_threshold"])
    if not above.any():
        return meGO_LJ, ""
    # main contact: largest training probability; ties broken by the (unordered) pair name, so that both
    # orders of a residue pair pick the same atom pair
    canon = [min(x, y) + "|" + max(x, y) for x, y in zip(meGO_LJ["ai"].astype(str), meGO_LJ["aj"].astype(str))]
    cand = pd.DataFrame({"g": group[above], "p": p_md[above], "c": pd.Series(canon, index=meGO_LJ.index)[above]})
    main = cand.sort_values(["g", "p", "c"], ascending=[True, False, True]).groupby("g").head(1)
    main = pd.Series(main.index, index=main["g"])

    n_res, n_patch, n_pairs = 0, 0, 0
    examples = []
    rows_by_group = group[not_b].groupby(group[not_b]).groups
    for g, i in main.items():
        if not p_md[i] > p_rc[i]:
            continue  # the residue contact is not enriched
        a, b = str(meGO_LJ.at[i, "ai"]), str(meGO_LJ.at[i, "aj"])
        na, nb = nbr.get(a, frozenset([a])), nbr.get(b, frozenset([b]))
        floor = len(na) * len(nb)
        n_col = "n_eff_res" if "n_eff_res" in meGO_LJ.columns else "n_eff"
        n_old = max(float(np.nan_to_num(meGO_LJ.at[i, n_col], nan=0.0)), 1.0)
        if n_old >= floor:
            continue
        idx = rows_by_group[g]
        if n_col == "n_eff_res" and not np.allclose(
            meGO_LJ.loc[idx, "n_eff"].fillna(0.0), meGO_LJ.loc[idx, "n_eff_res"].fillna(0.0)
        ):
            # energy-weighted shares: the floor scales the residue pair's total (denominator), keeping the shares
            meGO_LJ.loc[idx, "n_eff"] = np.fmax(meGO_LJ.loc[idx, "n_eff"].fillna(float(floor)), 1.0) * (floor / n_old)
        else:
            meGO_LJ.loc[idx, "n_eff"] = float(floor)
        sub = meGO_LJ.loc[idx]
        # patch pairs: below md_threshold and not measurably depleted (a pair seen less than in the reference
        # carries information of its own and keeps the usual rule)
        in_patch = (
            sub["ai"].astype(str).isin(na)
            & sub["aj"].astype(str).isin(nb)
            & (p_md.loc[idx] < meGO_LJ.loc[idx, "md_threshold"])
            & (p_md.loc[idx] >= p_rc.loc[idx])
        )
        meGO_LJ.loc[in_patch[in_patch].index, "patch_p_md"] = p_md[i]
        meGO_LJ.loc[in_patch[in_patch].index, "patch_p_rc"] = p_rc[i]
        n_res += 1
        n_pairs += len(idx)
        n_patch += int(in_patch.sum())
        if len(examples) < 3:
            examples.append(f"{a}-{b} (n_eff {n_old:.2f} -> {floor})")
    note = (
        f" - n_eff_floor bond: {n_res} enriched residue contacts below their bonded-neighbourhood floor "
        f"({n_pairs} atom pairs re-scaled, {n_patch} neighbourhood pairs below md_threshold learned with the "
        f"main contact's change, energy only)" + (f", e.g. {', '.join(examples)}" if examples else "") + "\n"
    )
    return meGO_LJ, note


def suggest_epsilon(meGO_LJ):
    """
    epsilon on the default scale (epsilon0) equivalent to the temperature scale: kB T / mean(n_eff).

    For each reference (training temperature T), the mean of n_eff (floored at 1, as in set_sig_epsilon)
    is taken over the contacts that are learned (learned and probability >= md_threshold).

    Parameters
    ----------
    meGO_LJ : pd.DataFrame
        Rows to be reweighted, with reference, temperature, n_eff, probability and md_threshold.

    Returns
    -------
    str
        One line per reference, for the terminal and meGO.log.
    """
    lines = []
    sel = meGO_LJ.loc[meGO_LJ["probability"] >= meGO_LJ["md_threshold"]]
    for (ref, T), g in sel.groupby(["reference", "temperature"], observed=True):
        n = np.maximum(g["n_eff"].dropna(), 1.0)
        if n.empty:
            continue
        lines.append(
            f" - scale temperature, reference {ref}: T = {T:g} K, kB T = {KB_KJ_MOL_K * T:.4f} kJ/mol, "
            f"mean n_eff = {n.mean():.2f} over {len(n)} contacts, suggested epsilon (scale epsilon0) "
            f"= kB T / mean(n_eff) = {KB_KJ_MOL_K * T / n.mean():.4f} kJ/mol\n"
        )
    return "".join(lines)


def generate_LJ(meGO_ensemble, train_dataset, parameters):
    """
    Generates production LJ interactions from the training dataset.

    Parameters
    ----------
    meGO_ensemble : dict
        The initialized meGO ensemble.
    train_dataset : pd.DataFrame
        Output of init_LJ_datasets.
    parameters : argparse.Namespace
        Parsed command-line arguments.

    Returns
    -------
    meGO_LJ : pd.DataFrame
        Non-bonded LJ interactions for ffnonbonded.itp.
    meGO_LJ_14 : pd.DataFrame
        1-4 LJ interactions for the topology pairs section.
    stat_str : str
        Statistics string for the header.
    """
    st = time.time()
    _term.sub("Set sigma and epsilon")
    meGO_LJ = train_dataset[train_dataset["learned"] == 1].copy()

    # local pairs (4 to max_bond_separation bonds, written in [ pairs ]): learn_local_pairs (as on openmm2)
    local_mode = getattr(parameters, "learn_local_pairs", "all")
    local_note = ""
    if local_mode == "torsion":
        meGO_LJ, local_note = local_torsion_classes(meGO_LJ, meGO_ensemble)
    elif local_mode != "all":
        frozen_local = local_frozen_mask(meGO_LJ, meGO_ensemble, local_mode)
        _term.note(f"learn_local_pairs {local_mode}: {int(frozen_local.sum())} local pairs keep the mg prior")
        meGO_LJ = meGO_LJ.loc[~frozen_local]

    scale_note = local_note
    if getattr(parameters, "n_eff_floor", "none") == "bond":
        if getattr(parameters, "scale", "epsilon0") == "temperature":
            meGO_LJ, floor_note = n_eff_bond_floor(meGO_LJ, meGO_ensemble)
            scale_note += floor_note
        else:
            scale_note += " - n_eff_floor bond acts only with scale temperature (n_eff is not used): ignored\n"
    if getattr(parameters, "scale", "epsilon0") == "temperature":
        scale_note += suggest_epsilon(meGO_LJ)
    if getattr(parameters, "logit", False) or getattr(parameters, "p_rc_th", False):
        # one line per training matrix (thresholds are per training and reference matrix)
        thr = meGO_LJ[["source", "reference", "p_floor", "p_floor_rc"]].drop_duplicates()
        for src, ref, t_md, t_rc in thr.itertuples(index=False):
            rule, norm = (
                ("logit", abs(logit(t_rc))) if getattr(parameters, "logit", False) else ("ln", abs(np.log(t_rc)))
            )
            scale_note += (
                f" - thresholds, training {src}, reference {ref}: t_MD = {t_md:.3g}, t_RC = {t_rc:.3g}, "
                f"normalisation |{rule}(t_RC)| = {norm:.3f}\n"
            )
    if scale_note:
        for line in scale_note.strip().splitlines():
            _term.note(line.strip())

    needed_fields = [
        "molecule_name_ai",
        "ai",
        "molecule_name_aj",
        "aj",
        "probability",
        "same_chain",
        "source",
        "reference",
        "rc_probability",
        "sigma",
        "epsilon",
        "bond_distance",
        "rep",
        "sigma_prior",
        "epsilon_prior",
        "mg_sigma",
        "mg_epsilon",
        "md_threshold",
        "p_floor",
        "learned",
    ]

    with _term.spinner("computing sigma / epsilon"):
        meGO_LJ = set_sig_epsilon(meGO_LJ, parameters)[needed_fields]

    et = time.time()
    _term.timing(et - st)
    st = et

    if parameters.symmetry:
        _term.sub("Apply the defined atomic symmetries")
        with _term.spinner("applying symmetries"):
            meGO_LJ_sym = apply_symmetries(meGO_ensemble, meGO_LJ, parameters.symmetry)
        meGO_LJ = pd.concat([meGO_LJ, meGO_LJ_sym])
        meGO_LJ.reset_index(inplace=True)
        et = time.time()
        _term.timing(et - st)
        st = et

    _term.sub("Merging multiple states (training, symmetries, inter/intra)")

    with _term.spinner("merging"):
        # Merging priority: learned > not learned, attractive > repulsive, shorter > longer, stronger attractive, weaker repulsive
        meGO_LJ["type"] = np.sign(meGO_LJ["epsilon"])
        meGO_LJ.sort_values(
            by=["ai", "aj", "same_chain", "learned", "type", "sigma", "epsilon"],
            ascending=[True, True, True, False, False, True, False],
            inplace=True,
        )
        meGO_LJ = meGO_LJ.drop_duplicates(subset=["ai", "aj", "same_chain"], keep="first")

        # Remove contacts that are effectively identical to the default MG prior
        meGO_LJ = meGO_LJ.loc[
            ~(
                (meGO_LJ["epsilon"] > 0)
                & (meGO_LJ["mg_epsilon"] > 0)
                & ((abs(meGO_LJ["epsilon"] - meGO_LJ["mg_epsilon"]) / meGO_LJ["mg_epsilon"]) < config.learn_tolerance)
                & ((abs(meGO_LJ["sigma"] - meGO_LJ["mg_sigma"]) / meGO_LJ["mg_sigma"]) < config.learn_tolerance)
                & ((meGO_LJ["bond_distance"] > config.bond14_separation) | (~meGO_LJ["same_chain"]))
            )
        ]
        meGO_LJ = meGO_LJ.loc[
            ~(
                (meGO_LJ["epsilon"] < 0)
                & (meGO_LJ["mg_epsilon"] < 0)
                & (
                    (abs(meGO_LJ["epsilon"] - meGO_LJ["mg_epsilon"]) / abs(meGO_LJ["mg_epsilon"]))
                    < config.learn_tolerance
                )
                & ((meGO_LJ["bond_distance"] > config.bond14_separation) | (~meGO_LJ["same_chain"]))
                & ~((meGO_LJ["bond_distance"] <= config.max_bond_separation) & (meGO_LJ["same_chain"]))
            )
        ]

        meGO_LJ = meGO_LJ[needed_fields]

        stat_str = scale_note + fileio.print_stats(meGO_LJ)

        # --- identify duplicates ON ORIGINAL DATA ---
        dup_mask = meGO_LJ.duplicated(subset=["ai", "aj"], keep=False)
        # --- pairs section (ONLY intramolecular interactions from duplicated pairs) ---
        dup_df = meGO_LJ.loc[dup_mask].copy()
        meGO_LJ_14 = (
            dup_df.assign(_priority=~dup_df["same_chain"])
            .sort_values(["ai", "aj", "_priority"])
            .drop_duplicates(subset=["ai", "aj"], keep="first")
            .drop(columns="_priority")
        )
        # ffnonbonded: prioritise intermolecular interactions on duplicate ai/aj
        meGO_LJ.sort_values(by=["ai", "aj", "same_chain"], ascending=[True, True, True], inplace=True)
        meGO_LJ = meGO_LJ.drop_duplicates(subset=["ai", "aj"], keep="first")

        # no cross interactions
        common = meGO_LJ_14["molecule_name_ai"].cat.categories.union(meGO_LJ_14["molecule_name_aj"].cat.categories)
        meGO_LJ_14["molecule_name_ai"] = meGO_LJ_14["molecule_name_ai"].cat.set_categories(common)
        meGO_LJ_14["molecule_name_aj"] = meGO_LJ_14["molecule_name_aj"].cat.set_categories(common)
        meGO_LJ_14 = meGO_LJ_14[meGO_LJ_14["molecule_name_ai"] == meGO_LJ_14["molecule_name_aj"]]
        # intramolecular interactions within few bonds should be move in pairs
        copy_intra = meGO_LJ.loc[(meGO_LJ["same_chain"]) & (meGO_LJ["bond_distance"] <= config.max_bond_separation)]
        meGO_LJ_14 = pd.concat([meGO_LJ_14, copy_intra], axis=0, sort=False, ignore_index=True)
        meGO_LJ = meGO_LJ.loc[~((meGO_LJ["same_chain"]) & (meGO_LJ["bond_distance"] <= config.max_bond_separation))]

        if parameters.force_split:
            split_ii = meGO_LJ.loc[(meGO_LJ["same_chain"])]
            meGO_LJ_14 = pd.concat([meGO_LJ_14, split_ii], axis=0, sort=False, ignore_index=True)
            meGO_LJ = meGO_LJ.loc[(~meGO_LJ["same_chain"])]

        # Add MG prior interactions for pairs not learned in any other way
        needed_fields_mg = [f for f in needed_fields if f not in {"sigma_prior", "epsilon_prior"}]
        basic_LJ = mg.generate_MG_LJ(meGO_ensemble)[needed_fields_mg]
        meGO_LJ = pd.concat([meGO_LJ, basic_LJ])

        # Symmetrize
        inverse_meGO_LJ = meGO_LJ.rename(
            columns={
                "ai": "aj",
                "aj": "ai",
                "molecule_name_ai": "molecule_name_aj",
                "molecule_name_aj": "molecule_name_ai",
            }
        )
        meGO_LJ = pd.concat([meGO_LJ, inverse_meGO_LJ], axis=0, sort=False, ignore_index=True)

        meGO_LJ["ai"] = meGO_LJ["ai"].astype("category")
        meGO_LJ["aj"] = meGO_LJ["aj"].astype("category")
        meGO_LJ["molecule_name_ai"] = meGO_LJ["molecule_name_ai"].astype("category")
        meGO_LJ["molecule_name_aj"] = meGO_LJ["molecule_name_aj"].astype("category")

        meGO_LJ.sort_values(by=["ai", "aj", "learned", "sigma"], ascending=[True, True, False, True], inplace=True)
        meGO_LJ = meGO_LJ.drop_duplicates(subset=["ai", "aj"], keep="first")

        _add_c6_c12(meGO_LJ)
        _add_c6_c12(meGO_LJ_14)

    et = time.time()
    _term.timing(et - st)

    return meGO_LJ, meGO_LJ_14, stat_str
