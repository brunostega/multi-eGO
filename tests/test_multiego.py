"""
Unit tests for multi-eGO key functions.

Covers:
- model_config.ModelConfig
- lj.create_linearized_mask
- lj.set_sig_epsilon
- lj.compute_n_eff, lj.suggest_epsilon
- lj.logit_change
- lj.hbond_triplet_mask
- contacts.initialize_molecular_contacts
- contacts._path_to_matrix_name
- contacts.check_intra_domain_complementarity
- pairs.generate_bond_exclusions
- mg.generate_MG_LJ_pairs_rep
- mg.generate_MG_LJ_pairs_attr
- arguments.validate_args
"""

import argparse
import numpy as np
import pandas as pd
import pytest


def _make_args(**kwargs):
    """Build a minimal argparse.Namespace for testing."""
    defaults = dict(
        system="test",
        egos="production",
        force_split=False,
        single_molecule=False,
        custom_dict=None,
        custom_c12=None,
        no_header=False,
        symmetry=[],
        symmetry_file="",
        relative_c12d=0.01,
        explicit_name="",
        config="",
        input_refs=[],
    )
    defaults.update(kwargs)
    return argparse.Namespace(**defaults)


def _lj_row(
    probability=0.9,
    rc_probability=0.01,
    md_threshold=0.1,
    p_floor=0.1,
    epsilon_prior=0.0,
    sigma_prior=0.35,
    epsilon_0=0.3,
    distance=0.38,
    rc_distance=0.40,
    rep=1e-6,
    bond_distance=10,
    same_chain=False,
    learned=False,
    mg_epsilon=0.085,
    mg_sigma=0.35,
):
    """Build a single-row DataFrame suitable for set_sig_epsilon."""
    return pd.DataFrame(
        [
            {
                "probability": probability,
                "rc_probability": rc_probability,
                "md_threshold": md_threshold,
                "p_floor": p_floor,
                "epsilon_prior": epsilon_prior,
                "sigma_prior": sigma_prior,
                "epsilon_0": epsilon_0,
                "distance": distance,
                "rc_distance": rc_distance,
                "rep": rep,
                "bond_distance": bond_distance,
                "same_chain": same_chain,
                "learned": learned,
                "mg_epsilon": mg_epsilon,
                "mg_sigma": mg_sigma,
            }
        ]
    )


# ===========================================================================
# lj.create_linearized_mask
# ===========================================================================


class TestCreateLinearizedMask:

    @pytest.fixture(autouse=True)
    def load_module(self, stub_deps):
        from multiego.lj import create_linearized_mask

        self.create_linearized_mask = create_linearized_mask

    def test_exact_match(self):
        set1 = np.array(["O", "N", "C"])
        set2 = np.array(["O", "H", "C"])
        mask = self.create_linearized_mask(set1, set2, [("O", "O")])
        assert mask[0] is np.bool_(True)
        assert mask[1] is np.bool_(False)
        assert mask[2] is np.bool_(False)

    def test_symmetrize(self):
        set1 = np.array(["O", "N"])
        set2 = np.array(["N", "O"])
        mask_no_sym = self.create_linearized_mask(set1, set2, [("O", "N")], symmetrize=False)
        mask_sym = self.create_linearized_mask(set1, set2, [("O", "N")], symmetrize=True)
        assert mask_no_sym[0] is np.bool_(True)
        assert mask_no_sym[1] is np.bool_(False)
        assert mask_sym[0] is np.bool_(True)
        assert mask_sym[1] is np.bool_(True)

    def test_no_match_returns_all_false(self):
        set1 = np.array(["C", "C", "C"])
        set2 = np.array(["C", "C", "C"])
        mask = self.create_linearized_mask(set1, set2, [("O", "N")])
        assert not mask.any()

    def test_multiple_types(self):
        set1 = np.array(["O", "N", "H"])
        set2 = np.array(["O", "N", "H"])
        mask = self.create_linearized_mask(set1, set2, [("O", "O"), ("H", "H")])
        assert mask[0] is np.bool_(True)
        assert mask[1] is np.bool_(False)
        assert mask[2] is np.bool_(True)


# ===========================================================================
# lj.set_sig_epsilon
# ===========================================================================


class TestSetSigEpsilon:
    """Previous rule (scale epsilon0_minus_min, train_cap):
    eps = min(eps_p + s ln(p / max(p_rc, p_floor)), max(eps0, eps_p)), s = (eps0 - eps_min)/|ln p_floor|."""

    EPS_MIN = 0.07

    @pytest.fixture(autouse=True)
    def load_module(self, stub_deps):
        from multiego.lj import set_sig_epsilon

        self.set_sig_epsilon = set_sig_epsilon

    def _run(self, **kw):
        # the previous rule: scale epsilon0_minus_min with the training cap
        return self.set_sig_epsilon(_lj_row(**kw).copy(), _make_args(scale="epsilon0_minus_min", train_cap=True))

    def _s(self, eps0, p_floor):
        return (eps0 - self.EPS_MIN) / abs(np.log(p_floor))

    def test_attractive_contact_learned(self):
        """Enriched contact: eps = eps_p + s ln(p/P), sigma from the training distance."""
        p, prc, fl, e0 = 0.2, 0.01, 0.001, 0.3
        res = self._run(probability=p, rc_probability=prc, md_threshold=fl, p_floor=fl, epsilon_0=e0, distance=0.38)
        assert len(res) == 1
        row = res.iloc[0]
        assert row["learned"] == 1
        assert abs(row["epsilon"] - self._s(e0, fl) * np.log(p / prc)) < 1e-12
        assert abs(row["sigma"] - 0.38 / 2 ** (1 / 6)) < 1e-10

    def test_enriched_never_below_prior(self):
        """p > p_rc must give eps >= eps_prior, also when p_rc is far below the floor of the old rule."""
        for prc in (1e-6, 1e-4, 1e-3, 0.004):
            res = self._run(
                probability=0.005,
                rc_probability=prc,
                md_threshold=5e-4,
                p_floor=5e-4,
                epsilon_prior=0.17,
                epsilon_0=0.28,
            )
            assert res.iloc[0]["epsilon"] >= 0.17

    def test_reference_below_floor_uses_floor(self):
        """p_rc below p_floor is replaced by p_floor."""
        fl, e0 = 5e-4, 0.28
        # eps_prior 0.05 < eps_min: the training cap does not bind here
        a = self._run(
            probability=0.01, rc_probability=1e-7, md_threshold=fl, p_floor=fl, epsilon_prior=0.05, epsilon_0=e0
        )
        b = self._run(
            probability=0.01, rc_probability=fl, md_threshold=fl, p_floor=fl, epsilon_prior=0.05, epsilon_0=e0
        )
        assert abs(a.iloc[0]["epsilon"] - b.iloc[0]["epsilon"]) < 1e-12
        assert abs(a.iloc[0]["epsilon"] - (0.05 + self._s(e0, fl) * np.log(0.01 / fl))) < 1e-12

    def test_cap_at_epsilon_0(self):
        """A contact always formed in the training is capped at eps0; p = 1 from below the floor gains eps0 - eps_min."""
        fl, e0 = 5e-4, 0.28
        res = self._run(
            probability=1.0, rc_probability=1e-6, md_threshold=fl, p_floor=fl, epsilon_prior=0.17, epsilon_0=e0
        )
        assert abs(res.iloc[0]["epsilon"] - e0) < 1e-12
        res = self._run(
            probability=1.0, rc_probability=1e-6, md_threshold=fl, p_floor=fl, epsilon_prior=0.0, epsilon_0=e0
        )
        assert abs(res.iloc[0]["epsilon"] - (e0 - self.EPS_MIN)) < 1e-12

    def test_training_cap(self):
        """An enrichment gives at most eps_train = eps0 + s ln p, unless the prior is already above it."""
        fl, e0 = 5e-4, 0.28
        e_train = e0 + self._s(e0, fl) * np.log(0.01)
        res = self._run(
            probability=0.01, rc_probability=1e-6, md_threshold=fl, p_floor=fl, epsilon_prior=0.1, epsilon_0=e0
        )
        assert 0.1 < e_train < 0.1 + self._s(e0, fl) * np.log(0.01 / fl)
        assert abs(res.iloc[0]["epsilon"] - e_train) < 1e-12
        res = self._run(
            probability=0.01, rc_probability=1e-6, md_threshold=fl, p_floor=fl, epsilon_prior=0.2, epsilon_0=e0
        )
        assert abs(res.iloc[0]["epsilon"] - 0.2) < 1e-12

    def test_training_cap_leaves_depleted_contacts(self):
        """A depleted prior-attractive contact keeps eps_p + s ln(p/P) even when that is above eps_train."""
        fl, e0 = 5e-4, 0.28
        res = self._run(
            probability=0.002, rc_probability=0.004, md_threshold=fl, p_floor=fl, epsilon_prior=0.2, epsilon_0=e0
        )
        e_lin = 0.2 + self._s(e0, fl) * np.log(0.002 / 0.004)
        assert e_lin > e0 + self._s(e0, fl) * np.log(0.002)
        assert abs(res.iloc[0]["epsilon"] - e_lin) < 1e-12

    def test_prior_above_epsilon_0_not_lowered_by_enrichment(self):
        res = self._run(
            probability=0.5, rc_probability=0.01, md_threshold=1e-3, p_floor=1e-3, epsilon_prior=0.2, epsilon_0=0.15
        )
        assert abs(res.iloc[0]["epsilon"] - 0.2) < 1e-12

    def test_prior_repulsive_window(self):
        """A prior-repulsive contact turns attractive only above exp(eps_min/s) enrichment; inside the window it is dropped."""
        fl, e0 = 1e-3, 0.3
        r = np.exp(self.EPS_MIN / self._s(e0, fl))
        inside = self._run(
            probability=0.9 * r * 0.01,
            rc_probability=0.01,
            md_threshold=fl,
            p_floor=fl,
            epsilon_prior=-1e-6,
            rep=1e-6,
            epsilon_0=e0,
        )
        assert len(inside) == 1 and inside.iloc[0]["learned"] == 0 and inside.iloc[0]["epsilon"] == -1e-6
        outside = self._run(
            probability=1.1 * r * 0.01,
            rc_probability=0.01,
            md_threshold=fl,
            p_floor=fl,
            epsilon_prior=-1e-6,
            rep=1e-6,
            epsilon_0=e0,
        )
        assert outside.iloc[0]["epsilon"] > self.EPS_MIN

    def test_prior_attractive_depleted_bare_wall(self):
        """Prior-attractive contact depleted below eps_min becomes the bare type wall (c12 = rep)."""
        res = self._run(
            probability=0.01,
            rc_probability=0.5,
            md_threshold=1e-3,
            p_floor=1e-3,
            epsilon_prior=0.1,
            rep=2e-6,
            epsilon_0=0.3,
        )
        row = res.iloc[0]
        assert row["learned"] == 1
        assert abs(row["epsilon"] + 2e-6) < 1e-18
        assert abs(row["sigma"] - (2e-6) ** (1 / 12) / 2 ** (1 / 6)) < 1e-10

    def test_prior_repulsive_depleted_harder_wall(self):
        """Prior-repulsive contact depleted by dE > eps_min: c12 = rep + dE rc_distance^12."""
        fl, e0, p, prc, rep, rcd = 1e-3, 0.3, 0.002, 0.5, 1e-6, 0.4
        res = self._run(
            probability=p,
            rc_probability=prc,
            md_threshold=fl,
            p_floor=fl,
            epsilon_prior=-rep,
            rep=rep,
            rc_distance=rcd,
            epsilon_0=e0,
        )
        dE = self._s(e0, fl) * np.log(prc / p)
        assert dE > self.EPS_MIN
        assert abs(-res.iloc[0]["epsilon"] - (rep + dE * rcd**12)) < 1e-18

    def test_contact_below_md_threshold_not_learned(self):
        """A contact below md_threshold keeps its prior values and learned=0."""
        res = self._run(
            probability=0.05, rc_probability=0.01, md_threshold=0.1, p_floor=0.1, epsilon_prior=0.05, sigma_prior=0.35
        )
        assert len(res) == 1
        assert res.iloc[0]["learned"] == 0
        assert abs(res.iloc[0]["epsilon"] - 0.05) < 1e-10

    def test_binary_training(self):
        """Static (binary) training: md_threshold = 1, p_floor = p_floor_max; p = 1 contacts are learned
        and gain eps0 - eps_min over the prior (capped at eps0)."""
        res = self._run(
            probability=1.0, rc_probability=1e-4, md_threshold=1.0, p_floor=0.5, epsilon_prior=0.1, epsilon_0=0.3
        )
        assert res.iloc[0]["learned"] == 1
        assert abs(res.iloc[0]["epsilon"] - 0.3) < 1e-12
        res = self._run(
            probability=1.0,
            rc_probability=1e-4,
            md_threshold=1.0,
            p_floor=0.5,
            epsilon_prior=-1e-6,
            rep=1e-6,
            epsilon_0=0.3,
        )
        assert abs(res.iloc[0]["epsilon"] - (0.3 - self.EPS_MIN)) < 1e-12

    def test_epsilon_0_at_epsilon_min_returns_prior(self):
        """eps0 -> eps_min: s = 0, every contact keeps its prior epsilon."""
        res = self._run(
            probability=0.9,
            rc_probability=1e-5,
            md_threshold=1e-3,
            p_floor=1e-3,
            epsilon_prior=0.12,
            epsilon_0=self.EPS_MIN,
        )
        assert abs(res.iloc[0]["epsilon"] - 0.12) < 1e-12

    def test_zero_epsilon_rows_dropped(self):
        """Rows where epsilon remains exactly 0 after processing should be dropped."""
        res = self._run(probability=0.05, md_threshold=0.1, p_floor=0.1, epsilon_prior=0.0, sigma_prior=0.35)
        assert len(res) == 0

    def test_repulsive_sigma_consistency(self):
        """For repulsive contacts, sigma must satisfy: epsilon = -(sigma * 2^(1/6))^12."""
        res = self._run(
            probability=0.002, rc_probability=0.5, md_threshold=1e-3, p_floor=1e-3, epsilon_prior=-1e-6, rep=1e-6
        )
        row = res.iloc[0]
        assert row["epsilon"] < 0
        expected_sigma = (-row["epsilon"]) ** (1 / 12) / (2 ** (1 / 6))
        assert abs(row["sigma"] - expected_sigma) < 1e-10


# ===========================================================================
# contacts.initialize_molecular_contacts
# ===========================================================================


class TestReweightingScale:
    """Default rule: E = epsilon_0 added on top of the prior, no cap; epsilon_min is only the attractive threshold."""

    EPS_MIN = 0.07

    @pytest.fixture(autouse=True)
    def load_module(self, stub_deps):
        from multiego.lj import set_sig_epsilon

        self.set_sig_epsilon = set_sig_epsilon

    def _run(self, args=None, **kw):
        return self.set_sig_epsilon(_lj_row(**kw).copy(), args or _make_args())

    def test_default_scale_is_epsilon0(self):
        p, prc, fl, e0 = 0.2, 0.01, 0.001, 0.3
        res = self._run(probability=p, rc_probability=prc, md_threshold=fl, p_floor=fl, epsilon_0=e0)
        assert abs(res.iloc[0]["epsilon"] - e0 * np.log(p / prc) / abs(np.log(fl))) < 1e-12

    def test_largest_addition_is_epsilon0(self):
        fl, e0 = 0.001, 0.3
        res = self._run(
            probability=1.0, rc_probability=0.0, md_threshold=fl, p_floor=fl, epsilon_0=e0, epsilon_prior=0.1
        )
        assert abs(res.iloc[0]["epsilon"] - (0.1 + e0)) < 1e-12

    def test_no_cap_by_default(self):
        """The previous rule caps this pair at eps_train; the default does not."""
        kw = dict(
            probability=0.01, rc_probability=1e-6, md_threshold=5e-4, p_floor=5e-4, epsilon_prior=0.1, epsilon_0=0.28
        )
        e_lin = 0.1 + 0.28 * np.log(0.01 / 5e-4) / abs(np.log(5e-4))
        assert abs(self._run(**kw).iloc[0]["epsilon"] - e_lin) < 1e-12
        capped = self._run(_make_args(train_cap=True), **kw).iloc[0]["epsilon"]
        assert capped < e_lin - 1e-6

    def test_legacy_scale(self):
        p, prc, fl, e0 = 0.2, 0.01, 0.001, 0.3
        res = self._run(
            _make_args(scale="epsilon0_minus_min"),
            probability=p,
            rc_probability=prc,
            md_threshold=fl,
            p_floor=fl,
            epsilon_0=e0,
        )
        assert abs(res.iloc[0]["epsilon"] - (e0 - self.EPS_MIN) * np.log(p / prc) / abs(np.log(fl))) < 1e-12

    def test_epsilon_min_is_attractive_threshold(self):
        """A prior-repulsive pair whose eps_lin stays below epsilon_min keeps the prior."""
        fl, e0 = 0.001, 0.3
        p = 0.01 * np.exp(0.05 / (e0 / abs(np.log(fl))))  # eps_lin = 0.05
        res = self._run(
            probability=p, rc_probability=0.01, md_threshold=fl, p_floor=fl, epsilon_0=e0, epsilon_prior=-2e-6
        )
        assert res.iloc[0]["learned"] == 0

    def test_unknown_scale_raises(self):
        with pytest.raises(ValueError, match="scale"):
            self._run(_make_args(scale="bogus"))


class TestTemperatureScale:
    """scale temperature: E = kB T / max(n_eff, 1) per contact; everything else as for the epsilon scales."""

    EPS_MIN = 0.07
    KB = 0.0083144626

    @pytest.fixture(autouse=True)
    def load_module(self, stub_deps):
        from multiego.lj import set_sig_epsilon, compute_n_eff, suggest_epsilon

        self.set_sig_epsilon = set_sig_epsilon
        self.compute_n_eff = compute_n_eff
        self.suggest_epsilon = suggest_epsilon

    def _row_T(self, T, n_eff, **kw):
        row = _lj_row(epsilon_0=np.nan, **kw)
        row["temperature"] = T
        row["n_eff"] = n_eff
        return row

    def test_attractive_uses_kT_over_neff(self):
        p, prc, fl, T, n = 0.4, 0.01, 1e-3, 300.0, 2.0
        row = self._row_T(T, n, probability=p, rc_probability=prc, md_threshold=fl, p_floor=fl, distance=0.38)
        res = self.set_sig_epsilon(row, _make_args(scale="temperature"))
        e = self.KB * T / n * np.log(p / prc) / abs(np.log(fl))
        assert res.iloc[0]["learned"] == 1
        assert abs(res.iloc[0]["epsilon"] - e) < 1e-12
        assert abs(res.iloc[0]["sigma"] - 0.38 / 2 ** (1 / 6)) < 1e-10

    def test_same_as_epsilon0_with_epsilon_kT_over_neff(self):
        """For one contact the temperature scale equals scale epsilon0 with epsilon = kB T / n_eff."""
        T, n, fl = 310.0, 3.0, 1e-3
        kw = dict(probability=0.3, rc_probability=0.02, md_threshold=fl, p_floor=fl, epsilon_prior=0.05)
        res_T = self.set_sig_epsilon(self._row_T(T, n, **kw), _make_args(scale="temperature"))
        res_e = self.set_sig_epsilon(_lj_row(epsilon_0=self.KB * T / n, **kw), _make_args(scale="epsilon0"))
        assert abs(res_T.iloc[0]["epsilon"] - res_e.iloc[0]["epsilon"]) < 1e-12

    def test_max_gain_is_kT_over_neff(self):
        fl, T, n = 1e-3, 300.0, 4.0
        row = self._row_T(T, n, probability=1.0, rc_probability=0.0, md_threshold=fl, p_floor=fl, epsilon_prior=0.1)
        res = self.set_sig_epsilon(row, _make_args(scale="temperature"))
        assert abs(res.iloc[0]["epsilon"] - (0.1 + self.KB * T / n)) < 1e-12

    def test_neff_floored_at_one(self):
        fl, T = 1e-3, 300.0
        kw = dict(probability=1.0, rc_probability=0.0, md_threshold=fl, p_floor=fl)
        res = self.set_sig_epsilon(self._row_T(T, 0.3, **kw), _make_args(scale="temperature"))
        assert abs(res.iloc[0]["epsilon"] - self.KB * T) < 1e-12

    def test_harder_wall_uses_temperature_scale(self):
        fl, T, n = 1e-3, 300.0, 1.0
        kw = dict(probability=0.002, rc_probability=0.5, md_threshold=fl, p_floor=fl, epsilon_prior=-1e-6, rep=2e-6)
        res = self.set_sig_epsilon(self._row_T(T, n, rc_distance=0.4, **kw), _make_args(scale="temperature"))
        dE = self.KB * T / n * np.log(0.5 / 0.002) / abs(np.log(fl))
        assert abs(res.iloc[0]["epsilon"] + (2e-6 + dE * 0.4**12)) < 1e-15

    def test_band_promotion_with_temperature(self):
        """band_promotion acts on eps_lin from the temperature scale: a band contact alone is promoted."""
        fl, T, n = 1e-3, 300.0, 10.0
        s = self.KB * T / n / abs(np.log(fl))
        row = self._row_T(T, n, probability=0.3, rc_probability=0.3 * np.exp(-0.05 / s), md_threshold=fl, p_floor=fl)
        row["epsilon_prior"] = -2e-6
        off = self.set_sig_epsilon(row.copy(), _make_args(scale="temperature"))
        on = self.set_sig_epsilon(row.copy(), _make_args(scale="temperature", band_promotion=True))
        assert (off["learned"] == 0).all()
        assert on.iloc[0]["learned"] == 1 and abs(on.iloc[0]["epsilon"] - self.EPS_MIN) < 1e-9

    def test_suggest_epsilon(self):
        df = pd.DataFrame(
            {
                "reference": ["ref"] * 3,
                "temperature": [300.0] * 3,
                "n_eff": [2.0, 4.0, 0.5],
                "probability": [0.5, 0.5, 1e-4],
                "md_threshold": [1e-3] * 3,
            }
        )
        out = self.suggest_epsilon(df)
        assert f"{self.KB * 300 / 3.0:.4f}" in out  # mean over learned contacts: (2 + 4) / 2
        assert "2 contacts" in out

    def test_compute_n_eff_nesting(self):
        """One residue pair, three atom pairs: n_eff = sum p / max p, prior and training weighted by p_R."""
        df = pd.DataFrame(
            {
                "ai": ["CA_P_1", "CB_P_1", "N_P_1", "CA_P_2"],
                "aj": ["CA_P_5", "CB_P_5", "O_P_5", "CA_P_7"],
                "molecule_name_ai": ["1_P"] * 4,
                "molecule_name_aj": ["1_P"] * 4,
                "same_chain": [True] * 4,
                "source": ["md"] * 4,
                "reference": ["ref"] * 4,
                "probability": [0.4, 0.3, 0.1, 0.2],
                "rc_probability": [0.2, 0.1, 0.0, 0.0],
                "md_threshold": [0.05] * 4,
                "learned": [True] * 4,
            }
        )
        n = self.compute_n_eff(df)
        n_md, n_rc = (0.4 + 0.3 + 0.1) / 0.4, (0.2 + 0.1) / 0.2
        expected = (0.2 * n_rc + 0.4 * n_md) / (0.2 + 0.4)
        assert np.allclose(n[:3], expected)
        assert np.isclose(n[3], 1.0)


class TestLogit:
    """logit: change = logit(p*_MD) - logit(p*_RC), p* = max(p, t)(1 - t), s = E / |logit(t_RC)|."""

    EPS_MIN = 0.07

    @pytest.fixture(autouse=True)
    def load_module(self, stub_deps):
        from multiego.lj import set_sig_epsilon, logit_change

        self.set_sig_epsilon = set_sig_epsilon
        self.logit_change = logit_change

    @staticmethod
    def _lg(q):
        return np.log(q / (1 - q))

    def _row(self, t_rc=None, **kw):
        row = _lj_row(**kw)
        row["p_floor_rc"] = row["p_floor"] if t_rc is None else t_rc
        return row

    def test_logit_change_finite_at_0_and_1(self):
        t = 1e-3
        top = self.logit_change(1.0, 0.0, t, t)
        assert np.isfinite(top)
        assert np.isclose(top, self._lg(1 - t) - self._lg(t * (1 - t)))
        assert np.isclose(self.logit_change(0.3, 0.3, t, t), 0.0)

    def test_logit_change_uses_separate_thresholds(self):
        tm, tr = 4e-3, 2e-4
        x = self.logit_change(0.5, 1e-5, tm, tr)
        assert np.isclose(x, self._lg(0.5 * (1 - tm)) - self._lg(tr * (1 - tr)))

    def test_off_by_default(self):
        """Without the flag the log ratio is used."""
        kw = dict(probability=0.9, rc_probability=0.01, md_threshold=1e-3, p_floor=1e-3, epsilon_0=0.3)
        res = self.set_sig_epsilon(self._row(**kw), _make_args())
        assert abs(res.iloc[0]["epsilon"] - 0.3 * np.log(0.9 / 0.01) / abs(np.log(1e-3))) < 1e-12

    def test_log_ratio_uses_reference_threshold(self):
        """Log ratio with t_RC != t_MD (p_rc_th): P = max(p_RC, t_RC), s = E / |ln t_RC|."""
        tm, tr = 1e-3, 1e-5
        kw = dict(probability=0.9, rc_probability=1e-4, md_threshold=tm, p_floor=tm, epsilon_0=0.3)
        res = self.set_sig_epsilon(self._row(t_rc=tr, **kw), _make_args())
        assert abs(res.iloc[0]["epsilon"] - 0.3 * np.log(0.9 / 1e-4) / abs(np.log(tr))) < 1e-12

    def test_without_p_floor_rc_column_uses_p_floor(self):
        kw = dict(probability=0.9, rc_probability=0.01, md_threshold=1e-3, p_floor=1e-3, epsilon_0=0.3)
        res = self.set_sig_epsilon(_lj_row(**kw), _make_args())
        assert abs(res.iloc[0]["epsilon"] - 0.3 * np.log(0.9 / 0.01) / abs(np.log(1e-3))) < 1e-12

    def test_attractive_logit_rule(self):
        tm, tr, e0 = 1e-3, 5e-4, 0.3
        kw = dict(probability=0.9, rc_probability=0.01, md_threshold=tm, p_floor=tm, epsilon_0=e0, epsilon_prior=0.02)
        res = self.set_sig_epsilon(self._row(t_rc=tr, **kw), _make_args(logit=True))
        change = self._lg(0.9 * (1 - tm)) - self._lg(0.01 * (1 - tr))
        assert abs(res.iloc[0]["epsilon"] - (0.02 + e0 * change / abs(self._lg(tr)))) < 1e-12

    def test_rare_contacts_match_log_ratio(self):
        """For p << 1 and equal thresholds the logit rule equals the log-ratio rule."""
        t = 1e-3
        kw = dict(probability=0.02, rc_probability=0.002, md_threshold=t, p_floor=t, epsilon_0=0.3)
        a = self.set_sig_epsilon(self._row(**kw), _make_args()).iloc[0]["epsilon"]
        b = self.set_sig_epsilon(self._row(**kw), _make_args(logit=True)).iloc[0]["epsilon"]
        assert abs(a - b) / a < 0.03

    def test_half_to_always_gains_about_E(self):
        t = 1e-3
        kw = dict(probability=1.0, rc_probability=0.5, md_threshold=t, p_floor=t, epsilon_0=0.3)
        res = self.set_sig_epsilon(self._row(**kw), _make_args(logit=True))
        assert abs(res.iloc[0]["epsilon"] - 0.3) < 1e-3

    def test_harder_wall_uses_logit_change(self):
        t = 1e-3
        kw = dict(
            probability=0.002,
            rc_probability=0.9,
            md_threshold=t,
            p_floor=t,
            epsilon_prior=-1e-6,
            rep=2e-6,
            rc_distance=0.4,
            epsilon_0=0.3,
        )
        res = self.set_sig_epsilon(self._row(**kw), _make_args(logit=True))
        dE = -0.3 * (self._lg(0.002 * (1 - t)) - self._lg(0.9 * (1 - t))) / abs(self._lg(t))
        assert abs(res.iloc[0]["epsilon"] + (2e-6 + dE * 0.4**12)) < 1e-15

    def test_logit_with_temperature_and_band(self):
        """logit combines with scale temperature and band_promotion without errors."""
        t = 1e-3
        row = self._row(probability=0.3, rc_probability=0.25, md_threshold=t, p_floor=t, epsilon_0=np.nan)
        row["epsilon_prior"] = -2e-6
        row["temperature"], row["n_eff"] = 300.0, 10.0
        res = self.set_sig_epsilon(row, _make_args(scale="temperature", logit=True, band_promotion=True))
        assert len(res) == 1 and res.iloc[0]["learned"] == 1 and abs(res.iloc[0]["epsilon"] - self.EPS_MIN) < 1e-9


class TestHbondLearn:
    """hbond_learn fixed: attractive backbone H-O, N-O, C-H keep the prior sigma; epsilon learned as usual."""

    R6 = 2 ** (1 / 6)

    @pytest.fixture(autouse=True)
    def load_module(self, stub_deps):
        from multiego.lj import set_sig_epsilon, hbond_triplet_mask

        self.set_sig_epsilon = set_sig_epsilon
        self.mask = hbond_triplet_mask

    def _row(self, ai, aj, **kw):
        base = dict(probability=0.9, rc_probability=0.01, md_threshold=1e-3, p_floor=1e-3, distance=0.17)
        base.update(kw)
        row = _lj_row(**base)
        row["ai"], row["aj"] = ai, aj
        return row

    def test_mask(self):
        df = pd.concat(
            [
                self._row("H_P_5", "O_P_1"),
                self._row("O_P_1", "N_P_5"),
                self._row("C_P_1", "H_P_5"),
                self._row("H_P_5", "O1_P_9"),
                self._row("CA_P_1", "O_P_5"),
                self._row("H_P_5", "H_P_9"),
                self._row("N_P_5", "C_P_1"),
            ],
            ignore_index=True,
        )
        assert self.mask(df).tolist() == [True, True, True, True, False, False, False]

    def test_default_learns_distance(self):
        res = self.set_sig_epsilon(
            self._row("H_P_5", "O_P_1", epsilon_prior=0.15, sigma_prior=0.19 / self.R6), _make_args()
        )
        assert abs(res.iloc[0]["sigma"] - 0.17 / self.R6) < 1e-12

    def test_fixed_keeps_prior_sigma_and_learns_epsilon(self):
        kw = dict(epsilon_prior=0.15, sigma_prior=0.19 / self.R6)
        a = self.set_sig_epsilon(self._row("H_P_5", "O_P_1", **kw), _make_args()).iloc[0]
        b = self.set_sig_epsilon(self._row("H_P_5", "O_P_1", **kw), _make_args(hbond_learn="fixed")).iloc[0]
        assert abs(b["sigma"] - 0.19 / self.R6) < 1e-12
        assert b["epsilon"] == a["epsilon"] and b["learned"] == 1

    def test_fixed_falls_back_to_mg_sigma(self):
        row = self._row("C_P_1", "H_P_5", epsilon_prior=-1e-7, sigma_prior=0.1, mg_epsilon=1.7, mg_sigma=0.30 / self.R6)
        res = self.set_sig_epsilon(row, _make_args(hbond_learn="fixed"))
        assert res.iloc[0]["epsilon"] > 0 and abs(res.iloc[0]["sigma"] - 0.30 / self.R6) < 1e-12

    def test_fixed_without_attractive_prior_learns_distance(self):
        row = self._row("N_P_5", "O_P_1", epsilon_prior=-1e-7, sigma_prior=0.1, mg_epsilon=-1e-7, mg_sigma=0.1)
        res = self.set_sig_epsilon(row, _make_args(hbond_learn="fixed"))
        assert res.iloc[0]["epsilon"] > 0 and abs(res.iloc[0]["sigma"] - 0.17 / self.R6) < 1e-12

    def test_fixed_leaves_other_pairs(self):
        row = self._row("CA_P_1", "O_P_5", epsilon_prior=0.15, sigma_prior=0.35)
        res = self.set_sig_epsilon(row, _make_args(hbond_learn="fixed"))
        assert abs(res.iloc[0]["sigma"] - 0.17 / self.R6) < 1e-12


class TestBandPromotion:
    """band_promotion: contacts with 0 < eps_lin <= epsilon_min promoted to epsilon_min down to eps_t."""

    EPS_MIN = 0.07

    @pytest.fixture(autouse=True)
    def load_module(self, stub_deps):
        from multiego.lj import set_sig_epsilon

        self.set_sig_epsilon = set_sig_epsilon

    def _rows(self, targets, weights, fl=1e-3, e0=0.3):
        """Prior-repulsive rows with eps_lin = targets (scale epsilon0) and p_MD = weights."""
        s = e0 / abs(np.log(fl))
        rows = []
        for e, w in zip(targets, weights):
            r = _lj_row(
                probability=w,
                rc_probability=w * np.exp(-e / s),
                md_threshold=fl,
                p_floor=fl,
                epsilon_prior=-2e-6,
                epsilon_0=e0,
            )
            rows.append(r)
        return pd.concat(rows, ignore_index=True)

    def _expected(self, targets, weights):
        e, w = np.array(targets), np.array(weights)
        order = np.argsort(-e)
        k = min(np.searchsorted(np.cumsum(w[order] * self.EPS_MIN), (w * e).sum()), len(e) - 1)
        return e >= e[order][k]

    def test_off_by_default(self):
        res = self.set_sig_epsilon(self._rows([0.06, 0.04, 0.02], [0.3, 0.3, 0.3]), _make_args())
        assert (res["learned"] == 0).all()

    def test_promotion_matches_threshold_and_keeps_weighted_energy(self):
        targets, weights = [0.065, 0.05, 0.03, 0.02, 0.01], [0.4, 0.3, 0.5, 0.2, 0.6]
        res = self.set_sig_epsilon(self._rows(targets, weights), _make_args(band_promotion=True))
        promoted = (res["learned"] == 1).to_numpy()
        assert (promoted == self._expected(targets, weights)).all()
        assert np.allclose(res.loc[promoted, "epsilon"], self.EPS_MIN, rtol=1e-6)
        w, e = np.array(weights), np.array(targets)
        # promoted weighted energy reaches the band's, and dropping the last promoted pair would fall short
        assert (w[promoted] * self.EPS_MIN).sum() >= (w * e).sum() - 1e-12

    def test_attractive_and_walls_unaffected(self):
        """Pairs above epsilon_min and depleted pairs are treated as without the flag."""
        fl, e0 = 1e-3, 0.3
        rows = pd.concat(
            [
                _lj_row(probability=0.5, rc_probability=0.001, md_threshold=fl, p_floor=fl, epsilon_0=e0),
                _lj_row(
                    probability=0.002, rc_probability=0.5, md_threshold=fl, p_floor=fl, epsilon_prior=0.1, epsilon_0=e0
                ),
            ],
            ignore_index=True,
        )
        a = self.set_sig_epsilon(rows.copy(), _make_args())
        b = self.set_sig_epsilon(rows.copy(), _make_args(band_promotion=True))
        assert np.allclose(a["epsilon"].to_numpy(), b["epsilon"].to_numpy())


class TestInitializeMolecularContacts:

    @pytest.fixture(autouse=True)
    def load_module(self, stub_deps):
        from multiego.contacts import initialize_molecular_contacts

        self.func = initialize_molecular_contacts

    def _make_contact_matrix(self, probabilities, learned=None):
        n = len(probabilities)
        if learned is None:
            learned = [True] * n
        return pd.DataFrame({"probability": probabilities, "learned": learned, "cutoff": [0.75] * n})

    def _make_prior_matrix(self, epsilon_prior_values, rc_learned=None):
        n = len(epsilon_prior_values)
        if rc_learned is None:
            rc_learned = [True] * n
        return pd.DataFrame({"epsilon_prior": epsilon_prior_values, "rc_learned": rc_learned})

    def test_md_threshold_from_p_to_learn(self, monkeypatch):
        """md_threshold should be the smallest probability that covers p_to_learn
        of the cumulative sum.

        Sorted probs: [0.9, 0.5, 0.3, 0.1], norm=1.8.
        cumsum/norm:  [0.5, 0.78, 0.94, 1.0].
        First index > 0.9 is 2, so md_threshold = 0.3.
        """
        import types
        import multiego.contacts as _contacts

        monkeypatch.setattr(
            _contacts,
            "config",
            types.SimpleNamespace(
                epsilon_min=0.07,
                p_to_learn=0.9,
                learn_tolerance=0.01,
                max_bond_separation=5,
                bond14_separation=3,
                p_floor_max=0.5,
            ),
        )
        probs = [0.9, 0.5, 0.3, 0.1]
        result = self.func(
            self._make_contact_matrix(probs),
            self._make_prior_matrix([0.0] * 4),
            _make_args(),
            {"reference": "ref", "epsilon": 0.3},
        )
        assert abs(result["md_threshold"].iloc[0] - 0.3) < 1e-10

    def test_zero_norm_gives_threshold_one(self):
        """When no contacts are learned, norm=0 and md_threshold should be 1."""
        result = self.func(
            self._make_contact_matrix([0.5, 0.3]),
            self._make_prior_matrix([0.0, 0.0], rc_learned=[False, False]),
            _make_args(),
            {"reference": "ref", "epsilon": 0.3},
        )
        assert result["md_threshold"].iloc[0] == 1

    def test_epsilon_0_set_from_reference(self):
        result = self.func(
            self._make_contact_matrix([0.9]),
            self._make_prior_matrix([0.0]),
            _make_args(),
            {"reference": "ref", "epsilon": 0.25},
        )
        assert result["epsilon_0"].iloc[0] == 0.25
        assert np.isnan(result["temperature"].iloc[0])

    def test_temperature_set_from_reference(self):
        result = self.func(
            self._make_contact_matrix([0.9]),
            self._make_prior_matrix([0.0]),
            _make_args(),
            {"reference": "ref", "temperature": 300.0},
        )
        assert result["temperature"].iloc[0] == 300.0
        assert np.isnan(result["epsilon_0"].iloc[0])

    def test_p_floor_rc_from_reference(self):
        """p_floor_rc: the cumulative rule on rc_probability over the learned pairs, capped at p_floor_max."""
        prior = self._make_prior_matrix([0.0, 0.0, 0.0, 0.0])
        prior["rc_probability"] = [0.4, 0.2, 0.1, 0.05]
        result = self.func(
            self._make_contact_matrix([0.9, 0.5, 0.3, 0.1]),
            prior,
            _make_args(p_rc_th=True),
            {"reference": "ref", "epsilon": 0.3},
        )
        assert result["p_floor_rc"].iloc[0] == 0.05  # cumsum / norm = 0.53, 0.8, 0.93, 1 > p_to_learn at 0.05

    def test_p_floor_rc_is_p_floor_without_flag(self):
        prior = self._make_prior_matrix([0.0, 0.0, 0.0, 0.0])
        prior["rc_probability"] = [0.4, 0.2, 0.1, 0.05]
        result = self.func(
            self._make_contact_matrix([0.9, 0.5, 0.3, 0.1]), prior, _make_args(), {"reference": "ref", "epsilon": 0.3}
        )
        assert (result["p_floor_rc"] == result["p_floor"]).all()

    def test_p_floor_rc_all_zero_falls_back_to_md_threshold(self):
        prior = self._make_prior_matrix([0.0, 0.0, 0.0, 0.0])
        prior["rc_probability"] = [0.0, 0.0, 0.0, 0.0]
        result = self.func(
            self._make_contact_matrix([0.9, 0.5, 0.3, 0.1]),
            prior,
            _make_args(p_rc_th=True),
            {"reference": "ref", "epsilon": 0.3},
        )
        assert (result["p_floor_rc"] == result["p_floor"]).all()

    def test_p_floor_is_md_threshold(self):
        """p_floor = md_threshold when md_threshold < p_floor_max."""
        result = self.func(
            self._make_contact_matrix([0.9, 0.5, 0.3, 0.1]),
            self._make_prior_matrix([0.0] * 4),
            _make_args(),
            {"reference": "ref", "epsilon": 0.3},
        )
        assert result["p_floor"].iloc[0] == result["md_threshold"].iloc[0]

    def test_p_floor_capped_for_binary_training(self):
        """A binary training gives md_threshold = 1; p_floor is capped at p_floor_max."""
        from multiego.model_config import config

        result = self.func(
            self._make_contact_matrix([1.0, 1.0, 0.0]),
            self._make_prior_matrix([0.0] * 3),
            _make_args(),
            {"reference": "ref", "epsilon": 0.3},
        )
        assert result["md_threshold"].iloc[0] == 1.0
        assert result["p_floor"].iloc[0] == config.p_floor_max

    def test_reference_name_set(self):
        result = self.func(
            self._make_contact_matrix([0.5]),
            self._make_prior_matrix([0.0]),
            _make_args(),
            {"reference": "my_reference", "epsilon": 0.3},
        )
        assert result["reference"].iloc[0] == "my_reference"


# ===========================================================================
# contacts._path_to_matrix_name
# ===========================================================================


class TestPathToMatrixName:

    @pytest.fixture(autouse=True)
    def load_module(self, stub_deps):
        from multiego.contacts import _path_to_matrix_name

        self.func = _path_to_matrix_name

    def test_ndx_extension(self):
        assert self.func("/root/inputs/GB1/reference/intramat_1_1.ndx", "/root/inputs") == "GB1_reference_intramat_1_1"

    def test_ndx_gz_extension(self):
        assert (
            self.func("/root/inputs/GB1/reference/intramat_1_1.ndx.gz", "/root/inputs") == "GB1_reference_intramat_1_1"
        )

    def test_h5_extension(self):
        assert (
            self.func("/root/inputs/GB1/reference/intramat_1_1.ndx.h5", "/root/inputs") == "GB1_reference_intramat_1_1"
        )

    def test_intermat(self):
        assert self.func("/root/inputs/GB1/reference/intermat_1_2.ndx", "/root/inputs") == "GB1_reference_intermat_1_2"


# ===========================================================================
# contacts.check_intra_domain_complementarity
# ===========================================================================


class TestCheckIntraDomainComplementarity:

    @pytest.fixture(autouse=True)
    def load_module(self, stub_deps):
        from multiego.contacts import check_intra_domain_complementarity

        self.func = check_intra_domain_complementarity

    def test_complementary_flags_pass(self):
        """Two references covering non-overlapping atoms should not raise."""
        matrices = {
            "sysA_ref1_intramat_1_1": pd.DataFrame({"rc_learned": [True, False, False]}),
            "sysB_ref2_intramat_1_1": pd.DataFrame({"rc_learned": [False, True, False]}),
        }
        self.func(matrices)

    def test_overlapping_flags_raise(self):
        """Two references both claiming the same atom should raise ValueError."""
        matrices = {
            "sysA_ref1_intramat_1_1": pd.DataFrame({"rc_learned": [True, False]}),
            "sysB_ref2_intramat_1_1": pd.DataFrame({"rc_learned": [True, False]}),
        }
        with pytest.raises(ValueError, match="complementarity"):
            self.func(matrices)

    def test_single_reference_always_passes(self):
        """A single reference matrix can never violate complementarity."""
        matrices = {
            "sysA_ref1_intramat_1_1": pd.DataFrame({"rc_learned": [True, True, True]}),
        }
        self.func(matrices)


# ===========================================================================
# pairs.generate_bond_exclusions
# ===========================================================================


class TestGenerateBondExclusions:

    @pytest.fixture(autouse=True)
    def load_module(self, stub_deps):
        from multiego.pairs import generate_bond_exclusions

        self.func = generate_bond_exclusions

    def _linear_topology(self, n):
        return pd.DataFrame({"number": [str(i) for i in range(1, n + 1)]})

    def _linear_bonds(self, n):
        return [(str(i), str(i + 1)) for i in range(1, n)]

    def test_beyond_max_not_excluded(self):
        """Atoms more than max_bond_separation (5) bonds apart should not appear."""
        nth = self.func(self._linear_topology(8), self._linear_bonds(8))
        assert (1, 7) not in nth

    def test_nth_bonds_includes_up_to_max(self):
        """nth_bonds should cover atoms up to max_bond_separation bonds away."""
        nth = self.func(self._linear_topology(7), self._linear_bonds(7))
        assert (1, 6) in nth
        assert (6, 1) in nth


# ===========================================================================
# mg.generate_MG_LJ_pairs_rep
# ===========================================================================


class TestGenerateMGLJPairsRep:

    @pytest.fixture(autouse=True)
    def load_module(self, stub_deps):
        from multiego.mg import generate_MG_LJ_pairs_rep

        self.func = generate_MG_LJ_pairs_rep

    def test_self_pairs_when_equal_lists(self):
        rc_c12 = {"A_mol_1": 1e-6, "A_mol_2": 2e-6}
        result = self.func(["A_mol_1", "A_mol_2"], ["A_mol_1", "A_mol_2"], rc_c12)
        assert len(result) == 4

    def test_cross_pairs_when_different_lists(self):
        rc_c12 = {"O_mol_1": 1e-6, "N_mol_1": 2e-6}
        result = self.func(["O_mol_1"], ["N_mol_1"], rc_c12)
        pairs = set(zip(result["ai"], result["aj"]))
        assert ("O_mol_1", "N_mol_1") in pairs
        assert ("N_mol_1", "O_mol_1") in pairs

    def test_repulsive_epsilon_negative(self):
        rc_c12 = {"A_mol_1": 1e-6}
        result = self.func(["A_mol_1"], ["A_mol_1"], rc_c12)
        assert (result["epsilon"] < 0).all()

    def test_c6_is_zero(self):
        rc_c12 = {"A_mol_1": 1e-6}
        result = self.func(["A_mol_1"], ["A_mol_1"], rc_c12)
        assert (result["c6"] == 0.0).all()

    def test_fixed_c12_rep(self):
        rc_c12 = {"A_mol_1": 1e-6, "B_mol_1": 2e-6}
        result = self.func(["A_mol_1"], ["B_mol_1"], rc_c12, c12_rep=5e-7)
        assert (result["c12"] == 5e-7).all()

    def test_geometric_mean_c12_when_not_fixed(self):
        c12_a, c12_b = 1e-6, 4e-6
        rc_c12 = {"A_mol_1": c12_a, "B_mol_1": c12_b}
        result = self.func(["A_mol_1"], ["B_mol_1"], rc_c12)
        expected = np.sqrt(c12_a * c12_b)
        assert all(abs(v - expected) < 1e-15 for v in result["c12"])

    def test_sigma_consistent_with_c12(self):
        rc_c12 = {"A_mol_1": 1e-6}
        result = self.func(["A_mol_1"], ["A_mol_1"], rc_c12)
        for _, row in result.iterrows():
            expected_sigma = row["c12"] ** (1 / 12) / 2 ** (1 / 6)
            assert abs(row["sigma"] - expected_sigma) < 1e-12


# ===========================================================================
# mg.generate_MG_LJ_pairs_attr
# ===========================================================================


class TestGenerateMGLJPairsAttr:

    @pytest.fixture(autouse=True)
    def load_module(self, stub_deps):
        from multiego.mg import generate_MG_LJ_pairs_attr

        self.func = generate_MG_LJ_pairs_attr

    def test_attractive_epsilon_positive(self):
        mg_c12 = {"A_mol_1": 1e-5}
        mg_c6 = {"A_mol_1": 1e-3}
        result = self.func(["A_mol_1"], ["A_mol_1"], mg_c12, mg_c6, epsilon=0.1)
        assert (result["epsilon"] > 0).all()

    def test_c6_c12_lj_formula(self):
        mg_c12 = {"A_mol_1": 1e-5}
        mg_c6 = {"A_mol_1": 1e-3}
        eps = 0.1
        result = self.func(["A_mol_1"], ["A_mol_1"], mg_c12, mg_c6, epsilon=eps)
        for _, row in result.iterrows():
            assert abs(row["c6"] - 4 * eps * row["sigma"] ** 6) < 1e-15
            assert abs(row["c12"] - 4 * eps * row["sigma"] ** 12) < 1e-15

    def test_sigma_only_raises(self):
        with pytest.raises(ValueError):
            self.func(["A_mol_1"], ["A_mol_1"], {}, {}, epsilon=None, sigma=0.35)

    def test_sigma_from_combination_rules(self):
        c12_val, c6_val = 1e-5, 1e-3
        mg_c12 = {"A_mol_1": c12_val}
        mg_c6 = {"A_mol_1": c6_val}
        result = self.func(["A_mol_1"], ["A_mol_1"], mg_c12, mg_c6, epsilon=0.1)
        expected_sigma = (c12_val / c6_val) ** (1 / 6)
        assert abs(result.iloc[0]["sigma"] - expected_sigma) < 1e-12


# ===========================================================================
# arguments.validate_args
# ===========================================================================


class TestValidateArgs:

    @pytest.fixture(autouse=True)
    def load_module(self, stub_deps):
        # Give the io stub the specific attribute validate_args needs
        stub_deps["multiego.fileio"].read_custom_c12_parameters = lambda path: pd.DataFrame(
            {"name": ["CH2"], "c12": [1e-5]}
        )
        from multiego.arguments import validate_args

        self.validate = validate_args

    def _valid_ref(self):
        return {"matrix": "intramat_1_1", "epsilon": 0.3, "train": ["md_monomer"], "reference": "reference"}

    def test_valid_args_pass(self):
        self.validate(_make_args(system="GB1", egos="production", input_refs=[self._valid_ref()]))

    def test_temperature_scale_needs_temperature_not_epsilon(self):
        ref = {"matrix": "intramat_1_1", "epsilon": None, "temperature": 300.0, "train": ["md"], "reference": "r"}
        self.validate(_make_args(system="GB1", egos="production", scale="temperature", input_refs=[ref]))
        ref_no_T = dict(ref, temperature=None, epsilon=0.3)
        with pytest.raises(ValueError, match="temperature"):
            self.validate(_make_args(system="GB1", egos="production", scale="temperature", input_refs=[ref_no_T]))
        with pytest.raises(ValueError, match="positive"):
            self.validate(
                _make_args(
                    system="GB1", egos="production", scale="temperature", input_refs=[dict(ref, temperature=-1.0)]
                )
            )

    def test_unknown_hbond_learn_exits(self):
        with pytest.raises(ValueError, match="hbond_learn"):
            self.validate(
                _make_args(system="GB1", egos="production", hbond_learn="frozen", input_refs=[self._valid_ref()])
            )

    def test_epsilon_scale_still_needs_epsilon(self):
        ref = {"matrix": "intramat_1_1", "epsilon": None, "temperature": 300.0, "train": ["md"], "reference": "r"}
        with pytest.raises(ValueError, match="epsilon"):
            self.validate(_make_args(system="GB1", egos="production", input_refs=[ref]))

    def test_missing_system_exits(self):
        with pytest.raises(ValueError, match="No system name found"):
            self.validate(_make_args(system="", egos="production", input_refs=[]))

    def test_missing_egos_exits(self):
        with pytest.raises(ValueError, match="No egos mode found"):
            self.validate(_make_args(system="GB1", egos=None, input_refs=[]))

    def test_epsilon_below_epsilon_min_exits(self):
        """With the previous scale, ref epsilon below config.epsilon_min (0.07) must raise ValueError."""
        ref = self._valid_ref()
        ref["epsilon"] = 0.01  # below the default config.epsilon_min of 0.07
        with pytest.raises(ValueError, match="epsilon_min"):
            self.validate(_make_args(system="GB1", egos="production", input_refs=[ref], scale="epsilon0_minus_min"))

    def test_small_epsilon_allowed_with_default_scale(self):
        ref = self._valid_ref()
        ref["epsilon"] = 0.05
        self.validate(_make_args(system="GB1", egos="production", input_refs=[ref]))

    def test_nonpositive_epsilon_exits(self):
        ref = self._valid_ref()
        ref["epsilon"] = -0.1
        with pytest.raises(ValueError, match="positive"):
            self.validate(_make_args(system="GB1", egos="production", input_refs=[ref]))

    def test_unknown_scale_exits(self):
        with pytest.raises(ValueError, match="scale"):
            self.validate(_make_args(system="GB1", egos="production", input_refs=[self._valid_ref()], scale="bogus"))

    def test_missing_required_ref_key_raises(self):
        bad_ref = {"epsilon": 0.3, "train": ["md"], "reference": "ref"}
        with pytest.raises(ValueError, match="Missing required keys"):
            self.validate(_make_args(system="GB1", egos="production", input_refs=[bad_ref]))

    def test_symmetry_conflict_exits(self):
        with pytest.raises(ValueError, match="symmetry"):
            self.validate(
                _make_args(
                    system="GB1",
                    egos="production",
                    input_refs=[self._valid_ref()],
                    symmetry=["ARG NH1 NH2"],
                    symmetry_file="symmetry.dat",
                )
            )


# ===========================================================================
# model_config.ModelConfig
# ===========================================================================


class TestModelConfig:
    """Tests for ModelConfig.__post_init__ validation and default values."""

    @pytest.fixture(autouse=True)
    def import_model_config(self):
        # The module-scoped stub_deps fixture replaces multiego.model_config in
        # sys.modules for the whole file.  Load the real module directly from
        # its source file so the stub is bypassed entirely.
        import importlib.util
        import pathlib

        src = pathlib.Path(__file__).parent.parent / "src" / "multiego" / "model_config.py"
        spec = importlib.util.spec_from_file_location("_real_model_config", src)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.ModelConfig = mod.ModelConfig

    def test_defaults_are_valid(self):
        """Default construction must succeed without errors or warnings."""
        cfg = self.ModelConfig()
        assert cfg.max_bond_separation == 5
        assert cfg.bond14_separation == 3
        assert cfg.epsilon_min == 0.07
        assert cfg.p_to_learn == 0.9995
        assert cfg.learn_tolerance == 0.01

    def test_custom_values_accepted(self):
        cfg = self.ModelConfig(epsilon_min=0.05, p_to_learn=0.999, learn_tolerance=0.05)
        assert cfg.epsilon_min == 0.05
        assert cfg.p_to_learn == 0.999
        assert cfg.learn_tolerance == 0.05

    def test_epsilon_min_zero_raises(self):
        """epsilon_min = 0 must fail the assertion."""
        with pytest.raises(AssertionError):
            self.ModelConfig(epsilon_min=0.0)

    def test_epsilon_min_negative_raises(self):
        with pytest.raises(AssertionError):
            self.ModelConfig(epsilon_min=-0.1)

    def test_p_to_learn_zero_raises(self):
        with pytest.raises(AssertionError):
            self.ModelConfig(p_to_learn=0.0)

    def test_p_to_learn_above_one_raises(self):
        with pytest.raises(AssertionError):
            self.ModelConfig(p_to_learn=1.5)

    def test_p_to_learn_small_warns(self):
        """p_to_learn below 0.9 should emit a UserWarning."""
        with pytest.warns(UserWarning, match="p_to_learn"):
            self.ModelConfig(p_to_learn=0.5)

    def test_bond_separation_constraint(self):
        """max_bond_separation < bond14_separation must fail the assertion."""
        with pytest.raises(AssertionError):
            self.ModelConfig(max_bond_separation=2, bond14_separation=3)

    def test_frozen(self):
        """ModelConfig is frozen; attribute assignment must raise."""
        cfg = self.ModelConfig()
        with pytest.raises((AttributeError, TypeError)):
            cfg.epsilon_min = 0.1
