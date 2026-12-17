"""
distance_mode: which training distance (make_mat columns distance, distance_pmf, distance_pmf_window) is used
for the sigma of attractive pairs.
"""

import pandas as pd
import pytest

from multiego import arguments, contacts, fileio


def _matrix():
    return pd.DataFrame(
        {
            "distance": [0.18, 0.40, 0.50],
            "distance_pmf": [0.21, 0.45, 0.0],
            "distance_pmf_window": [0.205, 0.43, 0.0],
            "probability": [0.5, 0.2, 0.0],
        }
    )


def test_softmin_keeps_distance():
    m = contacts.select_train_distance(_matrix(), "softmin")
    assert m["distance"].tolist() == [0.18, 0.40, 0.50]


@pytest.mark.parametrize("mode,expected", [("pmf", [0.21, 0.45, 0.50]), ("pmf_window", [0.205, 0.43, 0.50])])
def test_pmf_modes_replace_distance(mode, expected):
    m = contacts.select_train_distance(_matrix(), mode)
    assert m["distance"].tolist() == pytest.approx(expected)  # a 0 PMF distance keeps the soft-min


def test_missing_column_is_an_error():
    with pytest.raises(ValueError, match="distance_pmf"):
        contacts.select_train_distance(_matrix().drop(columns=["distance_pmf"]), "pmf", "train/intramat_1_1.ndx")


def test_argument_default_and_choices():
    assert arguments.args_dict["--distance_mode"]["default"] == "softmin"
    assert arguments.args_dict["--distance_mode"]["choices"] == ["softmin", "pmf", "pmf_window"]


def _write(path, rows):
    with open(path, "w") as fh:
        for r in rows:
            fh.write(" ".join(str(x) for x in r) + "\n")


@pytest.mark.parametrize("extra", [False, True])
def test_text_matrix_columns(tmp_path, extra):
    base = ["molecule_name_ai", "ai", "molecule_name_aj", "aj", "distance", "probability", "cutoff", "learned"]
    rows = [[1, 1, 1, 2, 0.30, 0.5, 0.45, 1] + ([0.33, 0.32] if extra else [])]
    path = tmp_path / "intramat_1_1.ndx"
    _write(path, rows)
    cols = fileio.matrix_text_columns(str(path), base)
    assert cols == base + (["distance_pmf", "distance_pmf_window"] if extra else [])
    df = pd.read_csv(path, header=None, sep=r"\s+", names=cols)
    assert df["distance"].iloc[0] == 0.30
    if extra:
        assert df["distance_pmf_window"].iloc[0] == 0.32
