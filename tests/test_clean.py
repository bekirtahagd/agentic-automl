import numpy as np
import pandas as pd

from agentic_automl.runtime.clean import OTHER, Cleaner, dry_run
from agentic_automl.runtime.types import infer_type


def frame(n=200):
    rng = np.random.default_rng(1)
    age = rng.integers(20, 60, n).astype(int).astype(str)
    age[:10] = "-999"
    return pd.DataFrame({
        "id": [f"R{i:05d}" for i in range(n)],
        "age": age,
        "city": rng.choice(["Berlin", "Bonn", "berlin"], n),
        "rare": ["common"] * (n - 3) + ["x1", "x2", "x3"],
        "const": "k",
        "d1": ["2021-01-0%d" % (i % 9 + 1) for i in range(n)],
        "d2": ["2021-02-0%d" % (i % 7 + 1) for i in range(n)],
    }).astype(str)


def types_of(df):
    return {c: infer_type(df[c]) for c in df.columns}


def test_sentinel_replaced_by_nan():
    df = frame()
    cl = Cleaner(types_of(df), [{"command": "replace_values", "column": "age", "values": [-999],
                                 "replacement": None}])
    X, keep = cl.fit_transform(df)
    assert X["age"].isna().sum() == 10 and X["age"].min() >= 20


def test_default_rules_drop_constant_and_id_and_merge_rare():
    df = frame()
    cl = Cleaner(types_of(df))
    X, _ = cl.fit_transform(df)
    assert "const" in cl.dropped and "id" in cl.dropped
    assert set(X["rare"].cat.categories) == {"common", OTHER}
    assert "d1__minus__d2" in X.columns and "d1__dow" in X.columns
    new = df.head(3).copy()
    new["city"] = "Atlantis"
    assert cl.transform(new)["city"].tolist() == [OTHER] * 3   # unseen category


def test_row_drops_are_training_only():
    df = frame()
    cmd = {"command": "drop_rows", "column": "age", "op": "==", "value": -999}
    cl = Cleaner(types_of(df), [cmd], max_drop_share=0.2)
    X, keep = cl.fit_transform(df)
    assert len(X) == 190 and int((~keep).sum()) == 10
    assert len(cl.transform(df)) == 200                         # prediction keeps every row


def test_fit_transform_reuses_cleaned_rows_without_mutating_input():
    df = frame()
    df.index = pd.RangeIndex(100, 100 + len(df))
    commands = [
        {"command": "replace_values", "column": "age", "values": [-999], "replacement": 25},
        {"command": "drop_rows", "column": "age", "op": "==", "value": 25},
        {"command": "map_values", "column": "city", "mapping": {"berlin": "Berlin"}},
    ]
    cleaner = Cleaner(types_of(df), commands, max_drop_share=0.2)
    typed = cleaner.parse(df)
    original = typed.copy(deep=True)

    features, keep = cleaner.fit_transform(typed, typed=True)

    np.testing.assert_array_equal(keep.to_numpy(), ~typed["age"].isin([-999, 25]).to_numpy())
    pd.testing.assert_frame_equal(features, cleaner.transform(typed.loc[keep], typed=True))
    pd.testing.assert_frame_equal(typed, original)


def test_row_drop_over_five_percent_is_rejected():
    df = frame()
    cmd = {"command": "drop_rows", "column": "city", "op": "==", "value": "Berlin"}
    cl = Cleaner(types_of(df), [cmd])
    X, keep = cl.fit_transform(df)
    assert keep.all() and any(e["action"] == "rejected" for e in cl.log)
    report = dry_run([cmd], types_of(df), df)[0]
    assert report["valid"] is False
    assert report["rows_affected"] == int(df["city"].eq("Berlin").sum())
    assert "5%" in report["error"]


def test_dry_run_respects_configured_limit_and_accepts_exact_boundary():
    df = frame()
    cmd = {"command": "drop_rows", "column": "age", "op": "==", "value": -999}
    types = types_of(df)
    for limit, expected in [(0.04, False), (0.05, True), (0.10, True)]:
        report = dry_run([cmd], types, df, max_drop_share=limit)[0]
        assert report["valid"] is expected
        assert report["rows_affected"] == 10


def test_map_values_ordinal_missing_and_set_type():
    df = frame()
    cmds = [{"command": "map_values", "column": "city", "mapping": {"berlin": "Berlin"}},
            {"command": "set_type", "column": "age", "type": "categorical"}]
    cl = Cleaner(types_of(df), cmds)
    cl.apply_set_type(df)
    X, _ = cl.fit_transform(df)
    assert "berlin" not in X["city"].cat.categories
    assert isinstance(X["age"].dtype, pd.CategoricalDtype)
    rep = dry_run(cmds + [{"command": "drop_column", "column": "nope"}], types_of(df), df)
    assert [r["valid"] for r in rep] == [True, True, False] and rep[0]["rows_affected"] > 0


def test_fitted_values_come_from_training_rows_only():
    df = frame()
    cmd = {"command": "handle_missing", "column": "age", "strategy": "median"}
    rep = {"command": "replace_values", "column": "age", "values": [-999], "replacement": None}
    cl = Cleaner(types_of(df), [rep, cmd])
    cl.fit(df.iloc[:100])
    other = df.iloc[100:].copy()
    other["age"] = ""
    assert (cl.transform(other)["age"] == cl.fill["age"]).all()


def test_new_data_with_missing_columns_still_transforms():
    df = frame()
    cl = Cleaner(types_of(df))
    cl.fit(df)
    X = cl.transform(df.drop(columns=["d1", "city", "age"]).head(5))
    assert list(X.columns) == cl.feature_names and X["d1__days"].isna().all() and X["age"].isna().all()
