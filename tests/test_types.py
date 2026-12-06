import numpy as np
import pandas as pd

from agentic_automl.runtime.types import check_regression_target, infer_type


def col(vals):
    return pd.Series(vals, dtype=str)


def test_decimal_comma():
    s = col(["1,5", "2,25", "1.234,5", "7", ""])
    ct = infer_type(s)
    assert ct.kind == "numeric" and ct.params["decimal"] == "comma"
    out = ct.parse(s)
    assert out.iloc[:4].tolist() == [1.5, 2.25, 1234.5, 7.0] and np.isnan(out.iloc[4])


def test_decimal_dot_with_thousands():
    ct = infer_type(col(["1.5", "1,234.5", "3"]))
    assert ct.kind == "numeric" and ct.params["decimal"] == "dot"
    assert ct.parse(col(["1,234.5"])).iloc[0] == 1234.5


def test_leading_zero_codes_stay_strings():
    s = col(["00123", "01234", "12345", "00001"])
    ct = infer_type(s)
    assert ct.kind == "code"
    assert ct.parse(s).tolist() == ["00123", "01234", "12345", "00001"]


def test_mixed_date_formats():
    s = col(["2020-01-05", "13.02.2021", "2021-03-04", "05.06.2020"])
    ct = infer_type(s)
    assert ct.kind == "datetime" and "mixed_formats" in ct.flags
    assert ct.parse(s).tolist() == [pd.Timestamp("2020-01-05"), pd.Timestamp("2021-02-13"),
                                    pd.Timestamp("2021-03-04"), pd.Timestamp("2020-06-05")]


def test_slash_dates_day_first_and_ambiguous():
    assert infer_type(col(["12/03/2020", "25/03/2020"])).params["dayfirst"] is True
    assert infer_type(col(["03/25/2020", "03/12/2020"])).params["dayfirst"] is False
    assert "ambiguous_date" in infer_type(col(["12/03/2020", "03/04/2020"])).flags


def test_timezone_to_naive_utc():
    ct = infer_type(col(["2019-08-25T10:00:00+02:00", "2019-08-26T00:00:00Z"]))
    assert ct.parse(col(["2019-08-25T10:00:00+02:00"])).iloc[0] == pd.Timestamp("2019-08-25 08:00:00")


def test_booleans():
    for vals, true in ((["yes", "no", "Yes"], "yes"), (["1", "0", "1"], "1"), (["ja", "nein"], "ja")):
        ct = infer_type(col(vals))
        assert ct.kind == "boolean" and ct.params["true"] == true
    assert infer_type(col(["yes", "no"])).parse(col(["YES", "no", "maybe"])).tolist()[:2] == [1.0, 0.0]


def test_percent_currency_units_durations():
    assert infer_type(col(["12%", "12,5 %"])).parse(col(["12,5 %"])).iloc[0] == 0.125
    ct = infer_type(col(["€ 1.234,50", "€ 12,00", "€ 3,5"]))
    assert ct.kind == "currency" and ct.parse(col(["€ 1.234,50"])).iloc[0] == 1234.5
    mixed = infer_type(col(["12 kg", "3 kg", "4 lb"]))
    assert mixed.kind == "categorical" and "mixed_units" in mixed.flags
    assert infer_type(col(["14:35", "01:20"])).parse(col(["14:35"])).iloc[0] == 875
    assert infer_type(col(["3 days", "1 day"])).parse(col(["3 days"])).iloc[0] == 3 * 86400


def test_unparseable_values_become_nan():
    ct = infer_type(col([str(i) for i in range(100)] + ["oops"]))
    assert ct.kind == "numeric"
    assert np.isnan(ct.parse(col(["oops"])).iloc[0])


def test_regression_and_single_class_targets():
    assert "regression" in check_regression_target(col([f"{i}.5" for i in range(80)]))
    assert "one class" in check_regression_target(col(["a", "a"]))
    assert check_regression_target(col(["1", "2", "3"])) is None
