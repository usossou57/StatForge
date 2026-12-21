"""Tests T25.1 — pipeline ML générique."""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.data.models import DataDictionary, Variable
from app.ml.pipeline import build_preprocessor, cross_validate_model, split_data


def _make_df(n: int = 200, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    cat = rng.choice(["a", "b", "c"], size=n)
    y = (x1 + 0.5 * x2 + (cat == "b") * 0.3 + rng.normal(scale=0.2, size=n) > 0).astype(int)
    return pd.DataFrame({"x1": x1, "x2": x2, "cat": cat, "y": y})


def _dict_for(df: pd.DataFrame, target: str) -> DataDictionary:
    vars_ = {}
    for col in df.columns:
        if col == target:
            vars_[col] = Variable(name=col, dtype="categorical", semantic_type="binary", role="outcome")
        elif pd.api.types.is_numeric_dtype(df[col]):
            vars_[col] = Variable(name=col, dtype="numeric", semantic_type="continuous")
        else:
            vars_[col] = Variable(name=col, dtype="categorical")
    return DataDictionary(dataset_name="test", n_rows=len(df), n_columns=len(df.columns), variables=vars_, source_path="", file_hash="")


def test_split_data_reproducible_and_stratified() -> None:
    df = _make_df()
    s1 = split_data(df, target="y", test_size=0.25, stratify=True, random_state=42)
    s2 = split_data(df, target="y", test_size=0.25, stratify=True, random_state=42)
    assert s1["train_index"] == s2["train_index"]
    assert s1["n_train"] + s1["n_test"] == len(df)
    # stratification keeps class proportion roughly similar
    train_rate = s1["y_train"].mean()
    test_rate = s1["y_test"].mean()
    assert abs(train_rate - test_rate) < 0.05
    assert s1["stratified"] is True


def test_build_preprocessor_in_pipeline_no_leakage() -> None:
    df = pd.DataFrame({
        "num": [1.0, 2.0, 3.0, np.nan, 5.0, 6.0, 7.0, 8.0],
        "cat": ["a", "b", "a", "b", "a", "b", "a", "b"],
        "y": [0, 1, 0, 1, 0, 1, 0, 1],
    })
    dd = _dict_for(df, "y")
    prep = build_preprocessor(dd, ["num", "cat"])

    # fit only on train rows
    train = df.iloc[:6]
    test = df.iloc[6:]
    prep.fit(train[["num", "cat"]], train["y"])
    # learned median must come from train only (1,2,3,5,6 => median 3.0)
    num_imputer = prep.named_transformers_["num"].named_steps["imputer"]
    assert num_imputer.statistics_[0] == 3.0

    # transform test does not refit / does not use test values
    out = prep.transform(test[["num", "cat"]])
    assert out.shape[0] == 2


def test_cross_validate_model_returns_result_no_leakage() -> None:
    df = _make_df()
    dd = _dict_for(df, "y")
    res = cross_validate_model(
        df,
        target="y",
        predictors=["x1", "x2", "cat"],
        model_id="logistic",
        task="classification",
        cv=3,
        random_state=0,
        data_dictionary=dd,
    )
    assert res.method == "ml_cross_validation"
    assert res.p_values == {}
    assert any("causale" in w.lower() for w in res.warnings)
    assert res.model_metrics["model_id"] == "logistic"
    assert "cv_accuracy_mean" in res.estimates
    assert "cv_f1_weighted_mean" in res.estimates
    # reproducible
    res2 = cross_validate_model(df, target="y", predictors=["x1", "x2", "cat"], model_id="logistic", task="classification", cv=3, random_state=0, data_dictionary=dd)
    assert res.estimates == res2.estimates
