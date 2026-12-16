"""Train juice classification and concentration-calibration models from a CSV."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import Ridge


JUICE_TYPES = ("Apple", "Blackcurrant", "Orange", "Pineapple")
CHANNELS = tuple(f"F{i}" for i in range(1, 9))
REQUIRED_COLUMNS = (
    "Date",
    "Time",
    "Sample name",
    "Juice type",
    "Juice concentration",
    *CHANNELS,
)


class CalibrationThresholdError(RuntimeError):
    """Raised when one or more requested model quality gates are not met."""


def _allocate_group_counts(n_groups: int) -> tuple[int, int, int]:
    """Allocate groups close to 70:20:10 while retaining each split for a class."""
    if n_groups < 3:
        raise ValueError(
            "Each juice type needs at least 3 distinct Sample name groups "
            "to appear in training, validation, and test."
        )
    targets = np.asarray([0.70, 0.20, 0.10]) * n_groups
    counts = np.floor(targets).astype(int)
    counts = np.maximum(counts, 1)
    while counts.sum() > n_groups:
        donors = [i for i in range(3) if counts[i] > 1]
        donor = max(donors, key=lambda i: counts[i] - targets[i])
        counts[donor] -= 1
    while counts.sum() < n_groups:
        receiver = max(range(3), key=lambda i: targets[i] - counts[i])
        counts[receiver] += 1
    return tuple(int(value) for value in counts)


def _grouped_split(data: pd.DataFrame, seed: int) -> dict[str, pd.Index]:
    """Create stratified splits by sample identity so replicates cannot leak."""
    group_labels = data.groupby("Sample name", sort=False)["Juice type"].nunique()
    if (group_labels != 1).any():
        bad = group_labels[group_labels != 1].index.astype(str).tolist()
        raise ValueError(
            "Each Sample name must identify one juice type; conflicting labels "
            f"found for: {bad[:8]}"
        )

    rng = np.random.default_rng(seed)
    assignments: dict[str, str] = {}
    for juice in JUICE_TYPES:
        names = data.loc[data["Juice type"].eq(juice), "Sample name"].drop_duplicates().to_numpy()
        if len(names) < 3:
            raise ValueError(
                f"{juice} has {len(names)} distinct Sample name groups; "
                "at least 3 are needed for a grouped 70:20:10 split."
            )
        shuffled = rng.permutation(names)
        n_train, n_validation, n_test = _allocate_group_counts(len(shuffled))
        boundaries = (n_train, n_train + n_validation)
        for name in shuffled[: boundaries[0]]:
            assignments[str(name)] = "train"
        for name in shuffled[boundaries[0] : boundaries[1]]:
            assignments[str(name)] = "validation"
        for name in shuffled[boundaries[1] :]:
            assignments[str(name)] = "test"

    split_names = {
        split: data.index[data["Sample name"].astype(str).map(assignments).eq(split)]
        for split in ("train", "validation", "test")
    }
    if any(len(index) == 0 for index in split_names.values()):
        raise ValueError("The grouped split produced an empty partition.")
    return split_names


def _measurement_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Average replicate readings and calculate per-channel standard errors."""
    group_columns = ["Sample name", "Juice type", "_concentration_percent"]
    grouped = rows.groupby(group_columns, sort=False, dropna=False)
    records: list[dict[str, Any]] = []
    for keys, group in grouped:
        record: dict[str, Any] = dict(zip(group_columns, keys))
        record["replicate_count"] = len(group)
        for channel in CHANNELS:
            values = group[channel].to_numpy(dtype=float)
            mean = float(np.mean(values))
            if len(values) > 1:
                error = float(np.std(values, ddof=1) / np.sqrt(len(values)))
            else:
                error = abs(mean) * 0.01
            record[channel] = mean
            record[f"{channel}_sem"] = error
        records.append(record)
    result = pd.DataFrame.from_records(records)
    if result.empty:
        raise ValueError("No measurements remain after replicate aggregation.")
    return result


def _regression_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("scale_inputs", StandardScaler()),
            ("cubic_features", PolynomialFeatures(degree=3, include_bias=False)),
            ("scale_terms", StandardScaler()),
            ("ridge", Ridge(alpha=1.0)),
        ]
    )


def _temperature_scaled_probabilities(
    classifier: LinearDiscriminantAnalysis, temperature: float, features: np.ndarray
) -> np.ndarray:
    log_probabilities = classifier.predict_log_proba(features)
    probabilities = softmax(log_probabilities / temperature, axis=1)
    if not np.isfinite(probabilities).all():
        raise ValueError("Temperature scaling produced invalid probabilities.")
    return probabilities


def predict_juice_probabilities(
    bundle: dict[str, Any], counts: np.ndarray | list[float]
) -> dict[str, Any]:
    """Return a predicted juice label and its temperature-scaled class scores."""
    features = np.asarray(counts, dtype=float)
    if features.shape != (len(CHANNELS),) or not np.isfinite(features).all() or (features < 0).any():
        raise ValueError("counts must contain 8 finite, non-negative F1-F8 values.")
    classifier = bundle["classifier"]
    probabilities = _temperature_scaled_probabilities(
        classifier, float(bundle["temperature"]), features.reshape(1, -1)
    )[0]
    return {
        "predicted_juice_type": str(classifier.classes_[int(np.argmax(probabilities))]),
        **{
            f"probability_{juice}": float(probabilities[i])
            for i, juice in enumerate(classifier.classes_)
        },
    }


def predict_concentration_interval(
    bundle: dict[str, Any],
    juice_type: str,
    counts: np.ndarray | list[float],
    measurement_se: np.ndarray | list[float] | None = None,
    *,
    seed: int = 20261215,
) -> dict[str, float]:
    """Predict concentration and a 90% bootstrap/input-measurement interval."""
    if juice_type not in bundle["models"]:
        raise ValueError(f"Unknown juice type {juice_type!r}; expected one of {JUICE_TYPES}.")
    x = np.asarray(counts, dtype=float)
    if x.shape != (len(CHANNELS),) or not np.isfinite(x).all() or (x < 0).any():
        raise ValueError("counts must contain 8 finite, non-negative F1-F8 values.")
    if measurement_se is None:
        errors = np.abs(x) * 0.01
    else:
        errors = np.asarray(measurement_se, dtype=float)
        if errors.shape != x.shape or not np.isfinite(errors).all() or (errors < 0).any():
            raise ValueError("measurement_se must contain 8 finite, non-negative standard errors.")

    rng = np.random.default_rng(seed)
    predictions = np.empty(len(bundle["bootstrap_models"][juice_type]), dtype=float)
    for i, model in enumerate(bundle["bootstrap_models"][juice_type]):
        noisy_x = x + rng.normal(0.0, errors)
        noisy_x = np.maximum(noisy_x, 0.0)
        predictions[i] = model.predict(noisy_x.reshape(1, -1))[0]
    lower, upper = np.quantile(predictions, [0.05, 0.95])
    point = bundle["models"][juice_type].predict(x.reshape(1, -1))[0]
    return {
        "prediction_percent": float(np.clip(point, 0.0, 100.0)),
        "lower_90_percent": float(np.clip(lower, 0.0, 100.0)),
        "upper_90_percent": float(np.clip(upper, 0.0, 100.0)),
    }


def _atomic_joblib_dump(value: Any, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.stem}_", suffix=".tmp", dir=destination.parent
    )
    os.close(fd)
    temporary_path = Path(temporary_name)
    try:
        joblib.dump(value, temporary_path)
        temporary_path.replace(destination)
    finally:
        temporary_path.unlink(missing_ok=True)


def _remove_previous_exports_if_owned(output_dir: Path) -> None:
    """Remove only model files named as exports in this tool's prior report."""
    report_path = output_dir / "calibration_report.json"
    expected_names = {
        "temperature_scaled_lda.joblib",
        "cubic_concentration_regression.joblib",
    }
    owned_names: set[str] = set()
    if report_path.exists():
        try:
            previous = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"Cannot safely replace model exports because {report_path} is unreadable."
            ) from exc
        classification = previous.get("classification", {})
        regression = previous.get("regression", {})
        if classification.get("lda_model_exported"):
            owned_names.add(classification.get("model_file"))
        if regression.get("model_exported"):
            owned_names.add(regression.get("model_file"))
    for name in expected_names:
        artifact = output_dir / name
        if artifact.exists():
            if name not in owned_names:
                raise FileExistsError(
                    f"{artifact} exists but is not recorded as a prior calibration export. "
                    "Choose a new output directory to avoid overwriting an unrelated file."
                )
            artifact.unlink()


def calibrate_dataset(
    csv_path: str | Path,
    output_dir: str | Path = "calibration_output",
    *,
    seed: int = 20261215,
    accuracy_threshold: float = 0.75,
    bootstrap_replicates: int = 500,
    concentration_unit: str = "percent",
) -> dict[str, Any]:
    """Calibrate and report LDA and cubic regression models from a CSV file.

    ``concentration_unit`` accepts ``"percent"``, ``"fraction"``, or ``"auto"``.
    Percentage input is the default, so 1 means 1% and 100 means 100%.
    Use ``"fraction"`` for ratio-valued data; auto mode treats values entirely
    within [0, 1] as fractions.
    """
    if not 0 < accuracy_threshold <= 1:
        raise ValueError("accuracy_threshold must be in (0, 1].")
    if bootstrap_replicates < 2:
        raise ValueError("bootstrap_replicates must be at least 2.")
    if concentration_unit not in {"auto", "fraction", "percent"}:
        raise ValueError("concentration_unit must be 'auto', 'fraction', or 'percent'.")

    csv_path = Path(csv_path)
    output_dir = Path(output_dir)
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")
    output_dir.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(csv_path)
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in data.columns]
    if missing_columns:
        raise ValueError(f"CSV is missing required columns: {missing_columns}")
    if data.empty:
        raise ValueError("CSV contains no data rows.")

    rows = data.loc[:, REQUIRED_COLUMNS].copy()
    exact_duplicate_rows = int(rows.duplicated().sum())
    for column in ("Date", "Time", "Sample name", "Juice type"):
        if rows[column].isna().any():
            raise ValueError(f"Column {column!r} contains missing values.")
        rows[column] = rows[column].astype(str).str.strip()
        if rows[column].eq("").any():
            raise ValueError(f"Column {column!r} contains blank values.")
    rows["Juice type"] = rows["Juice type"].astype(str)
    unknown_types = sorted(set(rows["Juice type"]) - set(JUICE_TYPES))
    if unknown_types:
        raise ValueError(
            f"Invalid juice type(s): {unknown_types}. Allowed values are {list(JUICE_TYPES)}."
        )
    missing_types = sorted(set(JUICE_TYPES) - set(rows["Juice type"]))
    if missing_types:
        raise ValueError(
            f"Calibration requires examples of all four juice types; missing: {missing_types}."
        )

    numeric_columns = ["Juice concentration", *CHANNELS]
    for column in numeric_columns:
        rows[column] = pd.to_numeric(rows[column], errors="raise")
    numeric = rows[numeric_columns].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("Concentration and F1-F8 counts must all be finite and non-missing.")
    counts = rows.loc[:, CHANNELS].to_numpy(dtype=float)
    if (counts < 0).any():
        raise ValueError("F1-F8 counts cannot be negative.")

    concentration = rows["Juice concentration"].to_numpy(dtype=float)
    detected_unit = concentration_unit
    if concentration_unit == "auto":
        detected_unit = "fraction" if (concentration >= 0).all() and (concentration <= 1).all() else "percent"
    if detected_unit == "fraction":
        if ((concentration < 0) | (concentration > 1)).any():
            raise ValueError("Fraction concentration values must lie in [0, 1].")
        concentration = concentration * 100
    elif ((concentration < 0) | (concentration > 100)).any():
        raise ValueError("Percent concentration values must lie in [0, 100].")
    rows["_concentration_percent"] = concentration
    concentration_ranges = rows.groupby("Sample name")["_concentration_percent"].agg(
        lambda values: float(values.max() - values.min())
    )
    inconsistent_concentrations = concentration_ranges[
        concentration_ranges > 1e-6
    ].index.astype(str).tolist()
    if inconsistent_concentrations:
        raise ValueError(
            "Repeated rows for the same Sample name must have one concentration; "
            f"conflicting values found for: {inconsistent_concentrations[:8]}"
        )

    split_indices = _grouped_split(rows, seed)
    train_rows = rows.loc[split_indices["train"]].copy()
    validation_rows = rows.loc[split_indices["validation"]].copy()
    test_rows = rows.loc[split_indices["test"]].copy()
    split_names = {
        str(name): split
        for split, indices in split_indices.items()
        for name in rows.loc[indices, "Sample name"].unique()
    }
    split_manifest = pd.DataFrame(
        [
            {"Sample name": name, "split": split_names[name]}
            for name in sorted(split_names)
        ]
    )
    split_manifest.to_csv(output_dir / "split_manifest.csv", index=False)
    split_summary = {
        split: {
            "rows": int(len(part)),
            "sample_groups": int(part["Sample name"].nunique()),
            "actual_row_fraction": float(len(part) / len(rows)),
        }
        for split, part in (
            ("train", train_rows),
            ("validation", validation_rows),
            ("test", test_rows),
        )
    }

    # Fit LDA on raw channel readings; calibrate its probabilities on validation only.
    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    lda.fit(train_rows.loc[:, CHANNELS].to_numpy(), train_rows["Juice type"].to_numpy())
    validation_x = validation_rows.loc[:, CHANNELS].to_numpy(dtype=float)
    validation_y = validation_rows["Juice type"].to_numpy()
    validation_log_probs = lda.predict_log_proba(validation_x)

    def validation_nll(log_temperature: float) -> float:
        temperature = float(np.exp(log_temperature))
        probabilities = softmax(validation_log_probs / temperature, axis=1)
        class_indices = {name: i for i, name in enumerate(lda.classes_)}
        actual = np.asarray([class_indices[label] for label in validation_y])
        return float(-np.mean(np.log(np.clip(probabilities[np.arange(len(actual)), actual], 1e-15, 1.0))))

    temperature_result = minimize_scalar(
        validation_nll, bounds=(-5.0, 5.0), method="bounded"
    )
    if not temperature_result.success:
        raise RuntimeError(f"Temperature scaling failed: {temperature_result.message}")
    temperature = float(np.exp(temperature_result.x))
    test_x = test_rows.loc[:, CHANNELS].to_numpy(dtype=float)
    test_y = test_rows["Juice type"].to_numpy()
    test_probabilities = _temperature_scaled_probabilities(lda, temperature, test_x)
    predicted_labels = lda.classes_[np.argmax(test_probabilities, axis=1)]
    test_accuracy = float(accuracy_score(test_y, predicted_labels))
    probability_columns = {
        f"probability_{juice}": test_probabilities[:, i]
        for i, juice in enumerate(lda.classes_)
    }
    lda_test_output = test_rows[["Date", "Time", "Sample name", "Juice type"]].copy()
    lda_test_output = lda_test_output.rename(columns={"Juice type": "actual_juice_type"})
    lda_test_output["predicted_juice_type"] = predicted_labels
    for column, values in probability_columns.items():
        lda_test_output[column] = values
    lda_test_output.to_csv(output_dir / "lda_test_predictions.csv", index=False)

    # Regression is fit only on training sample groups; validation/test remain held out.
    train_means = _measurement_table(train_rows)
    test_means = _measurement_table(test_rows)
    rng = np.random.default_rng(seed)
    regression_models: dict[str, Pipeline] = {}
    bootstrap_models: dict[str, list[Pipeline]] = {}
    regression_metrics: list[dict[str, Any]] = []
    regression_test_predictions: list[dict[str, Any]] = []
    regression_measurements: list[dict[str, Any]] = []

    for juice in JUICE_TYPES:
        train_part = train_means.loc[train_means["Juice type"].eq(juice)].reset_index(drop=True)
        test_part = test_means.loc[test_means["Juice type"].eq(juice)].reset_index(drop=True)
        if len(train_part) < 4:
            raise ValueError(
                f"{juice} has only {len(train_part)} aggregated training samples; "
                "at least 4 are required for a cubic regression."
            )
        if test_part.empty:
            raise ValueError(f"No held-out test sample is available for {juice} regression.")
        x_train = train_part.loc[:, CHANNELS].to_numpy(dtype=float)
        y_train = train_part["_concentration_percent"].to_numpy(dtype=float)
        x_test = test_part.loc[:, CHANNELS].to_numpy(dtype=float)
        y_test = test_part["_concentration_percent"].to_numpy(dtype=float)

        model = _regression_pipeline().fit(x_train, y_train)
        train_prediction = np.clip(model.predict(x_train), 0.0, 100.0)
        test_prediction = np.clip(model.predict(x_test), 0.0, 100.0)
        regression_metrics.append(
            {
                "Juice type": juice,
                "training_samples": int(len(train_part)),
                "test_samples": int(len(test_part)),
                "train_R2": float(r2_score(y_train, train_prediction)),
                "test_R2": (
                    float(r2_score(y_test, test_prediction))
                    if len(y_test) >= 2 and np.ptp(y_test) > 1e-12
                    else None
                ),
                "train_RMSE_percentage_points": float(
                    np.sqrt(mean_squared_error(y_train, train_prediction))
                ),
                "train_MAE_percentage_points": float(
                    mean_absolute_error(y_train, train_prediction)
                ),
                "test_RMSE_percentage_points": float(
                    np.sqrt(mean_squared_error(y_test, test_prediction))
                ),
                "test_MAE_percentage_points": float(
                    mean_absolute_error(y_test, test_prediction)
                ),
            }
        )

        fitted_bootstrap_models: list[Pipeline] = []
        test_sem = test_part.loc[:, [f"{channel}_sem" for channel in CHANNELS]].to_numpy(dtype=float)
        bootstrap_predictions = np.empty((bootstrap_replicates, len(test_part)), dtype=float)
        for replicate in range(bootstrap_replicates):
            sample_indices = rng.integers(0, len(train_part), size=len(train_part))
            boot_model = _regression_pipeline().fit(
                x_train[sample_indices], y_train[sample_indices]
            )
            fitted_bootstrap_models.append(boot_model)
            noisy_test = np.maximum(
                x_test + rng.normal(size=x_test.shape) * test_sem, 0.0
            )
            bootstrap_predictions[replicate] = boot_model.predict(noisy_test)
        lower, upper = np.quantile(bootstrap_predictions, [0.05, 0.95], axis=0)
        if not np.isfinite(bootstrap_predictions).all():
            raise ValueError(f"{juice} regression produced non-finite bootstrap predictions.")
        lower = np.clip(lower, 0.0, 100.0)
        upper = np.clip(upper, 0.0, 100.0)
        for i, record in test_part.iterrows():
            regression_test_predictions.append(
                {
                    "Sample name": record["Sample name"],
                    "Juice type": juice,
                    "actual_concentration_percent": y_test[i],
                    "predicted_concentration_percent": test_prediction[i],
                    "lower_90_percent": lower[i],
                    "upper_90_percent": upper[i],
                    "replicate_count": int(record["replicate_count"]),
                }
            )
        for _, record in train_part.iterrows():
            for channel in CHANNELS:
                regression_measurements.append(
                    {
                        "Sample name": record["Sample name"],
                        "Juice type": juice,
                        "concentration_percent": record["_concentration_percent"],
                        "replicate_count": int(record["replicate_count"]),
                        "channel": channel,
                        "mean_count": record[channel],
                        "standard_error_of_mean": record[f"{channel}_sem"],
                    }
                )
        regression_models[juice] = model
        bootstrap_models[juice] = fitted_bootstrap_models

    regression_metrics_frame = pd.DataFrame(regression_metrics)
    regression_metrics_frame.to_csv(output_dir / "regression_metrics.csv", index=False)
    regression_predictions_frame = pd.DataFrame(regression_test_predictions)
    regression_predictions_frame.to_csv(
        output_dir / "regression_test_predictions_with_90CI.csv", index=False
    )
    pd.DataFrame(regression_measurements).to_csv(
        output_dir / "training_replicate_means_and_errors.csv", index=False
    )

    regression_bundle = {
        "models": regression_models,
        "bootstrap_models": bootstrap_models,
        "juice_types": list(JUICE_TYPES),
        "feature_names": list(CHANNELS),
        "target": "Juice concentration (%)",
        "model": "degree-3 PolynomialFeatures with StandardScaler and Ridge(alpha=1.0), one pipeline per juice type",
        "interval": (
            "5th-95th percentiles from bootstrap-resampled training samples and "
            "Gaussian perturbations using standard errors of the mean for replicate "
            "measurements or 1% of the absolute count for single measurements"
        ),
        "default_measurement_error": "1% of absolute channel count when no replicate SEM is supplied",
        "prediction_function": "juice_calibration.predict_concentration_interval",
        "bootstrap_replicates": bootstrap_replicates,
        "seed": seed,
        "training_split_only": True,
        "concentration_unit_detected": detected_unit,
    }
    validation_probabilities = _temperature_scaled_probabilities(
        lda, temperature, validation_x
    )
    validation_predictions = lda.classes_[np.argmax(validation_probabilities, axis=1)]
    validation_accuracy = float(accuracy_score(validation_y, validation_predictions))
    validation_output = validation_rows[
        ["Date", "Time", "Sample name", "Juice type"]
    ].copy()
    validation_output = validation_output.rename(columns={"Juice type": "actual_juice_type"})
    validation_output["predicted_juice_type"] = validation_predictions
    for i, juice in enumerate(lda.classes_):
        validation_output[f"probability_{juice}"] = validation_probabilities[:, i]
    validation_output.to_csv(output_dir / "lda_validation_predictions.csv", index=False)
    regression_gate = {
        row["Juice type"]: (
            row["test_R2"] is not None and row["test_R2"] >= 0.85
        )
        for row in regression_metrics
    }
    regression_gate_passed = all(regression_gate.values())
    lda_gate_passed = test_accuracy >= accuracy_threshold
    regression_model_path = output_dir / "cubic_concentration_regression.joblib"
    report = {
        "seed": seed,
        "juice_types": list(JUICE_TYPES),
        "channels": list(CHANNELS),
        "concentration_unit_detected": detected_unit,
        "split_ratios_requested": {"train": 0.70, "validation": 0.20, "test": 0.10},
        "split_sizes_actual": split_summary,
        "replicate_grouping": "Sample name",
        "exact_duplicate_rows_retained": exact_duplicate_rows,
        "classification": {
            "model": "LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto')",
            "temperature": temperature,
            "validation_accuracy": validation_accuracy,
            "test_accuracy": test_accuracy,
            "required_test_accuracy": accuracy_threshold,
            "test_accuracy_gate_passed": bool(lda_gate_passed),
            "lda_model_exported": bool(lda_gate_passed),
        },
        "regression": {
            "training_partition_only": True,
            "model": regression_bundle["model"],
            "bootstrap_replicates": bootstrap_replicates,
            "metrics_csv": "regression_metrics.csv",
            "prediction_intervals_csv": "regression_test_predictions_with_90CI.csv",
            "required_test_R2_per_juice": 0.85,
            "test_R2_gate_by_juice": regression_gate,
            "test_R2_gate_passed": regression_gate_passed,
            "model_exported": regression_gate_passed,
            "model_file": regression_model_path.name if regression_gate_passed else None,
        },
    }
    report_path = output_dir / "calibration_report.json"
    _remove_previous_exports_if_owned(output_dir)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("Actual grouped split:", json.dumps(split_summary, indent=2))
    print(f"Validation accuracy (temperature-scaled LDA): {validation_accuracy:.1%}")
    print(f"Test accuracy (temperature-scaled LDA): {test_accuracy:.1%}")
    print(f"Fitted temperature: {temperature:.6g}")
    print(f"Regression diagnostics saved in: {output_dir}")
    print(regression_metrics_frame.to_string(index=False))
    print(f"LDA export gate: {'passed' if lda_gate_passed else 'failed'}")
    print(f"Regression export gate: {'passed' if regression_gate_passed else 'failed'}")

    lda_bundle = {
        "classifier": lda,
        "temperature": temperature,
        "feature_names": list(CHANNELS),
        "class_names": list(lda.classes_),
        "test_accuracy": test_accuracy,
        "validation_accuracy": validation_accuracy,
        "accuracy_threshold": accuracy_threshold,
        "seed": seed,
        "probability_method": "softmax(classifier.predict_log_proba(X) / temperature)",
        "training_sample_groups": int(train_rows["Sample name"].nunique()),
        "validation_sample_groups": int(validation_rows["Sample name"].nunique()),
        "test_sample_groups": int(test_rows["Sample name"].nunique()),
    }
    lda_model_path = output_dir / "temperature_scaled_lda.joblib"
    if lda_gate_passed:
        _atomic_joblib_dump(lda_bundle, lda_model_path)
        report["classification"]["model_file"] = lda_model_path.name
    else:
        report["classification"]["model_file"] = None
    if regression_gate_passed:
        _atomic_joblib_dump(regression_bundle, regression_model_path)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if not lda_gate_passed:
        raise CalibrationThresholdError(
            f"LDA test accuracy {test_accuracy:.1%} is below the required "
            f"{accuracy_threshold:.1%}. Diagnostics saved in {output_dir}; "
            f"see {report_path}."
        )
    if not regression_gate_passed:
        failed_juices = []
        for juice, passed in regression_gate.items():
            if passed:
                continue
            metric = next(row for row in regression_metrics if row["Juice type"] == juice)
            if metric["test_R2"] is not None:
                reason = f"test R²={metric['test_R2']:.3f}"
            elif metric["test_samples"] < 2:
                reason = "test R² unavailable (fewer than two held-out aggregated samples)"
            else:
                reason = "test R² unavailable (held-out concentrations have no variation)"
            failed_juices.append(f"{juice}: {reason}")
        print(
            "Regression export blocked; every juice must have held-out test R² >= 0.850 "
            f"({'; '.join(failed_juices)})."
        )
    return {
        "report": report,
        "report_path": report_path,
        "lda_model_path": lda_model_path,
        "regression_model_path": (
            regression_model_path if regression_gate_passed else None
        ),
        "test_accuracy": test_accuracy,
        "temperature": temperature,
        "regression_metrics": regression_metrics_frame,
        "lda_test_predictions": lda_test_output,
        "lda_validation_predictions": validation_output,
        "regression_test_predictions": regression_predictions_frame,
    }
