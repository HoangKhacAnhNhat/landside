import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import settings
from core.paths import OUTPUT_DIR


MPU_FEATURE_COLUMNS = [
    "acc_magnitude_mean_g",
    "dynamic_rms_g",
    "dynamic_variance_m_s4",
    "gyro_rms_deg_s",
    "tilt_reference_mean_deg",
]

# Three-class target used consistently by Module 6 and Module 8.
# Former Disturbance and Pre-sliding regimes are combined into Warning.
STATE_TO_LABEL = {
    "normal": "Normal",
    "disturbance": "Warning",
    "pre_sliding": "Warning",
    "sliding": "Critical",
}
LABEL_TO_CODE = {
    "Normal": 0,
    "Warning": 1,
    "Critical": 2,
}


def _load_csv(path, required_columns, name):
    if not path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy {name}: {path}. Hãy chạy các module trước đó."
        )
    df = pd.read_csv(path)
    missing = set(required_columns) - set(df.columns)
    if missing:
        raise ValueError(f"{name} thiếu các cột: {sorted(missing)}")
    if df.empty:
        raise ValueError(f"{name} không có dữ liệu.")
    return df


def _attach_split(df):
    mapping = settings.DATASET_SPLIT["scenario_to_split"]
    df = df.copy()
    unknown = sorted(set(df["scenario_id"].astype(str)) - set(mapping))
    if unknown:
        raise ValueError(
            "Chưa khai báo train/validation/test cho scenario: "
            + ", ".join(unknown)
            + ". Hãy bổ sung config.DATASET_SPLIT['scenario_to_split']."
        )
    df["split"] = df["scenario_id"].astype(str).map(mapping)
    return df


def build_virtual_pwp_dataset(pwp_df):
    """Dataset A: một đầu vào độ ẩm, một đầu ra PWP mô phỏng."""
    cols = [
        "scenario_id", "time_min", "phase",
        "soil_moisture_percent", "pore_pressure_kpa"
    ]
    dataset = pwp_df[cols].copy()
    dataset = dataset.rename(columns={
        "soil_moisture_percent": "feature_soil_moisture_percent",
        "pore_pressure_kpa": "target_pore_pressure_kpa",
    })
    dataset = _attach_split(dataset)
    dataset = dataset.sort_values(["scenario_id", "time_min"]).reset_index(drop=True)
    return dataset


def build_landslide_dataset(pwp_df, mpu_df):
    """
    Dataset B: ghép PWP/độ ẩm theo phút với MPU features theo cửa sổ.
    Nhãn lấy từ synthetic_state do Module 4 gán; không phải quan sát sạt lở thực.
    """
    pwp_cols = [
        "scenario_id", "time_min", "phase",
        "soil_moisture_percent", "pore_pressure_kpa"
    ]
    pwp = pwp_df[pwp_cols].copy()
    pwp["time_min"] = pd.to_numeric(pwp["time_min"], errors="coerce").astype(float)
    pwp = pwp.rename(columns={"phase": "rainfall_phase"})
    pwp = pwp.sort_values(["scenario_id", "time_min"]).reset_index(drop=True)

    mpu_required = {
        "scenario_id", "window_index", "window_start_s", "window_end_s",
        "time_s", "time_min", "sample_count", "phase", "synthetic_state",
        *MPU_FEATURE_COLUMNS
    }
    missing = mpu_required - set(mpu_df.columns)
    if missing:
        raise ValueError(f"MPU feature dataset thiếu cột: {sorted(missing)}")
    mpu = mpu_df[
        [
            "scenario_id", "window_index", "window_start_s", "window_end_s",
            "time_s", "time_min", "sample_count", "phase",
            "synthetic_state", *MPU_FEATURE_COLUMNS
        ]
    ].copy()
    mpu = mpu.rename(columns={"phase": "mpu_phase"})
    mpu["time_min"] = pd.to_numeric(mpu["time_min"], errors="coerce").astype(float)
    mpu = mpu.sort_values(["scenario_id", "time_min"]).reset_index(drop=True)

    tolerance = float(settings.DATASET_SPLIT["merge_tolerance_min"])
    merged_groups = []
    for scenario_id, mpu_group in mpu.groupby("scenario_id", sort=False):
        pwp_group = pwp[pwp["scenario_id"] == scenario_id].copy()
        if pwp_group.empty:
            raise ValueError(f"Không có PWP/moisture cho scenario {scenario_id}.")

        # merge_asof yêu cầu khóa thời gian tăng dần. Ghép nearest trong cùng scenario.
        joined = pd.merge_asof(
            mpu_group.sort_values("time_min"),
            pwp_group.sort_values("time_min"),
            on="time_min",
            by="scenario_id",
            direction="nearest",
            tolerance=tolerance,
            suffixes=("_mpu", "_pwp"),
        )
        merged_groups.append(joined)

    dataset = pd.concat(merged_groups, ignore_index=True)
    dataset = dataset.dropna(subset=[
        "soil_moisture_percent", "pore_pressure_kpa", "synthetic_state"
    ]).copy()

    dataset["landslide_state"] = dataset["synthetic_state"].map(STATE_TO_LABEL)
    if dataset["landslide_state"].isna().any():
        bad = sorted(dataset.loc[dataset["landslide_state"].isna(), "synthetic_state"].unique())
        raise ValueError(f"Không ánh xạ được synthetic_state: {bad}")
    dataset["landslide_state_code"] = dataset["landslide_state"].map(LABEL_TO_CODE)

    dataset = dataset.rename(columns={
        "soil_moisture_percent": "feature_soil_moisture_percent",
        "pore_pressure_kpa": "feature_pore_pressure_kpa",
    })
    dataset = _attach_split(dataset)

    keep = [
        "scenario_id", "window_index", "window_start_s", "window_end_s",
        "time_s", "time_min", "sample_count", "mpu_phase", "rainfall_phase",
        "feature_soil_moisture_percent", "feature_pore_pressure_kpa",
        *MPU_FEATURE_COLUMNS,
        "landslide_state", "landslide_state_code", "synthetic_state", "split"
    ]
    # Giữ riêng pha mưa (Module 3) và pha cửa sổ MPU (Module 5).
    for col in keep:
        if col not in dataset.columns:
            dataset[col] = np.nan
    return dataset[keep].sort_values(["scenario_id", "time_min"]).reset_index(drop=True)


def _save_dataset(dataset, output_dir, stem):
    output_dir.mkdir(parents=True, exist_ok=True)
    combined_path = output_dir / f"{stem}.csv"
    dataset.to_csv(combined_path, index=False, encoding="utf-8-sig")

    split_paths = {}
    for split in ("train", "validation", "test"):
        part = dataset[dataset["split"] == split].copy()
        path = output_dir / f"{stem}_{split}.csv"
        part.to_csv(path, index=False, encoding="utf-8-sig")
        split_paths[split] = path.name

    return {
        "combined": combined_path.name,
        "split_files": split_paths,
        "rows": int(len(dataset)),
        "columns": dataset.columns.tolist(),
        "split_rows": dataset["split"].value_counts().to_dict(),
    }


def run_module():
    output_dir = OUTPUT_DIR / "module_06"
    output_dir.mkdir(parents=True, exist_ok=True)

    pwp_df = _load_csv(
        OUTPUT_DIR / "module_03" / "all_scenarios_pore_pressure.csv",
        ["scenario_id", "time_min", "phase", "soil_moisture_percent", "pore_pressure_kpa"],
        "Module 3 PWP dataset"
    )
    mpu_df = _load_csv(
        OUTPUT_DIR / "module_05" / "all_scenarios_mpu6050_features.csv",
        ["scenario_id", "time_min", "synthetic_state", *MPU_FEATURE_COLUMNS],
        "Module 5 MPU feature dataset"
    )

    dataset_a = build_virtual_pwp_dataset(pwp_df)
    dataset_b = build_landslide_dataset(pwp_df, mpu_df)

    info_a = _save_dataset(dataset_a, output_dir / "dataset_A_virtual_pwp", "dataset_A_virtual_pwp")
    info_b = _save_dataset(dataset_b, output_dir / "dataset_B_landslide", "dataset_B_landslide")

    manifest = {
        "dataset_A": {
            "purpose": "AI 1 - Virtual PWP Sensor regression",
            "input_features": ["feature_soil_moisture_percent"],
            "target": "target_pore_pressure_kpa",
            "target_source": "Module 3 synthetic pore pressure",
            **info_a,
        },
        "dataset_B": {
            "purpose": "AI 2 - Landslide state classification",
            "input_features": [
                "feature_soil_moisture_percent",
                "feature_pore_pressure_kpa",
                *MPU_FEATURE_COLUMNS,
            ],
            "target": "landslide_state",
            "target_source": "Module 4 programmed synthetic_state",
            **info_b,
        },
        "split_strategy": {
            "type": "group split by scenario_id",
            "scenario_to_split": settings.DATASET_SPLIT["scenario_to_split"],
            "reason": "Prevent adjacent windows from the same scenario appearing in different splits.",
        },
        "mpu_feature_schema": {
            "columns": MPU_FEATURE_COLUMNS,
            "description": "Five MPU6050 features synchronized with ESP32/Module 5.",
            "units": {
                "acc_magnitude_mean_g": "g",
                "dynamic_rms_g": "g",
                "dynamic_variance_m_s4": "m^2/s^4",
                "gyro_rms_deg_s": "deg/s",
                "tilt_reference_mean_deg": "degree",
            },
        },
        "class_mapping": {
            "Normal": ["normal"],
            "Warning": ["disturbance", "pre_sliding"],
            "Critical": ["sliding"],
        },
        "class_counts": {
            label: int((dataset_b["landslide_state"] == label).sum())
            for label in LABEL_TO_CODE
        },
        "warnings": [
            "Dataset A target PWP is generated by Module 3, not measured by a physical pore-pressure sensor.",
            "Dataset B labels are synthetic signal regimes assigned by Module 4, not experimentally confirmed landslide labels.",
            "Dataset B stores the Module 3 simulated PWP for traceability; Module 8 replaces this input with AI 1 predictions before training/inference.",
            "Only three scenarios are available. One scenario per split is a preliminary scenario-transfer evaluation and is not enough to establish robust generalization.",
        ],
    }
    manifest_path = output_dir / "dataset_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print("\n=== MODULE 6: DATASET CONSTRUCTION ===")
    print(f"Dataset A: {len(dataset_a):,} rows | target = PWP (kPa)")
    print(f"Dataset B: {len(dataset_b):,} rows | target = landslide state")
    print("\nDataset A split:")
    print(dataset_a["split"].value_counts().to_string())
    print("\nDataset B split:")
    print(dataset_b["split"].value_counts().to_string())
    print(f"\nĐã lưu manifest: {manifest_path}")

    return dataset_a, dataset_b, manifest
