#!/usr/bin/env python3
"""Generate a realistic HR / employee satisfaction dataset for EDA demos.

Output: ``sample_data/employee_survey.csv`` (1000 rows, 12 columns)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

RANDOM_SEED = 42
N_SAMPLES = 1000


def generate() -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_SEED)

    # --- Demographics ---
    ages = rng.normal(loc=38, scale=10, size=N_SAMPLES).clip(22, 65).astype(int)
    genders = rng.choice(["Male", "Female", "Non-Binary"], size=N_SAMPLES, p=[0.48, 0.48, 0.04])

    education_levels = rng.choice(
        ["High School", "Bachelor", "Master", "PhD"],
        size=N_SAMPLES,
        p=[0.15, 0.45, 0.30, 0.10],
    )
    edu_years = np.where(
        education_levels == "High School", 12,
        np.where(education_levels == "Bachelor", 16,
        np.where(education_levels == "Master", 18, 22)),
    ).astype(int)

    departments = rng.choice(
        ["Engineering", "Marketing", "Sales", "HR", "Finance"],
        size=N_SAMPLES,
        p=[0.30, 0.20, 0.20, 0.12, 0.18],
    )
    job_roles = np.where(
        departments == "Engineering",
        rng.choice(["Developer", "DevOps", "Data Scientist", "QA"], size=N_SAMPLES, p=[0.5, 0.2, 0.2, 0.1]),
        np.where(
            departments == "Marketing",
            rng.choice(["Content", "SEO", "Analytics", "Brand"], size=N_SAMPLES, p=[0.3, 0.3, 0.2, 0.2]),
            np.where(
                departments == "Sales",
                rng.choice(["Inside Sales", "Field Sales", "Customer Success"], size=N_SAMPLES, p=[0.4, 0.35, 0.25]),
                np.where(
                    departments == "HR",
                    rng.choice(["Recruiting", "Training", "Operations"], size=N_SAMPLES, p=[0.4, 0.35, 0.25]),
                    rng.choice(["Accounting", "Audit", "Financial Planning"], size=N_SAMPLES, p=[0.4, 0.3, 0.3]),
                )
            )
        )
    )

    # --- Work-related ---
    experience_years = np.maximum(0, (ages - 22 - rng.exponential(2, size=N_SAMPLES)).astype(int))
    experience_years = np.clip(experience_years, 0, 40).astype(int)

    # income: base + education bonus + experience bonus + noise
    base_income = 35000
    income = (
        base_income
        + edu_years * 2500
        + experience_years * 1200
        + rng.normal(0, 8000, size=N_SAMPLES)
    ).clip(25000, 200000).astype(int)

    # satisfaction_score: department-dependent
    dept_satisfaction_base = {
        "Engineering": 4.2,
        "Marketing": 3.8,
        "Sales": 3.5,
        "HR": 4.0,
        "Finance": 3.9,
    }
    satisfaction = np.array([
        dept_satisfaction_base[d] + rng.normal(0, 0.6)
        for d in departments
    ]).clip(1.0, 5.0).round(1)

    # performance_score: slightly correlated with satisfaction
    performance = (satisfaction * 0.6 + rng.normal(0, 0.5, size=N_SAMPLES)).clip(1.0, 5.0).round(1)

    # --- Work hours (extra numeric column for rich analysis) ---
    weekly_hours = np.where(
        departments == "Engineering",
        rng.normal(44, 6, size=N_SAMPLES),
        np.where(
            departments == "Sales",
            rng.normal(47, 8, size=N_SAMPLES),
            rng.normal(40, 4, size=N_SAMPLES),
        ),
    ).clip(20, 80).round(1)

    # --- Date joined (datetime column) ---
    start_date = np.datetime64("2015-01-01")
    end_date = np.datetime64("2025-01-01")
    date_offsets = rng.integers(0, (end_date - start_date).astype(int), size=N_SAMPLES)
    date_joined = start_date + date_offsets.astype("timedelta64[D]")

    # --- Promotions (categorical, ordinal-like) ---
    promotion_levels = rng.choice(["Junior", "Mid", "Senior", "Lead", "Manager"], size=N_SAMPLES,
                                   p=[0.20, 0.35, 0.25, 0.12, 0.08])

    df = pd.DataFrame({
        "age": ages,
        "gender": genders,
        "education_level": education_levels,
        "education_years": edu_years,
        "department": departments,
        "job_role": job_roles,
        "level": promotion_levels,
        "experience_years": experience_years,
        "income": income,
        "weekly_hours": weekly_hours,
        "satisfaction_score": satisfaction,
        "performance_score": performance,
        "date_joined": date_joined,
    })

    # --- Introduce missing values (≈3% missing rate) ---
    for col in ["income", "weekly_hours", "satisfaction_score"]:
        nan_mask = rng.random(size=N_SAMPLES) < 0.03
        df.loc[nan_mask, col] = np.nan

    return df


if __name__ == "__main__":
    df = generate()
    out_path = "sample_data/employee_survey.csv"
    df.to_csv(out_path, index=False)
    print(f"Generated {len(df)} rows × {len(df.columns)} cols → {out_path}")
    print(f"\nColumns: {list(df.columns)}")
    print(f"\nNumeric columns: {list(df.select_dtypes(include='number').columns)}")
    print(f"Categorical columns: {list(df.select_dtypes(exclude='number').columns)}")
    print(f"\nMissing values:\n{df.isna().sum()[df.isna().sum() > 0].to_string()}")
