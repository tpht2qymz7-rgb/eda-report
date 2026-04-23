"""Full EDA pipeline demo - end to end."""
from eda_report.load import load_data
from eda_report.visualize import generate_all_plots
from eda_report.report import generate_markdown_report

df = load_data("sample_data/sample.csv")
print(f"Loaded {len(df)} rows x {len(df.columns)} columns")
print(f"Columns: {list(df.columns)}")

from eda_report.stats import describe_numeric, test_normality, ttest_two_sample
desc = describe_numeric(df)
print(f"\n== Descriptive stats: {len(desc)} columns ==")
print(desc[["column","mean","std","min","max","skew"]].to_string(index=False))

norm = test_normality(df)
normal_cols = norm[norm["is_normal"]==True]["column"].tolist()
print(f"\n== Normality: normal columns = {normal_cols} ==")
print(norm.to_string(index=False))

t = ttest_two_sample(df, "satisfaction_score", "performance_score")
print(f"\n== Paired t-test: t={t['statistic']:.3f}, p={t['p_value']:.4f}, sig={t['significant']} ==")

plots = generate_all_plots(df, output_dir="demo-output")
print(f"\n== Generated {len(plots)} plots ==")
import os
for name, path in plots.items():
    print(f"  {name}: {os.path.getsize(path)/1024:.0f} KB")

md_path = generate_markdown_report(df, output_dir="demo-output", plots=plots)
print(f"\n== Report: {md_path} ==")
with open(md_path) as f:
    content = f.read()
lines = content.split("\n")
print(f"  {len(lines)} lines, {len(content)} bytes")
print("\n--- First 35 lines ---")
for line in lines[:35]:
    print(line)
print("...")
