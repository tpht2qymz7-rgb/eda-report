# EDA Report Generator

> Automated exploratory data analysis pipeline — CSV in, rich report out.

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://python.org)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![PRs](https://img.shields.io/badge/PRs-welcome-brightgreen)]()

Generate comprehensive **Exploratory Data Analysis (EDA)** reports from any CSV or Excel file with a single command. The pipeline handles data loading, type inference, statistical analysis, visualization, and report generation — all automatically.

---

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run the full pipeline on the sample dataset
python3 run_pipeline.py

# Generate a Chinese report
python3 run_pipeline.py --lang zh

# Generate a report from your own data
python3 run_pipeline.py --data path/to/your/file.csv --title "My Custom Report"

# Use the CLI (subcommands available)
python3 -m eda_report.cli report sample_data/employee_survey.csv --format html
```

---

## Output Example

Running the pipeline produces an `eda_output/` directory with:

```
eda_output/
├── eda_report.md              # Full report (Markdown)
├── eda_report.html            # Full report (HTML)
├── histograms.png             # Distribution of numeric features
├── boxplots.png               # Outlier detection
├── correlation_heatmap.png    # Feature correlation matrix
├── scatter_matrix.png         # Pairwise scatter plots
└── categorical_bars.png       # Categorical value counts
```

### Report Sections

1. **Data Overview** — shape, column types, memory usage, preview
2. **Descriptive Statistics** — mean, std, skew, kurtosis for numeric columns
3. **Data Quality** — missing value analysis, column type distribution
4. **Normality Tests** — Shapiro-Wilk test per numeric column
5. **Correlation Analysis** — Pearson/Spearman/Kendall matrix + heatmap
6. **Hypothesis Tests** — paired t-test, independent t-test, chi-square test
7. **Visualizations** — histograms, boxplots, correlation heatmap, scatter matrix, categorical bars

---

## Architecture

```
                         ┌─────────────┐
                         │   CSV / XLS  │
                         └──────┬──────┘
                                │
                         ┌──────▼──────┐
                         │  load.py    │  Data loading + type inference
                         └──────┬──────┘
                                │
                    ┌───────────┼───────────┐
                    │           │           │
             ┌──────▼────┐ ┌───▼────┐ ┌───▼──────────┐
             │ stats.py  │ │ vis.py │ │ report.py     │
             │ analysis  │ │ plots  │ │ markdown/html │
             └──────┬────┘ └───┬────┘ └───┬──────────┘
                    │           │           │
                    └───────────┼───────────┘
                                │
                         ┌──────▼──────┐
                         │   Report    │
                         │ (.md / .html)│
                         └─────────────┘
```

### Modules

| Module | Responsibility |
|--------|---------------|
| `load.py` | File loading (CSV/XLSX), type inference, missing value summary |
| `stats.py` | Descriptive stats, normality tests, correlation, t-tests, chi-square |
| `visualize.py` | Histograms, boxplots, correlation heatmap, scatter matrix, categorical bars |
| `report.py` | Markdown & HTML report generation, multi-language support |
| `cli.py` | Command-line interface with subcommands |
| `config.py` | YAML configuration loader |

---

## Usage

### Full Pipeline (Recommended)

```bash
python3 run_pipeline.py [--data path] [--lang en|zh] [--title "Title"] [--output-dir dir] [--format md|html|both]
```

### CLI Subcommands

```bash
# Descriptive statistics
python3 -m eda_report.cli describe data.csv

# Normality test
python3 -m eda_report.cli normality data.csv

# Correlation analysis
python3 -m eda_report.cli correlate data.csv --method spearman

# Paired t-test
python3 -m eda_report.cli ttest data.csv --col1 pre_score --col2 post_score

# Full report
python3 -m eda_report.cli report data.csv --format html --lang en
```

### Configuration

Customize defaults via `eda_report_config.yaml`:

```yaml
report:
  title: "My EDA Report"
  language: "en"
  output_format: "both"
  output_dir: "my_output"

analysis:
  correlation_method: "spearman"
  normality_test: true
  hypothesis_tests: true
```

Or override via environment variable:
```bash
EDA_OUTPUT_DIR=/tmp/reports python3 run_pipeline.py
```

---

## Sample Dataset

The project includes a synthetic **Employee Survey** dataset (`sample_data/employee_survey.csv`, 1000 rows, 13 columns) with realistic patterns:

- **Demographics**: age, gender, education level
- **Work info**: department, job role, level, experience years, weekly hours
- **Performance**: income, satisfaction score, performance score
- **Temporal**: date joined

The dataset includes engineered correlations and missing values for realistic analysis.

Generate fresh sample data anytime:
```bash
python3 sample_data/generate_data.py
```

---

## Project Structure

```
eda-report/
├── run_pipeline.py            # End-to-end pipeline entry point
├── eda_report_config.yaml     # Default configuration
├── eda_report/
│   ├── __init__.py
│   ├── cli.py                 # CLI with subcommands
│   ├── config.py              # Config loader
│   ├── load.py                # Data loading & type inference
│   ├── stats.py               # Statistical analysis
│   ├── visualize.py           # Matplotlib/seaborn plots
│   └── report.py              # Markdown & HTML report generation
├── sample_data/
│   ├── generate_data.py       # Data generation script
│   ├── employee_survey.csv    # Sample dataset (1000 rows)
│   └── sample.csv             # Original small sample
├── tests/
│   ├── test_load.py
│   ├── test_stats.py
│   ├── test_visualize.py
│   ├── test_report.py
│   └── test_integration.py
├── Makefile
├── requirements.txt
└── pyproject.toml
```

---

## Testing

```bash
# Run all tests with verbose output
make test

# Or directly with pytest
python3 -m pytest tests/ -v
```

---

## License

MIT
