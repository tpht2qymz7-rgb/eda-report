# EDA 报告

生成时间: 2026-04-24 00:17:39

## 1. 数据概览

- **行数 (样本数)**: 20
- **列数 (特征数)**: 8
- **内存占用**: 3.2 KB

### 列名与数据类型

| 列名                 | 数据类型    |   非空计数 |   唯一值 |
|:-------------------|:--------|-------:|------:|
| age                | int64   |     20 |    20 |
| income             | int64   |     20 |    20 |
| education_years    | int64   |     20 |     6 |
| experience_years   | int64   |     20 |    20 |
| gender             | str     |     20 |     2 |
| department         | str     |     20 |     3 |
| satisfaction_score | float64 |     20 |    13 |
| performance_score  | float64 |     20 |    15 |

### 前5行数据

|   age |   income |   education_years |   experience_years | gender   | department   |   satisfaction_score |   performance_score |
|------:|---------:|------------------:|-------------------:|:---------|:-------------|---------------------:|--------------------:|
|    28 |    55000 |                16 |                  4 | Male     | Engineering  |                  4.2 |                 3.8 |
|    34 |    72000 |                18 |                 10 | Female   | Marketing    |                  3.8 |                 4.1 |
|    45 |    95000 |                16 |                 22 | Male     | Sales        |                  4.5 |                 4.3 |
|    31 |    61000 |                17 |                  7 | Female   | Engineering  |                  3.9 |                 3.6 |
|    52 |   120000 |                20 |                 28 | Male     | Marketing    |                  4.1 |                 4.7 |

## 2. 描述性统计

| column             |   count |   mean |     std |   min |   25% |   50% |   75% |    max |    skew |   kurtosis |
|:-------------------|--------:|-------:|--------:|------:|------:|------:|------:|-------:|--------:|-----------:|
| age                |      20 |  36.85 |  7.6453 |    26 | 30.75 |  35.5 |  42.5 |     52 |  0.3508 |    -0.9855 |
| income             |      20 |  77000 | 21056.3 | 48000 | 60250 | 73500 | 92750 | 120000 |  0.4433 |    -0.8803 |
| education_years    |      20 |   17.1 |  1.4473 |    15 |    16 |    17 |    18 |     20 |  0.5707 |    -0.4143 |
| experience_years   |      20 |   12.9 |  7.7044 |     2 |  6.75 |  11.5 |  18.5 |     28 |  0.3493 |    -1.0154 |
| satisfaction_score |      20 |  4.025 |  0.3508 |   3.4 | 3.775 |  4.05 |   4.3 |    4.6 | -0.0634 |    -1.0476 |
| performance_score  |      20 |  4.015 |  0.4246 |   3.2 | 3.775 |  4.05 | 4.325 |    4.7 | -0.2294 |    -0.7911 |

## 3. 数据质量

- **总缺失单元格数**: 0

### 列类型分布

- **int64**: 4
- **str**: 2
- **float64**: 2

## 4. 正态性检验 (Shapiro-Wilk)

| column             |   statistic |   p_value | is_normal   |
|:-------------------|------------:|----------:|:------------|
| age                |      0.9575 |    0.4954 | True        |
| income             |      0.9524 |     0.405 | True        |
| education_years    |       0.916 |    0.0829 | True        |
| experience_years   |      0.9549 |    0.4485 | True        |
| satisfaction_score |      0.9697 |    0.7475 | True        |
| performance_score  |      0.9756 |    0.8665 | True        |

- 符合正态分布的列: age, income, education_years, experience_years, satisfaction_score, performance_score

## 5. 相关性分析

### Pearson 相关系数矩阵

|                    |    age |   income |   education_years |   experience_years |   satisfaction_score |   performance_score |
|:-------------------|-------:|---------:|------------------:|-------------------:|---------------------:|--------------------:|
| age                |      1 |   0.9965 |            0.8005 |             0.9987 |               0.1781 |              0.9119 |
| income             | 0.9965 |        1 |            0.8324 |             0.9937 |               0.1368 |              0.9166 |
| education_years    | 0.8005 |   0.8324 |                 1 |             0.7892 |               0.0881 |              0.8196 |
| experience_years   | 0.9987 |   0.9937 |            0.7892 |                  1 |               0.1879 |              0.9079 |
| satisfaction_score | 0.1781 |   0.1368 |            0.0881 |             0.1879 |                    1 |               0.326 |
| performance_score  | 0.9119 |   0.9166 |            0.8196 |             0.9079 |                0.326 |                   1 |

## 6. 假设检验

### 6.1 配对 t 检验: satisfaction_score vs performance_score

| 指标 | 值 |
| --- | --- |
| 统计量 (statistic) | 0.0985 |
| p 值 (p_value) | 0.9226 |
| 均值差 (mean_diff) | 0.0100 |
| 样本数 (n) | 20 |
| 是否显著 (significant) | 否 ✗ |

### 6.2 独立样本 t 检验: income by gender (Male vs Female)

| 指标 | 值 |
| --- | --- |
| Male 均值 (group1_mean) | 87500.0000 |
| Female 均值 (group2_mean) | 66500.0000 |
| 统计量 (statistic) | 2.5263 |
| p 值 (p_value) | 0.0211 |
| 是否显著 (significant) | 是 ✓ |
| Levene 统计量 | 2.8548 |
| Levene p 值 | 0.1083 |
| 方差齐性 (equal_variance) | 是 ✓ |

### 6.3 卡方检验: gender vs department

| 指标 | 值 |
| --- | --- |
| 统计量 (statistic) | 0.2857 |
| p 值 (p_value) | 0.8669 |
| 自由度 (dof) | 2 |
| 期望频数最小值 (expected_min) | 3.0000 |
| 期望频数最大值 (expected_max) | 3.5000 |
| 是否显著 (significant) | 否 ✗ |

## 7. 可视化

### histograms

![histograms](demo-output/histograms.png)

### boxplots

![boxplots](demo-output/boxplots.png)

### 相关性热力图

![相关性热力图](demo-output/correlation_heatmap.png)

### scatter_matrix

![scatter_matrix](demo-output/scatter_matrix.png)

### categorical_bars

![categorical_bars](demo-output/categorical_bars.png)
