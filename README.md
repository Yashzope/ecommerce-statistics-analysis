# E-Commerce Statistics Analysis

A hands-on, end-to-end Python project built to demonstrate core **statistics, probability, hypothesis testing, A/B testing, and regression concepts** used in Data Analyst / Data Scientist workflows.

## Tech Stack
- **Python 3** | **pandas** | **NumPy** | **SciPy** | **statsmodels** | **Matplotlib** | **Seaborn**

## Project Structure
```text
ecommerce-statistics-analysis/
├── data/
│   └── ecommerce_data.csv
├── src/
│   ├── 01_generate_data.py
│   ├── 02_descriptive_stats.py
│   ├── 03_probability_distributions.py
│   ├── 04_sampling_clt.py
│   ├── 05_hypothesis_testing.py
│   ├── 05b_extra_tests.py
│   └── 06_correlation_regression.py
├── charts/
├── requirements.txt
└── README.md
```

## Concepts Covered
1. **Descriptive Statistics** (`src/02_descriptive_stats.py`): Mean, Median, Mode, Range, Variance & SD (`n-1` Bessel's correction), Quartiles, IQR & Z-score outlier detection, Skewness, Kurtosis, Histogram & Boxplot.
2. **Probability & Distributions** (`src/03_probability_distributions.py`): Conditional probability, Bayes' Theorem, Bernoulli, Binomial, Poisson, Normal (68-95-99.7 rule), Uniform & Exponential distributions.
3. **Sampling & CLT** (`src/04_sampling_clt.py`): Simple Random, Stratified, Systematic & Cluster sampling, sampling bias, Central Limit Theorem & Standard Error.
4. **Inferential Statistics & A/B Testing** (`src/05_hypothesis_testing.py`, `src/05b_extra_tests.py`): Null/Alternative hypothesis, p-value, 95% CI, Welch's T-test, Type I/II errors, Statistical Power & sample size, Chi-Square (Independence & Goodness of Fit), One- & Two-Proportion Z-tests, One-Way & Two-Way ANOVA, Tukey's HSD post-hoc test.
5. **Correlation & Regression** (`src/06_correlation_regression.py`): Covariance, Pearson vs. Spearman correlation, causation vs. confounding, OLS Multiple Linear Regression, R-squared vs. Adjusted R-squared, homoscedasticity & multicollinearity (VIF).

## Key Visualizations

![Descriptive Statistics](charts/01_descriptive_stats.png)
![Continuous Distributions](charts/02_distributions.png)
![Central Limit Theorem](charts/03_clt.png)
![A/B Test Conversion](charts/04_ab_test.png)
![Correlation Heatmap](charts/05_correlation_heatmap.png)
![Regression and Residuals](charts/06_regression.png)

## How to Run Locally
```bash
git clone https://github.com/Yashzope/ecommerce-statistics-analysis.git
cd ecommerce-statistics-analysis
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt

python src/01_generate_data.py
python src/02_descriptive_stats.py
python src/03_probability_distributions.py
python src/04_sampling_clt.py
python src/05_hypothesis_testing.py
python src/05b_extra_tests.py
python src/06_correlation_regression.py
```
