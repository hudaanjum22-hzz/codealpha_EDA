What This Covers:
Meaningful questions framed before analysis (category effect on rating, review length vs. rating, anomalies, data quality)
Data structure exploration — shape, dtypes, unique categories, summary statistics
Trends, patterns & anomalies — average rating by category, review length correlation, IQR-based outlier detection
Hypothesis testing — one-way ANOVA across categories, Pearson correlation test for review length vs. rating
Data quality checks — missing values, duplicates, invalid ratings, label consistency


Files:
eda_amazon_review.py — main analysis script
amazon_reviews.csv — input dataset
eda_summary.md — auto-generated summary of key findings


Key Findings:
Electronics has the highest average rating (3.3); Clothing and Home are lowest (3.1)
No missing values, no duplicates, all ratings valid (1-5) — dataset is clean
With only 40 reviews, the category and review-length effects on rating are not statistically significant (p > 0.05) — real but small directional trends, not confirmed effects
Review length has little to no relationship with rating (r = 0.163)

How to Run:
pip3 install pandas numpy scipy
python3 eda_amazon_review.py
