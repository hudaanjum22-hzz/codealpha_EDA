# EDA Summary — Amazon Reviews Dataset

## Dataset Overview
- **Rows:** 40
- **Columns:** ['product_category', 'review_text', 'rating']
- **Categories:** ['Electronics', 'Home', 'Books', 'Clothing']

## Key Findings
1. **Average rating by category:**
product_category
Electronics    3.3
Books          3.2
Clothing       3.1
Home           3.1

2. **Review length vs. rating correlation:** r = 0.163
   (weak/no relationship — rating doesn't strongly depend on how much someone writes)

3. **Anomalies detected:** 0 word-count outliers,
   0 very short 5-star reviews (worth a second look for authenticity)

4. **Hypothesis test (ANOVA across categories):** F = 0.033, p = 0.992
   -> No statistically significant difference (small sample size)

5. **Data quality:** No missing values, no duplicate rows, all ratings within valid 1-5 range.

## Conclusion
The dataset is clean and well-structured. Clothing shows the lowest average
rating, while Electronics scores highest. With only 40 reviews, the ANOVA and
correlation tests don't reach statistical significance, so these category differences are
directional trends rather than confirmed effects — a larger sample would be needed to
confirm them. Review length shows little to no relationship with rating, suggesting
satisfaction drives short and long reviews about equally.
