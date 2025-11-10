**Mohmad Yaqoob**  
**DA25M017**

M.Tech, IIT Madras  
Assignment 8 – Ensemble Learning


# Bike Demand Prediction using Ensemble Learning  

## Overview  

This project explores ensemble learning methods to predict bike rental demand using the Bike Sharing Dataset.  
The goal is to understand how different ensemble techniques — Bagging, Boosting, and Stacking — perform compared to single models like Decision Tree and Linear Regression, while also analyzing the bias–variance trade-off and model diversity that underlie their performance improvements.

---

## Dataset  

The dataset contains hourly bike rental data with variables such as:  
- Temperature, Humidity, and Windspeed (numerical features)  
- Season, Month, Hour, Weekday, and Weather Situation (categorical features)  
- `cnt` – the target variable, representing total bike rentals per hour  

The dataset exhibits clear nonlinear relationships and cyclic behavior (e.g., rentals peaking during morning and evening rush hours), making it a good candidate for ensemble-based regression models.

---

## Project Objectives  

1. Preprocess and engineer features to handle cyclic time variables and categorical attributes.  
2. Train and evaluate baseline models (Decision Tree, Linear Regression).  
3. Implement ensemble methods – Bagging, Boosting, and Stacking – and compare their RMSE performance.  
4. Visualize and interpret results to understand how each method affects bias, variance, and overall prediction stability.  
5. Explain ensemble concepts such as model diversity, bias–variance trade-off, and meta-learning.

---

## Steps and Methodology  

### 1. Feature Engineering  

- **Cyclic Encoding:**  
  Hours and months were converted into sine and cosine components to represent their circular nature (e.g., hour 23 and hour 0 are close in time).  
  ```python
  df['sin_hour'] = np.sin(2 * np.pi * df['hr'] / 24)
  df['cos_hour'] = np.cos(2 * np.pi * df['hr'] / 24)
  ```
- **One-Hot Encoding:**  
  Categorical variables such as `season`, `mnth`, `hr`, `weekday`, and `weathersit` were converted into binary columns.

---

### 2. Exploratory Data Analysis (EDA)  

- **Target Distribution:**  
  The rental counts (`cnt`) are right-skewed, meaning most hours have low demand while peak hours have much higher rentals.  

- **Hourly Patterns:**  
  Average rentals peak at 8 AM and 5–6 PM, reflecting typical commuting behavior.  

- **Correlation Analysis:**  
  Strong positive correlation between `temp` and `atemp`, and moderate correlation between `temp` and `cnt`.  
  Humidity and windspeed show mild negative correlations with rental counts.  

---

### 3. Data Splitting and Scaling  

The dataset was split into training (80%) and testing (20%) sets.  
Continuous features were standardized using StandardScaler to ensure fair learning across models.

---

### 4. Baseline Models  

Two simple models were used as baselines:  

| Model | RMSE | Observation |
|--------|------|-------------|
| Decision Tree | 91.39 | Captures nonlinear relationships but highly variable. |
| Linear Regression | 100.45 | Stable but underfits; assumes linear trends. |

**Baseline chosen:** Decision Tree (RMSE = 91.39)

---

### 5. Bagging Regressor (Variance Reduction)  

Bagging builds multiple Decision Trees on random subsets of the data and averages their predictions.  
This reduces variance and makes the model more stable without changing its bias significantly.  

**Results:**  
- RMSE improved from 91.39 → 81.88  
- Bagging produced smoother, more consistent predictions.  

---

### 6. Gradient Boosting Regressor (Bias Reduction)  

Gradient Boosting trains trees sequentially, where each tree corrects the errors made by the previous one.  
It focuses on difficult examples and gradually improves accuracy.  

**Results:**  
- RMSE further dropped from 81.88 → 49.52  
- The model became more accurate and learned complex nonlinear patterns.  

**Interpretation:**  
Boosting significantly reduced bias while keeping variance under control.

---

### 7. Stacking Regressor (Combining Model Strengths)  

Stacking combines multiple diverse base learners and uses a meta-learner to learn the optimal way to combine their predictions.

**Base Learners (Level-0):**
- K-Nearest Neighbors Regressor  
- Bagging Regressor  
- Gradient Boosting Regressor  

**Meta-Learner (Level-1):**
- Ridge Regression – learns how to weigh the base learners’ outputs to make the best final prediction.

**Results:**
- RMSE = 50.43 (for 3-model version)
- Extended Stacking (with Random Forest, SVR, and Linear Regression added) achieved RMSE = 42.18

**Insight:**  
Stacking achieved the best generalization by blending models with complementary strengths, balancing both bias and variance effectively.

---

### 8. Error Analysis  

A comparison of error distributions shows:
- Linear Regression: wide error spread (underfitting).  
- Gradient Boosting: narrower error spread, centered near zero.  
- Stacking: tightest, most centered distribution — smallest errors overall.

This confirms Stacking’s stability and superior generalization.

---

### 9. Bias–Variance Trade-off Visualization  

A conceptual plot illustrates how ensemble methods navigate the trade-off:  
- Bagging reduces variance (moves left toward stability).  
- Boosting reduces bias (moves right toward optimal learning).  
- Stacking balances both (stays near the total error minimum).

This demonstrates how ensemble methods progressively approach the “sweet spot” of minimal total error.

---

### 10. Model Diversity Visualization  

A correlation heatmap was plotted using each model’s predictions.  
- High correlation (e.g., Decision Tree & Bagging: 0.99) means similar learning behavior.  
- Lower correlation (e.g., Decision Tree & Stacking: 0.88) shows diversity in predictions.  

Diversity among base learners is essential for Stacking’s success — it ensures each model contributes unique insights.

---

## Final Results  

| Model | RMSE | Key Strength |
|--------|------|--------------|
| Linear Regression | 100.45 | Simple, interpretable but underfits nonlinear trends. |
| Decision Tree | 91.39 | Captures nonlinearities but unstable. |
| Bagging | 81.88 | Reduces variance, stabilizes predictions. |
| Gradient Boosting | 49.52 | Reduces bias, captures complex relationships. |
| **Stacking (Extended)** | **42.18** | Best balance of bias and variance; most generalizable. |

---

## Key Insights  

1. Bagging reduced variance and improved consistency over a single Decision Tree.  
2. Boosting reduced bias and achieved a major improvement in accuracy.  
3. Stacking combined multiple model perspectives, achieving the best performance overall.  
4. Diversity among base learners is critical — stacking benefits when models think differently.  
5. Ensemble learning is not just about combining models, but combining their differences in learning styles.

---

## Conclusion  

This project demonstrates the power of ensemble learning for predictive modeling.  
Each method builds upon the previous one —  
- Bagging stabilizes,  
- Boosting refines, and  
- Stacking harmonizes.  

By blending the strengths of multiple algorithms, the final model achieved superior accuracy and generalization.  
The analysis also reinforces key machine learning principles like bias–variance trade-off and model diversity, showing how they interact to produce robust predictive systems.

---

## Tools and Libraries  

- Python 3.x  
- pandas, numpy  
- scikit-learn  
- seaborn, matplotlib  

---