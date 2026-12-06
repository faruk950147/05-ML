# Linear Regression — Complete Notes
## Beginner → Intermediate → Advanced

---

# 1. Regression Models

Regression is a Supervised Machine Learning technique used to predict numerical target values. Many regression problems predict continuous values (such as price or salary), while some regression models handle discrete numerical targets such as counts (for example, Poisson regression).

Important regression models available in Scikit-learn:

```python
LinearRegression
Ridge
Lasso
ElasticNet
BayesianRidge
HuberRegressor
RANSACRegressor
SGDRegressor
PassiveAggressiveRegressor
TheilSenRegressor
QuantileRegressor
TweedieRegressor
PoissonRegressor
GammaRegressor
```

---

# Beginner Level

# 2. What is Regression?

Regression is a Supervised Machine Learning technique used to predict a numerical target value. Many regression tasks predict continuous values; specialized regression models can also predict discrete numerical outcomes such as counts.

Examples:

- House Price Prediction
- Salary Prediction
- Temperature Prediction
- Sales Prediction
- Student Marks Prediction
- Car Price Prediction

Example:

```text
Area → House Price

1000 sq ft → 200000
1500 sq ft → 300000
2000 sq ft → 400000
```

Here:

```text
Input  = Area
Output = Price
```

Because Price is a numerical target, this is a Regression problem. In this example, the target is continuous.

---

# 3. What is Linear Regression?

Linear Regression is a supervised learning algorithm that models the expected value of a numerical target as a function that is linear in the model coefficients. With transformed features (such as x²), it can also represent curved relationships with the original input.

Basic equation:

```text
ŷ = mx + c
```

Where:

```text
ŷ = Predicted value
x = Input feature
m = Slope
c = Intercept
```

Example:

```text
ŷ = 2x + 5
```

If:

```text
x = 10
```

Then:

```text
ŷ = 2(10) + 5
ŷ = 25
```

Prediction = 25

---

# 4. Simple Linear Regression

Simple Linear Regression uses one independent variable to predict one dependent variable.

Formula:

```text
ŷ = mx + c
```

Example:

```text
Hours Studied → Exam Marks

1 → 20
2 → 40
3 → 60
4 → 80
```

Relationship:

```text
Marks = 20 × Hours
```

Therefore:

```text
ŷ = 20x
```

If a student studies 5 hours:

```text
ŷ = 20 × 5
ŷ = 100
```

Predicted marks = 100

Note: This is a mathematical example, not a guarantee that real exam marks increase linearly with study hours.

---

# 5. Independent and Dependent Variables

## Independent Variable

The input variable used to make a prediction.

Also called:

- Feature
- Predictor
- Input
- X

Example:

```text
House Area
```

## Dependent Variable

The numerical value we want to predict.

Also called:

- Target
- Output
- Y

Example:

```text
House Price
```

Relationship:

```text
Area → Price
 X      Y
```

---

# 6. Slope (m)

## What is Slope?

Slope tells us how much the predicted Y changes when X increases by one unit.

Formula:

```text
m = Σ[(xi - x̄)(yi - ȳ)] / Σ[(xi - x̄)²]
```

Where:

```text
m  = Slope
xi = Individual X value
yi = Individual Y value
x̄ = Mean of X
ȳ = Mean of Y
```

## Example

Given:

```text
x = [1000, 1500, 2000]

y = [200, 300, 400]
```

### Step 1: Calculate Mean of X

```text
x̄ = (1000 + 1500 + 2000) / 3

x̄ = 4500 / 3

x̄ = 1500
```

### Step 2: Calculate Mean of Y

```text
ȳ = (200 + 300 + 400) / 3

ȳ = 900 / 3

ȳ = 300
```

### Step 3: Calculate Deviations

| xi - x̄ | yi - ȳ | (xi - x̄)(yi - ȳ) Product|(xi - x̄)² Squared X deviation |
|--------|--------|-------------------------|---------------------|
| -500   | -100   | 50000                   | 250000              |
| 0      | 0      | 0                       | 0                   |
| 500    | 100    | 50000                   | 250000              |

Calculate numerator:

```text
Σ[(xi - x̄)(yi - ȳ)]

= 50000 + 0 + 50000

= 100000
```

Calculate denominator:

```text
Σ[(xi - x̄)²]

= 250000 + 0 + 250000

= 500000
```

Calculate slope:

```text
m = 100000 / 500000

m = 0.2
```

Therefore:

```text
Slope = 0.2
```

### Interpretation

For every 1-unit increase in X, the predicted Y increases by 0.2 units.

## Python Implementation

```python
x = [1000, 1500, 2000]
y = [200, 300, 400]

x_mean = sum(x) / len(x)
y_mean = sum(y) / len(y)

numerator = sum(
    (xi - x_mean) * (yi - y_mean)
    for xi, yi in zip(x, y)
)

denominator = sum(
    (xi - x_mean) ** 2
    for xi in x
)

m = numerator / denominator

print("Slope:", m)
```

Output:

```text
Slope: 0.2
```

---

# 7. Intercept (c)

## What is Intercept?

Intercept is the model's predicted value of Y when X = 0. In multiple regression, it is the predicted target when all input features are zero. This value may not have a useful real-world interpretation if zero is outside the observed data range.

Formula:

```text
c = ȳ - mx̄
```

Using the previous example:

```text
x̄ = 1500
ȳ = 300
m = 0.2
```

Calculation:

```text
c = 300 - (0.2 × 1500)

c = 300 - 300

c = 0
```

Therefore:

```text
Intercept = 0
```

Final Regression Equation:

```text
ŷ = mx + c

ŷ = 0.2x + 0

ŷ = 0.2x
```

### Interpretation

When X = 0, the model predicts Y = 0.

The intercept is where the regression line crosses the Y-axis.

## Python

```python
m = 0.2
x_mean = 1500
y_mean = 300

c = y_mean - m * x_mean

print("Intercept:", c)
```

Output:

```text
Intercept: 0.0
```

---

# 8. Prediction Formula

Formula:

```text
ŷ = mx + c
```

Using the previous model:

```text
m = 0.2
c = 0
```

If:

```text
x = 2500
```

Then:

```text
ŷ = 0.2(2500) + 0

ŷ = 500
```

Prediction = 500

## Python

```python
m = 0.2
c = 0
x = 2500

prediction = m * x + c

print("Prediction:", prediction)
```

Output:

```text
Prediction: 500.0
```

---

# 9. Residual / Error

Residual is the difference between the actual value and predicted value.

Formula:

```text
Residual = y - ŷ
```

Example:

```text
Actual = 100
Predicted = 90
```

Calculation:

```text
Residual = 100 - 90

Residual = 10
```

Python:

```python
actual = 100
predicted = 90

residual = actual - predicted

print("Residual:", residual)
```

Output:

```text
Residual: 10
```

Important:

```text
Positive residual:
Actual > Predicted

Negative residual:
Actual < Predicted

Zero residual:
Actual = Predicted
```

---

# 10. Cost Function

A Cost Function measures how far predictions are from actual values.

The goal of Linear Regression is to minimize the cost function.

A common cost function is Mean Squared Error (MSE).

Formula:

```text
J(m,c) = (1/n) Σ(yi - ŷi)²
```

Where:

```text
n  = Number of observations
yi = Actual value
ŷi = Predicted value
```

Example:

```text
Actual:
[10, 20]

Predicted:
[12, 18]
```

Errors:

```text
10 - 12 = -2
20 - 18 = 2
```

Squared errors:

```text
(-2)² = 4
2² = 4
```

Calculation:

```text
MSE = (4 + 4) / 2

MSE = 4
```

Cost = 4

---

# 11. MAE — Mean Absolute Error

MAE measures the average absolute difference between actual and predicted values.

Formula:

```text
MAE = (1/n) Σ|yi - ŷi|
```

Example:

```text
Actual:
[10, 20]

Predicted:
[12, 18]
```

Absolute errors:

```text
|10 - 12| = 2
|20 - 18| = 2
```

Calculation:

```text
MAE = (2 + 2) / 2

MAE = 2
```

Python:

```python
from sklearn.metrics import mean_absolute_error

y_true = [10, 20]
y_pred = [12, 18]

mae = mean_absolute_error(y_true, y_pred)

print("MAE:", mae)
```

Output:

```text
MAE: 2.0
```

Interpretation:

```text
MAE = 0
→ Perfect predictions on these observations.

Lower MAE
→ Smaller average absolute prediction error.
```

MAE is expressed in the same unit as the target.

---

# 12. MSE — Mean Squared Error

MSE measures the average squared difference between actual and predicted values.

Formula:

```text
MSE = (1/n) Σ(yi - ŷi)²
```

Example:

```text
Actual:
[10, 20]

Predicted:
[12, 18]
```

Errors:

```text
[-2, 2]
```

Squared errors:

```text
[4, 4]
```

Calculation:

```text
MSE = (4 + 4) / 2

MSE = 4
```

Python:

```python
from sklearn.metrics import mean_squared_error

y_true = [10, 20]
y_pred = [12, 18]

mse = mean_squared_error(y_true, y_pred)

print("MSE:", mse)
```

Output:

```text
MSE: 4.0
```

Important:

MSE penalizes large errors more heavily because the errors are squared.

MSE is expressed in squared target units.

---

# 13. RMSE — Root Mean Squared Error

RMSE is the square root of MSE.

Formula:

```text
RMSE = √MSE
```

Example:

```text
MSE = 4

RMSE = √4

RMSE = 2
```

Python:

```python
import math

mse = 4

rmse = math.sqrt(mse)

print("RMSE:", rmse)
```

Output:

```text
RMSE: 2.0
```

Advantage:

RMSE is expressed in the same unit as the target.

It penalizes large errors more heavily than MAE.

---

# 14. R² Score — Coefficient of Determination

R² measures how much variation in the target is explained by the model relative to a mean-baseline model.

Formula:

```text
R² = 1 - (SSres / SStot)
```

Where:

```text
SSres = Σ(yi - ŷi)²

SStot = Σ(yi - ȳ)²
```

Example:

```text
Actual:
[10, 20, 30]

Predicted:
[12, 18, 28]
```

Calculate mean:

```text
ȳ = (10 + 20 + 30) / 3

ȳ = 20
```

Calculate SSres:

```text
SSres = (10-12)² + (20-18)² + (30-28)²

      = 4 + 4 + 4

      = 12
```

Calculate SStot:

```text
SStot = (10-20)² + (20-20)² + (30-20)²

      = 100 + 0 + 100

      = 200
```

Calculate R²:

```text
R² = 1 - (12 / 200)

   = 1 - 0.06

   = 0.94
```

Therefore:

```text
R² = 0.94
```

Interpretation:

```text
R² = 1
→ Perfect fit on the evaluated observations.

R² = 0
→ Same performance as predicting the evaluation-set mean.

R² < 0
→ Worse than predicting the evaluation-set mean.
```

Important:

R² can be negative, especially when the model performs poorly on unseen data.

Python:

```python
from sklearn.metrics import r2_score

y_true = [10, 20, 30]
y_pred = [12, 18, 28]

r2 = r2_score(y_true, y_pred)

print("R2 Score:", r2)
```

Output:

```text
R2 Score: 0.94
```

---

# 15. Train-Test Split

We divide a dataset into:

```text
Training Data
Testing Data
```

Example:

```text
100 samples

80 → Training
20 → Testing
```

Python:

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
```

Explanation:

```text
test_size=0.2
→ 20% testing data.

Remaining 80%
→ Training data.

random_state=42
→ Makes the split reproducible.
```

Why?

We use testing data to evaluate how the model performs on unseen observations. Do not use the test set to choose features, tune hyperparameters, or repeatedly make modeling decisions; use validation data or cross-validation for those tasks.

---

# 16. Build Linear Regression Model

Python:

```python
from sklearn.linear_model import LinearRegression

model = LinearRegression()

model.fit(X_train, y_train)
```

Explanation:

```text
LinearRegression()
→ Creates an Ordinary Least Squares regression model.

fit()
→ Learns the model parameters from training data.
```

Important:

Scikit-learn's LinearRegression uses Ordinary Least Squares (OLS) and a numerical least-squares solver.

It does not use Gradient Descent by default.

---

# 17. Prediction

Python:

```python
y_pred = model.predict(X_test)
```

Example:

```text
Actual:
[200, 300, 400]

Predicted:
[210, 290, 390]
```

The model predicts target values using the input features.

---

# 18. Coefficients

A coefficient represents the change in the model's predicted target when a feature increases by one unit, holding all other features constant. This is a model-based association and does not by itself establish a causal effect.

Python:

```python
print("Coefficients:", model.coef_)
```

Example:

```text
Coefficient = 0.2
```

For a one-feature model:

```text
If X increases by 1 unit,
predicted Y increases by 0.2 units.
```

For Multiple Linear Regression, each coefficient is interpreted while holding the other features constant.

Important:

Coefficient interpretation describes the model's relationship. It does not automatically prove causation.

---

# 19. Intercept in Scikit-Learn

Python:

```python
print("Intercept:", model.intercept_)
```

Example:

```text
Intercept = 5
```

Equation:

```text
ŷ = 2x + 5
```

The intercept is the predicted target when all input features are zero.

---

# 20. Multiple Linear Regression

## 1. What is Multiple Linear Regression?

Multiple Linear Regression is a Machine Learning algorithm used to predict a target value using two or more input features.

**Formula:**

y = b₀ + b₁x₁ + b₂x₂ + ... + bₙxₙ + ε

**Explanation:**

y  → Output / Target

b₀ → Intercept (Bias)

x₁, x₂, ..., xₙ → Input Features

b₁, b₂, ..., bₙ → Coefficients / Weights

n → Total number of features

ε → Error term

Suppose we want to predict house prices using two features:

Age → Age of the house

Size → Size of the house (sqft)

Price → House price (Target)

---

2. ### Dataset

| House  | Age   | Size (sqft) | Price  |
|--------|-------|-------------|--------|
| 1      | 5     | 1000        | 300000 |
| 2      | 10    | 1200        | 350000 |
| 3      | 15    | 1500        | 425000 |
| 4      | 20    | 1800        | 500000 |
| 5      | 25    | 2000        | 550000 |
| 6      | 8     | 1100        | 325000 |
| 7      | 12    | 1400        | 400000 |
| 8      | 18    | 1600        | 450000 |
| 9      | 22    | 1900        | 525000 |
| 10     | 30    | 2200        | 600000 |

### Goal

Predict the price of a new house.

**Given:**

Age = 10

Size = 1300

We need to calculate the predicted house price.

---

## 3. Simple Linear vs Multiple Linear Regression

### Simple Linear Regression

Uses only one independent input feature.

Formula:

ŷ = b₀ + b₁x₁

Example:

House Size → House Price

### Multiple Linear Regression

Uses two or more independent input features.

Formula:

ŷ = b₀ + b₁x₁ + b₂x₂

Example:

House Age

House Size

↓

House Price

---

## 4. Important Mathematical Terms

### 4.1 Independent Variables

Independent variables are the input features used to predict the target.

Example:

x₁ = Age

x₂ = Size

### 4.2 Dependent Variable

The dependent variable is the output or target we want to predict.

y = House Price

### 4.3 Coefficients

Coefficients represent how much the predicted target changes when a feature increases by one unit, keeping other features constant.

b₁ = Age Coefficient

b₂ = Size Coefficient

### 4.4 Intercept

Intercept represents the predicted target value when all input features are zero.

b₀ = Intercept

---

## 5. Mean Calculation

Mean is the average value of a dataset.

**Formula:**

Mean = Sum of all values / Total number of values

Mathematically:

x̄ = Σx / n

Where:

x̄ = Mean

Σx = Sum of all values

n = Total number of samples

### 5.1 Age Mean

Age = 5, 10, 15, 20, 25, 8, 12, 18, 22, 30

Sum = 165

Mean = 165 / 10

Age Mean = 16.5

### 5.2 Size Mean

Sum = 15700

Mean = 15700 / 10

Size Mean = 1570

### 5.3 Price Mean

Sum = 4425000

Mean = 4425000 / 10

Price Mean = 442500

### Final Mean Values

Age Mean = 16.5

Size Mean = 1570

Price Mean = 442500

---

## 6. Least Squares Method

Least Squares Method is used to find the best coefficients that minimize the sum of squared prediction errors.

### Step 1: Prediction Formula

ŷ = b₀ + b₁x₁ + b₂x₂

### Step 2: Calculate Residual

Residual is the difference between actual and predicted values.

Residual = Actual - Predicted

Mathematically:

e = y - ŷ

### Step 3: Squared Error

Squared Error = (y - ŷ)²

### Step 4: Sum of Squared Errors

SSE = Σ(y - ŷ)²

### Objective

Find the coefficients that minimize SSE.

Minimize:

SSE = Σ(y - b₀ - b₁x₁ - b₂x₂)²

---

## 7. Mathematical Derivation Using Partial Derivatives

Our model:

ŷ = b₀ + b₁x₁ + b₂x₂

Cost Function:

J = Σ(y - b₀ - b₁x₁ - b₂x₂)²

To minimize the Cost Function, we calculate partial derivatives.

### Step 1: Derivative with Respect to b₀

∂J/∂b₀ = -2Σ(y - b₀ - b₁x₁ - b₂x₂)

Set derivative equal to zero:

-2Σ(y - b₀ - b₁x₁ - b₂x₂) = 0

Divide both sides by -2:

Σ(y - b₀ - b₁x₁ - b₂x₂) = 0

### Step 2: Derivative with Respect to b₁

∂J/∂b₁ = -2Σx₁(y - b₀ - b₁x₁ - b₂x₂)

Set derivative equal to zero:

-2Σx₁(y - b₀ - b₁x₁ - b₂x₂) = 0

Divide both sides by -2:

Σx₁(y - b₀ - b₁x₁ - b₂x₂) = 0

### Step 3: Derivative with Respect to b₂

∂J/∂b₂ = -2Σx₂(y - b₀ - b₁x₁ - b₂x₂)

Set derivative equal to zero:

-2Σx₂(y - b₀ - b₁x₁ - b₂x₂) = 0

Divide both sides by -2:

Σx₂(y - b₀ - b₁x₁ - b₂x₂) = 0

These equations are called Normal Equations.

---

## 8. Normal Equations

For Multiple Linear Regression with two input features:

### Equation 1:

nb₀ + b₁Σx₁ + b₂Σx₂ = Σy

### Equation 2:

b₀Σx₁ + b₁Σx₁² + b₂Σx₁x₂ = Σx₁y

### Equation 3:

b₀Σx₂ + b₁Σx₁x₂ + b₂Σx₂² = Σx₂y

### Calculated Summations

Term  Value 
n       10 
Σx₁     165 
Σx₂     15,700 
Σy      4,425,000 
Σx₁²    3,291 
Σx₂²    26,110,000 
Σx₁x₂   287,700 
Σx₁y    80,175,000 
Σx₂y    7,312,500,000 

---

## 9. Calculation of Regression Coefficients (b₀, b₁, b₂)

### Step 1: Given Equations

Equation (1):

10b₀ + 165b₁ + 15700b₂ = 4425000

Equation (2):

165b₀ + 3291b₁ + 287700b₂ = 80175000

Equation (3):

15700b₀ + 287700b₁ + 26110000b₂ = 7312500000

### Step 2: Find b₀ from Equation (1)

Divide Equation (1) by 10:

b₀ + 16.5b₁ + 1570b₂ = 442500

Therefore,

b₀ = 442500 - 16.5b₁ - 1570b₂

### Step 3: Substitute b₀ into Equation (2)

165(442500 - 16.5b₁ - 1570b₂) + 3291b₁ + 287700b₂ = 80175000

73012500 - 2722.5b₁ - 259050b₂ + 3291b₁ + 287700b₂ = 80175000

Combine like terms:

73012500 + 568.5b₁ + 28650b₂ = 80175000

568.5b₁ + 28650b₂ = 80175000 - 73012500

**Equation (A):**

568.5b₁ + 28650b₂ = 7162500

### Step 4: Substitute b₀ into Equation (3)

15700(442500 - 16.5b₁ - 1570b₂) + 287700b₁ + 26110000b₂ = 7312500000

6947250000 - 259050b₁ - 24649000b₂ + 287700b₁ + 26110000b₂ = 7312500000

Combine like terms:

6947250000 + 28650b₁ + 1461000b₂ = 7312500000

28650b₁ + 1461000b₂ = 7312500000 - 6947250000

**Equation (B):**

28650b₁ + 1461000b₂ = 365250000

---

### Step 5: Solve the Two Equations Using Elimination Method

Our goal is to find the values of b₁ and b₂.

**Given Equations:**

Equation (A):

568.5b₁ + 28650b₂ = 7162500

Equation (B):

28650b₁ + 1461000b₂ = 365250000

**Step 1: Understand the Elimination Method**

Elimination means removing one variable by making its coefficients equal in two equations.

For example:

2x + 3y = 12

2x + y = 8

Subtracting:

2x - 2x + 3y - y = 12 - 8

2y = 4

y = 2

Here, x is eliminated because its coefficients are equal.

We will use the same method to eliminate b₁.

**Step 2: Make the Coefficients of b₁ Equal**

In Equation (A), the coefficient of b₁ is 568.5.

In Equation (B), the coefficient of b₁ is 28650.

To make them equal, multiply Equation (A) by 28650.

Equation (A):

568.5b₁ + 28650b₂ = 7162500

Multiply both sides by 28650:

28650 × 568.5b₁ + 28650 × 28650b₂ = 28650 × 7162500

16287525b₁ + 820822500b₂ = 205205625000

New Equation (A):

16287525b₁ + 820822500b₂ = 205205625000

**Step 3: Multiply Equation (B) by 568.5**

Equation (B):

28650b₁ + 1461000b₂ = 365250000

Multiply both sides by 568.5:

568.5 × 28650b₁ + 568.5 × 1461000b₂ = 568.5 × 365250000

16287525b₁ + 830578500b₂ = 207644625000

New Equation (B):

16287525b₁ + 830578500b₂ = 207644625000

**Step 4: Subtract Equation (A) from Equation (B)**

16287525b₁ + 830578500b₂ = 207644625000

16287525b₁ + 820822500b₂ = 205205625000

Subtracting:

(16287525 - 16287525)b₁ + (830578500 - 820822500)b₂ = 207644625000 - 205205625000

0b₁ + 9756000b₂ = 2439000000

Therefore:

9756000b₂ = 2439000000

Here, b₁ is eliminated because its coefficients are equal.

**Step 5: Calculate b₂**

Divide both sides by 9756000:

b₂ = 2439000000 / 9756000

b₂ = 250

Therefore:

b₂ = 250

**Step 6: Calculate b₁**

Now, substitute b₂ = 250 into Equation (A).

568.5b₁ + 28650b₂ = 7162500

568.5b₁ + 28650 × 250 = 7162500

568.5b₁ + 7162500 = 7162500

568.5b₁ = 7162500 - 7162500

568.5b₁ = 0

Divide both sides by 568.5:

b₁ = 0 / 568.5

b₁ = 0

**Final Answer:**

b₁ = 0

b₂ = 250

---

### Step 6: Calculate b₀

We already have:

b₀ = 442500 - 16.5b₁ - 1570b₂

Substitute:

b₁ = 0

b₂ = 250

Therefore:

b₀ = 442500 - 16.5(0) - 1570(250)

b₀ = 442500 - 0 - 392500

b₀ = 442500 - 392500

**b₀ = 50000**

---

## 10. Final Regression Coefficients

b₀ = 50000

b₁ = 0

b₂ = 250

### Final Regression Equation

General Formula:

ŷ = b₀ + b₁X₁ + b₂X₂

Substitute the coefficients:

ŷ = 50000 + 0X₁ + 250X₂

Therefore:

**ŷ = 50000 + 250X₂**

---

## 11. Prediction of New House Price

Now, we have calculated all the regression coefficients.

**Given:**

Age (X₁) = 10

Size (X₂) = 1300 sqft

b₀ = 50000

b₁ = 0

b₂ = 250

We need to predict the price of a new house.

### Step 1: Prediction Formula

ŷ = b₀ + b₁X₁ + b₂X₂

### Step 2: Substitute the Values

ŷ = 50000 + 0(10) + 250(1300)

### Step 3: Calculate Each Term

0 × 10 = 0

250 × 1300 = 325000

Therefore:

ŷ = 50000 + 0 + 325000

### Step 4: Calculate Final Prediction

ŷ = 50000 + 325000

**ŷ = 375000**

### Final Answer

Predicted House Price = 375000

The predicted price of the new house is 375000.

---

## 12. Interpretation of Regression Coefficients

### 12.1 Intercept (b₀)

b₀ = 50000

The intercept is 50000. It represents the predicted house price when all input features are zero.

### 12.2 Age Coefficient (b₁)

b₁ = 0

The Age coefficient is zero. In this particular dataset, Age does not contribute to the predicted price when Size is included in the model.

### 12.3 Size Coefficient (b₂)

b₂ = 250

The Size coefficient is 250.

It means that when house size increases by 1 sqft, the predicted house price increases by 250, keeping Age constant.

### Important Note

The Age coefficient being zero does not mean that house age has no effect on real-world house prices.

It happens because of the relationship between the features and target values in this particular dataset.

---

## 13. Final Summary

Multiple Linear Regression uses two or more independent input features to predict a dependent target variable.

In this example:

Input Features:

X₁ = Age

X₂ = Size

Target:

Y = House Price

Calculated Coefficients:

b₀ = 50000

b₁ = 0

b₂ = 250

Final Model:

ŷ = 50000 + 250X₂

Given:

Age = 10

Size = 1300

Final Prediction:

**Predicted House Price = 375000**

9. Matrix Mathematics

Matrix Mathematics is an important method for solving Multiple Linear Regression efficiently.

Normal Equation Formula

β = (XᵀX)⁻¹XᵀY

Where:

X     = Feature Matrix

Xᵀ    = Transpose of Feature Matrix

Y     = Target Matrix

β     = Coefficient Matrix

(XᵀX)⁻¹ = Inverse of Matrix XᵀX

Step 1: Feature Matrix (X)

The first column contains 1 for the intercept.

X =

[1   5   1000]
[1  10   1200]
[1  15   1500]
[1  20   1800]
[1  25   2000]
[1   8   1100]
[1  12   1400]
[1  18   1600]
[1  22   1900]
[1  30   2200]

Dimensions:

X = 10 × 3

Step 2: Target Matrix (Y)

Y =

[300000]
[350000]
[425000]
[500000]
[550000]
[325000]
[400000]
[450000]
[525000]
[600000]

Dimensions:

Y = 10 × 1

Step 3: Transpose of X

Transpose changes rows into columns and columns into rows.

Xᵀ = 3 × 10

Step 4: Calculate XᵀX

XᵀX =

[   10      165       15700     ]

[  165     3291      287700     ]

[15700   287700    26110000     ]

Dimensions:

(3 × 10) × (10 × 3) = 3 × 3

Step 5: Calculate XᵀY

XᵀY =

[4425000     ]

[80175000    ]

[7312500000  ]

Dimensions:

(3 × 10) × (10 × 1) = 3 × 1

Step 6: Apply Normal Equation

β = (XᵀX)⁻¹XᵀY

Final result:

β =

[50000]
[    0]
[  250]

Therefore:

b0 = 50000
b1 = 0
b2 = 250

10. Final Trained Model

Original Model:

ŷ = b0 + b1x1 + b2x2

Substitute coefficients:

ŷ = 50000 + 0x1 + 250x2

Final Equation:

ŷ = 50000 + 250x2

In this particular dataset, the Age coefficient is zero. This means Age contributes no additional linear predictive effect when Size is held constant.

11. New House Price Prediction

Given:

Age = 10

Size = 1300

Trained Model:

ŷ = 50000 + 0x1 + 250x2

Substitute values:

ŷ = 50000 + 0(10) + 250(1300)

Calculate:

0 × 10 = 0

250 × 1300 = 325000

Therefore:

ŷ = 50000 + 0 + 325000

ŷ = 375000

Final Prediction:

Predicted House Price = 375000

12. Prediction Error Calculation

Error measures the difference between actual and predicted values.

Formula

Error = Actual - Predicted

Suppose:

Actual Price = 380000

Predicted Price = 375000

Then:

Error = 380000 - 375000

Error = 5000

Absolute Error

AE = |Actual - Predicted|

AE = |380000 - 375000|

AE = 5000

13. Cost Function — Mean Squared Error (MSE)

MSE measures the average squared difference between actual and predicted values.

Formula

MSE = (1/m) × Σ(y - ŷ)²

Where:

m = Total number of samples

y = Actual value

ŷ = Predicted value

For our dataset, all training predictions are exact because the target values were constructed from a perfectly linear formula. This describes training fit only and does not establish performance on unseen data.

MSE = (0² + 0² + ... + 0²) / 10

MSE = 0

Therefore:

MSE = 0

A lower MSE generally indicates smaller prediction errors.

14. Root Mean Squared Error (RMSE)

RMSE is the square root of Mean Squared Error.

Formula

RMSE = √MSE

For our dataset:

RMSE = √0

RMSE = 0

RMSE has the same unit as the target variable.

15. R-Squared (R²)

R-Squared measures how much of the variation in the target variable is explained by the model.

Formula

R² = 1 - (SSres / SStot)

Where:

SSres = Σ(y - ŷ)²

SStot = Σ(y - ȳ)²

For our dataset:

SSres = 0

Therefore:

R² = 1 - 0/SStot

R² = 1

Interpretation:

R² = 1  → Perfect fit on the evaluated observations

R² = 0  → Same squared-error performance as predicting the evaluation-set mean

R² < 0  → Worse than predicting the mean

Note: An R² score of 1 on training data does not guarantee perfect predictions on unseen data.

16. Gradient Descent Mathematics

Gradient Descent is an optimization algorithm used to minimize the Cost Function by repeatedly updating model coefficients.

Cost Function

J(b0, b1, b2) =

(1/2m) × Σ(ŷ - y)²

Prediction Formula

ŷ = b0 + b1x1 + b2x2

Partial Derivative of b0

∂J/∂b0 = (1/m) × Σ(ŷ - y)

Partial Derivative of b1

∂J/∂b1 = (1/m) × Σ(ŷ - y)x1

Partial Derivative of b2

∂J/∂b2 = (1/m) × Σ(ŷ - y)x2

Gradient Descent Update Rules

b0 = b0 - α(∂J/∂b0)

b1 = b1 - α(∂J/∂b1)

b2 = b2 - α(∂J/∂b2)

Where:

α = Learning Rate

The process repeats until the Cost Function becomes sufficiently small or another stopping condition is reached.

17. Normal Equation vs Gradient Descent

Normal Equation

Gradient Descent

Direct mathematical solution

Iterative optimization

Uses matrix calculation

Uses derivatives

No learning rate required

Learning rate required

Matrix inverse can be expensive

Can be practical for large datasets or many parameters, depending on the solver and learning-rate setup

No iterations required

Multiple iterations required

18. Python Implementation from Scratch

import numpy as np

# Input Features
age = np.array([
    5, 10, 15, 20, 25,
    8, 12, 18, 22, 30
])

size = np.array([
    1000, 1200, 1500, 1800, 2000,
    1100, 1400, 1600, 1900, 2200
])

# Target
y = np.array([
    300000, 350000, 425000, 500000, 550000,
    325000, 400000, 450000, 525000, 600000
])

# Feature Matrix
X = np.column_stack((
    np.ones(len(age)),
    age,
    size
))

# Normal Equation
beta = np.linalg.lstsq(X, y, rcond=None)[0]

# Coefficients
b0, b1, b2 = beta

print("Intercept:", b0)
print("Age Coefficient:", b1)
print("Size Coefficient:", b2)

# New House
new_house = np.array([1, 10, 1300])

# Prediction
prediction = new_house @ beta

print("Predicted Price:", prediction)

Expected Output:

Intercept: 50000
Age Coefficient: 0
Size Coefficient: 250
Predicted Price: 375000

19. Python Implementation Using Scikit-Learn

Scikit-Learn provides a ready-made LinearRegression model.

Step 1: Import Libraries

import numpy as np

from sklearn.linear_model import LinearRegression

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

Step 2: Prepare Dataset

X = np.array([
    [5, 1000],
    [10, 1200],
    [15, 1500],
    [20, 1800],
    [25, 2000],
    [8, 1100],
    [12, 1400],
    [18, 1600],
    [22, 1900],
    [30, 2200]
])

y = np.array([
    300000, 350000, 425000, 500000, 550000,
    325000, 400000, 450000, 525000, 600000
])

Step 3: Create Model

model = LinearRegression()

Step 4: Train Model

model.fit(X, y)

Step 5: Get Coefficients

print("Intercept:", model.intercept_)

print("Coefficients:", model.coef_)

Step 6: Predict New House Price

new_house = np.array([[10, 1300]])

prediction = model.predict(new_house)

print("Predicted Price:", prediction[0])

Step 7: Evaluate Model

y_pred = model.predict(X)

print("MAE:", mean_absolute_error(y, y_pred))

print("MSE:", mean_squared_error(y, y_pred))

print("R2 Score:", r2_score(y, y_pred))

Important: In this example, predictions are made on X, the same data used to fit the model. These are training metrics, not an estimate of performance on unseen data. Use a separate test set for generalization evaluation.

20. Train-Test Split

Train-Test Split divides the dataset into two parts.

Training Data → Used to train the model

Testing Data → Used to evaluate the model

Example:

80% → Training Data

20% → Testing Data

Python Code

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = LinearRegression()

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Predictions:", y_pred)

print("Actual:", y_test)

21. Assumptions of Multiple Linear Regression

1. Linearity in Parameters

The conditional mean of the target should be correctly represented by a function that is linear in the model coefficients. Transformations such as x² can represent curved relationships with the original feature.

2. Independence of Errors

For the usual classical analysis, errors should be independent across observations. Repeated measurements, groups, and time-series data may violate this assumption.

3. Zero Conditional Mean (Exogeneity)

The expected error given the input features should be zero: E(error | X) = 0. This is a central condition for unbiased OLS coefficient estimates.

4. Homoscedasticity

Residual variance should remain approximately constant across predicted values. Heteroscedasticity can make conventional standard errors unreliable; robust standard errors may be appropriate.

5. No Perfect Multicollinearity

Independent features should not have perfect linear relationships with one another.

6. Normality of Errors

Normally distributed errors are useful for exact small-sample classical statistical inference. Normality is not required for OLS coefficients to be unbiased when the zero-conditional-mean assumption holds.

7. Outliers and Influential Observations

Extreme or high-leverage observations can significantly influence regression coefficients and should be investigated.

22. Complete Machine Learning Workflow

1. Collect Dataset

       ↓

2. Data Preprocessing

       ↓

3. Handle Missing Values

       ↓

4. Feature Selection

       ↓

5. Train-Test Split

       ↓

6. Create Model

       ↓

7. Model Training

       ↓

8. Model Prediction

       ↓

9. Model Evaluation

       ↓

10. Deploy Model

23. Advantages of Multiple Linear Regression

Easy to understand and implement.

Uses multiple input features.

Computationally efficient for many datasets.

Coefficients are interpretable.

Useful for predicting continuous values.

Provides a mathematical relationship between features and target.

24. Disadvantages of Multiple Linear Regression

Assumes a linear relationship.

Sensitive to outliers.

Multicollinearity can make coefficients unstable.

May underperform when relationships are highly nonlinear.

Can overfit with many features.

Performance depends on data quality and assumptions.

25. Important Interview Questions and Answers

Q1. What is Multiple Linear Regression?

Multiple Linear Regression is a supervised machine learning algorithm that predicts a continuous target variable using two or more independent variables.

Q2. What is the formula?

ŷ = b0 + b1x1 + b2x2 + ... + bnxn

Q3. What is an intercept?

Intercept is the predicted target value when all input features are zero.

Q4. What are coefficients?

Coefficients represent the change in the model's predicted target for a one-unit increase in a feature, keeping other features constant. This does not automatically imply causation.

Q5. What is the Cost Function?

A Cost Function measures the prediction error of a model.

Example:

MSE = (1/m) × Σ(y - ŷ)²

Q6. What is the Normal Equation?

It is a closed-form mathematical method for calculating regression coefficients.

β = (XᵀX)⁻¹XᵀY

Q7. What is Gradient Descent?

Gradient Descent is an optimization algorithm that minimizes the Cost Function by iteratively updating model parameters.

Q8. What is Multicollinearity?

Multicollinearity occurs when two or more independent variables are highly linearly related.

Q9. What is the difference between Simple and Multiple Linear Regression?

Simple Linear Regression uses one independent variable, while Multiple Linear Regression uses two or more independent variables.

Q10. What is the difference between MSE and RMSE?

MSE calculates the average squared prediction error, while RMSE takes the square root of MSE and expresses error in the original target unit.

Q11. What is R-Squared?

R-Squared measures the proportion of target variation explained by the regression model.

Q12. Why do we use Train-Test Split?

To evaluate how well the model performs on unseen data.

Q13. What happens if a coefficient is zero?

The corresponding feature contributes no additional linear predictive effect when the other features are held constant.

Q14. What is the Learning Rate?

Learning Rate controls the size of each parameter update in Gradient Descent.

Q15. Can Multiple Linear Regression predict house prices?

Yes. It can predict house prices using features such as size, age, bedrooms, bathrooms and other relevant variables.

26. Final Mathematical Formula Sheet

Concept

Formula

Multiple Regression

ŷ = b0 + b1x1 + b2x2

Mean

x̄ = Σx / m

Residual

e = y - ŷ

Squared Error

(y - ŷ)²

SSE

Σ(y - ŷ)²

MSE

Σ(y - ŷ)² / m

RMSE

√MSE

R-Squared

1 - (SSres / SStot)

Normal Equation

β = (XᵀX)⁻¹XᵀY

Gradient Descent

b := b - α(∂J/∂b)

27. Final Result — House Price Prediction

Our calculated coefficients:

b0 = 50000

b1 = 0

b2 = 250

Final trained model:

ŷ = 50000 + 0(Age) + 250(Size)

Given:

Age = 10

Size = 1300

Prediction:

ŷ = 50000 + 0(10) + 250(1300)

ŷ = 50000 + 325000

ŷ = 375000

Final Answer:

Predicted House Price = 375000

# Intermediate Level

# 21. Vector Form

Multiple Linear Regression can be represented using matrix notation.

Formula:

```text
Y = Xβ + ε
```

Where:

```text
Y = Target vector
X = Feature matrix
β = Coefficient vector
ε = Error vector
```

If there are m observations and p predictors, including the intercept column, X has shape m × p, β has shape p × 1, and Y has shape m × 1.

Example:

```text
Y =

[200
 300
 400]
```

Feature matrix including an intercept column:

```text
X =

[1  1000]
[1  1500]
[1  2000]
```

Coefficient vector:

```text
β =

[0
 0.2]
```

Calculation:

```text
1000(0.2) + 1(0) = 200

1500(0.2) + 1(0) = 300

2000(0.2) + 1(0) = 400
```

Therefore:

```text
Y = Xβ
```

Since predicted values equal actual values:

```text
ε = 0
```

---

# 22. Normal Equation

Normal Equation gives a direct least-squares solution for Ordinary Least Squares (OLS). The inverse form below requires XᵀX to be invertible; if it is singular, use a pseudoinverse or a numerical least-squares solver such as `numpy.linalg.lstsq`.

Formula:

```text
β = (XᵀX)⁻¹XᵀY
```

Given:

```text
X =

[1  1]
[1  2]
[1  3]
```

```text
Y =

[2
 4
 5]
```

### Step 1: Transpose X

```text
Xᵀ =

[1  1  1]
[1  2  3]
```

### Step 2: Calculate XᵀX

```text
XᵀX =

[3   6]
[6  14]
```

### Step 3: Calculate Determinant

```text
det(XᵀX) = (3 × 14) - (6 × 6)

         = 42 - 36

         = 6
```

### Step 4: Calculate Inverse

```text
(XᵀX)⁻¹ = 1/6 ×

[14  -6]
[-6   3]
```

Simplified:

```text
(XᵀX)⁻¹ =

[7/3  -1]
[-1    1/2]
```

### Step 5: Calculate XᵀY

```text
XᵀY =

[1  1  1]   [2]
[1  2  3] × [4]
             [5]
```

```text
XᵀY =

[11]
[25]
```

### Step 6: Calculate Beta

```text
β = (XᵀX)⁻¹XᵀY
```

```text
β =

[7/3  -1  ]   [11]
[-1    1/2] × [25]
```

```text
b0 = (7/3 × 11) - 25

   = 77/3 - 75/3

   = 2/3
```

```text
b1 = (-1 × 11) + (1/2 × 25)

   = -11 + 12.5

   = 1.5
```

Final coefficients:

```text
β =

[2/3]
[3/2]
```

Therefore:

```text
y = 2/3 + 1.5x
```

---

# 23. Intercept Column

In Linear Regression, the feature matrix normally includes a column of ones for the intercept.

Example:

```text
X =

[1  1000]
[1  1500]
[1  2000]
```

Where:

```text
Column 1 → Intercept
Column 2 → House Area
```

Coefficient vector:

```text
β =

[Intercept]
[Slope]
```

Important:

The position of the intercept column must match the coefficient order.

In Scikit-learn, LinearRegression automatically handles the intercept by default.

---

# 24. Advantages of Normal Equation

1. No learning rate is required.
2. No iterative parameter updates are required.
3. Directly calculates OLS coefficients.
4. Useful for understanding the mathematical solution of Linear Regression.

# 25. Disadvantages of Normal Equation

1. Computational cost increases with many features.
2. Matrix inversion can be expensive.
3. A singular matrix does not have an ordinary inverse.
4. Can be numerically unstable when features are poorly conditioned.

Important:

```text
(XᵀX)⁻¹
```

requires XᵀX to be invertible.

If it is singular, a pseudoinverse or another numerical method can be used.

In practical Machine Learning, QR decomposition or SVD is often preferred over explicitly calculating the matrix inverse.

---

# 26. Gradient Descent

Gradient Descent is an iterative optimization algorithm used to minimize a cost function.

Goal:

```text
Minimize Cost Function
```

For parameters m and c:

```text
m = m - α(∂J/∂m)

c = c - α(∂J/∂c)
```

Where:

```text
α = Learning Rate
J = Cost Function
```

Example:

```text
Current m = 1

Gradient = 4

Learning Rate = 0.1
```

Calculation:

```text
New m = 1 - 0.1(4)

New m = 0.6
```

The parameter moves in the direction that reduces the cost.

---

# 27. Learning Rate

Learning Rate controls the size of each parameter update. There is no universally correct learning rate; its suitability depends on feature scales, the objective function, and the optimization setup.

Example:

```text
Learning Rate = 0.01
```

This produces relatively small updates.

A learning rate such as 0.9 may be too large for some problems, but it is not universally large. Whether it is suitable depends on feature scaling and the optimization problem. A rate that is too large may overshoot the minimum or make optimization unstable.

Very small learning rate:

```text
0.000001
```

May make convergence very slow.

---

# 28. Partial Derivatives

For Mean Squared Error:

```text
J(m,c) = (1/n)Σ(yi - ŷi)²
```

Where:

```text
ŷi = mxi + c
```

Derivative with respect to m:

```text
∂J/∂m = -(2/n)Σxi(yi - ŷi)
```

Derivative with respect to c:

```text
∂J/∂c = -(2/n)Σ(yi - ŷi)
```

Why 2?

Because:

```text
d(x²)/dx = 2x
```

Why the negative sign?

Because:

```text
d(yi - mxi - c)/dm = -xi
```

---

# 29. Feature Scaling

Feature Scaling puts features into comparable numerical ranges.

Two common methods:

```text
Standardization

Min-Max Scaling
```

Example:

```text
Age = 25

Salary = 500000
```

These features have very different numerical scales.

Scaling is especially useful for optimization-based models such as:

```text
SGDRegressor
PassiveAggressiveRegressor
```

It is also important for regularized models such as:

```text
Ridge
Lasso
ElasticNet
```

Tree-based models usually do not require feature scaling.

Ordinary least-squares LinearRegression generally does not require feature scaling for its mathematical solution, although scaling can improve numerical conditioning when feature magnitudes differ greatly. Scaling is usually recommended for Ridge, Lasso, ElasticNet, and SGDRegressor.

---

# 30. Standardization

Standardization transforms a feature using its mean and standard deviation.

Formula:

```text
z = (x - μ) / σ
```

Where:

```text
μ = Mean
σ = Standard Deviation
```

Python:

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)
```

Important:

```text
fit_transform()
→ Training data

transform()
→ Test data
```

Never fit the scaler separately on the test data.

---

# 31. Min-Max Scaling

Min-Max Scaling transforms values into a specified range, normally 0 to 1.

Formula:

```text
x' = (x - min(x)) / (max(x) - min(x))
```

Example:

```text
x = 50

min = 0

max = 100
```

Calculation:

```text
x' = (50 - 0) / (100 - 0)

x' = 0.5
```

Python:

```python
from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)
```

Important:

Fit the scaler only on training data.

---

# 32. Polynomial Regression

Polynomial Regression is useful when the relationship between variables is curved rather than adequately represented by a straight line.

Formula:

```text
y = b0 + b1x + b2x² + ... + bnxⁿ
```

Example:

```text
y = 2 + 3x + x²
```

If:

```text
x = 2
```

Then:

```text
y = 2 + 3(2) + 2²

y = 2 + 6 + 4

y = 12
```

Python:

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline

model = make_pipeline(
    PolynomialFeatures(degree=2),
    LinearRegression()
)

# Fit only on the training data
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
```

Important:

Polynomial Regression is still linear with respect to its coefficients, even though it models a nonlinear relationship with the original input variable.

Using a Pipeline ensures that polynomial features are generated consistently and that the transformer is fitted only on training data during model fitting and cross-validation.

---

# 33. Underfitting

Underfitting occurs when a model is too simple to capture the underlying pattern.

Example:

```text
Actual relationship = Curve

Model = Straight line
```

Symptoms:

```text
Training Error → High

Testing Error → High
```

Solutions:

- Add useful features.
- Increase model complexity appropriately.
- Reduce excessive regularization.
- Improve feature engineering.

---

# 34. Overfitting

Overfitting occurs when a model learns the training data too closely, including noise.

Symptoms:

```text
Training Error → Very Low

Testing Error → High
```

Solutions:

- Regularization
- More representative training data
- Cross Validation
- Feature Selection
- Reduce model complexity
- Remove data leakage

---

# 35. Bias and Variance

High Bias:

```text
Underfitting
```

High Variance:

```text
Overfitting
```

Goal:

```text
Balance Bias and Variance
```

Example:

```text
Too Simple
→ High Bias

Too Sensitive to Training Data
→ High Variance
```

Important:

Regression intercept (bias) and the bias-variance concept are two different meanings of the word bias.

---

# 36. Cross Validation

Cross Validation evaluates a model across multiple train-validation splits.

K-Fold Example:

```text
Dataset

Fold 1
Fold 2
Fold 3
Fold 4
Fold 5
```

Each fold becomes validation data once, while the remaining folds are used for training.

Python:

```python
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LinearRegression

model = LinearRegression()

scores = cross_val_score(
    model,
    X,
    y,
    cv=5,
    scoring="r2"
)

print("Scores:", scores)

print("Mean R2:", scores.mean())
```

Example output:

```text
[0.82, 0.85, 0.80, 0.84, 0.83]

Mean = 0.828
```

Cross Validation helps estimate generalization performance.

For a final unbiased evaluation, keep a separate untouched test set when appropriate.

---

# 37. Regularization

Regularization adds a penalty to the loss function to control model complexity.

Main types:

```text
Ridge
→ L2

Lasso
→ L1

ElasticNet
→ L1 + L2
```

Regularization is commonly used to reduce overfitting and control large coefficients.

---

# 38. Ridge Regression

Ridge uses L2 regularization.

Conceptually, its objective combines a squared-error term and a penalty on the squared coefficients:

```text
Loss = data-fitting loss + αΣβj²
```

The exact scaling of the data-fitting term and penalty depends on the implementation. In Scikit-learn, `alpha` controls the penalty strength. The intercept is not penalized by default.

Ridge penalizes large coefficients and generally shrinks them toward zero.

Python:

```python
from sklearn.linear_model import Ridge

model = Ridge(alpha=1.0)

model.fit(X_train, y_train)
```

Explanation:

```text
alpha
→ Regularization strength
```

Interpretation:

```text
Higher alpha
→ Stronger regularization

Lower alpha
→ Weaker regularization
```

Ridge generally does not make coefficients exactly zero. Because the penalty depends on coefficient magnitudes, scaling numeric features is usually important before fitting Ridge.

---

# 39. Lasso Regression

Lasso uses L1 regularization.

Conceptually, its objective combines a squared-error term and a penalty on the absolute coefficient values:

```text
Loss = data-fitting loss + αΣ|βj|
```

The exact scaling of the data-fitting term and penalty depends on the implementation. In Scikit-learn, `alpha` controls the penalty strength. The intercept is not penalized by default.

Lasso can make some coefficients exactly zero.

Therefore, it can perform:

```text
Feature Selection
```

Because the penalty depends on coefficient magnitudes, scaling numeric features is usually important before fitting Lasso.

Python:

```python
from sklearn.linear_model import Lasso

model = Lasso(alpha=1.0)

model.fit(X_train, y_train)
```

---

# 40. ElasticNet

ElasticNet combines L1 and L2 regularization.

Conceptually, its objective combines a data-fitting term with both absolute- and squared-coefficient penalties. Scikit-learn controls the overall penalty with `alpha` and the L1/L2 mixture with `l1_ratio`. The intercept is not penalized by default.

Conceptually:

```text
Loss =
MSE
+ L1 Penalty
+ L2 Penalty
```

Python:

```python
from sklearn.linear_model import ElasticNet

model = ElasticNet(
    alpha=1.0,
    l1_ratio=0.5
)

model.fit(X_train, y_train)
```

Explanation:

```text
alpha
→ Overall regularization strength

l1_ratio
→ Controls the mixture of L1 and L2
```

Conceptually:

```text
l1_ratio = 1
→ L1 component only

l1_ratio = 0
→ L2 component only
```

---

# 41. Ridge vs Lasso vs ElasticNet

```text
Ridge
↓
L2 Regularization
↓
Shrinks coefficients

Lasso
↓
L1 Regularization
↓
Can make coefficients exactly zero

ElasticNet
↓
L1 + L2 Regularization
↓
Combines both approaches
```

---

# 42. Hyperparameters

Hyperparameters are values configured before training or selected through model selection.

They are different from ordinary model coefficients learned during training.

Examples:

```text
Ridge:
alpha

Lasso:
alpha

ElasticNet:
alpha
l1_ratio

Random Forest:
n_estimators
max_depth
```

Example:

```python
model = Ridge(alpha=10)
```

Here:

```text
alpha = 10
```

is a hyperparameter.

---

# 43. Grid Search

GridSearchCV searches through specified hyperparameter combinations using cross-validation.

Python:

```python
from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import Ridge

params = {
    "alpha": [0.01, 0.1, 1, 10, 100]
}

grid = GridSearchCV(
    Ridge(),
    params,
    cv=5,
    scoring="r2"
)

grid.fit(X_train, y_train)

print("Best Parameters:", grid.best_params_)
```

Example output:

```text
{'alpha': 10}
```

The selected parameter depends on the data, cross-validation strategy and scoring metric.

---

# 44. Randomized Search

RandomizedSearchCV samples a specified number of hyperparameter combinations instead of evaluating every possible combination.

Useful when the search space is large.

Python:

```python
from sklearn.model_selection import RandomizedSearchCV
from sklearn.linear_model import Ridge

params = {
    "alpha": [0.01, 0.1, 1, 10, 100]
}

search = RandomizedSearchCV(
    Ridge(),
    params,
    n_iter=5,
    cv=5,
    scoring="r2",
    random_state=42
)

search.fit(X_train, y_train)

print("Best Parameters:", search.best_params_)
```

---

# Advanced Level

# 45. Bayesian Ridge

BayesianRidge applies Bayesian principles to linear regression.

It treats model parameters probabilistically and estimates posterior distributions.

Python:

```python
from sklearn.linear_model import BayesianRidge

model = BayesianRidge()

model.fit(X_train, y_train)
```

Useful for:

- Regularized linear modeling
- Situations where uncertainty estimates are useful
- Small and medium-sized datasets

---

# 46. Huber Regressor

HuberRegressor is a robust regression model.

It is less sensitive to large residuals than ordinary least-squares regression.

Example:

```text
Data:

10
20
30
40
1000
```

The value 1000 is an extreme observation.

Ordinary Linear Regression can be strongly affected by it.

Huber Regression reduces the influence of large residuals through its loss function.

Python:

```python
from sklearn.linear_model import HuberRegressor

model = HuberRegressor()

model.fit(X_train, y_train)
```

---

# 47. RANSAC Regressor

RANSAC means:

```text
Random Sample Consensus
```

It repeatedly fits models to subsets of data and attempts to find a model supported by a large group of observations.

Observations that do not fit the consensus model can be treated as outliers.

Python:

```python
from sklearn.linear_model import RANSACRegressor

model = RANSACRegressor(
    random_state=42
)

model.fit(X_train, y_train)
```

Useful when the dataset contains substantial outliers.

---

# 48. Theil-Sen Regressor

TheilSenRegressor is a robust regression method.

It is less sensitive to individual extreme observations than ordinary least squares under suitable conditions.

Python:

```python
from sklearn.linear_model import TheilSenRegressor

model = TheilSenRegressor(
    random_state=42
)

model.fit(X_train, y_train)
```

Useful when robust coefficient estimation is needed.

---

# 49. SGDRegressor

SGDRegressor uses Stochastic Gradient Descent.

It is useful for:

- Large datasets
- Online learning
- Incremental learning

Python:

```python
from sklearn.linear_model import SGDRegressor

model = SGDRegressor(
    max_iter=1000,
    random_state=42
)

model.fit(X_train, y_train)
```

Concept:

```text
Batch Gradient Descent
→ Uses the whole training dataset for each update.

Stochastic Gradient Descent
→ Uses individual samples for updates.
```

Important:

Feature scaling is usually important for SGDRegressor.

---

# 50. PassiveAggressiveRegressor

PassiveAggressiveRegressor is an online learning algorithm.

Basic idea:

```text
Prediction is sufficiently correct
→ Little or no update.

Prediction violates the desired loss tolerance
→ Model updates.
```

Python:

```python
from sklearn.linear_model import PassiveAggressiveRegressor

model = PassiveAggressiveRegressor(
    random_state=42
)

model.fit(X_train, y_train)
```

Useful for:

- Streaming data
- Online learning
- Incremental learning scenarios

---

# 51. Quantile Regression

Quantile Regression predicts a specific conditional quantile.

Ordinary Linear Regression generally models the conditional mean.

Quantile Regression can model:

```text
10th percentile
50th percentile
90th percentile
```

Example:

```text
quantile = 0.5
```

This models the conditional median.

Python:

```python
from sklearn.linear_model import QuantileRegressor

model = QuantileRegressor(
    quantile=0.5,
    alpha=0.0
)

model.fit(X_train, y_train)
```

Example:

```text
Salary Prediction

0.5 quantile
→ Median conditional salary

0.9 quantile
→ Upper conditional salary quantile
```

---

# 52. Tweedie Regressor

TweedieRegressor is a Generalized Linear Model (GLM).

It supports different Tweedie distributions depending on the selected power parameter.

Python:

```python
from sklearn.linear_model import TweedieRegressor

model = TweedieRegressor(
    power=1.5,
    max_iter=1000
)

model.fit(X_train, y_train)
```

Example applications:

- Insurance claims
- Claim-related amounts
- Certain non-negative financial outcomes

The appropriate power parameter depends on the target distribution and problem.

---

# 53. Poisson Regressor

PoissonRegressor is a Generalized Linear Model designed for count-type targets.

Examples:

- Number of customers
- Number of calls
- Number of accidents
- Number of claims
- Number of events

Python:

```python
from sklearn.linear_model import PoissonRegressor

model = PoissonRegressor()

model.fit(X_train, y_train)
```

Important:

Poisson regression is designed for non-negative count-type outcomes and uses the Poisson distribution.

---

# 54. Gamma Regressor

GammaRegressor is a Generalized Linear Model for positive continuous target values under suitable distributional assumptions.

Examples:

- Insurance claim severity
- Medical costs
- Transaction amounts
- Duration

Python:

```python
from sklearn.linear_model import GammaRegressor

model = GammaRegressor()

model.fit(X_train, y_train)
```

Important:

Gamma regression is suitable for positive continuous outcomes, not zero or negative target values.

---

# 55. Generalized Linear Models (GLM)

GLM extends ordinary linear regression by allowing different response distributions and link functions.

Important Scikit-learn models:

```text
PoissonRegressor
GammaRegressor
TweedieRegressor
```

Examples:

```text
Count data
→ Poisson

Positive continuous data
→ Gamma

Certain non-negative distributions
→ Tweedie
```

---

# 56. Linear Regression Assumptions

Important assumptions and conditions for classical OLS analysis include:

```text
1. Linearity in the model parameters / correct mean specification
2. Zero conditional mean (exogeneity): E(error | X) = 0
3. Independent errors for the usual independent-observation setting
4. Homoscedasticity for conventional standard errors and inference
5. No perfect multicollinearity
6. Normally distributed errors for exact small-sample classical inference
```

Normality is not required for OLS coefficients to be unbiased when the zero-conditional-mean assumption holds. Robust standard errors can be used when appropriate if homoscedasticity is violated.

These assumptions are particularly important for:

- Coefficient interpretation
- Statistical inference
- Confidence intervals
- Hypothesis testing

For prediction, model performance should also be evaluated empirically on appropriate validation and test data.

---

# 57. Linearity

The conditional mean of the target should be correctly represented by a function that is linear in the model parameters. The raw relationship with an individual feature does not have to be a straight line if suitable transformations or polynomial features are included.

Example:

```text
X increases
Y approximately follows a straight-line relationship.
```

If the relationship is strongly curved, possible solutions include:

- Polynomial features
- Variable transformations
- Nonlinear models

---

# 58. Independence

For the usual classical regression analysis, errors should be independent across observations. Repeated measurements, clustered data, and time-series observations may violate this assumption and may require grouped or time-aware methods.

Example:

```text
Student A
Student B
Student C
```

If observations are repeated measurements from the same person, independence may not hold.

Time-series observations can also be correlated with nearby observations.

---

# 59. Homoscedasticity

Homoscedasticity means the residual variance is approximately constant across fitted values.

Desirable pattern:

```text
Residual spread:
Small
Medium
Small
Medium
```

Problematic pattern:

```text
Small spread → Large spread
```

The second pattern is called:

```text
Heteroscedasticity
```

---

# 60. Normality of Residuals

For exact small-sample classical statistical inference, the model errors are often assumed to be normally distributed conditional on the predictors. Residuals are observed estimates of those unobserved errors, so residual plots and tests are used as diagnostics.

Important:

The target variable and the input features themselves do not need to be normally distributed. Normality is not required for OLS coefficients to be unbiased under the zero-conditional-mean assumption.

---

# 61. Multicollinearity

Multicollinearity occurs when predictor variables are highly correlated.

Example:

```text
House Size
Number of Rooms
Number of Bedrooms
```

These variables may contain overlapping information.

Problems:

- Coefficients can become unstable.
- Standard errors can increase.
- Coefficient interpretation becomes difficult.

---

# 62. VIF — Variance Inflation Factor

VIF can be used to diagnose multicollinearity.

General interpretation:

```text
Low VIF
→ Less evidence of problematic multicollinearity.

High VIF
→ More evidence of multicollinearity.
```

Python:

```python
import pandas as pd

from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant

X_with_constant = add_constant(X)

vif_data = pd.DataFrame()

vif_data["Feature"] = X_with_constant.columns

vif_data["VIF"] = [
    variance_inflation_factor(
        X_with_constant.values,
        i
    )
    for i in range(X_with_constant.shape[1])
]

print(vif_data)
```

Common rules of thumb:

```text
VIF > 5
→ May indicate concerning multicollinearity.

VIF > 10
→ Often indicates substantial multicollinearity.

These are only rules of thumb; interpret VIF values in the context of the data, sample size, and purpose of the model.
```

There is no universal cutoff that applies to every dataset.

---

# 63. Outliers

An outlier is an observation that is unusually far from the general data pattern.

Example:

```text
Salary:

30000
32000
35000
34000
500000
```

500000 may be an outlier depending on the context.

Possible approaches:

- Investigate the data.
- Correct data errors.
- Transform variables.
- Use robust regression.
- Remove observations only when justified.

Important:

An outlier is not automatically an incorrect data point.

---

# 64. Robust Regression

Robust regression methods reduce sensitivity to outliers.

Examples:

```text
HuberRegressor
RANSACRegressor
TheilSenRegressor
```

Concept:

```text
Ordinary Regression
→ Can be strongly affected by extreme observations.

Robust Regression
→ Reduces the influence of extreme observations.
```

Different robust methods handle outliers in different ways.

---

# 65. Residual Analysis

Residual:

```text
ei = yi - ŷi
```

Residual analysis helps identify:

- Non-linearity
- Heteroscedasticity
- Outliers
- Model misspecification

Example:

```text
Actual = 100

Predicted = 90

Residual = 100 - 90

Residual = 10
```

---

# 66. Residual Plot

A residual plot commonly shows:

```text
X-axis → Predicted values

Y-axis → Residuals
```

A useful residual pattern is roughly centered around zero without a systematic structure.

Interpretation:

```text
Random pattern around zero
→ Generally desirable.

Curved pattern
→ Possible non-linearity.

Funnel-shaped pattern
→ Possible heteroscedasticity.
```

---

# 67. Adjusted R²

Regular R² can increase or remain unchanged when additional predictors are added to an OLS model fitted on the same observations.

Adjusted R² accounts for the number of predictors.

Formula:

```text
Adjusted R² =
1 - [(1 - R²)(n - 1) / (n - p - 1)]
```

Where:

```text
n = Number of observations

p = Number of predictors
```

Example:

```text
R² = 0.90

n = 100

p = 5
```

Calculation:

```text
Adjusted R² =
1 - [(1 - 0.90)(100 - 1) / (100 - 5 - 1)]

= 1 - [(0.1 × 99) / 94]

= 1 - (9.9 / 94)

≈ 1 - 0.105319

≈ 0.894681
```

Therefore:

```text
R² ≈ 0.90

Adjusted R² ≈ 0.895
```

---

# 68. Confidence Interval

A Confidence Interval represents uncertainty about a population parameter or estimated model coefficient.

Example:

```text
Coefficient = 5.2

95% Confidence Interval:

[4.8, 5.6]
```

It describes uncertainty about the estimated parameter, not the range of individual future observations.

---

# 69. Prediction Interval

Prediction Interval represents uncertainty around an individual future observation.

Example:

```text
Predicted Salary = 50000

Prediction Interval:

[45000, 55000]
```

Prediction intervals are generally wider than confidence intervals because they include:

```text
Parameter Uncertainty
+
Individual Outcome Variability
```

---

# 70. Log Transformation

Log transformation can help with strongly skewed variables or multiplicative relationships.

Example:

```python
import numpy as np

y_log = np.log1p(y)
```

After prediction:

```python
y_pred_original = np.expm1(y_pred_log)
```

Example:

```text
Original:

[10, 100, 1000, 10000]

Log transformed:

Values become more compressed.
```

Important:

When transforming the target, evaluate predictions on the original scale if the metric is intended to represent errors in the original target units.

Also, inverse-transforming a predicted log value does not always produce the conditional mean on the original scale.

---

# 71. Data Leakage

Data Leakage happens when information that should not be available during prediction is accidentally used during training.

Example:

```text
Use future information
        ↓
Train model
        ↓
Excellent test score
```

But the model will not have that future information in real-world prediction.

Another common example:

```text
Fit scaler on the entire dataset
before train-test split.
```

This allows test-set information to influence preprocessing.

Correct approach:

```python
scaler.fit(X_train)

X_train_scaled = scaler.transform(X_train)

X_test_scaled = scaler.transform(X_test)
```

Better approach:

Use a Pipeline.

---

# 72. Pipeline

Pipeline combines preprocessing and model training.

Example:

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Ridge(alpha=1.0))
])

pipeline.fit(X_train, y_train)

y_pred = pipeline.predict(X_test)
```

Advantages:

- Prevents preprocessing mistakes.
- Helps prevent data leakage.
- Makes the workflow cleaner.
- Works well with cross-validation.
- Works well with hyperparameter tuning.

---

# 73. Model Evaluation

Python:

```python
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = mse ** 0.5

r2 = r2_score(y_test, y_pred)

print("MAE:", mae)

print("MSE:", mse)

print("RMSE:", rmse)

print("R2:", r2)
```

Example:

```text
MAE  = 10

MSE  = 150

RMSE = 12.25

R²   = 0.90
```

Remember:

```text
MAE / MSE / RMSE
→ Lower is generally better.

R²
→ Higher is generally better for the same evaluation setup.
```

---

# 74. MAE vs MSE vs RMSE vs R²

```text
MAE
→ Average absolute error.
→ Easy to interpret.
→ Less sensitive to outliers than MSE.

MSE
→ Average squared error.
→ Penalizes large errors more heavily.

RMSE
→ Square root of MSE.
→ Same unit as the target.

R²
→ Measures performance relative to a mean-baseline.
→ Can be negative.
```

---

# 75. MAPE

MAPE means Mean Absolute Percentage Error.

Formula:

```text
MAPE = (100/n) Σ |(yi - ŷi) / yi|
```

MAPE is undefined when an actual value is zero and can become unstable when actual values are close to zero.

Example:

```text
Actual = 100

Predicted = 90
```

Calculation:

```text
MAPE = |100 - 90| / 100 × 100

MAPE = 10%
```

Important:

- MAPE is undefined when actual values are zero.
- It can behave poorly when actual values are very close to zero.
- It is not suitable for every target distribution.

---

# 76. MSLE

MSLE means Mean Squared Logarithmic Error.

It compares logarithmic differences between actual and predicted values.

Useful when:

- Targets are non-negative.
- Relative differences matter.
- Large target values should have less influence than with ordinary squared error.

Python:

```python
from sklearn.metrics import mean_squared_log_error

msle = mean_squared_log_error(
    y_test,
    y_pred
)

print("MSLE:", msle)
```

Important:

MSLE requires non-negative actual and predicted values. Predictions from ordinary Linear Regression can be negative, so check the predictions before using this metric.

---

# 77. Model Selection

Different regression models are suitable for different data characteristics.

```text
Linear relationship
→ LinearRegression

Overfitting / Correlated features
→ Ridge

Feature selection
→ Lasso

Need both L1 and L2
→ ElasticNet

Outliers
→ Huber / RANSAC / TheilSen

Large-scale SGD training
→ SGDRegressor

Online learning
→ PassiveAggressiveRegressor

Conditional quantile
→ QuantileRegressor

Count-type target
→ PoissonRegressor

Positive continuous target
→ GammaRegressor

Certain non-negative distributions
→ TweedieRegressor
```

This is a use-case mapping, not a ranking of models.

---

# 78. Model Comparison

| Model | Main Idea |
|---|---|
| LinearRegression | Ordinary Least Squares |
| Ridge | L2 Regularization |
| Lasso | L1 Regularization |
| ElasticNet | L1 + L2 |
| BayesianRidge | Bayesian Linear Regression |
| HuberRegressor | Robust Regression |
| RANSACRegressor | Consensus-Based Robust Regression |
| SGDRegressor | Stochastic Gradient Descent |
| PassiveAggressiveRegressor | Online Learning |
| TheilSenRegressor | Robust Regression |
| QuantileRegressor | Conditional Quantile Prediction |
| TweedieRegressor | Tweedie GLM |
| PoissonRegressor | Count-Type GLM |
| GammaRegressor | Positive Continuous GLM |

---

# 79. Visualization

## Scatter Plot

```python
import matplotlib.pyplot as plt

plt.scatter(y_test, y_pred)

plt.xlabel("Actual Values")

plt.ylabel("Predicted Values")

plt.title("Actual vs Predicted")

plt.show()
```

Interpretation:

```text
Actual ≈ Predicted
→ Better agreement.
```

## Residual Plot

```python
residuals = y_test - y_pred

plt.scatter(y_pred, residuals)

plt.axhline(y=0, linestyle="--")

plt.xlabel("Predicted Values")

plt.ylabel("Residuals")

plt.title("Residual Plot")

plt.show()
```

Interpretation:

```text
Random pattern around zero
→ Generally desirable.

Curved pattern
→ Possible non-linearity.

Funnel shape
→ Possible heteroscedasticity.
```

---

# 80. Saving Model

Using Joblib:

```python
import joblib

joblib.dump(model, "model.pkl")
```

Load:

```python
model = joblib.load("model.pkl")
```

Important:

- Use compatible Python and library versions when loading serialized models.
- Only load model files from trusted sources.
- If preprocessing is required, save the complete Pipeline instead of only the estimator.

---

# 81. Complete Regression Project Workflow

Step 1:

```text
Load Dataset
```

Step 2:

```text
Understand Dataset
```

Step 3:

```text
Data Cleaning
```

Step 4:

```text
Handle Missing Values
```

Step 5:

```text
Exploratory Data Analysis (EDA)
```

Step 6:

```text
Feature Engineering
```

Step 7:

```text
Train-Test Split
```

Step 8:

```text
Preprocessing
```

Step 9:

```text
Train Model
```

Step 10:

```text
Prediction
```

Step 11:

```text
Evaluation
```

Step 12:

```text
Cross Validation
```

Step 13:

```text
Hyperparameter Tuning
```

Step 14:

```text
Model Comparison
```

Step 15:

```text
Final Model Selection
```

Step 16:

```text
Save Model
```

Step 17:

```text
Deployment
```

---

# 82. Complete Python Regression Example

## Step 1: Create Dataset

```python
import numpy as np

X = np.array([
    [1000],
    [1500],
    [2000],
    [2500],
    [3000],
    [3500],
    [4000],
    [4500],
    [5000],
    [5500]
])

y = np.array([
    200,
    300,
    400,
    500,
    600,
    700,
    800,
    900,
    1000,
    1100
])
```

## Step 2: Split Dataset

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
```

## Step 3: Train Model

```python
from sklearn.linear_model import LinearRegression

model = LinearRegression()

model.fit(X_train, y_train)
```

## Step 4: Prediction

```python
y_pred = model.predict(X_test)

print("Predictions:", y_pred)
```

## Step 5: Evaluation

```python
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = mse ** 0.5

r2 = r2_score(y_test, y_pred)

print("MAE:", mae)

print("MSE:", mse)

print("RMSE:", rmse)

print("R2:", r2)
```

Important: This is still a very small, perfectly linear teaching dataset. Although the 20% test split now contains two observations so R² can be calculated, two test observations are far too few for reliable performance evaluation. Use a substantially larger, representative dataset and an appropriate validation strategy.

## Step 6: Coefficient

```python
print("Coefficient:", model.coef_)
```

## Step 7: Intercept

```python
print("Intercept:", model.intercept_)
```

For this dataset, the underlying relationship is:

```text
y = 0.2x
```

Therefore:

```text
Coefficient ≈ 0.2

Intercept ≈ 0
```

Note:

This dataset is intentionally perfectly linear and very small. It is useful for learning concepts but is not representative of a real-world regression dataset.

---

# 83. Interview Important Questions

## Beginner Level

1. What is Regression?
2. What is Linear Regression?
3. What is Simple Linear Regression?
4. What is Multiple Linear Regression?
5. What is the difference between Regression and Classification?
6. What is an Independent Variable?
7. What is a Dependent Variable?
8. What is Slope?
9. What is Intercept?
10. What is Residual?
11. What is Prediction?
12. What is a Cost Function?
13. What is MSE?
14. What is MAE?
15. What is RMSE?
16. What is R² Score?

## Intermediate Level

17. How is Slope calculated?
18. How is Intercept calculated?
19. Why do we minimize MSE?
20. Why does MSE square the error?
21. Why is RMSE useful?
22. Can R² be negative?
23. What is Multiple Linear Regression?
24. What is the Normal Equation?
25. What is Gradient Descent?
26. What is Learning Rate?
27. What happens if the learning rate is too large?
28. What happens if the learning rate is too small?
29. What is Feature Scaling?
30. Standardization vs Min-Max Scaling?
31. What is Polynomial Regression?
32. What is Overfitting?
33. What is Underfitting?
34. What is Bias?
35. What is Variance?
36. What is Cross Validation?

## Advanced Level

37. What is Regularization?
38. Ridge vs Lasso?
39. Lasso vs ElasticNet?
40. What is L1 Regularization?
41. What is L2 Regularization?
42. What is Multicollinearity?
43. What is VIF?
44. What are Linear Regression assumptions?
45. What is Homoscedasticity?
46. What is Heteroscedasticity?
47. What is Residual Analysis?
48. What are Outliers?
49. How do you handle Outliers?
50. What is HuberRegressor?
51. What is RANSACRegressor?
52. What is TheilSenRegressor?
53. What is BayesianRidge?
54. What is SGDRegressor?
55. What is PassiveAggressiveRegressor?
56. What is QuantileRegressor?
57. What is TweedieRegressor?
58. What is PoissonRegressor?
59. What is GammaRegressor?
60. What is Data Leakage?
61. What is Pipeline?
62. What is Hyperparameter Tuning?
63. What is GridSearchCV?
64. What is RandomizedSearchCV?
65. What is Adjusted R²?
66. Confidence Interval vs Prediction Interval?
67. How do you select a Regression Model?
68. How do you deploy a Regression Model?
69. How do you interpret coefficients?
70. How do you diagnose a poor Regression Model?

---

# 84. Quick Revision Table

| Topic | Remember |
|---|---|
| Regression | Predict numerical target values (often continuous; some models handle counts) |
| Linear Regression | ŷ = mx + c |
| Multiple Regression | y = b₀ + b₁x₁ + ... + bₙxₙ |
| Slope | Rate of change |
| Intercept | Predicted Y when X = 0 |
| Residual | Actual - Predicted |
| MAE | Average absolute error |
| MSE | Average squared error |
| RMSE | Square root of MSE |
| R² | Performance relative to mean baseline |
| Adjusted R² | R² adjusted for number of predictors |
| Ridge | L2 |
| Lasso | L1 |
| ElasticNet | L1 + L2 |
| Gradient Descent | Iterative optimization |
| Normal Equation | OLS coefficient solution |
| Cross Validation | Multiple validation splits |
| Huber | Robust to large residuals |
| RANSAC | Consensus-based robust regression |
| Theil-Sen | Robust regression |
| SGD | Stochastic optimization |
| Passive Aggressive | Online learning |
| Quantile | Conditional quantile |
| Poisson | Count-type target |
| Gamma | Positive continuous target |
| Tweedie | Certain non-negative distributions |
| VIF | Multicollinearity diagnostic |
| Pipeline | Preprocessing + model |
| GridSearchCV | Hyperparameter search |
| RandomizedSearchCV | Random hyperparameter search |

---

# 85. Final Short Summary

## Linear Regression

```text
ŷ = mx + c
```

## Multiple Linear Regression

```text
y = b₀ + b₁x₁ + b₂x₂ + ... + bₙxₙ
```

## Normal Equation

```text
β = (XᵀX)⁻¹XᵀY
```

## Gradient Descent

```text
θ = θ - α∇J(θ)
```

## Regularization

```text
Ridge
→ L2

Lasso
→ L1

ElasticNet
→ L1 + L2
```

## Main Metrics

```text
MAE
MSE
RMSE
R²
Adjusted R²
MAPE
MSLE
```

## Robust Regression

```text
HuberRegressor
RANSACRegressor
TheilSenRegressor
```

## Optimization / Online Learning

```text
SGDRegressor
PassiveAggressiveRegressor
```

## GLM

```text
PoissonRegressor
GammaRegressor
TweedieRegressor
```

## Advanced Concepts

```text
Cross Validation
Regularization
Hyperparameter Tuning
Feature Scaling
Polynomial Regression
Multicollinearity
VIF
Residual Analysis
Outlier Handling
Data Leakage
Pipeline
Model Selection
Model Saving
Model Deployment
```

## Complete Machine Learning Workflow

```text
Dataset
   ↓
EDA
   ↓
Data Cleaning
   ↓
Feature Engineering
   ↓
Train-Test Split
   ↓
Preprocessing
   ↓
Model Training
   ↓
Prediction
   ↓
Evaluation
   ↓
Cross Validation
   ↓
Hyperparameter Tuning
   ↓
Final Model
   ↓
Save Model
   ↓
Deploy
```

**Final Note:**

Linear Regression is one of the fundamental algorithms in Machine Learning. Understanding its mathematical foundation, assumptions, evaluation metrics, regularization methods and practical implementation is important before moving to more advanced Machine Learning algorithms.