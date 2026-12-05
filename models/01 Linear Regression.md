# Linear Regression — Complete Notes
## Beginner → Intermediate → Advanced

---

# 1. Regression Models

Regression is a Supervised Machine Learning technique used to predict continuous numerical values.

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

Regression is a Supervised Machine Learning technique used to predict a continuous numerical value.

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

Because Price is a numerical continuous target, this is a Regression problem.

---

# 3. What is Linear Regression?

Linear Regression is a supervised learning algorithm that models a linear relationship between input features and a numerical target.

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

Intercept is the predicted value of Y when X = 0.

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

We use testing data to evaluate how the model performs on unseen observations.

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

Scikit-learn's LinearRegression uses Ordinary Least Squares (OLS).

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

A coefficient represents the expected change in the predicted target when a feature increases by one unit, holding all other features constant.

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

## What is Multiple Linear Regression?

Multiple Linear Regression is a Machine Learning algorithm used to predict a target value using two or more input features.

**Formula:**

```text
y = b0 + b1x1 + b2x2 + ... + bnxn
```

**Explanation:**

```text
y  → Output / Target

b0 → Intercept (Bias)

x1, x2, ..., xn → Input Features

b1, b2, ..., bn → Coefficients / Weights

n  → Total number of features
```

## Real-World Example: House Price Prediction

Suppose we want to predict house prices using two features:

```text
Age   → Age of the house

Size  → Size of the house (sqft)

Price → House price (Target)
```

### Dataset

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

```text
Age = 10

Size = 1300
```

## Mathematical Calculation

### Step 1: Regression Equation

For two input features:

```text
Price = b0 + b1(Age) + b2(Size)
```

Where:

```text
b0 → Intercept

b1 → Age Coefficient

b2 → Size Coefficient
```

### Step 2: Normal Equation

The Normal Equation is used to calculate the coefficients of Multiple Linear Regression.

**Formula:**

```text
β = (XᵀX)⁻¹XᵀY
```

Where:

```text
β = [b0, b1, b2]ᵀ

X  → Feature Matrix

Xᵀ → Transpose of X

Y  → Target Vector

(XᵀX)⁻¹ → Inverse of XᵀX
```

### Step 3: Feature Matrix (X)

```text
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
```

**Explanation:**

```text
First Column  → 1 (Intercept)

Second Column → Age

Third Column  → Size
```

### Step 4: Target Vector (Y)

```text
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
```

### Step 5: Calculate XᵀX
XT = [
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [5, 10, 15, 20, 25, 8, 12, 18, 22, 30],
    [1000, 1200, 1500, 1800, 2000, 1100, 1400, 1600, 1900, 2200]
]

X = [
    [1, 5, 1000],
    [1, 10, 1200],
    [1, 15, 1500],
    [1, 20, 1800],
    [1, 25, 2000],
    [1, 8, 1100],
    [1, 12, 1400],
    [1, 18, 1600],
    [1, 22, 1900],
    [1, 30, 2200]
]

Matrix Multiplication:

XᵀX = (3 × 10) × (10 × 3)
     = 3 × 3

Calculation:

(1,1)
= 1+1+1+1+1+1+1+1+1+1
= 10

(1,2)
= 5+10+15+20+25+8+12+18+22+30
= 165

(1,3)
= 1000+1200+1500+1800+2000+1100+1400+1600+1900+2200
= 15700

(2,1)
= 5+10+15+20+25+8+12+18+22+30
= 165

(2,2)
= 5²+10²+15²+20²+25²+8²+12²+18²+22²+30²
= 25+100+225+400+625+64+144+324+484+900
= 3291

(2,3)
= (5×1000)+(10×1200)+(15×1500)+(20×1800)
  +(25×2000)+(8×1100)+(12×1400)+(18×1600)
  +(22×1900)+(30×2200)
= 5000+12000+22500+36000+50000+8800+16800+28800+41800+66000
= 287700

(3,1)
= 1000+1200+1500+1800+2000+1100+1400+1600+1900+2200
= 15700

(3,2)
= (1000×5)+(1200×10)+(1500×15)+(1800×20)
  +(2000×25)+(1100×8)+(1400×12)+(1600×18)
  +(1900×22)+(2200×30)
= 287700

(3,3)
= 1000²+1200²+1500²+1800²+2000²
  +1100²+1400²+1600²+1900²+2200²
= 1000000+1440000+2250000+3240000+4000000
  +1210000+1960000+2560000+3610000+4840000
= 26110000

Final Answer:

XᵀX = [
    [10, 165, 15700],
    [165, 3291, 287700],
    [15700, 287700, 26110000]
]
After multiplying the transpose of X by X:

```text
XᵀX =

[   10      165       15700  ]
[  165     3291      287700  ]
[15700   287700    26110000  ]
```

### Step 6: Calculate XᵀY

After multiplying the transpose of X by Y:

```text
XᵀY =

[4425000]
[80175000]
[7312500000]
```

### Step 7: Calculate Beta (β)

Using the Normal Equation:

```text
β = (XᵀX)⁻¹XᵀY
```

After calculating the matrix inverse and multiplication, we get:

```text
β =

[50000]
[    0]
[  250]
```

Therefore, the coefficients are:

```text
b0 = 50000

b1 = 0

b2 = 250
```

### Step 8: Calculate Intercept (b₀) Mathematically

The intercept can also be calculated using the mean values of the target and input features.

**Intercept Formula:**

```text
b0 = Ȳ - b1(X̄1) - b2(X̄2)
```

Where:

```text
b0  → Intercept (Bias)

Ȳ   → Mean of Target (Price)

X̄1  → Mean of Age

X̄2  → Mean of Size

b1  → Age Coefficient

b2  → Size Coefficient
```

#### 8.1 Calculate Mean of Y (Price)

Formula:

```text
Ȳ = ΣY / n
```

Substitute:

```text
Ȳ = 4425000 / 10

Ȳ = 442500
```

Therefore:

```text
Ȳ = 442500
```

#### 8.2 Calculate Mean of X₁ (Age)

Formula:

```text
X̄1 = ΣX1 / n
```

Substitute:

```text
X̄1 = 165 / 10

X̄1 = 16.5
```

Therefore:

```text
X̄1 = 16.5
```

#### 8.3 Calculate Mean of X₂ (Size)

Formula:

```text
X̄2 = ΣX2 / n
```

Substitute:

```text
X̄2 = 15700 / 10

X̄2 = 1570
```

Therefore:

```text
X̄2 = 1570
```

#### 8.4 Substitute Coefficient Values

From the Normal Equation, we obtained:

```text
b1 = 0

b2 = 250
```

Now apply the intercept formula:

```text
b0 = Ȳ - b1(X̄1) - b2(X̄2)
```

Substitute all values:

```text
b0 = 442500 - 0(16.5) - 250(1570)
```

Calculate:

```text
b0 = 442500 - 0 - 392500

b0 = 50000
```

**Final Intercept:**

```text
b0 = 50000
```

### Step 9: Final Regression Equation

We obtained:

```text
Intercept (b0) = 50000

Age Coefficient (b1) = 0

Size Coefficient (b2) = 250
```

The Multiple Linear Regression equation is:

```text
Price = b0 + b1(Age) + b2(Size)
```

Substitute the values:

```text
Price = 50000 + 0(Age) + 250(Size)
```

Simplified:

```text
Price = 50000 + 250(Size)
```

### Step 10: Prediction Calculation

Given:

```text
Age = 10

Size = 1300
```

Substitute into the regression equation:

```text
Price = 50000 + 0(10) + 250(1300)

Price = 50000 + 0 + 325000

Price = 375000
```

**Final Prediction:**

```text
Predicted Price = 375000
```

### Final Mathematical Results

```text
Intercept (b0) = 50000

Age Coefficient (b1) = 0

Size Coefficient (b2) = 250

Predicted Price = 375000
```

### Conclusion

```text
Price = 50000 + 0X1 + 250X2
```

In this particular dataset, Age has a zero coefficient because all target prices follow an exact linear relationship with Size.

This does not mean Age is unimportant in real-world house-price prediction.

The intercept (b0) represents the predicted target value when all input features are zero.

---

# Python Implementation

## Step 1: Import Libraries

```python
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
```

## Step 2: Create Dataset

```python
data = {
    "Age": [5, 10, 15, 20, 25, 8, 12, 18, 22, 30],

    "Size": [1000, 1200, 1500, 1800, 2000,
             1100, 1400, 1600, 1900, 2200],

    "Price": [300000, 350000, 425000, 500000, 550000,
              325000, 400000, 450000, 525000, 600000]
}

df = pd.DataFrame(data)

print(df)
```

## Step 3: Separate Features and Target

```python
X = df[["Age", "Size"]]

y = df["Price"]
```

**Explanation:**

```text
X → Input Features

y → Target Variable

Features:
Age
Size

Target:
Price
```

## Step 4: Split Dataset

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
```

**Explanation:**

```text
test_size=0.2
→ 20% Testing Data

Remaining 80%
→ Training Data

random_state=42
→ Reproducible splitting
```

## Step 5: Create and Train Model

```python
model = LinearRegression()

model.fit(X_train, y_train)
```

**Explanation:**

```text
LinearRegression()
→ Creates the model.

fit()
→ Trains the model.

The model learns the coefficients and intercept.
```

## Step 6: Get Coefficients and Intercept

```python
print("Intercept:", model.intercept_)

print("Coefficients:", model.coef_)
```

**Expected values, approximately:**

```text
Intercept: 50000

Coefficients: [0, 250]
```

The coefficient order follows the feature order:

```text
Age, Size
```

## Step 7: Make Prediction

```python
new_house = pd.DataFrame({
    "Age": [10],
    "Size": [1300]
})

prediction = model.predict(new_house)

print("Predicted Price:", prediction[0])
```

**Output:**

```text
Predicted Price: 375000.0
```

## Step 8: Manual Calculation

Using the learned coefficients:

```text
b0 = 50000

b1 = 0

b2 = 250
```

Calculation:

```text
Price = 50000 + 0(10) + 250(1300)

Price = 50000 + 0 + 325000

Price = 375000
```

## Step 9: Model Evaluation

```python
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)

r2 = r2_score(y_test, y_pred)

print("Actual Values:", list(y_test))

print("Predicted Values:", y_pred)

print("MAE:", mae)

print("R2 Score:", r2)
```

**Expected results:**

```text
MAE ≈ 0

R² = 1
```

Because the dataset follows an exact linear relationship, predictions should be exact apart from possible floating-point precision differences.

### Understanding Evaluation Metrics

**1. Mean Absolute Error (MAE)**

MAE measures the average absolute difference between actual and predicted values.

Formula:

```text
MAE = (1/n) × Σ|Y - Ŷ|
```

Where:

```text
Y  → Actual Values

Ŷ  → Predicted Values

n  → Number of Test Samples
```

Lower MAE indicates better predictions.

**2. R² Score (Coefficient of Determination)**

R² measures how well the model explains the variation in the target variable.

Formula:

```text
R² = 1 - (SSres / SStot)
```

Where:

```text
SSres → Sum of Squared Residuals

SStot → Total Sum of Squares
```

Interpretation:

```text
R² = 1
→ Perfect prediction

R² = 0
→ Model performs like predicting the mean

R² < 0
→ Model performs worse than predicting the mean
```

---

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

Normal Equation directly calculates the coefficients for Ordinary Least Squares (OLS).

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

Learning Rate controls the size of each parameter update.

Example:

```text
Learning Rate = 0.01
```

This produces relatively small updates.

Large learning rate:

```text
0.9
```

May overshoot the minimum or make optimization unstable.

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

poly = PolynomialFeatures(degree=2)

X_poly = poly.fit_transform(X)

model = LinearRegression()

model.fit(X_poly, y)
```

Important:

Polynomial Regression is still linear with respect to its coefficients, even though it models a nonlinear relationship with the original input variable.

For a proper train-test workflow, fit the polynomial transformer on training data only.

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

Conceptually:

```text
Loss = MSE + αΣβj²
```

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

Ridge generally does not make coefficients exactly zero.

---

# 39. Lasso Regression

Lasso uses L1 regularization.

Formula:

```text
Loss = MSE + αΣ|βj|
```

Lasso can make some coefficients exactly zero.

Therefore, it can perform:

```text
Feature Selection
```

Python:

```python
from sklearn.linear_model import Lasso

model = Lasso(alpha=1.0)

model.fit(X_train, y_train)
```

---

# 40. ElasticNet

ElasticNet combines L1 and L2 regularization.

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

Important classical assumptions include:

```text
1. Linearity
2. Independence
3. Homoscedasticity
4. Appropriate residual distribution
5. No perfect multicollinearity
```

These assumptions are particularly important for:

- Coefficient interpretation
- Statistical inference
- Confidence intervals
- Hypothesis testing

For prediction, model performance should also be evaluated empirically on appropriate validation and test data.

---

# 57. Linearity

The expected target should have an appropriately linear relationship with the predictors.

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

Observations or model errors should be appropriately independent for classical regression assumptions.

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

For classical statistical inference, residuals are often assumed to be approximately normally distributed.

Important:

The target variable itself does not necessarily need to be normally distributed.

Residual diagnostics are more relevant to this assumption.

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

MSLE requires non-negative actual and predicted values.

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
    [3000]
])

y = np.array([
    200,
    300,
    400,
    500,
    600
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
| Regression | Predict continuous numerical values |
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