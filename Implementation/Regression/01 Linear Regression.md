# LINEAR REGRESSION — COMPLETE STUDY NOTES

**Beginner → Intermediate → Advanced Theory • Mathematical Derivations • Worked Problems • Python • Interview Preparation**

---
# PART 1: BEGINNER LEVEL — FOUNDATIONS

## 1. Regression Models

Regression is a Supervised Machine Learning technique used to predict
numerical target values.

Many regression models predict continuous values, such as house prices,
salaries and temperatures. Some specialized regression models predict
numerical counts.

Important Regression Models in Scikit-learn:

``` python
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

## 2. What is Regression?
Regression is a Supervised Machine Learning algorithm used to predict
numerical target values.

Examples:

-   House Price Prediction
-   Salary Prediction
-   Temperature Prediction
-   Sales Prediction
-   Student Marks Prediction
-   Car Price Prediction

Example:

  Area (sqft)   House Price
  ------------- -------------
  1000          200000
  1500          300000
  2000          400000

Here:

``` text
Input  = Area
Output = Price
```

Because Price is a numerical target, this is a Regression problem.

## 3. What is Linear Regression?

Linear Regression is a supervised machine learning algorithm that models
the expected value of a numerical target as a function that is linear in
the model coefficients.

Basic Equation:

``` text
ŷ = mx + c
```

Where:

``` text
ŷ = Predicted value
x = Input feature
m = Slope
c = Intercept
```

Example:

``` text
ŷ = 2x + 5

If x = 10:

ŷ = 2(10) + 5
ŷ = 20 + 5
ŷ = 25
```

Prediction = 25

## 4. Simple Linear Regression

Simple Linear Regression uses one independent variable to predict one
dependent variable.

Formula:

``` text
ŷ = mx + c
```

Example:

Hours Studied   Exam Marks
-------------- ------------
 1              20         
 2              40         
 3              60         
 4              80         

Relationship:

``` text
Marks = 20 × Hours
```

Therefore:

``` text
ŷ = 20x
```

If a student studies 5 hours:

``` text
ŷ = 20 × 5
ŷ = 100
```

Predicted Marks = 100

This is a mathematical example, not a guarantee that real exam marks
increase linearly with study hours.

## 5. Independent and Dependent Variables

### Independent Variable

The input variable used to make a prediction.

Also called:

-   Feature
-   Predictor
-   Input
-   X

Example: House Area

### Dependent Variable

The numerical value we want to predict.

Also called:

-   Target
-   Output
-   Y

Example: House Price

Relationship:

``` text
Area → Price
 X      Y
```

## 6. Slope (m)

Slope tells us how much the predicted Y changes when X increases by one
unit.

Formula:

``` text
m = Σ[(xi - x̄)(yi - ȳ)] / Σ[(xi - x̄)²]
```

Where:

``` text
m  = Slope
xi = Individual X value
yi = Individual Y value
x̄ = Mean of X
ȳ = Mean of Y
```

### Example

Calculation using Least Squares Method

Given:

``` text
x = [1000, 1500, 2000]
y = [200, 300, 400]
```

Step 1: Calculate Mean of X

``` text
x̄ = (1000 + 1500 + 2000) / 3
x̄ = 4500 / 3
x̄ = 1500
```

Step 2: Calculate Mean of Y

``` text
ȳ = (200 + 300 + 400) / 3
ȳ = 900 / 3
ȳ = 300
```

Step 3: Calculate Deviations

  xi - x̄   yi - ȳ   (xi - x̄)(yi - ȳ)   (xi - x̄)²
  -------- -------- ------------------ -----------
  -500     -100     50000              250000
  0        0        0                  0
  500      100      50000              250000

Numerator:

``` text
Σ[(xi - x̄)(yi - ȳ)]
= 50000 + 0 + 50000
= 100000
```

Denominator:

``` text
Σ[(xi - x̄)²]
= 250000 + 0 + 250000
= 500000
```

Calculate Slope:

``` text
m = 100000 / 500000
m = 0.2
```

Therefore:

``` text
Slope = 0.2
```

Interpretation:

For every 1-unit increase in X, predicted Y increases by 0.2 units.

### Python Implementation

``` python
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

``` text
Slope: 0.2
```

## 7. Intercept (c)

Intercept is the model's predicted value of Y when X = 0.

Formula:

``` text
c = ȳ - mx̄
```

Using the previous example:

``` text
x̄ = 1500
ȳ = 300
m = 0.2
```

Calculation:

``` text
c = 300 - (0.2 × 1500)
c = 300 - 300
c = 0
```

Therefore:

``` text
Intercept = 0
```

Final Regression Equation:

``` text
ŷ = mx + c

ŷ = 0.2x + 0

ŷ = 0.2x
```

Interpretation:

When X = 0, the model predicts Y = 0.

Note: The intercept may not have a useful real-world interpretation if
zero is outside the observed data range.

### Python

``` python
m = 0.2
x_mean = 1500
y_mean = 300

c = y_mean - m * x_mean

print("Intercept:", c)
```

Output:

``` text
Intercept: 0.0
```

## 8. Prediction Formula

Formula:

``` text
ŷ = mx + c
```

Using the previous model:

``` text
m = 0.2
c = 0
x = 2500
```

Calculation:

``` text
ŷ = 0.2(2500) + 0
ŷ = 500
```

Prediction = 500

### Python

``` python
m = 0.2
c = 0
x = 2500

prediction = m * x + c

print("Prediction:", prediction)
```

Output:

``` text
Prediction: 500.0
```

## Data Table

Y            X             XY            X²
------- -------------- -------------- ----------
1            1              1              1
2            3              6              9
4            4             16             16
5            6             30             36
5            7             35             49
7           10             70            100
8           11             88            121
9           14            126            196
ΣY = 41      ΣX = 56       ΣXY = 372     ΣX² = 528

Given:

- n = 8
- ΣX = 56
- ΣY = 41
- ΣXY = 372
- ΣX² = 528

## Regression Model

Y = a + bX

Where:

- a = Intercept
- b = Regression Coefficient (Slope)
- X = Independent Variable
- Y = Dependent Variable

## Method 1: Direct Formula Method

### Step 1: Calculate Regression Coefficient (b)

Formula:

b = [nΣXY − ΣXΣY] / [nΣX² − (ΣX)²]

Putting the values:

b = [8(372) − (56 × 41)] / [8(528) − (56)²]

b = [2976 − 2296] / [4224 − 3136]

b = 680 / 1088

**b = 0.625**

### Step 2: Calculate Mean Values

X̄ = ΣX / n

X̄ = 56 / 8

**X̄ = 7**

Ȳ = ΣY / n

Ȳ = 41 / 8

**Ȳ = 5.125**

### Step 3: Calculate Intercept (a)

Formula:

a = Ȳ − bX̄

a = 5.125 − (0.625 × 7)

a = 5.125 − 4.375

**a = 0.75**

### Final Answer

Regression coefficient:

b = 0.625

Intercept:

a = 0.75

**Regression Line:**

Y = 0.75 + 0.625X

---

## Method 2: Normal Equations Method

Regression Model:

Y = a + bX

### Step 1: Form Normal Equations

First Normal Equation:

na + bΣX = ΣY

8a + 56b = 41  ........ (i)

Second Normal Equation:

aΣX + bΣX² = ΣXY

56a + 528b = 372  ........ (ii)

### Step 2: Eliminate a

Multiply equation (i) by 56:

448a + 3136b = 2296  ........ (iii)

Multiply equation (ii) by 8:

448a + 4224b = 2976  ........ (iv)

Subtract (iii) from (iv):

(448a − 448a) + (4224b − 3136b) = 2976 − 2296

1088b = 680

b = 680 / 1088

**b = 0.625**

### Step 3: Calculate a

Substitute b = 0.625 into equation (i):

8a + 56b = 41

8a + 56(0.625) = 41

8a + 35 = 41

8a = 41 − 35

8a = 6

**a = 0.75**

### Final Answer

**Y = 0.75 + 0.625X**

---

## Method 3: Mean Deviation Method

Given:

X̄ = 7

Ȳ = 5.125

Let:

x = X − X̄

y = Y − Ȳ

### Deviation Table

Y            X            yi - ȳ       xi - x̄       xy           x²
----------- ------------ ------------ ------------ ------------ -------
1            1           -4.125       -6            24.75        36
2            3           -3.125       -4            12.50        16
4            4           -1.125       -3            3.375         9
5            6           -0.125       -1            0.125         1
5            7           -0.125        0            0             0
7           10            1.875        3            5.625         9
8           11            2.875        4            11.50        16
9           14            3.875        7            27.125       49
Total                     0            0            85           136

### Step 1: Calculate b

Formula:

b = Σxy / Σx²

b = 85 / 136

**b = 0.625**

### Step 2: Calculate a

a = Ȳ − bX̄

a = 5.125 − (0.625 × 7)

a = 5.125 − 4.375

**a = 0.75**

### Final Answer

**Y = 0.75 + 0.625X**

---

## Method 4: Matrix or Determinant Method

From the normal equations:

8a + 56b = 41
56a + 528b = 372

### Step 1: Matrix Form

[  8   56 ] [ a ]   [  41 ]
[ 56  528 ] [ b ] = [ 372 ]

### Step 2: Calculate Determinant (Δ)

Δ = |  8   56 |
    | 56  528 |

Δ = (8 × 528) − (56 × 56)
Δ = 4224 − 3136
Δ = 1088

### Step 3: Calculate Δa

Δa = |  41   56 |
     | 372  528 |

Δa = (41 × 528) − (56 × 372)
Δa = 21648 − 20832
Δa = 816

### Step 4: Calculate Δb

Δb = |  8   41 |
     | 56  372 |

Δb = (8 × 372) − (41 × 56)
Δb = 2976 − 2296
Δb = 680

### Step 5: Calculate a and b

Using Cramer's Rule:

a = Δa / Δ
a = 816 / 1088
a = 0.75

b = Δb / Δ
b = 680 / 1088
b = 0.625

### Final Answer

Y = 0.75 + 0.625X
---

## Methood 5: Simplle Lineaar reegression Using Matrix Forrm

## Question

Calculate the regression coefficient and obtain the line of regression from the following data.

## Data Table

| X |  2 |  5 |  6 |  8 | 11 |
| - | -: | -: | -: | -: | -: |
| Y |  8 |  6 |  4 |  3 |  1 |

## Formula


Y = Xβ

β = (X'X)^(-1) X'Y

Where:

- X = Design Matrix
- X' = Transpose of X
- Y = Output Matrix
- β = Coefficient Matrix
- (X'X)⁻¹ = Inverse Matrix

ORDINARY LEAST SQUARES (OLS) – LINEAR REGRESSION

STEP 1: CONSTRUCT MATRICES

Given Data:

X = 2, 5, 6, 8, 11
Y = 8, 6, 4, 3, 1

X =

[1   2]
[1   5]
[1   6]
[1   8]
[1  11]

X' =

[1   1   1   1   1]
[2   5   6   8  11]

Y =

[8]
[6]
[4]
[3]
[1]

β =

[β0]
[β1]


STEP 2: CALCULATE X'X

X' =

[1   1   1   1   1]

[2   5   6   8  11]

X =

[1   2]

[1   5]

[1   6]

[1   8]

[1  11]

**Now, multiply Row × Column:**

**1st Element:**

= (1×1) + (1×1) + (1×1) + (1×1) + (1×1)

= 1 + 1 + 1 + 1 + 1

= 5

**2nd Element:**

= (1×2) + (1×5) + (1×6) + (1×8) + (1×11)

= 2 + 5 + 6 + 8 + 11

= 32

**3rd Element:**

= (2×1) + (5×1) + (6×1) + (8×1) + (11×1)

= 2 + 5 + 6 + 8 + 11

= 32

**4th Element:**

= (2×2) + (5×5) + (6×6) + (8×8) + (11×11)

= 4 + 25 + 36 + 64 + 121

= 250

**Final Answer:**

X'X =

[5    32]

[32  250]


STEP 3: CALCULATE (X'X)^(-1)

Determinant:

Δ = (5 × 250) - (32 × 32)

Δ = 1250 - 1024

Δ = 226

Inverse Matrix Formula:

A^(-1) = 1/(ad - bc) ×

[d   -b]
[-c   a]

Therefore,

(X'X)^(-1) = 1/226 ×

[250  -32]
[-32    5]


STEP 4: CALCULATE X'Y

Formula:

X'Y =

[1   1   1   1   1]
[2   5   6   8  11]

×

[8]
[6]
[4]
[3]
[1]

First Row:

= 1×8 + 1×6 + 1×4 + 1×3 + 1×1

= 8 + 6 + 4 + 3 + 1

= 22

Second Row:

= 2×8 + 5×6 + 6×4 + 8×3 + 11×1

= 16 + 30 + 24 + 24 + 11

= 105

Therefore,

X'Y =

[22 ]
[105]


STEP 5: CALCULATE BETA (β)

Formula:

β = (X'X)^(-1) X'Y

Substitute the values:

β = 1/226 ×

[250  -32]   [22 ]
[-32    5] × [105]

Matrix Multiplication:

First Row:

= (250 × 22) + (-32 × 105)

= 5500 - 3360

= 2140

Second Row:

= (-32 × 22) + (5 × 105)

= -704 + 525

= -179

Therefore,

β = 1/226 ×

[2140]
[-179 ]

Now divide:

β0 = 2140 / 226

β0 = 9.4690

β1 = -179 / 226

β1 = -0.7920


STEP 6: FINAL COEFFICIENTS

β0 (Intercept) = 9.4690

β1 (Coefficient) = -0.7920


STEP 7: FINAL REGRESSION EQUATION

Formula:

Y = β0 + β1X

Substitute the values:

Y = 9.4690 + (-0.7920)X

Final Answer:

Y = 9.4690 - 0.7920X


STEP 8: INTERPRETATION

When X increases by 1 unit, the predicted value of Y decreases by approximately 0.7920 units.

CONCLUSION:

The Ordinary Least Squares (OLS) method is used to calculate the best-fit regression line by minimizing the sum of squared errors.

The final regression equation is:

**Y = 9.4690 − 0.7920X**

---

# PART 2: MODEL ERRORS AND EVALUATION

## 9. Residual / Error

Residual is the difference between the actual value and predicted value.

Formula:

``` text
Residual = Actual - Predicted

e = y - ŷ
```

Example:

``` text
Actual = 100
Predicted = 90

Residual = 100 - 90
Residual = 10
```

### Python

``` python
actual = 100
predicted = 90

residual = actual - predicted

print("Residual:", residual)
```

Output:

``` text
Residual: 10
```

Important:

``` text
Positive residual:
Actual > Predicted

Negative residual:
Actual < Predicted

Zero residual:
Actual = Predicted
```

## 10. Cost Function

A Cost Function measures how far predictions are from actual values.

The goal of Linear Regression is to minimize the Cost Function.

A common cost function is Mean Squared Error (MSE).

Formula:

``` text
J(m,c) = (1/n) × Σ(yi - ŷi)²
```

Where:

``` text
n  = Number of observations
yi = Actual value
ŷi = Predicted value
```

Example:

``` text
Actual:
[10, 20]

Predicted:
[12, 18]
```

Errors:

``` text
10 - 12 = -2
20 - 18 = 2
```

Squared Errors:

``` text
(-2)² = 4
2² = 4
```

Calculation:

``` text
MSE = (4 + 4) / 2
MSE = 4
```

Cost = 4

## 11. MAE --- Mean Absolute Error

MAE measures the average absolute difference between actual and
predicted values.

Formula:

``` text
MAE = (1/n) × Σ|yi - ŷi|
```

Example:

``` text
Actual:
[10, 20]

Predicted:
[12, 18]
```

Absolute Errors:

``` text
|10 - 12| = 2
|20 - 18| = 2
```

Calculation:

``` text
MAE = (2 + 2) / 2
MAE = 2
```

### Python

``` python
from sklearn.metrics import mean_absolute_error

y_true = [10, 20]
y_pred = [12, 18]

mae = mean_absolute_error(y_true, y_pred)

print("MAE:", mae)
```

Output:

``` text
MAE: 2.0
```

Interpretation:

``` text
MAE = 0
→ Perfect predictions on these observations.

Lower MAE
→ Smaller average absolute prediction error.
```

MAE is expressed in the same unit as the target.

## 12. MSE --- Mean Squared Error

MSE measures the average squared difference between actual and predicted
values.

Formula:

``` text
MSE = (1/n) × Σ(yi - ŷi)²
```

Example:

``` text
Actual:
[10, 20]

Predicted:
[12, 18]
```

Errors:

``` text
[-2, 2]
```

Squared Errors:

``` text
[4, 4]
```

Calculation:

``` text
MSE = (4 + 4) / 2
MSE = 4
```

### Python

``` python
from sklearn.metrics import mean_squared_error

y_true = [10, 20]
y_pred = [12, 18]

mse = mean_squared_error(y_true, y_pred)

print("MSE:", mse)
```

Output:

``` text
MSE: 4.0
```

Important:

-   MSE penalizes large errors more heavily because errors are squared.
-   MSE is expressed in squared target units.

## 13. RMSE --- Root Mean Squared Error

RMSE is the square root of MSE.

Formula:

``` text
RMSE = √MSE
```

Example:

``` text
MSE = 4

RMSE = √4

RMSE = 2
```

### Python

``` python
import math

mse = 4

rmse = math.sqrt(mse)

print("RMSE:", rmse)
```

Output:

``` text
RMSE: 2.0
```

Advantages:

-   RMSE is expressed in the same unit as the target.
-   It penalizes large errors more heavily than MAE.

## 14. R² Score --- Coefficient of Determination

R² measures how much variation in the target is explained by the model
relative to a mean-baseline model.

Formula:

``` text
R² = 1 - (SSres / SStot)
```

Where:

``` text
SSres = Σ(yi - ŷi)²

SStot = Σ(yi - ȳ)²
```

Example:

``` text
Actual:
[10, 20, 30]

Predicted:
[12, 18, 28]
```

Calculate Mean:

``` text
ȳ = (10 + 20 + 30) / 3
ȳ = 20
```

Calculate SSres:

``` text
SSres = (10-12)² + (20-18)² + (30-28)²
      = 4 + 4 + 4
      = 12
```

Calculate SStot:

``` text
SStot = (10-20)² + (20-20)² + (30-20)²
      = 100 + 0 + 100
      = 200
```

Calculate R²:

``` text
R² = 1 - (12 / 200)
   = 1 - 0.06
   = 0.94
```

Therefore:

``` text
R² = 0.94
```

Interpretation:

``` text
R² = 1
→ Perfect fit on the evaluated observations.

R² = 0
→ Same squared-error performance as predicting the evaluation-set mean.

R² < 0
→ Worse than predicting the evaluation-set mean.
```

Important:

R² can be negative, especially when the model performs poorly on unseen
data.

### Python

``` python
from sklearn.metrics import r2_score

y_true = [10, 20, 30]
y_pred = [12, 18, 28]

r2 = r2_score(y_true, y_pred)

print("R2 Score:", r2)
```

Output:

``` text
R2 Score: 0.94
```

## 15. Train-Test Split

We divide a dataset into two parts:

``` text
Training Data
Testing Data
```

Example:

``` text
100 samples

80 → Training
20 → Testing
```

### Python

``` python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
```

Explanation:

``` text
test_size=0.2
→ 20% testing data.

Remaining 80%
→ Training data.

random_state=42
→ Makes the split reproducible.
```

Why?

We use testing data to evaluate how the model performs on unseen
observations.

Do not use the test set to tune hyperparameters or repeatedly make
modeling decisions. Use validation data or cross-validation for those
tasks.

## 16. Build Linear Regression Model

Python:

``` python
from sklearn.linear_model import LinearRegression

model = LinearRegression()

model.fit(X_train, y_train)
```

Explanation:

``` text
LinearRegression()
→ Creates an Ordinary Least Squares regression model.

fit()
→ Learns the model parameters from training data.
```

Important:

Scikit-learn's LinearRegression uses Ordinary Least Squares (OLS) and a
numerical least-squares solver.

It does not use Gradient Descent by default.

## 17. Prediction

Python:

``` python
y_pred = model.predict(X_test)
```

Example:

``` text
Actual:
[200, 300, 400]

Predicted:
[210, 290, 390]
```

The model predicts target values using the input features.

## 18. Coefficients

A coefficient represents the change in the model's predicted target when
a feature increases by one unit, holding all other features constant.

Python:

``` python
print("Coefficients:", model.coef_)
```

Example:

``` text
Coefficient = 0.2
```

For a one-feature model:

``` text
If X increases by 1 unit,
predicted Y increases by 0.2 units.
```

For Multiple Linear Regression, each coefficient is interpreted while
holding the other features constant.

Coefficient interpretation describes the model's relationship. It does
not automatically prove causation.

## 19. Intercept in Scikit-Learn

Python:

``` python
print("Intercept:", model.intercept_)
```

Example:

``` text
Intercept = 5
```

Equation:

``` text
ŷ = 2x + 5
```

The intercept is the predicted target when all input features are zero.

------------------------------------------------------------------------

# PART 3: MULTIPLE LINEAR REGRESSION

## 20. What is Multiple Linear Regression?

Multiple Linear Regression is a supervised machine learning algorithm used to predict a target value using two or more input features.

Formula:

y = b0 + b1x1 + b2x2 + ... + bnxn + ε

Where:

- y = Actual target
- b0 = Intercept (Bias)
- x1, x2, ..., xn = Input features
- b1, b2, ..., bn = Coefficients / Weights
- n = Total number of features
- ε = Error term

Prediction formula:

ŷ = b0 + b1x1 + b2x2 + ... + bnxn

Example:

Suppose we want to predict house prices using two features:

- Age -> Age of the house
- Size -> Size of the house (sqft)
- Price -> House price (Target)

## 21. Dataset & Goal

House     Age     Size (sqft)     Price 
-------  -------  ----------      ------- 
 1         5        1000          300000 
 2         10       1200          350000 
 3         15       1500          425000 
 4         20       1800          500000 
 5         25       2000          550000
 6         8        1100          325000 
 7         12       1400          400000 
 8         18       1600          450000 
 9         22       1900          525000 
 10        30       2200          600000

Goal: Predict the price of a new house with Age = 10 and Size = 1300. (See Section 29 for the worked prediction after deriving the model.)

## 22. Least Squares Method

Least Squares Method finds the best coefficients that minimize the sum of squared prediction errors.

1. Prediction Formula: ŷ = b0 + b1x1 + b2x2
   - Example (b0 = 100000, b1 = 2000, b2 = 300, x1 = 5, x2 = 1000):
     ŷ = 100000 + (2000 × 5) + (300 × 1000) = 410000
2. Residual: e = y - ŷ
   - Example (y = 450000, ŷ = 410000): e = 450000 - 410000 = 40000
3. Squared Error: e² = (y - ŷ)²
   - Example: 40000² = 1600000000
4. Sum of Squared Errors: SSE = Σ(y - ŷ)²
   - Example (errors 40000, 30000, 50000): SSE = 1600000000 + 900000000 + 2500000000 = 5000000000
5. Substitute Prediction Formula:
   SSE = Σ(y - b0 - b1x1 - b2x2)²
6. Goal: Minimize SSE with respect to b0, b1, b2.

## 23. Mathematical Derivation Using Partial Derivatives

Cost function:

J = Σ(y - b0 - b1x1 - b2x2)²

### Step 1: Partial Derivative with Respect to b0

∂J/∂b0 = 0  =>  Σ(y - b0 - b1x1 - b2x2) = 0
nb0 + b1Σx1 + b2Σx2 = Σy  (Equation 1)

### Step 2: Partial Derivative with Respect to b1

∂J/∂b1 = 0  =>  Σx1(y - b0 - b1x1 - b2x2) = 0
b0Σx1 + b1Σx1² + b2Σx1x2 = Σx1y  (Equation 2)

### Step 3: Partial Derivative with Respect to b2

∂J/∂b2 = 0  =>  Σx2(y - b0 - b1x1 - b2x2) = 0
b0Σx2 + b1Σx1x2 + b2Σx2² = Σx2y  (Equation 3)

### Final Three Normal Equations

1. nb0 + b1Σx1 + b2Σx2 = Σy
2. b0Σx1 + b1Σx1² + b2Σx1x2 = Σx1y
3. b0Σx2 + b1Σx1x2 + b2Σx2² = Σx2y

## 24. Calculated Summations

Here x1 = Age, x2 = Size, and y = Price:

Summation  Value 
--------- ----------
n         10
Σx1       165 
Σx2       15700 
Σy        4425000 
Σx1²      3291 
Σx2²      26110000 
Σx1x2     287700 
Σx1y      80175000 
Σx2y      7312500000 

## 25. Forming Normal Equations

- Equation (1): 10b0 + 165b1 + 15700b2 = 4425000
- Equation (2): 165b0 + 3291b1 + 287700b2 = 80175000
- Equation (3): 15700b0 + 287700b1 + 26110000b2 = 7312500000

## 26. Solving Equations Using Elimination Method

### Step 1: Express b0 from Equation (1)

b0 + 16.5b1 + 1570b2 = 442500  =>  b0 = 442500 - 16.5b1 - 1570b2

### Step 2: Substitute b0 into Equation (2)

165(442500 - 16.5b1 - 1570b2) + 3291b1 + 287700b2 = 80175000
568.5b1 + 28650b2 = 7162500  (Equation A)

### Step 3: Substitute b0 into Equation (3)

15700(442500 - 16.5b1 - 1570b2) + 287700b1 + 26110000b2 = 7312500000
28650b1 + 1461000b2 = 365250000  (Equation B)

### Step 4: Solve Equations (A) and (B)

Checking b1 = 0 and b2 = 250:
- Equation (A): 568.5(0) + 28650(250) = 7162500
- Equation (B): 28650(0) + 1461000(250) = 365250000

### Step 5: Back-Substitute for b0

b0 = 442500 - 16.5(0) - 1570(250) = 50000

Final coefficients: b0 = 50000, b1 = 0, b2 = 250.

## 27. Final Multiple Linear Regression Equation

ŷ = 50000 + 0(Age) + 250(Size) = 50000 + 250(Size)

## 28. Predict New House Price

For Age = 10 and Size = 1300:

ŷ = 50000 + 0(10) + 250(1300) = 375000

- Intercept = 50000
- Age coefficient = 0 (dataset-specific property, not a general housing rule)
- Size coefficient = 250 per sqft holding Age constant

## 29. Prediction Error Calculation

Error = Actual - Predicted,  AE = |Actual - Predicted|

Example (Actual = 380000, Predicted = 375000): Error = 5000, AE = 5000.

## 30. Cost Function — Mean Squared Error (Training Fit)

On this constructed dataset where Price = 50000 + 250 × Size:

MSE = (0² + 0² + ... + 0²) / 10 = 0

Training performance only; does not prove generalization on unseen data.

## 31. Root Mean Squared Error (RMSE)

RMSE = √MSE = √0 = 0

## 32. R-Squared (R²)

With SSres = 0:

R² = 1 - (SSres / SStot) = 1 - (0 / SStot) = 1

Training R² = 1 does not guarantee perfect predictions on unseen data.

## 33. Gradient Descent Mathematics

Cost function:

J(b0, b1, b2) = (1 / 2m) × Σ(ŷ - y)²

Partial derivatives:

∂J/∂b0 = (1/m) × Σ(ŷ - y)
∂J/∂b1 = (1/m) × Σ(ŷ - y)x1
∂J/∂b2 = (1/m) × Σ(ŷ - y)x2

Update rules (learning rate α):

b0 <- b0 - α(∂J/∂b0)
b1 <- b1 - α(∂J/∂b1)
b2 <- b2 - α(∂J/∂b2)

======================================
Dataset & Parameters:
X = [3, 5], y = [60, 100], n = 2
m_0 = 0, b_0 = 0, alpha = 0.01, T = 5

Basic Gradient Descent (t = 0, 1, ..., T-1):
y_hat = b + m * X
J(m, b) = (1 / (2 * n)) * sum((y_hat_i - y_i)^2)
dJ/db = (1 / n) * sum(y_hat_i - y_i)
dJ/dm = (1 / n) * sum((y_hat_i - y_i) * X_i)
b <- b - alpha * (dJ/db)
m <- m - alpha * (dJ/dm)

Prediction for x = 6:
y_hat(6) = m * 6 + b

Early Stopping (Tolerance):
T_max = 10000, epsilon = 0.001
J_prev = J(m_0, b_0)
After update: J_curr = J(m, b)
Stop if |J_prev - J_curr| < epsilon, else J_prev <- J_curr

Compare with Previous:
Same initial m_0 = 0, b_0 = 0, n = 2, alpha = 0.01 with T = 1
```[cite: 1, 2, 3, 4, 5, 6, 7]


import numpy as np

# Dataset
X = np.array([3, 5])
y = np.array([60, 100])

# 1. Basic Gradient Descent
m, b = 0, 0
n = 2
learning_rate = 0.01
iterations = 5

for _ in range(iterations):
    # step 01 : Compute predictions
    predictions = b + m * X
    cost = (1 / (2 * n)) * np.sum((predictions - y) ** 2)

    # Step 02: Compute gradients
    db = (1 / n) * np.sum(predictions - y)  # Gradient for bias
    dm = (1 / n) * np.sum((predictions - y) * X)  # Gradient for slope

    # Step 03 : Update Coefficient
    b = b - learning_rate * db
    m = m - learning_rate * dm
    print(f"m (slope): {m:.4f}, b (intercept): {b:.4f}, Cost : {cost}")

print("\nFinal Parameters:")
print(f"m (slope): {m:.4f}, b (intercept): {b:.4f}")

# Prediction for x = 6
x = 6
y_pred = m * x + b
print(f" y = {y_pred:.3f}")


# 2. Gradient Descent with Early Stopping
def compute_cost(b, m, X, y):
    predictions = b + m * X
    cost = (1 / (2 * n)) * np.sum((predictions - y) ** 2)
    return cost

m, b = 0, 0
n = 2
iterations = 10000
tolerance = 0.001

# Initial cost
prev_cost = compute_cost(b, m, X, y)
for iteration in range(iterations):

    # step 01 : Compute predictions
    predictions = b + m * X

    # Step 02: Compute gradients
    db = (1 / n) * np.sum(predictions - y)  # Gradient for bias
    dm = (1 / n) * np.sum((predictions - y) * X)  # Gradient for weight

    # Step 03 : Update Coefficient
    b -= learning_rate * db
    m -= learning_rate * dm

    # step 04 : Compute the new cost after the update
    current_cost = compute_cost(b, m, X, y)

    # Step 05 : convergence
    if abs(prev_cost - current_cost) < tolerance:
        print(f"Convergence reached at iteration {iteration+1}")
        break
    prev_cost = current_cost


# 3. Compare with Previous (single iteration setup)
m, b = 0, 0
n = 2
learning_rate = 0.01
iterations = 1
```[cite: 1, 2, 3, 4, 5, 6, 7]

## 34. Multiple Regression Coefficients in Matrix Form

(Note: β0, β1, β2 and X' correspond to the same regression parameters and transpose notation as b0, b1, b2 and X'.)

## Data Table

 Y     X1     X2 
----  ------ ------
9      1      10
10     3      14
13     4      15
14     6      18
16     7      20

Model: Y = β0 + β1X1 + β2X2

Formula: β = (X'X)^(-1) X'Y

STEP 1: CONSTRUCT MATRICES

X =
[1  1  10]
[1  3  14]
[1  4  15]
[1  6  18]
[1  7  20]

X' =
[1   1   1   1   1]
[1   3   4   6   7]
[10  14  15  18  20]

Y =
[9 ]
[10]
[13]
[14]
[16]

STEP 2: CALCULATE X'X

X'X =
[1   1   1   1   1]      [1  1  10]
[1   3   4   6   7]  ×   [1  3  14]
[10  14  15  18  20]     [1  4  15]
                         [1  6  18]
                         [1  7  20]

Multiply Row × Column:
- (1,1) Element: (1×1) + (1×1) + (1×1) + (1×1) + (1×1) = 5
- (1,2) Element: (1×1) + (1×3) + (1×4) + (1×6) + (1×7) = 21
- (1,3) Element: (1×10) + (1×14) + (1×15) + (1×18) + (1×20) = 77
- (2,1) Element: (1×1) + (3×1) + (4×1) + (6×1) + (7×1) = 21
- (2,2) Element: (1×1) + (3×3) + (4×4) + (6×6) + (7×7) = 1 + 9 + 16 + 36 + 49 = 111
- (2,3) Element: (1×10) + (3×14) + (4×15) + (6×18) + (7×20) = 10 + 42 + 60 + 108 + 140 = 360
- (3,1) Element: (10×1) + (14×1) + (15×1) + (18×1) + (20×1) = 77
- (3,2) Element: (10×1) + (14×3) + (15×4) + (18×6) + (20×7) = 10 + 42 + 60 + 108 + 140 = 360
- (3,3) Element: (10×10) + (14×14) + (15×15) + (18×18) + (20×20) = 100 + 196 + 225 + 324 + 400 = 1245

Final Answer:
X'X =
[5    21    77]
[21   111   360]
[77   360  1245]

STEP 3: CALCULATE (X'X)^(-1)

Determinant:
det(X'X) = 5(111 × 1245 - 360 × 360) - 21(21 × 1245 - 360 × 77) + 77(21 × 360 - 111 × 77)
         = 5(138195 - 129600) - 21(26145 - 27720) + 77(7560 - 8547)
         = 5(8595) - 21(-1575) + 77(-987)
         = 42975 + 33075 - 75999
         = 51

Cofactor & Adjugate Matrix (since X'X is symmetric, adj(X'X) = C):
- C11 = +(111 × 1245 - 360 × 360) = 8595
- C12 = -(21 × 1245 - 360 × 77) = -(-1575) = 1575
- C13 = +(21 × 360 - 111 × 77) = -987
- C21 = 1575
- C22 = +(5 × 1245 - 77 × 77) = 6225 - 5929 = 296
- C23 = -(5 × 360 - 21 × 77) = -(1800 - 1617) = -183
- C31 = -987
- C32 = -183
- C33 = +(5 × 111 - 21 × 21) = 555 - 441 = 114

Therefore,
(X'X)^(-1) = (1/51) ×
[8595    1575    -987]
[1575     296    -183]
[-987    -183     114]

STEP 4: CALCULATE X'Y

X'Y =
[1   1   1   1   1]      [9 ]
[1   3   4   6   7]  ×   [10]
[10  14  15  18  20]     [13]
                         [14]
                         [16]

- First Row:  (1×9) + (1×10) + (1×13) + (1×14) + (1×16) = 9 + 10 + 13 + 14 + 16 = 62
- Second Row: (1×9) + (3×10) + (4×13) + (6×14) + (7×16) = 9 + 30 + 52 + 84 + 112 = 287
- Third Row:  (10×9) + (14×10) + (15×13) + (18×14) + (20×16) = 90 + 140 + 195 + 252 + 320 = 997

Therefore,
X'Y =
[62 ]
[287]
[997]

STEP 5: CALCULATE BETA (β)

β = (X'X)^(-1) X'Y = (1/51) ×
[8595    1575    -987]      [62 ]
[1575     296    -183]  ×   [287]
[-987    -183     114]      [997]

Matrix Multiplication:
- First Row:  (8595 × 62) + (1575 × 287) + (-987 × 997) = 532890 + 452025 - 984039 = 876
- Second Row: (1575 × 62) + (296 × 287) + (-183 × 997) = 97650 + 84952 - 182451 = 151
- Third Row:  (-987 × 62) + (-183 × 287) + (114 × 997) = -61194 - 52521 + 113658 = -57

Therefore,
β = (1/51) ×
[876]
[151]
[-57]

Now divide:
β0 = 876 / 51 ≈ 17.1765
β1 = 151 / 51 ≈ 2.9608
β2 = -57 / 51 ≈ -1.1176

STEP 6: FINAL COEFFICIENTS

β0 (Intercept) = 17.1765
β1 (Coefficient of X1) = 2.9608
β2 (Coefficient of X2) = -1.1176

STEP 7: FINAL REGRESSION EQUATION

Formula: Y = β0 + β1X1 + β2X2
Substitute the values: Y = 17.1765 + 2.9608X1 + (-1.1176)X2

Final Answer:
Y = 17.1765 + 2.9608X1 - 1.1176X2

STEP 8: INTERPRETATION

- Holding X2 constant, when X1 increases by 1 unit, the predicted value of Y increases by approximately 2.9608 units.
- Holding X1 constant, when X2 increases by 1 unit, the predicted value of Y decreases by approximately 1.1176 units.

CONCLUSION:

The Ordinary Least Squares (OLS) method is used to estimate the multiple regression parameters by minimizing the sum of squared errors.

The final regression equation is:
Y = 17.1765 + 2.9608X1 - 1.1176X2


# PART 4: PYTHON IMPLEMENTATION

## 35. Python Implementation from Scratch

``` python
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

# Least Squares Solution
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
```

Expected Output:

``` text
Intercept: 50000
Age Coefficient: 0
Size Coefficient: 250
Predicted Price: 375000
```

## 36. Python Implementation Using Scikit-Learn

Scikit-Learn provides a ready-made LinearRegression model.

### Step 1: Import Libraries

``` python
import numpy as np

from sklearn.linear_model import LinearRegression

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)
```

### Step 2: Prepare Dataset

``` python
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
```

### Step 3: Create Model

``` python
model = LinearRegression()
```

### Step 4: Train Model

``` python
model.fit(X, y)
```

### Step 5: Get Coefficients

``` python
print("Intercept:", model.intercept_)

print("Coefficients:", model.coef_)
```

### Step 6: Predict New House Price

``` python
new_house = np.array([[10, 1300]])

prediction = model.predict(new_house)

print("Predicted Price:", prediction[0])
```

### Step 7: Evaluate Model

``` python
y_pred = model.predict(X)

print("MAE:", mean_absolute_error(y, y_pred))

print("MSE:", mean_squared_error(y, y_pred))

print("R2 Score:", r2_score(y, y_pred))
```

Important:

These are training metrics because predictions are evaluated on the same
data used to fit the model. Use a separate test set to estimate
performance on unseen observations.

------------------------------------------------------------------------

# PART 5: INTERMEDIATE LEVEL

## 37. Vector Form

Multiple Linear Regression can be represented using matrix notation.

Formula:

Y = Xβ + ε

Where:

Y = Target vector
X = Feature matrix
β = Coefficient vector
ε = Error vector

If there are m observations and p predictors, including the intercept column:

X has shape m × p

β has shape p × 1

Y has shape m × 1

ε has shape m × 1

Example:

Target Vector:

Y =

[200
 300
 400]

Feature Matrix including an intercept column:

X =

[1  1000]
[1  1500]
[1  2000]

Coefficient Calculation:

1. Slope (β1):

β1 = (Y2 - Y1) / (X2 - X1)

β1 = (300 - 200) / (1500 - 1000)

β1 = 100 / 500

β1 = 0.2

2. Intercept (β0):

Y1 = β0 + β1 × X1

200 = β0 + 0.2 × 1000

200 = β0 + 200

β0 = 200 - 200

β0 = 0

General Normal Equation:

For Ordinary Least Squares, when X has full column rank, the coefficient vector can be calculated using the Normal Equation.

β̂ = (Xᵀ X)⁻¹ Xᵀ Y

Where:

Xᵀ = Transpose of the feature matrix
(Xᵀ X)⁻¹ = Inverse of the matrix
β̂ = Estimated coefficient vector

Coefficient Vector:

β =

[0
 0.2]

Verification:

Y = Xβ + ε

[1  1000]   [0]     [200]
[1  1500] × [0.2] = [300]
[1  2000]           [400]

Calculation:

First observation:

1 × 0 + 1000 × 0.2 = 200

Second observation:

1 × 0 + 1500 × 0.2 = 300

Third observation:

1 × 0 + 2000 × 0.2 = 400

Therefore, the predicted target vector is:

Ŷ =

[200
 300
 400]

Error Calculation:

ε = Y - Ŷ

ε =

[200    [200
 300  -  300
 400]    400]

ε =

[0
 0
 0]

Therefore:

Y = Xβ

Since predicted values are exactly equal to actual values, the error is zero for all observations.

Conclusion:

Vector form represents Multiple Linear Regression using matrices. It makes calculations easier, especially when there are multiple observations and multiple input features.

1. Dataset

X1    X2    X3    X4    Y

1     2     1     3     19
2     1     2     1     15
3     2     1     2     18
4     3     2     1     22
5     2     3     2     27
6     3     2     3     29

2. Multiple Linear Regression Formula

Y = β0 + β1X1 + β2X2 + β3X3 + β4X4 + ε

Where:

β0 = Intercept
β1 = Slope of X1
β2 = Slope of X2
β3 = Slope of X3
β4 = Slope of X4
ε = Error

3. Vector Form

Y =

[19
15
18
22
27
29]

Feature Matrix including an intercept column:

X =

[1  1  2  1  3]
[1  2  1  2  1]
[1  3  2  1  2]
[1  4  3  2  1]
[1  5  2  3  2]
[1  6  3  2  3]

Matrix Shape:

X = 6 × 5

Y = 6 × 1

β = 5 × 1

### 4. Coefficient Calculation

General Normal Equation:

β̂ = (XᵀX)⁻¹ XᵀY

Step 1: Calculate Xᵀ

Xᵀ =

[1  1  1  1  1  1]
[1  2  3  4  5  6]
[2  1  2  3  2  3]
[1  2  1  2  3  2]
[3  1  2  1  2  3]

Step 2: Calculate XᵀX

XᵀX =

[6   21  13  11  12]
[21  91  50  43  43]
[13  50  31  24  27]
[11  43  24  23  21]
[12  43  27  21  28]

Step 3: Calculate XᵀY

XᵀY =

[130]
[500]
[296]
[250]
[271]

Step 4: Calculate (XᵀX)⁻¹

(XᵀX)⁻¹ =

[ 6.5000   0.8333  -1.6667  -2.1667  -0.8333]
[ 0.8333   0.2708  -0.3750  -0.4375  -0.0833]
[-1.6667  -0.3750   0.9167   0.5417   0]
[-2.1667  -0.4375   0.5417   1.1042   0.2500]
[-0.8333  -0.0833   0         0.2500   0.3333]

Step 5: Apply Normal Equation

β̂ = (XᵀX)⁻¹ XᵀY

β̂ =

[ 6.5000   0.8333  -1.6667  -2.1667  -0.8333]
[ 0.8333   0.2708  -0.3750  -0.4375  -0.0833]
[-1.6667  -0.3750   0.9167   0.5417   0]
[-2.1667  -0.4375   0.5417   1.1042   0.2500]
[-0.8333  -0.0833   0         0.2500   0.3333]

×

[130]
[500]
[296]
[250]
[271]

Step 6: Final Coefficient Vector

β̂ =

[0.8333]
[0.7917]
[2.5833]
[3.7083]
[2.8333]

Therefore:

β0 = 0.8333

β1 = 0.7917

β2 = 2.5833

β3 = 3.7083

β4 = 2.8333

5. Coefficient Vector

β =

[0.8333
0.7917
2.5833
3.7083
2.8333]

6. Final Regression Equation

Ŷ = 0.8333 + 0.7917X1 + 2.5833X2 + 3.7083X3 + 2.8333X4

7. Prediction Verification

First Observation:

Ŷ = 0.8333 + 0.7917(1) + 2.5833(2) + 3.7083(1) + 2.8333(3)

Ŷ = 19

Second Observation:

Ŷ = 0.8333 + 0.7917(2) + 2.5833(1) + 3.7083(2) + 2.8333(1)

Ŷ = 15.25

Third Observation:

Ŷ = 0.8333 + 0.7917(3) + 2.5833(2) + 3.7083(1) + 2.8333(2)

Ŷ = 17.75

8. Error Calculation

ε = Y - Ŷ

Actual Y:

[19
15
18
22
27
29]

Predicted Ŷ:

[19
15.25
17.75
22
26.75
29.25]

Error:

ε =

[0
-0.25
0.25
0
0.25
-0.25]

Conclusion

In Multiple Linear Regression, when there are 4 input features (X1, X2, X3, X4), we calculate 4 slopes (β1, β2, β3, β4) and 1 intercept (β0).

All coefficients are calculated together using the Normal Equation.

Therefore, the coefficient vector contains 5 values.

## 39. Normal Equation

The Normal Equation is a mathematical method used to calculate Linear
Regression coefficients directly.

Formula:

``` text
β = (XᵀX)⁻¹XᵀY
```

Where:

``` text
Xᵀ = Transpose of X

(XᵀX)⁻¹ = Inverse of XᵀX

Y = Target vector

β = Coefficient vector
```

Important:

The inverse formula requires XᵀX to be invertible. If it is singular,
use a suitable least-squares solver or pseudoinverse.

## 40. Feature Scaling

Feature Scaling transforms numerical features to comparable scales.

Why use Feature Scaling?

-   Helps Gradient Descent converge more efficiently.
-   Prevents features with large numerical ranges from dominating
    distance-based methods.
-   Helps regularized models behave more consistently.

Two common methods:

### Standardization

Formula:

``` text
z = (x - μ) / σ
```

Where:

``` text
x = Original value

μ = Mean

σ = Standard deviation
```

Result:

The transformed feature has approximately mean 0 and standard deviation
1.

### Min-Max Scaling

Formula:

``` text
X_scaled = (X - X_min) / (X_max - X_min)
```

Result:

Usually scales values between 0 and 1.

Python:

``` python
from sklearn.preprocessing import StandardScaler, MinMaxScaler

standard_scaler = StandardScaler()

minmax_scaler = MinMaxScaler()
```

Fit scalers only on training data, then transform validation and test
data using the fitted scaler. A Pipeline helps prevent data leakage.

## 41. Polynomial Regression

Polynomial Regression models nonlinear relationships by adding
polynomial features.

Example:

``` text
y = b0 + b1x + b2x²
```

For a cubic relationship:

``` text
y = b0 + b1x + b2x² + b3x³
```

Although the relationship with x can be curved, the model remains linear
in its coefficients.

Python:

``` python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline

model = make_pipeline(
    PolynomialFeatures(degree=2),
    LinearRegression()
)
```

## 42. Underfitting

Underfitting occurs when a model is too simple to capture important
patterns in the data.

Characteristics:

-   High training error.
-   High testing error.
-   High bias.

Possible solutions:

-   Add useful features.
-   Use a more flexible model.
-   Reduce excessive regularization.

## 43. Overfitting

Overfitting occurs when a model learns the training data too closely,
including noise, and performs poorly on unseen data.

Characteristics:

-   Very low training error.
-   Much higher testing error.
-   High variance.

Possible solutions:

-   Use more training data.
-   Apply regularization.
-   Reduce unnecessary features.
-   Use cross-validation.
-   Choose a simpler model.

## 44. Bias and Variance

### Bias

Bias is the error caused by overly simple assumptions in a model.

High Bias:

-   Model is too simple.
-   May cause underfitting.

### Variance

Variance describes how much a model's predictions change when trained on
different datasets.

High Variance:

-   Model is too sensitive to training data.
-   May cause overfitting.

The Bias-Variance Tradeoff is the balance between these two sources of
error.

## 45. Cross Validation

Cross Validation evaluates a model using multiple training and
validation splits.

Example: 5-Fold Cross Validation.

``` text
Dataset is divided into 5 folds.

Fold 1 → Validation
Other 4 → Training

Fold 2 → Validation
Other 4 → Training

Repeat until all 5 folds have been used.
```

Python:

``` python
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

print("Mean Score:", scores.mean())
```

------------------------------------------------------------------------

# PART 6: ADVANCED LEVEL

## 46. Regularization

Regularization adds a penalty to the model's loss function to discourage
overly large coefficients.

Purpose:

-   Reduce overfitting.
-   Control coefficient magnitude.
-   Improve generalization.

Important methods:

``` text
Ridge Regression
Lasso Regression
ElasticNet Regression
```

## 47. Ridge Regression

Ridge Regression uses L2 Regularization.

Formula:

``` text
J = SSE + λΣβj²
```

Where:

``` text
λ = Regularization strength

βj = Model coefficients
```

Ridge shrinks coefficients toward zero but generally does not make them
exactly zero.

Python:

``` python
from sklearn.linear_model import Ridge

model = Ridge(alpha=1.0)

model.fit(X_train, y_train)
```

## 48. Lasso Regression

Lasso Regression uses L1 Regularization.

Formula:

``` text
J = SSE + λΣ|βj|
```

Lasso can make some coefficients exactly zero, so it can perform feature
selection.

Python:

``` python
from sklearn.linear_model import Lasso

model = Lasso(alpha=1.0)

model.fit(X_train, y_train)
```

## 49. ElasticNet Regression

ElasticNet combines L1 and L2 Regularization.

Formula:

``` text
J = SSE
  + λ1Σ|βj|
  + λ2Σβj²
```

It combines properties of Ridge and Lasso.

Python:

``` python
from sklearn.linear_model import ElasticNet

model = ElasticNet(
    alpha=1.0,
    l1_ratio=0.5
)

model.fit(X_train, y_train)
```

## 50. Ridge vs Lasso vs ElasticNet

  -----------------------------------------------------------------------
  Ridge                   Lasso                   ElasticNet
  ----------------------- ----------------------- -----------------------
  L2 penalty              L1 penalty              L1 + L2 penalties

  Shrinks coefficients    Can set coefficients to Can set coefficients to
                          zero                    zero

  Usually retains all     Performs feature        Performs feature
  features                selection               selection

  Useful with correlated  Useful when sparse      Useful when combining
  features                solutions are           both penalties
                          appropriate             
  -----------------------------------------------------------------------

Regularization strength should be selected using validation data or
cross-validation.

## 51. Multicollinearity

Multicollinearity occurs when two or more independent variables are
highly linearly related.

Example:

``` text
House Size
Number of Rooms
Number of Bedrooms
```

These features may be strongly related.

Problems:

-   Coefficients can become unstable.
-   Standard errors may increase.
-   It becomes difficult to interpret individual coefficients.

Possible solutions:

-   Remove redundant features.
-   Combine related features.
-   Use Ridge Regression.
-   Investigate Variance Inflation Factor (VIF).

## 52. VIF --- Variance Inflation Factor

VIF measures how much the variance of an estimated regression
coefficient is inflated due to linear relationships among predictors.

Formula:

``` text
VIF = 1 / (1 - Rj²)
```

Where:

``` text
Rj² = R-squared from regressing one predictor
     on the other predictors.
```

A high VIF indicates potentially problematic multicollinearity. Common
thresholds are guidelines, not universal rules.

## 53. Assumptions of Multiple Linear Regression

### 1. Linearity in Parameters

The conditional mean of the target should be correctly represented by a
function that is linear in the model coefficients.

Transformations such as x² can represent curved relationships with the
original feature.

### 2. Independence of Errors

For usual classical analysis, errors should be independent across
observations.

Repeated measurements, groups and time-series data may violate this
assumption.

### 3. Zero Conditional Mean (Exogeneity)

The expected error given the input features should be zero.

``` text
E(error | X) = 0
```

This is a central condition for unbiased OLS coefficient estimates.

### 4. Homoscedasticity

Residual variance should remain approximately constant across predicted
values.

Heteroscedasticity can make conventional standard errors unreliable.
Robust standard errors may be appropriate.

### 5. No Perfect Multicollinearity

Independent features should not have perfect linear relationships with
one another.

### 6. Normality of Errors

Normally distributed errors are useful for exact small-sample classical
statistical inference.

Normality is not required for OLS coefficients to be unbiased when the
zero-conditional-mean assumption holds.

### 7. Outliers and Influential Observations

Extreme or high-leverage observations can significantly influence
regression coefficients and should be investigated.

## 54. Homoscedasticity

Homoscedasticity means that the variance of residuals is approximately
constant across the range of predicted values.

``` text
Var(error | X) = Constant
```

It is an important assumption for conventional OLS standard errors.

## 55. Heteroscedasticity

Heteroscedasticity occurs when residual variance changes across
observations or predicted values.

Example:

Prediction errors become larger for more expensive houses.

Possible solutions:

-   Transform the target.
-   Use robust standard errors.
-   Investigate missing features.
-   Consider an appropriate weighted regression method.

## 56. Residual Analysis

Residual Analysis is used to examine model errors and check whether
model assumptions are reasonable.

Residual:

``` text
e = y - ŷ
```

Useful diagnostic plots:

-   Residuals vs Fitted Plot
-   Q-Q Plot
-   Histogram of Residuals
-   Residuals vs Feature Plot

A random residual pattern around zero is generally desirable.

## 57. Outliers

Outliers are observations that differ substantially from the general
pattern of the data.

They may occur because of:

-   Data entry mistakes.
-   Measurement errors.
-   Unusual but valid observations.
-   Rare events.

Outliers should be investigated rather than automatically removed.

## 58. How to Handle Outliers

Possible methods:

-   Verify and correct data errors.
-   Investigate unusual observations.
-   Use transformations when appropriate.
-   Consider robust regression.
-   Use domain knowledge before removing observations.

## 59. HuberRegressor

HuberRegressor is a robust regression method that uses a loss function
combining squared error for small residuals and absolute-error-like
behavior for large residuals.

It is less sensitive to large residuals than ordinary squared-error
regression.

Python:

``` python
from sklearn.linear_model import HuberRegressor

model = HuberRegressor()

model.fit(X_train, y_train)
```

## 60. RANSACRegressor

RANSAC stands for Random Sample Consensus.

It fits a model using selected subsets of observations and identifies a
consensus set of inliers.

It can be useful when the dataset contains many outliers.

Python:

``` python
from sklearn.linear_model import RANSACRegressor
from sklearn.linear_model import LinearRegression

model = RANSACRegressor(
    estimator=LinearRegression()
)

model.fit(X_train, y_train)
```

## 61. TheilSenRegressor

Theil-Sen is a robust regression estimator based on the median of
regression estimates from subsets of observations.

It is less sensitive to outliers than ordinary least squares in suitable
settings.

Python:

``` python
from sklearn.linear_model import TheilSenRegressor

model = TheilSenRegressor()

model.fit(X_train, y_train)
```

## 62. BayesianRidge

BayesianRidge is a Bayesian regression model that estimates coefficient
distributions using Bayesian inference.

It can provide uncertainty information about estimated coefficients and
predictions under its modeling assumptions.

Python:

``` python
from sklearn.linear_model import BayesianRidge

model = BayesianRidge()

model.fit(X_train, y_train)
```

## 63. SGDRegressor

SGDRegressor uses Stochastic Gradient Descent to optimize a linear
regression-style objective.

It can be useful for large datasets and incremental learning workflows.

Python:

``` python
from sklearn.linear_model import SGDRegressor

model = SGDRegressor(
    max_iter=1000,
    tol=1e-3,
    random_state=42
)

model.fit(X_train, y_train)
```

## 64. PassiveAggressiveRegressor

PassiveAggressiveRegressor is an online learning algorithm that updates
its model when prediction errors exceed a specified tolerance.

It is designed for incremental learning tasks.

Python:

``` python
from sklearn.linear_model import PassiveAggressiveRegressor

model = PassiveAggressiveRegressor(
    max_iter=1000,
    random_state=42
)

model.fit(X_train, y_train)
```

## 65. QuantileRegressor

QuantileRegressor predicts a specified conditional quantile of the
target rather than only its conditional mean.

Example:

``` text
Quantile = 0.5
```

This estimates the conditional median.

Python:

``` python
from sklearn.linear_model import QuantileRegressor

model = QuantileRegressor(
    quantile=0.5,
    alpha=0.0
)

model.fit(X_train, y_train)
```

## 66. TweedieRegressor

TweedieRegressor is a Generalized Linear Model that supports different
target distributions through its power parameter.

It is useful for certain non-negative target distributions.

Python:

``` python
from sklearn.linear_model import TweedieRegressor

model = TweedieRegressor(
    power=1.5,
    alpha=0.1
)

model.fit(X_train, y_train)
```

## 67. PoissonRegressor

PoissonRegressor is a Generalized Linear Model commonly used for
count-type targets.

Example:

``` text
Number of Website Visits
Number of Accidents
Number of Sales
```

Python:

``` python
from sklearn.linear_model import PoissonRegressor

model = PoissonRegressor()

model.fit(X_train, y_train)
```

## 68. GammaRegressor

GammaRegressor is a Generalized Linear Model commonly used for positive
continuous targets with suitable distributional assumptions.

Example:

``` text
Insurance Claim Amount
Positive Cost Values
```

Python:

``` python
from sklearn.linear_model import GammaRegressor

model = GammaRegressor()

model.fit(X_train, y_train)
```

## 69. Data Leakage

Data Leakage occurs when information that would not legitimately be
available at prediction time enters the training process.

Examples:

-   Using future information to predict the past.
-   Scaling the full dataset before splitting.
-   Including a feature that directly reveals the target.
-   Using test data during model selection.

Prevention:

-   Split data before fitting preprocessing steps.
-   Use Pipelines.
-   Keep the test set separate until final evaluation.
-   Ensure features are available at prediction time.

## 70. Pipeline

A Pipeline combines preprocessing and a machine learning model into one
workflow.

Benefits:

-   Cleaner code.
-   Consistent preprocessing.
-   Helps prevent data leakage.
-   Works with cross-validation and hyperparameter tuning.

Python:

``` python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

model = make_pipeline(
    StandardScaler(),
    Ridge(alpha=1.0)
)

model.fit(X_train, y_train)
```

## 71. Hyperparameter Tuning

Hyperparameter Tuning is the process of selecting the best model
configuration.

Examples:

``` text
Ridge alpha
Lasso alpha
ElasticNet l1_ratio
Polynomial degree
```

Hyperparameters are selected using validation data or cross-validation.

## 72. GridSearchCV

GridSearchCV tests all specified combinations of hyperparameters using
cross-validation.

Python:

``` python
from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import Ridge

model = Ridge()

params = {
    "alpha": [0.01, 0.1, 1, 10, 100]
}

grid = GridSearchCV(
    model,
    params,
    cv=5,
    scoring="r2"
)

grid.fit(X_train, y_train)

print("Best Parameters:", grid.best_params_)
```

## 73. RandomizedSearchCV

RandomizedSearchCV evaluates a specified number of sampled
hyperparameter combinations.

It can be more efficient than an exhaustive grid when the search space
is large.

Python:

``` python
from sklearn.model_selection import RandomizedSearchCV
from sklearn.linear_model import Ridge

model = Ridge()

params = {
    "alpha": [0.001, 0.01, 0.1, 1, 10, 100]
}

search = RandomizedSearchCV(
    model,
    params,
    n_iter=5,
    cv=5,
    scoring="r2",
    random_state=42
)

search.fit(X_train, y_train)

print("Best Parameters:", search.best_params_)
```

## 74. Adjusted R²

Adjusted R² modifies R² to account for the number of predictors in the
model.

Formula:

``` text
Adjusted R² = 1 - [(1 - R²)(n - 1)/(n - p - 1)]
```

Where:

``` text
n = Number of observations

p = Number of predictors
```

Unlike ordinary R², Adjusted R² can decrease when unnecessary predictors
are added.

## 75. Confidence Interval vs Prediction Interval

### Confidence Interval

A Confidence Interval estimates a range for an unknown population
parameter or the conditional mean response.

### Prediction Interval

A Prediction Interval estimates a range for an individual future
observation.

Prediction intervals are generally wider because they include both
uncertainty in the estimated mean and individual observation variation.

## 76. How to Select a Regression Model

Consider:

-   Type of target variable.
-   Relationship between features and target.
-   Dataset size.
-   Presence of outliers.
-   Multicollinearity.
-   Interpretability requirements.
-   Prediction accuracy.
-   Model assumptions.
-   Computational resources.

Compare models using appropriate validation methods and metrics.

## 77. How to Deploy a Regression Model

General workflow:

``` text
1. Train Model
       ↓
2. Evaluate Model
       ↓
3. Select Final Model
       ↓
4. Save Model
       ↓
5. Load Model in Application
       ↓
6. Receive Input Features
       ↓
7. Make Prediction
       ↓
8. Return Predicted Value
       ↓
9. Monitor Model Performance
```

Example: Saving a Model

``` python
import joblib

joblib.dump(model, "regression_model.pkl")
```

Loading a Model:

``` python
model = joblib.load("regression_model.pkl")

prediction = model.predict(X_new)
```

# PART 7: QUICK REVISION

## 78. Important Formulas

  Concept                      Formula
  ---------------------------- --------------------------------------
  Simple Linear Regression     ŷ = mx + c
  Multiple Linear Regression   ŷ = b0 + b1x1 + ... + bnxn
  Slope                        m = Σ\[(xi-x̄)(yi-ȳ)\] / Σ\[(xi-x̄)²\]
  Intercept                    c = ȳ - mx̄
  Residual                     e = y - ŷ
  Squared Error                (y - ŷ)²
  SSE                          Σ(y - ŷ)²
  MSE                          Σ(y - ŷ)² / n
  MAE                          Σ\|y - ŷ\| / n
  RMSE                         √MSE
  R²                           1 - (SSres / SStot)
  Normal Equation              β = (XᵀX)⁻¹XᵀY
  Gradient Descent             θ := θ - α∇J(θ)
  Standardization              z = (x - μ) / σ
  Min-Max Scaling              (x - xmin) / (xmax - xmin)
  VIF                          1 / (1 - Rj²)

## 79. Quick Revision Table

  Topic                 Remember
  --------------------- ----------------------------------------
  Regression            Predict numerical target values
  Linear Regression     ŷ = mx + c
  Multiple Regression   Uses two or more features
  Slope                 Rate of change
  Intercept             Predicted Y when all X values are zero
  Residual              Actual - Predicted
  MAE                   Average absolute error
  MSE                   Average squared error
  RMSE                  Square root of MSE
  R²                    Performance relative to mean baseline
  Adjusted R²           R² adjusted for predictors
  Ridge                 L2
  Lasso                 L1
  ElasticNet            L1 + L2
  Gradient Descent      Iterative optimization
  Normal Equation       OLS coefficient solution
  Cross Validation      Multiple validation splits
  Huber                 Robust to large residuals
  RANSAC                Consensus-based robust regression
  Theil-Sen             Robust regression
  SGD                   Stochastic optimization
  Passive Aggressive    Online learning
  Quantile              Conditional quantile
  Poisson               Count-type target
  Gamma                 Positive continuous target
  Tweedie               Certain non-negative distributions
  VIF                   Multicollinearity diagnostic
  Pipeline              Preprocessing + model
  GridSearchCV          Hyperparameter search
  RandomizedSearchCV    Random hyperparameter search

## 80. Complete Machine Learning Workflow

``` text
Dataset
   ↓
Exploratory Data Analysis (EDA)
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
   ↓
Monitor Performance
```

## 81. Final Short Summary

### Linear Regression

``` text
ŷ = mx + c
```

### Multiple Linear Regression

``` text
ŷ = b0 + b1x1 + b2x2 + ... + bnxn
```

### Normal Equation

``` text
β = (XᵀX)⁻¹XᵀY
```

### Gradient Descent

``` text
θ = θ - α∇J(θ)
```

### Regularization

``` text
Ridge
→ L2

Lasso
→ L1

ElasticNet
→ L1 + L2
```

### Main Evaluation Metrics

``` text
MAE
MSE
RMSE
R²
Adjusted R²
MAPE
MSLE
```

### Robust Regression

``` text
HuberRegressor
RANSACRegressor
TheilSenRegressor
```

### Optimization / Online Learning

``` text
SGDRegressor
PassiveAggressiveRegressor
```

### Generalized Linear Models

``` text
PoissonRegressor
GammaRegressor
TweedieRegressor
```

### Advanced Concepts

``` text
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

**Final Note:**

Linear Regression is one of the fundamental algorithms in Machine
Learning. Understanding its mathematical foundation, assumptions,
evaluation metrics, regularization methods and practical implementation
is important before moving to more advanced Machine Learning algorithms.

---

# PART 8: ADDITIONAL STEP-BY-STEP NUMERICAL SOLUTIONS

## 1. Covariance–Variance Method
Given X=[1000,1500,2000], Y=[200,300,400].

X̄=(1000+1500+2000)/3=1500
Ȳ=(200+300+400)/3=300

Deviations:
(−500,−100), (0,0), (500,100)

Σ(x−X̄)(y−Ȳ)=50,000+0+50,000=100,000
Σ(x−X̄)²=250,000+0+250,000=500,000

Using population covariance/variance (both divide by n):
Cov(X,Y)=100,000/3=33,333.333
Var(X)=500,000/3=166,666.667

b=Cov/Var=33,333.333/166,666.667=**0.2**
a=Ȳ−bX̄=300−0.2×1500=**0**
Line: **Ŷ=0.2X**. For X=2500, Ŷ=500.

## 2. Adjusted R² Numerical Example
Adjusted R² = 1 − (1−R²)(n−1)/(n−p−1).
For n=10 observations, p=2 predictors, R²=0.80:
Adjusted R²=1−(1−0.80)×9/(10−2−1)
=1−0.20×9/7=1−0.257143=**0.742857**.

## 3. MAPE and MSLE
**MAPE example:** actual=[100,200], predicted=[90,220].
Absolute percentage errors:
|100−90|/100×100=10%
|200−220|/200×100=10%
MAPE=(10%+10%)/2=**10%**.
Caution: MAPE is undefined when an actual value is zero and unstable near zero.

**MSLE example:** actual=[1,3], predicted=[2,2].
MSLE = mean[(ln(1+y)−ln(1+ŷ))²]
= {[ln2−ln3]²+[ln4−ln3]²}/2
≈ [0.164402+0.082761]/2
≈ **0.123582**.

## 4. Gradient Descent — One Full Numerical Update
Fit ŷ=b₀+b₁x using points (1,2),(2,3). Start b₀=0, b₁=0, learning rate α=0.1.
Use J=(1/2m)Σ(ŷ−y)², so:
∂J/∂b₀=(1/m)Σ(ŷ−y)
∂J/∂b₁=(1/m)Σ(ŷ−y)x

At start, predictions=[0,0]; errors (ŷ−y)=[−2,−3].
m=2.
Gradient b₀=[−2+(−3)]/2=**−2.5**.
Gradient b₁=[(−2×1)+(−3×2)]/2=(−2−6)/2=**−4**.

Update:
b₀(new)=0−0.1(−2.5)=**0.25**
b₁(new)=0−0.1(−4)=**0.40**

New predictions:
x=1: ŷ=0.25+0.40=0.65
x=2: ŷ=0.25+0.80=1.05

New errors (ŷ−y)=[−1.35,−1.95].
New cost J=(1/(2×2))[(−1.35)²+(−1.95)²]
=(1/4)(1.8225+3.8025)=**1.40625**.
Initial cost=(1/4)(4+9)=3.25, so this update reduced the cost.

## 5. Feature Scaling — Standardization and Min-Max
Data x=[10,20,30]. Mean μ=(10+20+30)/3=20.
Population standard deviation σ=√[((10−20)²+(20−20)²+(30−20)²)/3]
=√(200/3)=8.164966.
z=(x−μ)/σ:
10 → −10/8.164966=**−1.2247**
20 → **0**
30 → **1.2247**

Min-Max:
xscaled=(x−xmin)/(xmax−xmin), xmin=10, xmax=30.
10→0/20=**0**
20→10/20=**0.5**
30→20/20=**1**.

## 6. Polynomial Regression — Fit a Quadratic
Given points (x,y)=(0,1),(1,2),(2,5). Fit y=b₀+b₁x+b₂x².

Create features [1,x,x²]. Normal equations:
Σ1=3; Σx=3; Σx²=5; Σx³=9; Σx⁴=17
Σy=8; Σxy=12; Σx²y=22

Thus:
3b₀+3b₁+5b₂=8 ...(1)
3b₀+5b₁+9b₂=12 ...(2)
5b₀+9b₁+17b₂=22 ...(3)

(2)−(1): 2b₁+4b₂=4 → b₁+2b₂=2 ...(A)
(3)−(1): 2b₀+6b₁+12b₂=14 → b₀+3b₁+6b₂=7 ...(B)
From (1), b₀+b₁+(5/3)b₂=8/3.
Using A: b₁=2−2b₂.
Substitute in (1): 3b₀+3(2−2b₂)+5b₂=8 → 3b₀−b₂=2.
Using (B): b₀+3(2−2b₂)+6b₂=7 → b₀=1.
Then 3(1)−b₂=2 → b₂=1; b₁=0.
**Fitted polynomial:** ŷ=1+x².
Check: x=0→1; x=1→2; x=2→5.

## 7. Ridge Regression — Simple Numeric Example
For a one-feature regression through the origin with x=[1,2], y=[1,2], Ridge objective:
J=Σ(y−bx)²+λb², λ=1.
Differentiate: −2Σx(y−bx)+2λb=0
⇒ b(Σx²+λ)=Σxy
Σx²=1+4=5; Σxy=1+4=5.
b=5/(5+1)=**0.833333**.
Without penalty, b=5/5=1. Ridge shrinks the coefficient toward zero.
(Intercept is omitted in this tiny illustration; standard implementations generally do not penalize the intercept.)

## 8. Lasso — Simple Numeric Example (soft threshold)
For centered one-feature data and objective J=(1/2)Σ(y−bx)²+λ|b|, let Σx²=5, Σxy=5, λ=1.
The unpenalized coefficient is z=Σxy/Σx²=1.
For this one-dimensional case, Lasso solution is soft-thresholded:
b=sign(z)×max(|z|−λ/Σx²,0)
=1×max(1−1/5,0)=**0.8**.
If λ=6: b=max(1−6/5,0)=**0**; the feature coefficient becomes zero.

## 9. ElasticNet — Numerical Objective Example
ElasticNet combines L1 and L2 penalties. For a one-feature centered problem, use:
J=(1/2)Σ(y−bx)² + λ[ r|b| + (1−r)b²/2 ].
Let Σx²=5, Σxy=5, λ=1, r=0.5.
For positive b, derivative gives:
−Σxy + bΣx² + λr + λ(1−r)b=0
b(5+0.5)=5−0.5
b=4.5/5.5=**0.818182**.
This example illustrates the combined shrinkage; software conventions may scale the loss/penalty differently.

## 10. VIF — Variance Inflation Factor
Suppose predictor X₁ is regressed on all other predictors and that auxiliary regression has R₁²=0.80.
VIF₁=1/(1−R₁²)=1/(1−0.80)=1/0.20=**5**.
Meaning: the estimated coefficient variance is inflated by a factor of 5 relative to an orthogonal-predictor situation, under the usual VIF interpretation.

## 11. Five-Fold Cross-Validation — Mean Score
Suppose five validation R² scores are [0.80, 0.82, 0.78, 0.84, 0.81].
Mean CV score=(0.80+0.82+0.78+0.84+0.81)/5
=4.05/5=**0.81**.
The fold scores show variation; report mean and spread rather than only the best fold.

## 12. Robust Regression — Huber Loss Numerical Example
Huber loss with threshold δ=1:
Lδ(e)=0.5e² if |e|≤1; otherwise δ(|e|−0.5δ).
For residuals e=[0.5,2,−3]:
e=0.5: loss=0.5×0.5²=**0.125**
e=2: loss=1×(2−0.5)=**1.5**
e=−3: loss=1×(3−0.5)=**2.5**
Total Huber loss=0.125+1.5+2.5=**4.125**.
Large residuals grow linearly rather than quadratically.

## 13. RANSAC — Tiny Consensus Example
Suppose a fitted candidate line is ŷ=2x+1 and inlier tolerance is 1.5.
Data points: (1,3), (2,5), (3,7), (4,20).
Predictions at x=1,2,3,4 are 3,5,7,9.
Absolute residuals are 0,0,0,11.
With tolerance 1.5, first three points are inliers; last is an outlier.
Consensus set size=**3**. RANSAC would prefer a candidate supported by a large consensus set, subject to its sampling procedure.

## 14. Theil–Sen — Median of Pairwise Slopes
Data: (1,2), (2,3), (3,5).
Pairwise slopes:
Between points 1&2: (3−2)/(2−1)=1
1&3: (5−2)/(3−1)=1.5
2&3: (5−3)/(3−2)=2
Median slope=(1+1.5+2)/3=**1.5**.
Intercept is median of (yᵢ−1.5xᵢ):
for three points: 0.5, 0, 0.5 → median=**0.5**.
Theil–Sen line: **ŷ=0.5+1.5x**.

## 15. SGD — One Stochastic Update
Use one sample (x=2,y=5), model ŷ=bx, start b=0, learning rate α=0.1.
Squared-error loss for one sample: L=0.5(ŷ−y)².
Gradient dL/db=(ŷ−y)x.
At b=0: ŷ=0; gradient=(0−5)×2=−10.
Update bnew=0−0.1(−10)=**1**.
New prediction at x=2 is ŷ=1×2=**2**. Further updates/epochs continue learning.


# PART 9: IMPORTANT INTERVIEW QUESTIONS AND ANSWERS

## Q1. What is Regression?

Regression is a supervised machine learning technique used to predict
numerical target values.

## Q2. What is Linear Regression?

Linear Regression models the expected value of a numerical target using
a function that is linear in its coefficients.

## Q3. What is Simple Linear Regression?

Simple Linear Regression uses one independent variable to predict a
dependent variable.

## Q4. What is Multiple Linear Regression?

Multiple Linear Regression uses two or more independent variables to
predict a target variable.

## Q5. What is the formula of Multiple Linear Regression?

``` text
ŷ = b0 + b1x1 + b2x2 + ... + bnxn
```

## Q6. What is an Intercept?

Intercept is the predicted target value when all input features are
zero.

## Q7. What are Coefficients?

Coefficients represent the change in predicted target for a one-unit
increase in a feature, keeping other features constant.

## Q8. What is a Cost Function?

A Cost Function measures prediction error.

Example:

``` text
MSE = (1/n) × Σ(y - ŷ)²
```

## Q9. What is the Least Squares Method?

It is a method that estimates regression coefficients by minimizing the
sum of squared residuals.

## Q10. What is the Normal Equation?

It is a closed-form mathematical method for calculating OLS regression
coefficients.

``` text
β = (XᵀX)⁻¹XᵀY
```

## Q11. What is Gradient Descent?

Gradient Descent is an optimization algorithm that minimizes a Cost
Function by iteratively updating model parameters.

## Q12. What is Residual?

Residual is the difference between actual and predicted values.

``` text
e = y - ŷ
```

## Q13. What is the difference between MSE and RMSE?

MSE calculates average squared prediction error.

RMSE is the square root of MSE and is expressed in the original target
unit.

## Q14. What is MAE?

MAE measures the average absolute difference between actual and
predicted values.

## Q15. What is R-Squared?

R-Squared measures the model's squared-error performance relative to a
mean-baseline model.

## Q16. Why do we use Train-Test Split?

To evaluate how well the model performs on unseen data.

## Q17. What is Multicollinearity?

Multicollinearity occurs when two or more independent variables are
highly linearly related.

## Q18. What is VIF?

VIF measures how much the variance of an estimated regression
coefficient is inflated due to relationships among predictors.

## Q19. What is Overfitting?

Overfitting occurs when a model learns the training data too closely and
performs poorly on unseen data.

## Q20. What is Underfitting?

Underfitting occurs when a model is too simple to capture important
patterns in the data.

## Q21. What is Regularization?

Regularization adds a penalty to the model's loss function to control
coefficient magnitude and reduce overfitting.

## Q22. What is Ridge Regression?

Ridge Regression uses L2 Regularization.

## Q23. What is Lasso Regression?

Lasso Regression uses L1 Regularization and can perform feature
selection.

## Q24. What is ElasticNet Regression?

ElasticNet combines L1 and L2 Regularization.

## Q25. What is Feature Scaling?

Feature Scaling transforms numerical features to comparable scales.

## Q26. What is Standardization?

Standardization transforms features using their mean and standard
deviation.

``` text
z = (x - μ) / σ
```

## Q27. What is Min-Max Scaling?

It transforms feature values into a specified range, commonly 0 to 1.

## Q28. What is Polynomial Regression?

Polynomial Regression adds polynomial features to model curved
relationships.

## Q29. What is Cross Validation?

Cross Validation evaluates a model using multiple training and
validation splits.

## Q30. What is Learning Rate?

Learning Rate controls the size of each parameter update in Gradient
Descent.

## Q31. What is Bias?

Bias is error caused by overly simple assumptions in a model.

## Q32. What is Variance?

Variance describes how sensitive a model is to changes in its training
data.

## Q33. What is Homoscedasticity?

Homoscedasticity means residual variance is approximately constant.

## Q34. What is Heteroscedasticity?

Heteroscedasticity occurs when residual variance changes across
observations.

## Q35. What is Residual Analysis?

Residual Analysis examines model errors to diagnose problems and assess
assumptions.

## Q36. What are Outliers?

Outliers are observations that differ substantially from the general
data pattern.

## Q37. What is HuberRegressor?

HuberRegressor is a robust regression method that reduces the influence
of large residuals.

## Q38. What is RANSACRegressor?

RANSACRegressor fits a model using a consensus set of observations and
can handle outliers.

## Q39. What is TheilSenRegressor?

Theil-Sen is a robust regression estimator based on the median of
estimates from subsets of observations.

## Q40. What is BayesianRidge?

BayesianRidge is a Bayesian regression model that estimates
distributions over model coefficients.

## Q41. What is SGDRegressor?

SGDRegressor uses Stochastic Gradient Descent to optimize a linear
model.

## Q42. What is PassiveAggressiveRegressor?

It is an online learning algorithm that updates a model when errors
exceed a tolerance.

## Q43. What is QuantileRegressor?

QuantileRegressor predicts a specified conditional quantile of the
target.

## Q44. What is TweedieRegressor?

TweedieRegressor is a Generalized Linear Model supporting different
target distributions.

## Q45. What is PoissonRegressor?

PoissonRegressor is commonly used for count-type targets.

## Q46. What is GammaRegressor?

GammaRegressor is commonly used for positive continuous targets under
suitable assumptions.

## Q47. What is Data Leakage?

Data Leakage occurs when information unavailable at prediction time
improperly enters model training.

## Q48. What is a Pipeline?

A Pipeline combines preprocessing and model training into one workflow.

## Q49. What is Hyperparameter Tuning?

Hyperparameter Tuning selects suitable model settings using validation
methods.

## Q50. What is GridSearchCV?

GridSearchCV evaluates all specified hyperparameter combinations using
cross-validation.

## Q51. What is RandomizedSearchCV?

RandomizedSearchCV evaluates a specified number of sampled
hyperparameter combinations.

## Q52. What is Adjusted R²?

Adjusted R² modifies R² based on the number of predictors and
observations.

## Q53. What is the difference between Confidence Interval and Prediction Interval?

A Confidence Interval estimates the conditional mean response or a
population parameter. A Prediction Interval estimates the range for an
individual future observation.

## Q54. How do you select a Regression Model?

Compare models based on target type, data characteristics, assumptions,
interpretability, validation scores and computational requirements.

## Q55. How do you deploy a Regression Model?

Train, evaluate and save the model, then load it into an application to
make predictions and monitor its performance.

## Q56. How do you interpret coefficients?

A coefficient represents the change in predicted target for a one-unit
increase in its feature, holding the other features constant.

This does not automatically imply causation.

## Q57. How do you diagnose a poor Regression Model?

Investigate:

-   Training and testing performance.
-   Residual plots.
-   Outliers and influential observations.
-   Multicollinearity.
-   Missing features.
-   Data leakage.
-   Incorrect model assumptions.
-   Data quality.

------------------------------------------------------------------------
