# Linear Regression --- Complete Notes

## Beginner → Intermediate → Advanced

------------------------------------------------------------------------

# PART 1: BEGINNER LEVEL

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

Regression is a Supervised Machine Learning technique used to predict a
numerical target value using input features.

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

| Hours Studied | Exam Marks |
|---:-----------|------------|
| 1             | 20         |
| 2             | 40         |
| 3             | 60         |
| 4             | 80         |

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

Example: Calculate Linear Regression Slope Using Covariance and Variance

Given:

x = [1000, 1500, 2000]
y = [200, 300, 400]


Step 1: Calculate Mean of X

Formula:
x̄ = Σx / n

Calculation:
x̄ = (1000 + 1500 + 2000) / 3
x̄ = 4500 / 3
x̄ = 1500


Step 2: Calculate Mean of Y

Formula:
ȳ = Σy / n

Calculation:
ȳ = (200 + 300 + 400) / 3
ȳ = 900 / 3
ȳ = 300


Step 3: Calculate Deviations

X Deviation = xi - x̄
Y Deviation = yi - ȳ

Product = (xi - x̄)(yi - ȳ)
Square = (xi - x̄)²


| xi - x̄ | yi - ȳ | Product | Square  |
|---------|---------|---------|---------|
| -500    | -100    | 50000   | 250000  |
| 0       | 0       | 0       | 0       |
| 500     | 100     | 50000   | 250000  |
|---------|---------|---------|---------|
| Total   |         | 100000  | 500000  |


Step 4: Calculate Covariance

Formula:
Cov(X,Y) = Σ(xi - x̄)(yi - ȳ) / n

Calculation:
Cov(X,Y) = 100000 / 3
Cov(X,Y) = 33333.33


Step 5: Calculate Variance

Formula:
Var(X) = Σ(xi - x̄)² / n

Calculation:
Var(X) = 500000 / 3
Var(X) = 166666.67


Step 6: Calculate Slope (b1)

Formula:
m = Cov(X,Y) / Var(X)

Calculation:
m = 33333.33 / 166666.67
m = 0.2


Step 7: Calculate Intercept (c)

Formula:
c = ȳ - b1 × x̄

Calculation:
c = 300 - (0.2 × 1500)
c = 300 - 300
c = 0


Step 8: Final Linear Regression Equation

General Formula:
ŷ = c + mx

Putting the values:
ŷ = 0 + 0.2x

Final Equation:
ŷ = 0.2x


Step 9: Prediction

Suppose:
x = 2500

Calculation:
ŷ = 0.2 × 2500
ŷ = 500


Final Answer:

Slope (b1/m) = 0.2
Intercept (b0/c) = 0

Linear Regression Equation:
ŷ = 0.2x

Predicted Value = 500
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

# PART 2: MULTIPLE LINEAR REGRESSION

## 20. What is Multiple Linear Regression?

Multiple Linear Regression is a supervised machine learning algorithm
used to predict a target value using two or more input features.

Formula:

``` text
y = b0 + b1x1 + b2x2 + ... + bnxn + ε
```

Where:

``` text
y              = Actual target
b0             = Intercept (Bias)
x1, x2, ..., xn = Input features
b1, b2, ..., bn = Coefficients / Weights
n              = Total number of features
ε              = Error term
```

Prediction formula:

``` text
ŷ = b0 + b1x1 + b2x2 + ... + bnxn
```

Example:

Suppose we want to predict house prices using two features:

``` text
Age  → Age of the house
Size → Size of the house (sqft)
Price → House price (Target)
```

## 21. Dataset

  House   Age   Size (sqft)   Price
  ------- ----- ------------- --------
  1       5     1000          300000
  2       10    1200          350000
  3       15    1500          425000
  4       20    1800          500000
  5       25    2000          550000
  6       8     1100          325000
  7       12    1400          400000
  8       18    1600          450000
  9       22    1900          525000
  10      30    2200          600000

Goal:

Predict the price of a new house.

Given:

``` text
Age = 10
Size = 1300
```

We need to calculate the predicted house price.

Price = 50000 + 250(Size)

Price = 50000 + 250(1300)

Price = 50000 + 325000

Price = 375000

## 22. Simple Linear vs Multiple Linear Regression

### Simple Linear Regression

Uses only one independent input feature.

Formula:

``` text
ŷ = b0 + b1x1
```

Example:

``` text
Area → House Price
```

### Multiple Linear Regression

Uses two or more independent input features.

Formula:

``` text
ŷ = b0 + b1x1 + b2x2 + ... + bnxn
```

Example:

``` text
Age + Size + Bedrooms → House Price
```

## 23. Least Squares Method

Least Squares Method is used to find the best coefficients that minimize
the sum of squared prediction errors.

Step 1: Prediction Formula

``` text
ŷ = b0 + b1x1 + b2x2
```

Step 2: Calculate Residual

``` text
e = y - ŷ
```

Residual = Actual - Predicted

Step 3: Squared Error

``` text
e² = (y - ŷ)²
```

Step 4: Sum of Squared Errors

``` text
SSE = Σ(y - ŷ)²
```

Substitute the prediction formula:

``` text
SSE = Σ(y - b0 - b1x1 - b2x2)²
```

Goal:

``` text
Minimize SSE
```

Step 1: Prediction Formula Formula:

ŷ = b0 + b1x1 + b2x2

Example:

b0 = 100000 b1 = 2000 b2 = 300 x1 = 5 x2 = 1000

ŷ = 100000 + (2000 × 5) + (300 × 1000)

ŷ = 100000 + 10000 + 300000

ŷ = 410000 Step 2: Calculate Residual Formula:

e = y - ŷ

Example:

Actual Price = 450000 Predicted Price = 410000

e = 450000 - 410000

e = 40000

Residual = Actual - Predicted Step 3: Squared Error Formula:

e² = (y - ŷ)²

Example:

e² = 40000²

e² = 1600000000 Step 4: Sum of Squared Errors Formula:

SSE = Σ(y - ŷ)²

Example:

House 1: Error = 40000 House 2: Error = 30000 House 3: Error = 50000

SSE = 40000² + 30000² + 50000²

SSE = 1600000000 + 900000000 + 2500000000

SSE = 5000000000 Step 5: Substitute Prediction Formula Prediction
Formula:

ŷ = b0 + b1x1 + b2x2

SSE Formula:

SSE = Σ(y - ŷ)²

After substitution:

SSE = Σ(y - b0 - b1x1 - b2x2)² Step 6: Goal Minimize SSE

The goal is to find the best values of b0, b1 and b2 that produce the
minimum Sum of Squared Errors.

## 24. Mathematical Derivation Using Partial Derivatives

Cost Function:

``` text
J = Σ(y - b0 - b1x1 - b2x2)²
```

To minimize J, calculate partial derivatives with respect to b0, b1 and
b2.

### Step 1: Partial Derivative with Respect to b0

``` text
∂J/∂b0 = 0
```

Therefore:

``` text
Σ(y - b0 - b1x1 - b2x2) = 0
```

Expand:

``` text
Σy - nb0 - b1Σx1 - b2Σx2 = 0
```

Rearrange:

``` text
nb0 + b1Σx1 + b2Σx2 = Σy
```

This is the first Normal Equation.

### Step 2: Partial Derivative with Respect to b1

``` text
∂J/∂b1 = 0
```

Therefore:

``` text
Σx1(y - b0 - b1x1 - b2x2) = 0
```

Expand:

``` text
Σx1y - b0Σx1 - b1Σx1² - b2Σx1x2 = 0
```

Rearrange:

``` text
b0Σx1 + b1Σx1² + b2Σx1x2 = Σx1y
```

This is the second Normal Equation.

### Step 3: Partial Derivative with Respect to b2

``` text
∂J/∂b2 = 0
```

Therefore:

``` text
Σx2(y - b0 - b1x1 - b2x2) = 0
```

Expand:

``` text
Σx2y - b0Σx2 - b1Σx1x2 - b2Σx2² = 0
```

Rearrange:

``` text
b0Σx2 + b1Σx1x2 + b2Σx2² = Σx2y
```

This is the third Normal Equation.

### Final Three Normal Equations

``` text
(1) nb0 + b1Σx1 + b2Σx2 = Σy

(2) b0Σx1 + b1Σx1² + b2Σx1x2 = Σx1y

(3) b0Σx2 + b1Σx1x2 + b2Σx2² = Σx2y
```

## 25. Calculated Summations

For our dataset:

  Summation   Value
  ----------- ------------
  n           10
  Σx1         165
  Σx2         15700
  Σy          4425000
  Σx1²        3291
  Σx2²        26110000
  Σx1x2       287700
  Σx1y        80175000
  Σx2y        7312500000

Where:

``` text
x1 = Age
x2 = Size
y  = Price
```

## 26. Forming Normal Equations

Substitute the summations into the three equations.

Equation (1):

``` text
10b0 + 165b1 + 15700b2 = 4425000
```

Equation (2):

``` text
165b0 + 3291b1 + 287700b2 = 80175000
```

Equation (3):

``` text
15700b0 + 287700b1 + 26110000b2 = 7312500000
```

## 27. Solving Equations Using Elimination Method

We have:

``` text
(1) 10b0 + 165b1 + 15700b2 = 4425000

(2) 165b0 + 3291b1 + 287700b2 = 80175000

(3) 15700b0 + 287700b1 + 26110000b2 = 7312500000
```

### Step 1: Find b0

Divide equation (1) by 10:

``` text
b0 + 16.5b1 + 1570b2 = 442500
```

Rearrange:

``` text
b0 = 442500 - 16.5b1 - 1570b2
```

### Step 2: Substitute b₀ into Equation (2)

``` text
165(442500 - 16.5b1 - 1570b2)
+ 3291b1 + 287700b2 = 80175000
```

Expand:

``` text
165 × 442500 = 73012500
165 × (-16.5b1) = -2722.5b1
165 × (-1570b2) = -259050b2
```

Substitute the values:

``` text
73012500 - 2722.5b1 - 259050b2
+ 3291b1 + 287700b2 = 80175000
```

Combine like terms:

For b1:

``` text
-2722.5b1 + 3291b1
= (3291 - 2722.5)b1
= 568.5b1
```

For b2:

``` text
-259050b2 + 287700b2
= (287700 - 259050)b2
= 28650b2
```

Therefore:

``` text
73012500 + 568.5b1 + 28650b2 = 80175000
```

Move the constant term to the right side:

``` text
568.5b1 + 28650b2 = 80175000 - 73012500
```

Final equation:

``` text
568.5b1 + 28650b2 = 7162500
```

This is Equation (A).

### Step 3: Substitute b0 into Equation (3)

``` text
15700(442500 - 16.5b1 - 1570b2)
+ 287700b1 + 26110000b2 = 7312500000
```

Expand:

``` text
6947250000 - 259050b1 - 24649000b2
+ 287700b1 + 26110000b2 = 7312500000
```

Combine like terms:

``` text
28650b1 + 1461000b2 = 365250000
```

This is Equation (B).

Important: The coefficient of b2 in Equation (B) is 1461000

### Step 4: Solve the Two Equations

Equation (A):

``` text
568.5b1 + 28650b2 = 7162500
```

Equation (B):

``` text
28650b1 + 1461000b2 = 365250000
```

Check the solution:

``` text
b1 = 0
b2 = 250
```

Substitute into Equation (A):

``` text
568.5(0) + 28650(250) = 7162500

0 + 7162500 = 7162500

7162500 = 7162500
```

Correct.

Substitute into Equation (B):

``` text
28650(0) + 1461000(250) = 365250000

0 + 365250000 = 365250000

365250000 = 365250000
```

Correct.

Therefore:

``` text
b1 = 0
b2 = 250
```

### Step 5: Calculate b0

Recall:

``` text
b0 = 442500 - 16.5b1 - 1570b2
```

Substitute:

``` text
b0 = 442500 - 16.5(0) - 1570(250)

b0 = 442500 - 0 - 392500

b0 = 50000
```

Final Coefficients:

``` text
b0 = 50000
b1 = 0
b2 = 250
```

## 28. Final Multiple Linear Regression Equation

General Formula:

``` text
ŷ = b0 + b1x1 + b2x2
```

Substitute the coefficients:

``` text
ŷ = 50000 + 0x1 + 250x2
```

Since x1 has a zero coefficient:

``` text
ŷ = 50000 + 250x2
```

Final trained model:

``` text
ŷ = 50000 + 0(Age) + 250(Size)
```

## 29. Predict New House Price

Given:

``` text
Age = 10
Size = 1300
```

Prediction Formula:

``` text
ŷ = 50000 + 0(Age) + 250(Size)
```

Substitute:

``` text
ŷ = 50000 + 0(10) + 250(1300)

ŷ = 50000 + 0 + 325000

ŷ = 375000
```

Final Answer:

``` text
Predicted House Price = 375000
```

Interpretation:

-   Intercept = 50000
-   Age coefficient = 0
-   Size coefficient = 250

In this constructed dataset, the model predicts an increase of 250 price
units for each additional square foot, holding Age constant.

The zero Age coefficient is a property of this dataset, not a general
rule about house prices.

## 30. Prediction Error Calculation

Error measures the difference between actual and predicted values.

Formula:

``` text
Error = Actual - Predicted
```

Suppose:

``` text
Actual Price = 380000
Predicted Price = 375000
```

Calculation:

``` text
Error = 380000 - 375000
Error = 5000
```

Absolute Error:

``` text
AE = |Actual - Predicted|

AE = |380000 - 375000|

AE = 5000
```

## 31. Cost Function --- Mean Squared Error

MSE measures the average squared difference between actual and predicted
values.

Formula:

``` text
MSE = (1/m) × Σ(y - ŷ)²
```

Where:

``` text
m = Total number of samples
y = Actual value
ŷ = Predicted value
```

For our constructed dataset, the target values follow:

``` text
Price = 50000 + 250 × Size
```

All training predictions are therefore exact.

``` text
MSE = (0² + 0² + ... + 0²) / 10

MSE = 0
```

Therefore:

``` text
MSE = 0
```

A lower MSE generally indicates smaller prediction errors.

This is training performance only; it does not establish performance on
unseen data.

## 32. Root Mean Squared Error (RMSE)

RMSE is the square root of Mean Squared Error.

Formula:

``` text
RMSE = √MSE
```

For our dataset:

``` text
RMSE = √0

RMSE = 0
```

RMSE has the same unit as the target variable.

## 33. R-Squared (R²)

R-Squared measures how much of the variation in the target is explained
by the model.

Formula:

``` text
R² = 1 - (SSres / SStot)
```

Where:

``` text
SSres = Σ(y - ŷ)²

SStot = Σ(y - ȳ)²
```

For our constructed dataset:

``` text
SSres = 0
```

Therefore:

``` text
R² = 1 - 0/SStot

R² = 1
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

An R² score of 1 on training data does not guarantee perfect predictions
on unseen data.

## 34. Gradient Descent Mathematics

Gradient Descent is an optimization algorithm used to minimize the Cost
Function by repeatedly updating model coefficients.

Cost Function:

``` text
J(b0, b1, b2) = (1/2m) × Σ(ŷ - y)²
```

Prediction Formula:

``` text
ŷ = b0 + b1x1 + b2x2
```

Partial Derivative of b0:

``` text
∂J/∂b0 = (1/m) × Σ(ŷ - y)
```

Partial Derivative of b1:

``` text
∂J/∂b1 = (1/m) × Σ(ŷ - y)x1
```

Partial Derivative of b2:

``` text
∂J/∂b2 = (1/m) × Σ(ŷ - y)x2
```

Gradient Descent Update Rules:

``` text
b0 = b0 - α(∂J/∂b0)

b1 = b1 - α(∂J/∂b1)

b2 = b2 - α(∂J/∂b2)
```

Where:

``` text
α = Learning Rate
```

The process repeats until the Cost Function becomes sufficiently small
or another stopping condition is reached.

## 35. Normal Equation vs Gradient Descent

  -----------------------------------------------------------------------
  Normal Equation                    Gradient Descent
  ---------------------------------- ------------------------------------
  Direct mathematical solution       Iterative optimization

  Uses matrix calculation            Uses derivatives

  No learning rate required          Learning rate required

  Matrix inverse or least-squares    Can be practical for large datasets,
  solving may be expensive           depending on the solver and setup

  No iterative updates required      Multiple updates required
  -----------------------------------------------------------------------

------------------------------------------------------------------------

# PART 3: PYTHON IMPLEMENTATION

## 36. Python Implementation from Scratch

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

## 37. Python Implementation Using Scikit-Learn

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

# PART 4: INTERMEDIATE LEVEL

## 38. Vector Form

Multiple Linear Regression can be represented using matrix notation.

Formula:

``` text
Y = Xβ + ε
```

Where:

``` text
Y = Target vector
X = Feature matrix
β = Coefficient vector
ε = Error vector
```

If there are m observations and p predictors, including the intercept
column:

``` text
X has shape m × p

β has shape p × 1

Y has shape m × 1
```

Example:

``` text
Y =

[200
 300
 400]
```

Feature Matrix including an intercept column:

``` text
X =

[1  1000]
[1  1500]
[1  2000]
```

Coefficient Vector:

``` text
β =

[0
 0.2]
```

Calculation:

``` text
1000(0.2) + 1(0) = 200

1500(0.2) + 1(0) = 300

2000(0.2) + 1(0) = 400
```

Therefore:

``` text
Y = Xβ
```

Since predicted values equal actual values:

``` text
ε = 0
```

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

# PART 5: ADVANCED LEVEL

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

================================================================================
REGRESSION ANALYSIS NOTES
================================================================================

  -----------------------------------------------------------------------
  EXAMPLE 1: SIMPLE LINEAR REGRESSION (Y ON X)
  -----------------------------------------------------------------------
  Question: Calculate the regression coefficient and obtain the line of
  regression for the following data.

  Data Table: Y \| X \| XY \| X\^2 ------+------+-------+------ 1 \| 1 \|
  1 \| 1 2 \| 3 \| 6 \| 9 4 \| 4 \| 16 \| 16 5 \| 6 \| 30 \| 36 5 \| 7 \|
  35 \| 49 7 \| 10 \| 70 \| 100 8 \| 11 \| 88 \| 121 9 \| 14 \| 126 \|
  196

  Summary Values (n = 8): Sum(X) = 56 Sum(Y) = 41 Sum(XY) = 372 Sum(X\^2)
  = 528

  --- METHOD 1: DIRECT FORMULA --- Model: Y = a + bX

  b = \[ n \* Sum(XY) - Sum(X) \* Sum(Y) \] / \[ n \* Sum(X\^2) -
  (Sum(X))\^2 \] b = \[ 8(372) - (56 \* 41) \] / \[ 8(528) - (56)\^2 \] b
  = (2976 - 2296) / (4224 - 3136) b = 680 / 1088 b = 0.625

  Y_bar = Sum(Y) / n = 41 / 8 = 5.125 X_bar = Sum(X) / n = 56 / 8 = 7

  a = Y_bar - b \* X_bar a = 5.125 - (0.625 \* 7) a = 5.125 - 4.375 a =
  0.75

  Line of Regression: Y = 0.75 + 0.625X

  --- METHOD 2: NORMAL EQUATIONS --- Model: Y = a + bX

  Normal Equations: n*a + b*Sum(X) = Sum(Y) =\> 8a + 56b = 41 --- (i)
  a*Sum(X) + b*Sum(X\^2)= Sum(XY) =\> 56a + 528b = 372 --- (ii)

  Multiply (i) by 56 and (ii) by 8: 448a + 3136b = 2296 --- (iii) 448a +
  4224b = 2976 --- (iv)

  Subtract (iv) from (iii): -1088b = -680 b = 680 / 1088 = 0.625

  Substitute b = 0.625 in eq (i): 8a + 56(0.625) = 41 8a + 35 = 41 8a =
  41 - 35 8a = 6 a = 6 / 8 = 0.75

  Line of Regression: Y = 0.75 + 0.625X

  --- METHOD 3: MEAN DEVIATION METHOD --- Let x = X - X_bar (where X_bar
  = 7) Let y = Y - Y_bar (where Y_bar = 5.125)

  Y \| X \| y = Y - Y_bar \| x = X - X_bar \| xy \| x\^2
  ------+------+---------------+---------------+---------+------ 1 \| 1
  \| -4.125 \| -6 \| 24.75 \| 36 2 \| 3 \| -3.125 \| -4 \| 12.5 \| 16 4
  \| 4 \| -1.125 \| -3 \| 3.375 \| 9 5 \| 6 \| -0.125 \| -1 \| 0.125 \| 1
  5 \| 7 \| -0.125 \| 0 \| 0 \| 0 7 \| 10 \| 1.875 \| 3 \| 5.625 \| 9 8
  \| 11 \| 2.875 \| 4 \| 11.5 \| 16 9 \| 14 \| 3.875 \| 7 \| 27.125 \| 49

  Totals: Sum(Y) = 41 Sum(X) = 56 Sum(xy) = 85 Sum(x\^2) = 136

  b = Sum(xy) / Sum(x\^2) = 85 / 136 = 0.625 a = Y_bar - b \* X_bar =
  5.125 - (0.625 \* 7) = 0.75

  Line of Regression: Y = a + bX Y = 0.75 + 0.625X

  --- METHOD 4: MATRIX / DETERMINANT METHOD --- From normal equations:
  8a + 56b = 41 56a + 528b = 372

  Matrix Form: \[ 8 56 \] \[ a \] = \[ 41 \] \[ 56 528 \] \[ b \] \[ 372
  \]

  Determinants: Delta = \| 8 56 \| = (528 \* 8) - (56 \* 56) = 4224 -
  3136 = 1088 \| 56 528 \|

  Delta_a = \| 41 56 \| = (41 \* 528) - (56 \* 372) = 21648 - 20832 = 816
  \| 372 528 \|

  Delta_b = \| 8 41 \| = (8 \* 372) - (56 \* 41) = 2976 - 2296 = 680 \|
  56 372 \|

  Solve for a and b: a = Delta_a / Delta = 816 / 1088 = 0.75 b = Delta_b
  / Delta = 680 / 1088 = 0.625

  Line of Regression: Y = a + bX Y = 0.75 + 0.625X
  -----------------------------------------------------------------------

## EXAMPLE 2: REGRESSION OF X ON Y (LEAST SQUARE LINE)

Question: Fit a least square line of X on Y to the data below.

Data Table: X \| Y \| XY \| Y\^2 ------+------+-------+------ 3 \| 2 \|
6 \| 4 5 \| 3 \| 15 \| 9 6 \| 4 \| 24 \| 16 8 \| 6 \| 48 \| 36 9 \| 5 \|
45 \| 25 11 \| 8 \| 88 \| 64

Summary Values (N = 6): Sum(X) = 42 Sum(Y) = 28 Sum(XY) = 226 Sum(Y\^2)
= 154

--- METHOD 1: DIRECT FORMULA --- Model: X = alpha + beta \* Y

beta = \[ N \* Sum(XY) - Sum(X) \* Sum(Y) \] / \[ N \* Sum(Y\^2) -
(Sum(Y))\^2 \] beta = \[ (6 \* 226) - (42 \* 28) \] / \[ (6 \* 154) -
(28)\^2 \] beta = (1356 - 1176) / (924 - 784) beta = 180 / 140 beta =
1.2857

alpha = \[ Sum(X) \* Sum(Y\^2) - Sum(Y) \* Sum(XY) \] / \[ N \*
Sum(Y\^2) - (Sum(Y))\^2 \] alpha = \[ (42 \* 154) - (28 \* 226) \] / \[
(6 \* 154) - (28)\^2 \] alpha = (6468 - 6328) / (924 - 784) alpha = 140
/ 140 alpha = 1

Alternative Calculation for alpha: X_bar = Sum(X) / N = 42 / 6 = 7 Y_bar
= Sum(Y) / N = 28 / 6 = 4.6667

alpha = X_bar - beta \* Y_bar alpha = 7 - (1.2857 \* 4.6667) alpha = 7 -
5.9997 = 1.00002 \~= 1

Regression Line (X on Y): X = 1 + 1.2857Y

--- METHOD 2: MEAN DEVIATION METHOD --- With X_bar = 7 and Y_bar = 28 /
6 \~= 4.67: Let x = X - X_bar and y = Y - Y_bar

  X    Y   x = X - X_bar   y = Y - Y_bar   xy      y\^2
  ---- --- --------------- --------------- ------- -------
  3    2   -4              -2.67           10.67   7.13
  5    3   -2              -1.67           3.34    2.78
  6    4   -1              -0.67           0.67    0.44
  8    6   1               1.33            1.33    1.77
  9    5   2               0.33            0.67    0.11
  11   8   4               3.33            13.32   11.10

Totals: Sum(X) = 42 Sum(Y) = 28 N = 6 Sum(xy) = 30 Sum(y\^2) = 23.33

beta = Sum(xy) / Sum(y\^2) = 30 / 23.33 \~= 1.2857 (approx 1.28 - 1.29)

Using X - X_bar = beta \* (Y - Y_bar): X - 7 = 1.2857(Y - 4.6667) X - 7
= 1.2857Y - 5.99976 X = 1.2857Y - 5.99976 + 7 X = 1.2857Y + 1.0003 X =
1 + 1.2857Y (alpha = 1)

  -----------------------------------------------------------------------
  EXAMPLE 3: SIMPLE LINEAR REGRESSION USING MATRIX FORM (Y = X \* beta)
  -----------------------------------------------------------------------
  Question: Calculate the regression coefficient and obtain the line of
  regression from the data below.

  Data Table: X \| 2 \| 5 \| 6 \| 8 \| 11 Y \| 8 \| 6 \| 4 \| 3 \| 1

  Formula: Y = X \* beta beta = (X'X)\^(-1) \* X'Y = \[ beta_0 \] \[
  beta_1 \]

  Matrices: \[ 1 2 \] \[ 1 1 1 1 1 \] \[ 8 \] X = \[ 1 5 \] X' = \[ 2 5 6
  8 11 \] Y = \[ 6 \] \[ 1 6 \] \[ 4 \] \[ 1 8 \] \[ 3 \] \[ 1 11 \] \[ 1
  \]

  Step 1: Compute X'X X'X = \[ 1+1+1+1+1 2+5+6+8+11 \] = \[ 5 32 \] \[
  2+5+6+8+11 4+25+36+64+121 \] \[ 32 250 \]

  Step 2: Compute (X'X)\^(-1) det(X'X) = (5 \* 250) - (32 \* 32) = 1250 -
  1024 = 226

  (X'X)\^(-1) = (1 / 226) \* \[ 250 -32 \] \[ -32 5 \]

  Step 3: Compute X'Y X'Y = \[ 1 1 1 1 1 \] \[ 8 \] = \[ 8+6+4+3+1 \] =
  \[ 22 \] \[ 2 5 6 8 11 \] \[ 6 \] \[ 16+30+24+24+11 \] \[ 105 \] \[ 4
  \] \[ 3 \] \[ 1 \]

  Step 4: Compute beta \[ beta_0 \] = (1 / 226) \* \[ 250 -32 \] \[ 22 \]
  \[ beta_1 \] \[ -32 5 \] \[ 105 \]

  = (1 / 226) \* \[ (250 \* 22) + (-32 \* 105) \] \[ (-32 \* 22) + (5 \*
  105) \]

  = (1 / 226) \* \[ 2140 \] \[ -179 \]

  = \[ 2140 / 226 \] = \[ 9.4690 \] \[ -179 / 226 \] \[ -0.7920 \]

  Therefore: beta_0 = 9.4690 beta_1 = -0.7920

  Line of Regression: Y = beta_0 + beta_1 \* X Y = 9.4690 - 0.7920X
  -----------------------------------------------------------------------

## EXAMPLE 4: MULTIPLE REGRESSION COEFFICIENTS IN MATRIX FORM

Question: Find the coefficient of regression in matrix form from the
data below.

Data Table: Y \| 9 \| 10 \| 13 \| 14 \| 16 X_1 \| 1 \| 3 \| 4 \| 6 \| 7
X_2 \| 10 \| 14 \| 15 \| 18 \| 20

Formula: beta = (X'X)\^(-1) \* X'y = \[ beta_0 \] \[ beta_1 \] \[ beta_2
\]

Matrices: \[ 9 \] \[ 1 1 10 \] \[ 1 1 1 1 1 \] y = \[ 10 \] X = \[ 1 3
14 \] X' = \[ 1 3 4 6 7 \] \[ 13 \] \[ 1 4 15 \] \[ 10 14 15 18 20 \] \[
14 \] \[ 1 6 18 \] \[ 16 \] \[ 1 7 20 \]

Step 1: Compute X'X X'X = \[ 1+1+1+1+1 1+3+4+6+7 10+14+15+18+20 \] \[
1+3+4+6+7 1+9+16+36+49 10+42+60+108+140 \] \[ 10+14+15+18+20
10+42+60+105+140 100+196+225+324+400 \]

X'X = \[ 5 21 77 \] \[ 21 111 360 \] \[ 77 360 1245 \]

Step 2: Compute X'y X'y = \[ 1 1 1 1 1 \] \[ 9 \] = \[ 62 \] \[ 1 3 4 6
7 \] \[ 10 \] \[ 287 \] \[ 10 14 15 18 20 \] \[ 13 \] \[ 997 \] \[ 14 \]
\[ 16 \]

Step 3: Determinant of X'X det(X'X) = \| 5 21 77 \| \| 21 111 360 \| \|
77 360 1245 \|

det(X'X) = 5 \* \| 111 360 \| - 21 \* \| 21 360 \| + 77 \* \| 21 111 \|
\| 360 1245 \| \| 77 1245 \| \| 77 360 \|

det(X'X) = 5(8595) - 21(-1575) + 77(-987) det(X'X) = 42975 + 33075 -
75999 det(X'X) = 51

Step 4: Cofactor and Adjunct (Adjoint) of X'X Cofactor(X'X) = \[ +8595
-(-1575) +(-987) \] = \[ 8595 1575 -987 \] \[ -(-1575) +296 -(183) \] \[
1575 296 -183 \] \[ +(-987) -(183) +114 \] \[ -987 -183 114 \]

Adj(X'X) = \[Cofactor(X'X)\]' = \[ 8595 1575 -987 \] \[ 1575 296 -183 \]
\[ -987 -183 114 \]

(X'X)\^(-1) = (1 / 51) \* \[ 8595 1575 -987 \] \[ 1575 296 -183 \] \[
-987 -183 114 \]
================================================================================
---

# PART 6: IMPORTANT INTERVIEW QUESTIONS AND ANSWERS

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
