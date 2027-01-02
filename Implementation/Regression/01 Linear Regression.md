
# LINEAR REGRESSION — COMPLETE STUDY NOTES

**Beginner to Advanced | Theory | Mathematics | Derivations | Examples | Python | Machine Learning | Interview Preparation**

# PART 1: INTRODUCTION TO LINEAR REGRESSION

## 1. What is Regression?

Regression is a supervised machine learning technique used to predict a continuous numerical value based on one or more input features.

Examples:
- Predicting house prices.
- Predicting students' marks.
- Predicting salaries.
- Predicting temperature.
- Predicting sales.
- Predicting product demand.

### Example

Suppose we want to predict house prices based on house size.

| Size (sqft) | Price |
|---:|---:|
| 1000 | 200000 |
| 1500 | 300000 |
| 2000 | 400000 |

The model learns the relationship between house size and price.

If the house size is 2500 sqft, the model can predict its price.

## 2. What is Linear Regression?

Linear Regression is a supervised machine learning algorithm that predicts a continuous target value by learning a linear relationship between input features and the target variable.

### Simple Linear Regression Formula

y = b0 + b1x + ε

Where:

- y = Actual target value.
- b0 = Intercept or bias.
- b1 = Regression coefficient or slope.
- x = Input feature.
- ε = Error term.

### Prediction Formula

ŷ = b0 + b1x

Where:

- ŷ = Predicted target value.

The prediction formula does not include the error term because the model cannot know the unknown error for a new observation.

## 3. Types of Linear Regression

1. Simple Linear Regression.
2. Multiple Linear Regression.
3. Polynomial Regression.
4. Ridge Regression.
5. Lasso Regression.
6. Elastic Net Regression.

Note: Polynomial Regression is linear in its coefficients, even though it can represent a curved relationship.

# PART 2: SIMPLE LINEAR REGRESSION

## 4. What is Simple Linear Regression?

Simple Linear Regression uses only one independent variable to predict one dependent variable.

### Formula

ŷ = b0 + b1x

### Example

Suppose:

- x = House size.
- y = House price.

The model learns:

ŷ = 50000 + 200x

If house size = 1000 sqft:

ŷ = 50000 + 200(1000)

ŷ = 50000 + 200000

ŷ = 250000

Predicted house price = 250000.

## 5. Slope and Intercept

### 5.1 Slope (b1)

Slope indicates how much the predicted target changes when the input feature increases by one unit.

Example:

ŷ = 50000 + 200x

Here, b1 = 200.

This means that for every additional 1 sqft, the predicted house price increases by 200 units.

### 5.2 Intercept (b0)

The intercept is the predicted value of y when x = 0.

Example:

ŷ = 50000 + 200x

When x = 0:

ŷ = 50000.

Therefore, b0 = 50000.

Note: The intercept may not always have a meaningful real-world interpretation, especially when x = 0 is outside the observed data range.

## 6. Mathematical Formula for Simple Linear Regression

### 6.1 Slope Formula

b1 = Σ[(Xi - X̄)(Yi - Ȳ)] / Σ[(Xi - X̄)²]

### 6.2 Intercept Formula

b0 = Ȳ - b1X̄

Where:

- Xi = Individual X value.
- Yi = Individual Y value.
- X̄ = Mean of X.
- Ȳ = Mean of Y.
- b1 = Slope.
- b0 = Intercept.

## 7. Worked Example: Simple Linear Regression

### Question

Calculate the regression coefficient and obtain the regression line from the following data.

| X | 2 | 5 | 6 | 8 | 11 |
|---|---|---|---|---|---|
| Y | 8 | 6 | 4 | 3 | 1 |

### Step 1: Calculate Mean

X̄ = (2 + 5 + 6 + 8 + 11) / 5

X̄ = 32 / 5

X̄ = 6.4

Ȳ = (8 + 6 + 4 + 3 + 1) / 5

Ȳ = 22 / 5

Ȳ = 4.4

### Step 2: Calculate Deviations

| X | Y | X-X̄ | Y-Ȳ | (X-X̄)(Y-Ȳ) | (X-X̄)² |
|---:|---:|---:|---:|---:|---:|
| 2 | 8 | -4.4 | 3.6 | -15.84 | 19.36 |
| 5 | 6 | -1.4 | 1.6 | -2.24 | 1.96 |
| 6 | 4 | -0.4 | -0.4 | 0.16 | 0.16 |
| 8 | 3 | 1.6 | -1.4 | -2.24 | 2.56 |
| 11 | 1 | 4.6 | -3.4 | -15.64 | 21.16 |
| Total | | | | -35.80 | 45.20 |

### Step 3: Calculate Slope

b1 = -35.80 / 45.20

b1 = -0.7920

### Step 4: Calculate Intercept

b0 = Ȳ - b1X̄

b0 = 4.4 - (-0.7920 × 6.4)

b0 ≈ 9.4681

### Step 5: Regression Equation

ŷ = b0 + b1x

ŷ = 9.4681 - 0.7920x

### Step 6: Prediction

If X = 7:

ŷ = 9.4681 - 0.7920(7)

ŷ ≈ 3.9239

Final predicted value ≈ 3.9239.

# PART 3: LEAST SQUARES METHOD

## 8. What is the Least Squares Method?

The Least Squares Method is a mathematical technique used to find the best-fitting regression line by minimizing the sum of squared differences between actual and predicted values.

### 8.1 Actual Value

Actual value means the original target value in the dataset.

### 8.2 Predicted Value

Predicted value means the output calculated by the regression model.

ŷ = b0 + b1x

### 8.3 Residual

Residual is the difference between actual and predicted values.

e = y - ŷ

### 8.4 Squared Error

Squared Error = (y - ŷ)²

Squaring makes negative and positive errors non-negative and penalizes larger errors more strongly.

## 9. Sum of Squared Errors (SSE)

SSE is the sum of all squared residuals.

SSE = Σ(yi - ŷi)²

For Simple Linear Regression:

SSE = Σ(yi - b0 - b1xi)²

### Example

| Actual Y | Predicted Y | Residual | Squared Error |
|---:|---:|---:|---:|
| 10 | 8 | 2 | 4 |
| 20 | 18 | 2 | 4 |
| 30 | 33 | -3 | 9 |

SSE = 4 + 4 + 9

SSE = 17

The Least Squares Method finds coefficients that minimize SSE.

## 10. Cost Function

A cost function measures how much error a model makes.

For Linear Regression:

J(b0,b1) = Σ(yi - b0 - b1xi)²

Sometimes the cost is divided by the number of observations:

J(b0,b1) = (1 / 2m) × Σ(yi - b0 - b1xi)²

Where:

- m = Number of observations.
- 1/2 is included to simplify differentiation.

Both conventions have the same minimizing coefficients when the scaling factor is positive.

## 11. Mathematical Derivation Using Partial Derivatives

Given:

J = Σ(yi - b0 - b1xi)²

To minimize J, calculate partial derivatives and set them equal to zero.

### Step 1: Partial Derivative with Respect to b0

∂J/∂b0 = -2Σ(yi - b0 - b1xi)

Set equal to zero:

-2Σ(yi - b0 - b1xi) = 0

Σ(yi - b0 - b1xi) = 0

Σyi - mb0 - b1Σxi = 0

Therefore:

mb0 + b1Σxi = Σyi

### Step 2: Partial Derivative with Respect to b1

∂J/∂b1 = -2Σxi(yi - b0 - b1xi)

Set equal to zero:

Σxi(yi - b0 - b1xi) = 0

Σxiyi - b0Σxi - b1Σxi² = 0

Therefore:

b0Σxi + b1Σxi² = Σxiyi

### Step 3: Normal Equations

mb0 + b1Σxi = Σyi

b0Σxi + b1Σxi² = Σxiyi

Solving these two equations gives the least-squares intercept and slope.

# PART 4: MULTIPLE LINEAR REGRESSION

## 12. What is Multiple Linear Regression?

Multiple Linear Regression is a supervised machine learning algorithm used to predict a target value using two or more input features.

### Formula

y = b0 + b1x1 + b2x2 + ... + bnxn + ε

### Prediction Formula

ŷ = b0 + b1x1 + b2x2 + ... + bnxn

Where:

- y = Actual target.
- ŷ = Predicted target.
- b0 = Intercept.
- x1, x2, ..., xn = Input features.
- b1, b2, ..., bn = Regression coefficients.
- n = Number of features.
- ε = Error term.

### Example

Predict house price using:

- x1 = House age.
- x2 = House size.
- x3 = Number of bedrooms.
- y = House price.

Model:

ŷ = b0 + b1x1 + b2x2 + b3x3

## 13. Multiple Linear Regression Example

Suppose the learned model is:

ŷ = 100000 - 2000x1 + 150x2 + 20000x3

Where:

- x1 = House age.
- x2 = House size.
- x3 = Number of bedrooms.

Given:

- House age = 10.
- House size = 1200.
- Bedrooms = 3.

ŷ = 100000 - 2000(10) + 150(1200) + 20000(3)

ŷ = 100000 - 20000 + 180000 + 60000

ŷ = 320000

Predicted house price = 320000.

## 14. Interpretation of Multiple Regression Coefficients

A coefficient represents the expected change in the predicted target for a one-unit increase in that feature, while keeping other features constant.

Example:

ŷ = 100000 - 2000x1 + 150x2 + 20000x3

- b1 = -2000: One additional year of house age is associated with a 2000-unit decrease in predicted price, holding other features constant.
- b2 = 150: One additional sqft is associated with a 150-unit increase in predicted price, holding other features constant.
- b3 = 20000: One additional bedroom is associated with a 20000-unit increase in predicted price, holding other features constant.

These are model-based associations, not automatically causal effects.

# PART 5: MATRIX FORM OF LINEAR REGRESSION

## 15. What is Matrix Form?

Matrix form represents multiple linear regression using matrices and vectors.

### Model Equation

Y = Xβ + ε

### Prediction Equation

Ŷ = Xβ

Where:

- Y = Target vector.
- X = Design matrix.
- β = Coefficient vector.
- ε = Error vector.
- Ŷ = Predicted target vector.

## 16. Design Matrix

The first column of the design matrix contains 1s to represent the intercept.

Example:

Suppose:

X1 = [2, 5, 6, 8, 11]ᵀ

Y = [8, 6, 4, 3, 1]ᵀ

The design matrix is:

X =

[1  2]
[1  5]
[1  6]
[1  8]
[1 11]

The coefficient vector is:

β = [b0, b1]ᵀ

The target vector is:

Y = [8, 6, 4, 3, 1]ᵀ

## 17. Normal Equation

The Ordinary Least Squares coefficient solution in matrix form is:

β = (XᵀX)⁻¹XᵀY

Where:

- Xᵀ = Transpose of X.
- XᵀX = Matrix multiplication of X transpose and X.
- (XᵀX)⁻¹ = Inverse of XᵀX.
- XᵀY = Matrix multiplication of X transpose and Y.

This formula requires XᵀX to be invertible.

If it is not invertible, use the Moore-Penrose pseudoinverse or a numerical least-squares solver.

## 18. Matrix Form Worked Example

Given:

X =

[1  2]
[1  5]
[1  6]
[1  8]
[1 11]

Y =

[8]
[6]
[4]
[3]
[1]

### Step 1: Calculate Xᵀ

Xᵀ =

[1  1  1  1  1]
[2  5  6  8 11]

### Step 2: Calculate XᵀX

XᵀX =

[5   32]
[32 250]

### Step 3: Calculate XᵀY

XᵀY =

[22]
[107]

### Step 4: Calculate Coefficients

β = (XᵀX)⁻¹XᵀY

The resulting coefficients are approximately:

b0 = 9.4681

b1 = -0.7920

### Step 5: Regression Equation

ŷ = 9.4681 - 0.7920x

## 19. Vector Form of Multiple Linear Regression

For multiple features:

Y = Xβ + ε

Example with two features:

Y =

[y1]
[y2]
[y3]

X =

[1  x11  x12]
[1  x21  x22]
[1  x31  x32]

β =

[b0]
[b1]
[b2]

Prediction:

Ŷ = Xβ

The first column of X contains 1 because it represents the intercept.

# PART 6: GRADIENT DESCENT

## 20. What is Gradient Descent?

Gradient Descent is an optimization algorithm used to minimize a cost function by repeatedly updating model parameters in the direction that reduces the cost.

It can be used to train Linear Regression models.

### Formula

New parameter = Old parameter - Learning Rate × Gradient

For the slope:

b1(new) = b1(old) - α × ∂J/∂b1

For the intercept:

b0(new) = b0(old) - α × ∂J/∂b0

Where:

- α = Learning rate.
- ∂J/∂b0 = Gradient with respect to intercept.
- ∂J/∂b1 = Gradient with respect to slope.

## 21. Gradient Descent Example

Suppose:

b1 = 2

Gradient = 4

Learning rate = 0.1

New b1 = 2 - (0.1 × 4)

New b1 = 1.6

The coefficient changes from 2 to 1.6 to reduce the cost.

## 22. Types of Gradient Descent

### 22.1 Batch Gradient Descent

Uses the entire training dataset to calculate the gradient for each update.

Advantages:
- Stable gradient estimate.
- Uses all training observations.

Disadvantages:
- Expensive for large datasets.
- Each update can be slow.

### 22.2 Stochastic Gradient Descent (SGD)

Uses one randomly selected training observation for each update.

Advantages:
- Fast individual updates.
- Can work with large datasets.

Disadvantages:
- Noisy updates.
- Cost may fluctuate.

### 22.3 Mini-Batch Gradient Descent

Uses a small group of observations for each update.

Advantages:
- More efficient than full batch for large datasets.
- Less noisy than SGD.
- Suitable for many machine learning workflows.

## 23. Learning Rate

Learning rate controls the size of each parameter update.

### Small Learning Rate

- Small updates.
- More iterations may be required.
- Training can be slow.

### Large Learning Rate

- Large updates.
- May overshoot the minimum.
- May fail to converge.

### Example

If the learning rate is 0.001, updates are relatively small.

If the learning rate is 10, updates may be too large for the problem.

## 24. Convergence of Gradient Descent

Convergence means the algorithm approaches a point where the cost stops decreasing meaningfully.

For a convex Linear Regression cost function, gradient descent with an appropriate learning rate can converge to a global minimum.

### Signs of Convergence

1. Cost decreases over iterations.
2. Parameter changes become small.
3. Gradient magnitude becomes small.
4. Cost improvement becomes negligible.

### Example

| Iteration | Cost |
|---:|---:|
| 1 | 100 |
| 2 | 70 |
| 3 | 45 |
| 4 | 30 |
| 5 | 25 |
| 6 | 24.9 |

The cost is becoming stable, suggesting convergence.

## 25. Normal Equation vs Gradient Descent

| Normal Equation | Gradient Descent |
|---|---|
| Analytical least-squares solution | Iterative optimization |
| No learning rate required | Requires learning rate |
| Can be expensive for many features | Can scale well with suitable implementation |
| No training iterations | Requires repeated updates |
| Uses matrix operations | Uses gradients |

# PART 7: STATISTICAL CONCEPTS

## 26. Covariance

Covariance measures how two variables change together.

Formula:

Cov(X,Y) = Σ[(Xi-X̄)(Yi-Ȳ)] / (n-1)

For a sample, the denominator is n-1.

Interpretation:

- Positive covariance: Variables tend to increase together.
- Negative covariance: One tends to increase when the other decreases.
- Near-zero covariance: No strong linear co-movement.

Example:

If house size increases and house price generally increases, covariance is likely positive.

## 27. Correlation

Correlation measures the strength and direction of a relationship between two variables.

Correlation ranges from -1 to +1.

- +1 = Perfect positive linear correlation.
- 0 = No linear correlation.
- -1 = Perfect negative linear correlation.

Example:

If house size increases and house price increases, correlation may be positive.

Correlation does not prove causation.

## 28. Pearson Correlation Coefficient

Pearson correlation measures the strength of a linear relationship.

Formula:

r = Cov(X,Y) / (SD(X) × SD(Y))

Interpretation:

- r = +0.90: Strong positive linear relationship.
- r = -0.85: Strong negative linear relationship.
- r = 0.05: Very weak linear relationship.

## 29. Variance and Standard Deviation

### Variance

Variance measures how far values are spread from their mean.

Population variance:

σ² = Σ(Xi - μ)² / n

Sample variance:

s² = Σ(Xi - X̄)² / (n-1)

### Standard Deviation

Standard deviation is the square root of variance.

SD = √Variance

Example:

Data = [2, 4, 6]

Mean = 4.

Population variance = [(2-4)² + (4-4)² + (6-4)²] / 3

Variance = 8/3 ≈ 2.67.

SD ≈ 1.63.

## 30. Statistical Significance

Statistical significance indicates whether observed evidence is sufficiently inconsistent with a specified null hypothesis under a chosen significance level.

Common significance level:

α = 0.05

If p-value is less than 0.05, the result is conventionally called statistically significant.

Statistical significance does not necessarily mean practical importance.

## 31. Hypothesis Testing

Hypothesis testing is a statistical method used to evaluate a claim about a population or model parameter.

It involves:

1. Defining hypotheses.
2. Choosing a significance level.
3. Calculating a test statistic.
4. Calculating a p-value.
5. Making a decision.

## 32. Null and Alternative Hypotheses

### Null Hypothesis (H0)

The null hypothesis usually states that an effect or relationship is zero.

Example:

H0: b1 = 0

This means the feature has no linear association with the target after accounting for the other included predictors.

### Alternative Hypothesis (H1)

H1: b1 ≠ 0

This means the coefficient is different from zero.

## 33. T-Test for Regression Coefficients

A t-test evaluates whether an individual regression coefficient is significantly different from a hypothesized value, commonly zero.

Formula:

t = (Estimated coefficient - Hypothesized coefficient) / Standard Error

For testing b1 = 0:

t = b1 / SE(b1)

A large absolute t-statistic provides stronger evidence against the null hypothesis, subject to the model assumptions.

## 34. F-Test for Overall Regression Model

The F-test evaluates whether the regression model with predictors provides more explanatory power than an intercept-only model.

Typical hypotheses:

H0: All slope coefficients are zero.

H1: At least one slope coefficient is nonzero.

For standard OLS with an intercept:

F = (SSR / p) / (SSE / (n-p-1))

Where:

- SSR = Regression sum of squares.
- SSE = Error sum of squares.
- p = Number of predictors.
- n = Number of observations.

## 35. P-Value

A p-value is the probability, assuming the null hypothesis is true, of obtaining a test statistic at least as extreme as the observed one.

Example:

p-value = 0.02

At a 0.05 significance level, the result is statistically significant.

A p-value is not the probability that the null hypothesis is true.

## 36. Standard Error of Regression Coefficients

Standard error measures the estimated uncertainty of a coefficient estimate.

A smaller standard error generally indicates a more precise estimate.

In OLS:

Var(β̂) = σ²(XᵀX)⁻¹

Estimated coefficient covariance:

Estimated Var(β̂) = MSE × (XᵀX)⁻¹

The square root of each diagonal element gives the coefficient standard error.

## 37. Confidence Interval

A confidence interval gives a range of plausible values for a population parameter under the statistical model.

For a regression coefficient:

Estimate ± Critical t-value × Standard Error

Example:

Estimated coefficient = 10

Standard error = 2

Suppose the critical t-value is approximately 2.

Confidence interval:

10 ± (2 × 2)

Lower bound = 6

Upper bound = 14

The interval is approximately [6, 14].

## 38. Prediction Interval

A prediction interval gives a range for a future individual observation.

It is usually wider than a confidence interval for the mean response because it includes both uncertainty in the estimated mean and individual observation noise.

Example:

Predicted house price = 300000.

A prediction interval might be [270000, 330000].

This means a future individual house price is expected to fall within that range at the stated confidence level, under the model assumptions.

## 39. Degrees of Freedom

Degrees of freedom represent the amount of independent information available for estimating variability.

For OLS with an intercept and p predictors:

Residual degrees of freedom = n - p - 1

Example:

n = 100

p = 3

Residual degrees of freedom = 100 - 3 - 1 = 96.

# PART 8: OLS THEORY AND ASSUMPTIONS

## 40. Ordinary Least Squares (OLS)

Ordinary Least Squares is a method for estimating regression coefficients by minimizing the sum of squared residuals.

Objective:

Minimize SSE = Σ(yi - ŷi)²

## 41. OLS Assumptions

### 41.1 Linearity in Parameters

The expected target should be a linear function of the model coefficients.

Example:

y = b0 + b1x1 + b2x2 + ε

Polynomial terms can also be included:

y = b0 + b1x + b2x² + ε

This remains linear in the coefficients.

### 41.2 Random Sampling or Appropriate Sampling

Observations should be collected in a way that supports the intended population inference.

### 41.3 No Perfect Multicollinearity

No predictor should be an exact linear combination of other predictors.

Example:

If:

X3 = X1 + X2

Then perfect multicollinearity exists when all three are included.

### 41.4 Zero Conditional Mean

The expected error should be zero conditional on the included predictors.

E(ε | X) = 0

This is important for unbiased coefficient estimation.

### 41.5 Homoscedasticity

The error variance should be constant across predictor values.

Var(ε | X) = Constant

If error variance changes, heteroscedasticity exists.

### 41.6 No Correlation Between Errors

For observations where independence is required, errors should not be correlated across observations.

This is particularly important in time-series data.

### 41.7 Normality of Errors

Normality is not required for OLS coefficients to be calculated or for the Gauss-Markov theorem.

It is useful for exact small-sample t-tests and F-tests under the classical assumptions.

## 42. Gauss-Markov Theorem

The Gauss-Markov theorem states that under the classical linear model assumptions, the Ordinary Least Squares estimator is BLUE.

## 43. BLUE

BLUE means:

- B = Best.
- L = Linear.
- U = Unbiased.
- E = Estimator.

Best means minimum variance among linear unbiased estimators under the Gauss-Markov assumptions.

## 44. Bias of Coefficients

Bias measures the expected difference between an estimator and the true parameter.

Bias(β̂) = E(β̂) - β

If:

E(β̂) = β

Then the estimator is unbiased.

Bias may occur due to omitted variables, measurement errors in predictors, selection problems, or violations of model assumptions.

## 45. Variance of Coefficients

Variance measures how much a coefficient estimate would vary across repeated samples.

Under standard OLS assumptions:

Var(β̂) = σ²(XᵀX)⁻¹

High multicollinearity can increase coefficient variance.

## 46. Residual Standard Error

Residual Standard Error measures the typical size of residuals in the target's units.

RSE = √[SSE / (n-p-1)]

Example:

SSE = 900

Residual degrees of freedom = 100

RSE = √(900/100)

RSE = 3

Typical residual size is approximately 3 target units.

# PART 9: REGRESSION SUMS OF SQUARES AND ANOVA

## 47. Total Sum of Squares (SST)

SST measures the total variation of actual target values around their mean.

SST = Σ(yi - ȳ)²

## 48. Regression Sum of Squares (SSR)

SSR measures the variation explained by the regression model.

SSR = Σ(ŷi - ȳ)²

## 49. Error Sum of Squares (SSE)

SSE measures the unexplained variation.

SSE = Σ(yi - ŷi)²

For OLS with an intercept:

SST = SSR + SSE

## 50. ANOVA in Regression

ANOVA separates total variation into explained and unexplained variation.

| Source | Sum of Squares | Degrees of Freedom |
|---|---|---|
| Regression | SSR | p |
| Error | SSE | n-p-1 |
| Total | SST | n-1 |

Mean Square Regression:

MSR = SSR / p

Mean Square Error:

MSE = SSE / (n-p-1)

F-statistic:

F = MSR / MSE

# PART 10: REGRESSION DIAGNOSTICS

## 51. What is Regression Diagnostics?

Regression diagnostics are techniques used to examine whether a regression model is appropriate and whether unusual observations or assumption violations exist.

## 52. Residual Analysis

Residual analysis examines the differences between actual and predicted values.

Residual = Actual - Predicted

A good model should generally have residuals without a systematic pattern.

## 53. Residual Plot

A residual plot displays residuals against predicted values or a predictor.

A desirable plot shows random scatter around zero.

Patterns may indicate:
- Nonlinearity.
- Heteroscedasticity.
- Missing variables.
- Model misspecification.

## 54. Q-Q Plot

A Quantile-Quantile plot compares residual quantiles with theoretical normal quantiles.

If points approximately follow a straight line, residual normality may be reasonable.

Strong deviations can indicate skewness, heavy tails, or unusual observations.

## 55. Leverage

Leverage measures how unusual an observation's predictor values are compared with the rest of the dataset.

High leverage observations have unusual X values.

High leverage does not automatically mean an observation is influential.

## 56. Cook's Distance

Cook's Distance measures how much the fitted regression model changes when an observation is removed.

A large Cook's Distance suggests that an observation may strongly influence the model.

Investigate influential observations rather than automatically deleting them.

## 57. Influential Observations

An influential observation is a data point whose removal substantially changes model estimates or predictions.

An observation may be influential because of:
- High leverage.
- Large residual.
- Both high leverage and large residual.

## 58. Outlier Detection

An outlier is an observation that differs substantially from the general pattern.

Methods include:

1. Residual analysis.
2. Standardized residuals.
3. Studentized residuals.
4. Box plots.
5. Interquartile Range (IQR).
6. Cook's Distance.

Outliers should be checked for data errors and domain relevance before removal.

# PART 11: DATA PREPROCESSING AND FEATURE ENGINEERING

## 59. Missing Value Handling

Missing values are empty or unavailable observations.

Methods:

1. Remove rows when justified.
2. Remove columns when mostly missing and not useful.
3. Mean imputation.
4. Median imputation.
5. Mode imputation.
6. Model-based imputation.

Example:

Age = [20, 25, NaN, 35]

Mean of available values = 26.67.

Replace missing age with approximately 26.67.

Fit imputation only on training data to avoid data leakage.

## 60. Outlier Handling

Methods include:

- Investigating data collection errors.
- Capping extreme values.
- Transforming skewed variables.
- Robust regression.
- Removing invalid observations when justified.

Example:

Income = [20000, 25000, 30000, 1000000]

The value 1000000 should be investigated before deciding what to do.

## 61. Categorical Encoding

Machine learning algorithms generally require numerical inputs.

Categorical encoding converts categories into numerical representations.

Example:

Color = [Red, Blue, Green]

One-hot encoding can convert these categories into separate binary columns.

## 62. One-Hot Encoding

One-Hot Encoding creates a separate binary feature for each category.

Example:

Color:

| Color | Red | Blue | Green |
|---|---:|---:|---:|
| Red | 1 | 0 | 0 |
| Blue | 0 | 1 | 0 |
| Green | 0 | 0 | 1 |

## 63. Label Encoding

Label Encoding assigns a numerical label to each category.

Example:

| Category | Encoded |
|---|---:|
| Red | 0 |
| Blue | 1 |
| Green | 2 |

For nominal categories, these numbers can incorrectly suggest an order. One-hot encoding is often more suitable for nominal features.

## 64. Dummy Variable Trap

The dummy variable trap occurs when all one-hot encoded categories are included alongside an intercept, creating perfect multicollinearity.

Example:

For three categories, use two dummy variables if an intercept is included.

One category becomes the reference category.

## 65. Feature Selection

Feature selection chooses a subset of useful input features.

Benefits:

- Reduces unnecessary complexity.
- Can reduce overfitting.
- Improves interpretability.
- May reduce training time.

Methods:

1. Correlation-based selection.
2. Statistical tests.
3. Recursive Feature Elimination.
4. Lasso.
5. Tree-based importance.

## 66. Feature Extraction

Feature extraction creates new representations from existing data.

Example:

From date of birth, extract:

- Age.
- Birth month.
- Birth year.

## 67. Polynomial Features

Polynomial features add powers of existing features.

Example:

Original:

y = b0 + b1x

Polynomial:

y = b0 + b1x + b2x² + b3x³

This can model curved relationships.

## 68. Interaction Features

An interaction feature represents the combined effect of two or more predictors.

Example:

y = b0 + b1x1 + b2x2 + b3(x1 × x2)

The interaction coefficient describes how the relationship between one feature and the target changes depending on another feature.

## 69. Log Transformation

A log transformation can reduce right skewness and make some nonlinear relationships more linear.

Example:

X_new = log(X)

Use only for valid positive values, unless a suitable alternative transformation is chosen.

## 70. Box-Cox Transformation

Box-Cox is a family of power transformations used for strictly positive data.

It can help reduce skewness and stabilize variance.

The transformation parameter is usually estimated from data.

## 71. Yeo-Johnson Transformation

Yeo-Johnson is a power transformation that can handle zero and negative values.

It can be used when Box-Cox's positive-value requirement is unsuitable.

## 72. Feature Selection Using Statistical Tests

Statistical tests can help identify features associated with the target.

Examples:

- Correlation tests.
- F-tests.
- Mutual information.
- Chi-square tests for suitable categorical settings.

Feature selection must be performed using training data only, ideally inside cross-validation.

# PART 12: REGULARIZATION

## 73. What is Regularization?

Regularization adds a penalty to the model's objective function to discourage overly large coefficients.

It can help reduce overfitting.

## 74. Ridge Regression (L2 Regularization)

Ridge Regression adds the squared magnitude of coefficients as a penalty.

Objective:

J = SSE + λΣ(bj²)

Where:

- λ = Regularization strength.
- bj = Regression coefficients.

The intercept is normally not penalized.

### Example

Suppose:

Original coefficients = [10, 20, 30]

After Ridge regularization:

Coefficients may become [8, 15, 22].

Ridge generally shrinks coefficients toward zero but does not usually make them exactly zero.

## 75. Lasso Regression (L1 Regularization)

Lasso adds the absolute values of coefficients as a penalty.

Objective:

J = SSE + λΣ|bj|

Lasso can shrink some coefficients exactly to zero.

This makes it useful for feature selection.

### Example

Original coefficients:

[10, 20, 30]

After Lasso:

[8, 0, 22]

The second feature's coefficient becomes zero.

## 76. Elastic Net Regression

Elastic Net combines L1 and L2 regularization.

Objective:

J = SSE + λ1Σ|bj| + λ2Σ(bj²)

It combines properties of Ridge and Lasso.

Useful when:
- Many features exist.
- Features are correlated.
- Feature selection is desirable.

## 77. L1 and L2 Regularization Derivation

Ordinary Least Squares objective:

J(β) = ||Y-Xβ||²

Ridge objective:

J(β) = ||Y-Xβ||² + λ||β||²

Lasso objective:

J(β) = ||Y-Xβ||² + λ||β||1

The L2 penalty is differentiable everywhere.

The L1 penalty is not differentiable at zero, so specialized optimization methods are used.

## 78. Coordinate Descent

Coordinate Descent optimizes one coefficient at a time while holding other coefficients fixed.

It is commonly used to optimize Lasso and Elastic Net.

Basic steps:

1. Initialize coefficients.
2. Select one coefficient.
3. Optimize that coefficient.
4. Move to the next coefficient.
5. Repeat until convergence.

# PART 13: ADVANCED REGRESSION MODELS

## 79. Polynomial Regression

Polynomial Regression models nonlinear relationships using polynomial features.

Example:

y = b0 + b1x + b2x²

Although the curve can be nonlinear in x, the model is linear in its coefficients.

## 80. Support Vector Regression (SVR)

SVR uses Support Vector Machine principles for regression.

It attempts to fit predictions within an acceptable error margin called epsilon.

Useful when:
- Relationships are nonlinear.
- Kernel methods are suitable.
- The dataset is not extremely large.

Feature scaling is generally important for SVR.

## 81. Decision Tree Regression

Decision Tree Regression divides the feature space into regions and predicts a value in each region.

Example:

If house size is below 1000 sqft, predict 200000.

Otherwise, predict 350000.

Trees can capture nonlinear relationships and interactions.

## 82. Random Forest Regression

Random Forest Regression combines predictions from multiple decision trees.

For regression, predictions are generally averaged.

Advantages:

- Captures nonlinear patterns.
- Handles feature interactions.
- Often performs well without extensive feature scaling.

## 83. K-Nearest Neighbors Regression

KNN Regression predicts a target using nearby training observations.

Example:

If k = 3, the prediction may be the average target value of the three nearest observations.

Distance-based methods are sensitive to feature scales.

## 84. Gradient Boosting Regression

Gradient Boosting builds models sequentially.

Each new model attempts to improve the errors made by the previous ensemble.

It can produce strong predictive performance but requires careful tuning.

## 85. XGBoost Regression

XGBoost is an optimized gradient boosting implementation.

It uses regularization and efficient tree-building techniques.

It is commonly used for structured tabular datasets.

## 86. LightGBM Regression

LightGBM is a gradient boosting framework designed for efficient training.

It can handle large datasets and many features efficiently.

## 87. CatBoost Regression

CatBoost is a gradient boosting library with specialized handling for categorical features.

It can reduce the amount of manual categorical preprocessing required.

## 88. Neural Network Regression

Neural Network Regression uses layers of connected units to learn complex relationships.

Example:

Input layer → Hidden layers → Output layer

It can model nonlinear relationships but may require more data and tuning.

## 89. Gaussian Process Regression

Gaussian Process Regression is a probabilistic regression method.

It can provide both predictions and uncertainty estimates.

It is useful for smaller datasets where uncertainty estimation is important.

# PART 14: MODEL VALIDATION AND SELECTION

## 90. Holdout Validation

Holdout validation divides data into training and testing sets.

Example:

80% training data.

20% testing data.

The model is trained on the training set and evaluated on unseen test data.

## 91. K-Fold Cross-Validation

K-Fold divides the dataset into K approximately equal folds.

Example:

K = 5.

The model trains on four folds and validates on the remaining fold.

This process repeats five times.

The final score is generally the average of the five validation scores.

## 92. Stratified K-Fold

Stratified K-Fold maintains class proportions across folds.

It is primarily designed for classification.

For regression, continuous targets can sometimes be divided into bins to approximate stratification, but this must be justified and implemented carefully.

## 93. Leave-One-Out Cross-Validation (LOOCV)

LOOCV uses one observation for validation and all remaining observations for training.

For n observations, it performs n training runs.

It can be computationally expensive.

## 94. Repeated K-Fold

Repeated K-Fold performs K-Fold cross-validation multiple times with different random splits.

It provides a more stable estimate of model performance in some settings.

## 95. Time Series Cross-Validation

Time Series Cross-Validation preserves chronological order.

Training uses earlier observations and validation uses later observations.

It prevents future information from leaking into past predictions.

## 96. Nested Cross-Validation

Nested Cross-Validation uses two loops.

Outer loop:
- Estimates generalization performance.

Inner loop:
- Tunes hyperparameters.

It helps reduce optimistic performance estimates caused by tuning and evaluating on the same folds.

## 97. Learning Curves

Learning curves show training and validation performance as the amount of training data increases.

They help diagnose:

- High bias.
- High variance.
- Whether more data may help.

## 98. Validation Curves

Validation curves show model performance as a hyperparameter changes.

Example:

Evaluate Ridge regression for different alpha values.

## 99. Model Selection Using Cross-Validation

Cross-validation helps compare models using consistent training and validation splits.

Example:

Compare:

- Linear Regression.
- Ridge.
- Lasso.
- Random Forest.

Choose a model based on suitable validation metrics and practical requirements.

## 100. Residual Analysis for Model Selection

Residual analysis can help identify whether a model has systematic errors.

A model with strong residual patterns may be missing nonlinear relationships or important features.

Do not select a model based only on one metric.

# PART 15: REGRESSION EVALUATION METRICS

## 101. Mean Absolute Error (MAE)

MAE measures the average absolute prediction error.

MAE = Σ|yi - ŷi| / n

Example:

Actual = [10, 20, 30]

Predicted = [12, 18, 33]

Absolute errors = [2, 2, 3]

MAE = 7/3 ≈ 2.33.

## 102. Mean Squared Error (MSE)

MSE measures the average squared prediction error.

MSE = Σ(yi - ŷi)² / n

It penalizes larger errors more strongly than MAE.

## 103. Root Mean Squared Error (RMSE)

RMSE is the square root of MSE.

RMSE = √MSE

It is expressed in the same unit as the target.

## 104. R-Squared (R²)

R² measures the proportion of variation in the target explained by the fitted model relative to an intercept-only baseline.

R² = 1 - (SSE/SST)

Example:

R² = 0.85

The model explains 85% of the observed target variation in the evaluated dataset relative to the mean baseline.

R² does not prove causality or guarantee good out-of-sample performance.

## 105. Adjusted R-Squared

Adjusted R² accounts for the number of predictors.

Adjusted R² = 1 - [(1-R²)(n-1)/(n-p-1)]

Where:

- n = Number of observations.
- p = Number of predictors.

It can decrease when an unhelpful predictor is added.

## 106. Median Absolute Error

Median Absolute Error is the median of absolute prediction errors.

It is less sensitive to extreme errors than MAE.

## 107. Maximum Error

Maximum Error is the largest absolute prediction error.

Maximum Error = max(|yi - ŷi|)

It shows the worst observed prediction error.

## 108. Mean Absolute Percentage Error (MAPE)

MAPE expresses average absolute error as a percentage of actual values.

MAPE = (100/n) × Σ|((yi - ŷi)/yi)|

MAPE is problematic when actual values are zero or close to zero.

## 109. Mean Squared Logarithmic Error (MSLE)

MSLE measures squared differences between log-transformed actual and predicted values.

MSLE = (1/n) × Σ[log(1+yi) - log(1+ŷi)]²

It requires non-negative actual and predicted values.

## 110. Root Mean Squared Logarithmic Error (RMSLE)

RMSLE = √MSLE

It is useful when relative differences between positive values matter.

## 111. Explained Variance Score

Explained Variance measures how much of the variation in the target is explained by predictions, without penalizing systematic prediction bias in exactly the same way as R².

A value closer to 1 is generally better.

## 112. Mean Absolute Scaled Error (MASE)

MASE scales forecast errors by the average absolute error of a simple baseline forecast.

It is especially useful in time-series forecasting.

A MASE below 1 indicates better average scaled performance than the chosen naive baseline.

# PART 16: ADVANCED STATISTICAL REGRESSION

## 113. Logistic Regression

Logistic Regression is mainly a classification algorithm, despite its name.

It predicts probabilities using a logistic function.

Formula:

P(Y=1) = 1 / (1 + e^(-z))

Where:

z = b0 + b1x1 + ... + bnxn

Difference:

- Linear Regression predicts continuous values.
- Logistic Regression predicts class probabilities.

## 114. Generalized Linear Models (GLM)

GLMs extend linear regression to different types of target distributions.

A GLM includes:

1. Random component.
2. Systematic component.
3. Link function.

Examples:

- Gaussian regression.
- Poisson regression.
- Binomial regression.

## 115. Probit Regression

Probit Regression is a classification model that uses the standard normal cumulative distribution function to model probabilities.

It is similar in purpose to Logistic Regression but uses a different link function.

## 116. Ordinal Regression

Ordinal Regression models ordered categories.

Example:

Customer satisfaction:

- Low.
- Medium.
- High.

The categories have an order, but the distances between them are not necessarily equal.

## 117. Robust Regression

Robust Regression reduces the influence of outliers compared with ordinary least squares.

Examples:

- Huber Regression.
- RANSAC Regression.
- Theil-Sen Regression.

## 118. Quantile Regression

Quantile Regression predicts a chosen conditional quantile rather than only the conditional mean.

Example:

Predict the median house price instead of the average house price.

Useful when the distribution of the target is skewed or different quantiles matter.

## 119. Bayesian Linear Regression

Bayesian Linear Regression treats coefficients as random variables with prior distributions.

It combines prior information with observed data to produce posterior distributions.

It can provide uncertainty estimates for coefficients and predictions.

## 120. Weighted Least Squares (WLS)

Weighted Least Squares assigns different weights to observations.

Objective:

Minimize Σwi(yi - ŷi)²

Observations with larger weights have more influence on the fitted model.

It is useful when observation error variances differ and suitable weights can be estimated.

## 121. Generalized Least Squares (GLS)

Generalized Least Squares handles error structures where errors may have unequal variances or correlations.

It uses the covariance structure of errors in estimation.

## 122. Non-Negative Least Squares (NNLS)

NNLS estimates coefficients subject to the constraint that coefficients must be non-negative.

Constraint:

bj ≥ 0

Useful when negative coefficients are not physically meaningful or are disallowed by the problem.

## 123. Partial Least Squares (PLS) Regression

PLS creates components using both predictor and target information.

It is useful when predictors are highly correlated or there are many features.

## 124. Principal Component Regression (PCR)

PCR first applies Principal Component Analysis to predictors and then performs regression using selected components.

It can reduce multicollinearity and dimensionality.

Unlike PLS, PCA does not use the target when constructing components.

# PART 17: PRACTICAL MACHINE LEARNING WORKFLOW

## 125. End-to-End Regression Project

A typical regression project follows these steps:

1. Define the problem.
2. Collect the dataset.
3. Explore the data.
4. Clean missing values.
5. Investigate outliers.
6. Encode categorical features.
7. Split training and testing data.
8. Build a preprocessing pipeline.
9. Train the model.
10. Evaluate the model.
11. Tune hyperparameters.
12. Select the final model.
13. Save the model.
14. Deploy the model.
15. Monitor performance.

## 126. Train-Test Split

Train-Test Split divides data into training and testing subsets.

Example:

80% training data.

20% testing data.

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

## 127. Linear Regression Using Scikit-Learn

```python
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error, r2_score

X = np.array([
    [1000],
    [1500],
    [2000],
    [2500],
    [3000]
])

y = np.array([
    200000,
    300000,
    400000,
    500000,
    600000
])

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = LinearRegression()

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Intercept:", model.intercept_)
print("Coefficient:", model.coef_)

print("MAE:", mean_absolute_error(y_test, y_pred))

print("MSE:", mean_squared_error(y_test, y_pred))

print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))

print("R2:", r2_score(y_test, y_pred))
```

## 128. Multiple Linear Regression Using Scikit-Learn

```python
import numpy as np
from sklearn.linear_model import LinearRegression

X = np.array([
    [5, 1000],
    [10, 1200],
    [15, 1500],
    [20, 1800],
    [25, 2000]
])

y = np.array([
    300000,
    350000,
    400000,
    450000,
    500000
])

model = LinearRegression()

model.fit(X, y)

print("Intercept:", model.intercept_)
print("Coefficients:", model.coef_)

new_house = np.array([[10, 1400]])

prediction = model.predict(new_house)

print("Predicted Price:", prediction[0])
```

## 129. Save Model Using Pickle

Pickle can serialize Python objects.

```python
import pickle

with open("linear_model.pkl", "wb") as file:
    pickle.dump(model, file)
```

Load the model:

```python
with open("linear_model.pkl", "rb") as file:
    loaded_model = pickle.load(file)
```

Only load trusted pickle files because untrusted pickle files can execute malicious code.

## 130. Save Model Using Joblib

Joblib is commonly used for saving scikit-learn models.

```python
import joblib

joblib.dump(model, "linear_model.joblib")
```

Load model:

```python
loaded_model = joblib.load("linear_model.joblib")
```

Only load trusted model files.

## 131. Predict Unseen Data

After training, the model can predict new observations.

```python
new_data = [[2200]]

prediction = model.predict(new_data)

print("Prediction:", prediction[0])
```

The new data must have the same features, order, and preprocessing as the training data.

## 132. Production Pipeline

A production pipeline combines preprocessing and model training into one workflow.

Example:

```python
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("model", Ridge(alpha=1.0))
])

pipeline.fit(X_train, y_train)

predictions = pipeline.predict(X_test)
```

Fit preprocessing only on training data. A pipeline helps prevent data leakage during cross-validation.

## 133. Model Deployment

Model deployment means making a trained model available for real-world predictions.

Common deployment methods:

- REST API.
- Flask.
- FastAPI.
- Django.
- Cloud services.
- Batch prediction systems.

## 134. Model Monitoring

Model monitoring checks whether a deployed model continues to work correctly.

Monitor:

- Prediction errors.
- Data quality.
- Input distributions.
- Prediction distributions.
- Latency.
- Failure rates.

## 135. Data Drift

Data drift occurs when the distribution of input features changes over time.

Example:

A house-price model was trained using older housing data, but current house sizes and locations have changed.

## 136. Concept Drift

Concept drift occurs when the relationship between input features and the target changes over time.

Example:

The relationship between house size and house price changes because of major market conditions.

Data drift and concept drift are different.

## 137. SHAP

SHAP is a method for explaining model predictions using Shapley-value ideas.

It can help estimate how features contribute to individual predictions.

SHAP explanations describe model behavior; they do not automatically establish causal effects.

## 138. Permutation Feature Importance

Permutation Importance measures how model performance changes when one feature is randomly shuffled.

If performance decreases substantially, the feature may be important to the model.

It should be calculated on suitable validation or test data.

## 139. Partial Dependence Plot (PDP)

A Partial Dependence Plot shows the average predicted response as one or more features change.

It helps visualize how a model's predictions depend on selected features.

With strongly correlated features, PDP interpretations may be misleading.

# PART 18: IMPORTANT SCIKIT-LEARN REGRESSION MODELS

## 140. LinearRegression

Ordinary least-squares linear regression.

```python
from sklearn.linear_model import LinearRegression

model = LinearRegression()
```

## 141. Ridge

Linear regression with L2 regularization.

```python
from sklearn.linear_model import Ridge

model = Ridge(alpha=1.0)
```

## 142. Lasso

Linear regression with L1 regularization.

```python
from sklearn.linear_model import Lasso

model = Lasso(alpha=1.0)
```

## 143. ElasticNet

Combines L1 and L2 regularization.

```python
from sklearn.linear_model import ElasticNet

model = ElasticNet(alpha=1.0, l1_ratio=0.5)
```

## 144. BayesianRidge

Bayesian linear regression with suitable prior assumptions.

```python
from sklearn.linear_model import BayesianRidge

model = BayesianRidge()
```

## 145. HuberRegressor

Robust regression that reduces the influence of large residuals.

```python
from sklearn.linear_model import HuberRegressor

model = HuberRegressor()
```

## 146. RANSACRegressor

Robust regression that fits a model using selected inlier samples.

```python
from sklearn.linear_model import RANSACRegressor

model = RANSACRegressor()
```

## 147. SGDRegressor

Linear regression trained using stochastic gradient-based optimization.

```python
from sklearn.linear_model import SGDRegressor

model = SGDRegressor(
    max_iter=1000,
    learning_rate="invscaling",
    random_state=42
)
```

# PART 19: INTERVIEW QUESTIONS AND ANSWERS

## 148. What is Linear Regression?

Linear Regression is a supervised learning algorithm used to predict continuous numerical values by fitting a linear relationship between features and a target.

## 149. What is the difference between Simple and Multiple Linear Regression?

Simple Linear Regression uses one independent variable.

Multiple Linear Regression uses two or more independent variables.

## 150. What is the difference between Actual and Predicted Values?

Actual value is the observed target.

Predicted value is the output estimated by the model.

## 151. What is a Residual?

Residual is the difference between actual and predicted values.

Residual = Actual - Predicted.

## 152. What is the Least Squares Method?

It estimates regression coefficients by minimizing the sum of squared residuals.

## 153. What is Multicollinearity?

Multicollinearity occurs when two or more predictors are strongly linearly related.

It can make coefficient estimates unstable and increase their standard errors.

## 154. What is Overfitting?

Overfitting occurs when a model learns training-specific patterns, including noise, and performs poorly on unseen data.

## 155. What is Underfitting?

Underfitting occurs when a model is too simple to capture important patterns in the data.

## 156. How Can We Reduce Overfitting?

Methods include:

- Regularization.
- Cross-validation.
- Feature selection.
- More training data.
- Reducing model complexity.

## 157. What is the Difference Between Ridge and Lasso?

Ridge uses L2 regularization.

Lasso uses L1 regularization.

Ridge generally shrinks coefficients, while Lasso can set some coefficients exactly to zero.

## 158. Why is Feature Scaling Important?

Feature scaling puts numerical features on comparable scales.

It is especially important for gradient-based and distance-based algorithms.

Ordinary least squares does not generally require scaling for mathematical correctness, although scaling can improve numerical conditioning.

## 159. What is R-Squared?

R-Squared measures the proportion of target variation explained by the model relative to an intercept-only baseline.

## 160. What is Adjusted R-Squared?

Adjusted R-Squared accounts for the number of predictors and penalizes unnecessary model complexity.

## 161. What is the Difference Between MAE and MSE?

MAE uses absolute errors.

MSE uses squared errors.

MSE penalizes large errors more strongly.

## 162. What is the Difference Between MSE and RMSE?

RMSE is the square root of MSE.

MSE is in squared target units.

RMSE is in the original target units.

## 163. What is the Normal Equation?

The Normal Equation is a closed-form least-squares solution:

β = (XᵀX)⁻¹XᵀY

It requires an invertible XᵀX; otherwise, a pseudoinverse or least-squares solver can be used.

## 164. What is Gradient Descent?

Gradient Descent is an iterative optimization algorithm that updates parameters to reduce a cost function.

## 165. What is the Learning Rate?

The learning rate controls the size of parameter updates during gradient descent.

## 166. What is Homoscedasticity?

Homoscedasticity means the error variance is constant across predictor values.

## 167. What is Heteroscedasticity?

Heteroscedasticity means the error variance changes across predictor values.

## 168. What is the Difference Between Correlation and Regression?

Correlation measures the strength and direction of association between variables.

Regression models the relationship between predictors and a target and can be used for prediction.

## 169. Does Correlation Mean Causation?

No. Correlation alone does not establish causation.

## 170. What is the Gauss-Markov Theorem?

It states that OLS is BLUE under the relevant classical linear model assumptions.

## 171. What is a P-Value?

A p-value measures how unusual the observed test statistic, or a more extreme one, would be if the null hypothesis were true.

## 172. What is Cross-Validation?

Cross-validation evaluates a model using multiple training and validation splits to estimate generalization performance.

## 173. What is Data Leakage?

Data leakage occurs when information unavailable at prediction time improperly influences model training or evaluation.

## 174. What is the Difference Between Data Drift and Concept Drift?

Data drift means input distributions change.

Concept drift means the relationship between inputs and the target changes.

# PART 20: IMPORTANT FORMULA REVISION

## 175. Simple Linear Regression

ŷ = b0 + b1x

## 176. Multiple Linear Regression

ŷ = b0 + b1x1 + b2x2 + ... + bnxn

## 177. Slope

b1 = Σ[(Xi-X̄)(Yi-Ȳ)] / Σ[(Xi-X̄)²]

## 178. Intercept

b0 = Ȳ - b1X̄

## 179. Residual

e = y - ŷ

## 180. Sum of Squared Errors

SSE = Σ(yi - ŷi)²

## 181. Mean Squared Error

MSE = Σ(yi - ŷi)² / n

## 182. Root Mean Squared Error

RMSE = √MSE

## 183. Mean Absolute Error

MAE = Σ|yi - ŷi| / n

## 184. R-Squared

R² = 1 - SSE/SST

## 185. Adjusted R-Squared

Adjusted R² = 1 - [(1-R²)(n-1)/(n-p-1)]

## 186. Normal Equation

β = (XᵀX)⁻¹XᵀY

## 187. Gradient Descent Update

New parameter = Old parameter - Learning Rate × Gradient

## 188. Ridge Objective

J = SSE + λΣ(bj²)

## 189. Lasso Objective

J = SSE + λΣ|bj|

## 190. Elastic Net Objective

J = SSE + λ1Σ|bj| + λ2Σ(bj²)

## 191. Residual Standard Error

RSE = √[SSE/(n-p-1)]

## 192. F-Statistic

F = (SSR/p) / (SSE/(n-p-1))

# FINAL REVISION: IMPORTANT POINTS

1. Linear Regression predicts continuous numerical values.
2. Simple Linear Regression uses one predictor.
3. Multiple Linear Regression uses two or more predictors.
4. OLS minimizes the sum of squared residuals.
5. Residual = Actual - Predicted.
6. The slope describes the expected change in prediction for a one-unit feature increase, holding other predictors constant.
7. The intercept is the predicted target when all predictors are zero.
8. Matrix form is Y = Xβ + ε.
9. Prediction form is Ŷ = Xβ.
10. The Normal Equation calculates least-squares coefficients directly when the required inverse exists.
11. Gradient Descent finds parameters through repeated updates.
12. Ridge uses L2 regularization.
13. Lasso uses L1 regularization.
14. Elastic Net combines L1 and L2 regularization.
15. R² measures explained variation relative to an intercept-only baseline.
16. Adjusted R² accounts for the number of predictors.
17. MAE measures average absolute error.
18. MSE measures average squared error.
19. RMSE is the square root of MSE.
20. Cross-validation helps estimate generalization performance.
21. Multicollinearity can increase coefficient uncertainty.
22. Heteroscedasticity means non-constant error variance.
23. Residual plots help diagnose model problems.
24. Data leakage can produce misleadingly high evaluation scores.
25. Training, validation, and testing data should be used appropriately.
26. Correlation does not prove causation.
27. Statistical significance does not necessarily mean practical importance.
28. A good model should perform well on unseen data, not only training data.
29. Preprocessing should be fitted using training data only.
30. Model monitoring is important after deployment.

**END OF LINEAR REGRESSION COMPLETE STUDY NOTES**
