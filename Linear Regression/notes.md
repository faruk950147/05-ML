# Multiple Linear Regression: Partial Derivative

## 1. Mean Squared Error (MSE)

Mean Squared Error (MSE) is the average of the squared differences between Actual Values and Predicted Values.

**Cost Function Formula:**

J = (1/n) Σ(i=1 to n) (ŷᵢ - yᵢ)²

Where,

- J = Cost Function
- n = Total Number of Data
- ŷᵢ = Predicted Value
- yᵢ = Actual Value
- Σ = Summation

## 2. Prediction Equation

The prediction equation of Multiple Linear Regression is:

ŷᵢ = b₀ + b₁x₁ᵢ + b₂x₂ᵢ

Where,

- b₀ = Intercept (Bias)
- b₁, b₂ = Coefficients (Weights)
- x₁, x₂ = Input Features

## 3. Partial Derivative

Partial Derivative is used to find the minimum value of the Cost Function.

### Step 1: Partial Derivative with respect to b₀

∂J/∂b₀

= (2/n) Σ(i=1 to n) (ŷᵢ - yᵢ)(1)

= (2/n) Σ(i=1 to n) (ŷᵢ - yᵢ)

### Step 2: Partial Derivative with respect to b₁

∂J/∂b₁

= (2/n) Σ(i=1 to n) (ŷᵢ - yᵢ)x₁ᵢ

### Step 3: Partial Derivative with respect to b₂

∂J/∂b₂

= (2/n) Σ(i=1 to n) (ŷᵢ - yᵢ)x₂ᵢ

## 4. Set Partial Derivatives Equal to Zero

To find the minimum value of the Cost Function, set all partial derivatives equal to zero.

∂J/∂b₀ = 0

∂J/∂b₁ = 0

∂J/∂b₂ = 0

## 5. Final Normal Equations

After setting the partial derivatives equal to zero, we get:

Σ(ŷᵢ - yᵢ) = 0

Σ(ŷᵢ - yᵢ)x₁ᵢ = 0

Σ(ŷᵢ - yᵢ)x₂ᵢ = 0

These equations are used to calculate the regression coefficients b₀, b₁, and b₂.

## Important Points

1. MSE measures the average squared prediction error.
2. Partial Derivative helps minimize the Cost Function.
3. Differentiate with respect to b₀, b₁, and b₂.
4. Set all partial derivatives equal to zero.
5. Solve the equations to find the regression coefficients.

**Remember:**

- Derivative with respect to b₀ = 1
- Derivative with respect to b₁ = x₁
- Derivative with respect to b₂ = x₂