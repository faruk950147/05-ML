# MATRIX — ALL TOPICS (COMPLETE ROADMAP)

> **Number format:** All numerical fractions are written in decimal form. Recurring decimals are shown with `...` (for example, `1/3 = 0.333...`). These ellipses indicate repeating decimals, not rounded exact values.

# PART-1: INTRODUCTION

### 1. Matrix
   A Matrix is a two-dimensional (2D) array consisting of rows and columns. It is used to store data in a tabular format.

Example:
```text
A =
[ 1  2  3 ]
[ 4  5  6 ]
```

### 2. Dimension of Matrix
The dimension of a matrix is the number of rows and columns in a matrix, denoted by m × n.

- m = Number of rows
- n = Number of columns

Example: A matrix with 2 rows and 3 columns has dimension 2 × 3.

### 3. Element of Matrix
An element of a matrix is each individual item in the matrix, denoted by aᵢⱼ.

- i = Row number
- j = Column number

Example:
```text
A =
[ 1  2  3 ]
[ 4  5  6 ]

a₁₂ = 2
a₂₃ = 6
```

### 4. Matrix Notation
Matrix notation is the way to represent a matrix, commonly denoted by A or [aᵢⱼ].

Example:
```text
A = [aᵢⱼ]ₘₓₙ
```

## Types of Matrix

### 5. Row Matrix
A matrix with only one row, denoted as 1 × n.

General form:
```text
A = [ a₁  a₂  ...  aₙ ]
```

Example:
```text
A = [ 2  4  6 ]
```

### 6. Column Matrix
A matrix with only one column, denoted as m × 1.

General form:
```text
A =

[ a₁ ]
[ a₂ ]
[ ⋮  ]
[ aₘ ]
```

Example:
```text
A =

[ 2 ]
[ 5 ]
[ 8 ]
```

### 7. Rectangular Matrix
A matrix with a different number of rows and columns, denoted as m × n, where m ≠ n.

General form:
```text
A = [aᵢⱼ]ₘₓₙ
```

Example:
```text
A =
[ 1  2  3 ]
[ 4  5  6 ]
```

### 8. Square Matrix
A matrix with an equal number of rows and columns, denoted as n × n.

General form:
```text
A = [aᵢⱼ]ₙₓₙ
```

Example:
```text
A =
[ 1  2 ]
[ 3  4 ]
```

### 9. Zero (Null) Matrix
A matrix in which all elements are equal to zero, denoted by O or 0.

General form:
```text
O = [0]ₘₓₙ
```

Example:
```text
O =
[ 0  0  0 ]
[ 0  0  0 ]
[ 0  0  0 ]
```

### 10. Diagonal Matrix
A square matrix in which all non-diagonal elements are zero, denoted by D.

General form:
```text
D = [dᵢⱼ]ₙₓₙ

where dᵢⱼ = 0 for i ≠ j.
```

Example:
```text
D =
[ 2  0  0 ]
[ 0  3  0 ]
[ 0  0  4 ]
```

### 11. Scalar Matrix
A diagonal matrix in which all diagonal elements are equal to the same scalar k, denoted by kI.

General form:
```text
kI = [kδᵢⱼ]ₙₓₙ
```

Where δᵢⱼ is the Kronecker delta.

Example:
```text
kI =
[ 5  0  0 ]
[ 0  5  0 ]
[ 0  0  5 ]
```

### 12. Identity (Unit) Matrix
A square diagonal matrix in which all diagonal elements are 1 and all non-diagonal elements are 0, denoted by I.

General form:
```text
I = [δᵢⱼ]ₙₓₙ
```

Where δᵢⱼ is the Kronecker delta.

Example:
```text
I =
[ 1  0  0 ]
[ 0  1  0 ]
[ 0  0  1 ]
```

Important property:
```text
AI = IA = A
```
Whenever the multiplication is defined.

### 13. Upper Triangular Matrix
An upper triangular matrix is a square matrix in which all elements below the main diagonal are zero.

Example:
```text
U =
[ 1  2  3 ]
[ 0  4  5 ]
[ 0  0  6 ]
```

### 14. Lower Triangular Matrix
A lower triangular matrix is a square matrix in which all elements above the main diagonal are zero.

Example:
```text
L =
[ 1  0  0 ]
[ 2  3  0 ]
[ 4  5  6 ]
```

### 15. Singular Matrix
A singular matrix is a square matrix whose determinant is zero.

Condition:
```text
det(A) = 0
```

Example:
```text
A =
[ 1  2 ]
[ 2  4 ]

det(A) = (1 × 4) - (2 × 2)
       = 4 - 4
       = 0
```

Therefore, A is singular and its inverse does not exist.

### 16. Non-Singular Matrix
A non-singular matrix is a square matrix whose determinant is non-zero.

Condition:
```text
det(A) ≠ 0
```

Example:
```text
A =
[ 1  2 ]
[ 3  4 ]

det(A) = (1 × 4) - (2 × 3)
       = 4 - 6
       = -2
```

Therefore, A is non-singular and its inverse exists.

### 17. Symmetric Matrix
A symmetric matrix is a square matrix that is equal to its transpose.

Formula:
```text
A = Aᵀ
```

Example:
```text
A =
[ 1  2  3 ]
[ 2  4  5 ]
[ 3  5  6 ]

Aᵀ =
[ 1  2  3 ]
[ 2  4  5 ]
[ 3  5  6 ]

Therefore, A = Aᵀ.
```

### 18. Skew-Symmetric Matrix
A skew-symmetric matrix is a square matrix whose transpose is equal to its negative.

Formula:
```text
Aᵀ = -A
```

Example:
```text
A =
[  0   1   2 ]
[ -1   0   3 ]
[ -2  -3   0 ]

Aᵀ =
[  0  -1  -2 ]
[  1   0  -3 ]
[  2   3   0 ]

-A =
[  0  -1  -2 ]
[  1   0  -3 ]
[  2   3   0 ]

Therefore, Aᵀ = -A.
```

Important: Every diagonal element of a real skew-symmetric matrix is zero.

# 19. Orthogonal Matrix

A real square matrix is called an **orthogonal matrix** if its transpose is equal to its inverse.

## Formula

```text
Aᵀ = A⁻¹
```

Equivalently:

```text
AᵀA = AAᵀ = I
```

Where:
- Aᵀ = Transpose of matrix A
- A⁻¹ = Inverse of matrix A
- I = Identity matrix

## Example 1

Given,

```text
       [  0   1 ]
A  =   [ -1   0 ]
```

**Transpose:**

```text
       [  0  -1 ]
Aᵀ =   [  1   0 ]
```

Now,

```text
AᵀA =

[  0  -1 ] [  0   1 ]
[  1   0 ] [ -1   0 ]

= [ (0 × 0) + (-1 × -1)     (0 × 1) + (-1 × 0) ]
[ (1 × 0) + (0 × -1)     (1 × 1) + (0 × 0) ]

= [ 0 + 1     0 + 0 ]
[ 0 + 0     1 + 0 ]

=

[ 1   0 ]
[ 0   1 ]

= I
```

Therefore, A is an **orthogonal matrix**.

## Example 2

Given,

```text
       [  0.6   0.8 ]
A  =   [ -0.8   0.6 ]
```

**Transpose:**

```text
       [ 0.6  -0.8 ]
Aᵀ =   [ 0.8   0.6 ]
```

We know,

```text
(0.6)² + (0.8)² = 1

0.36 + 0.64 = 1
```

Now,

```text
AᵀA =

[ 0.6  -0.8 ] [ 0.6   0.8 ]
[ 0.8   0.6 ] [-0.8   0.6 ]

=

[ 1.0   0.0 ]
[ 0.0   1.0 ]

= I
```

Therefore, A is an **orthogonal matrix**.

## Example 3: Rotation Matrix

Given,

```text
       [ cos(θ)  -sin(θ) ]
A  =   [ sin(θ)   cos(θ) ]
```

**Transpose:**

```text
       [ cos(θ)   sin(θ) ]
Aᵀ =   [ -sin(θ)  cos(θ) ]
```

We know,

```text
sin²(θ) + cos²(θ) = 1
```

Now,

```text
AᵀA =

[ cos(θ)   sin(θ) ] [ cos(θ)  -sin(θ) ]
[ -sin(θ)  cos(θ) ] [ sin(θ)   cos(θ) ]

=

[ cos²(θ) + sin²(θ)       0          ]
[          0          sin²(θ) + cos²(θ) ]

=

[ 1   0 ]
[ 0   1 ]

= I
```

Therefore, A is an **orthogonal matrix**.

## Important Properties of Orthogonal Matrix

1. The transpose of an orthogonal matrix is equal to its inverse.

   ```text
   Aᵀ = A⁻¹
   ```

2. The product of a matrix and its transpose is the identity matrix.

   ```text
   AᵀA = AAᵀ = I
   ```

3. The rows and columns are orthonormal.

4. The determinant of an orthogonal matrix is either +1 or -1.

   ```text
   det(A) = ±1
   ```

5. Each row and column vector has a length of 1.

6. Different rows are mutually perpendicular, and different columns are mutually perpendicular.

## Remember

An orthogonal matrix has mutually perpendicular rows and columns, and each row and column has a length of 1.

**Main condition:**

```text
AᵀA = I
```

If this condition is satisfied, the square matrix is orthogonal.

# PART-2: BASIC OPERATIONS

### 20. Matrix Equality
Two matrices are equal if they have the same dimensions and their corresponding elements are equal.

Formula:
```text
A = B if and only if aᵢⱼ = bᵢⱼ for all i and j.
```

Example:
```text
A =
[ 1  2 ]
[ 3  4 ]

B =
[ 1  2 ]
[ 3  4 ]

Therefore, A = B.
```

### 21. Matrix Addition
Matrix addition is defined for two matrices having the same dimensions.

General form:
```text
A + B =
[ a₁₁+b₁₁  a₁₂+b₁₂ ]
[ a₂₁+b₂₁  a₂₂+b₂₂ ]
```

Example:
```text
A =
[ 1  2 ]
[ 3  4 ]

B =
[ 5  6 ]
[ 7  8 ]

A + B =
[  6   8 ]
[ 10  12 ]
```

### 22. Matrix Subtraction
Matrix subtraction is defined for two matrices having the same dimensions.

General form:
```text
A - B =
[ a₁₁-b₁₁  a₁₂-b₁₂ ]
[ a₂₁-b₂₁  a₂₂-b₂₂ ]
```

Example:
```text
A =
[ 1  2 ]
[ 3  4 ]

B =
[ 5  6 ]
[ 7  8 ]

A - B =
[ -4  -4 ]
[ -4  -4 ]
```

### 23. Scalar Multiplication
Scalar multiplication is the multiplication of every element of a matrix by a scalar k.

General form:
```text
kA =
[ ka₁₁  ka₁₂ ]
[ ka₂₁  ka₂₂ ]
```

Example:
```text
k = 2

A =
[ 1  2 ]
[ 3  4 ]

kA =
[ 2  4 ]
[ 6  8 ]
```

# 24. Matrix Multiplication

Matrix multiplication is defined for two matrices where the number of columns in the first matrix equals the number of rows in the second matrix.

If A is an m × n matrix and B is an n × p matrix, then AB is defined and the resulting matrix has order m × p.

### Condition for Matrix Multiplication

Number of columns of A = Number of rows of B.

If A = m × n and B = n × p, then AB = m × p.

### Formula for 2 × 2 Matrix Multiplication

Let,

A =
[ a₁₁  a₁₂ ]
[ a₂₁  a₂₂ ]

B =
[ b₁₁  b₁₂ ]
[ b₂₁  b₂₂ ]

Then,

AB =
[ a₁₁b₁₁+a₁₂b₂₁    a₁₁b₁₂+a₁₂b₂₂ ]
[ a₂₁b₁₁+a₂₂b₂₁    a₂₁b₁₂+a₂₂b₂₂ ]

### Example 1: 2 × 2 Matrix Multiplication

Let,

A =
[ 1  2 ]
[ 3  4 ]

B =
[ 5  6 ]
[ 7  8 ]

**Step 1: Calculate AB**

AB =

[ (1 × 5) + (2 × 7)    (1 × 6) + (2 × 8) ]
[ (3 × 5) + (4 × 7)    (3 × 6) + (4 × 8) ]

**Step 2: Solve Each Element**

First Row, First Column:
(1 × 5) + (2 × 7) = 5 + 14 = 19

First Row, Second Column:
(1 × 6) + (2 × 8) = 6 + 16 = 22

Second Row, First Column:
(3 × 5) + (4 × 7) = 15 + 28 = 43

Second Row, Second Column:
(3 × 6) + (4 × 8) = 18 + 32 = 50

**Step 3: Final Result**

AB =

[ 19  22 ]
[ 43  50 ]

**Conclusion:**

Matrix multiplication is performed by multiplying each row of the first matrix by each column of the second matrix and then adding the results.

Note: Matrix multiplication is generally not commutative.

This means:

AB ≠ BA (in general)

### Example 2: 3 × 3 Matrix Multiplication

Let,

A =
[ 1  2  3 ]
[ 4  5  6 ]
[ 7  8  9 ]

B =
[ 9  8  7 ]
[ 6  5  4 ]
[ 3  2  1 ]

**Step 1: Calculate AB**

AB =

[ (1×9)+(2×6)+(3×3)    (1×8)+(2×5)+(3×2)    (1×7)+(2×4)+(3×1) ]

[ (4×9)+(5×6)+(6×3)    (4×8)+(5×5)+(6×2)    (4×7)+(5×4)+(6×1) ]

[ (7×9)+(8×6)+(9×3)    (7×8)+(8×5)+(9×2)    (7×7)+(8×4)+(9×1) ]

**Step 2: Solve Each Element**

First Row:
- (1×9)+(2×6)+(3×3) = 9+12+9 = 30
- (1×8)+(2×5)+(3×2) = 8+10+6 = 24
- (1×7)+(2×4)+(3×1) = 7+8+3 = 18

Second Row:
- (4×9)+(5×6)+(6×3) = 36+30+18 = 84
- (4×8)+(5×5)+(6×2) = 32+25+12 = 69
- (4×7)+(5×4)+(6×1) = 28+20+6 = 54

Third Row:
- (7×9)+(8×6)+(9×3) = 63+48+27 = 138
- (7×8)+(8×5)+(9×2) = 56+40+18 = 114
- (7×7)+(8×4)+(9×1) = 49+32+9 = 90

**Step 3: Final Result**

AB =

[ 30   24   18  ]
[ 84   69   54  ]
[ 138  114  90  ]

**Conclusion:**

To multiply two 3 × 3 matrices, multiply each row of the first matrix by each column of the second matrix and add the products.

The result will also be a 3 × 3 matrix.

### Important Properties of Matrix Multiplication

1. Non-Commutative Property:

   Generally, AB ≠ BA.

2. Associative Property:

   A(BC) = (AB)C

3. Distributive Property:

   A(B+C) = AB+AC

   (A+B)C = AC+BC

4. Identity Property:

   AI = IA = A, when dimensions are compatible.

5. Zero Matrix Property:

   A × O = O and O × A = O, whenever the corresponding products are defined.

### Identity Matrix Example

Let,

A =
[ 1  2 ]
[ 3  4 ]

I =
[ 1  0 ]
[ 0  1 ]

**Step 1: Calculate AI**

AI =

[ 1  2 ]   [ 1  0 ]
[ 3  4 ] × [ 0  1 ]

Multiply Row × Column:

First Row, First Column:
(1 × 1) + (2 × 0) = 1

First Row, Second Column:
(1 × 0) + (2 × 1) = 2

Second Row, First Column:
(3 × 1) + (4 × 0) = 3

Second Row, Second Column:
(3 × 0) + (4 × 1) = 4

Therefore,

AI =
[ 1  2 ]
[ 3  4 ]

**Step 2: Calculate IA**

IA =

[ 1  0 ]   [ 1  2 ]
[ 0  1 ] × [ 3  4 ]

Multiply Row × Column:

First Row, First Column:
(1 × 1) + (0 × 3) = 1

First Row, Second Column:
(1 × 2) + (0 × 4) = 2

Second Row, First Column:
(0 × 1) + (1 × 3) = 3

Second Row, Second Column:
(0 × 2) + (1 × 4) = 4

Therefore,

IA =
[ 1  2 ]
[ 3  4 ]

**Final Result:**

AI = IA = A

**Conclusion:**

When any matrix is multiplied by an identity matrix, the original matrix remains unchanged.

Identity Matrix works like the number 1 in normal multiplication.

Example:
5 × 1 = 5

Similarly:
A × I = A
I × A = A


# 25. Transpose of Matrix

The transpose of a matrix is obtained by converting its rows into columns and its columns into rows.

The transpose of matrix A is denoted by Aᵀ.

### Example 1: 2 × 2 Matrix Transpose

Let,

A =
[ 1  2 ]
[ 3  4 ]

Then,

Aᵀ =
[ 1  3 ]
[ 2  4 ]

Explanation:

- First row becomes the first column.
- Second row becomes the second column.
- Rows are converted into columns.
- Columns are converted into rows.

### Example 2: 3 × 3 Matrix Transpose

Let,

A =
[ 1  2  3 ]
[ 4  5  6 ]
[ 7  8  9 ]

Then,

Aᵀ =

[ 1  4  7 ]
[ 2  5  8 ]
[ 3  6  9 ]

Explanation:

- First row [1 2 3] becomes first column.
- Second row [4 5 6] becomes second column.
- Third row [7 8 9] becomes third column.

### Transpose of a 2 × 3 Matrix

Let,

A =
[ 1  2  3 ]
[ 4  5  6 ]

Then,

Aᵀ =
[ 1  4 ]
[ 2  5 ]
[ 3  6 ]

If the order of A is m × n, then the order of Aᵀ is n × m.

### Important Properties of Transpose

Double Transpose Property:

   (Aᵀ)ᵀ = A

Addition Property:

   (A+B)ᵀ = Aᵀ+Bᵀ

Subtraction Property:

   (A-B)ᵀ = Aᵀ-Bᵀ

Scalar Multiplication Property:

   (kA)ᵀ = kAᵀ

Multiplication Property:

   (AB)ᵀ = BᵀAᵀ

### Important Notes

- Transpose changes rows into columns and columns into rows.
- The number of rows and columns are interchanged.
- A square matrix remains square after transpose.
- A symmetric matrix satisfies Aᵀ = A.
- A matrix and its transpose have the same elements, but their positions are interchanged.

### 26. Properties of Transpose
Important properties:

```text
(Aᵀ)ᵀ = A

(A + B)ᵀ = Aᵀ + Bᵀ

(A - B)ᵀ = Aᵀ - Bᵀ

(kA)ᵀ = kAᵀ

(AB)ᵀ = BᵀAᵀ
```

Note: The order is reversed in the transpose of a matrix product.

---

# PART-3: DETERMINANT

### 27. Determinant
The determinant of a square matrix is a scalar value that provides important information about the matrix.

For a 2 × 2 matrix:
```text
A =
[ a  b ]
[ c  d ]

det(A) = ad - bc
```

For a 3 × 3 matrix:
```text
A =
[ a  b  c ]
[ d  e  f ]
[ g  h  i ]

det(A) = a(ei - fh) - b(di - fg) + c(dh - eg)
```

Example:
```text
A =
[ 1  2  3 ]
[ 4  5  6 ]
[ 7  8  9 ]

det(A) = 1(5×9 - 6×8)
       - 2(4×9 - 6×7)
       + 3(4×8 - 5×7)

       = 1(45 - 48)
       - 2(36 - 42)
       + 3(32 - 35)

       = -3 + 12 - 9

       = 0
```

Since det(A) = 0, the matrix is singular and its inverse does not exist.

### 28. Determinant Expansion
The determinant can be expanded along any row or column.

For a 2 × 2 matrix:
```text
det(A) = a₁₁a₂₂ - a₁₂a₂₁
```

For a 3 × 3 matrix, expanding along the first row:
```text
det(A) = a₁₁C₁₁ + a₁₂C₁₂ + a₁₃C₁₃
```

Where Cᵢⱼ is the cofactor of element aᵢⱼ.

### 29. Minor
The minor of an element is the determinant of the submatrix obtained by deleting the row and column containing that element.

For a 3 × 3 matrix:
```text
M₁₁ = det(
[ a₂₂  a₂₃ ]
[ a₃₂  a₃₃ ]
)

M₁₂ = det(
[ a₂₁  a₂₃ ]
[ a₃₁  a₃₃ ]
)

M₁₃ = det(
[ a₂₁  a₂₂ ]
[ a₃₁  a₃₂ ]
)
```

Example:
```text
A =
[ 1  2  3 ]
[ 4  5  6 ]
[ 7  8  9 ]

M₁₁ = det(
[ 5  6 ]
[ 8  9 ]
)

M₁₁ = (5×9) - (6×8)
    = 45 - 48
    = -3
```

### 30. Cofactor
The cofactor of an element is its minor multiplied by (-1)^(i+j).

Formula:
```text
Cᵢⱼ = (-1)^(i+j) × Mᵢⱼ
```

Where:
- Cᵢⱼ = Cofactor of aᵢⱼ
- Mᵢⱼ = Minor of aᵢⱼ
- i = Row number
- j = Column number

Example:
```text
A =
[ 1  2  3 ]
[ 4  5  6 ]
[ 7  8  9 ]
```

First-row minors:
```text
M₁₁ = -3
M₁₂ = -6
M₁₃ = -3
```

Cofactors:
```text
C₁₁ = (-1)^(1+1) × M₁₁
     = 1 × (-3)
     = -3

C₁₂ = (-1)^(1+2) × M₁₂
     = -1 × (-6)
     = 6

C₁₃ = (-1)^(1+3) × M₁₃
     = 1 × (-3)
     = -3
```

Cofactor sign pattern:
```text
[ +  -  + ]
[ -  +  - ]
[ +  -  + ]
```

### 31. Cofactor Matrix
The cofactor matrix is formed by replacing every element of the original matrix with its corresponding cofactor.

Example:
```text
A =
[ 1  2  3 ]
[ 0  4  5 ]
[ 1  0  6 ]
```

Cofactors:
```text
C₁₁ = 24
C₁₂ = 5
C₁₃ = -4

C₂₁ = -12
C₂₂ = 3
C₂₃ = 2

C₃₁ = -2
C₃₂ = -5
C₃₃ = 4
```

Cofactor Matrix:
```text
C =
[  24   5  -4 ]
[ -12   3   2 ]
[  -2  -5   4 ]
```

### 32. Adjoint / Adjugate of a Matrix

The adjoint (or adjugate) of a square matrix is the transpose of its cofactor matrix.

In simple words:
- First, calculate the cofactor of every element.
- Form the cofactor matrix.
- Then transpose the cofactor matrix.
- The resulting matrix is called the adjugate matrix.

#### Matrix Adjugate Formula

```text
adj(A) = Cᵀ
```

Where:
- A = Original matrix
- C = Cofactor matrix
- Cᵀ = Transpose of the cofactor matrix
- adj(A) = Adjugate matrix

#### General Formula for a 2 × 2 Matrix

If:
```text
A =
[ a  b ]
[ c  d ]
```

Then:
```text
adj(A) =
[  d  -b ]
[ -c   a ]
```

Shortcut:
1. Swap the diagonal elements (a and d).
2. Change the signs of the other two elements (b and c).

#### General Formula for a 3 × 3 Matrix

If:
```text
A =
[ a  b  c ]
[ d  e  f ]
[ g  h  i ]
```

Then:
```text
adj(A) =
[ ei-fh   ch-bi   bf-ce ]
[ fg-di   ai-cg   cd-af ]
[ dh-eg   bg-ah   ae-bd ]
```

#### Example: Calculate the Adjugate of a 3 × 3 Matrix

Given:
```text
A =
[ 1  2  3 ]
[ 4  5  6 ]
[ 7  8  9 ]
```

Step 1: Calculate the cofactor matrix.

```text
C =
[ -3    6  -3 ]
[  6  -12   6 ]
[ -3    6  -3 ]
```

Step 2: Transpose the cofactor matrix.

```text
adj(A) = Cᵀ

adj(A) =
[ -3    6  -3 ]
[  6  -12   6 ]
[ -3    6  -3 ]
```

Final Answer:
```text
adj(A) =
[ -3    6  -3 ]
[  6  -12   6 ]
[ -3    6  -3 ]
```

Note: In this example, the cofactor matrix is symmetric, so its transpose remains unchanged.

#### Important Properties of Adjugate Matrix

Property 1:
```text
adj(A) = Cᵀ
```

Property 2:
```text
A × adj(A) = det(A) × I
```

Property 3:
```text
adj(Aᵀ) = [adj(A)]ᵀ
```

Property 4:

For an n × n matrix:
```text
det(adj(A)) = (det(A))^(n-1)
```

Property 5:
```text
adj(I) = I
```

#### Connection Between Adjugate and Matrix Inverse

The adjugate is used to calculate the inverse of a square matrix.

Formula:
```text
A⁻¹ = adj(A) / det(A)
```

Important condition:

The inverse exists only when:
```text
det(A) ≠ 0
```

If:
```text
det(A) = 0
```

Then the matrix is singular and its inverse does not exist.

#### Difference Between Minor, Cofactor and Adjugate

| Term | Meaning |
|---|---|
| Minor | Determinant after deleting the corresponding row and column |
| Cofactor | Minor multiplied by (-1)^(i+j) |
| Cofactor Matrix | Matrix containing all cofactors |
| Adjugate | Transpose of the cofactor matrix |
| Inverse | Adjugate divided by determinant |

#### Quick Revision

- Adjugate = Transpose of Cofactor Matrix.
- Formula: adj(A) = Cᵀ.
- Adjugate is defined for square matrices.
- First calculate the cofactor matrix, then transpose it.
- Adjugate is used to calculate the inverse of a matrix.
- Matrix inverse exists only when determinant is non-zero.
- A × adj(A) = det(A) × I.

#### Important Formulas

```text
adj(A) = Cᵀ

A × adj(A) = det(A) × I

A⁻¹ = adj(A) / det(A)
```

For a 2 × 2 matrix:
```text
adj(A) =
[  d  -b ]
[ -c   a ]
```

Remember:

```text
Cofactor Matrix
      ↓
Transpose
      ↓
Adjugate Matrix
      ↓
Divide by Determinant
      ↓
Inverse Matrix
```

### 33. Determinant Properties

Important properties:

```text
det(A) = det(Aᵀ)

det(AB) = det(A) × det(B)

det(kA) = kⁿ × det(A)
```

For an n × n matrix.

```text
det(A⁻¹) = 1/det(A)
```

Provided A is invertible.

Other important properties:
- Swapping two rows changes the sign of the determinant.
- Multiplying one row by k multiplies the determinant by k.
- Adding a multiple of one row to another row does not change the determinant.
- If two rows are identical, determinant is zero.
- If a row is all zeros, determinant is zero.
- For a triangular matrix, the determinant is the product of its diagonal elements.

Example:
```text
A =
[ 1  2  3 ]
[ 4  5  6 ]
[ 7  8  9 ]

det(A) = 0
```

For:
```text
B =
[ 1  2 ]
[ 3  4 ]

det(B) = (1×4) - (2×3)
       = 4 - 6
       = -2
```

### 34. Laplace Expansion
Laplace expansion (also known as cofactor expansion) is a method for calculating the determinant of a matrix by expanding along a row or column.

Example:
```text
A =
[ 1  2  3 ]
[ 4  5  6 ]
[ 7  8  9 ]
```

Expanding along the first row:
```text
det(A) = 1 × det(
[ 5  6 ]
[ 8  9 ]
)

- 2 × det(
[ 4  6 ]
[ 7  9 ]
)

+ 3 × det(
[ 4  5 ]
[ 7  8 ]
)
```

```text
det(A) = 1(5×9 - 6×8)
       - 2(4×9 - 6×7)
       + 3(4×8 - 5×7)

       = 1(-3) - 2(-6) + 3(-3)

       = -3 + 12 - 9

       = 0
```

### 35. Cramer's Rule
Cramer's Rule is a method for solving a system of linear equations using determinants.

For a system:
```text
AX = B
```

The solution is:
```text
xᵢ = det(Aᵢ) / det(A)
```

Where Aᵢ is obtained by replacing the i-th column of A with B.

Condition for a unique solution:
```text
det(A) ≠ 0
```

Example:
```text
x + y = 5
2x + 3y = 8
```

Coefficient matrix:
```text
A =
[ 1  1 ]
[ 2  3 ]
```

Constant matrix:
```text
B =
[ 5 ]
[ 8 ]
```

Determinant:
```text
det(A) = (1×3) - (1×2)
       = 3 - 2
       = 1
```

Replace the first column:
```text
A₁ =
[ 5  1 ]
[ 8  3 ]

det(A₁) = (5×3) - (1×8)
        = 15 - 8
        = 7
```

Replace the second column:
```text
A₂ =
[ 1  5 ]
[ 2  8 ]

det(A₂) = (1×8) - (5×2)
        = 8 - 10
        = -2
```

Therefore:
```text
x = det(A₁)/det(A) = 7

y = det(A₂)/det(A) = -2
```

Final Answer:
```text
x = 7
y = -2
```

---

# PART-4: MATRIX INVERSE

### 36. Inverse of Matrix

The inverse of a square matrix A is a matrix A⁻¹ such that:

```text
A × A⁻¹ = A⁻¹ × A = I
```

Where I is the identity matrix.

#### Example

Given:

```text
A =
[ 1  2 ]
[ 3  4 ]
```

**Step 1: General Inverse Matrix Formula**

For a 2 × 2 matrix:

```text
A =
[ a  b ]
[ c  d ]
```

The general inverse formula is:

```text
A⁻¹ = 1/(ad - bc) ×

[  d  -b ]
[ -c   a ]
```

Where:

```text
det(A) = ad - bc
```

And:

```text
A⁻¹ = adj(A)/det(A)
```

**Step 2: Find the Determinant**

```text
det(A) = (1×4) - (2×3)

       = 4 - 6

       = -2
```

Since det(A) ≠ 0, the inverse exists.

**Step 3: Find the Adjugate Matrix**

```text
adj(A) =
[  4  -2 ]
[ -3   1 ]
```

**Step 4: Apply the Inverse Formula**

```text
A⁻¹ = (1/det(A)) × adj(A)

A⁻¹ = (1/-2) ×

[  4  -2 ]
[ -3   1 ]
```

Simplify the fraction:

```text
1 / -2 = -0.5
```

Multiply each matrix element by -0.5:

```text
= [ 4 × (-0.5)    -2 × (-0.5) ]
  [ -3 × (-0.5)    1 × (-0.5) ]
```

Calculate each element:

```text
= [ -2     1   ]
  [  1.5  -0.5 ]
```

**Step 5: Final Answer**

```text
A⁻¹ =
[ -2     1   ]
[  1.5  -0.5 ]
```

**Step 6: Verify A × A⁻¹ = I**

```text
A × A⁻¹ =

[ 1  2 ]   [ -2     1   ]
[ 3  4 ] × [  1.5  -0.5 ]
```

Multiplying:

```text
=
[ (1×-2)+(2×1.5)  (1×1)+(2×-0.5) ]
[ (3×-2)+(4×1.5)  (3×1)+(4×-0.5) ]
```

Simplifying:

```text
=
[ -2+3   1-1 ]
[ -6+6   3-2 ]
```

Therefore:

```text
=
[ 1  0 ]
[ 0  1 ]
```

**Step 7: Final Conclusion**

```text
A⁻¹ =
[ -2     1   ]
[  1.5  -0.5 ]
```

And:

```text
A × A⁻¹ = I
```

Since the result is the identity matrix, the inverse is verified successfully.

### 37. Singular Matrix
A singular matrix is a square matrix whose determinant is zero.

Condition:
```text
det(A) = 0
```

Example:
```text
A =
[ 1  2 ]
[ 2  4 ]

det(A) = (1×4) - (2×2)
       = 4 - 4
       = 0
```

Therefore, A is singular and its inverse does not exist.

### 38. Non-Singular Matrix
A non-singular matrix is a square matrix whose determinant is not zero.

Condition:
```text
det(A) ≠ 0
```

Example:
```text
A =
[ 1  2 ]
[ 3  4 ]

det(A) = (1×4) - (2×3)
       = 4 - 6
       = -2
```

Therefore, A is non-singular and its inverse exists.

### 39. Adjoint Method
The adjugate method is a method for finding the inverse of a square matrix.

Example:
```text
A =
[ 1  2 ]
[ 3  4 ]
```

Adjugate:
```text
adj(A) =
[  4  -2 ]
[ -3   1 ]
```

Determinant:
```text
det(A) = -2
```

Inverse formula:
```text
A⁻¹ = (1/det(A)) × adj(A)

A⁻¹ = (1/-2) ×

[  4  -2 ]
[ -3   1 ]
```

Simplify the fraction:

```text
1 / -2 = -0.5
```

Multiply each matrix element by -0.5:

```text
= [ 4 × (-0.5)    -2 × (-0.5) ]
  [ -3 × (-0.5)    1 × (-0.5) ]
```

Calculate each element:

```text
= [ -2     1   ]
  [  1.5  -0.5 ]
```

**Final Answer**

```text
A⁻¹ =
[ -2     1   ]
[  1.5  -0.5 ]
```

### 40. Elementary Row Operation Method for Finding the Inverse of a Matrix

The Elementary Row Operation Method is used to find the inverse of a square matrix by transforming the augmented matrix **[A | I]** into **[I | A⁻¹]**.

#### Example

Given Matrix:

```text
A =
[ 1  2 ]
[ 3  4 ]
```

### Step 1: Form the Augmented Matrix

Write the identity matrix beside the given matrix.

```text
[A | I] =

[ 1   2 | 1   0 ]
[ 3   4 | 0   1 ]
```

### Step 2: Make the First Column's Second Element Zero

Apply the row operation:

```text
R₂ → R₂ - 3R₁
```

Identify the rows:

```text
R₁ = [ 1   2 | 1   0 ]

R₂ = [ 3   4 | 0   1 ]
```

Multiply the first row by 3:

```text
3R₁ = [ 3   6 | 3   0 ]
```

Subtract:

```text
R₂ = [ 3   4 | 0   1 ]
   - [ 3   6 | 3   0 ]
   -------------------
     [ 0  -2 | -3   1 ]
```

Result:

```text
[ 1   2 |  1   0 ]
[ 0  -2 | -3   1 ]
```

### Step 3: Make the Second Column's Second Element One

Apply the row operation:

```text
R₂ → (-0.5)R₂
```

Multiply every element of the second row by -0.5.

```text
R₂ = [ 0  -2 | -3   1 ]

R₂ = [ 0   1 | 1.5 -0.5 ]
```

Result:

```text
[ 1   2 |  1    0   ]
[ 0   1 |  1.5 -0.5 ]
```

### Step 4: Make the First Row's Second Element Zero

Apply the row operation:

```text
R₁ → R₁ - 2R₂
```

Identify the rows:

```text
R₁ = [ 1   2 | 1    0   ]

R₂ = [ 0   1 | 1.5 -0.5 ]
```

Multiply the second row by 2:

```text
2R₂ = [ 0   2 | 3  -1 ]
```

Subtract:

```text
R₁ = [ 1   2 | 1   0 ]
   - [ 0   2 | 3  -1 ]
   --------------------
     [ 1   0 | -2   1 ]
```

Result:

```text
[ 1   0 | -2    1   ]
[ 0   1 |  1.5 -0.5 ]
```

### Step 5: Obtain the Inverse Matrix

Now the left side has become the identity matrix I.

```text
[A | I] → [I | A⁻¹]
```

Therefore, the inverse matrix is:

```text
A⁻¹ =

[ -2     1   ]
[  1.5  -0.5 ]
```

### Final Answer

```text
A⁻¹ =
[ -2     1   ]
[  1.5  -0.5 ]
```

### Important Points to Remember

1. Write the identity matrix beside the given matrix.
2. Convert the left side into an identity matrix using elementary row operations.
3. Apply every row operation to the entire augmented matrix.
4. When the left side becomes I, the right side gives A⁻¹.
5. If the left side cannot be converted into I, the matrix has no inverse.

### 41. Row Operations
Row operations are methods for transforming a matrix into a simpler form.

There are three elementary row operations.

1. Row Swapping

Example:
```text
A =
[ 1  2 ]
[ 3  4 ]

R₁ ↔ R₂

Result =
[ 3  4 ]
[ 1  2 ]
```

2. Row Multiplication

A row can be multiplied by a non-zero scalar.

Example:
```text
A =
[ 1  2 ]
[ 3  4 ]

R₁ → 2R₁

Result =
[ 2  4 ]
[ 3  4 ]
```

3. Row Addition

A multiple of one row can be added to another row.

Example:
```text
A =
[ 1  2 ]
[ 3  4 ]

R₂ → R₂ + R₁

Result =
[ 1  2 ]
[ 4  6 ]
```

Important: Multiplying a row by zero is not an elementary row operation.

### 42. Column Operations
Column operations are methods for transforming a matrix into a simpler form.

There are three elementary column operations.

1. Column Swapping

Example:
```text
A =
[ 1  2 ]
[ 3  4 ]

C₁ ↔ C₂

Result =
[ 2  1 ]
[ 4  3 ]
```

2. Column Multiplication

A column can be multiplied by a non-zero scalar.

Example:
```text
A =
[ 1  2 ]
[ 3  4 ]

C₁ → 2C₁

Result =
[ 2  2 ]
[ 6  4 ]
```

3. Column Addition

A multiple of one column can be added to another column.

Example:
```text
A =
[ 1  2 ]
[ 3  4 ]

C₂ → C₂ + C₁

Result =
[ 1  3 ]
[ 3  7 ]
```

### 43. Elementary Matrix
An elementary matrix is a matrix obtained by performing exactly one elementary row operation on an identity matrix.

1. Row Swapping

Identity matrix:
```text
I =
[ 1  0 ]
[ 0  1 ]
```

Operation:
```text
R₁ ↔ R₂
```

Elementary matrix:
```text
E =
[ 0  1 ]
[ 1  0 ]
```

2. Row Multiplication

Operation:
```text
R₁ → 2R₁
```

Elementary matrix:
```text
E =
[ 2  0 ]
[ 0  1 ]
```

3. Row Addition

Operation:
```text
R₂ → R₂ + R₁
```

Elementary matrix:
```text
E =
[ 1  0 ]
[ 1  1 ]
```

Important:
```text
EA
```
performs the corresponding row operation on A.

### 44. Row Echelon Form (REF)
A matrix is in Row Echelon Form if it satisfies the following conditions:

1. All non-zero rows are above all zero rows.
2. The leading non-zero entry of each lower row is to the right of the leading entry in the row above it.
3. All entries below each pivot are zero.

Example:
```text
A =
[ 1  2  3 ]
[ 0  4  5 ]
[ 0  0  6 ]
```

Note: Pivots do not need to be 1 in REF.

### 45. Reduced Row Echelon Form (RREF)
A matrix is in Reduced Row Echelon Form if it satisfies the following conditions:

1. All non-zero rows are above all zero rows.
2. The leading entry of each non-zero row is to the right of the leading entry in the row above it.
3. Every pivot is equal to 1.
4. Every pivot is the only non-zero entry in its column.

Example:
```text
A =
[ 1  0  0 ]
[ 0  1  0 ]
[ 0  0  1 ]
```

Another valid example:
```text
A =
[ 1  0  2 ]
[ 0  1  3 ]
[ 0  0  0 ]
```

---

# PART-5: MATRIX RANK

## Independent and Dependent Rows

Independent rows are rows that are linearly independent of the other rows.

Dependent rows are rows that can be expressed as linear combinations of other rows.

Example 1:
```text
A =
[ 1  2 ]
[ 3  4 ]
```

Row 1 = (1, 2)

Row 2 = (3, 4)

Row 2 is not a scalar multiple of Row 1.

Therefore, both rows are independent.

```text
Rank(A) = 2
```

Example 2:
```text
A =
[ 1  2 ]
[ 2  4 ]
```

Row 2 = 2 × Row 1.

Therefore, the rows are dependent.

```text
Rank(A) = 1
```

Example 3:
```text
A =
[ 1  2  3 ]
[ 4  5  6 ]
[ 7  8  9 ]
```

The correct relation is:
```text
Row 3 = 2 × Row 2 - Row 1
```

Therefore, the third row is dependent on the first two rows.

```text
Rank(A) = 2
```

Reminder:
- Independent = Cannot be expressed as a linear combination of the other rows.
- Dependent = At least one row can be expressed as a linear combination of the other rows.

### 46. Rank of Matrix

Definition:

The rank of a matrix is the maximum number of linearly independent rows or columns.

In simple words:

Rank tells us how many rows or columns are linearly independent.

Example 1:
```text
A =
[ 1  2 ]
[ 3  4 ]
```

Explanation:
- Row 1 and Row 2 are independent.
- Neither row is a scalar multiple of the other.

Therefore:
```text
Rank(A) = 2
```

Example 2:
```text
B =
[ 1  2  3 ]
[ 4  5  6 ]
[ 7  8  9 ]
```

The determinant of this matrix is zero.

After row reduction, one row becomes zero.

Therefore:
```text
Rank(B) = 2
```

Note: It is NOT correct to say that the second row is a linear combination of the first row.

The correct relation is:
```text
Row 3 = 2 × Row 2 - Row 1
```

Example 3:
```text
C =
[ 1  2  3 ]
[ 0  4  5 ]
[ 0  0  6 ]
```

This is an upper triangular matrix.

All diagonal elements are non-zero.

Therefore:
```text
Rank(C) = 3
```

### 47. Rank Using Row Reduction

Given matrix:
```text
A =
[ 1  2  3 ]
[ 4  5  6 ]
[ 7  8  9 ]
```

Step 1:
```text
R₂ → R₂ - 4R₁
```

Calculation:
```text
R₂ = [4  5  6] - 4[1  2  3]

   = [4  5  6] - [4  8  12]

   = [0  -3  -6]
```

Step 2:
```text
R₃ → R₃ - 7R₁
```

Calculation:
```text
R₃ = [7  8  9] - 7[1  2  3]

   = [7  8  9] - [7  14  21]

   = [0  -6  -12]
```

New matrix:
```text
[ 1   2    3 ]
[ 0  -3   -6 ]
[ 0  -6  -12 ]
```

Step 3:
```text
R₃ → R₃ - 2R₂
```

Calculation:
```text
R₃ = [0  -6  -12] - 2[0  -3  -6]

   = [0  -6  -12] - [0  -6  -12]

   = [0  0  0]
```

Final matrix:
```text
[ 1   2   3 ]
[ 0  -3  -6 ]
[ 0   0   0 ]
```

Number of non-zero rows = 2.

Therefore:
```text
Rank(A) = 2
```

### 48. Rank Using Determinant and Minors

Given matrix:
```text
A =
[ 1  2  3 ]
[ 4  5  6 ]
[ 7  8  9 ]
```

Step 1: Find the determinant.
```text
det(A) = 1(5×9 - 6×8)
       - 2(4×9 - 6×7)
       + 3(4×8 - 5×7)

       = 1(45 - 48)
       - 2(36 - 42)
       + 3(32 - 35)

       = -3 + 12 - 9

       = 0
```

Since det(A) = 0, the matrix is not full rank.

However, det(A) = 0 does NOT always mean Rank = 2.

Step 2: Check a 2 × 2 minor.

For example, using the first two rows and first two columns:
```text
[ 1  2 ]
[ 4  5 ]
```

Its determinant:
```text
(1×5) - (2×4)
= 5 - 8
= -3
```

Since this minor is non-zero, rank is at least 2.

Since the 3 × 3 determinant is zero, rank is less than 3.

Therefore:
```text
Rank(A) = 2
```

Important Exam Rules:

For a 2 × 2 matrix:
- If det(A) ≠ 0 → Rank = 2.
- If det(A) = 0 and A is not the zero matrix → Rank = 1.
- If all elements are zero → Rank = 0.

For a 3 × 3 matrix:
- If det(A) ≠ 0 → Rank = 3.
- If det(A) = 0 → Check 2 × 2 minors or use row reduction.
- If all 2 × 2 minors are zero but at least one element is non-zero → Rank = 1.
- If all elements are zero → Rank = 0.

Always remember:
```text
Rank = Number of non-zero rows
       after converting the matrix into REF.
```

---

# PART-6: TYPES OF LINEAR EQUATIONS

### 49. System of Linear Equations

A system of linear equations is a set of two or more linear equations involving the same set of variables.

General form:
```text
a₁₁x₁ + a₁₂x₂ + ... + a₁ₙxₙ = b₁

a₂₁x₁ + a₂₂x₂ + ... + a₂ₙxₙ = b₂

...

aₘ₁x₁ + aₘ₂x₂ + ... + aₘₙxₙ = bₘ
```

Example:
```text
x + 2y + 3z = 6

4x + 5y + 6z = 15

7x + 8y + 9z = 24
```

Coefficient Matrix:
```text
A =
[ 1  2  3 ]
[ 4  5  6 ]
[ 7  8  9 ]
```

Variable Matrix:
```text
X =

[ x ]
[ y ]
[ z ]
```

Constant Matrix:
```text
B =

[  6 ]
[ 15 ]
[ 24 ]
```

Matrix Form:
```text
AX = B
```

### 50. Matrix Representation

A matrix representation of a system of linear equations is a way to express the system in matrix form.

Example:
```text
x + 2y + 3z = 6

4x + 5y + 6z = 15

7x + 8y + 9z = 24
```

Matrix form:
```text
[ 1  2  3 ] [ x ]   [  6 ]
[ 4  5  6 ] [ y ] = [ 15 ]
[ 7  8  9 ] [ z ]   [ 24 ]
```

```text
AX = B
```

Where:
- A = Coefficient matrix
- X = Variable matrix
- B = Constant matrix

### 51. Gaussian Elimination

Gaussian Elimination is a method for solving systems of linear equations by using elementary row operations to transform an augmented matrix into Row Echelon Form (REF).

#### System of Linear Equations

```text
x + 2y       = -1

3x + 4y + z  =  2

-2x + 3y + 2z = 5
```

#### Augmented Matrix

```text
[  1   2   0 | -1 ]
[  3   4   1 |  2 ]
[ -2   3   2 |  5 ]
```

#### Step 1: Eliminate the elements below the first pivot.

First pivot = 1.

Make 3 equal to 0.

Row operation:
```text
R₂ → R₂ - 3R₁
```

Calculation:
```text
R₂ = [3  4  1  2] - 3[1  2  0  -1]

   = [3  4  1  2] - [3  6  0  -3]

   = [0  -2  1  5]
```

Make -2 equal to 0 in the third row.

Row operation:
```text
R₃ → R₃ + 2R₁
```

Calculation:
```text
R₃ = [-2  3  2  5] + 2[1  2  0  -1]

   = [-2  3  2  5] + [2  4  0  -2]

   = [0  7  2  3]
```

The matrix becomes:
```text
[ 1   2   0  | -1 ]
[ 0  -2   1  |  5 ]
[ 0   7   2  |  3 ]
```

#### Step 2: Eliminate the element below the second pivot.

Second pivot = -2.

Make 7 equal to 0.

Row operation:
```text
R₃ → R₃ + 3.5R₂
```

Calculation:
```text
R₃ = [0  7  2  3] + (3.5)[0  -2  1  5]

   = [0  7  2  3] + [0  -7  3.5  17.5]

   = [0  0  5.5  20.5]
```

Final Row Echelon Form:
```text
[ 1   2     0    | -1   ]
[ 0  -2     1    |  5   ]
[ 0   0    5.5  | 20.5 ]
```

#### Step 3: Back Substitution

Third row:
```text
5.5z = 20.5

11z = 41

z = 3.727272...
```

Second row:
```text
-2y + z = 5

-2y + 3.727272... = 5

-2y = 5 - 3.727272...

-2y = 1.272727...

y = -0.636363...
```

First row:
```text
x + 2y = -1

x + 2(-0.636363...) = -1

x - 1.272727... = -1

x = -1 + 1.272727...

x = 0.272727...
```

#### Final Answer

```text
x = 0.272727...

y = -0.636363...

z = 3.727272...
```

This is called Row Echelon Form (REF).

Purpose:

Gaussian Elimination uses elementary row operations to transform an augmented matrix into REF, making it easier to solve a system of linear equations using back substitution.

### 52. Gauss-Jordan Elimination

Gauss-Jordan Elimination is a method for solving systems of linear equations by transforming an augmented matrix into Reduced Row Echelon Form (RREF).

Example:
```text
[ 1  2  3 |  6 ]
[ 4  5  6 | 15 ]
[ 7  8  9 | 24 ]
```

After Gauss-Jordan Elimination:
```text
[ 1  0  -1 | 0 ]
[ 0  1   2 | 3 ]
[ 0  0   0 | 0 ]
```

This is called Reduced Row Echelon Form (RREF).

Solution:
```text
x - z = 0

y + 2z = 3
```

Let:
```text
z = t
```

Then:
```text
x = t

y = 3 - 2t

z = t
```

Hence, the system has infinitely many solutions.

### 53. LU Decomposition

LU decomposition is a method for expressing a square matrix as the product of a lower triangular matrix and an upper triangular matrix.

Formula:
```text
A = LU
```

Where:
- L = Lower triangular matrix
- U = Upper triangular matrix

Example:
```text
A =
[ 2  1 ]
[ 4  3 ]
```

```text
L =
[ 1  0 ]
[ 2  1 ]
```

```text
U =
[ 2  1 ]
[ 0  1 ]
```

Verification:
```text
LU =
[ 1  0 ] [ 2  1 ]
[ 2  1 ] [ 0  1 ]

   =
[ 2  1 ]
[ 4  3 ]

   = A
```

Therefore, A = LU.

Note: Some matrices require row pivoting, in which case the decomposition is commonly written as PA = LU.

### 54. Characteristic Equation

A characteristic equation is used to find the eigenvalues of a square matrix.

Formula:
```text
det(A - λI) = 0
```

Where:
- A = Given square matrix
- λ = Eigenvalue
- I = Identity matrix

Eigenvalues are the roots of the characteristic equation.

An eigenvector is a non-zero vector satisfying:
```text
Av = λv
```

To find an eigenvector:
```text
(A - λI)v = 0
```

Example:
```text
A =
[ 2  1 ]
[ 1  2 ]
```

Step 1: Identity matrix
```text
I =
[ 1  0 ]
[ 0  1 ]
```

Step 2: Calculate A - λI.
```text
A - λI =

[ 2  1 ] - [ λ  0 ]
[ 1  2 ]   [ 0  λ ]

=
[ 2-λ   1  ]
[  1   2-λ ]
```

Step 3: Calculate the determinant.
```text
det(A - λI) = (2-λ)(2-λ) - (1×1)

            = (2-λ)² - 1

            = 4 - 4λ + λ² - 1

            = λ² - 4λ + 3
```

Step 4: Characteristic equation.
```text
λ² - 4λ + 3 = 0
```

Step 5: Factorize.
```text
(λ - 1)(λ - 3) = 0
```

Eigenvalues:
```text
λ = 1

λ = 3
```

Final Answer:
```text
Characteristic Equation = λ² - 4λ + 3 = 0

Eigenvalues = 1, 3
```

Note: Another common convention is p(λ) = det(λI - A). Both conventions give the same eigenvalues.

### 55. Homogeneous System of Linear Equations

Definition:

A system of linear equations is called a homogeneous system if all constant terms are zero.

Matrix Form:
```text
AX = 0
```

Example:
```text
x + 2y = 0

3x + 4y = 0
```

Coefficient Matrix:
```text
A =
[ 1  2 ]
[ 3  4 ]
```

Variable Matrix:
```text
X =

[ x ]
[ y ]
```

Constant Matrix:
```text
B =

[ 0 ]
[ 0 ]
```

Therefore:
```text
AX = 0
```

Solution:

Every homogeneous system has at least one solution called the trivial solution.

Trivial Solution:
```text
x = 0

y = 0
```

A non-trivial solution exists if:
```text
rank(A) < Number of variables
```

For a square matrix, a non-trivial solution exists if:
```text
det(A) = 0
```

If det(A) ≠ 0, only the trivial solution exists.

### 56. Non-Homogeneous System of Linear Equations

Definition:

A system of linear equations is called a non-homogeneous system if at least one constant term is non-zero.

Matrix Form:
```text
AX = B
```

Example:
```text
x + 2y = 5

3x + 4y = 7
```

Coefficient Matrix:
```text
A =
[ 1  2 ]
[ 3  4 ]
```

Variable Matrix:
```text
X =

[ x ]
[ y ]
```

Constant Matrix:
```text
B =

[ 5 ]
[ 7 ]
```

Therefore:
```text
AX = B
```

Possible solutions:

1. Unique Solution

If:
```text
rank(A) = rank([A|B]) = Number of variables
```

2. Infinitely Many Solutions

If:
```text
rank(A) = rank([A|B]) < Number of variables
```

3. No Solution (Inconsistent System)

If:
```text
rank(A) ≠ rank([A|B])
```

Summary:
```text
Homogeneous:
AX = 0

Non-Homogeneous:
AX = B, where at least one entry of B is non-zero
```

### 57. Eigenvalue

An eigenvalue is a scalar λ such that:
```text
Av = λv
```

For some non-zero vector v.

Eigenvalues are the roots of the characteristic equation:
```text
det(A - λI) = 0
```

Example: Verify that v is an eigenvector.

Given:
```text
A =
[  3   2 ]
[ -1   0 ]

v =
[  2 ]
[ -1 ]

λ = 2
```

Verify:
```text
Av = λv
```

Step 1: Find Av.
```text
[ 3   2 ] [  2 ]
[ -1  0 ] [ -1 ]
```

```text
Av =
[ (3×2)+(2×-1) ]
[ (-1×2)+(0×-1) ]

=
[ 6 - 2 ]
[ -2 + 0 ]

=
[  4 ]
[ -2 ]
```

Step 2: Find λv.
```text
2 ×

[  2 ]
[ -1 ]

=

[  4 ]
[ -2 ]
```

Since:
```text
Av = λv
```

Therefore, λ = 2 is an eigenvalue and v is a corresponding eigenvector.

### 58. Eigenvector

An eigenvector is a non-zero vector v that satisfies:
```text
Av = λv
```

Or equivalently:
```text
(A - λI)v = 0
```

Where:
- A = Square matrix
- λ = Eigenvalue
- v = Eigenvector
- v ≠ 0

Example:
```text
A =
[ 2  1 ]
[ 1  2 ]
```

Eigenvalues:
```text
λ = 1, 3
```

For λ = 3:
```text
(A - 3I)v = 0

[ -1   1 ] [ x ] = [ 0 ]
[  1  -1 ] [ y ]   [ 0 ]
```

This gives:
```text
x = y
```

One eigenvector is:
```text
v =
[ 1 ]
[ 1 ]
```

For λ = 1:
```text
(A - I)v = 0

[ 1  1 ] [ x ] = [ 0 ]
[ 1  1 ] [ y ]   [ 0 ]
```

This gives:
```text
x = -y
```

One eigenvector is:
```text
v =
[  1 ]
[ -1 ]
```

Summary:

Characteristic equation:
```text
det(A - λI) = 0
```

Eigenvalues:
```text
Roots of the characteristic equation.
```

Eigenvector:
```text
Non-zero vector satisfying Av = λv.
```

To find an eigenvector:
1. Find the eigenvalues using det(A - λI) = 0.
2. Solve (A - λI)v = 0 for each eigenvalue.

Note: Any non-zero scalar multiple of an eigenvector is also an eigenvector corresponding to the same eigenvalue.

### 59. Characteristic Polynomial

The characteristic polynomial of a square matrix is the polynomial obtained from its characteristic determinant.

One common convention:
```text
p(λ) = det(λI - A)
```

Another convention:
```text
p(λ) = det(A - λI)
```

Both conventions have the same eigenvalues as roots.

### 60. Diagonalization

Diagonalization is the process of expressing a square matrix as:
```text
A = PDP⁻¹
```

Where:
- P = Matrix whose columns are linearly independent eigenvectors of A.
- D = Diagonal matrix containing the corresponding eigenvalues.

A matrix is diagonalizable if it has enough linearly independent eigenvectors to form P.

### 61. Positive Definite Matrix

A real symmetric matrix A is positive definite if:
```text
xᵀAx > 0
```

For every non-zero vector x.

Equivalent conditions:
- All eigenvalues of A are positive.
- All leading principal minors are positive (Sylvester's criterion).

### 62. Sparse Matrix

A sparse matrix is a matrix in which most of the elements are zero.

### 63. Dense Matrix

A dense matrix is a matrix in which most of the elements are non-zero.

### 64. Block Matrix

A block matrix is a matrix that is partitioned into smaller submatrices called blocks.

Example:
```text
A =
[ A₁₁  A₁₂ ]
[ A₂₁  A₂₂ ]
```

---

# PART-7: ADVANCED LINEAR ALGEBRA

### 65. Vector Space

A vector space (or linear space) is a set of objects called vectors that can be added together and multiplied by scalars while satisfying the vector space axioms.

Examples:
- R²
- R³
- The set of all real numbers R
- Polynomial spaces
- Matrix spaces of a fixed dimension

Properties:
- Closure under addition: If u and v are in V, then u + v is in V.
- Closure under scalar multiplication: If u is in V and c is a scalar, then cu is in V.
- Commutativity: u + v = v + u.
- Associativity: (u + v) + w = u + (v + w).
- Additive identity: There exists a zero vector 0 such that u + 0 = u.
- Additive inverse: For every u, there exists -u such that u + (-u) = 0.
- Distributivity: c(u + v) = cu + cv.
- Scalar distributivity: (c + d)u = cu + du.
- Associativity of scalar multiplication: (cd)u = c(du).
- Multiplicative identity: 1u = u.

### 66. Basis

A basis of a vector space V is a set of vectors that:

- Spans V: Every vector in V can be written as a linear combination of the basis vectors.
- Is linearly independent: No vector in the set can be written as a linear combination of the others.

### 67. Dimension

The dimension of a vector space is the number of vectors in any basis for that space.

Example:
```text
dim(R²) = 2

dim(R³) = 3
```

### 68. Linear Independence

A set of vectors is linearly independent if the equation:
```text
c₁v₁ + c₂v₂ + ... + cₙvₙ = 0
```

Has only the trivial solution:
```text
c₁ = c₂ = ... = cₙ = 0
```

### 69. Orthogonality

Two vectors are orthogonal if their dot product is zero.

Formula:
```text
u · v = 0
```

Example:
```text
u = [1, 0]

v = [0, 1]

u · v = (1×0) + (0×1) = 0
```

Therefore, u and v are orthogonal.

### 70. Orthogonal Projection

Orthogonal projection is a linear transformation that maps a vector to its closest point in a subspace.

Projection of v onto a non-zero vector u:
```text
projᵤ(v) = ((v · u)/(u · u))u
```

If Q contains an orthonormal basis for a subspace as its columns, the projection matrix is:
```text
P = QQᵀ
```

And the projected vector is:
```text
Pv = QQᵀv
```

### 71. Gram-Schmidt Process

The Gram-Schmidt process is a method for constructing an orthogonal or orthonormal basis from a given linearly independent set of vectors.

Steps:
1. Start with the given independent vectors.
2. Subtract projections onto previously constructed orthonormal vectors.
3. Normalize each resulting vector.

Formula:
```text
u₁ = v₁

e₁ = u₁ / ||u₁||

u₂ = v₂ - (v₂ · e₁)e₁

e₂ = u₂ / ||u₂||
```

General formula:
```text
uₖ = vₖ - Σ[(vₖ · eⱼ)eⱼ], for j = 1 to k-1

eₖ = uₖ / ||uₖ||
```

### 72. QR Decomposition

QR decomposition is a factorization of a matrix into the product of an orthogonal (or orthonormal-column) matrix Q and an upper triangular matrix R.

Formula:
```text
A = QR
```

Where:
- Q = Matrix with orthonormal columns.
- R = Upper triangular matrix.

### 73. Singular Value Decomposition (SVD)

Singular Value Decomposition is a factorization of a matrix into three matrices.

Formula:
```text
A = UΣVᵀ
```

Where:
- U = Matrix of left singular vectors.
- Σ = Diagonal matrix of singular values.
- V = Matrix of right singular vectors.

SVD works for rectangular as well as square matrices.

### 74. Spectral Decomposition

Spectral decomposition expresses a real symmetric matrix as:
```text
A = QΛQᵀ
```

Where:
- Q = Orthogonal matrix containing eigenvectors.
- Λ = Diagonal matrix containing eigenvalues.

This decomposition applies to real symmetric matrices.

---

# PART-8: NUMERICAL MATRIX

### 75. Iterative Method

An iterative method is a method for solving a problem through repeated application of a procedure or formula.

It starts with an initial approximation and repeatedly updates the result.

### 76. Power Method

The Power Method is an iterative method for estimating the dominant eigenvalue and its corresponding eigenvector of a matrix.

The dominant eigenvalue is generally the eigenvalue with the largest absolute value.

### 77. Jacobi Method

The Jacobi Eigenvalue Method is an iterative method used to find the eigenvalues and eigenvectors of a real symmetric matrix.

Note: The Jacobi Eigenvalue Method is different from the Jacobi Iterative Method used to solve linear systems.

### 78. Gauss-Seidel Method

The Gauss-Seidel Method is an iterative method for solving a system of linear equations.

It uses the latest available values during each iteration.

### 79. Numerical Stability

Numerical stability is a property of an algorithm that ensures small computational errors do not produce uncontrolled errors in the final result.

A numerically stable algorithm generally controls the effect of rounding errors and small perturbations.

---

# PART-9: MATRIX IN PROGRAMMING

### 80. Array vs Matrix

Array:
An array is a data structure that stores elements in an indexed collection.

Matrix:
A matrix is a two-dimensional rectangular arrangement of elements.

Important differences:
- A one-dimensional array has one index.
- A two-dimensional array uses two indices.
- A mathematical matrix has rows and columns.
- In Python, nested lists can represent matrices.
- NumPy ndarray supports multidimensional numerical arrays.

### 81. NumPy Matrix

NumPy is a Python library used for numerical computing and multidimensional arrays.

Example:
```python
import numpy as np

A = np.array([
    [1, 2],
    [3, 4]
])

print(A)
print(A.shape)
```

Output:
```text
[[1 2]
 [3 4]]

(2, 2)
```

Note: Prefer NumPy ndarray over the older np.matrix class.

### 82. Matrix in Python

A matrix can be represented using a nested list.

Example:
```python
A = [
    [1, 2, 3],
    [4, 5, 6],
    [7, 8, 9]
]

print(A[0][1])

# Output: 2
```

Python uses zero-based indexing.

### 83. Matrix in C

In C, a matrix can be represented using a two-dimensional array.

Example:
```c
#include <stdio.h>

int main() {
    int A[2][2] = {
        {1, 2},
        {3, 4}
    };

    printf("%d\n", A[0][1]);

    return 0;
}
```

Output:
```text
2
```

### 84. Matrix in C++

In C++, a matrix can be represented using a two-dimensional array or a nested vector.

Example:
```cpp
#include <iostream>
#include <vector>
using namespace std;

int main() {
    vector<vector<int>> A = {
        {1, 2},
        {3, 4}
    };

    cout << A[0][1] << endl;

    return 0;
}
```

Output:
```text
2
```

### 85. Matrix in Java

In Java, a matrix can be represented using a two-dimensional array.

Example:
```java
public class Main {
    public static void main(String[] args) {
        int[][] A = {
            {1, 2},
            {3, 4}
        };

        System.out.println(A[0][1]);
    }
}
```

Output:
```text
2
```

### 86. Matrix in Kotlin

In Kotlin, a matrix can be represented using nested arrays or lists.

Example:
```kotlin
fun main() {
    val A = arrayOf(
        intArrayOf(1, 2),
        intArrayOf(3, 4)
    )

    println(A[0][1])
}
```

Output:
```text
2
```

### 87. Matrix Time Complexity

For standard dense matrix operations:

| Operation | Time Complexity |
|---|---|
| Matrix Addition | O(mn) |
| Matrix Subtraction | O(mn) |
| Scalar Multiplication | O(mn) |
| Matrix Transpose | O(mn) |
| Matrix × Vector | O(n²), for n × n |
| Matrix × Matrix | O(n³), for standard n × n multiplication |
| Gaussian Elimination | O(n³) |
| Matrix Inversion | O(n³) |
| Determinant using elimination | O(n³) |
| Matrix Storage | O(mn) |

Note:
- m = Number of rows.
- n = Number of columns.
- Advanced matrix multiplication algorithms can improve on the standard O(n³) complexity.
- Complexity depends on the algorithm and matrix structure.

---

# PART-10: MATRIX IN MACHINE LEARNING

### 88. Feature Matrix

A feature matrix stores dataset information in rows and columns.

- Rows represent samples or observations.
- Columns represent features.

Example:
```text
X =
[ Age  Salary  Experience ]
[ 22   20000   1          ]
[ 25   30000   3          ]
[ 30   50000   6          ]
```

### 89. Covariance Matrix

A covariance matrix represents the covariance between pairs of variables or features.

It is used to understand how different features vary together.

Applications:
- Statistics
- Data analysis
- Principal Component Analysis (PCA)

### 90. Weight Matrix

A weight matrix contains trainable parameters in machine learning and neural networks.

It is used to transform input data into output values.

Example:
```text
Z = XW
```

Where:
- X = Input matrix
- W = Weight matrix
- Z = Output before adding bias or applying activation

### 91. Transformation Matrix

A transformation matrix is a matrix used to transform vectors or coordinates.

Common transformations:
- Rotation
- Scaling
- Reflection
- Shearing

### 92. PCA (Principal Component Analysis)

PCA is a dimensionality reduction technique used to reduce the number of features while retaining as much variance as possible.

It uses the covariance structure or SVD of centered data to find principal components.

Applications:
- Feature reduction
- Data visualization
- Noise reduction
- Data compression

### 93. Neural Network Matrix

Neural networks use matrices for weights and vectors or matrices for biases and activations.

A common layer operation is:
```text
Z = XW + b
```

Where:
- X = Input matrix
- W = Weight matrix
- b = Bias
- Z = Linear transformation output

The dimensions depend on the chosen row/column convention.

### 94. Embedding Matrix

An embedding matrix maps discrete items such as words, tokens, or IDs to dense numerical vectors.

Applications:
- Natural Language Processing
- Recommendation Systems
- Deep Learning
- Representation Learning

### 95. Recommendation Matrix

A recommendation matrix represents interactions between users and items.

Example:
```text
          Item1  Item2  Item3

User1       5      3      0
User2       4      0      2
User3       0      5      4
```

Note: Zero may represent a missing or unobserved interaction, not necessarily a real rating of zero.

---

# PART-11: IMPORTANT THEOREMS

### 96. Cayley-Hamilton Theorem

The Cayley-Hamilton Theorem states that every square matrix satisfies its own characteristic polynomial.

If:
```text
p(λ) = det(λI - A)
```

Then:
```text
p(A) = 0
```

Where 0 is the zero matrix of the same order as A.

Applications:
- Matrix powers
- Matrix inverse calculations
- Linear algebra proofs

### 97. Rank-Nullity Theorem

The Rank-Nullity Theorem states:

```text
rank(A) + nullity(A) = n
```

Where:
- n = Number of columns of A.
- Rank = Dimension of the column space.
- Nullity = Dimension of the null space.

### 98. Invertible Matrix Theorem

For an n × n square matrix A, the following statements are equivalent:

1. A is invertible.
2. det(A) ≠ 0.
3. rank(A) = n.
4. A has n pivot positions.
5. The equation AX = 0 has only the trivial solution.
6. The columns of A are linearly independent.
7. The columns of A span Rⁿ.
8. The columns of A form a basis for Rⁿ.
9. AX = B has a unique solution for every B in Rⁿ.
10. A can be expressed as a product of elementary matrices.

### 99. Spectral Theorem

The Spectral Theorem states that every real symmetric matrix can be orthogonally diagonalized.

Formula:
```text
A = QΛQᵀ
```

Where:
- Q = Orthogonal matrix containing eigenvectors.
- Λ = Diagonal matrix containing real eigenvalues.
- QᵀQ = QQᵀ = I.
---

# END OF MATRIX ROADMAP