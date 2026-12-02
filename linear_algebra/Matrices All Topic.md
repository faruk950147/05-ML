# MATRIX — ALL TOPICS (Complete Roadmap)

# PART-1 : INTRODUCTION


1. Matrix is a square or rectangular array of numbers in rows and columns.

2. Dimension of Matrix is the number of rows and columns in a matrix, denoted as m × n.

3. Element of Matrix is each individual item in a matrix, denoted as aᵢⱼ.

4. Matrix Notation is the way to represent a matrix, denoted as A or [aᵢⱼ].

Types of Matrix:
5. Row Matrix
     A matrix with only one row, denoted as 1 × n.
     A = [a₁, a₂, ..., aₙ]
	 A = [2, 4, 6]
6. Column Matrix
     A matrix with only one column, denoted as m × 1.

     A = [
          a₁
          a₂
          ⋮
          aₘ
     ]

     A = [
          2
          5
          8
     ]

7. Rectangular Matrix
     A matrix with different number of rows and columns, denoted as m × n where m ≠ n.
     A = [aᵢⱼ]ₘₓₙ
	 A = [1  2  3
		  4  5  6]

8. Square Matrix
     A matrix with equal number of rows and columns, denoted as n × n.
     A = [aᵢⱼ]ₙₓₙ
	 A = [1  2
		  3  4]

9. Zero (Null) Matrix
     A matrix with all elements equal to zero, denoted as O or 0.
     O = [0]ₘₓₙ
     O = [
          0, 0, 0
          0, 0, 0
          0, 0, 0
          ]


10. Diagonal Matrix
     A square matrix with all non-diagonal elements equal to zero, denoted as D.
     D = [dᵢⱼ]ₙₓₙ where dᵢⱼ = 0 for i ≠ j.
     D = [
          d₁, 0, 0
          0, d₂, 0
          0, 0, d₃
          ]
		D = [2  0  0
			 0  3  0
			 0  0  4]
     
11. Scalar Matrix
     A diagonal matrix with all diagonal elements equal to a scalar k, denoted as kI.
     kI = [kδᵢⱼ]ₙₓₙ where δᵢⱼ is the Kronecker delta.
     kI = [
          k, 0, 0
          0, k, 0
          0, 0, k
          ]
	  kI = [5  0  0
			0  5  0
			0  0  5]
     
12. Identity (Unit) Matrix
     A scalar matrix with all diagonal elements equal to 1, denoted as I.
     I = [δᵢⱼ]ₙₓₙ where δᵢⱼ is the Kronecker delta.
     I = [
          1, 0, 0
          0, 1, 0
          0, 0, 1
          ]
     
13. Upper Triangular Matrix:
     is a square matrix where all the elements below the main diagonal are zero.
     U = [
          1, 2, 3
          0, 4, 5
          0, 0, 6
     ]     

14. Lower Triangular Matrix:
     is a square matrix where all the elements above the main diagonal are zero.
     L = [
          1, 0, 0
          2, 3, 0
          4, 5, 6
     ]     

15. Singular Matrix:
     A square matrix that does not have an inverse.
     det(A) = 0
     A = [
          1, 2
          2, 4
          ]
     det(A) = 1*4 - 2*2 = 0

16. Non-Singular Matrix:
     A square matrix that has an inverse.
     det(A) ≠ 0
     A = [
          1, 2
          3, 4
          ]
     det(A) = 1*4 - 2*3 = -2 ≠ 0


17. Symmetric Matrix:
     A square matrix that is equal to its transpose.
     A = Aᵀ
     A = [
          1, 2, 3
          2, 4, 5
          3, 5, 6
          ]

     Aᵀ = [
          1, 2, 3
          2, 4, 5
          3, 5, 6
          ]

     A = Aᵀ

18. Skew Symmetric Matrix:
     A square matrix that is equal to the negative of its transpose.
     A = -Aᵀ
     A = [
          0, 1, 2
          -1, 0, 3
          -2, -3, 0
          ]

     Aᵀ = [
          0, -1, -2
          1, 0, -3
          2, 3, 0
          ]

     A = -Aᵀ

19. Orthogonal Matrix:
     A square matrix whose transpose is equal to its inverse.

     Aᵀ = A⁻¹

     or equivalently,

     AᵀA = AAᵀ = I

     A = [
          cos(θ), -sin(θ)
          sin(θ),  cos(θ)
     ]

     Aᵀ = [
          cos(θ),  sin(θ)
          -sin(θ),  cos(θ)
          ]

     AᵀA = I


# PART-2 : BASIC OPERATIONS


20. Matrix Equality
     Two matrices are equal if they have the same dimensions and corresponding elements are equal.
     A = B if and only if aᵢⱼ = bᵢⱼ for all i and j.
     A = [
          1, 2
          3, 4
          ]
     B = [
          1, 2
          3, 4
          ]
     A = B

21. Matrix Addition
     Matrix addition is defined for two matrices of the same dimensions.
     A + B = [
          a₁₁ + b₁₁, a₁₂ + b₁₂
          a₂₁ + b₂₁, a₂₂ + b₂₂
          ]
     A = [
          1, 2
          3, 4
          ]
     B = [
          5, 6
          7, 8
          ]
     A + B = [
          6, 8
          10, 12
          ]

22. Matrix Subtraction
     Matrix subtraction is defined for two matrices of the same dimensions.
     A - B = [
          a₁₁ - b₁₁, a₁₂ - b₁₂
          a₂₁ - b₂₁, a₂₂ - b₂₂
          ]
     A = [
          1, 2
          3, 4
          ]
     B = [
          5, 6
          7, 8
          ]
     A - B = [
          -4, -4
          -4, -4
          ]

23. Scalar Multiplication
     Scalar multiplication is defined for a matrix and a scalar.
     kA = [
          ka₁₁, ka₁₂
          ka₂₁, ka₂₂
          ]
     k = 2
     A = [
          1, 2
          3, 4
          ]
     kA = [
          2, 4
          6, 8
          ]

24. Matrix Multiplication
     Matrix multiplication is defined for two matrices where the number of columns in the first matrix equals the number of rows in the second matrix.
     If A is an m * n matrix and B is an n * p matrix,
     then AB is defined and the resulting matrix is of order m * p.
     
     A * B = [
          a₁₁*b₁₁ + a₁₂*b₂₁, a₁₁*b₁₂ + a₁₂*b₂₂
          a₂₁*b₁₁ + a₂₂*b₂₁, a₂₁*b₁₂ + a₂₂*b₂₂
          ]
     A = [
          1, 2
          3, 4
          ]
     B = [
          5, 6
          7, 8
          ]
     A * B = [
          1*5 + 2*7, 1*6 + 2*8
          3*5 + 4*7, 3*6 + 4*8
          ]
     A * B = [
          19, 22
          43, 50
          ]

25. Transpose of Matrix
     The transpose of a matrix is obtained by swapping rows with columns.
     Aᵀ = [
          a₁₁, a₂₁
          a₁₂, a₂₂
          ]
     A = [
          1, 2
          3, 4
          ]
     Aᵀ = [
          1, 3
          2, 4
          ]

26. Properties of Transpose
     (Aᵀ)ᵀ = A
     (A + B)ᵀ = Aᵀ + Bᵀ
     (kA)ᵀ = kAᵀ
     (AB)ᵀ = BᵀAᵀ

# PART-3 : DETERMINANT


27. Determinant
     The determinant of a square matrix is a scalar value that provides important information about the matrix.
     For a 2x2 matrix:
     [
          a, b
          c, d
     ]
     det(A) = ad - bc
     For a 3x3 matrix:
     det(A) = a(ei - fh) - b(di - fg) + c(dh - eg)
     A = [
          1, 2, 3
          4, 5, 6
          7, 8, 9
          ]
     Each Column Cofactor:
     det(A) = 1*(5*9 - 6*8) - 2*(4*9 - 6*7) + 3*(4*8 - 5*7)
     det(A) = 1*(45 - 48) - 2*(36 - 42) + 3*(32 - 35)
     det(A) = 1*(-3) - 2*(-6) + 3*(-3)
     det(A) = -3 + 12 - 9
     det(A) = 0
     0 that means the matrix is singular (not invertible) inverse matrix does not exist.

28. Determinant Expansion
     The determinant can be expanded along any row or column.
     For a 2x2 matrix:
     det(A) = a₁₁*a₂₂ - a₁₂*a₂₁
     For a 3x3 matrix:
     det(A) = a₁₁*C₁₁ + a₁₂*C₁₂ + a₁₃*C₁₃
     where Cᵢⱼ is the cofactor of element aᵢⱼ.

29. Minor
     The minor of an element is the determinant of the submatrix obtained by deleting the row and column containing that element.
     For a 3x3 matrix:
     M₁₁ = det([
          a₂₂, a₂₃
          a₃₂, a₃₃
          ])
     M₁₂ = det([
          a₂₁, a₂₃
          a₃₁, a₃₃
          ])
     M₁₃ = det([
          a₂₁, a₂₂
          a₃₁, a₃₂
          ])
     A = [
          1, 2, 3
          4, 5, 6
          7, 8, 9
          ]
     M₁₁ = det([
          5, 6
          8, 9
          ])
     M₁₁ = 5*9 - 6*8 = 45 - 48 = -3

30. Cofactor
     The cofactor of an element is its minor multiplied by (-1)^(i+j).

     Formula:
     Cᵢⱼ = (-1)^(i+j) * Mᵢⱼ

     Where:
     Cᵢⱼ = Cofactor of aᵢⱼ
     Mᵢⱼ = Minor of aᵢⱼ
     i = Row number
     j = Column number

     C = [
          a₁₁  a₁₂  a₁₃
          a₂₁  a₂₂  a₂₃
          a₃₁  a₃₂  a₃₃
     ]
     C = [
          1, 2, 3
          4, 5, 6
          7, 8, 9
          ]

     Suppose:
     M₁₁ = -3
     M₁₂ = -6
     M₁₃ = -3

     C₁₁ = (-1)^(1+1) * M₁₁
          = 1 * (-3)
          = -3

     C₁₂ = (-1)^(1+2) * M₁₂
          = -1 * (-6)
          = 6

     C₁₃ = (-1)^(1+3) * M₁₃
          = 1 * (-3)
          = -3

     Cofactor Sign Pattern:

     +   -   +
     -   +   -
     +   -   +

31. Cofactor Matrix
     The cofactor matrix is formed by replacing every element of the matrix with its corresponding cofactor.

     A = [
          1, 2, 3
          0, 4, 5
          1, 0, 6
     ]
     Calculation determinant:
     C11 = 24
     C12 = 5
     C13 = -4
     C21 = -12
     C22 = 3
     C23 = 2
     C31 = -2
     C32 = -5
     C33 = 4
     
     Cofactor Matrix = [
                    24, 5, -4
                    -12, 3, 2
                    -2, -5, 4
                    ]

   


# 32. Adjoint / Adjugate of a Matrix
	The adjoint (or adjugate) of a square matrix is the transpose of its cofactor matrix.

	In simple words:
	- First, calculate the cofactor of every element.
	- Form the cofactor matrix.
	- Then transpose the cofactor matrix.
	- The resulting matrix is called the adjoint matrix.

	## Matrix-Adjoint Formula

	**Formula:**

	adj(A) = Cᵀ

	Where:
	- A = Original matrix
	- C = Cofactor matrix
	- Cᵀ = Transpose of the cofactor matrix
	- adj(A) = Adjoint matrix

	## General Formula for a 2×2 Matrix

	If,

	A = [
		a, b
		c, d
	]

	Then,

	adj(A) = [
		 d, -b
		-c,  a
	]

	**Shortcut:**
	1. Swap the diagonal elements (a and d).
	2. Change the signs of the other two elements (b and c).

	## General Formula for a 3×3 Matrix

	If,

	A = [
		a, b, c
		d, e, f
		g, h, i
	]

	Then,

	adj(A) = [
		ei-fh,  ch-bi,  bf-ce
		fg-di,  ai-cg,  cd-af
		dh-eg,  bg-ah,  ae-bd
	]

	## Example: Calculate the Adjoint of a 3×3 Matrix

	Given,

	A = [
		1, 2, 3
		4, 5, 6
		7, 8, 9
	]

	**Step 1: Calculate the Cofactor Matrix**

	The cofactor formula is:

	Cij = (-1)^(i+j) × Mij

	Where:
	- Mij = Minor of an element.
	- Cij = Cofactor of an element.

	The cofactor matrix is:

	C = [
		-3,   6, -3
		 6, -12,  6
		-3,   6, -3
	]

	**Step 2: Transpose the Cofactor Matrix**

	Transpose means converting rows into columns and columns into rows.

	adj(A) = Cᵀ

	adj(A) = [
		-3,   6, -3
		 6, -12,  6
		-3,   6, -3
	]

	**Final Answer:**

	adj(A) = [
		-3,   6, -3
		 6, -12,  6
		-3,   6, -3
	]

	Note: In this example, the cofactor matrix is symmetric, so its transpose remains unchanged.

	## Important Properties of Adjoint Matrix

	**Property 1:**

	adj(A) = Cᵀ

	**Property 2:**

	A × adj(A) = det(A) × I

	**Property 3:**

	adj(Aᵀ) = [adj(A)]ᵀ

	**Property 4:**

	For an n×n matrix:

	det(adj(A)) = (det(A))^(n-1)

	**Property 5:**

	For an identity matrix:

	adj(I) = I

	## Connection Between Adjoint and Matrix Inverse

	Adjoint is used to calculate the inverse of a square matrix.

	**Matrix Inverse Formula:**

	A⁻¹ = adj(A) / det(A)

	Where:
	- A⁻¹ = Inverse matrix
	- adj(A) = Adjoint matrix
	- det(A) = Determinant of matrix

	**Important Condition:**

	Matrix inverse exists only when:

	det(A) ≠ 0

	If,

	det(A) = 0

	Then the matrix is singular and its inverse does not exist.

	## Difference Between Minor, Cofactor and Adjoint

	| Term | Meaning |
	|---|---|
	| Minor | Determinant after deleting the corresponding row and column |
	| Cofactor | Minor multiplied by (-1)^(i+j) |
	| Cofactor Matrix | Matrix containing all cofactors |
	| Adjoint | Transpose of the cofactor matrix |
	| Inverse | Adjoint divided by determinant |

	## Quick Revision (Exam Preparation)

	- Adjoint = Transpose of Cofactor Matrix.
	- Formula: adj(A) = Cᵀ.
	- Adjoint is defined for square matrices.
	- First calculate the cofactor matrix, then transpose it.
	- Adjoint is used to calculate the inverse of a matrix.
	- Matrix inverse exists only when determinant is non-zero.
	- A × adj(A) = det(A) × I.

	## Important Formulas at a Glance

	adj(A) = Cᵀ

	A × adj(A) = det(A) × I

	A⁻¹ = adj(A) / det(A)

	For a 2×2 matrix:

	adj(A) = [
		 d, -b
		-c,  a
	]

	**Remember:**

	Cofactor Matrix → Transpose → Adjoint Matrix → Divide by Determinant → Inverse Matrix.


33. Determinant Properties
     det(A) = det(Aᵀ)
     det(AB) = det(A) * det(B)
     det(kA) = kⁿ * det(A) for an n×n matrix
     det(A⁻¹) = 1/det(A)
     A = [
          1, 2, 3
          4, 5, 6
          7, 8, 9
          ]
     det(A) = 1*(5*9 - 6*8) - 2*(4*9 - 6*7) + 3*(4*8 - 5*7)
     det(A) = 1*(45 - 48) - 2*(36 - 42) + 3*(32 - 35)
     det(A) = 1*(-3) - 2*(-6) + 3*(-3)
     det(A) = -3 + 12 - 9 = 0

     B = [
          1, 2
          3, 4
          ]
     det(B) = 1*4 - 2*3 = 4 - 6 = -2

34. Laplace Expansion
     A Laplace expansion (also known as cofactor expansion) 
     is a method for computing the determinant of a matrix by expanding along a row or column.

     A = [
          1, 2, 3
          4, 5, 6
          7, 8, 9
          ]
     det(A) = 1 * det([
          5, 6
          8, 9
          ]) - 2 * det([
          4, 6
          7, 9
          ]) + 3 * det([
          4, 5
          7, 8
          ])
     det(A) = 1 * (5*9 - 6*8) - 2 * (4*9 - 6*7) + 3 * (4*8 - 5*7)
     det(A) = 1 * (45 - 48) - 2 * (36 - 42) + 3 * (32 - 35)
     det(A) = 1 * (-3) - 2 * (-6) + 3 * (-3)
     det(A) = -3 + 12 - 9 = 0

35. Cramer's Rule
     A method for solving systems of linear equations using determinants.
     For a system AX = B,

     xᵢ = det(Aᵢ) / det(A)

     where Aᵢ is obtained by replacing the i-th column of A with B.

     x + y = 5
     2x + 3y = 8

     A = [
          1, 1
          2, 3
     ]

     B = [
          5
          8
     ]

     det(A) = 1

     A₁ = [
          5, 1
          8, 3
          ]

     det(A₁) = 7

     A₂ = [
          1, 5
          2, 8
          ]

     det(A₂) = -2

     x = det(A₁)/det(A) = 7

     y = det(A₂)/det(A) = -2



# PART-4 : MATRIX INVERSE


     36. INVERSE OF MATRIX

     The inverse of a matrix A is a matrix A⁻¹ such that:

     A × A⁻¹ = I

     Where I is the Identity Matrix.

     # Matrix Inverse: A × A⁻¹ = I

     Given Matrix:

               [ 1   2 ]
     A =       [ 3   4 ]

     Step 1: General Inverse Matrix Formula

     For a 2 × 2 matrix,

               [ a   b ]
     A =       [ c   d ]

     The general inverse formula is:

                    1             [  d   -b ]
     A⁻¹ =       -------------  ×    [ -c    a ]
               (ad - bc)

     Where,

     det(A) = ad - bc

     And,

     A⁻¹ = (1/det(A)) × adj(A)

     Step 2: Find the Determinant

     det(A) = (1 × 4) - (2 × 3)

          = 4 - 6

          = -2

     Since det(A) ≠ 0, the inverse exists.

     Step 3: Find the Adjoint Matrix

     For,

               [ 1   2 ]
     A =       [ 3   4 ]

     Using the formula:

               [  d   -b ]
     adj(A) =  [ -c    a ]

     Therefore,

               [  4   -2 ]
     adj(A) =  [ -3    1 ]

     Step 4: Apply the Inverse Matrix Formula

     A⁻¹ = (1/det(A)) × adj(A)

               1             [  4   -2 ]
     A⁻¹ =  -----      ×     [ -3    1 ]
          -2

     Step 5: Divide Each Element by -2

               [  4/(-2)   -2/(-2) ]
     A⁻¹ =     [ -3/(-2)    1/(-2) ]

     Now, calculate:

     1.  4 ÷ (-2)  = -2
     2. -2 ÷ (-2)  =  1
     3. -3 ÷ (-2)  =  3/2
     4.  1 ÷ (-2)  = -1/2

     Therefore,

               [ -2     1   ]
     A⁻¹ =     [ 3/2  -1/2 ]

     Step 6: Multiply A × A⁻¹

     A × A⁻¹ = I

               [ 1   2 ]       [ -2     1   ]
               [ 3   4 ]   ×   [ 3/2  -1/2 ]

     Using matrix multiplication:

               [ (1 × -2) + (2 × 3/2)     (1 × 1) + (2 × -1/2) ]
               [ (3 × -2) + (4 × 3/2)     (3 × 1) + (4 × -1/2) ]

               [ -2 + 3     1 - 1 ]
          = [ -6 + 6     3 - 2 ]

               [ 1   0 ]
          = [ 0   1 ]

     Step 7: Final Answer

     The Identity Matrix is:

               [ 1   0 ]
     I =       [ 0   1 ]

     Therefore,

     A × A⁻¹ = I

     Hence, the inverse matrix is:

               [ -2     1   ]
     A⁻¹ =     [ 3/2  -1/2 ]

     And,

     A × A⁻¹ = Identity Matrix.


37. Singular Matrix
     A Singular matrix is a square matrix whose determinant is 0.
     A = [
          1, 2
          2, 4
          ]
     det(A) = 1*4 - 2*2 = 4 - 4 = 0

38. Non-Singular Matrix
     A Non-Singular matrix is a square matrix whose determinant is not 0.
     A = [
          1, 2
          3, 4
          ]
     det(A) = 1*4 - 2*3 = 4 - 6 = -2

39. Adjoint Method
     A Adjoint method is a method for finding the inverse of a matrix.
     A = [
          1, 2
          3, 4
          ]
     adj(A) = [4, -2
              -3, 1]

     A⁻¹ = (1/det(A)) * adj(A)

     A⁻¹ = (1/(-2)) * [4, -2
                      -3, 1]
                      
     A⁻¹ = [ 4/(-2)    -2/(-2) 
          -3/(-2)    1/(-2) ]

     Here:

     1.  4 ÷ (-2)  = -2
     2. -2 ÷ (-2)  =  1
     3. -3 ÷ (-2)  =  1.5
     4.  1 ÷ (-2)  = -0.5

     So,

     A⁻¹ = [ -2    1
              1.5 -0.5 ]     

40. Elementary Method
     A Elementary method is a method for finding the inverse of a matrix.
     A = [
          1, 2
          3, 4
     ]

     [A | I] = [
               1, 2 | 1, 0
               3, 4 | 0, 1
               ]

     Step 1:

     R₂ → R₂ - 3R₁

     [
     1, 2 | 1, 0
     0,-2 |-3, 1
     ]

     Step 2:

     R₂ → (-1/2)R₂

     [
     1, 2 | 1, 0
     0, 1 | 3/2, -1/2
     ]

     Step 3:

     R₁ → R₁ - 2R₂

     [
     1, 0 | -2, 1
     0, 1 | 3/2, -1/2
     ]

     Therefore,

     A⁻¹ = [
          -2, 1
          3/2, -1/2
          ]


41. Row Operation
     Row Operation is a method for transforming a matrix into a simpler form.
     1. Row Swapping

     A = [
          1, 2
          3, 4
     ]

     R₁ ↔ R₂

     A = [
          3, 4
          1, 2
     ]

     2. Row Multiplication

     A = [
          1, 2
          3, 4
     ]

     R₁ → 2R₁

     A = [
          2, 4
          3, 4
     ]

     3. Row Addition

     A = [
          1, 2
          3, 4
     ]

     R₂ → R₂ + R₁

     A = [
          1, 2
          4, 6
     ]


42. Column Operation
     Column Operation is a method for transforming a matrix into a simpler form.
     1. Column Swapping

     A = [
          1, 2
          3, 4
     ]

     C₁ ↔ C₂

     A = [
          2, 1
          4, 3
     ]

     2. Column Multiplication

     A = [
          1, 2
          3, 4
     ]

     C₁ → 2C₁

     A = [
          2, 2
          6, 4
     ]

     3. Column Addition

     A = [
          1, 2
          3, 4
     ]

     C₂ → C₂ + C₁

     A = [
          1, 3
          3, 7
     ]


43. Elementary Matrix
     Elementary Matrix is a matrix that is obtained by performing a single elementary row operation on an identity matrix.

     1. Row Swapping

     I = [
          1, 0
          0, 1
     ]

     R₁ ↔ R₂

     E = [
          0, 1
          1, 0
     ]

     2. Row Multiplication

     I = [
          1, 0
          0, 1
     ]

     R₁ → 2R₁

     E = [
          2, 0
          0, 1
     ]

     3. Row Addition

     I = [
          1, 0
          0, 1
     ]

     R₂ → R₂ + R₁

     E = [
          1, 0
          1, 1
     ]

44. Row Echelon Form (REF)
     A Row Echelon Form is a matrix that satisfies the following conditions:
     1. All non-zero rows are above all zero rows.
     
     A = [
          1, 2, 3
          0, 4, 5
          0, 0, 6
          ]

     2. Each leading entry of a row is in a column to the right of the leading entry of the row above it.

     A = [
          1, 2, 3
          0, 4, 5
          0, 0, 6
          ]

     3. All entries in a column below a leading entry are zeros.
     
     A = [
          1, 2, 3
          0, 4, 5
          0, 0, 6
          ]

45. Reduced Row Echelon Form (RREF)
     A Reduced Row Echelon Form is a matrix that satisfies the following conditions:
     1. All non-zero rows are above all zero rows.
     A = [
          1, 0, 0
          0, 1, 0
          0, 0, 1
          ]

     2. Each leading entry of a row is in a column to the right of the leading entry of the row above it.
     A = [
          1, 0, 0
          0, 1, 0
          0, 0, 1
          ]

     3. All entries in a column below a leading entry are zeros.
     A = [
          1, 0, 0
          0, 1, 0
          0, 0, 1
          ]

     4. The leading entry in each non-zero row is 1.
     A = [
          1, 0, 0
          0, 1, 0
          0, 0, 1
          ]

     5. Each leading 1 is the only non-zero entry in its column.
     A = [
          1, 0, 0
          0, 1, 0
          0, 0, 1
          ]

# PART-5 : MATRIX RANK

     """
     Independent rows are those rows that cannot be created from other rows.
     Dependent rows are those rows that can be created from other rows.


     [1 2]
     [3 4]

     Row1 = (1, 2)
     Row2 = (3, 4)

     Row2 create from Row1-of multiple?

     1 * 3 = 3 ✔
     2 * 3 = 6 ≠ 4 ✘

     so Row2, Row1 from different multiple.

     so both Row are Independent.

     Rank = 2

     ---------------------------------------

     [1 2]
     [2 4]

     Row1 = (1, 2)
     Row2 = (2, 4)
     
     1 * 2 = 2 ✔
     2 * 2 = 4 ✔


     so Row2 create from Row1-of multiple.

     so both Row are dependent.

     Rank = 1

     ----------------------------------------

     [1 2 3]
     [4 5 6]
     [7 8 9]

     Row3 = 2 * Row2 - Row1
     
     4 * 2 = 8 ✔
     5 * 2 = 10 ≠ 8 ✘
     

     so Row3 create from Row2-of multiple and Row1-of multiple.

     so both Row are dependent.

     Rank = 2

     ----------------------------------------

     Reminder:

     Independent = not create from other rows
     Dependent = create from other rows

     The most important formula:

     Rank = The number of independent rows (or columns) in the matrix.
     """
     46. Rank of Matrix

     Definition:
     The rank of a matrix is the maximum number of linearly independent rows or columns.

     In simple words:
     Rank tells us how many rows (or columns) are independent

     A =

     [ 1  2 ]
     [ 3  4 ]

     Explanation:
     - Row 1 and Row 2 are independent.
     - Neither row is a multiple of the other.

     Therefore,

     Rank(A) = 2

     B =

     [ 1  2  3 ]
     [ 4  5  6 ]
     [ 7  8  9 ]

     Explanation:
     The determinant of this matrix is 0.

     After row reduction, one row becomes zero.

     Therefore,

     Rank(B) = 2

     Note:
     It is NOT correct to say that the second row is a linear combination of the first row.

     The correct relation is:

     Row3 = 2 * Row2 - Row1

     Therefore, only two rows are linearly independent.

     C =

     [ 1  2  3 ]
     [ 0  4  5 ]
     [ 0  0  6 ]

     Explanation:
     This is an upper triangular matrix.

     All diagonal elements are non-zero.

     Therefore,

     Rank(C) = 3

47. Rank using Row Reduction

     Given Matrix:

     A = [ 1  2  3 ]
          [ 4  5  6 ]
          [ 7  8  9 ]

     Step 1:

     R2 → R2 - 4R1

     R2 = [4 5 6] - 4[1 2 3]

     = [4 5 6] - [4 8 12]

     = [0 -3 -6]

     --------------------------------------------------

     Step 2:

     R3 → R3 - 7R1

     R3 = [7 8 9] - 7[1 2 3]

     = [7 8 9] - [7 14 21]

     = [0 -6 -12]

     --------------------------------------------------

     New Matrix

     [ 1   2    3 ]
     [ 0  -3   -6 ]
     [ 0  -6  -12 ]

     --------------------------------------------------

     Step 3:

     R3 → R3 - 2R2

     R3 = [0 -6 -12] - 2[0 -3 -6]

     = [0 -6 -12] - [0 -6 -12]

     = [0 0 0]

     --------------------------------------------------

     Final Matrix

     [ 1   2   3 ]
     [ 0  -3  -6 ]
     [ 0   0   0 ]

     Number of non-zero rows = 2

     Therefore,

     Rank(A) = 2

48. Rank using Determinant

     Given Matrix

     A =

     [ 1  2  3 ]
     [ 4  5  6 ]
     [ 7  8  9 ]

     Step 1:

     Find the determinant.

     det(A)

     = 1(5*9 - 6*8)
     - 2(4*9 - 6*7)
     + 3(4*8 - 5*7)

     = 1(45 - 48)
     - 2(36 - 42)
     + 3(32 - 35)

     = -3 + 12 - 9

     = 0

     Since det(A) = 0,

     the matrix is NOT full rank.

     However,

     det(A) = 0 does NOT always mean Rank = 2.

     For a 3*3 matrix:

     • If det ≠ 0 → Rank = 3
     • If det = 0 → Use Row Reduction (or Minors) to determine whether Rank is 2, 1, or 0.

     For this matrix,

     Row Reduction gives two non-zero rows.

     Therefore,

     Rank(A) = 2

Important Exam Rules

     For a 2*2 Matrix

     • det ≠ 0  → Rank = 2
     • det = 0 and matrix is not zero → Rank = 1
     • All elements are zero → Rank = 0

     --------------------------------------------------

     For a 3*3 Matrix

     • det ≠ 0 → Rank = 3
     • det = 0 → Perform Row Reduction (or use Minors)
               Rank may be 2, 1, or 0.

     Always remember:

     Rank = Number of Non-Zero Rows
     (after converting the matrix into Row Echelon Form).

# PART-6 : TYPES OF LINEAR EQUATIONS


49. System of Linear Equations

     A system of linear equations is a set of two or more linear equations involving the same set of variables.

     General Form
     a₁₁x₁ + a₁₂x₂ + ... + a₁ₙxₙ = b₁

     a₂₁x₁ + a₂₂x₂ + ... + a₂ₙxₙ = b₂

     ...

     aₘ₁x₁ + aₘ₂x₂ + ... + aₘₙxₙ = bₘ

     Example:

     x + 2y + 3z = 6

     4x + 5y + 6z = 15

     7x + 8y + 9z = 24

     Coefficient Matrix

     A = [
          1 2 3
          4 5 6
          7 8 9
     ]

     Variable Matrix

     X = [
          x
          y
          z
     ]

     Constant Matrix

     B = [
          6
          15
          24
     ]

     Matrix Form

     AX = B

50. Matrix Representation

     A matrix representation of a system of linear equations is a way to express the system in matrix form.

     [1 2 3] [x]   [6]
     [4 5 6] [y] = [15]
     [7 8 9] [z]   [24]

     AX = B
     
51. Gaussian Elimination

     Gaussian Elimination is a method for solving systems of linear equations by using elementary row operations to transform an augmented matrix into an **Upper Triangular Matrix** or **Row Echelon Form (REF)**.

     ### System of Linear Equations

     x + 2y + 0z = -1

     3x + 4y + z = 2

     -2x + 3y + 2z = 5

     ### Augmented Matrix

     [ 1   2   0 | -1 ]
     [ 3   4   1 |  2 ]
     [-2   3   2 |  5 ]

     Step 1
     Take the first element **(1)** as the pivot.

     Goal:

     Make all numbers below the pivot equal to **0**.

     First, make **3** equal to **0**.

     Row operation:

     We need to make the element in the second row, first column (which is 3) become 0.

     To do this, subtract 3 times the first row from the second row.

     R1 = [1, 2, 0, -1]
     R2 = [3, 4, 1, 2]
     R3 = [-2, 3, 2, 5]

     ================ Subtraction ================

     R2 → R2 - 3R1      // R2 = R2 - (3 × R1)

     Example:

     R2 = [3, 4, 1, 2] - 3 × [1, 2, 0, -1]

     Result:

     [3-3, 4-6, 1-0, 2-(-3)] = [0, -2, 1, 5]

     Each index is calculated as:

     Index 0:
     3 - (3 × 1) = 3 - 3 = 0

     Index 1:
     4 - (3 × 2) = 4 - 6 = -2

     Index 2:
     1 - (3 × 0) = 1 - 0 = 1

     Index 3:
     2 - (3 × -1) = 2 - (-3) = 5

     ================ Addition ================

     R2 → (-3)R1 + R2      // R2 = (-3 × R1) + R2

     Example:

     R2 = (-3) × [1, 2, 0, -1] + [3, 4, 1, 2]

     Result:

     [-3+3, -6+4, 0+1, 3+2] = [0, -2, 1, 5]

     Each index is calculated as:

     Index 0:
     (-3 × 1) + 3 = -3 + 3 = 0

     Index 1:
     (-3 × 2) + 4 = -6 + 4 = -2

     Index 2:
     (-3 × 0) + 1 = 0 + 1 = 1

     Index 3:
     (-3 × -1) + 2 = 3 + 2 = 5

     The matrix becomes:

     [ 1   2   0  -1 ]
     [ 0  -2   1   5 ]
     [-2   3   2   5 ]

     Now make **-2** equal to **0**.

     Row operation:

     R1 = [1, 2, 0, -1]
     R2 = [0, -2, 1, 5]
     R3 = [-2, 3, 2, 5]

     R3 → R3 + 2R1      // R3 = R3 + (2 × R1)

     Example:

     R3 = [-2, 3, 2, 5] + 2 × [1, 2, 0, -1]

     Result:

     [-2+2, 3+4, 2+0, 5+(-2)] = [0, 7, 2, 3]

     Each index is calculated as:

     Index 0:
     (-2) + (2 × 1) = -2 + 2 = 0

     Index 1:
     3 + (2 × 2) = 3 + 4 = 7

     Index 2:
     2 + (2 × 0) = 2 + 0 = 2

     Index 3:
     5 + (2 × -1) = 5 + (-2) = 3

     The matrix becomes:

     [1   2   0  -1]
     [0  -2   1   5]
     [0   7   2   3]

     Step 2

     Take the second element **(-2)** as the pivot.

     Goal:

     Make the number below it (**7**) equal to **0**.

     Row operation:

     R1 = [1, 2, 0, -1]
     R2 = [0, -2, 1, 5]
     R3 = [0, 7, 2, 3]

     R3 → R3 + (7/2)R2      // R3 = R3 + (7/2 × R2)

     Example:

     R3 = [0, 7, 2, 3] + (7/2) × [0, -2, 1, 5]

     Result:

     [0+0, 7+(-7), 2+(7/2), 3+(35/2)]
     = [0, 0, 11/2, 41/2]

     Each index is calculated as:

     Index 0:
     0 + (7/2 × 0) = 0

     Index 1:
     7 + (7/2 × -2) = 7 - 7 = 0

     Index 2:
     2 + (7/2 × 1)
     = 2 + 7/2
     = 11/2

     Index 3:
     3 + (7/2 × 5)
     = 3 + 35/2
     = 41/2

     Multiply Row 2 by 7/2:

     (7/2)R2 = [0  -7  7/2  35/2]

     Final Upper Triangular Matrix:

     [1   2     0    -1]
     [0  -2     1     5]
     [0   0   11/2  41/2]

     Step 3 (Back Substitution)

     Third Row:

     (11/2)z = 41/2

     Multiply both sides by 2:

     11z = 41

     z = 41/11

     Second Row:

     -2y + z = 5

     Substitute z = 41/11

     -2y + 41/11 = 5

     -2y = 55/11 - 41/11

     -2y = 14/11

     y = -7/11

     First Row:

     x + 2y = -1

     Substitute y = -7/11

     x + 2(-7/11) = -1

     x - 14/11 = -1

     x = -1 + 14/11

     x = (-11 + 14)/11

     x = 3/11

     Final Answer

     x = 3/11

     y = -7/11

     z = 41/11
     
     This is called the **Upper Triangular Matrix** or **Row Echelon Form (REF)**.

     **Purpose:**

     Gaussian Elimination uses elementary row operations to transform an augmented matrix into row echelon form, making it easier to solve a system of linear equations using **back substitution**.
     B = [
          1 -1 3 6
          1 8 -3 -4
          5 3 3  11
     ]
     R2 → R2 - 1R1

     Each index of the resulting row is calculated as:
     Index 0: 1-(1*1) = 1-1 = 0
     Index 1: 8-(1*-1) = 8-(-1) = 9
     Index 2: -3-(1*3) = -3-3 = -6
     Index 3: -4-(1*6) = -4-6 = -10


52. Gauss-Jordan Elimination

     Gauss-Jordan elimination is a method for solving systems of linear equations by transforming the coefficient matrix into reduced row echelon form.

     Example

     [1 2 3 6]
     [4 5 6 15]
     [7 8 9 24]

     After Gauss-Jordan Elimination

     [1 0 -1 0]
     [0 1 2 3]
     [0 0 0 0]

     This is called Reduced Row Echelon Form (RREF).

     Solution

     x = z

     y = 3 - 2z

     Hence, the system has infinitely many solutions.

53. LU Decomposition

     LU decomposition is a method for solving systems of linear equations by decomposing a square matrix into a lower triangular matrix and an upper triangular matrix.

     A = LU

     where

     L = Lower Triangular Matrix

     U = Upper Triangular Matrix

     Example

     A = [
          2 1
          4 3
     ]
     L = [
          1 0
          2 1
     ]

     U = [
          2 1
          0 1
     ]

     Since

     LU = A

     this is called LU Decomposition.


54. Characteristic Equation

     A Characteristic Equation is used to find the eigenvalues of a square matrix.

     Formula:
     Characteristic Equation: |A - λI| = 0
     Eigenvalues: Roots of the characteristic equation.
     Eigenvector: Non-zero vector satisfying A*x = λ*x
     To find Eigenvector: First find λ, then solve (A - λI)x = 0

     Where:
     A = Given square matrix
     λ = Eigenvalue
     I = Identity matrix

     Example:

     A = [ 2  1
          1  2 ]

     Step 1:

     I = [ 1  0
          0  1 ]

     so λ = [λ 0
             0 λ]

     A - λI =  [2 1] - [λ 0]
              [1 2]   [0 λ]

     A - λI =  [2-λ  1-0]
              [1-0   2-λ]

     A - λI =  [2-λ  1]
              [1    2-λ]

     Step 2:

     |A - λI| = (2-λ)(2-λ) - (1*1)

     = (2-λ)² - 1

     = (4 - 4λ + λ²) - 1

     = λ² - 4λ + 3

     Step 3:

     Characteristic Equation:

     λ² - 4λ + 3 = 0

     Step 4:

     Factorize:

     (λ - 1)(λ - 3) = 0

     Eigenvalues:

     λ = 1
     λ = 3

     Answer:

     Characteristic Equation = λ² - 4λ + 3 = 0

     Eigenvalues = 1, 3


55. Homogeneous System of Linear Equations

    Definition:
    A system of linear equations is called a Homogeneous System if all constant terms are zero.

    Matrix Form:

    AX = 0

    Example:

    x + 2y = 0
    3x + 4y = 0

    Coefficient Matrix

    A = [
        1  2
        3  4
    ]

    Variable Matrix

    X = [
        x
        y
    ]

    Constant Matrix

    B = [
        0
        0
    ]

    Therefore,

    AX = 0

    Solution:

    • Every homogeneous system has at least one solution called the Trivial Solution.

    Trivial Solution:

    x = 0
    y = 0

    If det(A) = 0, the system may also have infinitely many Non-Trivial Solutions.

    If det(A) ≠ 0, only the Trivial Solution exists.

56. Non-Homogeneous System of Linear Equations

    Definition:
    A system of linear equations is called a Non-Homogeneous System if at least one constant term is non-zero.

    Matrix Form:

    AX = B

    where B ≠ 0

    Example:

    x + 2y = 5
    3x + 4y = 7

    Coefficient Matrix

    A = [
        1  2
        3  4
    ]

    Variable Matrix

    X = [
        x
        y
    ]

    Constant Matrix

    B = [
        5
        7
    ]

    Therefore,

    AX = B

    Possible Solutions:

    1. Unique Solution
    If Rank(A) = Rank([A|B]) = Number of Variables

    2. Infinitely Many Solutions
    If Rank(A) = Rank([A|B]) < Number of Variables

    3. No Solution (Inconsistent System)
    If Rank(A) ≠ Rank([A|B])

    Summary:

    Homogeneous:
    AX = 0

    Non-Homogeneous:
    AX = B, where B ≠ 0


57. Eigenvalue
     Formula:
     Characteristic Equation: |A - λI| = 0
     Eigenvalues: Roots of the characteristic equation.
     Eigenvector: Non-zero vector satisfying A*x = λ*x
     To find Eigenvector: First find λ, then solve (A - λI)x = 0

     An Eigenvalue is a scalar λ such that

     Ax = λx

     for some non-zero vector x.

     The eigenvalues of a matrix are the roots of the characteristic equation.

     |A - λI| = 0

     Example: Verify that X is an Eigenvector

     Given,

     A = [ 3   2
          -1   0 ]

     X = [  2
          -1 ]

     λ = 2

     Verify:

     AX = λX

     Step 1: Find AX

     [ 3   2 ]   [  2 ]
     [ -1  0 ] * [ -1 ]

     = [ (3*2) + (2*-1) ]
     [ (-1*2) + (0*-1) ]

     = [ 6 - 2 ]
     [ -2 + 0 ]

     = [ 4 ]
     [ -2 ]

     Step 2: Find λX

     2 * [  2 ]
     [ -1 ]

     = [ 4 ]
     [ -2 ]

     Since,

     AX = [ 4 ]
          [ -2 ]

     and

     λX = [ 4 ]
          [ -2 ]

     Therefore,

     AX = λX

     Hence,

     X = [ 2
          -1 ]

     is an Eigenvector of A corresponding to the Eigenvalue λ = 2.


58. Eigenvector
     Formula:
     Characteristic Equation: |A - λI| = 0
     Eigenvalues: Roots of the characteristic equation.
     Eigenvector: Non-zero vector satisfying A*x = λ*x
     To find Eigenvector: First find λ, then solve (A - λI)x = 0
     An Eigenvector is a non-zero vector x that satisfies

     Ax = λx

     or equivalently,

     (A - λI)X = 0

     Where:
     A = Square matrix
     λ = Eigenvalue
     X = Eigenvector
     X ≠ 0

     Example:

     Given,

     A = [ 2  1
          1  2 ]

     Eigenvalues:

     λ = 1, 3

     For λ = 3,

     (A - 3I)X = 0

     [ -1   1 ]
     [  1  -1 ] [ x ] = [ 0 ]
               [ y ]   [ 0 ]

     This gives,

     x = y

     One Eigenvector is

     X = [ 1
          1 ]

     For λ = 1,

     (A - I)X = 0

     [ 1  1 ]
     [ 1  1 ] [ x ] = [ 0 ]
               [ y ]   [ 0 ]

     This gives,

     x = -y

     One Eigenvector is

     X = [ 1
          -1 ]

     Summary:

     Characteristic Equation:
     |A - λI| = 0

     Eigenvalues:
     Roots of the characteristic equation.

     Eigenvector:
     Non-zero vector satisfying

     Ax = λx

     To find an Eigenvector:
     1. Find the eigenvalues using |A - λI| = 0.
     2. Solve (A - λI)X = 0 for each eigenvalue.

59. Characteristic Polynomial

     The characteristic polynomial of a square matrix is

     p(λ) = |A - λI|
     
60. Diagonalization

     Diagonalization is the process of expressing a matrix as

     A = PDP⁻¹

     where

     P = Matrix of eigenvectors

     D = Diagonal matrix of eigenvalues


61. Positive Definite Matrix

     A positive definite matrix is a symmetric matrix that satisfies

     xᵀAx > 0

     for every non-zero vector x. Equivalently, all of its eigenvalues are positive.

62. Sparse Matrix

     A sparse matrix is a matrix in which most of the elements are zero.

63. Dense Matrix

     A dense matrix is a matrix in which most of the elements are non-zero.

64. Block Matrix

     A block matrix is a matrix that is partitioned into submatrices, or blocks.

# PART-7 : ADVANCED LINEAR ALGEBRA


65. Vector Space
     A vector space (or linear space) is a collection of objects called vectors, 
     which may be added together and multiplied ("scaled") by numbers, called scalars.
     
     Example:
     The set of all real numbers R with the usual addition and multiplication is a vector space.
     
     Properties:
     - Closure under addition: If u and v are in V, then u + v is in V.
     - Closure under scalar multiplication: If u is in V and c is a scalar, then cu is in V.
     - Commutativity: u + v = v + u
     - Associativity: (u + v) + w = u + (v + w)
     - Additive identity: There exists a vector 0 such that u + 0 = u
     - Additive inverse: For every u, there exists -u such that u + (-u) = 0
     - Distributivity: c(u + v) = cu + cv
     - Associativity of scalar multiplication: (cd)u = c(du)
     - Multiplicative identity: 1u = u
     

66. Basis
     A basis of a vector space V is a set of vectors that:
     - Spans V (every vector in V can be written as a linear combination of the basis vectors)
     - Is linearly independent (no vector in the set can be written as a linear combination of the others)
     

67. Dimension
     The dimension of a vector space is the number of vectors in any basis for that space.
     
68. Linear Independence
     A set of vectors is linearly independent if no vector in the set can be written as a linear 
     combination of the others.
     
69. Orthogonality
     Two vectors are orthogonal if their dot product is zero.
     
70. Orthogonal Projection
     A Orthogonal Projection is a linear transformation that maps a vector to its closest point in 
     a subspace.

71. Gram-Schmidt Process
     A Gram-Schmidt Process is a method for constructing an orthogonal basis from a given basis.

72. QR Decomposition
     A QR Decomposition is a factorization of a matrix into a product of an orthogonal matrix Q and an upper triangular matrix R.

73. Singular Value Decomposition (SVD)
     A Singular Value Decomposition (SVD) is a factorization of a matrix into three matrices: U, Σ, and V^T.
     
74. Spectral Decomposition
     A Spectral Decomposition is a factorization of a matrix into a product of eigenvalues and eigenvectors.

# PART-8 : NUMERICAL MATRIX


75. Iterative Method
     An Iterative Method is a method for solving a problem through repeated application of an operator.
     
76. Power Method
     A Power Method is an iterative method for finding the dominant eigenvalue and eigenvector of a matrix.
     
77. Jacobi Method
     A Jacobi Method is an iterative method for finding the eigenvalues and eigenvectors of a matrix.
     
78. Gauss-Seidel Method
     A Gauss-Seidel Method is an iterative method for solving a system of linear equations.
     
79. Numerical Stability
     Numerical Stability is a property of an algorithm that ensures that small changes in the input do not lead to large changes in the output.

# PART-9 : MATRIX IN PROGRAMMING


80. Array vs Matrix
81. NumPy Matrix
82. Matrix in Python
83. Matrix in C
84. Matrix in C++
85. Matrix in Java
86. Matrix in Kotlin
87. Matrix Time Complexity

# PART-10 : MATRIX IN MACHINE LEARNING


88. Feature Matrix
89. Covariance Matrix
90. Weight Matrix
91. Transformation Matrix
92. PCA
93. Neural Network Matrix
94. Embedding Matrix
95. Recommendation Matrix

# PART-11 : IMPORTANT THEOREMS


96. Cayley-Hamilton Theorem
97. Rank-Nullity Theorem
98. Invertible Matrix Theorem
99. Spectral Theorem

# EXAM SHORT LIST


✓ Matrix Types
✓ Addition
✓ Multiplication
✓ Transpose
✓ Determinant
✓ Minor
✓ Cofactor
✓ Adjoint
✓ Inverse
✓ Rank
✓ Trace
✓ Eigenvalue
✓ Eigenvector
✓ Linear Equation
✓ Condition Number

END
