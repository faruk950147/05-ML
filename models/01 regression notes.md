================================================================================
                        REGRESSION ANALYSIS NOTES
================================================================================

--------------------------------------------------------------------------------
EXAMPLE 1: SIMPLE LINEAR REGRESSION (Y ON X)
--------------------------------------------------------------------------------
Question: Calculate the regression coefficient and obtain the line of regression
for the following data.

Data Table:
  Y   |  X   |  XY   |  X^2
------+------+-------+------
  1   |  1   |   1   |   1
  2   |  3   |   6   |   9
  4   |  4   |  16   |  16
  5   |  6   |  30   |  36
  5   |  7   |  35   |  49
  7   | 10   |  70   | 100
  8   | 11   |  88   | 121
  9   | 14   | 126   | 196

Summary Values (n = 8):
  Sum(X)   = 56
  Sum(Y)   = 41
  Sum(XY)  = 372
  Sum(X^2) = 528

--- METHOD 1: DIRECT FORMULA ---
Model: Y = a + bX

  b = [ n * Sum(XY) - Sum(X) * Sum(Y) ] / [ n * Sum(X^2) - (Sum(X))^2 ]
  b = [ 8(372) - (56 * 41) ] / [ 8(528) - (56)^2 ]
  b = (2976 - 2296) / (4224 - 3136)
  b = 680 / 1088
  b = 0.625

  Y_bar = Sum(Y) / n = 41 / 8 = 5.125
  X_bar = Sum(X) / n = 56 / 8 = 7

  a = Y_bar - b * X_bar
  a = 5.125 - (0.625 * 7)
  a = 5.125 - 4.375
  a = 0.75

Line of Regression:
  Y = 0.75 + 0.625X


--- METHOD 2: NORMAL EQUATIONS ---
Model: Y = a + bX

Normal Equations:
  n*a + b*Sum(X)       = Sum(Y)    =>  8a + 56b   = 41   --- (i)
  a*Sum(X) + b*Sum(X^2)= Sum(XY)   =>  56a + 528b = 372  --- (ii)

Multiply (i) by 56 and (ii) by 8:
  448a + 3136b = 2296  --- (iii)
  448a + 4224b = 2976  --- (iv)

Subtract (iv) from (iii):
  -1088b = -680
  b = 680 / 1088 = 0.625

Substitute b = 0.625 in eq (i):
  8a + 56(0.625) = 41
  8a + 35 = 41
  8a = 41 - 35
  8a = 6
  a = 6 / 8 = 0.75

Line of Regression:
  Y = 0.75 + 0.625X


--- METHOD 3: MEAN DEVIATION METHOD ---
Let x = X - X_bar (where X_bar = 7)
Let y = Y - Y_bar (where Y_bar = 5.125)

  Y   |  X   | y = Y - Y_bar | x = X - X_bar |   xy    |  x^2
------+------+---------------+---------------+---------+------
  1   |  1   |    -4.125     |      -6       | 24.75   |  36
  2   |  3   |    -3.125     |      -4       | 12.5    |  16
  4   |  4   |    -1.125     |      -3       |  3.375  |   9
  5   |  6   |    -0.125     |      -1       |  0.125  |   1
  5   |  7   |    -0.125     |       0       |  0      |   0
  7   | 10   |     1.875     |       3       |  5.625  |   9
  8   | 11   |     2.875     |       4       | 11.5    |  16
  9   | 14   |     3.875     |       7       | 27.125  |  49

Totals:
  Sum(Y)   = 41
  Sum(X)   = 56
  Sum(xy)  = 85
  Sum(x^2) = 136

  b = Sum(xy) / Sum(x^2) = 85 / 136 = 0.625
  a = Y_bar - b * X_bar = 5.125 - (0.625 * 7) = 0.75

Line of Regression:
  Y = a + bX
  Y = 0.75 + 0.625X


--- METHOD 4: MATRIX / DETERMINANT METHOD ---
From normal equations:
  8a + 56b   = 41
  56a + 528b = 372

Matrix Form:
  [  8   56 ] [ a ] = [  41 ]
  [ 56  528 ] [ b ]   [ 372 ]

Determinants:
  Delta   = |  8   56 | = (528 * 8) - (56 * 56) = 4224 - 3136 = 1088
            | 56  528 |

  Delta_a = |  41   56 | = (41 * 528) - (56 * 372) = 21648 - 20832 = 816
            | 372  528 |

  Delta_b = |  8   41 | = (8 * 372) - (56 * 41) = 2976 - 2296 = 680
            | 56  372 |

Solve for a and b:
  a = Delta_a / Delta = 816 / 1088 = 0.75
  b = Delta_b / Delta = 680 / 1088 = 0.625

Line of Regression:
  Y = a + bX
  Y = 0.75 + 0.625X


--------------------------------------------------------------------------------
EXAMPLE 2: REGRESSION OF X ON Y (LEAST SQUARE LINE)
--------------------------------------------------------------------------------
Question: Fit a least square line of X on Y to the data below.

Data Table:
  X   |  Y   |  XY   |  Y^2
------+------+-------+------
  3   |  2   |   6   |   4
  5   |  3   |  15   |   9
  6   |  4   |  24   |  16
  8   |  6   |  48   |  36
  9   |  5   |  45   |  25
 11   |  8   |  88   |  64

Summary Values (N = 6):
  Sum(X)   = 42
  Sum(Y)   = 28
  Sum(XY)  = 226
  Sum(Y^2) = 154

--- METHOD 1: DIRECT FORMULA ---
Model: X = alpha + beta * Y

  beta = [ N * Sum(XY) - Sum(X) * Sum(Y) ] / [ N * Sum(Y^2) - (Sum(Y))^2 ]
  beta = [ (6 * 226) - (42 * 28) ] / [ (6 * 154) - (28)^2 ]
  beta = (1356 - 1176) / (924 - 784)
  beta = 180 / 140
  beta = 1.2857

  alpha = [ Sum(X) * Sum(Y^2) - Sum(Y) * Sum(XY) ] / [ N * Sum(Y^2) - (Sum(Y))^2 ]
  alpha = [ (42 * 154) - (28 * 226) ] / [ (6 * 154) - (28)^2 ]
  alpha = (6468 - 6328) / (924 - 784)
  alpha = 140 / 140
  alpha = 1

Alternative Calculation for alpha:
  X_bar = Sum(X) / N = 42 / 6 = 7
  Y_bar = Sum(Y) / N = 28 / 6 = 4.6667

  alpha = X_bar - beta * Y_bar
  alpha = 7 - (1.2857 * 4.6667)
  alpha = 7 - 5.9997 = 1.00002 ~= 1

Regression Line (X on Y):
  X = 1 + 1.2857Y


--- METHOD 2: MEAN DEVIATION METHOD ---
With X_bar = 7 and Y_bar = 28 / 6 ~= 4.67:
Let x = X - X_bar and y = Y - Y_bar

  X   |  Y   | x = X - X_bar | y = Y - Y_bar |   xy   |  y^2
------+------+---------------+---------------+--------+-------
  3   |  2   |      -4       |     -2.67     | 10.67  |  7.13
  5   |  3   |      -2       |     -1.67     |  3.34  |  2.78
  6   |  4   |      -1       |     -0.67     |  0.67  |  0.44
  8   |  6   |       1       |      1.33     |  1.33  |  1.77
  9   |  5   |       2       |      0.33     |  0.67  |  0.11
 11   |  8   |       4       |      3.33     | 13.32  | 11.10

Totals:
  Sum(X)   = 42
  Sum(Y)   = 28
  N        = 6
  Sum(xy)  = 30
  Sum(y^2) = 23.33

  beta = Sum(xy) / Sum(y^2) = 30 / 23.33 ~= 1.2857 (approx 1.28 - 1.29)

Using X - X_bar = beta * (Y - Y_bar):
  X - 7 = 1.2857(Y - 4.6667)
  X - 7 = 1.2857Y - 5.99976
  X = 1.2857Y - 5.99976 + 7
  X = 1.2857Y + 1.0003
  X = 1 + 1.2857Y   (alpha = 1)


--------------------------------------------------------------------------------
EXAMPLE 3: SIMPLE LINEAR REGRESSION USING MATRIX FORM (Y = X * beta)
--------------------------------------------------------------------------------
Question: Calculate the regression coefficient and obtain the line of regression
from the data below.

Data Table:
  X |  2 |  5 |  6 |  8 | 11
  Y |  8 |  6 |  4 |  3 |  1

Formula:
  Y = X * beta
  beta = (X'X)^(-1) * X'Y = [ beta_0 ]
                             [ beta_1 ]

Matrices:
      [ 1   2 ]           [ 1  1  1  1   1 ]          [ 8 ]
  X = [ 1   5 ]      X' = [ 2  5  6  8  11 ]      Y = [ 6 ]
      [ 1   6 ]                                       [ 4 ]
      [ 1   8 ]                                       [ 3 ]
      [ 1  11 ]                                       [ 1 ]

Step 1: Compute X'X
  X'X = [ 1+1+1+1+1      2+5+6+8+11      ] = [  5   32 ]
        [ 2+5+6+8+11   4+25+36+64+121    ]   [ 32  250 ]

Step 2: Compute (X'X)^(-1)
  det(X'X) = (5 * 250) - (32 * 32) = 1250 - 1024 = 226

  (X'X)^(-1) = (1 / 226) * [ 250  -32 ]
                           [ -32    5 ]

Step 3: Compute X'Y
  X'Y = [ 1  1  1  1   1 ] [ 8 ] = [ 8+6+4+3+1        ] = [  22 ]
        [ 2  5  6  8  11 ] [ 6 ]   [ 16+30+24+24+11   ]   [ 105 ]
                           [ 4 ]
                           [ 3 ]
                           [ 1 ]

Step 4: Compute beta
  [ beta_0 ] = (1 / 226) * [ 250  -32 ] [  22 ]
  [ beta_1 ]               [ -32    5 ] [ 105 ]

             = (1 / 226) * [ (250 * 22) + (-32 * 105) ]
                           [ (-32 * 22) + (5 * 105)   ]

             = (1 / 226) * [ 2140 ]
                           [ -179 ]

             = [  2140 / 226 ] = [  9.4690 ]
               [  -179 / 226 ]   [ -0.7920 ]

Therefore:
  beta_0 = 9.4690
  beta_1 = -0.7920

Line of Regression:
  Y = beta_0 + beta_1 * X
  Y = 9.4690 - 0.7920X


--------------------------------------------------------------------------------
EXAMPLE 4: MULTIPLE REGRESSION COEFFICIENTS IN MATRIX FORM
--------------------------------------------------------------------------------
Question: Find the coefficient of regression in matrix form from the data below.

Data Table:
  Y   |  9 | 10 | 13 | 14 | 16
  X_1 |  1 |  3 |  4 |  6 |  7
  X_2 | 10 | 14 | 15 | 18 | 20

Formula:
  beta = (X'X)^(-1) * X'y = [ beta_0 ]
                             [ beta_1 ]
                             [ beta_2 ]

Matrices:
      [  9 ]          [ 1  1  10 ]           [  1   1   1   1   1 ]
  y = [ 10 ]      X = [ 1  3  14 ]      X' = [  1   3   4   6   7 ]
      [ 13 ]          [ 1  4  15 ]           [ 10  14  15  18  20 ]
      [ 14 ]          [ 1  6  18 ]
      [ 16 ]          [ 1  7  20 ]

Step 1: Compute X'X
  X'X = [ 1+1+1+1+1        1+3+4+6+7        10+14+15+18+20      ]
        [ 1+3+4+6+7        1+9+16+36+49     10+42+60+108+140    ]
        [ 10+14+15+18+20   10+42+60+105+140 100+196+225+324+400 ]

  X'X = [  5   21    77 ]
        [ 21  111   360 ]
        [ 77  360  1245 ]

Step 2: Compute X'y
  X'y = [  1   1   1   1   1 ] [  9 ] = [  62 ]
        [  1   3   4   6   7 ] [ 10 ]   [ 287 ]
        [ 10  14  15  18  20 ] [ 13 ]   [ 997 ]
                               [ 14 ]
                               [ 16 ]

Step 3: Determinant of X'X
  det(X'X) = |  5   21    77 |
             | 21  111   360 |
             | 77  360  1245 |

  det(X'X) = 5 * | 111   360 | - 21 * | 21   360 | + 77 * | 21  111 |
                 | 360  1245 |        | 77  1245 |        | 77  360 |

  det(X'X) = 5(8595) - 21(-1575) + 77(-987)
  det(X'X) = 42975 + 33075 - 75999
  det(X'X) = 51

Step 4: Cofactor and Adjunct (Adjoint) of X'X
  Cofactor(X'X) = [ +8595   -(-1575)   +(-987) ] = [ 8595   1575   -987 ]
                  [ -(-1575)   +296     -(183) ]   [ 1575    296   -183 ]
                  [ +(-987)   -(183)     +114  ]   [ -987   -183    114 ]

  Adj(X'X) = [Cofactor(X'X)]' = [ 8595   1575   -987 ]
                                [ 1575    296   -183 ]
                                [ -987   -183    114 ]

  (X'X)^(-1) = (1 / 51) * [ 8595   1575   -987 ]
                          [ 1575    296   -183 ]
                          [ -987   -183    114 ]
================================================================================