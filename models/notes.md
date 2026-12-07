# **PART 2: MULTIPLE LINEAR REGRESSION**

## **20. What is Multiple Linear Regression?**

প্রথমে নামটি বুঝি।

- Multiple = একাধিক।
- Linear = সরলরৈখিক সম্পর্ক।
- Regression = কোনো Numerical Value অনুমান করা।

অর্থাৎ, Multiple Linear Regression হলো এমন একটি Supervised Machine Learning Algorithm, যেখানে দুই বা তার বেশি Input Feature ব্যবহার করে একটি Numerical Output Predict করা হয়।

**সহজ উদাহরণ:**

ধরো, তুমি একটি বাড়ির দাম Predict করতে চাও।

বাড়ির দাম নির্ভর করতে পারে:

1. বাড়ির বয়স (Age)
2. বাড়ির আয়তন (Size)
3. কয়টি Bedroom আছে
4. কয়টি Bathroom আছে

এখানে একাধিক Feature ব্যবহার করে House Price Predict করব। এটাই Multiple Linear Regression।

### **Formula**

```
y = b0 + b1x1 + b2x2 + ... + bnxn + ε
```

এখন প্রতিটি অংশ বুঝি।

| Symbol | অর্থ                  |
| ------ | --------------------- |
| y      | প্রকৃত Target Value   |
| b0     | Intercept বা Bias     |
| b1, b2 | Coefficient বা Weight |
| x1, x2 | Input Features        |
| n      | মোট Feature সংখ্যা    |
| ε      | Error Term            |

**b0 (Intercept):**

এটি হলো Model-এর শুরুতে থাকা একটি Constant Value।

**b1 (Coefficient):**

প্রথম Feature-এর সঙ্গে Target-এর সম্পর্ক কতটা এবং কোন দিকে, তা বোঝায়।

**b2 (Coefficient):**

দ্বিতীয় Feature-এর সঙ্গে Target-এর সম্পর্ক বোঝায়।

**x1 এবং x2:**

এগুলো হলো আমাদের Input Data।

**ε (Error Term):**

Actual Value এবং Model-এর প্রকৃত সম্পর্কের মধ্যে যে Random Variation থাকে, সেটি বোঝায়।

### **Prediction Formula**

```
ŷ = b0 + b1x1 + b2x2 + ... + bnxn
```

এখানে ŷ (Y Hat) মানে Predicted Value।

মনে রাখবে:

- `y` = Actual Price
- `ŷ` = Predicted Price

অর্থাৎ, Actual Price আর Predicted Price এক জিনিস নয়।

**আমাদের Example:**

```
Age  = বাড়ির বয়স
Size = বাড়ির আয়তন
Price = বাড়ির দাম
```

আমরা Age এবং Size ব্যবহার করে Price Predict করব।

## **21. Dataset**

এখন আমাদের দেওয়া Dataset বুঝি।

| House | Age | Size (sqft) | Price  |
| ----- | --- | ----------- | ------ |
| 1     | 5   | 1000        | 300000 |
| 2     | 10  | 1200        | 350000 |
| 3     | 15  | 1500        | 425000 |
| 4     | 20  | 1800        | 500000 |
| 5     | 25  | 2000        | 550000 |
| 6     | 8   | 1100        | 325000 |
| 7     | 12  | 1400        | 400000 |
| 8     | 18  | 1600        | 450000 |
| 9     | 22  | 1900        | 525000 |
| 10    | 30  | 2200        | 600000 |

এখানে:

- মোট House = 10টি।
- Age = প্রথম Feature।
- Size = দ্বিতীয় Feature।
- Price = Target।

আমরা বলব:

```
x1 = Age
x2 = Size
y  = Price
```

### **আমাদের Goal কী?**

নতুন একটি বাড়ির তথ্য দেওয়া হয়েছে:

```
Age = 10
Size = 1300 sqft
```

আমাদের কাজ হলো এই বাড়ির দাম Predict করা।

তোমার দেওয়া Calculation:

```
Price = 50000 + 250(Size)
```

এখানে:

- 50000 হলো Intercept।
- 250 হলো Size-এর Coefficient।
- Size হলো 1300।

তাহলে:

```
Price = 50000 + 250(1300)

Price = 50000 + 325000

Price = 375000
```

Final Prediction

**নতুন বাড়ির Predicted Price = 375000**

তবে প্রশ্ন হলো, 50000 এবং 250 কোথা থেকে এসেছে?

এই Coefficient দুটি আমরা Dataset থেকে শিখব। পরবর্তী Mathematical Derivation-এ সেটি বুঝব।

## **22. Simple Linear vs Multiple Linear Regression**

এখানে দুটি Regression-এর পার্থক্য বোঝানো হয়েছে।

### **Simple Linear Regression**

Simple মানে একটি Input Feature।

Formula:

```
ŷ = b0 + b1x1
```

উদাহরণ:

```
Area → House Price
```

অর্থাৎ, শুধু Area ব্যবহার করে House Price Predict করব।

ধরো:

```
b0 = 50000
b1 = 250
Area = 1300
```

তাহলে:

```
ŷ = 50000 + 250(1300)

ŷ = 375000
```

এখানে মাত্র একটি Feature ব্যবহার হয়েছে।

### **Multiple Linear Regression**

Multiple মানে একাধিক Input Feature।

Formula:

```
ŷ = b0 + b1x1 + b2x2 + ... + bnxn
```

উদাহরণ:

```
Age + Size + Bedrooms → House Price
```

এখানে একাধিক Feature দিয়ে Price Predict করা হচ্ছে।

**পার্থক্য মনে রাখবে:**

| Simple Regression | Multiple Regression     |
| ----------------- | ----------------------- |
| একটি Feature      | দুই বা তার বেশি Feature |
| একটি Coefficient  | একাধিক Coefficient      |
| সহজ Model         | তুলনামূলক জটিল Model    |
| y = b0 + b1x1     | y = b0 + b1x1 + b2x2    |

## **23. Least Squares Method**

এটি Multiple Linear Regression-এর সবচেয়ে গুরুত্বপূর্ণ একটি অংশ।

**Least Squares Method কী?**

এটি এমন একটি Mathematical Method, যার সাহায্যে আমরা এমন Coefficient খুঁজে বের করি, যাতে Prediction Error-এর বর্গগুলোর যোগফল সবচেয়ে কম হয়।

সহজ ভাষায়:

আমরা চাই Model-এর Prediction যেন Actual Value-এর যতটা সম্ভব কাছাকাছি হয়।

### **Step 1: Prediction Formula**

```
ŷ = b0 + b1x1 + b2x2
```

এখানে:

- b0 = Intercept
- b1 = প্রথম Feature-এর Weight
- b2 = দ্বিতীয় Feature-এর Weight
- x1 = Age
- x2 = Size

### **Step 2: Calculate Residual**

Formula:

```
e = y - ŷ
```

Residual মানে Actual এবং Predicted Value-এর পার্থক্য।

উদাহরণ:

```
Actual Price = 450000

Predicted Price = 410000
```

তাহলে:

```
e = 450000 - 410000

e = 40000
```

অর্থাৎ, Model 40000 কম Predict করেছে।

### **Step 3: Squared Error**

এখন Error-কে Square করব।

Formula:

```
e² = (y - ŷ)²
```

আমাদের Error:

```
e = 40000
```

তাহলে:

```
e² = 40000²

e² = 1600000000
```

**Error Square কেন করি?**

দুটি প্রধান কারণ:

1. Positive এবং Negative Error যেন একে অপরকে বাতিল না করে।
2. বড় Error-কে বেশি গুরুত্ব দেওয়া যায়।

### **Step 4: Sum of Squared Errors (SSE)**

SSE মানে সব Prediction Error-এর Square যোগ করা।

Formula:

```
SSE = Σ(y - ŷ)²
```

ধরো, তিনটি House-এর Error:

```
House 1 = 40000

House 2 = 30000

House 3 = 50000
```

তাহলে:

```
SSE = 40000² + 30000² + 50000²

SSE = 1600000000
    + 900000000
    + 2500000000

SSE = 5000000000
```

অর্থাৎ, এই তিনটি Prediction-এর Total Squared Error হলো 5000000000।

### **Step 5: Substitute Prediction Formula**

আমরা জানি:

```
ŷ = b0 + b1x1 + b2x2
```

আবার:

```
SSE = Σ(y - ŷ)²
```

এখন ŷ-এর জায়গায় Prediction Formula বসাই।

```
SSE = Σ(y - b0 - b1x1 - b2x2)²
```

এটিই Multiple Linear Regression-এর Sum of Squared Errors Function।

### **Step 6: Goal**

আমাদের লক্ষ্য:

```
Minimize SSE
```

অর্থাৎ, এমন b0, b1 এবং b2 খুঁজে বের করতে হবে, যাতে SSE সবচেয়ে কম হয়।

এখান থেকেই পরবর্তী Topic Partial Derivatives শুরু হয়েছে।

## **24. Mathematical Derivation Using Partial Derivatives**

এখন আমরা শিখব কীভাবে Mathematical Calculation করে b0, b1 এবং b2 বের করা হয়।

প্রথমে Cost Function:

```
J = Σ(y - b0 - b1x1 - b2x2)²
```

এখানে J হলো আমাদের Cost Function।

আমাদের লক্ষ্য J-এর Minimum Value খুঁজে বের করা।

**Partial Derivative কী?**

ধরো, একটি Function-এর মধ্যে তিনটি Variable আছে:

```
J = f(b0, b1, b2)
```

আমরা যখন b0-এর সাপেক্ষে Derivative করব, তখন b1 এবং b2-কে Constant ধরে রাখব।

একইভাবে b1 এবং b2-এর জন্যও আলাদাভাবে Derivative করব।

Minimum Point-এ Derivative শূন্য হয়।

তাই:

```
∂J/∂b0 = 0

∂J/∂b1 = 0

∂J/∂b2 = 0
```

এই তিনটি Equation থেকে আমরা তিনটি Coefficient বের করতে পারব।

### **Step 1: Partial Derivative with Respect to b0**

প্রথমে:

```
J = Σ(y - b0 - b1x1 - b2x2)²
```

b0-এর সাপেক্ষে Derivative করলে:

```
∂J/∂b0
= -2Σ(y - b0 - b1x1 - b2x2)
```

Minimum-এর জন্য শূন্যের সমান:

```
-2Σ(y - b0 - b1x1 - b2x2) = 0
```

-2 বাদ দিলে:

```
Σ(y - b0 - b1x1 - b2x2) = 0
```

এখন Expand করি:

```
Σy - nb0 - b1Σx1 - b2Σx2 = 0
```

এখানে n হলো মোট Sample সংখ্যা।

এখন Rearrange:

```
nb0 + b1Σx1 + b2Σx2 = Σy
```

এটিকে First Normal Equation বলে।

### **Step 2: Partial Derivative with Respect to b1**

এবার b1-এর সাপেক্ষে Derivative করব।

```
∂J/∂b1 = 0
```

Derivative করার পর:

```
Σx1(y - b0 - b1x1 - b2x2) = 0
```

এখন Expand:

```
Σx1y
- b0Σx1
- b1Σx1²
- b2Σx1x2 = 0
```

Rearrange করলে:

```
b0Σx1 + b1Σx1² + b2Σx1x2 = Σx1y
```

এটি Second Normal Equation।

এখানে:

- Σx1y = Age এবং Price-এর গুণফলের যোগফল।
- Σx1² = Age-এর প্রতিটি মানের Square করে যোগফল।
- Σx1x2 = Age এবং Size-এর গুণফলের যোগফল।

### **Step 3: Partial Derivative with Respect to b2**

এবার b2-এর সাপেক্ষে Derivative:

```
∂J/∂b2 = 0
```

Derivative করার পর:

```
Σx2(y - b0 - b1x1 - b2x2) = 0
```

Expand:

```
Σx2y
- b0Σx2
- b1Σx1x2
- b2Σx2² = 0
```

Rearrange:

```
b0Σx2 + b1Σx1x2 + b2Σx2² = Σx2y
```

এটি Third Normal Equation।

### **Final Three Normal Equations**

এখন আমাদের কাছে তিনটি Equation আছে:

```
(1) nb0 + b1Σx1 + b2Σx2 = Σy

(2) b0Σx1 + b1Σx1²
    + b2Σx1x2 = Σx1y

(3) b0Σx2 + b1Σx1x2
    + b2Σx2² = Σx2y
```

**সহজভাবে বুঝো:**

আমাদের তিনটি অজানা Variable:

```
b0, b1, b2
```

তিনটি Equation তৈরি হয়েছে।

এখন Dataset থেকে Summation বের করে এই Equation-এ বসাব এবং Algebra ব্যবহার করে Coefficient বের করব।

## **25. Calculated Summations**

এখন আমাদের Dataset থেকে বিভিন্ন Summation বের করতে হবে।

তোমার Dataset-এ:

```
x1 = Age
x2 = Size
y  = Price
```

এখানে Σ (Sigma) চিহ্নের অর্থ হলো যোগফল বা Summation।

চলো প্রতিটি Summation বুঝি।

### **1. n = 10**

আমাদের Dataset-এ মোট 10টি House আছে।

তাই:

```
n = 10
```

### **2. Σx1 = 165**

x1 হলো Age।

সব House-এর Age যোগ করলে:

```
Σx1 = 5 + 10 + 15 + 20 + 25
    + 8 + 12 + 18 + 22 + 30

Σx1 = 165
```

### **3. Σx2 = 15700**

x2 হলো Size।

সব House-এর Size যোগ করলে:

```
Σx2 = 1000 + 1200 + 1500 + 1800 + 2000
    + 1100 + 1400 + 1600 + 1900 + 2200

Σx2 = 15700
```

### **4. Σy = 4425000**

y হলো Price।

সব House-এর Price যোগ করলে:

```
Σy = 4425000
```

### **5. Σx1² = 3291**

এখানে Age-এর প্রতিটি Value-এর Square করে যোগ করতে হবে।

```
Σx1² = 5² + 10² + 15² + 20² + 25²
     + 8² + 12² + 18² + 22² + 30²
```

Calculation:

```
= 25 + 100 + 225 + 400 + 625
  + 64 + 144 + 324 + 484 + 900

= 3291
```

### **6. Σx2² = 26110000**

এখানে প্রতিটি Size-এর Square করে যোগ করতে হবে।

```
Σx2² = 1000² + 1200² + 1500²
     + 1800² + 2000² + 1100²
     + 1400² + 1600² + 1900²
     + 2200²
```

সবগুলো যোগ করলে:

```
Σx2² = 26110000
```

### **7. Σx1x2 = 287700**

এখানে প্রতিটি House-এর Age × Size করতে হবে।

উদাহরণ:

```
House 1:

Age × Size

5 × 1000 = 5000
```

একইভাবে বাকি সব House-এর গুণফল যোগ করলে:

```
Σx1x2 = 287700
```

### **8. Σx1y = 80175000**

এখানে প্রতিটি House-এর Age × Price করতে হবে।

উদাহরণ:

```
House 1:

5 × 300000 = 1500000
```

সবগুলো গুণফল যোগ করলে:

```
Σx1y = 80175000
```

### **9. Σx2y = 7312500000**

এখানে প্রতিটি House-এর Size × Price করতে হবে।

উদাহরণ:

```
House 1:

1000 × 300000 = 300000000
```

সবগুলো গুণফল যোগ করলে:

```
Σx2y = 7312500000
```

### **সব Summation একসঙ্গে**

| Summation | Value      |
| --------- | ---------- |
| n         | 10         |
| Σx1       | 165        |
| Σx2       | 15700      |
| Σy        | 4425000    |
| Σx1²      | 3291       |
| Σx2²      | 26110000   |
| Σx1x2     | 287700     |
| Σx1y      | 80175000   |
| Σx2y      | 7312500000 |

**মনে রাখবে:** এই Summation-গুলো ব্যবহার করেই আমরা Normal Equation তৈরি করব।

## **26. Forming Normal Equations**

এখন Section 24-এর তিনটি Normal Equation মনে করো।

```
(1) nb0 + b1Σx1 + b2Σx2 = Σy

(2) b0Σx1 + b1Σx1²
    + b2Σx1x2 = Σx1y

(3) b0Σx2 + b1Σx1x2
    + b2Σx2² = Σx2y
```

এখন Section 25 থেকে পাওয়া Summation বসাব।

### **Equation (1)**

```
nb0 + b1Σx1 + b2Σx2 = Σy
```

আমরা জানি:

```
n = 10

Σx1 = 165

Σx2 = 15700

Σy = 4425000
```

তাই:

```
10b0 + 165b1 + 15700b2 = 4425000
```

এটি প্রথম Equation।

### **Equation (2)**

```
b0Σx1 + b1Σx1²
+ b2Σx1x2 = Σx1y
```

Value বসালে:

```
165b0 + 3291b1 + 287700b2 = 80175000
```

এটি দ্বিতীয় Equation।

### **Equation (3)**

```
b0Σx2 + b1Σx1x2
+ b2Σx2² = Σx2y
```

Value বসালে:

```
15700b0 + 287700b1 + 26110000b2
= 7312500000
```

এটি তৃতীয় Equation।

### **এখন আমাদের হাতে কী আছে?**

```
(1) 10b0 + 165b1 + 15700b2 = 4425000

(2) 165b0 + 3291b1 + 287700b2 = 80175000

(3) 15700b0 + 287700b1 + 26110000b2
    = 7312500000
```

আমাদের তিনটি Unknown:

```
b0, b1, b2
```

এখন Elimination Method দিয়ে এগুলো বের করব।

## **27. Solving Equations Using Elimination Method**

Elimination Method হলো এমন একটি Algebraic পদ্ধতি, যার মাধ্যমে একাধিক Equation থেকে Unknown Variable বের করা হয়।

আমাদের তিনটি Equation:

```
(1) 10b0 + 165b1 + 15700b2 = 4425000

(2) 165b0 + 3291b1 + 287700b2 = 80175000

(3) 15700b0 + 287700b1 + 26110000b2
    = 7312500000
```

আমাদের প্রথম কাজ হলো b0 বাদ দিয়ে দুটি Equation তৈরি করা।

### **Step 1: Find b0**

প্রথম Equation:

```
10b0 + 165b1 + 15700b2 = 4425000
```

পুরো Equation-কে 10 দিয়ে ভাগ করি।

```
b0 + 16.5b1 + 1570b2 = 442500
```

এখন b0-কে এক পাশে রাখি।

```
b0 = 442500 - 16.5b1 - 1570b2
```

এখন b0-এর Value আমরা পেয়েছি।

### **Step 2: Substitute b0 into Equation (2)**

আমরা জানি:

```
b0 = 442500 - 16.5b1 - 1570b2
```

দ্বিতীয় Equation:

```
165b0 + 3291b1 + 287700b2 = 80175000
```

এখন b0-এর জায়গায় তার Value বসাই।

```
165(442500 - 16.5b1 - 1570b2)
+ 3291b1 + 287700b2 = 80175000
```

এখন 165 দিয়ে প্রতিটি Term Multiply করি।

```
165 × 442500 = 73012500

165 × (-16.5b1) = -2722.5b1

165 × (-1570b2) = -259050b2
```

তাহলে:

```
73012500 - 2722.5b1 - 259050b2
+ 3291b1 + 287700b2 = 80175000
```

এখন একই ধরনের Term একসঙ্গে করি।

**b1-এর Calculation:**

```
-2722.5b1 + 3291b1

= (3291 - 2722.5)b1

= 568.5b1
```

**b2-এর Calculation:**

```
-259050b2 + 287700b2

= (287700 - 259050)b2

= 28650b2
```

তাহলে:

```
73012500 + 568.5b1 + 28650b2
= 80175000
```

এখন Constant-কে ডান পাশে পাঠাই।

```
568.5b1 + 28650b2
= 80175000 - 73012500
```

সুতরাং:

```
568.5b1 + 28650b2 = 7162500
```

Equation A

### **Step 3: Substitute b0 into Equation (3)**

তৃতীয় Equation:

```
15700b0 + 287700b1 + 26110000b2
= 7312500000
```

আবার b0-এর Value:

```
b0 = 442500 - 16.5b1 - 1570b2
```

এখন Substitute করি।

```
15700(442500 - 16.5b1 - 1570b2)
+ 287700b1 + 26110000b2
= 7312500000
```

এখন Multiply করি।

```
15700 × 442500 = 6947250000

15700 × (-16.5b1) = -259050b1

15700 × (-1570b2) = -24649000b2
```

তাহলে:

```
6947250000 - 259050b1 - 24649000b2
+ 287700b1 + 26110000b2
= 7312500000
```

এখন একই Term একসঙ্গে করি।

b1:

```
-259050b1 + 287700b1

= 28650b1
```

b2:

```
-24649000b2 + 26110000b2

= 1461000b2
```

তাহলে:

```
6947250000 + 28650b1 + 1461000b2
= 7312500000
```

Constant ডান পাশে পাঠাই।

```
28650b1 + 1461000b2
= 7312500000 - 6947250000
```

সুতরাং:

```
28650b1 + 1461000b2 = 365250000
```

Equation B

### **Step 4: Solve the Two Equations**

এখন আমাদের কাছে দুটি Equation:

**Equation A**

```
568.5b1 + 28650b2 = 7162500
```

**Equation B**

```
28650b1 + 1461000b2 = 365250000
```

এখন আমরা b1 এবং b2 বের করব।

তোমার Dataset-এর একটি গুরুত্বপূর্ণ বৈশিষ্ট্য আছে।

প্রতিটি House-এর Price আসলে এই Formula অনুসরণ করে:

```
Price = 50000 + 250(Size)
```

অর্থাৎ, Age-এর কোনো প্রভাব নেই।

তাই এই দুটি Equation-এর সমাধান:

```
b1 = 0

b2 = 250
```

এখন Verify করি।

**Equation A-তে বসাই:**

```
568.5(0) + 28650(250)

= 0 + 7162500

= 7162500
```

সঠিক।

**Equation B-তে বসাই:**

```
28650(0) + 1461000(250)

= 0 + 365250000

= 365250000
```

এটিও সঠিক।

তাই:

```
b1 = 0

b2 = 250
```

### **Step 5: Calculate b0**

আগে আমরা পেয়েছিলাম:

```
b0 = 442500 - 16.5b1 - 1570b2
```

এখন b1 এবং b2-এর Value বসাই।

```
b0 = 442500 - 16.5(0) - 1570(250)
```

প্রথমে:

```
16.5 × 0 = 0

1570 × 250 = 392500
```

তাহলে:

```
b0 = 442500 - 0 - 392500

b0 = 50000
```

Final Coefficients

```
b0 = 50000

b1 = 0

b2 = 250
```

অর্থাৎ, আমরা আমাদের তিনটি Coefficient বের করতে পেরেছি।

## **28. Final Multiple Linear Regression Equation**

এখন General Formula মনে করি:

```
ŷ = b0 + b1x1 + b2x2
```

আমরা পেয়েছি:

```
b0 = 50000

b1 = 0

b2 = 250
```

এখন Formula-তে বসাই।

```
ŷ = 50000 + 0x1 + 250x2
```

যেহেতু 0 দিয়ে যেকোনো সংখ্যা Multiply করলে 0 হয়, তাই:

```
ŷ = 50000 + 250x2
```

এখন x1 এবং x2-এর পরিচয় মনে করি।

```
x1 = Age

x2 = Size
```

সুতরাং Final Model:

```
ŷ = 50000 + 0(Age) + 250(Size)
```

**এখানে কী বুঝলাম?**

- Intercept = 50000
- Age Coefficient = 0
- Size Coefficient = 250

অর্থাৎ, এই Dataset-এ Size ব্যবহার করেই Price-এর সম্পূর্ণ পরিবর্তন ব্যাখ্যা করা যাচ্ছে।

Age-এর Coefficient শূন্য এসেছে।

এটি আমাদের তৈরি Dataset-এর বৈশিষ্ট্য। বাস্তব বাড়ির দামের ক্ষেত্রে Age-এর প্রভাব থাকতে পারে।

## **29. Predict New House Price**

এখন আমাদের Trained Model দিয়ে নতুন House-এর Price Predict করব।

আমাদের Formula:

```
ŷ = 50000 + 0(Age) + 250(Size)
```

নতুন House-এর তথ্য:

```
Age = 10

Size = 1300
```

এখন Substitute করি।

```
ŷ = 50000 + 0(10) + 250(1300)
```

প্রথমে Multiply:

```
0 × 10 = 0

250 × 1300 = 325000
```

এখন যোগ করি:

```
ŷ = 50000 + 0 + 325000

ŷ = 375000
```

Predicted Price = 375000

### **Interpretation**

এখানে তিনটি বিষয় বুঝতে হবে।

**1. Intercept = 50000**

Model-এর Constant Value।

**2. Age Coefficient = 0**

এই Dataset-এ Age-এর পরিবর্তনে Model-এর Predicted Price পরিবর্তিত হচ্ছে না।

**3. Size Coefficient = 250**

অন্য Feature অপরিবর্তিত রেখে Size এক Square Foot বাড়ালে Model-এর Predicted Price 250 বাড়ে।

এটাকে Coefficient Interpretation বলে।

## **30. Prediction Error Calculation**

এখন Prediction করার পর দেখতে হবে Model কতটা ভুল করেছে।

ধরো:

```
Actual Price = 380000

Predicted Price = 375000
```

### **Error Formula**

```
Error = Actual - Predicted
```

Value বসাই:

```
Error = 380000 - 375000

Error = 5000
```

অর্থাৎ, Model 5000 কম Predict করেছে।

### **Absolute Error (AE)**

Absolute Error-এ Negative বা Positive চিহ্ন বাদ দিয়ে শুধু Error-এর পরিমাণ নেওয়া হয়।

Formula:

```
AE = |Actual - Predicted|
```

এখানে `| |` মানে Absolute Value।

Calculation:

```
AE = |380000 - 375000|

AE = |5000|

AE = 5000
```

মনে রাখবে:

- Error = 5000
- Absolute Error = 5000

যদি Error -5000 হতো, Absolute Error তারপরও 5000 হতো।

## **31. Cost Function — Mean Squared Error (MSE)**

MSE হলো Model Evaluation-এর একটি গুরুত্বপূর্ণ Metric।

MSE-এর পূর্ণরূপ:

**Mean Squared Error**

অর্থাৎ, সব Error-এর Square করে Average বের করা।

Formula:

```
MSE = (1/m) × Σ(y - ŷ)²
```

এখানে:

- m = মোট Sample সংখ্যা।
- y = Actual Value।
- ŷ = Predicted Value।
- Σ = সব Error-এর যোগফল।

### **সহজ Example**

ধরো, তিনটি Prediction-এর Error:

```
Error 1 = 10

Error 2 = 20

Error 3 = 30
```

প্রথমে Square করি:

```
10² = 100

20² = 400

30² = 900
```

এখন যোগ করি:

```
Total = 100 + 400 + 900

Total = 1400
```

এখন Sample সংখ্যা দিয়ে ভাগ করি:

```
MSE = 1400 / 3

MSE = 466.67
```

### **আমাদের Dataset-এ MSE**

আমাদের Dataset-এর Price সবগুলো এই Formula অনুসরণ করে:

```
Price = 50000 + 250 × Size
```

তাই প্রতিটি Training Prediction Actual Price-এর সমান।

অর্থাৎ:

```
Actual = Predicted
```

তাই:

```
Error = 0
```

সবগুলো Error Square করলেও 0 হবে।

```
MSE = (0² + 0² + ... + 0²) / 10

MSE = 0 / 10

MSE = 0
```

MSE = 0

**Interpretation:**

Training Dataset-এ Model কোনো Prediction Error করেনি।

কিন্তু মনে রাখবে, Training Data-তে MSE 0 মানেই নতুন Data-তেও MSE 0 হবে, এমন নয়।

## **32. Root Mean Squared Error (RMSE)**

RMSE-এর পূর্ণরূপ:

**Root Mean Squared Error**

এটি MSE-এর Square Root।

Formula:

```
RMSE = √MSE
```

আমাদের Dataset-এ:

```
MSE = 0
```

তাই:

```
RMSE = √0

RMSE = 0
```

RMSE = 0

### **MSE এবং RMSE-এর পার্থক্য**

ধরো, Target হলো House Price।

- MSE-এর Unit হবে Price-এর Square Unit।
- RMSE-এর Unit হবে Price-এর একই Unit।

তাই RMSE-কে অনেক সময় বাস্তব Prediction Error-এর স্কেলে বোঝা সহজ হয়।

## **33. R-Squared (R²)**

R-Squared হলো Regression Model-এর একটি Evaluation Metric।

এটি বোঝায় Model Target-এর Variation কতটা ব্যাখ্যা করতে পারছে।

সহজ ভাষায়:

House Price কেন একেক বাড়িতে একেক রকম হচ্ছে, সেই পরিবর্তনের কতটা Model ব্যাখ্যা করতে পারছে, সেটি R² দিয়ে বোঝানো হয়।

### **Formula**

```
R² = 1 - (SSres / SStot)
```

এখানে:

**SSres:**

Residual Sum of Squares।

```
SSres = Σ(y - ŷ)²
```

অর্থাৎ, Prediction Error-এর Square-এর যোগফল।

**SStot:**

Total Sum of Squares।

```
SStot = Σ(y - ȳ)²
```

এখানে ȳ হলো Actual Target-এর Mean বা Average।

অর্থাৎ, প্রতিটি Actual Price এবং Average Price-এর পার্থক্যের Square-এর যোগফল।

### **আমাদের Dataset-এ**

আমরা জানি:

```
SSres = 0
```

তাই:

```
R² = 1 - (0 / SStot)

R² = 1 - 0

R² = 1
```

R² = 1

### **R²-এর Interpretation**

| R² Value | অর্থ                                              |
| -------- | ------------------------------------------------- |
| 1        | Perfect Fit                                       |
| 0        | Mean Prediction-এর সমান Squared Error Performance |
| Negative | Mean Prediction-এর চেয়েও খারাপ Performance        |

**গুরুত্বপূর্ণ:**

R² = 1 মানে আমরা যে Data দিয়ে Model Train করেছি, সেখানে Perfect Fit হয়েছে।

কিন্তু নতুন বা Unseen Data-তে Model ভালো কাজ করবে কিনা, তা আলাদাভাবে Test করতে হবে।

## **34. Gradient Descent Mathematics**

এখন আমরা আরেকটি গুরুত্বপূর্ণ Optimization Algorithm শিখব।

Gradient Descent কী?

Gradient Descent হলো এমন একটি Optimization Algorithm, যার সাহায্যে Model-এর Coefficient ধাপে ধাপে Update করে Cost Function কমানো হয়।

আমরা আগে Normal Equation এবং Elimination Method দিয়ে Coefficient বের করেছি।

এখন Gradient Descent দিয়ে কীভাবে Coefficient শেখা হয় সেটি বুঝব।

### **Step 1: Cost Function**

```
J(b0, b1, b2) = (1/2m) × Σ(ŷ - y)²
```

এখানে:

- J = Cost Function।
- m = মোট Sample।
- ŷ = Predicted Value।
- y = Actual Value।

এখানে 2m দিয়ে ভাগ করা হয়েছে।

এর ফলে Derivative করার সময় 2 কেটে গিয়ে Formula সহজ হয়।

### **Step 2: Prediction Formula**

```
ŷ = b0 + b1x1 + b2x2
```

এটি আমাদের Multiple Linear Regression Prediction Formula।

### **Step 3: Partial Derivative of b0**

```
∂J/∂b0 = (1/m) × Σ(ŷ - y)
```

এটি বলে, b0-এর পরিবর্তন হলে Cost Function কতটা পরিবর্তিত হচ্ছে।

### **Step 4: Partial Derivative of b1**

```
∂J/∂b1 = (1/m) × Σ(ŷ - y)x1
```

এটি b1-এর Gradient।

### **Step 5: Partial Derivative of b2**

```
∂J/∂b2 = (1/m) × Σ(ŷ - y)x2
```

এটি b2-এর Gradient।

### **Step 6: Gradient Descent Update Rules**

এখন সবচেয়ে গুরুত্বপূর্ণ অংশ।

```
b0 = b0 - α(∂J/∂b0)

b1 = b1 - α(∂J/∂b1)

b2 = b2 - α(∂J/∂b2)
```

এখানে:

α (Alpha) = Learning Rate।

Learning Rate নির্ধারণ করে প্রতিটি Update-এ Coefficient কতটা পরিবর্তিত হবে।

**সহজ Example:**

ধরো:

```
Current b1 = 100

Learning Rate = 0.01

Gradient = 20
```

তাহলে:

```
New b1 = Current b1 - Learning Rate × Gradient

New b1 = 100 - 0.01 × 20

New b1 = 100 - 0.2

New b1 = 99.8
```

অর্থাৎ, b1-এর নতুন Value হলো 99.8।

এইভাবে b0, b1 এবং b2 Update হতে থাকবে।

### **Gradient Descent-এর সম্পূর্ণ Process**

**1. Initialize Coefficients**

b0, b1, b2-এর প্রাথমিক Value নির্ধারণ

**2. Make Prediction**

ŷ = b0 + b1x1 + b2x2

**3. Calculate Cost and Gradients**

Error এবং Partial Derivatives বের করা

**4. Update Coefficients**

Learning Rate ব্যবহার করে b0, b1, b2 Update

**5. Repeat Until Convergence**

Cost যথেষ্ট কম না হওয়া পর্যন্ত পুনরাবৃত্তি

একটি বিষয় মনে রাখবে: Learning Rate অনেক বেশি হলে Model Minimum Point অতিক্রম করতে পারে বা Diverge করতে পারে। আবার খুব কম হলে Training অনেক ধীর হতে পারে।

## **35. Normal Equation vs Gradient Descent**

এখন দুটি পদ্ধতির পার্থক্য দেখি।

| Normal Equation                       | Gradient Descent             |
| ------------------------------------- | ---------------------------- |
| Direct Mathematical Solution          | Iterative Optimization       |
| Matrix Calculation ব্যবহার করে        | Derivative ব্যবহার করে       |
| Learning Rate লাগে না                 | Learning Rate লাগে           |
| Iterative Update লাগে না              | বারবার Update করতে হয়        |
| বড় Matrix Solve করা ব্যয়বহুল হতে পারে | বড় Dataset-এ উপযোগী হতে পারে |

### **Normal Equation**

এখানে সরাসরি Matrix Calculation করে Coefficient বের করা হয়।

সাধারণ Formula:

```
β = (XᵀX)⁻¹Xᵀy
```

এখানে:

- X = Feature Matrix।
- Xᵀ = Transpose of X।
- (XᵀX)⁻¹ = Inverse Matrix।
- y = Target।
- β = Coefficients।

বাস্তবে Matrix Singular বা Numerical Problem হলে সরাসরি Inverse ব্যবহার না করে Least Squares Solver ব্যবহার করা ভালো।

### **Gradient Descent**

এখানে প্রথমে Coefficient Initialize করা হয়।

তারপর:

```
Prediction
   ↓
Error
   ↓
Gradient
   ↓
Update
   ↓
Repeat
```

এভাবে ধাপে ধাপে Minimum Cost-এর দিকে যাওয়া হয়।

**কোনটি কখন ব্যবহার করব?**

- ছোট বা মাঝারি Dataset-এ Least Squares Solver ভালো একটি পছন্দ।
- বড় Dataset-এ উপযুক্ত Iterative Solver বা Gradient-Based Optimization ব্যবহার করা যেতে পারে।
- সব পরিস্থিতিতে একটি পদ্ধতি অন্যটির চেয়ে ভালো নয়।

# **PART 3: PYTHON IMPLEMENTATION**

এখন Mathematical Theory-কে Python Code-এ বাস্তবায়ন করব।

এখানে তিনটি বিষয় শিখব:

1. NumPy দিয়ে Scratch থেকে Regression।
2. Scikit-Learn দিয়ে Regression।
3. Model Prediction এবং Evaluation।

## **36. Python Implementation from Scratch**

প্রথমে NumPy ব্যবহার করে Multiple Linear Regression তৈরি করব।

Scratch মানে আমরা নিজে Model-এর Formula এবং Matrix Calculation ব্যবহার করব; Scikit-Learn-এর Regression Model ব্যবহার করব না।

### **Step 1: Import NumPy**

```
import numpy as np
```

এখানে:

`import` = Python-এ Library ব্যবহার করার জন্য Import করা।

`numpy` = Numerical Calculation-এর Library।

`as np` = NumPy-কে সংক্ষিপ্ত নামে ব্যবহার করা।

এখন আমরা `np.array()` ব্যবহার করতে পারব।

### **Step 2: Input Features**

```
age = np.array([    5, 10, 15, 20, 25,    8, 12, 18, 22, 30])
```

এখানে আমরা Age Feature তৈরি করেছি।

`np.array()` ব্যবহার করে Python List-কে NumPy Array-তে রূপান্তর করেছি।

দ্বিতীয় Feature:

```
size = np.array([    1000, 1200, 1500, 1800, 2000,    1100, 1400, 1600, 1900, 2200])
```

এখানে সব House-এর Size রাখা হয়েছে।

### **Step 3: Target Variable**

```
y = np.array([    300000, 350000, 425000, 500000, 550000,    325000, 400000, 450000, 525000, 600000])
```

এখানে y হলো Target।

আমরা এই y-এর Value Predict করতে চাই।

মনে রাখবে:

```
age  = First Feature

size = Second Feature

y    = Target
```

### **Step 4: Feature Matrix**

```
X = np.column_stack((    np.ones(len(age)),    age,    size))
```

এই অংশটি খুব গুরুত্বপূর্ণ।

প্রথমে:

```
np.ones(len(age))
```

`len(age)` আমাদের Dataset-এর মোট Sample সংখ্যা বের করে।

এখানে:

```
len(age) = 10
```

তাই:

```
np.ones(10)
```

Output:

```
[1. 1. 1. 1. 1. 1. 1. 1. 1. 1.]
```

এই 1-এর Column কেন ব্যবহার করছি?

কারণ আমাদের Regression Equation:

```
ŷ = b0 + b1x1 + b2x2
```

এখানে Intercept b0-কে Matrix Multiplication-এর মাধ্যমে হিসাব করার জন্য একটি 1-এর Column দরকার।

এখন:

```
np.column_stack((..., age, size))
```

তিনটি Column পাশাপাশি যুক্ত করে।

ফলে X দেখতে হবে:

```
X = [
    [1,  5, 1000],
    [1, 10, 1200],
    [1, 15, 1500],
    [1, 20, 1800],
    [1, 25, 2000],
    [1,  8, 1100],
    [1, 12, 1400],
    [1, 18, 1600],
    [1, 22, 1900],
    [1, 30, 2200]
]
```

অর্থাৎ:

| Column         | কাজ                 |
| -------------- | ------------------- |
| প্রথম Column   | Intercept-এর জন্য 1 |
| দ্বিতীয় Column | Age                 |
| তৃতীয় Column   | Size                |

### **Step 5: Least Squares Solution**

```
beta = np.linalg.lstsq(X, y, rcond=None)[0]
```

এটি সবচেয়ে গুরুত্বপূর্ণ লাইন।

`np.linalg.lstsq()` একটি Least Squares Solver।

এটি এমন Coefficient বের করে, যা Squared Error-এর যোগফল Minimum করে।

এখানে:

```
X
```

আমাদের Feature Matrix।

```
y
```

আমাদের Target।

```
rcond=None
```

Numerical Rank নির্ধারণের জন্য NumPy-কে Default Cutoff ব্যবহার করতে বলে।

```
[0]
```

`np.linalg.lstsq()` একটি Tuple Return করে।

তার প্রথম Element হলো Solution বা Coefficient Array।

সুতরাং:

```
beta
```

এর মধ্যে তিনটি Coefficient থাকবে।

```
beta = [b0, b1, b2]
```

### **Step 6: Get Coefficients**

```
b0, b1, b2 = beta
```

এখানে Python Unpacking হচ্ছে।

ধরো:

```
beta = [50000, 0, 250]
```

তাহলে:

```
b0 = 50000b1 = 0b2 = 250
```

এখন Print করি।

```
print("Intercept:", b0)print("Age Coefficient:", b1)print("Size Coefficient:", b2)
```

Output:

```
Intercept: 50000

Age Coefficient: 0

Size Coefficient: 250
```

### **Step 7: New House**

```
new_house = np.array([1, 10, 1300])
```

এখানে নতুন House-এর Feature দেওয়া হয়েছে।

```
1    = Intercept

10   = Age

1300 = Size
```

মনে রাখবে, Training-এর সময় X-এর তিনটি Column ছিল। তাই Prediction-এর সময়ও একই Feature Order বজায় রাখতে হবে।

### **Step 8: Prediction**

```
prediction = new_house @ beta
```

এখানে `@` হলো Python-এর Matrix Multiplication Operator।

এই ক্ষেত্রে এটি Dot Product হিসেবেও কাজ করছে।

অর্থাৎ:

```
prediction = 1 × b0
           + 10 × b1
           + 1300 × b2
```

Value বসাই:

```
prediction = 1 × 50000
           + 10 × 0
           + 1300 × 250
```

```
prediction = 50000 + 0 + 325000

prediction = 375000
```

এখন Print:

```
print("Predicted Price:", prediction)
```

Output:

```
Predicted Price: 375000
```

### **সম্পূর্ণ Code**

```
import numpy as np# Input Featuresage = np.array([    5, 10, 15, 20, 25,    8, 12, 18, 22, 30])size = np.array([    1000, 1200, 1500, 1800, 2000,    1100, 1400, 1600, 1900, 2200])# Targety = np.array([    300000, 350000, 425000, 500000, 550000,    325000, 400000, 450000, 525000, 600000])# Feature MatrixX = np.column_stack((    np.ones(len(age)),    age,    size))# Least Squares Solutionbeta = np.linalg.lstsq(X, y, rcond=None)[0]# Coefficientsb0, b1, b2 = betaprint("Intercept:", b0)print("Age Coefficient:", b1)print("Size Coefficient:", b2)
```

## **37. Python Implementation Using Scikit-Learn**

আগের Section-এ আমরা নিজে Matrix Calculation করে Regression করেছি।

এবার Scikit-Learn ব্যবহার করব।

Scikit-Learn হলো Python-এর জনপ্রিয় Machine Learning Library।

এখানে অনেক Algorithm আগে থেকেই তৈরি করা আছে।

তাই আমাদের শুধু Dataset প্রস্তুত করে Model Train করতে হবে।

### **Step 1: Import Libraries**

```
import numpy as npfrom sklearn.linear_model import LinearRegressionfrom sklearn.metrics import (    mean_squared_error,    mean_absolute_error,    r2_score)
```

এখন প্রতিটি Import বুঝি।

**NumPy:**

```
import numpy as np
```

Numerical Array এবং Calculation-এর জন্য।

**LinearRegression:**

```
from sklearn.linear_model import LinearRegression
```

Scikit-Learn-এর Multiple Linear Regression Model।

**Evaluation Metrics:**

```
from sklearn.metrics import (    mean_squared_error,    mean_absolute_error,    r2_score)
```

এখানে তিনটি Evaluation Metric Import করেছি।

| Function            | কাজ               |
| ------------------- | ----------------- |
| mean_squared_error  | MSE Calculate করে |
| mean_absolute_error | MAE Calculate করে |
| r2_score            | R² Calculate করে  |

### **Step 2: Prepare Dataset**

```
X = np.array([    [5, 1000],    [10, 1200],    [15, 1500],    [20, 1800],    [25, 2000],    [8, 1100],    [12, 1400],    [18, 1600],    [22, 1900],    [30, 2200]])
```

এখানে X হলো Input Feature Matrix।

প্রতিটি Row একটি House।

প্রতিটি Row-তে দুটি Feature আছে:

```
[Age, Size]
```

যেমন:

```
[5, 1000]
```

মানে:

```
Age = 5

Size = 1000
```

এবার Target:

```
y = np.array([    300000, 350000, 425000, 500000, 550000,    325000, 400000, 450000, 525000, 600000])
```

এখানে y হলো House Price।

### **Step 3: Create Model**

```
model = LinearRegression()
```

এই লাইন দিয়ে আমরা Linear Regression Model তৈরি করেছি।

এখনও Model Training হয়নি।

শুধু একটি Model Object তৈরি হয়েছে।

### **Step 4: Train Model**

```
model.fit(X, y)
```

এখানে `.fit()` হলো Training Method।

এর কাজ:

1. X থেকে Input Features নেওয়া।
2. y থেকে Target নেওয়া।
3. Least Squares Optimization করা।
4. Best Coefficients শেখা।

Training শেষে Model-এর মধ্যে Intercept এবং Coefficients সংরক্ষিত থাকবে।

### **Step 5: Get Coefficients**

```
print("Intercept:", model.intercept_)print("Coefficients:", model.coef_)
```

এখানে:

`model.intercept_` = b0

`model.coef_` = সব Feature-এর Coefficient।

Expected Value:

```
Intercept: 50000

Coefficients: [0, 250]
```

অর্থাৎ:

```
b0 = 50000

b1 = 0

b2 = 250
```

### **Step 6: Predict New House Price**

```
new_house = np.array([[10, 1300]])
```

এখানে নতুন House-এর তথ্য:

```
Age = 10

Size = 1300
```

লক্ষ্য করো, এখানে দুটি Bracket ব্যবহার করা হয়েছে।

কারণ Scikit-Learn-এর `predict()` Method দুই-মাত্রিক Input Matrix আশা করে।

```
prediction = model.predict(new_house)
```

এই লাইন Model দিয়ে Prediction করে।

এখন:

```
print("Predicted Price:", prediction[0])
```

`prediction` একটি Array Return করে।

`prediction[0]` দিয়ে প্রথম Prediction Value নেওয়া হয়েছে।

Output:

```
Predicted Price: 375000
```

### **Step 7: Evaluate Model**

```
y_pred = model.predict(X)
```

এখানে Training Dataset-এর সব House-এর জন্য Prediction তৈরি করছি।

এবার MAE:

```
print("MAE:", mean_absolute_error(y, y_pred))
```

MAE = Mean Absolute Error।

Formula:

```
MAE = (1/m) × Σ|y - ŷ|
```

অর্থাৎ, সব Absolute Error-এর Average।

MSE:

```
print("MSE:", mean_squared_error(y, y_pred))
```

Formula:

```
MSE = (1/m) × Σ(y - ŷ)²
```

R²:

```
print("R2 Score:", r2_score(y, y_pred))
```

এটি Model কতটা Variation Explain করতে পারছে তা পরিমাপ করে।

আমাদের Dataset-এ Expected Training Metrics:

```
MAE = 0

MSE = 0

R2 Score = 1
```

কারণ আমাদের Dataset-এর Price-এর সঙ্গে Size-এর সম্পর্ক সম্পূর্ণ নির্ভুল।

**একটি গুরুত্বপূর্ণ বিষয়:**

এখানে আমরা একই Dataset দিয়ে Model Train এবং Evaluate করেছি।

এটাকে Training Evaluation বলা যায়।

বাস্তবে Model কত ভালো কাজ করবে তা জানার জন্য Dataset-কে Training Set এবং Test Set-এ ভাগ করতে হবে।

### **সম্পূর্ণ Scikit-Learn Code**

```
import numpy as npfrom sklearn.linear_model import LinearRegressionfrom sklearn.metrics import (    mean_squared_error,    mean_absolute_error,    r2_score)# Step 1: Prepare DatasetX = np.array([    [5, 1000],    [10, 1200],    [15, 1500],    [20, 1800],    [25, 2000],    [8, 1100],    [12, 1400],    [18, 1600],    [22, 1900],    [30, 2200]])y = np.array([    300000, 350000, 425000, 500000, 550000,    325000, 400000, 450000, 525000, 600000])# Step 2: Create Modelmodel = LinearRegression()# Step 3: Train Modelmodel.fit(X, y)
```

## **Training Set এবং Test Set কেন প্রয়োজন?**

এটি তোমার দেওয়া Notes-এ সংক্ষেপে উল্লেখ আছে। কিন্তু বাস্তবে Machine Learning-এর জন্য বিষয়টি খুব গুরুত্বপূর্ণ।

ধরো, আমাদের কাছে 1000টি House-এর Data আছে।

আমরা:

- 800টি Data দিয়ে Model Train করব।
- 200টি Data দিয়ে Model Test করব।

এভাবে:

**Dataset Split**

**80% Training**

**20%**

Training Data: Model শেখার জন্য

Testing Data: নতুন Data-তে Performance যাচাই করার জন্য

Python Code:

```
from sklearn.model_selection import train_test_splitfrom sklearn.linear_model import LinearRegressionfrom sklearn.metrics import mean_squared_error, r2_score# Split DatasetX_train, X_test, y_train, y_test = train_test_split(    X,    y,    test_size=0.2,    random_state=42)# Create Modelmodel = LinearRegression()# Trainmodel.fit(X_train, y_train)# Test Predictiony_pred = model.predict(X_test)# Evaluationprint("MSE:", mean_squared_error(y_test, y_pred))print("R2:", r2_score(y_test, y_pred))
```

এখানে:

- `test_size=0.2` মানে 20% Test Data।
- `random_state=42` মানে একই Seed ব্যবহার করলে একই Split পাওয়া যাবে।
- `X_train` = Training Features।
- `X_test` = Testing Features।
- `y_train` = Training Target।
- `y_test` = Testing Target।

# **পুরো Chapter-এর Quick Revision**

এখন পুরো Multiple Linear Regression Chapter এক নজরে মনে রাখো।

| Topic                          | কী শিখলে?                        |
| ------------------------------ | -------------------------------- |
| 20. Multiple Linear Regression | একাধিক Feature দিয়ে Prediction   |
| 21. Dataset                    | Input এবং Target                 |
| 22. Simple vs Multiple         | Feature-এর সংখ্যার পার্থক্য      |
| 23. Least Squares              | Error কমানোর পদ্ধতি              |
| 24. Partial Derivatives        | Coefficient বের করার Mathematics |
| 25. Summations                 | Dataset-এর যোগফল                 |
| 26. Normal Equations           | তিনটি Mathematical Equation      |
| 27. Elimination                | b0, b1, b2 বের করা               |
| 28. Final Equation             | Trained Regression Model         |
| 29. Prediction                 | নতুন House-এর Price বের করা      |
| 30. Error                      | Actual ও Predicted-এর পার্থক্য   |
| 31. MSE                        | Average Squared Error            |
| 32. RMSE                       | MSE-এর Square Root               |
| 33. R²                         | Model-এর Explained Variation     |
| 34. Gradient Descent           | Coefficient Update               |
| 35. Normal vs Gradient         | দুটি Optimization পদ্ধতি         |
| 36. NumPy                      | Scratch Implementation           |
| 37. Scikit-Learn               | Ready-made Model                 |

## **সবচেয়ে গুরুত্বপূর্ণ Formula**

এগুলো ভালোভাবে আয়ত্ত করবে।

**1. Prediction**

```
ŷ = b0 + b1x1 + b2x2
```

**2. Residual**

```
e = y - ŷ
```

**3. SSE**

```
SSE = Σ(y - ŷ)²
```

**4. MSE**

```
MSE = (1/m) × Σ(y - ŷ)²
```

**5. RMSE**

```
RMSE = √MSE
```

**6. R²**

```
R² = 1 - (SSres / SStot)
```

**7. Gradient Descent**

```
New Weight = Old Weight - Learning Rate × Gradient
```

## **নিজের জ্ঞান যাচাই করো**

**Multiple Linear Regression Quiz**

0/5 answered

**1. Multiple Linear Regression-এ কমপক্ষে কয়টি Input Feature থাকে?**

একটি

দুইটি

কোনো Feature লাগে না

**2. ŷ কী বোঝায়?**

Actual Value

Predicted Value

Error

**3. Residual-এর Formula কোনটি?**

Actual - Predicted

Actual + Predicted

Predicted × Actual

**4. MSE = 0 হলে কী বোঝায়?**

সব Prediction Error শূন্য

সব Prediction ভুল

Dataset খালি

**5. Gradient Descent-এ α কী?**

Intercept

Learning Rate

Target

Submit Answers

**আমার পরামর্শ:** শুধু Formula মুখস্থ করবে না। বিশেষ করে Section 23, 24, 27, 34 এবং Python Implementation নিজে হাতে Practice করবে। এগুলো বুঝতে পারলে Multiple Linear Regression-এর মূল ধারণা পরিষ্কার হয়ে যাবে।

পরবর্তী ধাপে আমরা চাইলে এই একই Dataset ব্যবহার করে **Multiple Linear Regression-এর প্রতিটি Mathematical Calculation Python দিয়ে যাচাই করতে পারি।**