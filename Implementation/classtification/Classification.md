# CLASSIFICATION — COMPLETE MACHINE LEARNING NOTES

## Beginner → Intermediate → Advanced

---

# PART 1: INTRODUCTION TO CLASSIFICATION

## 1. What is Classification?

Classification হলো একটি Supervised Machine Learning technique, যা Input Features ব্যবহার করে কোনো Data কোন Category বা Class-এর অন্তর্ভুক্ত তা Predict করে।

সহজ ভাষায়:

Classification = Category Prediction

### Examples

- Email → Spam or Not Spam
- Patient → Disease or No Disease
- Student → Pass or Fail
- Transaction → Fraud or Not Fraud
- Image → Cat, Dog or Bird

### Example Dataset

| Hours Studied | Result |
|---:|---|
| 2 | Fail |
| 3 | Fail |
| 5 | Pass |
| 7 | Pass |
| 9 | Pass |

এখানে:

```text
Input (X) = Hours Studied
Output (Y) = Result

Classes = Pass, Fail
```

আমাদের Model শিখবে কত ঘণ্টা পড়াশোনা করলে Pass বা Fail হওয়ার সম্ভাবনা থাকে।

---

## 2. Regression vs Classification

| Regression | Classification |
|---|---|
| Numerical Value Predicts | Category Predicts |
| Continuous Output | Discrete Output |
| House Price | Spam Detection |
| Salary Prediction | Pass/Fail |
| Temperature Prediction | Disease Detection |
| Linear Regression | Logistic Regression |

মনে রাখবে:

```text
Regression = Number Prediction

Classification = Category Prediction
```

---

## 3. What is Supervised Learning?

Supervised Learning হলো Machine Learning-এর এমন একটি পদ্ধতি, যেখানে Model Labelled Dataset থেকে শেখে।

Dataset-এ দুই ধরনের Data থাকে:

```text
X = Input Features

Y = Target / Label
```

Example:

| Age | Salary | Purchased |
|---:|---:|---|
| 20 | 15000 | No |
| 25 | 25000 | No |
| 30 | 40000 | Yes |
| 35 | 50000 | Yes |

এখানে:

```text
X = Age, Salary

Y = Purchased
```

Model Input থেকে Output Predict করতে শেখে।

---

## 4. Feature, Target এবং Label

### Feature

Feature হলো Input Data, যেটা ব্যবহার করে Model Prediction করে।

Example:

```text
Age
Salary
Height
Weight
Study Hours
```

### Target

Target হলো যে Output আমরা Predict করতে চাই।

Example:

```text
Purchased
Pass / Fail
Spam / Not Spam
Disease / No Disease
```

### Label

Label হলো কোনো Data-এর নির্দিষ্ট Class বা Category।

Example:

```text
0 = No
1 = Yes
```

---

# PART 2: TYPES OF CLASSIFICATION

## 5. Binary Classification

Binary Classification-এ মাত্র দুটি Class থাকে।

Examples:

```text
0 = No
1 = Yes
```

আরও উদাহরণ:

```text
Spam / Not Spam

Pass / Fail

Disease / No Disease

Fraud / Not Fraud
```

Mathematical Representation:

```text
Y ∈ {0, 1}
```

---

## 6. Multiclass Classification

Multiclass Classification-এ দুইটির বেশি Class থাকে।

Example:

```text
0 = Cat
1 = Dog
2 = Bird
```

Mathematical Representation:

```text
Y ∈ {0, 1, 2, ..., K-1}
```

এখানে K হলো মোট Class-এর সংখ্যা।

Example:

```text
K = 3

Classes = Cat, Dog, Bird
```

---

## 7. Multilabel Classification

Multilabel Classification-এ একটি Data-এর একাধিক Label থাকতে পারে।

Example:

একটি ছবিতে থাকতে পারে:

```text
Cat = 1
Dog = 0
Bird = 1
```

অর্থাৎ একই ছবিতে Cat এবং Bird দুটোই আছে।

আরও উদাহরণ:

- একটি Movie-এর Genre: Action, Comedy
- একটি Article-এর Tags: Technology, AI, Python

### Binary vs Multiclass vs Multilabel

| Type | Number of Classes |
|---|---|
| Binary | Exactly 2 |
| Multiclass | More than 2, one class per sample |
| Multilabel | Multiple labels per sample |

---

# PART 3: MATHEMATICAL FOUNDATION

## 8. Classification Mathematical Representation

ধরো:

```text
X = Input Features

Y = Class Label
```

আমাদের Model:

```text
f(X) → Y
```

অর্থাৎ Model Input গ্রহণ করে Class Predict করবে।

Example:

```text
X = [Age=25, Salary=40000]

f(X) → Purchased
```

---

## 9. Linear Equation

অনেক Classification Algorithm Linear Equation ব্যবহার করে।

Formula:

```text
z = w₁x₁ + w₂x₂ + ... + wₙxₙ + b
```

Where:

```text
z  = Linear Output

w  = Weight / Coefficient

x  = Input Feature

b  = Bias / Intercept

n  = Total Features
```

### Example

Given:

```text
x₁ = 2
x₂ = 3

w₁ = 4
w₂ = 5

b = 2
```

Formula:

```text
z = w₁x₁ + w₂x₂ + b

z = (4 × 2) + (5 × 3) + 2

z = 8 + 15 + 2

z = 25
```

---

## 10. Sigmoid Function

Sigmoid Function একটি যেকোনো Real Number-কে 0 থেকে 1-এর মধ্যে Probability-তে রূপান্তর করে।

Formula:

```text
σ(z) = 1 / (1 + e⁻ᶻ)
```

Where:

```text
σ = Sigmoid Function

z = Linear Output

e = Euler's Number (approximately 2.718)
```

### Example

ধরো:

```text
z = 0
```

তাহলে:

```text
σ(0) = 1 / (1 + e⁰)

     = 1 / (1 + 1)

     = 1 / 2

     = 0.5
```

অর্থাৎ Probability = 0.5

### Sigmoid Output

| z | Sigmoid Output |
|---:|---:|
| -3 | 0.047 |
| -2 | 0.119 |
| -1 | 0.269 |
| 0 | 0.500 |
| 1 | 0.731 |
| 2 | 0.881 |
| 3 | 0.953 |

### Classification Decision Rule

সাধারণত Threshold = 0.5 ব্যবহার করা হয়।

```text
If Probability >= 0.5:

    Class = 1

Else:

    Class = 0
```

Example:

```text
Probability = 0.85

Prediction = 1
```

```text
Probability = 0.25

Prediction = 0
```

মনে রাখবে, Threshold 0.5 বাধ্যতামূলক নয়। Problem অনুযায়ী Threshold পরিবর্তন করা যায়।

---

## 11. Softmax Function

Softmax সাধারণত Multiclass Classification-এ ব্যবহার করা হয়।

Formula:

```text
P(class i) = eᶻⁱ / Σeᶻʲ
```

Where:

```text
zᵢ = Current Class Score

zⱼ = All Class Scores
```

### Example

ধরো:

```text
Cat Score  = 2
Dog Score  = 1
Bird Score = 0
```

Softmax:

```text
P(Cat)  = e² / (e² + e¹ + e⁰)

P(Dog)  = e¹ / (e² + e¹ + e⁰)

P(Bird) = e⁰ / (e² + e¹ + e⁰)
```

Approximately:

```text
Cat  = 0.665

Dog  = 0.245

Bird = 0.090
```

সব Probability-এর যোগফল:

```text
0.665 + 0.245 + 0.090 = 1
```

সবচেয়ে বেশি Probability:

```text
Cat = 0.665
```

Prediction:

```text
Cat
```

---

## 12. Probability

Probability হলো কোনো ঘটনা ঘটার সম্ভাবনা।

Formula:

```text
P(A) = Favorable Outcomes / Total Outcomes
```

Probability Range:

```text
0 ≤ P(A) ≤ 1
```

Example:

```text
P(Yes) = 0.80

P(No) = 0.20
```

এখানে Yes হওয়ার Probability 80%।

---

# PART 4: CLASSIFICATION ALGORITHMS

## 13. Logistic Regression

Logistic Regression একটি Supervised Classification Algorithm।

এটি Probability ব্যবহার করে Class Predict করে।

### Formula

```text
z = wX + b
```

তারপর:

```text
P(Y=1|X) = 1 / (1 + e⁻ᶻ)
```

### Working Process

```text
Input Features
      |
      v
Linear Equation
      |
      v
Sigmoid Function
      |
      v
Probability
      |
      v
Threshold
      |
      v
Predicted Class
```

### Python Code

```python
from sklearn.linear_model import LogisticRegression

model = LogisticRegression()

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print(y_pred)
```

### Probability

```python
y_probability = model.predict_proba(X_test)

print(y_probability)
```

### Advantages

- Simple and Fast
- Easy to Understand
- Probability Output
- Good Baseline Model

### Disadvantages

- Linear Decision Boundary
- Nonlinear Data-তে সীমাবদ্ধতা আছে
- Outlier-এর প্রভাব পড়তে পারে

---

## 14. K-Nearest Neighbors (KNN)

KNN একটি Distance-Based Classification Algorithm।

এটি নতুন Data-এর সবচেয়ে কাছের Kটি Neighbor দেখে Class Predict করে।

### Euclidean Distance Formula

```text
d = √[(x₂-x₁)² + (y₂-y₁)²]
```

For n Dimensions:

```text
d = √[Σ(xᵢ-yᵢ)²]
```

### Example

ধরো:

```text
K = 3
```

নতুন একটি Data-এর কাছের তিনটি Neighbor:

```text
Neighbor 1 = Cat

Neighbor 2 = Cat

Neighbor 3 = Dog
```

Voting:

```text
Cat = 2

Dog = 1
```

Prediction:

```text
Cat
```

### Python Code

```python
from sklearn.neighbors import KNeighborsClassifier

model = KNeighborsClassifier(n_neighbors=3)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)
```

### Advantages

- Easy to Understand
- No Complex Training Process
- Nonlinear Decision Boundary তৈরি করতে পারে

### Disadvantages

- Prediction Slow হতে পারে
- Feature Scaling প্রয়োজন হতে পারে
- Large Dataset-এ Computational Cost বেশি

---

## 15. Decision Tree Classifier

Decision Tree একটি Tree-Based Classification Algorithm।

এটি বিভিন্ন প্রশ্নের মাধ্যমে Data-কে ছোট ছোট Group-এ ভাগ করে।

### Example

```text
             Study Hours > 5?
                  |
             Yes / No
              /     \
           Pass     Fail
```

### Gini Impurity Formula

```text
Gini = 1 - Σ(pᵢ)²
```

Where:

```text
pᵢ = প্রতিটি Class-এর Probability
```

### Example

ধরো:

```text
Class 1 = 5

Class 0 = 5

Total = 10
```

তাহলে:

```text
p₁ = 5/10 = 0.5

p₀ = 5/10 = 0.5
```

Gini:

```text
Gini = 1 - (0.5² + 0.5²)

     = 1 - (0.25 + 0.25)

     = 0.5
```

### Entropy Formula

```text
Entropy = -Σ pᵢ log₂(pᵢ)
```

Entropy যত কম, Node তত বেশি Pure।

### Information Gain

```text
Information Gain = Parent Entropy
                   - Weighted Child Entropy
```

### Python Code

```python
from sklearn.tree import DecisionTreeClassifier

model = DecisionTreeClassifier(criterion="gini", max_depth=3, random_state=42)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)
```

### Advantages

- Easy to Understand
- No Feature Scaling Required
- Nonlinear Relationships Handle করতে পারে

### Disadvantages

- Overfitting হতে পারে
- Small Data Change-এ Tree পরিবর্তিত হতে পারে

---

## 16. Random Forest Classifier

Random Forest হলো Ensemble Learning Algorithm।

এটি একাধিক Decision Tree তৈরি করে এবং তাদের Prediction একত্রিত করে Final Class Predict করে।

### Working Process

```text
Dataset
   |
   v
Multiple Random Samples
   |
   v
Decision Tree 1
Decision Tree 2
Decision Tree 3
Decision Tree 4
   |
   v
Majority Voting
   |
   v
Final Prediction
```

### Majority Voting

ধরো:

```text
Tree 1 = 1

Tree 2 = 1

Tree 3 = 0

Tree 4 = 1

Tree 5 = 0
```

Voting:

```text
Class 1 = 3 Votes

Class 0 = 2 Votes
```

Final Prediction:

```text
Class = 1
```

### Python Code

```python
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)
```

### Advantages

- Multiple Trees ব্যবহার করে
- Overfitting কমাতে সাহায্য করে
- Nonlinear Data Handle করতে পারে
- Feature Importance পাওয়া যায়

### Disadvantages

- More Memory Required
- Training তুলনামূলক Slow
- Single Decision Tree-এর চেয়ে ব্যাখ্যা কঠিন

---

## 17. Support Vector Machine (SVM)

SVM একটি Classification Algorithm, যা Classes-এর মধ্যে একটি Optimal Decision Boundary তৈরি করে।

এই Boundary-কে Hyperplane বলা হয়।

### Basic Formula

```text
wX + b = 0
```

Where:

```text
w = Weight Vector

X = Input Features

b = Bias
```

### Margin

SVM চেষ্টা করে দুটি Class-এর মধ্যে Maximum Margin তৈরি করতে।

### Important Terms

```text
Hyperplane = Decision Boundary

Margin = Boundary থেকে কাছের Data Points-এর দূরত্ব

Support Vectors = Boundary-এর কাছের গুরুত্বপূর্ণ Data Points
```

### Kernel Trick

Nonlinear Data Classification করার জন্য Kernel ব্যবহার করা হয়।

Common Kernels:

```text
Linear

Polynomial

RBF

Sigmoid
```

### Python Code

```python
from sklearn.svm import SVC

model = SVC(kernel="rbf", C=1.0, probability=True)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)
```

### Advantages

- High-Dimensional Data-তে কার্যকর
- Nonlinear Classification করতে পারে
- বিভিন্ন Kernel ব্যবহার করা যায়

### Disadvantages

- Large Dataset-এ Slow হতে পারে
- Feature Scaling গুরুত্বপূর্ণ
- Parameter Selection কঠিন হতে পারে

---

## 18. Naive Bayes Classifier

Naive Bayes হলো Probability-Based Classification Algorithm।

এটি Bayes' Theorem ব্যবহার করে।

### Bayes' Theorem Formula

```text
P(A|B) = [P(B|A) × P(A)] / P(B)
```

Classification-এর ক্ষেত্রে:

```text
P(Class|Features)
=
[P(Features|Class) × P(Class)]
/
P(Features)
```

Where:

```text
P(Class|Features) = Posterior Probability

P(Features|Class) = Likelihood

P(Class) = Prior Probability

P(Features) = Evidence
```

### Example

Email Classification:

```text
Email = "Win Money Now"

Classes:

Spam

Not Spam
```

Naive Bayes Word Probability ব্যবহার করে Spam হওয়ার Probability হিসাব করে।

### Python Code

```python
from sklearn.naive_bayes import GaussianNB

model = GaussianNB()

model.fit(X_train, y_train)

y_pred = model.predict(X_test)
```

### Types

```text
Gaussian Naive Bayes

Multinomial Naive Bayes

Bernoulli Naive Bayes
```

### Advantages

- Fast Training
- Probability-Based
- Text Classification-এ কার্যকর

### Disadvantages

- Feature Independence Assumption
- Feature Dependency থাকলে Performance কমতে পারে

---

# PART 5: LOSS FUNCTIONS

## 19. What is Loss Function?

Loss Function হলো একটি Mathematical Function, যা Model-এর Prediction এবং Actual Value-এর পার্থক্য পরিমাপ করে।

সহজ ভাষায়:

```text
Loss = Prediction Error
```

Classification Model Training-এর সময় Loss কমানোর চেষ্টা করে।

---

## 20. Binary Cross Entropy

Binary Classification-এর জন্য বহুল ব্যবহৃত Loss Function।

Formula:

```text
L = -[y log(p) + (1-y) log(1-p)]
```

Where:

```text
y = Actual Label

p = Predicted Probability
```

### Example

ধরো:

```text
Actual Label = 1

Predicted Probability = 0.8
```

তাহলে:

```text
L = -[1 × log(0.8) + 0 × log(0.2)]

L = -log(0.8)

L ≈ 0.223
```

সঠিক Class-এর Probability বেশি হলে Loss কম হয়।

ভুল Prediction-এ Loss অনেক বেশি হতে পারে।

---

## 21. Categorical Cross Entropy

Multiclass Classification-এর জন্য ব্যবহার করা হয়।

Formula:

```text
L = -Σ yᵢ log(pᵢ)
```

Where:

```text
yᵢ = Actual One-Hot Label

pᵢ = Predicted Probability
```

Example:

```text
Actual:

Cat  = 1
Dog  = 0
Bird = 0

Predicted:

Cat  = 0.8
Dog  = 0.1
Bird = 0.1
```

Loss:

```text
L = -log(0.8)

L ≈ 0.223
```

---

# PART 6: CONFUSION MATRIX

## 22. What is Confusion Matrix?

Confusion Matrix হলো একটি Table, যার মাধ্যমে Classification Model-এর Prediction এবং Actual Result তুলনা করা হয়।

Binary Classification-এর Confusion Matrix:

| Actual / Predicted | Positive | Negative |
|---|---:|---:|
| Positive | TP | FN |
| Negative | FP | TN |

### Four Important Terms

**1. True Positive (TP)**

Actual Positive এবং Predicted Positive।

**2. True Negative (TN)**

Actual Negative এবং Predicted Negative।

**3. False Positive (FP)**

Actual Negative কিন্তু Predicted Positive।

**4. False Negative (FN)**

Actual Positive কিন্তু Predicted Negative।

### Example

ধরো:

```text
TP = 40

TN = 50

FP = 5

FN = 5
```

Total:

```text
Total = TP + TN + FP + FN

      = 40 + 50 + 5 + 5

      = 100
```

---

# PART 7: CLASSIFICATION EVALUATION METRICS

## 23. Accuracy

Accuracy হলো মোট Prediction-এর মধ্যে কতগুলো সঠিক হয়েছে।

Formula:

```text
Accuracy = (TP + TN) / (TP + TN + FP + FN)
```

Example:

```text
Accuracy = (40 + 50) / 100

         = 90 / 100

         = 0.90

         = 90%
```

---

## 24. Precision

যেসব Sample-কে Model Positive Predict করেছে, তাদের মধ্যে কতগুলো আসলে Positive।

Formula:

```text
Precision = TP / (TP + FP)
```

Example:

```text
Precision = 40 / (40 + 5)

          = 40 / 45

          = 0.8889

          = 88.89%
```

Precision গুরুত্বপূর্ণ যখন False Positive কমানো দরকার।

---

## 25. Recall

Actual Positive-এর মধ্যে Model কতগুলো সঠিকভাবে Positive Predict করেছে।

Formula:

```text
Recall = TP / (TP + FN)
```

Example:

```text
Recall = 40 / (40 + 5)

       = 40 / 45

       = 0.8889

       = 88.89%
```

Recall গুরুত্বপূর্ণ যখন False Negative কমানো দরকার।

---

## 26. F1 Score

Precision এবং Recall-এর Harmonic Mean হলো F1 Score।

Formula:

```text
F1 = 2 × (Precision × Recall)
         / (Precision + Recall)
```

Example:

```text
Precision = 0.8889

Recall = 0.8889
```

তাহলে:

```text
F1 = 2 × (0.8889 × 0.8889)
     / (0.8889 + 0.8889)

   = 0.8889

   = 88.89%
```

---

## 27. Specificity

Actual Negative-এর মধ্যে Model কতগুলো সঠিকভাবে Negative Predict করেছে।

Formula:

```text
Specificity = TN / (TN + FP)
```

Example:

```text
Specificity = 50 / (50 + 5)

            = 50 / 55

            = 90.91%
```

---

## 28. False Positive Rate

Formula:

```text
FPR = FP / (FP + TN)
```

Example:

```text
FPR = 5 / (5 + 50)

    = 0.0909

    = 9.09%
```

---

## 29. Classification Report

Python:

```python
from sklearn.metrics import classification_report

print(classification_report(y_test, y_pred))
```

এটি দেখাবে:

```text
Precision

Recall

F1-score

Support
```

---

## 30. ROC Curve

ROC = Receiver Operating Characteristic

ROC Curve বিভিন্ন Threshold-এ:

```text
True Positive Rate (TPR)

False Positive Rate (FPR)
```

এর সম্পর্ক দেখায়।

Formula:

```text
TPR = TP / (TP + FN)

FPR = FP / (FP + TN)
```

### AUC

AUC = Area Under the ROC Curve

সাধারণভাবে:

```text
AUC = 1.0 → Perfect Ranking

AUC = 0.5 → Random Ranking
```

AUC যত বেশি, সাধারণত Class Separation তত ভালো।

### Python Code

```python
from sklearn.metrics import roc_curve
from sklearn.metrics import roc_auc_score

y_prob = model.predict_proba(X_test)[:, 1]

fpr, tpr, thresholds = roc_curve(y_test, y_prob)

auc = roc_auc_score(y_test, y_prob)

print("AUC:", auc)
```

---

## 31. Precision-Recall Curve

Precision-Recall Curve দেখায়:

```text
Precision vs Recall
```

Imbalanced Dataset-এর ক্ষেত্রে এটি বিশেষভাবে গুরুত্বপূর্ণ।

Python:

```python
from sklearn.metrics import precision_recall_curve

precision, recall, thresholds = precision_recall_curve(y_test, y_prob)
```

---

## 32. Balanced Accuracy

Imbalanced Dataset-এর ক্ষেত্রে Balanced Accuracy ব্যবহার করা যায়।

Binary Classification Formula:

```text
Balanced Accuracy = (Sensitivity + Specificity) / 2
```

যেখানে:

```text
Sensitivity = Recall
```

---

# PART 8: NUMPY CLASSIFICATION DATASETS

## 33. Dataset 1: Student Pass / Fail

```python
import numpy as np

X = np.array([[1], [2], [3], [4], [5], [6], [7], [8], [9], [10]])

y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])

print(X)
print(y)
```

Meaning:

```text
0 = Fail

1 = Pass
```

---

## 34. Dataset 2: Spam / Not Spam

```python
import numpy as np

X = np.array(
    [[2, 1], [1, 0], [5, 4], [6, 5], [1, 2], [7, 6], [2, 0], [8, 7], [3, 1], [9, 8]]
)

y = np.array([0, 0, 1, 1, 0, 1, 0, 1, 0, 1])
```

Meaning:

```text
Feature 1 = Suspicious Words

Feature 2 = Suspicious Links

0 = Not Spam

1 = Spam
```

---

## 35. Dataset 3: Customer Purchased / Not Purchased

```python
import numpy as np

X = np.array(
    [
        [20, 15000],
        [22, 18000],
        [25, 25000],
        [28, 30000],
        [30, 40000],
        [35, 50000],
        [40, 60000],
        [45, 70000],
        [50, 80000],
        [55, 90000],
    ]
)

y = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
```

Meaning:

```text
Feature 1 = Age

Feature 2 = Salary

0 = Not Purchased

1 = Purchased
```

---

## 36. Dataset 4: Disease / No Disease

```python
import numpy as np

X = np.array(
    [
        [20, 70],
        [25, 75],
        [30, 80],
        [35, 90],
        [40, 100],
        [45, 110],
        [50, 120],
        [55, 130],
        [60, 140],
        [65, 150],
    ]
)

y = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
```

Meaning:

```text
Feature 1 = Age

Feature 2 = Blood Pressure (illustrative values)

0 = No Disease

1 = Disease
```

এটি শুধু Machine Learning Practice Dataset, চিকিৎসার সিদ্ধান্ত নেওয়ার জন্য নয়।

---

## 37. Dataset 5: Multiclass Classification

```python
import numpy as np

X = np.array(
    [
        [1, 2],
        [2, 1],
        [2, 3],
        [3, 2],
        [7, 8],
        [8, 7],
        [8, 9],
        [9, 8],
        [4, 8],
        [5, 9],
        [5, 7],
        [6, 8],
    ]
)

y = np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2])
```

Meaning:

```text
0 = Class A

1 = Class B

2 = Class C
```

---

# PART 9: COMPLETE PYTHON IMPLEMENTATION

## 38. Import Libraries

```python
import numpy as np

import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
```

## 39. Create Dataset

```python
X = np.array(
    [
        [2, 20],
        [3, 25],
        [4, 30],
        [5, 35],
        [6, 40],
        [7, 45],
        [8, 50],
        [9, 55],
        [10, 60],
        [11, 65],
        [12, 70],
        [13, 75],
        [14, 80],
        [15, 85],
        [16, 90],
        [17, 95],
        [18, 100],
        [19, 105],
        [20, 110],
        [21, 115],
    ]
)

y = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1])
```

## 40. Train Test Split

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
```

Meaning:

```text
80% = Training Data

20% = Testing Data
```

`stratify=y` ব্যবহার করলে Train এবং Test-এ Class-এর অনুপাত প্রায় একই রাখা হয়।

## 41. Feature Scaling

```python
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)
```

Standardization Formula:

```text
Z = (X - μ) / σ
```

Where:

```text
X = Original Value

μ = Mean

σ = Standard Deviation

Z = Standardized Value
```

Important:

Training Data দিয়ে Scaler fit করতে হবে। Test Data দিয়ে fit করা যাবে না।

## 42. Create Model

```python
model = LogisticRegression()
```

## 43. Train Model

```python
model.fit(X_train, y_train)
```

`fit()` Dataset থেকে Model-এর Parameters শেখে।

## 44. Prediction

```python
y_pred = model.predict(X_test)

print(y_pred)
```

## 45. Probability Prediction

```python
y_prob = model.predict_proba(X_test)

print(y_prob)
```

## 46. Model Evaluation

```python
accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(y_test, y_pred)

recall = recall_score(y_test, y_pred)

f1 = f1_score(y_test, y_pred)

print("Accuracy:", accuracy)

print("Precision:", precision)

print("Recall:", recall)

print("F1 Score:", f1)
```

## 47. Confusion Matrix

```python
cm = confusion_matrix(y_test, y_pred)

print(cm)
```

## 48. Classification Report

```python
print(classification_report(y_test, y_pred))
```

## 49. Predict New Data

```python
new_data = np.array([[10, 60]])

new_data = scaler.transform(new_data)

prediction = model.predict(new_data)

print("Prediction:", prediction)
```

## 50. Complete Visualization

```python
from sklearn.metrics import ConfusionMatrixDisplay

ConfusionMatrixDisplay.from_estimator(model, X_test, y_test)

plt.title("Confusion Matrix")

plt.show()
```

---

# PART 10: DATA PREPROCESSING

## 51. Missing Values

Dataset-এ কোনো Value না থাকলে তাকে Missing Value বলে।

Check:

```python
import pandas as pd

df = pd.DataFrame(X)

print(df.isnull().sum())
```

Handle:

```python
df = df.fillna(df.mean())
```

বাস্তব Dataset-এ Numerical এবং Categorical Feature অনুযায়ী আলাদা Imputation Strategy ব্যবহার করতে হবে।

## 52. Encoding

Machine Learning Model সাধারণত Numerical Input ব্যবহার করে।

Categorical Data-কে Numerical-এ রূপান্তর করতে Encoding ব্যবহার হয়।

### Label Encoding

```text
Red = 0

Green = 1

Blue = 2
```

### One-Hot Encoding

```text
Color

Red
Green
Blue
```

রূপান্তর:

```text
Red   = [1, 0, 0]

Green = [0, 1, 0]

Blue  = [0, 0, 1]
```

Python:

```python
from sklearn.preprocessing import OneHotEncoder
```

## 53. Feature Scaling

Feature Scaling-এর দুটি পরিচিত পদ্ধতি:

### Standardization

```text
Z = (X - Mean) / Standard Deviation
```

### Min-Max Scaling

```text
X_scaled = (X - X_min) / (X_max - X_min)
```

Python:

```python
from sklearn.preprocessing import StandardScaler, MinMaxScaler
```

---

# PART 11: ADVANCED CLASSIFICATION CONCEPTS

## 54. Overfitting

Overfitting হলো যখন Model Training Data খুব ভালোভাবে শিখে ফেলে, কিন্তু নতুন Data-তে ভালো Performance দিতে পারে না।

Example:

```text
Training Accuracy = 99%

Testing Accuracy = 60%
```

Possible Solutions:

- Cross Validation
- Regularization
- More Training Data
- Feature Selection
- Tree Pruning
- Hyperparameter Tuning

## 55. Underfitting

Underfitting হলো যখন Model Training Data-এর Pattern-ই ভালোভাবে শিখতে পারে না।

Example:

```text
Training Accuracy = 55%

Testing Accuracy = 52%
```

Possible Solutions:

- More Complex Model
- Better Features
- Better Feature Engineering
- Reduce Excessive Regularization

## 56. Bias and Variance

### Bias

Model-এর অতিরিক্ত Simplifying Assumption থেকে হওয়া Error।

### Variance

Training Data পরিবর্তিত হলে Model-এর Prediction কতটা পরিবর্তিত হয়।

মনে রাখবে:

```text
High Bias → Underfitting

High Variance → Overfitting
```

## 57. Imbalanced Dataset

যখন একটি Class-এর Sample অন্য Class-এর তুলনায় অনেক বেশি হয়, তখন Dataset-কে Imbalanced Dataset বলে।

Example:

```text
Class 0 = 950 Samples

Class 1 = 50 Samples
```

এখানে Class 0 অনেক বেশি।

সমস্যা:

Model সবসময় Class 0 Predict করেও 95% Accuracy পেতে পারে।

কিন্তু Class 1 শনাক্ত করতে ব্যর্থ হতে পারে।

### Solutions

- Oversampling
- Undersampling
- Class Weight
- SMOTE
- Stratified Sampling
- Precision / Recall / F1 Evaluation

Python:

```python
model = LogisticRegression(class_weight="balanced")
```

## 58. SMOTE

SMOTE = Synthetic Minority Over-sampling Technique

এটি Minority Class-এর নতুন Synthetic Sample তৈরি করে।

সাধারণত Training Data-তে ব্যবহার করা হয়।

Python:

```python
from imblearn.over_sampling import SMOTE

smote = SMOTE(random_state=42)

X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
```

SMOTE করার আগে Train-Test Split করতে হবে। Test Data-তে SMOTE করা যাবে না।

## 59. Cross Validation

Cross Validation Model-এর Generalization Performance যাচাই করতে সাহায্য করে।

K-Fold Cross Validation:

```text
Dataset → K Folds
```

Example:

```text
K = 5
```

Dataset পাঁচটি অংশে ভাগ হবে।

প্রতিবার:

```text
4 Folds = Training

1 Fold = Testing
```

এভাবে মোট পাঁচবার Training এবং Validation হয়।

Python:

```python
from sklearn.model_selection import cross_val_score

scores = cross_val_score(model, X, y, cv=5, scoring="accuracy")

print("Scores:", scores)

print("Mean:", scores.mean())
```

## 60. Hyperparameter Tuning

Hyperparameter হলো Model Training-এর আগে নির্ধারণ করা Parameter।

Examples:

```text
KNN:

n_neighbors

Decision Tree:

max_depth

Random Forest:

n_estimators

SVM:

C

kernel
```

### GridSearchCV

```python
from sklearn.model_selection import GridSearchCV

params = {"C": [0.1, 1, 10], "solver": ["lbfgs"]}

grid = GridSearchCV(LogisticRegression(max_iter=1000), params, cv=5, scoring="accuracy")

grid.fit(X_train, y_train)

print(grid.best_params_)

print(grid.best_score_)
```

## 61. Regularization

Regularization Model-এর অতিরিক্ত Complexity কমাতে সাহায্য করে।

Logistic Regression-এর ক্ষেত্রে:

### L1 Regularization

```text
Loss + λΣ|wᵢ|
```

### L2 Regularization

```text
Loss + λΣwᵢ²
```

Where:

```text
λ = Regularization Strength

w = Model Weights
```

## 62. Decision Threshold

Classification Probability থেকে Class তৈরি করতে Threshold ব্যবহার করা হয়।

Example:

```text
Probability = 0.65
```

Threshold 0.5 হলে:

```text
Prediction = 1
```

Threshold 0.7 হলে:

```text
Prediction = 0
```

Threshold কমালে সাধারণত Recall বাড়তে পারে এবং Precision কমতে পারে।

Threshold Problem অনুযায়ী নির্বাচন করতে হয়।

## 63. Data Leakage

Data Leakage হলো যখন Model Training-এর সময় এমন তথ্য পেয়ে যায় যা বাস্তবে Prediction করার সময় পাওয়া উচিত নয়।

Examples:

- Test Data দিয়ে Scaler Fit করা
- পুরো Dataset দিয়ে Feature Selection করা
- Target থেকে পাওয়া তথ্য Feature হিসেবে ব্যবহার করা

Solution:

```text
Split Data
    ↓
Fit Preprocessing on Training Data
    ↓
Transform Training and Test Data
    ↓
Train Model
    ↓
Evaluate on Test Data
```

## 64. Pipeline

Pipeline হলো Preprocessing এবং Model Training-কে একসঙ্গে সাজানোর পদ্ধতি।

Python:

```python
from sklearn.pipeline import Pipeline

from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression

pipeline = Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression())])

pipeline.fit(X_train, y_train)

y_pred = pipeline.predict(X_test)
```

---

# PART 12: CLASSIFICATION ALGORITHM COMPARISON

## 65. Popular Classification Algorithms

| Algorithm | Main Idea |
|---|---|
| Logistic Regression | Probability |
| KNN | Distance |
| Decision Tree | Rules |
| Random Forest | Multiple Trees |
| SVM | Maximum Margin |
| Naive Bayes | Bayes Theorem |
| Gradient Boosting | Sequential Trees |
| AdaBoost | Boosting |
| XGBoost | Optimized Boosting |
| Neural Network | Layers and Weights |

## 66. Gradient Boosting

Gradient Boosting একটি Ensemble Learning Technique।

এটি Sequentially একাধিক Weak Learner Train করে।

প্রতিটি নতুন Model আগের Model-এর Error কমানোর চেষ্টা করে।

Popular Algorithms:

```text
GradientBoostingClassifier

HistGradientBoostingClassifier

XGBoost

LightGBM

CatBoost
```

## 67. AdaBoost

AdaBoost = Adaptive Boosting

এটি ভুল Prediction হওয়া Sample-কে পরবর্তী Training-এ বেশি গুরুত্ব দেয়।

Python:

```python
from sklearn.ensemble import AdaBoostClassifier

model = AdaBoostClassifier(n_estimators=100, random_state=42)
```

## 68. XGBoost

XGBoost হলো Optimized Gradient Boosting Library।

এটি Tabular Dataset-এ অনেক ক্ষেত্রে ভালো Performance দিতে পারে।

```python
from xgboost import XGBClassifier

model = XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.1)
```

---

# PART 13: COMPLETE CLASSIFICATION WORKFLOW

## 69. Machine Learning Project Steps

```text
1. Problem Understanding
          |
          v
2. Dataset Collection
          |
          v
3. Load Dataset
          |
          v
4. Data Understanding
          |
          v
5. Data Cleaning
          |
          v
6. Missing Value Handling
          |
          v
7. Exploratory Data Analysis
          |
          v
8. Feature Engineering
          |
          v
9. Train-Test Split
          |
          v
10. Preprocessing
          |
          v
11. Model Selection
          |
          v
12. Model Training
          |
          v
13. Prediction
          |
          v
14. Model Evaluation
          |
          v
15. Hyperparameter Tuning
          |
          v
16. Final Model
          |
          v
17. Model Saving
          |
          v
18. Deployment
```

---

# PART 14: MODEL SAVING

## 70. Save Model

```python
import joblib

joblib.dump(pipeline, "classification_model.pkl")
```

## 71. Load Model

```python
model = joblib.load("classification_model.pkl")
```

## 72. Predict Using Saved Model

```python
new_data = np.array([[10, 60]])

prediction = model.predict(new_data)

print(prediction)
```

এখানে Pipeline ব্যবহার করা হয়েছে, তাই নতুন Data-তে Scaling স্বয়ংক্রিয়ভাবে হবে।

---

# PART 15: INTERVIEW QUESTIONS AND ANSWERS

## Beginner Level

**1. What is Classification?**

Classification হলো Supervised Machine Learning Technique, যা Data-কে বিভিন্ন Category-তে ভাগ করে।

**2. What is Binary Classification?**

যেখানে দুটি Class থাকে।

**3. What is Multiclass Classification?**

যেখানে দুইটির বেশি Class থাকে এবং প্রতিটি Sample একটি Class পায়।

**4. What is Multilabel Classification?**

যেখানে একটি Sample একাধিক Label পেতে পারে।

**5. What is a Feature?**

Model-এর Input Variable।

**6. What is a Target?**

যে Output Predict করতে চাই।

**7. What is Logistic Regression?**

Probability ব্যবহার করে Classification করার Algorithm।

**8. What is Sigmoid Function?**

যে Function Real Number-কে 0 থেকে 1-এর মধ্যে নিয়ে আসে।

**9. What is Softmax?**

Multiclass Probability বের করার Function।

**10. What is KNN?**

Distance এবং Nearest Neighbors ব্যবহার করে Class Predict করে।

## Intermediate Level

**11. What is Confusion Matrix?**

Actual এবং Predicted Class-এর তুলনা করার Table।

**12. What is Accuracy?**

মোট Sample-এর মধ্যে সঠিক Prediction-এর অনুপাত।

**13. What is Precision?**

Predicted Positive-এর মধ্যে Actual Positive-এর অনুপাত।

**14. What is Recall?**

Actual Positive-এর মধ্যে সঠিকভাবে শনাক্ত করা Positive-এর অনুপাত।

**15. What is F1 Score?**

Precision এবং Recall-এর Harmonic Mean।

**16. What is Overfitting?**

Training Data-তে ভালো কিন্তু নতুন Data-তে খারাপ Performance।

**17. What is Underfitting?**

Training Data-তেই Pattern ভালোভাবে শিখতে না পারা।

**18. What is Cross Validation?**

একাধিক Training এবং Validation Split দিয়ে Model যাচাই করা।

**19. What is Feature Scaling?**

Feature-গুলোর Numerical Scale সামঞ্জস্যপূর্ণ করা।

**20. What is Hyperparameter Tuning?**

Model-এর ভালো Hyperparameter খুঁজে বের করা।

## Advanced Level

**21. What is ROC-AUC?**

ROC Curve-এর নিচের Area।

**22. What is Data Leakage?**

Training-এর সময় অনুপযুক্তভাবে ভবিষ্যৎ বা Test Information ব্যবহার করা।

**23. What is SMOTE?**

Minority Class-এর Synthetic Sample তৈরি করার Technique।

**24. What is Regularization?**

Model-এর অতিরিক্ত Complexity নিয়ন্ত্রণ করার পদ্ধতি।

**25. What is Class Imbalance?**

Dataset-এ Class-এর Sample সংখ্যা অসমান হওয়া।

**26. What is Decision Boundary?**

যে Boundary বিভিন্ন Class-কে আলাদা করে।

**27. What is Kernel Trick?**

SVM-এ Nonlinear Relationship Handle করার Mathematical Technique।

**28. What is Ensemble Learning?**

একাধিক Model একত্রিত করে Prediction করা।

**29. What is Bagging?**

একাধিক Model Parallelভাবে Train করে Prediction Combine করা।

**30. What is Boosting?**

Sequentially Model Train করে আগের Error সংশোধন করা।

---

# PART 16: IMPORTANT FORMULA REVISION

## Classification Mathematical Formula Sheet

### 1. Linear Equation

```text
z = wX + b
```

### 2. Sigmoid

```text
σ(z) = 1 / (1 + e⁻ᶻ)
```

### 3. Softmax

```text
P(class i) = eᶻⁱ / Σeᶻʲ
```

### 4. Euclidean Distance

```text
d = √Σ(xᵢ-yᵢ)²
```

### 5. Gini Impurity

```text
Gini = 1 - Σpᵢ²
```

### 6. Entropy

```text
Entropy = -Σpᵢ log₂(pᵢ)
```

### 7. Information Gain

```text
IG = Parent Entropy - Weighted Child Entropy
```

### 8. Bayes Theorem

```text
P(A|B) = P(B|A)P(A) / P(B)
```

### 9. Binary Cross Entropy

```text
L = -[y log(p) + (1-y)log(1-p)]
```

### 10. Accuracy

```text
Accuracy = (TP+TN) / Total
```

### 11. Precision

```text
Precision = TP / (TP+FP)
```

### 12. Recall

```text
Recall = TP / (TP+FN)
```

### 13. F1 Score

```text
F1 = 2 × Precision × Recall
     / (Precision + Recall)
```

### 14. Specificity

```text
Specificity = TN / (TN+FP)
```

### 15. False Positive Rate

```text
FPR = FP / (FP+TN)
```

### 16. Balanced Accuracy

```text
Balanced Accuracy = (Recall + Specificity) / 2
```

### 17. Standardization

```text
Z = (X-μ)/σ
```

### 18. Min-Max Scaling

```text
X_scaled = (X-X_min)/(X_max-X_min)
```

---

# FINAL SUMMARY

```text
CLASSIFICATION
      |
      v
Supervised Learning
      |
      v
Input Features (X)
      |
      v
Classification Algorithm
      |
      v
Predicted Probability
      |
      v
Decision Threshold
      |
      v
Predicted Class (Y)
      |
      v
Confusion Matrix
      |
      v
Evaluation Metrics
      |
      v
Final Model
      |
      v
Deployment
```

**Important Things to Remember:**

```text
Regression = Numerical Prediction

Classification = Category Prediction

Sigmoid = Binary Probability

Softmax = Multiclass Probability

KNN = Distance

Decision Tree = Rules

Random Forest = Multiple Trees

SVM = Maximum Margin

Naive Bayes = Probability

Accuracy = Overall Correct Prediction

Precision = Positive Prediction Quality

Recall = Positive Detection Ability

F1 = Balance Between Precision and Recall
```

**End of Classification Complete Notes.**