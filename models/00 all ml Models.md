
MACHINE LEARNING – COMPLETE NOTES

1. WHAT IS MACHINE LEARNING?

Machine Learning (ML) is a branch of Artificial Intelligence (AI) that enables computers to learn from data and make predictions or decisions without being explicitly programmed for every task.

Main Goal:
Learn patterns from data and use those patterns to make predictions or decisions.

TYPES OF MACHINE LEARNING

1. Supervised Learning
2. Unsupervised Learning
3. Semi-Supervised Learning
4. Reinforcement Learning
5. Self-Supervised Learning

--------------------------------------------------

2. SUPERVISED LEARNING

Supervised Learning is a type of Machine Learning where a model learns from labeled data. Each training example contains input features and a known output (target).

Examples:
- House Price Prediction
- Salary Prediction
- Email Spam Detection
- Disease Prediction

Main Types:
1. Regression
2. Classification

2.1 REGRESSION

Regression is used to predict a continuous numerical value.

1. Simple Linear Regression

Formula:
y = b0 + b1x + ε

Prediction:
ŷ = b0 + b1x

Where:
y = Target / Output
b0 = Intercept
b1 = Coefficient / Slope
x = Input Feature
ε = Error Term

2. Multiple Linear Regression

Formula:
y = b0 + b1x1 + b2x2 + ... + bnxn + ε

Prediction:
ŷ = b0 + b1x1 + b2x2 + ... + bnxn

Where:
y = Target Value
b0 = Intercept
x1, x2, ..., xn = Input Features
b1, b2, ..., bn = Coefficients
n = Total Number of Features
ε = Error Term

3. Polynomial Regression

Formula:
y = b0 + b1x + b2x² + ... + bnxⁿ + ε

4. Ridge Regression (L2 Regularization)

Formula:
J(β) = Σ(yi - ŷi)² + λΣβj²

5. Lasso Regression (L1 Regularization)

Formula:
J(β) = Σ(yi - ŷi)² + λΣ|βj|

6. Elastic Net Regression

Formula:
J(β) = SSE + λ1Σ|βj| + λ2Σβj²

7. Support Vector Regression (SVR)

Objective:
Minimize 1/2 ||w||² + CΣ(ξi + ξi*)

Subject to:
yi - (wᵀxi + b) ≤ ε + ξi
(wᵀxi + b) - yi ≤ ε + ξi*
ξi, ξi* ≥ 0

8. Decision Tree Regression

Prediction:
ŷ = (1/N)Σyi

9. Random Forest Regression

Prediction:
ŷ = (1/T)Σŷt

10. Gradient Boosting Regression

Formula:
Fm(x) = Fm-1(x) + ηhm(x)

11. XGBoost Regression

Objective:
Obj = Σl(yi, ŷi) + ΣΩ(fk)

12. LightGBM Regression

Objective:
Obj = Σl(yi, ŷi) + ΣΩ(fk)

13. CatBoost Regression

Objective:
Obj = Σl(yi, ŷi) + Regularization

14. Bayesian Regression

Bayes' Theorem:
P(θ|D) = P(D|θ)P(θ) / P(D)

15. Quantile Regression

Pinball Loss:
Lτ(y, ŷ) =
τ(y - ŷ), if y ≥ ŷ
(1 - τ)(ŷ - y), if y < ŷ

16. Huber Regression

Huber Loss:
Lδ(r) = 1/2 r², if |r| ≤ δ
Lδ(r) = δ(|r| - 1/2 δ), if |r| > δ

--------------------------------------------------

2.2 CLASSIFICATION

Classification is used to predict a categorical class or label.

Examples:
- Spam or Not Spam
- Disease or No Disease
- Cat or Dog
- Fraud or Not Fraud

1. Logistic Regression

Formula:
P(y=1|x) = 1 / (1 + e⁻ᶻ)

Where:
z = b0 + b1x1 + ... + bnxn

2. K-Nearest Neighbors (KNN)

Euclidean Distance:
d(x,y) = √Σ(xi - yi)²

Classification:
ŷ = Mode(y1, y2, ..., yK)

Regression:
ŷ = (1/K)Σyi

3. Decision Tree Classification

Entropy:
H(S) = -Σpi log2(pi)

Information Gain:
IG = H(S) - Σ(|Sv|/|S|)H(Sv)

4. Random Forest Classification

Prediction:
ŷ = Mode(ŷ1, ŷ2, ..., ŷT)

5. Support Vector Machine (SVM)

Hyperplane:
wᵀx + b = 0

Decision Function:
ŷ = sign(wᵀx + b)

Optimization:
Minimize 1/2 ||w||²

Subject to:
yi(wᵀxi + b) ≥ 1

6. Naive Bayes

Formula:
P(C|X) = P(X|C)P(C) / P(X)

7. Gradient Boosting Classification

Formula:
Fm(x) = Fm-1(x) + ηhm(x)

8. XGBoost Classification

Objective:
Obj = Σl(yi, ŷi) + ΣΩ(fk)

9. LightGBM Classification

An efficient gradient boosting algorithm used for classification.

10. CatBoost Classification

A gradient boosting algorithm that handles categorical features effectively.

11. Linear Discriminant Analysis (LDA)

Objective:
J(w) = (wᵀSBw) / (wᵀSWw)

12. Quadratic Discriminant Analysis (QDA)

A probabilistic classification algorithm that assumes each class follows a Gaussian distribution with its own covariance matrix.

13. Perceptron

Formula:
ŷ = sign(wᵀx + b)

Weight Update:
w = w + ηyx

14. Passive-Aggressive Classifier

Hinge Loss:
L = max(0, 1 - y(wᵀx + b))

15. Calibrated Classifier

Platt Scaling:
P(y=1|f) = 1 / (1 + e^(Af+B))

--------------------------------------------------

3. UNSUPERVISED LEARNING

Unsupervised Learning is a type of Machine Learning where a model learns patterns from unlabeled data.

Examples:
- Customer Segmentation
- Grouping Similar Documents
- Anomaly Detection
- Data Compression

Main Types:
1. Clustering
2. Dimensionality Reduction
3. Association Rule Learning
4. Anomaly Detection

3.1 CLUSTERING

Clustering groups similar data points together based on their features.

1. K-Means Clustering

Objective:
J = ΣΣ ||x - μi||²

2. K-Medoids Clustering

Objective:
J = ΣΣ d(x, mi)

3. Hierarchical Clustering

Types:
- Agglomerative Clustering
- Divisive Clustering

Linkage Methods:
- Single Linkage
- Complete Linkage
- Average Linkage

4. DBSCAN

Neighborhood:
Nε(p) = {q ∈ D : d(p,q) ≤ ε}

Parameters:
- Epsilon (ε)
- MinPts

5. Mean Shift Clustering

Update:
xnew = m(x)

6. Gaussian Mixture Model (GMM)

Formula:
p(x) = Σπk N(x|μk, Σk)

7. Spectral Clustering

Graph Laplacian:
L = D - W

8. BIRCH

Clustering Feature:
CF = (N, LS, SS)

9. Affinity Propagation

Uses responsibility and availability messages to identify representative data points called exemplars.

10. OPTICS

Important Concepts:
- Core Distance
- Reachability Distance
- Ordering of Data Points

11. Fuzzy C-Means

Objective:
Jm = ΣΣ uijᵐ ||xi - cj||²

--------------------------------------------------

3.2 DIMENSIONALITY REDUCTION

Dimensionality Reduction reduces the number of features while preserving important information.

1. Principal Component Analysis (PCA)

Covariance Matrix:
C = (1/(n-1))XᵀX

Eigenvalue Equation:
Cv = λv

2. Kernel PCA

Kernel Function:
K(xi,xj) = φ(xi)ᵀφ(xj)

3. t-SNE

KL Divergence:
KL(P||Q) = Σpij log(pij/qij)

4. UMAP

A nonlinear dimensionality reduction technique used to preserve important data structures.

5. Linear Discriminant Analysis (LDA)

Objective:
J(w) = (wᵀSBw) / (wᵀSWw)

6. Independent Component Analysis (ICA)

Model:
X = AS

7. Autoencoder

Encoder:
z = fθ(x)

Decoder:
x̂ = gφ(z)

Loss:
L = ||x - x̂||²

8. Truncated SVD

Formula:
X = UΣVᵀ

9. Factor Analysis

Formula:
X = ΛF + ε

10. Isomap

A nonlinear dimensionality reduction method that preserves geodesic distances.

11. Locally Linear Embedding (LLE)

Weight Constraint:
Σj wij = 1

12. Multidimensional Scaling (MDS)

Preserves pairwise distances between data points in lower-dimensional space.

13. Random Projection

Formula:
Y = XR

--------------------------------------------------

3.3 ASSOCIATION RULE LEARNING

Association Rule Learning identifies relationships and patterns among items in datasets.

1. Apriori Algorithm

Support:
Support(A) = Transactions containing A / Total Transactions

Confidence:
Confidence(A → B) = Support(A ∪ B) / Support(A)

Lift:
Lift(A → B) = Confidence(A → B) / Support(B)

2. FP-Growth

Uses an FP-Tree to find frequent itemsets without generating large numbers of candidate itemsets.

3. Eclat

Uses vertical transaction ID sets to discover frequent itemsets.

--------------------------------------------------

3.4 ANOMALY DETECTION

Anomaly Detection identifies unusual data points that differ from normal patterns.

1. Isolation Forest
2. Local Outlier Factor (LOF)
3. One-Class SVM
4. Elliptic Envelope
5. Autoencoder-Based Anomaly Detection

Autoencoder Anomaly Score:
AnomalyScore = ||x - x̂||²

--------------------------------------------------

4. SEMI-SUPERVISED LEARNING

Semi-Supervised Learning uses a small amount of labeled data and a large amount of unlabeled data.

1. Self-Training
2. Co-Training
3. Label Propagation
4. Label Spreading
5. Pseudo-Labeling
6. Consistency Regularization
7. MixMatch
8. FixMatch

--------------------------------------------------

5. REINFORCEMENT LEARNING

Reinforcement Learning is a type of Machine Learning where an agent learns by interacting with an environment and receiving rewards or penalties.

Main Components:
- Agent
- Environment
- State
- Action
- Reward
- Policy

Return:
Gt = Σγᵏ Rt+k+1

1. Q-Learning

Update:
Q(s,a) ← Q(s,a) + α[r + γ max Q(s',a') - Q(s,a)]

2. SARSA

Update:
Q(s,a) ← Q(s,a) + α[r + γQ(s',a') - Q(s,a)]

3. Deep Q-Network (DQN)

Target:
y = r + γ(1-d) max Qtarget(s',a')

Loss:
L = (y - Q(s,a))²

4. Double DQN

Target:
y = r + γ(1-d)Qtarget(s', argmax Qonline(s',a'))

5. Dueling DQN

Formula:
Q(s,a) = V(s) + A(s,a) - Mean(A(s,a'))

6. Policy Gradient

Objective:
J(θ) = Eπθ[Gt]

7. REINFORCE

Gradient:
∇θJ(θ) = E[Gt∇θ log πθ(at|st)]

8. Actor-Critic

TD Error:
δ = r + γV(s') - V(s)

9. Advantage Actor-Critic (A2C)

Advantage:
A(s,a) = Q(s,a) - V(s)

10. Proximal Policy Optimization (PPO)

Uses a clipped objective to limit large policy updates.

11. Trust Region Policy Optimization (TRPO)

Optimizes policies while limiting policy changes using a KL-divergence constraint.

12. Soft Actor-Critic (SAC)

Maximizes expected reward and policy entropy.

13. Monte Carlo Method

Estimates value functions using complete sampled episodes.

14. Temporal Difference Learning

Update:
V(s) ← V(s) + α[r + γV(s') - V(s)]

--------------------------------------------------

6. SELF-SUPERVISED LEARNING

Self-Supervised Learning creates training targets from the input data itself without requiring manual labels.

1. Contrastive Learning

InfoNCE Loss:
L = -log[exp(sim(zi,zj)/τ) / Σexp(sim(zi,zk)/τ)]

2. Masked Language Modeling (MLM)

Predicts missing or masked words in a sentence.

3. Masked Autoencoders (MAE)

Reconstructs masked portions of an image.

4. Next Token Prediction

P(xt | x1, x2, ..., xt-1)

5. BYOL
6. SimCLR
7. SimSiam

--------------------------------------------------

7. ENSEMBLE LEARNING

Ensemble Learning combines multiple models to improve prediction performance.

1. Bagging
2. Random Forest
3. Boosting
4. AdaBoost
5. Gradient Boosting
6. XGBoost
7. LightGBM
8. CatBoost
9. Voting Classifier
10. Stacking
11. Blending

AdaBoost Prediction:
H(x) = sign(Σαt ht(x))

Soft Voting:
P(y|x) = (1/T)ΣPt(y|x)

--------------------------------------------------

8. DEEP LEARNING

Deep Learning is a subfield of Machine Learning that uses multi-layer neural networks to learn complex patterns from data.

8.1 ARTIFICIAL NEURAL NETWORK (ANN)

Neuron Formula:
z = Σwixi + b

Activation:
a = f(z)

Activation Functions:

Sigmoid:
f(x) = 1/(1+e⁻ˣ)

ReLU:
f(x) = max(0,x)

Tanh:
f(x) = (eˣ-e⁻ˣ)/(eˣ+e⁻ˣ)

Softmax:
P(y=i) = eᶻⁱ / Σeᶻʲ

8.2 CONVOLUTIONAL NEURAL NETWORK (CNN)

Main Layers:
1. Convolution Layer
2. Activation Layer
3. Pooling Layer
4. Flatten Layer
5. Fully Connected Layer

Convolution:
Y(i,j) = ΣΣ X(i+m,j+n)K(m,n)

CNN Architectures:
- LeNet-5
- AlexNet
- VGG16
- VGG19
- GoogLeNet
- Inception
- ResNet
- DenseNet
- MobileNet
- EfficientNet
- Vision Transformer (ViT)

Residual Connection:
y = F(x) + x

EfficientNet Scaling:
d = αᵠ
w = βᵠ
r = γᵠ

αβ²γ² ≈ 2

8.3 RECURRENT NEURAL NETWORK (RNN)

Hidden State:
ht = f(Wxh xt + Whh ht-1 + bh)

Output:
yt = Why ht + by

8.4 LONG SHORT-TERM MEMORY (LSTM)

Forget Gate:
ft = σ(Wf[ht-1,xt] + bf)

Input Gate:
it = σ(Wi[ht-1,xt] + bi)

Candidate Cell State:
C̃t = tanh(WC[ht-1,xt] + bC)

Cell State:
Ct = ft * Ct-1 + it * C̃t

Output Gate:
ot = σ(Wo[ht-1,xt] + bo)

Hidden State:
ht = ot * tanh(Ct)

8.5 GATED RECURRENT UNIT (GRU)

Update Gate:
zt = σ(Wzxt + Uzh t-1)

Reset Gate:
rt = σ(Wrxt + Urht-1)

Candidate Hidden State:
h̃t = tanh(Whxt + Uh(rt * ht-1))

Final Hidden State:
ht = (1-zt)*ht-1 + zt*h̃t

8.6 TRANSFORMER

Scaled Dot-Product Attention:
Attention(Q,K,V) = softmax(QKᵀ/√dk)V

Multi-Head Attention:
MHA(Q,K,V) = Concat(head1,...,headh)WO

Transformer Models:
- BERT
- GPT
- T5
- RoBERTa
- DistilBERT
- Vision Transformer

8.7 AUTOENCODER

Encoder:
z = fθ(x)

Decoder:
x̂ = gφ(z)

Reconstruction Loss:
L = ||x-x̂||²

Types:
- Basic Autoencoder
- Sparse Autoencoder
- Denoising Autoencoder
- Variational Autoencoder (VAE)
- Contractive Autoencoder

8.8 GENERATIVE ADVERSARIAL NETWORK (GAN)

GAN consists of:
- Generator
- Discriminator

GAN Objective:
minG maxD E[log D(x)] + E[log(1-D(G(z)))]

GAN Types:
- DCGAN
- Conditional GAN
- CycleGAN
- StyleGAN
- Pix2Pix
- Wasserstein GAN (WGAN)

--------------------------------------------------

9. BAYESIAN AND PROBABILISTIC MACHINE LEARNING

1. Bayesian Linear Regression

P(w|D) ∝ P(D|w)P(w)

2. Gaussian Process Regression

f(x) ~ GP(m(x), k(x,x'))

3. Hidden Markov Model (HMM)

A probabilistic model for sequential data with hidden states and observable outputs.

4. Bayesian Networks

Represent probabilistic relationships using a directed acyclic graph.

5. Markov Random Fields

Model relationships between variables using an undirected graph.

--------------------------------------------------

10. TIME SERIES MACHINE LEARNING

Time Series Analysis is used to analyze and predict data collected over time.

1. Autoregression (AR)

yt = c + Σφiyt-i + εt

2. Moving Average (MA)

yt = μ + εt + Σθiεt-i

3. ARMA
4. ARIMA
5. SARIMA
6. Exponential Smoothing
7. Prophet
8. LSTM for Time Series

ARIMA(p,d,q):
p = Autoregressive Order
d = Differencing Order
q = Moving Average Order

SARIMA:
SARIMA(p,d,q)(P,D,Q)s

Exponential Smoothing:
ŷt+1 = αyt + (1-α)ŷt

Prophet:
y(t) = g(t) + s(t) + h(t) + εt

--------------------------------------------------

11. SPECIALIZED MACHINE LEARNING ALGORITHMS

1. Recommendation Systems

Collaborative Filtering:
r̂ui = μ + bu + bi + qiᵀpu

2. Learning to Rank

Examples:
- RankNet
- LambdaMART
- ListNet

3. Survival Analysis

Survival Function:
S(t) = P(T > t)

Hazard Function:
h(t) = lim Δt→0 P(t≤T<t+Δt | T≥t)/Δt

4. Graph Neural Networks (GNN)

General Message Passing:
h_v(l+1) = UPDATE(h_v(l), AGGREGATE(neighbor features))

5. Evolutionary Algorithms

Examples:
- Genetic Algorithm
- Genetic Programming
- Differential Evolution
- Evolution Strategies

6. Online Learning

Update:
wt+1 = wt - η∇Lt(wt)

7. Active Learning

Selects the most informative unlabeled samples for human labeling.

8. Transfer Learning

Reuses knowledge from one task or dataset to improve performance on another related task.

9. Causal Machine Learning

Average Treatment Effect:
ATE = E[Y(1) - Y(0)]

Double Machine Learning Estimator:
θ̂ = Σ(Di-m̂(Xi))(Yi-ĝ(Xi)) / Σ(Di-m̂(Xi))²

--------------------------------------------------

12. IMPORTANT MATHEMATICAL CONCEPTS

1. Mean

Mean = Σxi / n

2. Variance

Variance = Σ(xi - x̄)² / n

3. Standard Deviation

SD = √Variance

4. Covariance

Cov(X,Y) = Σ(xi-x̄)(yi-ȳ)/(n-1)

5. Correlation

r = Cov(X,Y)/(σXσY)

6. Euclidean Distance

d(x,y) = √Σ(xi-yi)²

7. Manhattan Distance

d(x,y) = Σ|xi-yi|

8. Minkowski Distance

d(x,y) = (Σ|xi-yi|ᵖ)^(1/p)

9. Cosine Similarity

Cosine Similarity = (A·B)/(||A||||B||)

10. Gradient Descent

θnew = θold - η∇J(θ)

11. Mean Squared Error

MSE = (1/n)Σ(yi-ŷi)²

12. Mean Absolute Error

MAE = (1/n)Σ|yi-ŷi|

13. Root Mean Squared Error

RMSE = √MSE

14. Cross-Entropy Loss

L = -Σyi log(ŷi)

15. Binary Cross-Entropy

L = -[ylog(ŷ)+(1-y)log(1-ŷ)]

16. Hinge Loss

L = max(0,1-yŷ)

17. Regularization

L1 = λΣ|wj|

L2 = λΣwj²

--------------------------------------------------

13. MODEL EVALUATION METRICS

13.1 REGRESSION METRICS

1. Mean Absolute Error (MAE)

MAE = (1/n)Σ|yi-ŷi|

2. Mean Squared Error (MSE)

MSE = (1/n)Σ(yi-ŷi)²

3. Root Mean Squared Error (RMSE)

RMSE = √[(1/n)Σ(yi-ŷi)²]

4. R-Squared Score

R² = 1 - SSres/SStot

5. Adjusted R-Squared

Adjusted R² = 1 - (1-R²)(n-1)/(n-p-1)

6. Mean Absolute Percentage Error (MAPE)

MAPE = (100/n)Σ|(yi-ŷi)/yi|

Note: MAPE is undefined when actual values are zero.

13.2 CLASSIFICATION METRICS

Confusion Matrix:

TP = True Positive
TN = True Negative
FP = False Positive
FN = False Negative

1. Accuracy

Accuracy = (TP+TN)/(TP+TN+FP+FN)

2. Precision

Precision = TP/(TP+FP)

3. Recall

Recall = TP/(TP+FN)

4. Specificity

Specificity = TN/(TN+FP)

5. F1-Score

F1 = 2 × (Precision × Recall)/(Precision + Recall)

6. ROC-AUC

Measures how well a classifier separates positive and negative classes across different thresholds.

7. Log Loss

LogLoss = -(1/n)Σ[yilog(pi)+(1-yi)log(1-pi)]

8. Balanced Accuracy

Balanced Accuracy = (Sensitivity + Specificity)/2

9. Matthews Correlation Coefficient (MCC)

MCC = (TP×TN - FP×FN) /
√[(TP+FP)(TP+FN)(TN+FP)(TN+FN)]

--------------------------------------------------

14. IMPORTANT DIFFERENCES

Regression:
Predicts continuous numerical values.

Classification:
Predicts categories or classes.

Clustering:
Groups similar data points.

Dimensionality Reduction:
Reduces the number of features.

Association:
Finds relationships between items.

Anomaly Detection:
Finds unusual data points.

Semi-Supervised Learning:
Learns from labeled and unlabeled data.

Reinforcement Learning:
Learns actions through rewards.

Self-Supervised Learning:
Generates training targets from data itself.

Ensemble Learning:
Combines multiple models.

Deep Learning:
Uses neural networks with multiple layers.

Transfer Learning:
Reuses knowledge from another task.

Active Learning:
Selects informative data for labeling.

Online Learning:
Learns continuously from incoming data.

--------------------------------------------------

15. IMPORTANT NOTES ABOUT ALGORITHM CATEGORIES

- LDA is a supervised classification and dimensionality reduction method.
- PCA is an unsupervised dimensionality reduction method.
- Random Forest is an ensemble method used for regression and classification.
- XGBoost, LightGBM, and CatBoost are gradient boosting algorithms.
- CNN, RNN, LSTM, GRU, and Transformer are deep learning architectures.
- Self-Supervised Learning is a learning approach, not a model architecture.
- Bagging, Boosting, and Stacking are ensemble learning techniques.
- Q-Learning, SARSA, PPO, and DQN are reinforcement learning algorithms.

CONCLUSION

Machine Learning contains different learning paradigms, algorithms, model architectures, optimization techniques, and evaluation methods. The appropriate method depends on the type of data, learning objective, and problem being solved.
