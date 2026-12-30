# Types of Machine Learning (ML)

Machine Learning (ML) is mainly divided into four types:

## 1. Supervised Learning
Supervised Learning is a type of Machine Learning where a model is trained using labeled data. It learns from input data and its correct output to make predictions on new data.

**Example:** Predicting house prices using house size, age, and location.

**Main Tasks:**
- Classification
- Regression

**Algorithms:**
- Linear Regression
- Logistic Regression
- Decision Tree
- Random Forest
- Support Vector Machine (SVM)
- K-Nearest Neighbors (KNN)

## 2. Unsupervised Learning
Unsupervised Learning is a type of Machine Learning where a model is trained using unlabeled data. It finds hidden patterns, relationships, and groups in the data without predefined outputs.

**Example:** Grouping customers based on their shopping behavior.

**Main Tasks:**
- Clustering
- Association
- Dimensionality Reduction

**Algorithms:**
- K-Means Clustering
- Hierarchical Clustering
- DBSCAN
- Apriori Algorithm
- Principal Component Analysis (PCA)

## 3. Semi-Supervised Learning
Semi-Supervised Learning is a type of Machine Learning where a model is trained using a small amount of labeled data and a large amount of unlabeled data.

**Example:** Training an image recognition model using a few labeled images and thousands of unlabeled images.

**Uses:**
- Image Classification
- Speech Recognition
- Medical Image Analysis

## 4. Reinforcement Learning
Reinforcement Learning is a type of Machine Learning where an agent learns by interacting with an environment. It takes actions and receives rewards or penalties to improve its performance.

**Example:** Training a robot to walk or teaching an AI to play chess.

**Main Elements:**
- Agent
- Environment
- Action
- Reward
- Policy

**Algorithms:**
- Q-Learning
- Deep Q-Network (DQN)
- SARSA
- Policy Gradient

## Short Summary

| Type                     | Learning Method                 | Example                |
|--------------------------|---------------------------------|------------------------|
| Supervised Learning      | Labeled Data                    | House Price Prediction |
| Unsupervised Learning    | Unlabeled Data                  | Customer Grouping      |
| Semi-Supervised Learning | Both Labeled and Unlabeled Data | Image Recognition      |
| Reinforcement Learning   | Reward and Penalty              | Game Playing           |

**Note:** The four main types of Machine Learning are Supervised Learning, Unsupervised Learning, Semi-Supervised Learning, and Reinforcement Learning.


 LEARNING ALGORITHMS – MATHEMATICAL FORMULAS

1. SUPERVISED LEARNING

A. REGRESSION ALGORITHMS

1. Simple Linear Regression
ŷ = b₀ + b₁x
b₁ = Σ(xᵢ - x̄)(yᵢ - ȳ) / Σ(xᵢ - x̄)²
b₀ = ȳ - b₁x̄

2. Multiple Linear Regression
ŷ = b₀ + b₁x₁ + b₂x₂ + ... + bₙxₙ
β = (XᵀX)⁻¹XᵀY

3. Polynomial Regression
ŷ = b₀ + b₁x + b₂x² + ... + bₙxⁿ

4. Ridge Regression (L2)
J(β) = Σ(yᵢ - ŷᵢ)² + λΣβⱼ²

5. Lasso Regression (L1)
J(β) = Σ(yᵢ - ŷᵢ)² + λΣ|βⱼ|

6. Elastic Net Regression
J(β) = MSE + λ₁Σ|βⱼ| + λ₂Σβⱼ²

7. Bayesian Linear Regression
P(β|X,Y) ∝ P(Y|X,β)P(β)

8. Decision Tree Regression
MSE = (1/N)Σ(yᵢ - ȳ)²

9. Random Forest Regression
ŷ = (1/B)ΣTᵦ(x)

10. Extra Trees Regression
ŷ = (1/B)ΣTᵦ(x)

11. Gradient Boosting Regression
Fₘ(x) = Fₘ₋₁(x) + γₘhₘ(x)

12. XGBoost Regression
Obj = Σl(yᵢ, ŷᵢ) + ΣΩ(fₖ)
Ω(f) = γT + (λ/2)Σwⱼ²

13. LightGBM Regression
Obj = ΣL(yᵢ, ŷᵢ) + Ω(f)

14. CatBoost Regression
F(x) = Σαₜhₜ(x)
J = ΣL(yᵢ, F(xᵢ))

15. Support Vector Regression (SVR)
f(x) = wᵀx + b
Minimize: (1/2)||w||² + CΣ(ξᵢ + ξᵢ*)

16. K-Nearest Neighbors Regression
ŷ = (1/K)Σyᵢ
d(x,z) = √Σ(xⱼ-zⱼ)²

17. AdaBoost Regression
F(x) = Σαₜhₜ(x)

18. Huber Regression
Lδ(r) = ½r², if |r| ≤ δ
Lδ(r) = δ(|r| - δ/2), otherwise

19. Quantile Regression
Minimize: Σρτ(yᵢ - xᵢᵀβ)
ρτ(u) = u(τ - I(u < 0))

20. Poisson Regression
P(Y=y) = e⁻λλʸ/y!
log(λ) = β₀ + β₁x₁ + ... + βₙxₙ


B. CLASSIFICATION ALGORITHMS

1. Logistic Regression
P(Y=1|X) = 1/(1+e⁻ᶻ)
z = b₀ + b₁x₁ + ... + bₙxₙ

2. K-Nearest Neighbors (KNN)
d(x,z) = √Σ(xⱼ-zⱼ)²
ŷ = Mode(y₁,y₂,...,yₖ)

3. Support Vector Machine (SVM)
wᵀx + b = 0
Minimize: ½||w||² + CΣξᵢ
Constraint: yᵢ(wᵀxᵢ+b) ≥ 1-ξᵢ

4. Decision Tree Classifier
Gini = 1 - Σpᵢ²
Entropy = -Σpᵢlog₂pᵢ

5. Random Forest Classifier
ŷ = Mode(T₁(x),T₂(x),...,Tᵦ(x))

6. Extra Trees Classifier
ŷ = Mode(T₁(x),T₂(x),...,Tᵦ(x))

7. Naive Bayes
P(C|X) = P(X|C)P(C)/P(X)

8. Gaussian Naive Bayes
P(x|C) = 1/√(2πσ²) × e^(-(x-μ)²/(2σ²))

9. Multinomial Naive Bayes
P(X|C) ∝ ΠP(xᵢ|C)^xᵢ

10. Bernoulli Naive Bayes
P(X|C) = Πpᵢ^xᵢ(1-pᵢ)^(1-xᵢ)

11. Complement Naive Bayes
P(xᵢ|C) = (Nᵢ,¬C + α)/(ΣⱼNⱼ,¬C + αn)

12. AdaBoost Classifier
F(x) = Σαₜhₜ(x)
αₜ = ½ln((1-εₜ)/εₜ)

13. Gradient Boosting Classifier
Fₘ(x) = Fₘ₋₁(x) + γₘhₘ(x)

14. XGBoost Classifier
Obj = Σl(yᵢ, ŷᵢ) + ΣΩ(fₖ)

15. LightGBM Classifier
Obj = ΣL(yᵢ, ŷᵢ) + Ω(f)

16. CatBoost Classifier
P(Y=1|X) = 1/(1+e^(-F(x)))

17. Linear Discriminant Analysis (LDA)
δₖ(x) = xᵀΣ⁻¹μₖ - ½μₖᵀΣ⁻¹μₖ + log(πₖ)

18. Quadratic Discriminant Analysis (QDA)
δₖ(x) = -½log|Σₖ| - ½(x-μₖ)ᵀΣₖ⁻¹(x-μₖ) + log(πₖ)

19. Perceptron
ŷ = sign(wᵀx+b)
w(new) = w(old) + ηyᵢxᵢ

20. Passive Aggressive Classifier
Lᵢ = max(0, 1-yᵢwᵀxᵢ)
τᵢ = Lᵢ/||xᵢ||²

21. SGD Classifier
wₜ₊₁ = wₜ - η∇L(wₜ)

22. Calibrated Classifier
P(Y=1|X) = g(f(X))
Platt Scaling: P = 1/(1+e^(Af(X)+B))


2. UNSUPERVISED LEARNING

A. CLUSTERING ALGORITHMS

1. K-Means
J = ΣₖΣ(xᵢ∈Cₖ)||xᵢ-μₖ||²

2. K-Medoids
J = ΣₖΣ(xᵢ∈Cₖ)d(xᵢ,mₖ)

3. Hierarchical Clustering
D(A,B) = min d(a,b)

4. Agglomerative Clustering
D(A,B) = min d(a,b)

5. Divisive Clustering
C → C₁ ∪ C₂

6. DBSCAN
Nε(p) = {q : d(p,q) ≤ ε}
Core Point: |Nε(p)| ≥ MinPts

7. HDBSCAN
dₘᵣ(a,b) = max(coreₖ(a), coreₖ(b), d(a,b))

8. OPTICS
ReachabilityDistance(p,o) = max(CoreDistance(o), d(o,p))

9. Mean Shift
m(x) = [ΣK(x-xᵢ)xᵢ / ΣK(x-xᵢ)] - x

10. Gaussian Mixture Model (GMM)
P(x) = ΣπₖN(x|μₖ,Σₖ)

11. Spectral Clustering
L = D - A
Lsym = I - D⁻¹/²AD⁻¹/²

12. BIRCH
CF = (N, LS, SS)
Centroid = LS/N

13. Affinity Propagation
r(i,k) = s(i,k) - max[a(i,k')+s(i,k')]
a(i,k) = min(0, r(k,k)+Σmax(0,r(i',k)))

14. Fuzzy C-Means
Jₘ = ΣᵢΣⱼuᵢⱼᵐ||xᵢ-cⱼ||²

15. Self-Organizing Maps (SOM)
wᵢ(t+1) = wᵢ(t) + η(t)h꜀ᵢ(t)[x-wᵢ(t)]


B. DIMENSIONALITY REDUCTION

1. PCA
Cov(X) = (1/(n-1))(X-X̄)ᵀ(X-X̄)
Cv = λv
Z = XW

2. Kernel PCA
Kᵢⱼ = k(xᵢ,xⱼ)
Kα = λα

3. LDA
J(W) = |WᵀSᴮW|/|WᵀSᵂW|

4. t-SNE
KL(P||Q) = ΣPᵢⱼlog(Pᵢⱼ/Qᵢⱼ)

5. UMAP
wᵢⱼ = exp(-max(0,d(xᵢ,xⱼ)-ρᵢ)/σᵢ)

6. ICA
X = AS
S = WX

7. Truncated SVD
X ≈ UₖΣₖVₖᵀ

8. Factor Analysis
X = ΛF + ε

9. NMF
X ≈ WH
Minimize: ||X-WH||², W,H ≥ 0

10. Random Projection
Y = XR

11. Autoencoders
z = fθ(x)
x̂ = gφ(z)
L = ||x-x̂||²

12. Isomap
Dᵢⱼ = GeodesicDistance(xᵢ,xⱼ)

13. LLE
Minimize: Σᵢ||xᵢ-ΣⱼWᵢⱼxⱼ||²


C. ASSOCIATION RULE LEARNING

1. Apriori
Support(A) = Count(A)/N
Confidence(A→B) = Support(A∪B)/Support(A)

2. Eclat
Support(X) = |T(X)|/N

3. FP-Growth
Support(X) = Count(X)/N

4. Association Rule Mining
Lift(A→B) = Support(A∪B)/(Support(A)Support(B))


D. ANOMALY DETECTION

1. Isolation Forest
s(x,n) = 2^(-E(h(x))/c(n))

2. Local Outlier Factor (LOF)
LOFₖ(p) = Average(lrdₖ(o)/lrdₖ(p))

3. One-Class SVM
Minimize: ½||w||² + (1/(νn))Σξᵢ - ρ

4. Elliptic Envelope
D²(x) = (x-μ)ᵀΣ⁻¹(x-μ)

5. DBSCAN-Based Anomaly Detection
|Nε(p)| < MinPts

6. Robust Covariance
D²(x) = (x-μ̂)ᵀΣ̂⁻¹(x-μ̂)

7. Autoencoder-Based Anomaly Detection
Error(x) = ||x-x̂||²


3. SEMI-SUPERVISED LEARNING

1. Self-Training
L = Lsupervised + λLpseudo

2. Co-Training
L = L₁ + L₂

3. Label Propagation
F(t+1) = SF(t)

4. Label Spreading
F(t+1) = αSF(t) + (1-α)Y

5. Semi-Supervised SVM
Minimize: ½||w||² + CΣLξᵢ + C*ΣUξⱼ

6. Pseudo-Labeling
ŷ = argmax P(c|x)

7. Mean Teacher
θ't = αθ't-1 + (1-α)θt

8. MixMatch
L = Lx + λuLu

9. FixMatch
L = Ls + λuLu

10. FlexMatch
L = Ls + λuLu

11. Virtual Adversarial Training (VAT)
r_adv = argmax D_KL(p(y|x)||p(y|x+r))

12. Ladder Networks
L = Lsupervised + λΣLdenoising(l)


4. REINFORCEMENT LEARNING

A. VALUE-BASED ALGORITHMS

1. Q-Learning
Q(s,a) ← Q(s,a) + α[r + γmax Q(s',a') - Q(s,a)]

2. DQN
L(θ) = E[(r + γmax Q(s',a';θ⁻) - Q(s,a;θ))²]

3. Double DQN
Y = r + γQ(s', argmax Q(s',a';θ); θ⁻)

4. Dueling DQN
Q(s,a) = V(s) + A(s,a) - Average(A(s,a'))

5. SARSA
Q(s,a) ← Q(s,a) + α[r + γQ(s',a') - Q(s,a)]

6. Expected SARSA
Q(s,a) ← Q(s,a) + α[r + γΣπ(a'|s')Q(s',a') - Q(s,a)]

7. C51
Z(s,a) = Σpᵢ(s,a)zᵢ

8. Rainbow DQN
Q(s,a) = Σpᵢ(s,a)zᵢ


B. POLICY-BASED ALGORITHMS

1. REINFORCE
∇J(θ) = E[∇logπθ(a|s)Gₜ]

2. Vanilla Policy Gradient
θ ← θ + α∇J(θ)

3. Natural Policy Gradient
θ ← θ + αF⁻¹∇J(θ)

4. TRPO
Maximize: E[(πθ/πold)A]
Constraint: E[DKL(πold||πθ)] ≤ δ


C. ACTOR-CRITIC ALGORITHMS

1. Actor-Critic
δ = r + γV(s') - V(s)

2. A2C
Lactor = -logπ(a|s)A(s,a)

3. A3C
θ ← θ + α∇logπ(a|s)A(s,a)

4. DDPG
∇J ≈ E[∇aQ(s,a)∇θμθ(s)]

5. TD3
y = r + γmin(Q₁'(s',a'), Q₂'(s',a'))

6. SAC
J(π) = E[Σr(s,a) + αH(π)]

7. PPO
Lclip = E[min(rₜAₜ, clip(rₜ,1-ε,1+ε)Aₜ)]

8. Advantage Actor-Critic
A(s,a) = Q(s,a) - V(s)


D. MODEL-BASED REINFORCEMENT LEARNING

1. Dyna-Q
Q(s,a) ← Q(s,a) + α[r+γmaxQ(s',a')-Q(s,a)]

2. MPC
Minimize: Σc(sₜ,aₜ) + cf(sH)

3. MuZero
rₜ,vₜ,pₜ = fθ(sₜ)

4. Dreamer
L = Lreconstruction + LKL + Lreward

5. World Models
zₜ = Encoder(xₜ)
zₜ₊₁ = Dynamics(zₜ,aₜ)


5. SELF-SUPERVISED LEARNING

1. Contrastive Learning
L = -log[exp(sim(zᵢ,zⱼ)/τ)/Σexp(sim(zᵢ,zₖ)/τ)]

2. SimCLR
LNT-Xent = -log[exp(sim(zᵢ,zⱼ)/τ)/Σₖ≠ᵢexp(sim(zᵢ,zₖ)/τ)]

3. MoCo
L = -log[exp(q·k+/τ)/(exp(q·k+/τ)+Σexp(q·k-/τ))]

4. BYOL
L = 2 - 2cos(qθ(zθ), zξ')

5. SimSiam
L = -½[cos(p₁,stopgrad(z₂))+cos(p₂,stopgrad(z₁))]

6. DINO
L = -ΣPteacher log(Pstudent)

7. Masked Autoencoders (MAE)
L = (1/|M|)Σᵢ∈M||xᵢ-x̂ᵢ||²

8. BERT MLM
L = -Σᵢ∈M logP(xᵢ|X\M)

9. GPT Causal Language Modeling
L = -ΣₜlogP(xₜ|x₁,...,xₜ₋₁)

10. Word2Vec
P(wo|wc) = exp(vwoᵀvwc)/Σexp(vwᵀvwc)

11. FastText
vw = Σg∈Gw zg

12. SwAV
L = -Σᵢₖqᵢₖlogpᵢₖ

13. VICReg
L = λLinvariance + μLvariance + νLcovariance

14. CLIP
L = ½(Limage→text + Ltext→image)


6. ENSEMBLE LEARNING

A. BAGGING

1. Bagging Classifier
ŷ = Mode(h₁(x),...,hB(x))

2. Bagging Regressor
ŷ = (1/B)Σhᵦ(x)

3. Random Forest
ŷ = (1/B)ΣTᵦ(x)

4. Extra Trees
ŷ = (1/B)ΣTᵦ(x)

5. Random Subspace
Xᵦ = X[:,Sᵦ]

B. BOOSTING

1. AdaBoost
F(x) = Σαₜhₜ(x)

2. Gradient Boosting
Fₘ(x) = Fₘ₋₁(x) + γₘhₘ(x)

3. XGBoost
Obj = Σl(yᵢ,ŷᵢ) + ΣΩ(fₖ)

4. LightGBM
Obj = ΣL(yᵢ,ŷᵢ) + Ω(f)

5. CatBoost
F(x) = Σαₜhₜ(x)

6. HistGradientBoosting
Fₘ(x) = Fₘ₋₁(x) + γₘhₘ(x)

C. STACKING AND VOTING

1. Stacking Classifier
ŷ = MetaModel(h₁(x),...,hB(x))

2. Stacking Regressor
ŷ = g(h₁(x),...,hB(x))

3. Voting Classifier
ŷ = Mode(h₁(x),...,hB(x))

4. Voting Regressor
ŷ = (1/B)Σhᵦ(x)

5. Blending
ŷ = g(h₁(x),...,hB(x))

6. Weighted Averaging
ŷ = Σwᵢhᵢ(x)
Σwᵢ = 1


7. DEEP LEARNING

A. ARTIFICIAL NEURAL NETWORKS

1. ANN
y = f(WX+b)

2. FNN
a(l) = f(W(l)a(l-1)+b(l))

3. MLP
h = f(W₁x+b₁)
y = g(W₂h+b₂)

4. DNN
a(l) = f(W(l)a(l-1)+b(l))

5. RBFN
y = Σwᵢexp(-||x-cᵢ||²/(2σᵢ²))


B. CONVOLUTIONAL NEURAL NETWORKS

1. LeNet
Y = f(X*K+b)

2. AlexNet
Y = f(W*X+b)

3. VGG16
Y = Conv3×3(X)

4. VGG19
Y = Conv3×3(X)

5. GoogLeNet
Y = Concat(f₁(X),f₂(X),f₃(X),f₄(X))

6. Inception
Y = Concat(Conv₁(X),Conv₃(X),Conv₅(X),Pool(X))

7. ResNet
y = F(x)+x

8. DenseNet
xₗ = Hₗ([x₀,x₁,...,xₗ₋₁])

9. MobileNet
Y = Pointwise(Depthwise(X))

10. EfficientNet
d = α^φ, w = β^φ, r = γ^φ
αβ²γ² ≈ 2

11. ConvNeXt
Y = ConvNeXtBlock(X)

12. Xception
Y = Pointwise(Depthwise(X))


C. RECURRENT NEURAL NETWORKS

1. Simple RNN
hₜ = tanh(Wₓₕxₜ + Wₕₕhₜ₋₁ + bₕ)

2. LSTM
fₜ = σ(Wf[hₜ₋₁,xₜ]+bf)
iₜ = σ(Wi[hₜ₋₁,xₜ]+bi)
C̃ₜ = tanh(Wc[hₜ₋₁,xₜ]+bc)
Cₜ = fₜCₜ₋₁ + iₜC̃ₜ
oₜ = σ(Wo[hₜ₋₁,xₜ]+bo)
hₜ = oₜtanh(Cₜ)

3. GRU
zₜ = σ(Wzxₜ+Uzhₜ₋₁)
rₜ = σ(Wrxₜ+Urhₜ₋₁)
h̃ₜ = tanh(Whxₜ+Uh(rₜ⊙hₜ₋₁))
hₜ = (1-zₜ)⊙hₜ₋₁ + zₜ⊙h̃ₜ

4. Bidirectional RNN
hₜ = [hforward; hbackward]

5. Bidirectional LSTM
hₜ = [LSTMforward; LSTMbackward]

6. Bidirectional GRU
hₜ = [GRUforward; GRUbackward]

7. Stacked LSTM
hₜ(l) = LSTM(l)(hₜ(l-1))

8. Seq2Seq
P(Y|X) = ΠₜP(yₜ|y<ₜ,X)


D. TRANSFORMER MODELS

1. Transformer
Attention(Q,K,V) = softmax(QKᵀ/√dk)V

2. BERT
L = LMLM + LNSP

3. GPT
P(X) = ΠₜP(xₜ|x₁,...,xₜ₋₁)

4. RoBERTa
L = -Σᵢ∈MlogP(xᵢ|X\M)

5. DistilBERT
L = αLMLM + βLdistillation + γLcosine

6. ALBERT
L = LMLM + LSOP

7. XLNet
L = -ΣₜlogP(xzₜ|xz<ₜ)

8. T5
L = -ΣₜlogP(yₜ|y<ₜ,X)

9. BART
L = -ΣₜlogP(xₜ|x<ₜ,Corrupted(X))

10. Vision Transformer
Z₀ = [xclass; xₚ¹E;...;xₚᴺE] + Epos

11. Swin Transformer
Attention = softmax(QKᵀ/√dk+B)V

12. DeBERTa
Attention = softmax((QcKcᵀ+QrKrᵀ)/√d)V

13. ELECTRA
L = LMLM + LRTD

14. Longformer
Attention = LocalAttention + GlobalAttention

15. Transformer-XL
hₜ = Transformer(xₜ,hₜ₋₁memory)


E. AUTOENCODER MODELS

1. Basic Autoencoder
z = fθ(x), x̂ = gφ(z)
L = ||x-x̂||²

2. Sparse Autoencoder
L = ||x-x̂||² + λΣ|hⱼ|

3. Denoising Autoencoder
L = ||x-g(f(x̃))||²

4. Variational Autoencoder
L = -E[log p(x|z)] + KL(q(z|x)||p(z))

5. Convolutional Autoencoder
z = ConvEncoder(x)
x̂ = ConvDecoder(z)

6. Contractive Autoencoder
L = ||x-x̂||² + λ||∂h/∂x||F²

7. Adversarial Autoencoder
L = Lreconstruction + Ladversarial


F. GENERATIVE MODELS

1. GAN
MinG MaxD V(D,G)
V = E[logD(x)] + E[log(1-D(G(z)))]

2. DCGAN
G(z) → FakeImage
D(x) → P(Real)

3. Conditional GAN
MinG MaxD E[logD(x|y)] + E[log(1-D(G(z|y)|y))]

4. CycleGAN
L = LGAN + λLcycle

5. StyleGAN
w = f(z)
x = G(w)

6. Pix2Pix
L = LGAN + λLL1

7. WGAN
L = E[D(fake)] - E[D(real)]

8. Diffusion Models
q(xt|xt-1) = N(√(1-βt)xt-1, βtI)

9. DDPM
L = E[||ε-εθ(xt,t)||²]

10. Stable Diffusion
L = Ldiffusion + Ltext-conditioning

11. Flow-Based Models
log pX(x) = log pZ(f(x)) + log|det(∂f/∂x)|

12. Autoregressive Models
P(X) = ΠᵢP(xᵢ|x₁,...,xᵢ₋₁)


8. PROBABILISTIC AND BAYESIAN MODELS

1. Bayesian Linear Regression
P(β|X,Y) ∝ P(Y|X,β)P(β)

2. Bayesian Logistic Regression
P(Y=1|X,β) = σ(Xβ)
P(β|X,Y) ∝ P(Y|X,β)P(β)

3. Naive Bayes
P(C|X) ∝ P(C)ΠP(xᵢ|C)

4. Bayesian Networks
P(X₁,...,Xₙ) = ΠP(Xᵢ|Parents(Xᵢ))

5. Hidden Markov Model
P(X,Z) = P(z₁)ΠP(zₜ|zₜ₋₁)ΠP(xₜ|zₜ)

6. Gaussian Mixture Model
P(x) = ΣπₖN(x|μₖ,Σₖ)

7. Gaussian Processes
f(x) ~ GP(m(x),k(x,x'))

8. Markov Random Fields
P(X) = (1/Z)Πψc(Xc)

9. Conditional Random Fields
P(Y|X) = (1/Z(X))exp(Σλₖfₖ(Y,X))

10. Dynamic Bayesian Networks
P(X₁:T) = P(X₁)ΠP(Xₜ|Xₜ₋₁)


9. TIME SERIES FORECASTING MODELS

1. Autoregression (AR)
Yₜ = c + ΣφᵢYₜ₋ᵢ + εₜ

2. Moving Average (MA)
Yₜ = μ + εₜ + Σθᵢεₜ₋ᵢ

3. ARMA
Yₜ = c + ΣφᵢYₜ₋ᵢ + εₜ + Σθⱼεₜ₋ⱼ

4. ARIMA
φ(B)(1-B)ᵈYₜ = c + θ(B)εₜ

5. SARIMA
ARIMA(p,d,q)(P,D,Q)s

6. SARIMAX
φ(B)Φ(Bs)(1-B)ᵈ(1-Bs)ᴰYₜ = θ(B)Θ(Bs)εₜ + βXₜ

7. VAR
Yₜ = c + A₁Yₜ₋₁ + ... + AₚYₜ₋ₚ + εₜ

8. VECM
ΔYₜ = ΠYₜ₋₁ + ΣΓᵢΔYₜ₋ᵢ + εₜ

9. Exponential Smoothing
ŷₜ₊₁ = αyₜ + (1-α)ŷₜ

10. Holt-Winters
Lₜ = α(yₜ-Sₜ₋ₛ)+(1-α)(Lₜ₋₁+Tₜ₋₁)
Tₜ = β(Lₜ-Lₜ₋₁)+(1-β)Tₜ₋₁

11. Prophet
y(t) = g(t) + s(t) + h(t) + εₜ

12. TBATS
yₜ = lₜ + φbₜ + Σsₜ(i) + εₜ

13. Theta Model
Yₜ = θZₜ + (1-θ)Tₜ

14. N-BEATS
Forecast = Backcast + ForecastComponent

15. N-HiTS
ŷ = Σŷ(l)

16. DeepAR
P(Y1:T|X) = ΠP(yₜ|y<ₜ,X)

17. Temporal Fusion Transformer
ŷₜ = TFT(X₁:ₜ)

18. LSTM Forecasting
hₜ = LSTM(xₜ,hₜ₋₁)
ŷₜ₊₁ = Wohₜ + bo

19. GRU Forecasting
hₜ = GRU(xₜ,hₜ₋₁)
ŷₜ₊₁ = Wohₜ + bo

20. PatchTST
X → Patches → Transformer → Forecast


10. SPECIALIZED MACHINE LEARNING MODELS

A. RECOMMENDATION SYSTEMS

1. Collaborative Filtering
r̂ui = μ + bu + bi + puᵀqi

2. Content-Based Filtering
Similarity(A,B) = (A·B)/(||A||||B||)

3. Matrix Factorization
R ≈ UVᵀ
r̂ui = UuᵀVi

4. Singular Value Decomposition
A = UΣVᵀ


B. RANKING MODELS

1. RankNet
Pij = 1/(1+e^(-(si-sj)))

2. LambdaRank
λij = -σ/(1+e^(σ(si-sj))) × |ΔNDCGij|

3. LambdaMART
Fm(x) = Fm-1(x) + ηhm(x)


C. SURVIVAL ANALYSIS

1. Cox Proportional Hazards
h(t|X) = h₀(t)e^(βᵀX)

2. Random Survival Forest
Ŝ(t|x) = (1/B)ΣŜb(t|x)


D. GRAPH MACHINE LEARNING

1. GCN
H(l+1) = σ(D̃⁻¹/²ÃD̃⁻¹/²H(l)W(l))

2. GAT
αij = softmax(LeakyReLU(aᵀ[Whi||Whj]))
hi' = σ(ΣαijWhj)

3. GraphSAGE
hv(k) = σ(W(k)[hv(k-1)||AGG(hu(k-1))])

4. GIN
hv(k) = MLP((1+ε)hv(k-1)+Σhu(k-1))


E. EVOLUTIONARY ALGORITHMS

1. Genetic Algorithm
Fitness = f(x)
NewPopulation = Mutation(Crossover(Population))

2. Genetic Programming
f* = argmax Fitness(f)

3. Differential Evolution
vi = xr1 + F(xr2-xr3)


F. ONLINE LEARNING

1. Passive Aggressive
τ = max(0,1-ywᵀx)/||x||²
wnew = w + τyx

2. Online SGD
wₜ₊₁ = wₜ - η∇Lₜ(wₜ)

3. Perceptron
wnew = w + ηyx


G. ACTIVE LEARNING

1. Uncertainty Sampling
x* = argmin maxc P(c|x)

2. Query-by-Committee
x* = argmax Disagreement(H₁(x),...,HB(x))

3. Expected Model Change
x* = argmax Eᵧ[||∇θL(x,y)||]


H. TRANSFER LEARNING

1. Fine-Tuning
θ* = argmin Ltarget(θ)

2. Feature Extraction
z = fpretrained(x)
ŷ = gφ(z)

3. Domain Adaptation
L = Lsource + λLdomain


I. CAUSAL MACHINE LEARNING

1. Causal Forest
τ(x) = E[Y(1)-Y(0)|X=x]

2. Double Machine Learning
θ̂ = [Σ(Dᵢ-m̂(Xᵢ))²]⁻¹
     × Σ(Dᵢ-m̂(Xᵢ))(Yᵢ-ĝ(Xᵢ))

3. Causal BART
Yᵢ = μ(Xᵢ) + τ(Xᵢ)Wᵢ + εᵢ


IMPORTANT MACHINE LEARNING FORMULAS

1. Mean
x̄ = Σxᵢ/n

2. Variance
σ² = Σ(xᵢ-x̄)²/n

3. Standard Deviation
σ = √σ²

4. Covariance
Cov(X,Y) = E[(X-μx)(Y-μy)]

5. Correlation
r = Cov(X,Y)/(σxσy)

6. Euclidean Distance
d = √Σ(xᵢ-yᵢ)²

7. Manhattan Distance
d = Σ|xᵢ-yᵢ|

8. Minkowski Distance
d = (Σ|xᵢ-yᵢ|ᵖ)^(1/p)

9. Dot Product
A·B = Σaᵢbᵢ

10. Sigmoid
σ(x) = 1/(1+e⁻ˣ)

11. ReLU
f(x) = max(0,x)

12. Tanh
f(x) = tanh(x)

13. Softmax
Pᵢ = eᶻⁱ/Σeᶻʲ


MODEL EVALUATION FORMULAS

REGRESSION METRICS

1. MAE
MAE = (1/n)Σ|yᵢ-ŷᵢ|

2. MSE
MSE = (1/n)Σ(yᵢ-ŷᵢ)²

3. RMSE
RMSE = √[(1/n)Σ(yᵢ-ŷᵢ)²]

4. R-Squared
R² = 1 - [Σ(yᵢ-ŷᵢ)²/Σ(yᵢ-ȳ)²]


CLASSIFICATION METRICS

1. Accuracy
Accuracy = (TP+TN)/(TP+TN+FP+FN)

2. Precision
Precision = TP/(TP+FP)

3. Recall
Recall = TP/(TP+FN)

4. F1 Score
F1 = 2×(Precision×Recall)/(Precision+Recall)

5. Specificity
Specificity = TN/(TN+FP)