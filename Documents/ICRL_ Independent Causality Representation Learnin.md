<img src="../Images/hcmus-logo.png" alt="HCMUS Logo" width="600">

---

## - [ICRL: Independent Causality Representation Learning for Domain Generalization - Phân tích Chi tiết](#icrl-independent-causality-representation-learning-for-domain-generalization---phân-tích-chi-tiết)
- [- ICRL: Independent Causality Representation Learning for Domain Generalization - Phân tích Chi tiết](#--icrl-independent-causality-representation-learning-for-domain-generalization---phân-tích-chi-tiết)
  - [Tổng Quan Về Bài Báo](#tổng-quan-về-bài-báo)
- [1. Khung Lý Thuyết Cơ Bản: Structural Causal Model (SCM)](#1-khung-lý-thuyết-cơ-bản-structural-causal-model-scm)
  - [1.1 Decomposition của Dữ Liệu](#11-decomposition-của-dữ-liệu)
  - [1.2 Do-Calculus và Causal Intervention](#12-do-calculus-và-causal-intervention)
- [2. Nền Tảng Thống Kê: Tại Sao Phải Enforce Tính Độc Lập \& Chuẩn Hóa?](#2-nền-tảng-thống-kê-tại-sao-phải-enforce-tính-độc-lập--chuẩn-hóa)
  - [2.1 Equivalence Giữa Uncorrelated và Independence Cho Normal Distribution](#21-equivalence-giữa-uncorrelated-và-independence-cho-normal-distribution)
- [3. Pipeline](#3-pipeline)
- [4. Các Module của ICRL Framework](#4-các-module-của-icrl-framework)
  - [4.1 Causal Separation Module (Fourier Transform-based Intervention)](#41-causal-separation-module-fourier-transform-based-intervention)
    - [4.1.1 Tại Sao Dùng Fourier Transform?](#411-tại-sao-dùng-fourier-transform)
    - [4.1.2 Công Thức Fourier Transform](#412-công-thức-fourier-transform)
    - [4.1.3 Intervention Qua Linear Interpolation của Amplitude](#413-intervention-qua-linear-interpolation-của-amplitude)
    - [4.1.4 Causal Factor Preservation Loss](#414-causal-factor-preservation-loss)
  - [4.2 Causal Independence Module - GAN-based Normalization](#42-causal-independence-module---gan-based-normalization)
    - [4.2.1 Tại Sao Phải Enforce Independence?](#421-tại-sao-phải-enforce-independence)
    - [4.2.2 Independence Constraint](#422-independence-constraint)
    - [4.2.3 GAN-based Normalization: Đảm Bảo Normal Distribution](#423-gan-based-normalization-đảm-bảo-normal-distribution)
    - [4.2.4 Normal Distribution Loss](#424-normal-distribution-loss)
    - [4.2.5 Combined Loss cho Independence Module](#425-combined-loss-cho-independence-module)
    - [4.2.6 Causal Decomposition Loss](#426-causal-decomposition-loss)
  - [4.3 Adversarial Masking Module](#43-adversarial-masking-module)
    - [4.3.1 Vấn Đề: Không Phải Tất Cả Dimensions Đều Causal](#431-vấn-đề-không-phải-tất-cả-dimensions-đều-causal)
    - [3.3.2 Gumbel-Softmax Mask](#332-gumbel-softmax-mask)
    - [4.3.3 Adversarial Classification](#433-adversarial-classification)
    - [4.3.4 Final Optimization](#434-final-optimization)
- [5. Giải Thích Chi Tiết Quy Trình Implementation](#5-giải-thích-chi-tiết-quy-trình-implementation)
  - [5.1 Training Pipeline](#51-training-pipeline)
  - [5.2 Hyperparameters Quan Trọng](#52-hyperparameters-quan-trọng)
- [6. Tại Sao Phương Pháp Này Hoạt Động Tốt Hơn CIRL?](#6-tại-sao-phương-pháp-này-hoạt-động-tốt-hơn-cirl)
- [7. Kết Quả Thử Nghiệm](#7-kết-quả-thử-nghiệm)
  - [7.1 Datasets](#71-datasets)
  - [7.2 Key Findings](#72-key-findings)

### Tổng Quan Về Bài Báo

Bài báo này giới thiệu **ICRL** (Independent Causality Representation Learning), một khung công tác mới để giải quyết vấn đề **Domain Generalization (DG)** bằng cách **enforce tính độc lập thống kê giữa các nhân tố nhân quả**. Thay vì chỉ dựa vào các mối tương quan thống kê (correlation), các tác giả tập trung vào việc khôi phục các **mối quan hệ nhân quả thực sự** giữa dữ liệu và nhãn, đồng thời đảm bảo các nhân tố nhân quả này hoàn toàn độc lập với nhau.

***

## 1. Khung Lý Thuyết Cơ Bản: Structural Causal Model (SCM)

### 1.1 Decomposition của Dữ Liệu

Dữ liệu đầu vào $x$ được phân tách thành hai thành phần:

$$
x = S + U
$$

Trong đó:

- **S (Causal factors - Nhân tố nhân quả):** Những yếu tố ảnh hưởng trực tiếp đến nhãn $Y$ (ví dụ: hình dáng của mèo trong bài toán phân loại mèo-chó)
- **U (Non-causal factors - Nhân tố phi nhân quả):** Những yếu tố không ảnh hưởng đến nhãn (ví dụ: màu nền, kiểu vẽ)


### 1.2 Do-Calculus và Causal Intervention

Mục tiêu của bài báo là tìm hiểu cấu trúc nhân quả thông qua **causal intervention**:

$$
P(Y \mid do(U), S)
$$

Toán tử $do(\cdot)$ đại diện cho việc **can thiệp trực tiếp** vào các biến, không phải chỉ quan sát chúng. Điều này cho phép loại bỏ các ảnh hưởng không mong muốn và khôi phục mối quan hệ nhân quả thực sự.

***

## 2. Nền Tảng Thống Kê: Tại Sao Phải Enforce Tính Độc Lập \& Chuẩn Hóa?

### 2.1 Equivalence Giữa Uncorrelated và Independence Cho Normal Distribution

Đây là một **insight quan trọng** của bài báo. Với hai biến ngẫu nhiên $X$ và $Y$ có phân phối chung chuẩn (bivariate normal):

$$
\begin{pmatrix} X \\ Y \end{pmatrix} \sim \mathcal{N} \left( \begin{pmatrix} \mu_X \\ \mu_Y \end{pmatrix}, \begin{pmatrix} \sigma_X^2 & \rho \sigma_X \sigma_Y \\ \rho \sigma_X \sigma_Y & \sigma_Y^2 \end{pmatrix} \right)
$$

Hàm mật độ xác suất chung (PDF):

$$
f_{X,Y}(x,y) = \frac{1}{2\pi \sigma_X \sigma_Y \sqrt{1-\rho^2}} \exp \left( - \frac{1}{2(1-\rho^2)} \left( \frac{(x-\mu_X)^2}{\sigma_X^2} + \frac{(y-\mu_Y)^2}{\sigma_Y^2} - 2\rho \frac{(x-\mu_X)(y-\mu_Y)}{\sigma_X \sigma_Y} \right) \right)
$$

**Khi $\rho = 0$ (không tương quan)**:

$$
f_{X,Y}(x,y) = \frac{1}{2\pi \sigma_X \sigma_Y} \exp \left( - \frac{(x-\mu_X)^2}{2\sigma_X^2} \right) \exp \left( - \frac{(y-\mu_Y)^2}{2\sigma_Y^2} \right) = f_X(x) \cdot f_Y(y)
$$

Đây **chính xác bằng tích các PDF biên** - định nghĩa của independence! Do đó, nếu $X, Y$ là normal và không tương quan, thì chúng **độc lập thống kê**.

**Tại sao điều này quan trọng cho Domain Generalization?**

Nếu các nhân tố nhân quả S là độc lập, chúng không bị nhầm lẫn với nhau và không có ảnh hưởng confounding. Điều này giúp mô hình học được các đặc trưng thực sự quan trọng để phân loại, chứ không phải các mối tương quan giả tạo.

***

## 3. Pipeline

*Flowchart*

```mermaid
flowchart TB
    subgraph Input["Input"]
        X["Ảnh x từ<br/>Source Domains"]
    end

    subgraph CSM["1 Causal Separation Module<br/>(Fourier Transform-based Intervention)"]
        direction TB
        FFT["Fourier Transform<br/>𝓕(x) = 𝓐(x) × e^(-j𝓟(x))"]
        AMP["Amplitude 𝓐(x)<br/>(Non-causal factors U)<br/>• Màu sắc, phong cách"]
        PHASE["Phase 𝓟(x)<br/>(Causal factors S)<br/>• Cấu trúc đối tượng"]
        MIX["Amplitude Mixing<br/>𝓐̂ = (1-λ)𝓐(x₀) + λ𝓐(x̂)"]
        IFFT["Inverse FFT<br/>→ Augmented Image x̂"]
        
        FFT --> AMP
        FFT --> PHASE
        AMP --> MIX
        MIX --> IFFT
        PHASE --> IFFT
    end

    subgraph FE["Feature Extraction"]
        ENCODER["CNN Encoder g(·)<br/>(ResNet-18/50)"]
        R0["r⁰ = g(x⁰)<br/>Original Representation"]
        RA["r̂⁰ = g(x̂⁰)<br/>Augmented Representation"]
        
        ENCODER --> R0
        ENCODER --> RA
    end

    subgraph CIM["Causal Independence Module<br/>(GAN-based Normalization)"]
        direction TB
        CORR["Minimize Inter-dim Correlation<br/>min Σ COR(rᵢ, rⱼ), i≠j"]
        GAN["WGAN Normalization<br/>Force → 𝓝(0,1)"]
        NORMAL["Normal Distribution Loss<br/>𝓛_Normal = ½((μ_G-μ₀)² + (σ_G-1)²)"]
        FAC["Causal Decomposition Loss<br/>𝓛_Fac: Max same-dim, Min diff-dim"]
        
        CORR --> GAN
        GAN --> NORMAL
        NORMAL --> FAC
    end

    subgraph AMM["Adversarial Masking Module"]
        direction TB
        GUMBEL["Gumbel-Softmax Mask<br/>m = GS(ŵ(r), kN)<br/>Select top-k dimensions"]
        H1["Classifier h₁<br/>(Superior dims)"]
        H2["Classifier h₂<br/>(Inferior dims)"]
        ADV["Adversarial Training<br/>min 𝓛ᵢₙf + max 𝓛ˢᵘᵖ"]
        
        GUMBEL --> H1
        GUMBEL --> H2
        H1 --> ADV
        H2 --> ADV
    end

    subgraph Loss["Total Loss Optimization"]
        TOTAL["𝓛_total = 𝓛ᵢₙf_cls + 𝓛ˢᵘᵖ_cls + 𝓛_Fac + 𝓛_id"]
    end

    subgraph Output["Output"]
        PRED["Prediction ŷ<br/>Domain-Invariant<br/>Classification"]
        IND["Independent Causal<br/>Factors S"]
    end

    X --> CSM
    CSM --> FE
    FE --> CIM
    CIM --> AMM
    AMM --> Loss
    Loss --"Backprop"--> FE
    AMM --> Output

    classDef inputStyle fill:#e1f5fe,stroke:#01579b,stroke-width:2px
    classDef moduleStyle fill:#fff3e0,stroke:#e65100,stroke-width:2px
    classDef lossStyle fill:#fce4ec,stroke:#c2185b,stroke-width:2px
    classDef outputStyle fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px
    
    class Input inputStyle
    class CSM,CIM,AMM moduleStyle
    class Loss lossStyle
    class Output outputStyle
```

***

## 4. Các Module của ICRL Framework

### 4.1 Causal Separation Module (Fourier Transform-based Intervention)

#### 4.1.1 Tại Sao Dùng Fourier Transform?

Fourier transform phân tách ảnh thành hai thành phần:

- **Amplitude (Biên độ):** Chứa thông tin thống kê cấp thấp (low-order statistics) - thường là **non-causal factors** (phong cách, màu sắc)
- **Phase (Pha):** Chứa thông tin thống kê cấp cao (high-order statistics) - thường là **causal factors** (cấu trúc đối tượng)


#### 4.1.2 Công Thức Fourier Transform

Với ảnh đầu vào $x^0$:

$$
\mathcal{F}(x^0) = \mathcal{A}(x^0) \times e^{-j \mathcal{P}(x^0)}
$$

Trong đó $\mathcal{A}$ là amplitude, $\mathcal{P}$ là phase.

#### 4.1.3 Intervention Qua Linear Interpolation của Amplitude

Để tạo augmented image $\hat{x^0}$, tác giả **can thiệp vào non-causal factors** bằng cách **mix amplitude** với ảnh khác:

$$
\hat{\mathcal{A}}(x^0) = (1 - \lambda) \mathcal{A}(x^0) + \lambda \mathcal{A}(\hat{x^0})
$$

Trong đó $\lambda \sim U(0, 1)$ kiểm soát mức độ perturbation. **Ý tưởng:** bằng cách thay đổi amplitude (non-causal factors) nhưng giữ nguyên phase (causal factors), mô hình buộc phải học những đặc trưng causal bất biến qua các biến đổi phong cách.

Ảnh augmented được khôi phục:

$$
\mathcal{F}(\hat{x^0}) = \hat{\mathcal{A}}(x^0) \times e^{-j \mathcal{P}(x^0)}, \quad \hat{x^0} = \mathcal{F}^{-1}(\mathcal{F}(\hat{x^0}))
$$

#### 4.1.4 Causal Factor Preservation Loss

Để đảm bảo rằng các **causal factors $S$ vẫn bất biến** sau intervention vào $U$, representation generator $g(\cdot)$ được tối ưu:

$$
\max_g \sum_{i=1}^{B} \text{COR}(r_i^0, \hat{r}_i^0)
$$

Trong đó:

- $r_i^0 = g(x_i^0)$ - representation từ ảnh gốc
- $\hat{r}_i^0 = g(\hat{x_i}^0)$ - representation từ ảnh augmented
- COR là hệ số tương quan (correlation coefficient)

**Ý tưởng:** dù amplitude bị thay đổi, representation vẫn nên tương tự nhau, chứng tỏ rằng causal factors được giữ nguyên.

***

### 4.2 Causal Independence Module - GAN-based Normalization

#### 4.2.1 Tại Sao Phải Enforce Independence?

Vấn đề với CIRL (phương pháp trước đó) là nó chỉ test uncorrelated, **không thực sự enforce independence**. Bài báo này nhận thấy rằng trong Domain Generalization, nếu các causal factors không độc lập, chúng có thể bị nhầm lẫn hoặc ảnh hưởng lẫn nhau, dẫn đến spurious correlations.

#### 4.2.2 Independence Constraint

Sau causal separation, tác giả minimize correlation giữa **tất cả các cặp dimensions**:

$$
\min_g \frac{1}{N(N-1)} \sum_{i \neq j} \text{COR}(r_i^0, r_j^0), \quad i \neq j
$$

Điều này đảm bảo không có correlation giữa các dimensions, nhưng **chưa đủ để guarantee independence**.

#### 4.2.3 GAN-based Normalization: Đảm Bảo Normal Distribution

Dựa vào lý thuyết trong mục 2.1, nếu các factors là normal AND uncorrelated, thì chúng độc lập. Do đó, **tác giả thiết kế GAN để force các factors tuân theo normal distribution**.

**Ba GAN Variants được so sánh:**

**(1) Vanilla GAN**

Loss function:

$$
\mathcal{L}_{\text{Vanilla GAN}} = \mathbb{E}_{r \sim p_{\text{data}}(r)}[\log D(r)] + \mathbb{E}_{z \sim p_z(z)} [\log(1 - D(G(z)))]
$$

- Generator G tạo causal factors giả $G(z)$ từ noise $z$
- Discriminator D phân biệt real vs generated

**Vấn đề:** Sử dụng Jensen-Shannon (JS) divergence, mà **JS divergence → hằng số khi hai phân phối không overlap**, dẫn đến vanishing gradients, training không ổn định.

**(2) Wasserstein GAN (WGAN)**

Loss function:

$$
\mathcal{L}_{\text{WGAN}} = \mathbb{E}_{r \sim p_{\text{data}}(r)}[D(r)] - \mathbb{E}_{z \sim p_z(z)}[D(G(z))]
$$

- Thay JS divergence bằng **Wasserstein distance** (Earth Mover's Distance)
- Wasserstein distance cho gradients **mênh mang hơn**, ngay cả khi phân phối không overlap
- Training **ổn định hơn**, ít bị mode collapse

**Vì sao WGAN tốt nhất trong thử nghiệm:**

- Data là simple normal distribution trong [-1, 1]
- WGAN không cần gradient penalty trên simple data
- Outperforms Vanilla GAN (+4.22% on ResNet-18, +1.45% on ResNet-50)

**(3) Wasserstein GAN with Gradient Penalty (WGAN-GP)**

Loss function:

$$
\mathcal{L}_{\text{WGAN-GP}} = \mathbb{E}_{r \sim p_{\text{data}}(r)}[D(r)] - \mathbb{E}_{z \sim p_z(z)}[D(G(z))] + \lambda \mathbb{E}_{\hat{r} \sim p_{\hat{r}}} \left[ \left\| \nabla D(\hat{r}) \right\|_2^2 \right]
$$

- Thêm gradient penalty để enforce Lipschitz continuity
- **Performance tệ hơn WGAN trên task này** vì gradient penalty quá strict cho simple data
- Causes overfitting do quá conservative training


#### 4.2.4 Normal Distribution Loss

Để force GAN output tuân theo normal distribution $\mathcal{N}(\mu_0, 1)$:

$$
\mathcal{L}_{\text{Normal}} = \frac{1}{2} \left( (\mu_G - \mu_0)^2 + (\sigma_G - 1)^2 \right)
$$

- $\mu_G, \sigma_G$ là mean/std của generator output
- Minimize khoảng cách tới target distribution


#### 4.2.5 Combined Loss cho Independence Module

$$
\mathcal{L}_{\text{id}} = \mathcal{L}_{\text{GAN}} + \beta \mathcal{L}_{\text{Normal}}
$$

Trong đó $\beta$ là hyperparameter cân bằng GAN loss vs normalization loss.

#### 4.2.6 Causal Decomposition Loss

Sau khi ensure independence, tác giả apply **causal decomposition loss** để:

- **Maximize correlation** giữa cùng dimensions của $R^0$ (original) và $R^a$ (augmented)
- **Minimize correlation** giữa khác dimensions

$$
\mathcal{L}_{\text{Fac}} = \frac{1}{2} \left\| \frac{\langle \hat{r}_i^0, \hat{r}_j^a \rangle}{\|\hat{r}_i^0\| \|\hat{r}_j^a\|} - \|\xi_{i,j}\|_2 \right\|_2, \quad i, j \in \{1, 2, \ldots, N\}
$$

**Ý tưởng:** Mỗi dimension của representation nên encode một causal factor riêng biệt, độc lập với các dimension khác.

***

### 4.3 Adversarial Masking Module

#### 4.3.1 Vấn Đề: Không Phải Tất Cả Dimensions Đều Causal

Dù enforce independence, **không đảm bảo mỗi dimension encode causal information** cho classification task. Một số dimensions có thể chứa noise hoặc information không liên quan.

#### 3.3.2 Gumbel-Softmax Mask

Tác giả học một mask $m$ qua Gumbel-Softmax để **select top-k dimensions** chứa causal information:

$$
m = \text{Gumbel-Softmax}(\hat{w}(r), kN) \in \mathbb{R}^N
$$

- Gumbel-Softmax là kỹ thuật differentiable để sample từ categorical distribution
- $k$ là tỉ lệ dimensions được chọn (ví dụ: $k=0.6$ = 60%)
- Result: $m \in [0,1]^N$ với ~60% dimensions gần 1, ~40% gần 0


#### 4.3.3 Adversarial Classification

Hai classifiers $h_1, h_2$ được train adversarially:

$$
\mathcal{L}^{\sup}_{\text{cls}} = \ell(h_1(r^0 \odot m^0), y) + \ell(h_1(r^a \odot (1 - m^0)), y)
$$

$$
\mathcal{L}^{\inf}_{\text{cls}} = \ell(h_2(r^0 \odot m^1), y) + \ell(h_2(r^a \odot (1 - m^1)), y)
$$

Trong đó:

- $\odot$ là element-wise multiplication
- $h_1$ được train trên **masked dimensions** (superior dimensions)
- $h_2$ được train trên **complementary dimensions** (inferior dimensions)

**Training strategy:**

- **Minimize** $\mathcal{L}^{\sup}_{\text{cls}}$ - giảm error trên superior dimensions
- **Maximize** $\mathcal{L}^{\inf}_{\text{cls}}$ - tăng error trên inferior dimensions

Điều này buộc mask phải **select dimensions chứa maximum causal information**.

#### 4.3.4 Final Optimization

$$
\min_{\hat{g}, h_1, h_2} \mathcal{L}^{\sup}_{\text{cls}} + \mathcal{L}^{\inf}_{\text{cls}} + \mathcal{L}_{\text{Fac}} + \mathcal{L}_{\text{id}}
$$

***

## 5. Giải Thích Chi Tiết Quy Trình Implementation

### 5.1 Training Pipeline

1. **Input:** Batch of images từ multiple source domains
2. **Causal Intervention:** Fourier-based amplitude perturbation → augmented images
3. **Feature Extraction:** Pass original \& augmented images qua CNN encoder $g(\cdot)$ → representations
4. **Independence Enforcement:**
    - Minimize inter-dimensional correlations
    - Apply GAN to normalize to $\mathcal{N}(0,1)$
    - Apply causal decomposition loss
5. **Adversarial Masking:** Learn mask via Gumbel-Softmax, train dual classifiers
6. **Optimization:** Backprop qua tất cả losses

### 5.2 Hyperparameters Quan Trọng

- **$\lambda$:** Regularization coefficient trong GAN normalization loss (trong Eq. 8)
- **$\beta$:** Balance factor giữa GAN loss và normal distribution loss (Eq. 18)
- **$\kappa$:** Percentage of dimensions selected (60% cho Digits-DG, PACS)
- **$\tau$:** Temperature parameter cho Gumbel-Softmax (2 cho Digits-DG, 5 cho PACS)

***

## 6. Tại Sao Phương Pháp Này Hoạt Động Tốt Hơn CIRL?

| Khía Cạnh | CIRL | ICRL |
| :-- | :-- | :-- |
| **Independence Checking** | Correlation test (không đủ) | Normal + Uncorrelated → Independence |
| **Normalization** | Không explicit | GAN-based enforcement |
| **GAN Variants** | Không compare | Compare 3 variants, WGAN best |
| **Performance** | Baseline | +0.5-1.06% improvement |


***

## 7. Kết Quả Thử Nghiệm

### 7.1 Datasets

**Digits-DG:** MNIST, MNIST-M, SVHN, SYN
**PACS:** Art-Painting, Cartoon, Photo, Sketch

### 7.2 Key Findings

- **ICRL outperforms CIRL by 0.5-1.06%** trên PACS
- **WGAN outperforms Vanilla GAN by 4.22%** (ResNet-18)
- **ICRL achieves better independence throughout training** (visualized via correlation matrix norm)
- **Minimal hyperparameter sensitivity** for robust performance

***

8. Nhận Xét Chuyên Gia về Domain Generation

**Tại sao ICRL là advance quan trọng:**

1. **Strict Independence Enforcement:** Trước đây, DG methods chỉ test uncorrelated, bài báo này **first to strictly enforce independence** via normal distribution matching
2. **Causal vs Statistical:** Phân biệt rõ ràng giữa:
    - **Causal factors (S):** ảnh hưởng tới output, độc lập
    - **Non-causal factors (U):** domain-specific, loại bỏ qua intervention
3. **GAN as Probabilistic Tool:** Sử dụng GAN không chỉ để augmentation, mà để **probabilistic normalization** - creative approach
4. **Scalability to Complex Domains:** Fourier-based intervention + GAN normalization có thể scale tới high-dim data (ví dụ: PACS với 224×224 images)

***

Bài báo này là **solid contribution** tới Domain Generalization, với theoretical grounding và empirical validation. Đặc biệt, insight về **equivalence giữa uncorrelated + normal → independent** là key theoretical contribution.
