# Flipkart Order Intelligence & Support Assistant

An end-to-end intelligent customer support and catalog operations system. This project integrates classical machine learning (return-risk prediction), deep transfer learning (product image classification), and an agentic AI system (LangGraph + Local RAG + Guardrails) into a unified, reproducible pipeline.

---

## Table of Contents
1. [Project Overview & Architecture](#project-overview--architecture)
2. [Repository Structure](#repository-structure)
3. [Environment Setup & Installation](#environment-setup--installation)
4. [Part 1: Return-Risk Scoring Pipeline](#part-1-return-risk-scoring-pipeline)
5. [Part 2: Product Image Categoriser (Transfer Learning)](#part-2-product-image-categoriser-transfer-learning)
6. [Part 3: LangGraph Support Agent & Policy RAG](#part-3-langgraph-support-agent--policy-rag)
7. [Agent Execution & Transcript Example](#agent-execution--transcript-example)
8. [Reproducibility & Execution Commands](#reproducibility--execution-commands)
9. [Git Workflow Verification](#git-workflow-verification)

---

## Project Overview & Architecture

Support and catalog teams at e-commerce scale require connected intelligence rather than isolated tools. This system provides:
- **Order Return-Risk Intelligence:** Proactively assesses the statistical likelihood of an incoming order being returned before fulfillment.
- **Visual Catalog Categorisation:** Re-checks item categories from listing images using deep transfer learning to prevent catalog misclassification.
- **Intelligent Support Agent:** A LangGraph agent running offline deterministic inference (`MOCK_LLM`) that dynamically routes queries between a policy RAG knowledge base and the trained machine learning tools.

```text
                    ┌─────────────────────────┐
                    │      Support Query      │
                    └────────────┬────────────┘
                                 │
                     ┌───────────▼───────────┐
                     │   Intent Node (4S)    │
                     └───────────┬───────────┘
                                 │ (Conditional Edge)
         ┌───────────────────────┼───────────────────────┐
         │ (Policy)              │ (Return Risk)         │ (Catalog Image)
┌────────▼────────┐    ┌─────────▼────────┐    ┌─────────▼────────┐
│  RAG Retrieval  │    │ check_return_risk│    │ classify_product │
│  (FAISS Local)  │    │  (Random Forest) │    │  _image (ResNet) │
└────────┬────────┘    └─────────┬────────┘    └─────────┬────────┘
         │                       │                       │
         └───────────────────────┼───────────────────────┘
                                 │
                     ┌───────────▼───────────┐
                     │ Response Gen / Guard  │
                     │  (MOCK_LLM Template)  │
                     └───────────────────────┘
---

## Repository Structure

flipkart-order-intelligence/
├── data/
│   ├── sample_images/              # Committed Fashion-MNIST test PNG samples
│   │   ├── 00_trouser.png
│   │   ├── 01_pullover.png
│   │   ├── 02_coat.png
│   │   ├── 03_sandal.png
│   │   ├── 04_shirt.png
│   │   └── 05_ankleboot.png
│   └── orders_dataset.csv          # Deterministically generated dataset (6,000 rows)
├── evaluation/
│   ├── confusion_matrix.csv        # Part 2 test-set confusion matrix
│   ├── part1_report.json           # Part 1 evaluation metrics & subgroup analysis
│   ├── part2_report.json           # Part 2 test metrics & confusion analysis
│   └── retrieval_eval.json         # Part 3 RAG precision@3 and recall@3 metrics
├── fmnist_data/                    # Automatically downloaded raw dataset files
│   └── FashionMNIST/raw/
├── knowledge_base/
│   └── docs.py                     # 12 Flipkart policy documents with sentence chunks
├── models/
│   ├── product_classifier.pt       # Trained PyTorch ResNet-18 classifier weights
│   ├── return_risk_model.pkl       # Fitted scikit-learn Pipeline (Preprocessing + RF)
│   └── risk_threshold.json         # Calibrated t*_rf threshold configuration
├── part1/
│   ├── generate_orders.py          # Seeded deterministic dataset generator (RNG seed=42)
│   └── train_evaluate.py           # Preprocessing, baselines, sweeps, and model training
├── part2/
│   ├── infer.py                    # Standalone image inference script
│   └── train_evaluate.py           # Backbone freezing, feature extraction & evaluation
├── part3/
│   ├── agent.py                    # LangGraph multi-node graph with conditional routing
│   ├── guardrails.py               # Prompt injection filter & groundedness verification
│   ├── mock_llm.py                 # Deterministic offline response generator
│   ├── rag.py                      # Vector search (FAISS + all-MiniLM-L6-v2) & P/R@3 eval
│   ├── run_transcripts.py          # Script executing all 8 required test conversations
│   └── tools.py                    # Callable wrappers for Part 1 and Part 2 artifacts
├── transcripts/                    # All 8 recorded test session transcripts
│   ├── 01_policy_question_apparel.txt
│   ├── 02_policy_question_cod_refund.txt
│   ├── 03_return_risk_question.txt
│   ├── 04_image_classification_question.txt
│   ├── 05_multiturn_state_carried.txt
│   ├── 06_fresh_conversation_state_absent.txt
│   ├── 07_prompt_injection_blocked.txt
│   └── 08_ungrounded_query_refusal.txt
├── .gitignore                      # Git ignore file
├── README.md                       # Master system documentation
└── requirements.txt                # Pinned dependencies (CPU & offline friendly)

---

## Environment Setup & Installation

The project runs completely offline and uses local CPU-compatible libraries.

1. Clone repository
git clone <YOUR_PUBLIC_REPO_URL>
cd flipkart-order-intelligence

2. Create and activate a virtual environment
python -m venv venv

Windows:
.\venv\Scripts\activate

Linux/macOS:
source venv/bin/activate

3. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

---

## Part 1: Return-Risk Scoring Pipeline

### 1. Dataset Generation & Missingness Analysis
- **Seeded Generator:** `part1/generate_orders.py` generates exactly **6,000 rows and 13 columns** with seed `42`.
- **Overall Return Rate:** **22.75%** (meets the 18%–27% requirement).
- **Missing Data Pattern:** The `rating_given` missing rate varies significantly by payment method (**COD: 22.83%** vs **Prepaid_Card: 6.31%**, **Prepaid_UPI: 5.66%**, **Wallet: 6.40%**).
- **MAR Justification:** This missingness is **MAR (Missing At Random)** because whether a rating is missing depends strictly on another *observed* covariate (`payment_method`). It is not **MCAR** (as missingness is non-uniform across payments) and not **MNAR** (as the probability of missingness is not caused by the unobserved rating score itself).

### 2. Preprocessing & Leakage Prevention
Using a `ColumnTransformer` combined into a scikit-learn `Pipeline`:
- **Numeric Features:** Imputed using training-set medians and scaled via `StandardScaler`.
- **Categorical Features:** Imputed using training-set mode and one-hot encoded (`OneHotEncoder(handle_unknown="ignore")`).
- **Leakage Prevention:** Pipelines are fit **strictly** on the training split (stratified 80/20 split) and only transformed on the test split.

### 3. Baseline & Model Progression
- **Baseline DummyClassifier:**
  - Accuracy: `77.25%`, F1 (Class 1): `0.0`, Recall: `0.0`.
  - **High-Accuracy Trap:** Predicting the majority class achieves ~77% accuracy while completely failing to flag a single returned order (0% recall), making accuracy a misleading metric for imbalanced fraud/return risk.
- **Balanced Logistic Regression:**
  - Default Threshold (0.50): ROC-AUC: `0.6253`, F1: `0.3921`, Precision: `0.2964`, Recall: `0.5788`.
  - Optimal F1 Threshold ($t^* = 0.44$): F1: `0.4091`, Precision: `0.2801`, Recall: `0.7582` (a recall gain of +17.94%).
- **Tuned Random Forest (GridSearchCV with 5-Fold StratifiedKFold):**
  - Best Parameters: `{'clf__max_depth': 6, 'clf__n_estimators': 200}`
  - Cross-Validation ROC-AUC: `0.6192`
  - Held-Out Test ROC-AUC: `0.6203` (CV and Test align within 0.0011, ruling out severe overfitting).

### 4. Feature Importance: Impurity vs. Permutation
| Feature | Impurity-based Importance | Permutation Importance (Test) |
|---|---|---|
| `payment_method_COD` | 0.1788 | 0.0956 |
| `price_inr` | 0.1323 | 0.0118 |
| `delivery_distance_km` | 0.0957 | 0.0003 |
| `customer_tenure_days` | 0.0900 | -0.0057 |
| `delivery_days` | 0.0884 | 0.0029 |

- **Insight:** Impurity-based importance is heavily biased toward continuous variables with high cardinality (like `delivery_distance_km`), splitting noise into spurious information gains. Under permutation importance on the test split, `delivery_distance_km` drops to `0.0003`, confirming it has negligible predictive signal.

### 5. Subgroup Analysis & Intervention
- **Weaker Subgroup:** The `Electronics` category exhibited lower recall (`0.4423`) compared to the overall model average (`0.5495`).
- **Concrete Intervention:** Implement a category-specific decision threshold lowered to $0.42$ specifically for `Electronics` orders. This trades a small amount of precision to materially increase recall on high-value electronic return risks without degrading other categories.

### 6. Calibrated Risk Buckets
The Random Forest's test probabilities maximize F1 at $t^*_{\text{rf}} = 0.50$. The tool anchors dynamic risk buckets:
- **LOW:** $\text{Probability} < 0.50$
- **MEDIUM:** $0.50 \le \text{Probability} < 0.65$
- **HIGH:** $\text{Probability} \ge 0.65$

---

## Part 2: Product Image Categoriser (Transfer Learning)

### 1. Training & Evaluation
- **Dataset:** Fashion-MNIST (canonical 70,000 images, 28x28 grayscale).
- **Split Sizes:** Training: 55,000 | Validation: 5,000 | Test: 10,000 (kept untouched until final scoring).
- **Preprocessing:** Grayscale replicated to 3 channels, resized to 224x224, normalized using ImageNet mean/std.
- **Backbone Architecture:** Pretrained `ResNet-18` with frozen convolutional base and custom classification head.
- **Optimization:** Cached feature extraction + Adam optimizer ($\text{lr}=10^{-3}$, batch size=64, 10 epochs).
- **Validation Accuracy:** **90.00%** (frozen feature extraction alone cleared the $\ge 80\%$ threshold, fine-tuning not required).
- **Final Test Accuracy:** **88.95%**.

### 2. Confusion Patterns
From the computed 10x10 confusion matrix (`evaluation/part2_report.json`):
1. **Shirt predicted as T-shirt/top (125 cases):** Both garments share torso coverage, sleeve structure, and neckline boundaries, which become difficult to differentiate when downsampled and converted from grayscale.
2. **Shirt predicted as Coat (87 cases):** Both feature long vertical button lines, collars, and similar outer silhouettes in low-resolution 28x28 images.

---

## Part 3: LangGraph Support Agent & Policy RAG

### 1. Policy Knowledge Base & Retrieval Evaluation
- **Knowledge Base:** 12 short policy documents chunked sentence-wise with document ID mappings preserved.
- **Embeddings & Vector Store:** Embedded locally with `sentence-transformers/all-MiniLM-L6-v2` and indexed using FAISS.
- **Document-Level Retrieval Evaluation (Top-3 Deduplicated):**
  - Query 1 (Apparel return window): $P@3 = 0.3333$, $R@3 = 1.0000$
  - Query 2 (COD refund timeline): $P@3 = 0.3333$, $R@3 = 1.0000$
  - Query 3 (Beauty return policy): $P@3 = 0.5000$, $R@3 = 1.0000$
  - Query 4 (Damaged item on delivery): $P@3 = 0.3333$, $R@3 = 1.0000$
  - Query 5 (Delivery SLA duration): $P@3 = 0.5000$, $R@3 = 1.0000$
  - **Average Metrics:** **Precision@3 = 0.4000** | **Recall@3 = 1.0000**

### 2. LangGraph Architecture & Tool Integration
- **Nodes:** `intent_node` $\rightarrow$ `rag_node` / `tool_node` $\rightarrow$ `response_node`.
- **Routing:** Evaluated via few-shot intent classification and conditional edges.
- **Real Tools:**
  - `check_return_risk`: Loads `models/return_risk_model.pkl` and `models/risk_threshold.json`.
  - `classify_product_image`: Loads `models/product_classifier.pt` and evaluates images from `data/sample_images/`.
- **System Prompt (4S Principles):**
  - **Specific:** Strict role ("Flipkart Support Assistant") and JSON output schema.
  - **Short:** Direct and concise constraint instructions.
  - **Surround:** Guardrails and input context cleanly bound.
  - **Single:** Dedicated single objective per graph execution.
- **Guardrails:**
  - **Input Guardrail:** Regex-based prompt injection detection (`"ignore previous instructions"`, `"pretend you are"`, etc.) that blocks adversarial inputs.
  - **Output Groundedness Guardrail:** Cosine similarity threshold ($0.35$). Rejects queries if retrieved context similarity is below the threshold, preventing hallucinations.

---

## Agent Execution & Transcript Example

Here is a full example transcript of the agent executing a return-risk evaluation (from `transcripts/03_return_risk_question.txt`):


=== TURN 1 ===
User: Check return risk for an apparel order paid via COD with 3 previous returns and high discount.
Parsed Intent: return_risk
Tool Result: {
  "predicted_probability": 0.6974,
  "t_star_rf": 0.5,
  "bucket": "HIGH",
  "bucket_cut_points": "LOW < 0.500, MEDIUM in [0.500, 0.650), HIGH >= 0.650",
  "explanation": "Risk bucket boundaries are anchored to the Random Forest model's own F1-maximizing threshold t*_rf = 0.500 on held-out test predictions."
}
Agent Response:
{
  "answer": "The predicted return risk for this order is 0.6974, placing it in the HIGH risk bucket (cut points: LOW < 0.500, MEDIUM in [0.500, 0.650), HIGH >= 0.650). Risk bucket boundaries are anchored to the Random Forest model's own F1-maximizing threshold t*_rf = 0.500 on held-out test predictions.",
  "source": "return_risk_tool",
  "confidence": 0.6974
}


---

## Reproducibility & Execution Commands

Run each phase directly from the root folder:

# Part 1: Generate dataset and run ML pipeline
python part1/generate_orders.py
python part1/train_evaluate.py

# Part 2: Train image classifier and evaluate
python part2/train_evaluate.py
python part2/infer.py data/sample_images/00_trouser.png

# Part 3: Run RAG evaluation and generate all 8 transcripts
python part3/rag.py
python part3/run_transcripts.py

---

## Git Workflow Verification

To verify the required branching and merge history:

git log --all --graph --oneline

Expected graph structure:

*   [main] merge: merge feature/agent-integration into main
|\  
| * [feature/agent-integration] docs: finalize evaluation reports and integration setup
| * feat(part3): add all 8 agent conversation transcripts
|/  
* feat: complete initial project implementation and artifacts