# SmartSwipe - Trial Logs

**30May 12pm** :

MobileNetV2 tested, 3 models - pretrained weights(imagenet), workflow 1 and 2, and from scratch

Dataset - cats n dogs classification

model 1 - pretrained + new model = base(non-trainable)+outputLayer

takes good amt of time but works extremely well on both train and validation datasets. (on very low amount of data) (10% of total DS for train and 2% for validation)

can do data augmentation in each epoch

10 epochs roughly 7-8 minutes

model 2 - MObileNetV2 initialised with random weights - same dataset size

severe overfitting, validation accuracy ~50% (random guessing model)

**model 3 -** Pretrained base model - feature extraction then training the new model on those embeddings…

**CANT DO DATA AUGMENTATION - IN THIS METHOD (REFER TO “text review”)

Extremely fast - miliseconds for each epoch

similar accuracy because dataset is really simple and small

I YET DONT UNDERSTAND WHAT DATA TO SAVE WILL NEED TO LOOK INTO THAT - (is it embeddings, or model weights of the new model, what exactly…)

---

---

30 May 3pm onwards

Moving on to active learning - will try to train pretrained model on unlabelled mnist dataset - will manually label the images

---

---

2nd June, 9 PM

Implementing a simple active learner on MNIST.
Custom VGG11 model (not pretrained) using pytorch, 
For reference taking modAL’s source code

1. **COLD START PROBLEM** → if our model has NO labelled data in the beginning, the uncertainity sampling will be noisy, and just wont work. because it has no baseline at all… 
**SOLUTION : first 20 images ka batch randomly selected - then uncertainty sampling starts…**

1. **Model-Updating Strategy Dilemma**

The computational cost scales directly with the size of the labeled pool. Two strategies are under consideration for updating the model after each labeling iteration:

**Option A: Retraining from Scratch (Cold Start)**

- *Mechanism: after every batch of labelling queries, retrain the model from scratch on the Now labelled dataset.*
- *Pros:* Highly robust; optimal decision boundaries; yields robust feature maps that survive deep CNN compression (pruning/quantization); avoids early local minima.
- *Cons:* High computational overhead; creates significant UI latency as the labeled pool grows large.
- **Option B: Fine-Tuning (Warm Start)**
    - *Mechanism:* Retain current weights and train for a few epochs strictly on the newest batch (or a small mixed blend).
    - *Pros:* Extremely fast; minimal UI latency; highly responsive user experience.
    - *Cons:* High risk of **Catastrophic Forgetting** (overfitting to the newest batch while losing accuracy on older data); requires strict management via low learning rates.

### 2. Loop Termination Triggers (Stopping Criteria)

The active learning query loop will terminate based on one of the following criteria:

- **Budget Limit (Human-Driven)**
    - Hard cap on total allowed annotations (e.g., stopping exactly at 100 labeled images).
- **Uncertainty Threshold (Model-Driven)**
    - Loop terminates when the maximum entropy/uncertainty score of the remaining unlabeled pool drops below a specific confidence threshold.
- **Performance Plateau (Accuracy-Driven)**
    - Evaluated against a pristine `test_dataset`.
    - Loop terminates when target accuracy is met or when accuracy stagnates for 3 consecutive iterations.

Try 1 : 
option B - Fine tuning while training
stopping criterion - budget limit + uncertainty threshold (entropy threshold)

![image.png](SmartSwipe%20-%20Trial%20Logs/image.png)

```
Fine-tuned on 200 images. Final Loss: 0.1868
Active Learning Complete. Total labeled images: 200
**
Accuracy of the model on the 10000 test images: 79.74%
```

---

## Hybrid Training & Training Limits

### 1. Loop Training Management: Fixed Epochs vs. Early Stopping

To regulate training length during active learning iterations:

- **Selected Strategy:** **Fixed Epochs** (e.g., set constant epochs per loop iteration).
- **Rationale:** Prioritizes development speed and minimizes notebook code complexity.
- **Trade-off Note:** Accepts minor risks of early overfitting (small pool sizes) or late underfitting (large pool sizes), to be optimized later via automated early stopping if required.

### 2. Final Optimization: Post-Loop Clean-Slate Retraining

A final, exhaustive training session will execute immediately after the active learning loop terminates.

- **Mechanism:** Fully reset model weights (wipe parameters) and train from scratch for 50–100 epochs using the final, fully accumulated labeled dataset.
- **Rationale:** Removes residual gradient bias or local minima traps introduced during rapid fine-tuning loops. Maximizes global decision boundary optimization.

### 3. Compute Metrics & Benchmarks

- **Hardware Target:** Google Colab T4 GPU (using custom MiniVGG).
- **Dataset Scale:** ~1,000 max-budget curated images (~30 batches per epoch at `batch_size=32`).
- **Expected Performance:** Final 50-epoch retraining run is benchmarked to complete in **< 15 seconds**.
- **Operational Bottleneck:** Human data annotation and UI interaction latency, not GPU computation time.

---

---

---

## **ACTIVE LEARNING LOOP VERSION 2**

fine tuning for all batches (of 5 images each) but also training from scratch every time the pool of labeled photos (N) satisfies the condition ⇒ (N%50==0)

Result - every time model is training from scratch its severly overfitting, when fine tuned regularly loss goes up again…

> METRICS:
Retrained from scratch on 150 images. Final Loss: 0.0013
Accuracy of the model on the 10000 test images: 73.14%
> 

---

possible issue:

**Overfitting**
*fix : data augmentation - dropout - weight decay*

Finetuning - Learning rate → OLD: (0.001) → NEW: (0.0001)

---

***STEPS FORWARD***

- **Phase 1: Pure Configuration Tuning (No code changes to data/model)**
    - Lower the fine-tuning learning rate.
    - Adjust the number of epochs for both fine-tuning and retraining from scratch to find the sweet spot where training loss doesn't immediately drop to zero.
- **Phase 2: Data Regularization**
    - Introduce true Data Augmentation into the training pipeline to stop the model from memorizing the tiny pool.
- **Phase 3: Structural Regularization**
    - Modify the `MiniVGG` class itself to introduce Dropout layers to force generalized learning.

---

## **ACTIVE LEARNING LOOP VERSION 3**

finetuning LR ⇒ 0.0001
retraining from scratch - epochs ⇒ ~~15~~  **10**
finetuning epochs ⇒ ~~2~~ **1**

---

---

### Feature: Active Learning Evaluation Tracker (Step 4a)

**Purpose:** Track Learning Curve & Overfitting Signs

**Metrics_Tracked:**

- Test Accuracy vs. Pool Size (Learning Speed)
- Cross-Entropy Loss vs. Pool Size (Overfitting Alarm)
- Average Entropy (Unlabeled Pool Confidence)

**Functions_Added:**

- `evaluate_model_metrics` (Dual validation engine)
- `plot_al_metrics` (Dual-axis history visualizer)

**State_Storage:**

`history = \{'pool_size': \[\], 'accuracy': \[\], 'test_loss': \[\]\}`

---