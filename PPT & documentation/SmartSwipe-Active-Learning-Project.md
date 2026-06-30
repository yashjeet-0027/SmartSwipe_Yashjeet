# SmartSwipe: Active Learning for Photo Decluttering

**A 6-week project building an intelligent human-in-the-loop application — powered by Python, PyTorch, and Streamlit.**

**Mentors:** Yashjeet Singh, Kush Bhartiya, Vansh Bajaj, Yash Dabi

---

## Active Learning: Optimizing Data Annotation

* **Learn More with Less Data:** Active Learning is an iterative process where a machine learning model intelligently selects and queries a human oracle to label the most informative data points for its training.
* Instead of waiting for all data to be labeled randomly, the model actively participates in its own learning process.
* This approach significantly enhances model efficiency by reducing the amount of labeled data required, leading to faster development cycles and substantial cost savings in annotation efforts.

### The Active Learning Loop
This feedback loop ensures that human annotation effort is focused where it provides the most value, accelerating model performance improvements:
1. **Model Predicts**
2. **Uncertainty Sampling**
3. **Human Feedback**
4. **Retrain Model**

---

## The Problem — And the Smart Fix

* **The Pain Point:** Your phone holds 5,000 photos. Reviewing them one-by-one is agonizing — and nobody has the time.
* **💡 The Concept:** Instead of manually labeling thousands of images, you build an app where you only swipe on ~300 photos. A Tinder-style UI connects to an Active Learning backend that automatically handles the remaining 4,700 images based on your taste.

---

## The Technical Stack

* **Python**
* **PyTorch**
* **Streamlit**

---

## Project Roadmap

### Weeks 1 to 3
* **Week 1 — Foundations:** Set up your Python virtual environment. Build data manipulation skills with NumPy, Pandas, and Matplotlib.
* **Week 2 — Feature Extraction:** Learn tensor manipulation. Pass photos through MobileNet and map embedding clusters in 2D using t-SNE.
* **Week 3 — The Swipe Interface:** Design the frontend in Streamlit. Map keyboard shortcuts and persist swipe decisions into structured JSON files.

### Weeks 4 to 6
* **Week 4 — ML from Scratch:** Derive the Sigmoid function mathematically and implement full gradient descent explicitly using NumPy.
* **Week 5 — Active Learning Loop:** Wire the UI to your backend for a live feedback cycle: swipe → retrain → update uncertainty → refresh queue. Plot learning curves against a random baseline.
* **Week 6 — Final Polish:** Add a confidence threshold slider, bundle into a deployable script that generates a `delete_candidates` folder, and deliver your group presentation.

---

## What You'll Learn

**Prerequisites:** Only basic programming logic is required. No prior ML, statistics, calculus, or frontend experience needed!

### Core Outcomes

**Engineering Outcomes:**
* **Transfer Learning:** Build models on existing pre-trained knowledge.
* **Interactive ML Web Apps:** Design full-stack ML applications.
* **Real-Time State Management:** Manage dynamic app state efficiently.
* **Functional Data Pipelines:** Implement clean, reliable data streams.

**Theory Outcomes:**
* **Optimization From Scratch:** Develop core optimization algorithms.
* **Human-In-The-Loop Sampling:** Sample uncertainty with user feedback.

---

## Mentors Contact Information

| Name | ID | Phone | Email |
| :--- | :--- | :--- | :--- |
| Yashjeet Singh | 241208 | 99140 50027 | yashjeets24@iitk.ac.in |
| Kush Bhartiya | 240584 | 83900 68624 | kushsb24@iitk.ac.in |
| Vansh Bajaj | 241137 | 86380 09547 | vanshb24@iitk.ac.in |
| Yash Dabi | 241195 | 62624 86147 | yashdb24@iitk.ac.in |
