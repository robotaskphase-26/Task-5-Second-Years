# Task 5: Human Activity Recognition with TensorFlow & PCA

# 📄 Task Description

Using the **Human Activity Recognition (HAR) with Smartphones** dataset (`train.csv` and `test.csv`), build a **Jupyter Notebook**  using **TensorFlow (`tf.keras`)** to classify human physical activities from smartphone sensor data, followed by an output-level error audit.

Each row in the dataset represents a **2.56-second sliding window** of waist-mounted 3-axis accelerometer and gyroscope readings, summarized into **561 normalized features** (`[-1, 1]`), along with a `subject` ID (`1`–`30`) and an `Activity` label:

* `WALKING`

* `WALKING_UPSTAIRS`

* `WALKING_DOWNSTAIRS`

* `SITTING`

* `STANDING`

* `LAYING`

Refer to the dataset on Kaggle to learn more about the dataset.

## 🧠 Part 1: Neural Network & PCA Pipeline

### 📋 Requirements

1. **Data Preparation & Subject-Aware Splitting:**

   * Load `train.csv` and `test.csv`, encode the 6 `Activity` labels into integers, and exclude both `subject` and `Activity` from the model's input features(Explain why in a markdown cell).

   * Use `GroupShuffleSplit` on the `subject` column to create a **train/validation split** from `train.csv` with **zero overlapping subjects** (preventing user-level data leakage).

2. **Baseline Neural Network (All 561 Features):**

   * Build and train a multi-class neural network using `tf.keras.Sequential` (e.g., `Dense` + `Dropout` + `softmax` output layer).

   * Plot training vs. validation accuracy and loss curves, and record the **test accuracy** and **total parameter count**.

3. **Dimensionality Reduction with PCA:**

   * Apply **PCA (Principal Component Analysis)** to compress the 561 correlated sensor features while retaining **95% of the variance** (`n_components=0.95`).

   * Fit PCA **only on the training split**, then transform the validation and test splits(Explain why this is done).

   * Plot the **cumulative explained variance** curve and briefly justify the resulting number of principal components.

4. **PCA Model Training & Comparison:**

   * Train the same neural network architecture on the PCA-reduced features.

   * Present a **side-by-side comparison** of the Full Model vs. the PCA Model (number of features, parameter count, and test accuracy).

   * You don’t have to write the code for PCA for this task from scratch, use scikit-learn for this purpose.

5. **Evaluation:**

   * Generate a **classification report** (precision, recall, F1-score) and a **Confusion Matrix** heatmap on `test.csv`.

## 🔍 Part 2: Per-Subject Performance & High-Confidence Error Audit

### 🎯 Objective

Overall test accuracy can hide how unevenly a model performs across different users or when it fails with high confidence. Using the predictions (`y_pred`) and softmax probabilities (`y_pred_probs`) from your trained PCA model on `test.csv`, write Python code to audit the model's outputs.

### 📋 Requirements

1. **Per-Subject Accuracy Breakdown:**

   * Group the test predictions by the `subject` column (the 9 unseen test subjects) and compute the accuracy for each individual subject.

   * Plot a **bar chart** comparing accuracy across all test subjects, with a horizontal dashed line showing the overall test accuracy.

   * Identify the **best-performing** and **worst-performing** test subjects and check which activity caused the most errors for the worst-performing subject.

2. **High-Confidence Error Audit:**

   * Filter the test set for **high-confidence mistakes**—samples where the model predicted the wrong class (`y_pred != y_test`) with a softmax probability **greater than 0.90** (`confidence > 0.90`).

   * Print a summary table of the **top 5 most confident wrong predictions** showing: `Sample Index`, `Subject ID`, `True Activity`, `Predicted Activity`, and `Confidence`.

   * Briefly explain in a Markdown cell whether these confident mistakes cluster around specific activities (e.g., `SITTING` vs. `STANDING`) or specific users.

## 📦 Allowed Python Packages

* **`numpy`**

* **`pandas`**

* **`matplotlib`** & **`seaborn`**

* **`tensorflow`** (`tf.keras`) — building, compiling, training, and evaluating the neural network models

* **`scikit-learn`** (`sklearn`) — restricted to the following preprocessing, splitting, dimensionality reduction, and evaluation utilities, learn about these from the documentation:

  * `sklearn.preprocessing.LabelEncoder`

  * `sklearn.model_selection.GroupShuffleSplit`

  * `sklearn.decomposition.PCA`

  * `sklearn.metrics.classification_report`

  * `sklearn.metrics.confusion_matrix`

  * `sklearn.metrics.accuracy_score`

## 📂 Dataset

* [Human Activity Recognition with Smartphones (Kaggle)](https://www.kaggle.com/datasets/uciml/human-activity-recognition-with-smartphones) → download `train.csv` and `test.csv`

* Warning: Do not try pushing the datasets along with your notebook as the files are large. 

## 📚 References

* [Machine Learning Specialization – Neural Networks](https://learn.deeplearning.ai/specializations/machine-learning/lesson/uyfti/welcome!) (Do course 2, week 1 and week 2. You might need to create an account for this, it’s completely free and a great resource. Any other resource can be used if wanted with same topics)

* [TensorFlow Core: The Sequential Model Guide](https://www.tensorflow.org/guide/keras/sequential_model)

* [Scikit-Learn `GroupShuffleSplit` Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupShuffleSplit.html)

* [Scikit-Learn Classification Metrics Guide](https://scikit-learn.org/stable/modules/model_evaluation.html#classification-metrics)

* [NumPy Documentation](https://numpy.org/doc/)

* [Pandas Documentation](https://pandas.pydata.org/docs/)

* [Matplotlib Documentation](https://matplotlib.org/stable/users/index.html)

📌 **Deadline:** 5th January 2027
