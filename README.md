# Breast Cancer Prediction using Machine Learning

## Project Overview
This project uses the Breast Cancer Wisconsin dataset from Scikit-learn to classify tumors as malignant or benign using a Support Vector Machine (SVM) model.

The project also performs:
- Data preprocessing
- Data visualization
- Correlation analysis
- Model training and testing
- Accuracy evaluation
- Confusion matrix generation

---

## Technologies Used
- Python
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn

---

## Dataset
The dataset is loaded directly from Scikit-learn:
```python
from sklearn.datasets import load_breast_cancer
```

---

## Features of the Project
- Displays dataset information and statistics
- Checks missing values
- Visualizes target class distribution
- Generates heatmaps and pairplots
- Trains an SVM classification model
- Evaluates model performance

---

## Installation

### Clone the Repository
```bash
git clone https://github.com/your-username/your-repository-name.git
cd your-repository-name
```

### Install Required Libraries
```bash
pip install -r requirements.txt
```

### Run the Project
```bash
python breastcancer.py
```

---

## Project Structure
```text
AI code/
│
├── breastcancer.py
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Output
The project generates:
- Accuracy score
- Classification report
- Confusion matrix
- Heatmaps
- Pairplots

---

## Future Improvements
- Add Flask or Streamlit web interface
- Deploy the model online
- Add user input prediction system
- Improve model comparison

---

## Author
Created for Machine Learning practice and educational purposes.
