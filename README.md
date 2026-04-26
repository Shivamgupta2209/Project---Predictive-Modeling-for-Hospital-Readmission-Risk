# Project---Predictive-Modeling-for-Hospital-Readmission-Risk
Predictive Modeling for Hospital Readmission Risk Project using Machine Learning, Pandas, Numpy, Seaborn, Matplotlib, Scikit-Learn

Project Overview
This project addresses a critical challenge in healthcare: identifying patients at high risk of being readmitted to the hospital within 30 days of discharge. By leveraging Machine Learning (ML), we can help healthcare providers intervene early, improve patient outcomes, and reduce hospital costs.

The model achieves an 82% accuracy rate in predicting readmission, focusing on key patient metrics like medication history and previous hospital visits.

Key Features & Analysis
Data Cleaning: Handled missing values and standardized numerical features for better model performance.

Feature Engineering: Identified prior admission history and medication count as the most significant predictors of risk.

Model Comparison: Evaluated multiple algorithms, including Logistic Regression, Random Forest, and XGBoost.

Risk Evaluation: Utilized Confusion Matrices and ROC-AUC scores to prioritize reducing "False Negatives" (missing a high-risk patient).

How to Run the Project
1. Clone the repository:
git clone https://github.com/your-username/hospital-readmission-risk.git

2. Install dependencies:
pip install -r requirements.txt

3. Run the model:
python readmission_model.py

Results
Accuracy: 82%

Primary Drivers: The number of medications prescribed and the frequency of visits in the last year were the strongest indicators of readmission.

Strategic Impact: This model allows hospitals to flag "High Risk" patients at the point of discharge for follow-up calls or home-care visits.

Result Images
<img width="1820" height="878" alt="Screenshot 2026-04-26 142115" src="https://github.com/user-attachments/assets/45fc332c-a5d6-42c1-91da-61e2c3d44642" />

<img width="1617" height="891" alt="Screenshot 2026-04-26 142004" src="https://github.com/user-attachments/assets/d513280b-ea01-48a6-97b3-a1cc870fd5af" />

