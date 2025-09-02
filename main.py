import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Generate synthetic student data
np.random.seed(42)
n_students = 100

data = {
    'StudentID': range(1, n_students + 1),
    'Age': np.random.randint(18, 25, n_students),
    'Gender': np.random.choice(['Male', 'Female'], n_students),
    'HoursStudied': np.random.randint(5, 30, n_students),
    'PreviousGPA': np.random.uniform(2.0, 4.0, n_students),
    'AttendanceRate': np.random.uniform(0.7, 1.0, n_students),
    'OnlineActivity': np.random.randint(0, 10, n_students), # Number of online learning activities completed
    'ExtracurricularActivities': np.random.choice([0, 1], n_students, p=[0.3, 0.7]), # 0 = No, 1 = Yes
    'FinalGPA': np.random.uniform(2.5, 4.0, n_students),
    'DropoutRisk': np.random.choice([0, 1], n_students, p=[0.9, 0.1]) # 0 = Low Risk, 1 = High Risk
}

df = pd.DataFrame(data)

# Preprocessing
le = LabelEncoder()
df['Gender'] = le.fit_transform(df['Gender']) # Convert Gender to numerical (0 and 1)

# Feature Scaling
numerical_features = ['Age', 'HoursStudied', 'PreviousGPA', 'AttendanceRate', 'OnlineActivity']
scaler = StandardScaler()
df[numerical_features] = scaler.fit_transform(df[numerical_features])

# GPA Prediction Model
X_gpa = df[['Age', 'Gender', 'HoursStudied', 'PreviousGPA', 'AttendanceRate', 'OnlineActivity', 'ExtracurricularActivities']]
y_gpa = df['FinalGPA']

X_gpa_train, X_gpa_test, y_gpa_train, y_gpa_test = train_test_split(X_gpa, y_gpa, test_size=0.2, random_state=42)

gpa_model = LinearRegression()
gpa_model.fit(X_gpa_train, y_gpa_train)

y_gpa_pred = gpa_model.predict(X_gpa_test)

mse = mean_squared_error(y_gpa_test, y_gpa_pred)
r2 = r2_score(y_gpa_test, y_gpa_pred)

print("GPA Prediction Model:")
print(f"Mean Squared Error: {mse}")
print(f"R-squared: {r2}")

# Dropout Risk Prediction Model
X_dropout = df[['Age', 'Gender', 'HoursStudied', 'PreviousGPA', 'AttendanceRate', 'OnlineActivity', 'ExtracurricularActivities', 'FinalGPA']]
y_dropout = df['DropoutRisk']

X_dropout_train, X_dropout_test, y_dropout_train, y_dropout_test = train_test_split(X_dropout, y_dropout, test_size=0.2, random_state=42)

dropout_model = RandomForestClassifier(random_state=42)
dropout_model.fit(X_dropout_train, y_dropout_train)

y_dropout_pred = dropout_model.predict(X_dropout_test)

accuracy = accuracy_score(y_dropout_test, y_dropout_pred)
report = classification_report(y_dropout_test, y_dropout_pred)

print("\nDropout Risk Prediction Model:")
print(f"Accuracy: {accuracy}")
print(f"Classification Report:\n{report}")

# Visualization (Example: Predicted vs. Actual GPA)
plt.figure(figsize=(8, 6))
plt.scatter(y_gpa_test, y_gpa_pred)
plt.xlabel("Actual GPA")
plt.ylabel("Predicted GPA")
plt.title("Actual vs. Predicted GPA")
plt.plot([y_gpa_test.min(), y_gpa_test.max()], [y_gpa_test.min(), y_gpa_test.max()], 'k--', lw=2) # Add y=x line
plt.show()