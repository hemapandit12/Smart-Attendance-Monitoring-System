# Importing Libraries

import pandas as pd
import matplotlib.pyplot as plt
import sklearn

# Loading Dataset and cleaning data

df = pd.read_csv("C:/Users/Hema/AppData/Local/Packages/5319275A.WhatsAppDesktop_cv1g1gvanyjgm/LocalState/sessions/C9A22F136838181D933D5CDFA8CE565C94429E9D/transfers/2026-29/office_employee_attendance_100000_rows.csv")

print(df)
print(df.info())
print(df.describe())
print(df.isnull().sum())

work = df['Working_Hours'].value_counts()
plt.figure(figsize=(8,5))
a = work.plot(kind='bar')
plt.title('working hours')
for i in a.containers:
    a.bar_label(i)
plt.show()


plt.figure(figsize=(8,5))
plt.boxplot(df["Working_Hours"])
plt.title("Outliers in Working Hours")
plt.show()

Q1 = df["Working_Hours"].quantile(0.25)
Q3 = df["Working_Hours"].quantile(0.75)

IQR = Q3 - Q1

lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

outliers = df[(df["Working_Hours"] < lower) | (df["Working_Hours"] > upper)]

print(outliers)
print("Number of outliers:", len(outliers))

# Data Preprocessing

from sklearn.preprocessing import LabelEncoder, StandardScaler

encoder = LabelEncoder()

categorical_cols = [
    "Department",
    "Location",
    "WiFi_Connected",
    "Late",
    "Attendance"
]

for col in categorical_cols:
    df[col] = encoder.fit_transform(df[col])

    print(f"\n{col} Encoding:")
    for i, label in enumerate(encoder.classes_):
        print(f"{label} -> {i}")

print(df.head())

df["Check_In"] = pd.to_datetime(df["Check_In"])
df["Check_Out"] = pd.to_datetime(df["Check_Out"])

df["Check_In_Minutes"] = (
    df["Check_In"].dt.hour * 60 +
    df["Check_In"].dt.minute
)

df["Check_Out_Minutes"] = (
    df["Check_Out"].dt.hour * 60 +
    df["Check_Out"].dt.minute
)

df.drop(["Check_In","Check_Out"], axis=1, inplace=True)

df.drop([
    "Employee_ID",
    "Employee_Name",
    "Device_ID",
    "Date"
], axis=1, inplace=True)

print(df)

print(df.columns.tolist())

print(df["Department"].unique())
print(df["Location"].unique())
print(df["WiFi_Connected"].unique())
print(df["Late"].unique())

X = df[[
    "Department",
    "Working_Hours",
    "Location",
    "WiFi_Connected",
    "Late"
]]

y = df["Attendance"]

# Model Training

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)

from sklearn.ensemble import RandomForestClassifier
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced"
)

model.fit(X_train, y_train)


y_pred = model.predict(X_test)

# Model Evaluation

from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)


print(classification_report(y_test, y_pred))

print(confusion_matrix(y_test, y_pred))


print(df["Attendance"].value_counts())



import joblib

joblib.dump(model, "attendance_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("Department:", df["Department"].unique())
print("Location:", df["Location"].unique())
print("WiFi_Connected:", df["WiFi_Connected"].unique())
print("Late:", df["Late"].unique())

print(df)