import matplotlib.pyplot as plt
import os
from flask import Flask, render_template, request
import pandas as pd
import joblib
app = Flask(__name__)
df = pd.read_csv("C:/Users/Hema/OneDrive/Desktop/office_employee_attendance_100000_rows.csv")
print(df.head())
print(df.columns)
print(df["Attendance"].value_counts())

model = joblib.load("attendance_model.pkl")

scaler = joblib.load("scaler.pkl")
department_map = {
    "Admin": 0,
    "Finance": 1,
    "HR": 2,
    "IT": 3,
    "Marketing": 4,
    "Sales": 5
}

location_map = {
    "Office": 0,
    "WFH": 1
}

wifi_map = {
    "No": 0,
    "Yes": 1
}

late_map = {
    "No": 0,
    "Yes": 1
}


@app.route("/")
def home():

    total_employees = len(df)

    average_hours = round(df["Working_Hours"].mean(), 2)

    present = len(df[df["Attendance"] == "Present"])

    absent = len(df[df["Attendance"] == "Absent"])

    leave = len(df[df["Attendance"] == "Leave"])

    # Create attendance chart
    plt.figure(figsize=(6,4))

    labels = ["Present", "Absent", "Leave"]
    values = [present, absent, leave]

    plt.bar(labels, values)

    plt.title("Attendance Overview")
    plt.ylabel("Employees")

    # Save chart
    chart_path = os.path.join("static", "attendance_chart.png")
    plt.savefig(chart_path)
    plt.close()

    return render_template(
        "index.html",
        total=total_employees,
        avg=average_hours,
        present=present,
        absent=absent,
        leave=leave,
        accuracy=95
    )

@app.route("/predict", methods=["POST"])
def predict():

    department = department_map[request.form["Department"]]
    working_hours = float(request.form["Working_Hours"])
    location = location_map[request.form["Location"]]
    wifi = wifi_map[request.form["WiFi_Connected"]]
    late = late_map[request.form["Late"]]

    data = [[
        department,
        working_hours,
        location,
        wifi,
        late
    ]]

    data = scaler.transform(data)

    prediction = model.predict(data)[0]

    attendance = {
        0: "Absent",
        1: "Leave",
        2: "Present"
    }

    return render_template(
        "result.html",
        prediction=attendance[prediction]
    )

if __name__ == "__main__":
    app.run(debug=True)