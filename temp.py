import pandas as pd

df = pd.read_csv("C:/Users/Hema/OneDrive/Desktop/office_employee_attendance_100000_rows.csv")

print(df)

import pandas as pd

df = pd.read_csv("C:/Users/Hema/OneDrive/Desktop/office_employee_attendance_100000_rows.csv")

print("Department:")
print(df["Department"].unique())

print("\nLocation:")
print(df["Location"].unique())

print("\nWiFi:")
print(df["WiFi_Connected"].unique())

print("\nLate:")
print(df["Late"].unique())