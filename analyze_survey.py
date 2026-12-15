import pandas as pd

df = pd.read_csv("data/survey_responses.csv")

print("Розмір таблиці:", df.shape)

print("\nПерші 5 записів:")
print(df.head())

print("\nТипи даних:")
print(df.dtypes)

print("\nПропущені значення:")
print(df.isnull().sum())

