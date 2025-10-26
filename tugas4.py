import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split

df = pd.read_csv("datamahasiswa.csv")

print("=== INFO DATA ===")
print(df.info())
print("\n=== 5 DATA TERATAS ===")
print(df.head())
print("\n=== JUMLAH MISSING VALUE ===")
print(df.isnull().sum())

df = df.drop_duplicates()
df = df.fillna(df.median(numeric_only=True))

print("\n=== STATISTIK DESKRIPTIF ===")
print(df.describe())

plt.figure(figsize=(6,4))
sns.boxplot(x=df['IPK'])
plt.title("Distribusi IPK")
plt.show()

plt.figure(figsize=(6,4))
sns.histplot(df['IPK'], bins=10, kde=True)
plt.title("Histogram IPK")
plt.show()

plt.figure(figsize=(6,4))
sns.scatterplot(x='IPK', y='Waktu_Belajar_Jam', data=df, hue='Lulus', palette='coolwarm')
plt.title("IPK vs Waktu Belajar (berdasarkan Kelulusan)")
plt.show()

plt.figure(figsize=(8,6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm")
plt.title("Heatmap Korelasi Antar Fitur")
plt.show()

df['Rasio_Absensi'] = df['Jumlah_Absensi'] / 14
df['IPK_x_Study'] = df['IPK'] * df['Waktu_Belajar_Jam']
df.to_csv("processed_kelulusan.csv", index=False)
print("\n✅ File 'processed_kelulusan.csv' berhasil disimpan dengan fitur baru!")

X = df.drop('Lulus', axis=1)
y = df['Lulus']

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.3, random_state=42)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42)

print("\n=== SHAPE DATA ===")
print("Train :", X_train.shape)
print("Val   :", X_val.shape)
print("Test  :", X_test.shape)

print("\n=== SELESAI ===")
