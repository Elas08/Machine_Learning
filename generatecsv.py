import pandas as pd
import numpy as np

# Set seed biar hasil acak stabil
np.random.seed(123)

# Jumlah data
n = 120  # sedikit lebih banyak biar seimbang di split

# Data acak tapi realistis
ipk = np.round(np.random.normal(3.0, 0.35, n), 2)
ipk = np.clip(ipk, 2.0, 4.0)

sks = np.random.randint(100, 150, n)
jam_belajar = np.round(np.random.uniform(1.0, 5.0, n), 1)
kehadiran = np.random.randint(65, 100, n)

# Label kelulusan berdasar kondisi logis
# Semakin tinggi IPK, SKS, dan kehadiran → makin besar peluang lulus
prob_lulus = (
    0.4 * (ipk / 4.0) +
    0.3 * (kehadiran / 100) +
    0.3 * (jam_belajar / 5)
)
lulus = np.where(prob_lulus > np.median(prob_lulus), 1, 0)

# Buat DataFrame
df = pd.DataFrame({
    "IPK": ipk,
    "SKS": sks,
    "Jam_Belajar": jam_belajar,
    "Kehadiran": kehadiran,
    "Lulus": lulus
})

# Simpan ke file CSV baru
df.to_csv("processed_kelulusan2.csv", index=False)
print("✅ File 'processed_kelulusan2.csv' berhasil dibuat!")
print(df.head())
print(df['Lulus'].value_counts())
