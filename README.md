# Data and the Learning Process of Models

<div align="center">

[![License](https://img.shields.io/github/license/alfarabihe/A1_Data-and-the-Learning-Process-of-Models.svg?color=brightgreen)](https://github.com/alfarabihe/A1_Data-and-the-Learning-Process-of-Models/blob/master/LICENSE)
[![X](https://img.shields.io/badge/X-Share-black?logo=x)](https://twitter.com/intent/tweet?text=Data%20and%20the%20Learning%20Process%20of%20Models&url=https://github.com/alfarabihe/A1_Data-and-the-Learning-Process-of-Models/&hashtags=MachineLearning,DataScience,Python)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Share-0A66C2?logo=linkedin&logoColor=white)](https://www.linkedin.com/sharing/share-offsite/?url=https%3A%2F%2Fgithub.com%2Falfarabihe%2FA1_Data-and-the-Learning-Process-of-Models%2F)

</div>

## 📖 Deskripsi

Repositori ini merupakan **Bagian 01** dari seri pembelajaran *"ML, DL, & RL"*, yang berfokus pada fondasi konseptual bagaimana sebuah model *Machine Learning* belajar dari data.

Menggunakan **California Housing Dataset** (data sensus perumahan California tahun 1990) sebagai studi kasus, notebook ini membahas alur berpikir end-to-end mulai dari data mentah hingga memahami mengapa sebuah model bisa gagal generalisasi. Topik yang dicakup meliputi:

- **Data, *Feature*, & *Target*** — Struktur dasar data dalam *Supervised Learning*.
- ***Supervised Learning*** — Perbedaan masalah *Regression* vs. *Classification*.
- ***Linear Regression*** — Merepresentasikan hubungan `x → y` dengan garis lurus.
- ***Loss Function* & *Cost Function*** — Mengukur seberapa "salah" prediksi model (*Squared Error* & *Mean Squared Error*).
- ***Optimization* & *Gradient Descent*** — Bagaimana model mencari parameter terbaik secara iteratif, termasuk efek *learning rate*.
- ***Model Complexity* & *Polynomial Regression*** — Meningkatkan fleksibilitas model untuk menangkap hubungan non-linear.
- ***Overfitting*, *Underfitting*, & *Generalization*** — Trade-off klasik antara kompleksitas model dan performa pada data baru.

## 📂 Struktur Repositori

```
A1_Data-and-the-Learning-Process-of-Models/
│
├── 01_Data_&_Cara_Model_Belajar.ipynb   # Notebook utama berisi penjelasan, kode, dan eksperimen
├── output/                              # Hasil visualisasi (grafik) dari notebook
└── LICENSE                              # Lisensi proyek (MIT)
```

## 📊 Visualisasi & Hasil

Berikut adalah visualisasi utama yang dihasilkan dari notebook, beserta interpretasinya.

### 1. Linear Regression: Pendapatan vs. Harga Rumah

![Linear Regression: Pendapatan vs. Harga Rumah](output/Linear_Regression_(Pendapatan_vs._Harga_Rumah).png)

Garis merah adalah hasil *fit* `LinearRegression` satu *feature* (`MedInc` → `MedHouseVal`). Model menangkap tren umum (pendapatan naik, harga cenderung naik), namun sebaran data yang melebar dan *cap* nilai target di 5.0 menunjukkan keterbatasan model linear satu *feature* ini.

### 2. Permukaan Cost Function J(w, b)

![Permukaan Cost Function](output/Permukaan_Cost_Function.png)

Permukaan berbentuk mangkuk (*bowl-shaped*) ini membuktikan bahwa *cost function* MSE pada model linear bersifat *convex*, sehingga hanya memiliki satu titik minimum global. Titik bintang merah menandai (w\*, b\*) hasil *fit* `scikit-learn`, yang berada tepat di dasar mangkuk — mengonfirmasi solusi telah konvergen ke titik optimum.

### 3. Konvergensi Gradient Descent

![Konvergensi Gradient Descent](output/Konvergensi_Gradient_Descent.png)

Kurva *cost* `J(w, b)` menurun tajam di awal iterasi lalu melandai mendekati nilai minimum, persis seperti pergerakan menuruni sisi mangkuk pada visualisasi permukaan *cost function* sebelumnya.

### 4. Efek Learning Rate terhadap Konvergensi

![Efek Learning Rate terhadap Konvergensi](output/Efek_Learning_Rate_terhadap_Konvergensi.png)

Perbandingan tiga nilai *learning rate* (α): terlalu kecil membuat konvergensi sangat lambat, nilai wajar membuat model konvergen cepat dan stabil, sedangkan nilai terlalu besar justru membuat *cost* melonjak naik (divergen).

### 5. Data Sintesis dengan Hubungan Kuadratik

![Data Sintesis dengan Hubungan Kuadratik](output/Data_Sintesis_dengan_Hubungan_Kuadratik.png)

Data sintesis ini sengaja dibangun dengan hubungan kuadratik yang diketahui pasti, sebagai analogi luas rumah terhadap harga di mana kenaikan harga melambat pada luas yang besar — berguna untuk menunjukkan dampak *polynomial regression* secara jelas.

### 6. Linear (p=1) vs. Polynomial Regression (p=2, p=4)

![Linear vs Polynomial Regression](output/Linear_(p=1)_vs._Polynomial_Regression_(p=2,_p=4).png)

Garis derajat p=1 gagal mengikuti lengkungan data, p=2 sudah sesuai dengan bentuk asli data, sedangkan p=4 mulai menunjukkan sedikit kelokan berlebih yang mengikuti titik-titik individual — awal mula gejala *overfitting*.

### 7. Underfitting vs. Overfitting seiring Kompleksitas Model Naik

![Underfitting vs Overfitting seiring Kompleksitas Model Naik](output/Underfitting_vs._Overfitting_seiring_Kompleksitas_Model_Naik.png)

"Kurva U" klasik ini menunjukkan *test error* menurun lalu naik kembali seiring derajat polinomial bertambah: derajat rendah menyebabkan *underfitting*, derajat menengah (p≈7–9) memberikan performa paling seimbang, dan derajat tinggi menyebabkan *overfitting*.

### 8. Underfitting vs. Good Fit vs. Overfitting

![Underfitting vs Good Fit vs Overfitting](output/Underfitting_vs._Good_Fit_vs._Overfitting.png)

Perbandingan visual tiga kondisi model secara langsung: garis lurus yang terlalu kaku (*underfitting*), kurva yang mengikuti tren secara seimbang (*good fit*), dan kurva berkelok ekstrem yang menghafal *noise* data *training* (*overfitting*).

## ⚙️ Cara Menjalankan

Proyek ini menggunakan Python dengan *library* berikut:

- `numpy`
- `pandas`
- `matplotlib`
- `scikit-learn`

### Instalasi

```bash
pip install numpy pandas matplotlib scikit-learn
```

### Menjalankan Notebook

1. Clone repositori ini:
   ```bash
   git clone https://github.com/alfarabihe/A1_Data-and-the-Learning-Process-of-Models.git
   cd A1_Data-and-the-Learning-Process-of-Models
   ```
2. Buka notebook menggunakan Jupyter Notebook/JupyterLab:
   ```bash
   jupyter notebook "01_Data_&_Cara_Model_Belajar.ipynb"
   ```
3. Jalankan seluruh *cell* secara berurutan (*Run All*). Gambar hasil visualisasi akan otomatis tersimpan ke dalam folder `output/`.

## 📄 Lisensi

Proyek ini dirilis di bawah lisensi **MIT**. Silakan lihat file [LICENSE](LICENSE) untuk detail lebih lanjut.
