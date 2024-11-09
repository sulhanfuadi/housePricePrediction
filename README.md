# **Predictive Analytics: House Price**

Oleh: [Sulhan Fuadi](https://github.com/sulhanfuadi)

---

## **Domain Proyek**

Fluktuasi harga rumah dipengaruhi oleh berbagai faktor seperti lokasi, ukuran rumah, kondisi bangunan, serta faktor ekonomi makro. Penentuan harga rumah yang akurat sangat penting karena harga rumah tidak hanya mempengaruhi keputusan pembelian atau penjualan tetapi juga berdampak pada kondisi finansial individu dan keluarga, serta pada stabilitas ekonomi di sektor properti. Mengingat kompleksitas faktor-faktor yang mempengaruhi harga, pendekatan konvensional melalui agen real estate atau penaksir masih sering subjektif dan memakan waktu, sehingga menyebabkan adanya ketidakakuratan dan potensi ketidakadilan dalam penentuan harga.

### **Mengapa dan Bagaimana Masalah Ini Harus Diselesaikan**

Proses prediksi harga rumah yang cepat dan akurat sangat dibutuhkan karena beberapa alasan utama:

- **Efisiensi dan Akurasi Penentuan Harga**: Penilaian harga yang akurat dapat membantu berbagai pihak dalam membuat keputusan yang lebih baik dan berbasis data. Bagi penjual, harga yang tepat mengurangi risiko overpricing (harga terlalu tinggi) yang dapat memperlambat penjualan, maupun underpricing (harga terlalu rendah) yang merugikan penjual. Bagi pembeli, prediksi harga yang akurat memungkinkan mereka untuk memiliki ekspektasi yang realistis dan terhindar dari pembayaran harga yang tidak wajar.
- **Transparansi dan Objektivitas**: Dengan model prediksi berbasis machine learning, harga rumah dapat ditentukan secara lebih transparan dan objektif. Ini memberikan dasar penilaian yang lebih dapat dipercaya, khususnya dalam transaksi besar seperti pembelian atau investasi properti.
- **Mendukung Pengambilan Keputusan Investasi**: Bagi investor dan pengembang properti, memiliki prediksi harga yang andal merupakan dasar dalam menilai potensi keuntungan dari suatu properti dan merencanakan pengembangan di lokasi-lokasi yang strategis. Dengan model prediksi yang tepat, mereka dapat menilai secara akurat apakah properti yang dituju memiliki potensi kenaikan harga atau memberikan ROI yang baik.

### **Relevansi Riset dan Pendekatan**

Penelitian sebelumnya mendukung penggunaan model machine learning untuk prediksi harga rumah:

- **Alan Ihre et al.** dalam studi _Predicting House Prices with Machine Learning Methods_ menunjukkan bahwa model regresi seperti **K-Nearest Neighbor (KNN)** dan **Random Forest (RF)** efektif dalam menangkap pola data yang kompleks dalam harga rumah.
- **Xiaoyan Ouyang** dalam penelitiannya, _House Price Prediction Based on Machine Learning Models_, menemukan bahwa **Multiple Linear Regression** dan **Random Forest** dapat menghasilkan prediksi yang akurat, dengan Random Forest memiliki keunggulan dalam menangani hubungan non-linear.
- **Ling & Li** (2021) menyarankan pendekatan model **ensemble** berbasis **ElasticNet**, **LightGBM**, dan **Gradient Boosting Decision Tree (GBDT)**, yang menunjukkan performa baik dalam pengujian mereka.

Dengan mengikuti pendekatan berbasis machine learning dan riset terkait, proyek ini bertujuan untuk mengembangkan model prediksi harga rumah yang dapat mengurangi ketergantungan pada penilaian subjektif, meningkatkan akurasi prediksi, dan memberikan nilai tambah bagi berbagai pemangku kepentingan di sektor properti.

---

## **Business Understanding**

### **Problem Statements**

Proses penentuan harga rumah yang tepat merupakan tantangan yang besar bagi banyak pihak di industri real estate. Beberapa permasalahan utama terkait penentuan harga rumah adalah:

1. **Bagaimana model machine learning dapat membantu memprediksi harga rumah berdasarkan karakteristik fisik dan lokasinya?**
2. **Seberapa akurat model dapat memprediksi harga jual rumah, dan fitur apa saja yang paling berpengaruh terhadap prediksi harga?**
3. **Apakah algoritma machine learning yang lebih kompleks, seperti ensemble methods, dapat memberikan prediksi harga yang lebih akurat dibandingkan model baseline?**

### **Goals**

Proyek ini bertujuan untuk mengembangkan model machine learning yang dapat memprediksi harga rumah secara akurat. Secara spesifik, tujuan proyek ini adalah:

1. **Menghasilkan Prediksi Harga yang Akurat**: Membangun model machine learning yang mampu menghasilkan prediksi harga rumah yang mendekati nilai pasar sebenarnya, sehingga pengguna dapat mengambil keputusan yang lebih baik.
2. **Mengidentifikasi Fitur yang Paling Mempengaruhi Harga Rumah**: Mengungkap faktor-faktor utama yang memengaruhi harga rumah, memberikan insight bagi pemangku kepentingan dalam memahami apa saja yang menentukan nilai suatu properti.
3. **Membandingkan Kinerja Model**: Menguji dan membandingkan kinerja beberapa algoritma untuk mengetahui model mana yang paling optimal dalam memprediksi harga rumah.

### **Solution Statement**

Untuk mencapai tujuan di atas, proyek ini akan menggunakan dua atau lebih model machine learning sebagai solusi prediktif. Berikut adalah solution statements yang diajukan:

1. **Menggunakan Model K-Nearest Neighbor (KNN)**: KNN akan digunakan sebagai model baseline yang sederhana untuk membandingkan hasil prediksi dengan algoritma yang lebih kompleks. KNN bekerja dengan melihat data yang mirip (neighbor) dalam fitur karakteristik rumah, dan memberikan estimasi harga berdasarkan harga-harga terdekat.

2. **Menggunakan Algoritma Ensemble - Random Forest (RF)**: RF adalah algoritma ensemble yang terdiri dari beberapa pohon keputusan yang dilatih secara acak. Model ini diharapkan dapat menangkap pola-pola yang lebih kompleks dan menangani data dengan berbagai tipe, sehingga mampu memberikan prediksi yang lebih akurat dibandingkan KNN.

3. **Menerapkan AdaBoost sebagai Metode Boosting**: Algoritma AdaBoost memperkuat model dengan memberikan bobot lebih besar pada kesalahan prediksi sebelumnya. Ini akan membantu model untuk lebih fokus pada prediksi yang sulit, sehingga meningkatkan akurasi hasil prediksi secara keseluruhan.

Setiap model akan dievaluasi menggunakan **Root Mean Squared Error (RMSE)** sebagai metrik evaluasi utama. Penggunaan RMSE memungkinkan pengukuran yang terukur dan konsisten dalam menilai kualitas prediksi model. Model dengan RMSE terendah akan dipilih sebagai solusi utama untuk masalah prediksi harga rumah ini, dengan mempertimbangkan bahwa nilai yang lebih rendah menunjukkan akurasi yang lebih tinggi.

---

## **Data Understanding**

### **Sumber Data**

Dataset yang digunakan dalam proyek ini adalah **[House Prices - Advanced Regression Techniques Dataset](https://www.kaggle.com/c/house-prices-advanced-regression-techniques/)** dari Kaggle. Dataset ini berisi data properti residensial di Ames, Iowa, yang meliputi karakteristik rumah, tipe bangunan, dan fasilitas yang tersedia, yang dapat memengaruhi harga jual rumah.

**Informasi Datasets**

| Jenis      | Keterangan                                                                      |
| ---------- | ------------------------------------------------------------------------------- |
| Title      | House Prices Dataset                                                            |
| Source     | [Kaggle](https://www.kaggle.com/c/house-prices-advanced-regression-techniques/) |
| License    | MIT                                                                             |
| Visibility | Public                                                                          |
| Tags       | Regression, Tabular, Root Mean Squared Logarithmic Error                        |

- **Jumlah Data**: Dataset ini terdiri dari 1.460 data atau baris untuk pelatihan (train) dengan 81 kolom fitur, termasuk kolom target, yaitu `SalePrice`.
- **Kondisi Data**: Dataset mencakup tipe data numerik (contoh: `LotArea`, `GrLivArea`) dan kategori (contoh: `MSZoning`, `Street`), serta beberapa fitur yang memiliki missing values.

### **Tujuan Data Understanding**

Proses Data Understanding bertujuan untuk memahami kondisi data, pola yang ada, dan menentukan langkah-langkah preprocessing yang diperlukan sebelum pengembangan model. Hal ini juga membantu dalam menentukan fitur-fitur yang relevan bagi pemangku kepentingan untuk memahami faktor-faktor penentu harga rumah.

### **Deskripsi Fitur pada Dataset**

Berikut adalah beberapa fitur utama pada dataset serta deskripsinya:

| Feature        | Description                                                                                                                                            | Type        |
| -------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ | ----------- |
| `SalePrice`    | Harga jual rumah dalam dollar                                                                                                                          | Numerical   |
| `MSSubClass`   | Kelas tipe bangunan, direpresentasikan dalam angka                                                                                                     | Categorical |
| `MSZoning`     | Klasifikasi zonasi properti, seperti RL (low density residential)                                                                                      | Categorical |
| `LotFrontage`  | Panjang linear dari jalan yang terhubung ke properti                                                                                                   | Numerical   |
| `LotArea`      | Luas lahan dalam kaki persegi                                                                                                                          | Numerical   |
| `Street`       | Jenis akses jalan ke properti, contoh: Paved                                                                                                           | Categorical |
| `OverallQual`  | Penilaian kualitas keseluruhan bangunan                                                                                                                | Numerical   |
| `YearBuilt`    | Tahun konstruksi asli rumah                                                                                                                            | Numerical   |
| `GrLivArea`    | Area tinggal di atas tanah dalam kaki persegi                                                                                                          | Numerical   |
| `GarageCars`   | Jumlah kapasitas mobil di garasi                                                                                                                       | Numerical   |
| `GarageArea`   | Area garasi dalam kaki persegi                                                                                                                         | Numerical   |
| `Neighborhood` | Lokasi fisik rumah di Ames                                                                                                                             | Categorical |
| `KitchenQual`  | Kualitas dapur, contoh: Ex (Excellent)                                                                                                                 | Categorical |
| ...            | **Lihat selengkapnya: [House Prices - Advanced Regression Techniques Dataset](https://www.kaggle.com/c/house-prices-advanced-regression-techniques/)** | ...         |

Dataset mencakup total 79 fitur yang terdiri dari kombinasi fitur fisik rumah, lokasi, kualitas, serta data penjualan. Deskripsi lengkap setiap fitur tersedia di bagian lampiran.

### **Exploratory Data Analysis (EDA)**

### **Exploratory Data Analysis (EDA)**

Tahapan Exploratory Data Analysis (EDA) dilakukan untuk mendapatkan wawasan mendalam mengenai kondisi data, distribusi variabel, pola-pola yang ada, serta masalah potensial yang harus diatasi sebelum pemodelan. EDA pada proyek ini mencakup:

1. **Deskripsi Variabel**
2. **Identifikasi Missing Values, Outliers, dan Fitur yang Tidak Diperlukan**
3. **Univariate Analysis**
4. **Multivariate Analysis**

Setiap tahapan dijelaskan lebih lanjut di bawah ini.

---

#### **Exploratory Data Analysis - Deskripsi Variabel**

Langkah pertama dalam EDA adalah melakukan deskripsi variabel untuk memahami jenis data, distribusi dasar, dan nilai statistiknya. Ini mencakup penggunaan fungsi seperti `info()` dan `describe()` untuk mendapatkan informasi tentang tipe data, jumlah sampel, nilai minimum dan maksimum, mean, standar deviasi, serta quartile pada setiap kolom. Hal ini membantu untuk:

- Mengidentifikasi variabel numerik dan kategori
- Mendapatkan statistik dasar untuk setiap variabel
- Mengenali kemungkinan outliers berdasarkan rentang nilai

Dengan menggunakan fungsi `info()` pada dataset ini, diketahui bahwa:

- Terdapat 43 kolom dengan tipe data `object`, yang merupakan **categorical features** (fitur non-numerik).
- Terdapat 3 kolom bertipe `float64`, yang menunjukkan **fitur numerik** hasil pengukuran fisik.
- Terdapat 35 kolom bertipe `int64`, yang juga merupakan fitur numerik, salah satunya adalah target fitur yaitu **harga jual rumah**.

Selanjutnya, berikut ini adalah tampilan hasil dari fungsi `describe()`:

| Id   | MSSubClass | MSZoning | LotFrontage | LotArea | Street | Alley | LotShape | LandContour | Utilities | ... | PoolArea | PoolQC | Fence | MiscFeature | MiscVal | MoSold | YrSold | SaleType | SaleCondition | SalePrice |
| ---- | ---------- | -------- | ----------- | ------- | ------ | ----- | -------- | ----------- | --------- | --- | -------- | ------ | ----- | ----------- | ------- | ------ | ------ | -------- | ------------- | --------- |
| 0    | 1          | 60       | RL          | 65.0    | 8450   | Pave  | NaN      | Reg         | Lvl       | ... | 0        | NaN    | NaN   | NaN         | 0       | 2      | 2008   | WD       | Normal        | 208500    |
| 1    | 2          | 20       | RL          | 80.0    | 9600   | Pave  | NaN      | Reg         | Lvl       | ... | 0        | NaN    | NaN   | NaN         | 0       | 5      | 2007   | WD       | Normal        | 181500    |
| 2    | 3          | 60       | RL          | 68.0    | 11250  | Pave  | NaN      | IR1         | Lvl       | ... | 0        | NaN    | NaN   | NaN         | 0       | 9      | 2008   | WD       | Normal        | 223500    |
| 3    | 4          | 70       | RL          | 60.0    | 9550   | Pave  | NaN      | IR1         | Lvl       | ... | 0        | NaN    | NaN   | NaN         | 0       | 2      | 2006   | WD       | Abnorml       | 140000    |
| 4    | 5          | 60       | RL          | 84.0    | 14260  | Pave  | NaN      | IR1         | Lvl       | ... | 0        | NaN    | NaN   | NaN         | 0       | 12     | 2008   | WD       | Normal        | 250000    |
| ...  | ...        | ...      | ...         | ...     | ...    | ...   | ...      | ...         | ...       | ... | ...      | ...    | ...   | ...         | ...     | ...    | ...    | ...      | ...           | ...       |
| 1455 | 1456       | 60       | RL          | 62.0    | 7917   | Pave  | NaN      | Reg         | Lvl       | ... | 0        | NaN    | NaN   | NaN         | 0       | 8      | 2007   | WD       | Normal        | 175000    |
| 1456 | 1457       | 20       | RL          | 85.0    | 13175  | Pave  | NaN      | Reg         | Lvl       | ... | 0        | NaN    | MnPrv | NaN         | 0       | 2      | 2010   | WD       | Normal        | 210000    |
| 1457 | 1458       | 70       | RL          | 66.0    | 9042   | Pave  | NaN      | Reg         | Lvl       | ... | 0        | NaN    | GdPrv | Shed        | 2500    | 5      | 2010   | WD       | Normal        | 266500    |
| 1458 | 1459       | 20       | RL          | 68.0    | 9717   | Pave  | NaN      | Reg         | Lvl       | ... | 0        | NaN    | NaN   | NaN         | 0       | 4      | 2010   | WD       | Normal        | 142125    |
| 1459 | 1460       | 20       | RL          | 75.0    | 9937   | Pave  | NaN      | Reg         | Lvl       | ... | 0        | NaN    | NaN   | NaN         | 0       | 6      | 2008   | WD       | Normal        | 147500    |

**Catatan:** Tabel ini menampilkan sebagian kecil data dengan total 1460 baris dan 81 kolom.

---

#### **Exploratory Data Analysis - Identifikasi Missing Values, Outliers, dan Fitur yang Tidak Diperlukan**

Identifikasi missing values dan outliers adalah langkah penting untuk memastikan bahwa data yang digunakan memiliki kualitas yang baik, sehingga model yang dikembangkan dapat menghasilkan prediksi yang lebih akurat.

1. **Missing Values**: Dataset ini memiliki beberapa kolom dengan missing values. Untuk memeriksa keberadaan nilai Null dalam dataset, digunakan fungsi `check_nan()` yang menghitung jumlah Null pada tiap kolom. Fitur yang memiliki persentase missing values yang tinggi, seperti `PoolQC` dan `MiscFeature`, akan dihapus karena dianggap tidak memberikan informasi yang cukup relevan untuk model.

   **Informasi Keseluruhan terkait Null Value**

| Fitur        | Jumlah Null |
| ------------ | ----------- |
| LotFrontage  | 259         |
| Alley        | 1369        |
| MasVnrType   | 872         |
| MasVnrArea   | 8           |
| BsmtQual     | 37          |
| BsmtCond     | 37          |
| BsmtExposure | 38          |
| BsmtFinType1 | 37          |
| BsmtFinType2 | 38          |
| Electrical   | 1           |
| FireplaceQu  | 690         |
| GarageType   | 81          |
| GarageYrBlt  | 81          |
| GarageFinish | 81          |
| GarageQual   | 81          |
| GarageCond   | 81          |
| PoolQC       | 1453        |
| Fence        | 1179        |
| MiscFeature  | 1406        |

- **Insight**: Setelah identifikasi, ditemukan sekitar 19 fitur dengan missing values. Fitur-fitur dengan persentase missing values yang tinggi akan dihapus, sementara fitur dengan missing values rendah akan diimputasi menggunakan metode yang sesuai.

2. **Outliers**: Outliers pada fitur numerik dianalisis menggunakan metode Inter Quartile Range (IQR). Boxplot digunakan untuk memvisualisasikan fitur-fitur yang mungkin mengandung outliers, seperti `MSSubClass` dan `LotArea`. Hal ini membantu memastikan bahwa outliers tidak akan mempengaruhi kinerja model.

   ![Boxplot MSSubClass](images/boxplot_MSSubClass.png)  
   ![Boxplot LotArea](images/boxplot_lotarea.png)

   - **Insight**: Outliers terdeteksi pada `MSSubClass` dan `LotArea`. Outliers ini dihapus untuk memastikan bahwa nilai ekstrem tidak menyebabkan bias pada model.

3. **Menghapus Fitur yang Tidak Diperlukan**: Fitur yang tidak relevan, seperti `Id`, atau fitur konstan yang hanya memiliki satu nilai, dihapus karena tidak memberikan informasi tambahan yang signifikan untuk prediksi. Menghapus fitur yang tidak relevan membantu mengurangi kompleksitas model dan mempercepat proses pelatihan.

---

#### **Exploratory Data Analysis - Univariate Analysis**

Univariate Analysis dilakukan untuk memahami karakteristik distribusi dari setiap fitur secara individu. Analisis dilakukan pada fitur kategori dan fitur numerik secara terpisah.

1. **Numerical Features**: Distribusi fitur numerik divisualisasikan menggunakan histogram untuk melihat sebaran sampel dan karakteristik data, termasuk fitur target `SalePrice`.

   ![Histogram SalePrice](images/histogram_saleprice.png)

   - **Insight**: Histogram dari `SalePrice` menunjukkan bahwa sebagian besar rumah berada di kisaran harga $100,000 hingga $200,000, dan terdapat skewness pada sisi kanan distribusi. Distribusi yang mendekati normal ini menunjukkan bahwa sebagian besar harga rumah berkumpul di sekitar harga rata-rata, tetapi ada rumah dengan harga jual sangat tinggi.

2. **Categorical Features**: Untuk fitur kategori, bar plot dan data frame digunakan untuk menampilkan distribusi kategori pada fitur seperti `KitchenQual`, `MSZoning`, dan `Neighborhood`. Analisis ini membantu dalam memahami persentase kemunculan setiap kategori.

   ![Visualisasi KitchenQual](images/barplot_kitchenqual.png)

   - **Insight**: Gambar menunjukkan bahwa beberapa kategori dalam fitur, seperti `KitchenQual`, memiliki frekuensi yang berbeda. Informasi ini penting untuk memahami seberapa sering setiap kategori muncul dalam data, yang akan mempengaruhi analisis lebih lanjut.

---

#### **Exploratory Data Analysis - Multivariate Analysis**

Multivariate Analysis dilakukan untuk memahami hubungan antara dua atau lebih variabel. Analisis ini mengungkap interaksi antara fitur kategori dan numerik dengan fitur target `SalePrice`.

1. **Numerical Features**: Untuk fitur numerik, digunakan correlation matrix untuk menganalisis korelasi antar variabel, khususnya dengan `SalePrice`. Korelasi yang tinggi, seperti yang terlihat pada fitur `OverallQual`, `GrLivArea`, `GarageCars`, dan `GarageArea`, menunjukkan bahwa fitur-fitur ini memiliki pengaruh signifikan terhadap harga jual rumah.

   ![Correlation Matrix](images/correlation_matrix.png)

   - **Insight**: Berdasarkan correlation matrix, ditemukan beberapa fitur numerik yang berkorelasi cukup kuat dengan `SalePrice`. Fitur-fitur ini akan difokuskan sebagai kandidat utama dalam pemodelan untuk meningkatkan akurasi prediksi.

2. **Categorical Features**: Untuk fitur kategori, dilakukan pengamatan rata-rata harga rumah berdasarkan kategori fitur. Sebagai contoh, analisis pada fitur `PavedDrive` menunjukkan bahwa rumah dengan kategori jalan `Y` (Paved) memiliki harga jual rata-rata yang lebih tinggi dibandingkan kategori lain.

   ![Box Plot PavedDrive vs SalePrice](images/boxplot_paveddrive_saleprice.png)

   - **Insight**: Fitur kategori seperti `PavedDrive` menunjukkan variasi harga rumah yang signifikan berdasarkan jenis jalan masuk ke properti. Hal ini menunjukkan bahwa fitur kategori tertentu memiliki pengaruh terhadap `SalePrice`.

---

### **Rangkuman EDA**

Hasil dari EDA memberikan beberapa langkah penting untuk tahap preprocessing:

1. **Missing Values**: Fitur dengan missing values tinggi akan dihapus, sedangkan yang lain akan diimputasi sesuai tipe data.
2. **Outliers**: Outliers pada fitur numerik utama akan dihapus untuk mengurangi bias.
3. **Encoding dan Scaling**: Fitur kategori akan diubah menjadi numerik, dan fitur numerik akan di-scaled untuk konsistensi.
4. **Fitur Penting**: Beberapa fitur seperti `OverallQual` dan `GrLivArea` diidentifikasi sebagai fitur utama untuk meningkatkan akurasi model.

Tahap EDA ini memberikan dasar yang kuat untuk persiapan data lebih lanjut dalam pemodelan machine learning.

---

## **Data Preparation**

Pada tahap ini, data diproses melalui beberapa langkah agar siap digunakan dalam pemodelan. Proses ini mencakup penanganan data yang tidak lengkap, penghapusan fitur yang tidak relevan, penghapusan outliers, encoding fitur kategori, reduksi dimensi dengan PCA, pembagian dataset, dan standarisasi data. Berikut adalah penjelasan terperinci mengenai setiap langkah.

---

### **1. Identifikasi Data Duplikat**

Dataset diperiksa untuk memastikan tidak adanya data duplikat yang dapat mengganggu hasil analisis. Dalam kasus ini, tidak ditemukan data duplikat sehingga proses dapat dilanjutkan ke tahap berikutnya tanpa modifikasi tambahan.

---

### **2. Handling Missing Values**

Pada dataset ini, terdapat beberapa fitur yang memiliki missing values. Langkah-langkah berikut diambil untuk menangani data yang tidak lengkap ini:

- **Dropping Missing Values**: Pada beberapa fitur yang mengandung missing values, digunakan metode **dropping** untuk menghapus data yang tidak lengkap.
- **Nilai 0 sebagai Informasi**: Pada beberapa fitur seperti `PoolArea`, nilai 0 menandakan kondisi tertentu (misalnya, properti tanpa kolam renang), bukan nilai yang hilang. Oleh karena itu, nilai 0 ini dipertahankan karena memiliki makna khusus dalam konteks properti.

Setelah memisahkan nilai 0 yang bermakna, baris atau fitur dengan missing values dihapus dari dataset agar data menjadi lengkap.

---

### **3. Menghilangkan Outliers**

Outliers adalah data yang berada jauh dari rentang umum nilai dan dapat mengganggu akurasi model. Untuk mengidentifikasi dan menghapus outliers, digunakan **Inter Quartile Range (IQR)**, yang melibatkan langkah-langkah berikut:

- **Langkah 1**: Menghitung **Q1 (Kuartil Pertama)** dan **Q3 (Kuartil Ketiga)** dari data.
- **Langkah 2**: Menghitung **IQR** sebagai selisih antara Q3 dan Q1:
  \[
  \text{IQR} = Q3 - Q1
  \]
- **Langkah 3**: Menetapkan **batas bawah** dan **batas atas**:
  \[
  \text{Batas Bawah} = Q1 - 1.5 \times \text{IQR}
  \]
  \[
  \text{Batas Atas} = Q3 + 1.5 \times \text{IQR}
  \]
- **Langkah 4**: Menghapus data yang berada di luar rentang batas bawah dan batas atas.

Proses ini membantu menjaga stabilitas model dengan menghapus sampel yang terlalu ekstrem.

---

### **4. Menghapus Fitur yang Tidak Diperlukan**

Untuk meningkatkan efisiensi dan keakuratan model, beberapa fitur yang tidak relevan dihapus dari dataset:

- **Kolom `Id`** dihapus karena tidak memberikan informasi penting untuk prediksi harga rumah.
- **Fitur dengan satu nilai unik** juga dihapus karena fitur tersebut disebut fitur konstan, yang tidak memberikan variasi informasi yang bermanfaat untuk pemodelan.

Penghapusan fitur-fitur ini menyederhanakan proses pelatihan model.

---

### **5. Encoding Fitur Kategori**

Proses encoding fitur kategori menggunakan teknik **One-Hot Encoding**. Teknik ini adalah metode yang mengonversi variabel kategorikal menjadi representasi biner yang dapat digunakan dalam algoritma machine learning. Dataset ini mengandung beberapa variabel kategori seperti `MSZoning`, `Street`, dan `KitchenQual`. Proses encoding dilakukan untuk mengubah setiap kategori dalam fitur menjadi bentuk numerik agar bisa diproses oleh model.

Dataset hasil encoding terlihat pada Tabel berikut:

| OverallQual | GrLivArea | GarageCars | GarageArea | SalePrice | MSZoning_FV | MSZoning_RH | MSZoning_RL | MSZoning_RM | Street_Grvl | ... | SaleType_ConLw | SaleType_New | SaleType_Oth | SaleType_WD | SaleCondition_Abnorml | SaleCondition_AdjLand | SaleCondition_Alloca | SaleCondition_Family | SaleCondition_Normal | SaleCondition_Partial |
| ----------- | --------- | ---------- | ---------- | --------- | ----------- | ----------- | ----------- | ----------- | ----------- | --- | -------------- | ------------ | ------------ | ----------- | --------------------- | --------------------- | -------------------- | -------------------- | -------------------- | --------------------- |
| 7           | 1710      | 2          | 548        | 208500    | False       | False       | True        | False       | False       | ... | False          | False        | False        | True        | False                 | False                 | False                | False                | True                 | False                 |
| 7           | 1786      | 2          | 608        | 223500    | False       | False       | True        | False       | False       | ... | False          | False        | False        | True        | False                 | False                 | False                | False                | True                 | False                 |
| 8           | 2198      | 3          | 836        | 250000    | False       | False       | True        | False       | False       | ... | False          | False        | False        | True        | False                 | False                 | False                | False                | True                 | False                 |
| 8           | 1694      | 2          | 636        | 307000    | False       | False       | True        | False       | False       | ... | False          | False        | False        | True        | False                 | False                 | False                | False                | True                 | False                 |
| 5           | 1040      | 1          | 384        | 129500    | False       | False       | True        | False       | False       | ... | False          | False        | False        | True        | False                 | False                 | False                | False                | True                 | False                 |

_5 rows × 140 columns_

---

### **6. Reduksi Dimensi dengan PCA**

Teknik **Principal Component Analysis (PCA)** digunakan untuk mereduksi dimensi data dengan cara mengekstraksi fitur yang paling informatif dan menghilangkan redundansi data. Dalam proyek ini, PCA diterapkan untuk mengatasi korelasi tinggi antar fitur numerik dan mengurangi jumlah variabel tanpa kehilangan banyak informasi. Proses ini memungkinkan model bekerja dengan lebih efisien dan mengurangi risiko overfitting.

Sebelum menerapkan PCA, dilakukan analisis fitur numerik menggunakan **pairplot**. Dari hasil analisis, terlihat beberapa fitur yang berkorelasi tinggi, seperti `GrLivArea` dan `GarageArea`. Selanjutnya, PCA diterapkan pada fitur-fitur ini untuk menghasilkan komponen utama baru yang disebut `dimension`, seperti terlihat pada Tabel berikut:

| OverallQual | GarageCars | SalePrice | MSZoning_FV | MSZoning_RH | MSZoning_RL | MSZoning_RM | Street_Grvl | Street_Pave | LotShape_IR1 | ... | SaleType_New | SaleType_Oth | SaleType_WD | SaleCondition_Abnorml | SaleCondition_AdjLand | SaleCondition_Alloca | SaleCondition_Family | SaleCondition_Normal | SaleCondition_Partial | dimension   |
| ----------- | ---------- | --------- | ----------- | ----------- | ----------- | ----------- | ----------- | ----------- | ------------ | --- | ------------ | ------------ | ----------- | --------------------- | --------------------- | -------------------- | -------------------- | -------------------- | --------------------- | ----------- |
| 7           | 2          | 208500    | False       | False       | True        | False       | False       | True        | False        | ... | False        | False        | True        | False                 | False                 | False                | False                | True                 | False                 | 272.250780  |
| 7           | 2          | 223500    | False       | False       | True        | False       | False       | True        | True         | ... | False        | False        | True        | False                 | False                 | False                | False                | True                 | False                 | 361.222134  |
| 8           | 3          | 250000    | False       | False       | True        | False       | False       | True        | True         | ... | False        | False        | True        | False                 | False                 | False                | False                | True                 | False                 | 818.288748  |
| 8           | 2          | 307000    | False       | False       | True        | False       | False       | True        | False        | ... | False        | False        | True        | False                 | False                 | False                | False                | True                 | False                 | 279.646267  |
| 5           | 1          | 129500    | False       | False       | True        | False       | False       | True        | False        | ... | False        | False        | True        | False                 | False                 | False                | False                | True                 | False                 | -417.353120 |

_601 rows × 139 columns_

---

### **7. Train-Test-Split**

Selanjutnya adalah membagi dataset menjadi **data latih (train)** dan **data uji (test)** dengan menggunakan fungsi `train_test_split` dari library `sklearn`. Pembagian dilakukan dengan proporsi 80% untuk data latih dan 20% untuk data uji. Dalam proses ini, fitur target atau label (`SalePrice`) juga dipisahkan dari fitur lainnya. Dari keseluruhan dataset, pembagian ini menghasilkan 80% data untuk pelatihan model dan 20% data untuk evaluasi model.

---

### **8. Standarisasi**

Proses **standarisasi** diterapkan pada data numerik untuk menyelaraskan skala fitur, yang dapat membantu meningkatkan performa algoritma machine learning. Teknik yang digunakan adalah **StandardScaler** dari library `sklearn`, yang mengubah data sehingga memiliki rata-rata 0 dan standar deviasi 1. Transformasi ini memastikan bahwa semua fitur numerik berada dalam skala yang sama, yang penting untuk model seperti K-Nearest Neighbor atau algoritma berbasis gradien.

Standarisasi diterapkan terlebih dahulu pada data latih, dan skala yang sama digunakan untuk data uji guna menghindari kebocoran informasi. Hasil dari proses standarisasi bisa dilihat pada Tabel berikut:

| OverallQual | GarageCars | dimension |
| ----------- | ---------- | --------- |
| -0.985648   | 0.263430   | -0.869308 |
| -1.774167   | -1.189975  | -1.438072 |
| 0.591389    | 0.263430   | 0.994863  |
| 0.591389    | 0.263430   | 0.338825  |
| 1.379908    | 1.716834   | 0.316431  |

---

### **Kesimpulan Tahap Data Preparation**

Langkah-langkah **Data Preparation** yang diuraikan di atas mencakup serangkaian proses mulai dari penanganan missing values hingga standarisasi. Setiap langkah bertujuan untuk memastikan kualitas dan konsistensi data yang akan digunakan dalam proses pemodelan, sehingga menghasilkan model yang lebih akurat dan stabil.

---

## **Modeling**

Pada tahap ini, akan dikembangkan model machine learning untuk memprediksi harga rumah menggunakan tiga algoritma: **K-Nearest Neighbor (KNN)**, **Random Forest**, dan **Boosting Algorithm (AdaBoost)**. Setiap algoritma akan diuji performanya, dan dilakukan pemilihan model terbaik berdasarkan hasil evaluasi nantinya.

---

### **Tahapan dan Parameter yang Digunakan pada Proses Pemodelan**

Untuk mencapai hasil prediksi yang optimal, dilakukan proses pemilihan dan penyesuaian parameter melalui **hyperparameter tuning** menggunakan metode **GridSearchCV** dari library `sklearn`. GridSearchCV melakukan pencarian kombinasi hyperparameter yang terbaik untuk setiap model berdasarkan skor evaluasi. Berikut adalah parameter yang diuji pada setiap algoritma:

1. **K-Nearest Neighbor (KNN)**:

   - Parameter `n_neighbors`, yaitu jumlah tetangga terdekat yang digunakan dalam prediksi.
   - Parameter `weights`, yaitu bobot yang menentukan pengaruh jarak antar tetangga pada prediksi.

2. **Random Forest**:

   - Parameter `n_estimators`, yaitu jumlah pohon keputusan yang digunakan dalam ensemble.
   - Parameter `max_depth`, yaitu kedalaman maksimum pohon untuk mengontrol kompleksitas model.

3. **Boosting Algorithm (AdaBoost)**:
   - Parameter `n_estimators`, yaitu jumlah estimator yang digunakan dalam boosting.
   - Parameter `learning_rate`, yaitu tingkat pembelajaran yang mengontrol besarnya perubahan pada setiap iterasi.

Berikut adalah penjelasan lebih lanjut mengenai tiap algoritma beserta kelebihan dan kekurangannya.

---

### **Modeling dengan K-Nearest Neighbor (KNN)**

**Deskripsi**: K-Nearest Neighbor (KNN) adalah algoritma sederhana yang mengklasifikasikan data berdasarkan jarak ke titik data lain. KNN bekerja dengan menghitung jarak antara sampel baru dan titik data lain dalam dataset, dan menentukan kelas berdasarkan tetangga terdekat.

**Parameter Utama**:

- **n_neighbors**: Jumlah tetangga terdekat yang digunakan dalam prediksi. Nilai yang optimal dicari menggunakan GridSearchCV.
- **weights**: Metode pembobotan berdasarkan jarak antar tetangga.

**Kelebihan**:

- Mudah diimplementasikan dan diinterpretasikan.
- Tidak memerlukan tahap pelatihan yang panjang, karena prediksi dihitung langsung pada saat testing.

**Kekurangan**:

- Sensitif terhadap skala data dan outlier.
- Kurang efisien pada dataset yang besar karena memerlukan perhitungan jarak untuk setiap titik data.

---

### **Modeling dengan Random Forest**

**Deskripsi**: Random Forest adalah algoritma ensemble yang menggabungkan beberapa pohon keputusan untuk mencapai hasil prediksi yang lebih stabil dan akurat. Dengan membuat beberapa pohon berdasarkan subset data acak, Random Forest mengurangi risiko overfitting.

**Parameter Utama**:

- **n_estimators**: Jumlah pohon keputusan dalam ensemble. Nilai yang lebih tinggi umumnya menghasilkan performa yang lebih baik.
- **max_depth**: Kedalaman maksimum tiap pohon. GridSearchCV digunakan untuk menemukan nilai terbaik dari parameter ini.

**Kelebihan**:

- Robust terhadap outliers dan cenderung tidak overfit dibandingkan model pohon tunggal.
- Memungkinkan interpretasi pentingnya fitur, memberikan wawasan mengenai fitur yang paling berpengaruh dalam prediksi.

**Kekurangan**:

- Dapat menjadi lambat jika jumlah pohon sangat banyak.
- Kurang efektif untuk dataset yang sangat besar atau sangat kecil karena kompleksitas komputasi yang tinggi.

---

### **Modeling dengan Boosting Algorithm (AdaBoost)**

**Deskripsi**: AdaBoost (Adaptive Boosting) adalah algoritma boosting yang secara iteratif memperkuat model dengan memberi bobot lebih pada data yang sulit diprediksi pada setiap iterasi. Algoritma ini menghasilkan model yang lebih akurat dengan menggabungkan prediksi dari beberapa model lemah.

**Parameter Utama**:

- **n_estimators**: Jumlah estimator dalam boosting. GridSearchCV digunakan untuk menemukan nilai yang optimal.
- **learning_rate**: Tingkat pembelajaran yang menentukan kontribusi tiap model lemah.

**Kelebihan**:

- Efektif dalam menangani outliers, terutama untuk data yang bervariasi.
- Cenderung lebih akurat pada dataset besar dibandingkan model yang tidak menggunakan boosting.

**Kekurangan**:

- Rentan terhadap overfitting jika jumlah estimator terlalu besar.
- Lebih kompleks dan membutuhkan waktu pelatihan yang lebih lama.

---

## **Evaluation**

Pada tahap evaluasi ini, metrik yang digunakan untuk menilai performa model adalah **Mean Squared Error (MSE)**. MSE dipilih karena metrik ini memberikan informasi tentang seberapa besar kesalahan rata-rata antara nilai prediksi dan nilai sebenarnya dalam bentuk kuadrat. Dalam konteks proyek ini, MSE sesuai karena kita ingin mengukur ketepatan prediksi harga rumah, dan penalti untuk kesalahan besar lebih tinggi, yang membantu mengoptimalkan model dalam memprediksi harga secara akurat.

---

### **Metrik Evaluasi: Mean Squared Error (MSE)**

**Definisi MSE**: Mean Squared Error (MSE) menghitung rata-rata dari selisih kuadrat antara nilai sebenarnya dan nilai prediksi. Jika nilai MSE semakin kecil, maka performa model semakin baik, yang menunjukkan bahwa prediksi model mendekati nilai sebenarnya.

**Formula MSE**:

$$MSE = \frac{1}{N} \Sigma_{i=1}^N({y_i}- y\_pred_i)^2$$

**Keterangan**:

- **N**: Jumlah data dalam dataset.
- **\( y_i \)**: Nilai sebenarnya dari data ke-i.
- **\( \hat{y}\_i \)**: Nilai prediksi dari model untuk data ke-i.

**Penjelasan Metrik**: MSE memberikan penalti kuadrat untuk setiap kesalahan, sehingga model akan berusaha mengurangi kesalahan yang besar terlebih dahulu. Hal ini berguna dalam prediksi harga rumah yang memiliki variasi harga tinggi, sehingga model dapat menyesuaikan prediksinya agar lebih stabil pada rentang harga yang besar.

---

### **Proses Scaling Fitur pada Data Uji**

Sebelum menghitung nilai MSE pada data uji, fitur numerik pada data uji distandarisasi menggunakan scaler yang sama dengan data latih untuk memastikan konsistensi skala antara data latih dan data uji. Standarisasi dilakukan untuk memastikan bahwa model menerima input dengan skala yang sama selama proses evaluasi, sehingga menghasilkan prediksi yang lebih akurat.

---

### **Hasil Evaluasi Model**

Ketiga model yang telah dilatih, yaitu **K-Nearest Neighbor (KNN)**, **Random Forest**, dan **AdaBoost**, dievaluasi menggunakan MSE pada data latih dan data uji. Untuk menjaga skala MSE tetap dapat dibaca, nilai MSE dibagi dengan bilangan 1e6. Hasil evaluasi MSE dari ketiga model ini dapat dilihat pada Tabel berikut:

| Model        | Train MSE  | Test MSE   |
| ------------ | ---------- | ---------- |
| **KNN**      | 451.39074  | 797.992886 |
| **RF**       | 61.461631  | 448.849706 |
| **Boosting** | 459.924612 | 592.737471 |

**Analisis Hasil Evaluasi**:

- **K-Nearest Neighbor (KNN)** memiliki RMSE yang tinggi pada data test, yang menunjukkan bahwa model baseline ini kurang mampu menangkap pola data yang lebih kompleks.
- **Random Forest (RF)** menghasilkan nilai RMSE terendah pada data test, yang menunjukkan model ini paling akurat dalam memprediksi harga rumah dibandingkan model lainnya.
- **AdaBoost** memberikan performa yang lebih baik daripada KNN tetapi masih lebih tinggi dari Random Forest pada data test.

Berdasarkan nilai RMSE, **Random Forest** dipilih sebagai model terbaik karena memiliki kesalahan prediksi terkecil, menunjukkan akurasi prediksi yang lebih baik dan lebih mampu menangkap pola non-linear dalam data. Hal ini sesuai dengan tujuan proyek untuk mendapatkan model dengan prediksi harga yang akurat.

---

### **Evaluasi Terhadap Business Understanding**

Evaluasi model menunjukkan bahwa **Random Forest** berhasil memberikan solusi yang efektif untuk menjawab problem statement dan mencapai goals dari proyek ini.

- **Problem Statement #1**: _Bagaimana model machine learning dapat membantu memprediksi harga rumah berdasarkan karakteristik fisik dan lokasinya?_

  - Dengan nilai RMSE yang rendah, model Random Forest mampu menghasilkan prediksi yang mendekati harga sebenarnya, sehingga dapat digunakan oleh pengguna untuk memahami nilai properti berdasarkan karakteristik rumah dan lokasi.

- **Problem Statement #2**: _Seberapa akurat model dapat memprediksi harga jual rumah, dan fitur apa saja yang paling berpengaruh terhadap prediksi harga?_

  - Berdasarkan RMSE, model Random Forest memberikan akurasi prediksi yang tinggi. Selain itu, fitur-fitur seperti `OverallQual`, `GrLivArea`, `GarageCars`, dan `GarageArea` teridentifikasi sebagai fitur yang paling mempengaruhi harga jual, memberikan insight yang berguna bagi pemangku kepentingan.

- **Problem Statement #3**: _Apakah algoritma machine learning yang lebih kompleks, seperti ensemble methods, dapat memberikan prediksi harga yang lebih akurat dibandingkan model baseline?_
  - Hasil evaluasi menunjukkan bahwa model ensemble seperti **Random Forest** dan **AdaBoost** memberikan hasil yang lebih akurat dibandingkan model baseline KNN, membuktikan bahwa penggunaan algoritma yang lebih kompleks dapat meningkatkan performa prediksi.

---

### **Dampak Solusi Statement**

Solusi statement yang direncanakan dalam proyek ini mencakup penggunaan beberapa algoritma untuk mencapai tujuan yang telah ditetapkan. Berdasarkan hasil evaluasi, setiap model yang digunakan—**K-Nearest Neighbor (KNN)** sebagai baseline, **Random Forest (RF)** sebagai algoritma utama, dan **AdaBoost** sebagai metode boosting—memberikan wawasan mengenai efektivitas pendekatan yang berbeda dalam memprediksi harga rumah. Dampak dari solusi statement yang direncanakan dijelaskan sebagai berikut:

1. **K-Nearest Neighbor (KNN) sebagai Model Baseline**:

   - **Dampak**: Sebagai model baseline yang sederhana, KNN digunakan untuk memahami bagaimana model sederhana berbasis tetangga terdekat bekerja dalam memprediksi harga rumah. KNN menunjukkan performa yang rendah dibandingkan dengan metode lain (RMSE tertinggi pada data test), mengindikasikan bahwa pendekatan berbasis tetangga terdekat kurang efektif menangkap pola yang kompleks dalam data ini. Dampak penggunaan KNN adalah sebagai pembanding dalam mengevaluasi apakah model yang lebih kompleks seperti RF dan AdaBoost dapat memberikan prediksi yang lebih baik.
   - **Kesimpulan Dampak**: KNN membantu membuktikan bahwa metode yang lebih sederhana tidak cukup efektif untuk tujuan prediksi harga rumah yang akurat.

2. **Random Forest (RF) sebagai Model Utama**:

   - **Dampak**: Penggunaan Random Forest sebagai model utama dalam solusi statement menunjukkan bahwa algoritma ensemble ini berhasil menangani kompleksitas data, memberikan RMSE terendah pada data test, dan memenuhi tujuan proyek untuk menghasilkan prediksi harga yang akurat. Random Forest mampu menangkap pola non-linear dalam data dan menunjukkan performa yang lebih stabil dibandingkan dengan KNN dan AdaBoost.
   - **Kesimpulan Dampak**: Random Forest sebagai model utama terbukti memiliki dampak yang positif, karena menghasilkan prediksi yang lebih mendekati harga aktual. Dengan demikian, model ini mampu mendukung pengambilan keputusan yang lebih informatif bagi pengguna, menjawab problem statement secara efektif, dan memenuhi tujuan utama proyek.

3. **AdaBoost sebagai Metode Boosting**:
   - **Dampak**: Meskipun AdaBoost memberikan hasil yang lebih baik dibandingkan dengan KNN, model ini masih memiliki nilai RMSE yang lebih tinggi dibandingkan dengan Random Forest. Namun, penggunaan AdaBoost sebagai metode boosting membantu dalam mengeksplorasi kemampuan model yang lebih kompleks untuk menangani kesalahan prediksi. AdaBoost memberikan insight tambahan mengenai kemampuan boosting dalam menangani variasi data dan membantu meningkatkan akurasi prediksi dengan memberi bobot lebih besar pada kesalahan prediksi sebelumnya.
   - **Kesimpulan Dampak**: Meskipun bukan model utama, AdaBoost tetap berkontribusi dalam memberikan wawasan tentang efektivitas pendekatan boosting untuk mencapai solusi yang lebih akurat.

---

### **Kesimpulan Evaluasi**

Hasil evaluasi menunjukkan bahwa proyek ini telah berhasil mencapai tujuan utama:

1. **Akurasi Prediksi Harga**: Dengan RMSE yang rendah, model Random Forest memberikan prediksi harga rumah yang akurat, memenuhi kebutuhan bisnis untuk estimasi harga yang lebih baik dan mendukung pengambilan keputusan yang informatif.
2. **Insight Faktor Penting**: Model ini mengidentifikasi faktor-faktor utama yang memengaruhi harga rumah, memberikan pemahaman tambahan bagi pemangku kepentingan mengenai faktor yang mempengaruhi nilai properti.
3. **Solusi Efektif**: Penggunaan model ensemble, terutama Random Forest, memberikan solusi yang lebih akurat dibandingkan dengan model baseline KNN, sesuai dengan solution statement dan mencapai goals yang diinginkan.

Dengan demikian, **Random Forest** dipilih sebagai model utama untuk masalah ini karena kemampuannya dalam memberikan prediksi yang akurat dan konsisten terhadap harga jual rumah.

---

## **Referensi**

1. **Engström, I. and Ihre, A.** (2019). _Predicting House Prices with Machine Learning Methods_. KTH Royal Institute of Technology. Tersedia di: [https://urn.kb.se/resolve?urn=urn:nbn:se:kth:diva-260140](https://urn.kb.se/resolve?urn=urn:nbn:se:kth:diva-260140).

2. **Ouyang, X.** (2024). _House Price Prediction Based on Machine Learning Models_. _Highlights in Science Engineering and Technology_, 85, 870–878. DOI: [https://doi.org/10.54097/ftyf9665](https://doi.org/10.54097/ftyf9665).

3. **Ling, F. & Li, Y.** (2022). _House Price Prediction Model Based on Ensemble Learning Algorithm_. _Information and Computer (Theory Edition)_, 22, pp. 96–100.
