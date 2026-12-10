# Web Aplikasi CBIR Motif Batik Nitik (CNN & CBAM)

Aplikasi web **Content-Based Image Retrieval (CBIR)** untuk temu kembali citra motif **Batik Nitik Yogyakarta** berdasarkan Final Project mata kuliah *Temu Kembali Citra* (Program Studi Informatika, Universitas Muhammadiyah Malang, 2026).

## Fitur Utama

1. **Pencarian Citra Berbasis Konten (CBIR)**
   - Upload citra kueri (drag & drop / file picker) atau pilih langsung dari contoh kueri galeri.
   - Mendukung ketiga arsitektur model dari laporan & notebook:
     - **Model 1**: Custom Multi-Layer CNN + Global Average Pooling (`256-D`)
     - **Model 2**: Transfer Learning MobileNetV2 + CBAM Attention (`512-D`)
     - **Model 3**: Hybrid Multi-Scale Feature Fusion ResNet50-CBAM (`1024-D`)
   - Pilihan skenario praproses (**S1 Original**, **S2 Augmentasi**, **S3 CLAHE + Augmentasi**) lengkap dengan perbandingan visual **Asli vs CLAHE (LAB L-Channel)**.
   - **Uji Ketahanan Transformasi Kueri** secara langsung (`Asli`, `Rotasi 90°`, `Rotasi 180°`, `Skala 0,85×`, `Skala 1,25×`).
   - Peringkat Top-K berdasarkan **L2-Normalized Cosine Similarity** beserta waktu komputasi (`ms`) dan `Precision@K`.
2. **Galeri Motif Batik Nitik** — Penelusuran seluruh koleksi citra galeri dengan filter kelas motif dan pencarian nama, serta tombol 1-klik *"Cari Motif Mirip"*.
3. **Dashboard Hasil Eksperimen** — Visualisasi grafik batang dan seluruh tabel hasil eksperimen dari Bab 4 laporan (**Tabel 4, Tabel 5, Tabel 6, dan Tabel 7**).
4. **Dual-Mode Otomatis**:
   - **Mode Demo (Langsung Jalan)**: Tanpa perlu TensorFlow atau file bobot terlebih dahulu, aplikasi otomatis membuat galeri sampel Batik Nitik dan mengekstrak fitur visual OpenCV (LAB + Gabor + Radial FFT) agar seluruh fitur web bisa langsung diuji.
   - **Mode Production (TensorFlow + Bobot Colab)**: Begitu dataset `BatikNitik960` dan file `.weights.h5` diletakkan di folder yang sesuai, sistem otomatis memakai arsitektur Keras + CBAM asli dari notebook.

## Struktur Folder

```text
web_cbir_batik_nitik/
├── run.py                            # Entry point menjalankan server web
├── requirements.txt                  # Daftar dependensi Python
├── backend/
│   ├── main.py                       # FastAPI REST API & static file server
│   ├── config.py                     # Konfigurasi model, skenario, dan data Tabel 4-7
│   ├── models/
│   │   └── architectures.py          # Arsitektur M1, M2 (CBAM), M3 (ResNet50-CBAM Fusion)
│   ├── services/
│   │   ├── preprocessing.py          # Resize 224x224, CLAHE LAB, transformasi rotasi/skala
│   │   ├── retrieval_engine.py       # Mesin ekstraksi fitur L2-norm & Cosine Similarity
│   │   └── demo_gallery.py           # Generator galeri sampel Batik Nitik untuk mode demo
│   └── scripts/
│       └── build_index.py            # CLI pengindeksan fitur galeri offline (.npz)
├── frontend/
│   ├── index.html                    # Antarmuka web 4 tab
│   ├── styles.css                    # Styling bertema Batik Nitik Yogyakarta
│   └── app.js                        # Logika interaksi frontend & visualisasi grafik
├── data/
│   └── batik_nitik_960/              # Letakkan 960 citra dataset Batik Nitik di sini
├── models_store/                     # Letakkan bobot hasil Colab (*.weights.h5) di sini
└── index_store/                      # Cache indeks vektor fitur galeri (*.npz)
```

## Cara Menjalankan

1. Masuk ke folder aplikasi web:
   ```powershell
   cd "d:\Kuliah\Semester 7\Temu Kembali Citra\web_cbir_batik_nitik"
   ```
2. Install dependensi (jika belum terpasang):
   ```powershell
   pip install -r requirements.txt
   ```
3. Jalankan server:
   ```powershell
   python run.py
   ```
4. Buka browser dan akses: **http://127.0.0.1:8000**

## Menghubungkan Dataset & Bobot Hasil Training Google Colab

1. Ekstrak file `BatikNitik960.zip` ke dalam `data/batik_nitik_960/`.
2. Unduh file bobot dari Google Drive hasil notebook (misalnya `bobot_random_s42_S2_M3.weights.h5`, `bobot_random_s42_S1_M1.weights.h5`, `bobot_random_s42_S2_M2.weights.h5`) dan simpan ke `models_store/`.
3. Pastikan TensorFlow terpasang (`pip install tensorflow`).
4. (Opsional) Bangun indeks fitur galeri terlebih dahulu agar pencarian pertama langsung cepat:
   ```powershell
   python -m backend.scripts.build_index --model M3 --scenario S2
   ```
5. Refresh browser atau klik tombol **Muat Ulang Folder Data & Model** pada tab *Arsitektur & Setup*.
