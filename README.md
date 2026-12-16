# FairEdu Auditor — Backend API & Mesin Audit Fairness

Repositori ini berisi sisi backend dan mesin pembelajaran mesin (*machine learning*) untuk **FairEdu Auditor**, aplikasi deteksi dini risiko putus studi mahasiswa Semester 1 sekaligus alat audit pemerataan model AI. Proyek ini dikerjakan untuk Tugas Besar mata kuliah **ICT dan Islam** pada **Topik B: Sistem Audit dan Mitigasi Bias Algoritma pada Layanan Akademik**.

Antarmuka web dibangun di repositori terpisah ([fairedu-web](https://github.com/AuraGhifarani15/fairedu-auditor)) agar pengelolaan API, model ML, dan tampilan frontend berjalan independen.

---

## Tim Pengembang

Program Studi Teknik Informatika, Fakultas Sains dan Teknologi, UIN Sunan Gunung Djati Bandung.

| No | Nama Lengkap | Peran | Lingkup Tanggung Jawab |
| :--- | :--- | :--- | :--- |
| 1 | Muhammad Fauzan Lubada | Project Leader & Lead Software Engineer | Perancangan arsitektur sistem, pengembangan pipeline ML dan *ethics gate*, pembangunan backend FastAPI dengan RBAC 3 tingkat, serta integrasi full-stack. |
| 2 | Aura Ghifarani | AI & Fairness Engineer, Data Engineer & Quality Assurance | Pengembangan evaluasi fairness (`ml/metrics.py`, `ml/reweighing.py`), prapemrosesan dataset UCI 697, penyusunan pengujian otomatis, dan verifikasi hasil audit. |
| 3 | Dione Raissa Ivana Matany | Sharia Compliance Analyst, UI/UX & Technical Writer | Penyelarasan Maqashid Syariah dan kaidah fikih pada aturan sistem, perancangan antarmuka, serta penyusunan laporan ilmiah dan dokumentasi. |

---

## Tautan Proyek

- **Aplikasi Web Live (Frontend):** https://fairedu-auditor.vercel.app
- **REST API Live (Backend):** https://fairedu-auditor-api.vercel.app
- **Dokumentasi Swagger / OpenAPI:** https://fairedu-auditor-api.vercel.app/docs *(khusus pengembang dan pengujian; tidak ditampilkan di antarmuka pengguna)*
- **Repositori Frontend (`fairedu-web`):** https://github.com/AuraGhifarani15/fairedu-auditor
- **Desain & Prototype Figma:** https://www.figma.com/design/s2roVxtlfyx7IIomPdXa6t/FairEdu?node-id=10008-241
- **Arsip Versi Lama (Streamlit v1.0):** Tersedia pada branch `streamlit-v1`

---

## Landasan Etika Islam dalam Implementasi Kode

Prinsip syariah pada Topik B diterjemahkan langsung ke dalam logika program dan tata kelola data, bukan sekadar label di tampilan pengguna:

1. **Keadilan (*Al-'Adl*) dan Kesetaraan (*Al-Musawah*)** — Merujuk QS. Al-Ma'idah: 8 dan QS. An-Nisa: 135 agar penilaian risiko tidak timpang antar-kelompok mahasiswa.
   - Modul `ml/metrics.py` menghitung selisih ketepatan deteksi (*Equal Opportunity* / `eo_tpr_diff`) dan tingkat prediksi (*Demographic Parity* / `dp_diff`) pada atribut Gender, Kelompok Usia, dan Status Perantau (*Displaced*).
   - Modul `ml/reweighing.py` dan `ml/train.py` menguji metode mitigasi bias Kamiran & Calders serta *Fairlearn GridSearch*.
2. **Ketepatan Sasaran (*Hifz al-Mal*)** — Menjaga efisiensi sumber daya pendampingan kampus.
   - Modul `ml/ethics_gate.py` menetapkan batas minimum `Recall >= 0.70`, `Precision >= 0.50`, dan batas maksimal beban kasus tertandai `<= 65%`.
3. **Pencegahan Mudarat (*La Dharar wa la Dhirar*)** — Melarang perbaikan metrik rata-rata dengan cara mengorbankan kelompok lain.
   - Modul `ml/ethics_gate.py` menolak kandidat mitigasi apabila menurunkan sensitivitas deteksi pada salah satu subkelompok lebih dari `5%` (*anti-leveling down*). Jika tidak ada kandidat yang lolos, sistem aktif dalam mode tinjauan manual oleh dosen wali.
4. **Amanah Data & Privasi (*Hifz al-Irdh*, QS. An-Nisa: 58)** — Melindungi identitas mahasiswa dan integritas riwayat audit.
   - Formulir dan skema fitur (`ml/config.py`, `backend/schemas.py`) menolak kolom Nama, NIM, NIK, Email, Nomor HP, maupun Gender. Prediksi hanya memakai `case_code` anonim dan 10 data akademik/administrasi Semester 1.
   - Pembatasan hak akses baris (`backend/deps.py`) memisahkan data kasus antar-dosen wali (`staff`).
   - Skor prediksi (`risk_probability`, `prediction`) tidak dapat diubah manual oleh siapa pun; pembaruan input oleh pengelola otomatis memicu prediksi ulang dan dicatat di `assessment_revisions`.
   - Tabel `audit_logs` dan `activity_logs` dikunci *append-only* melalui trigger SQL di PostgreSQL dan SQLite (`backend/database.py`) sehingga catatan lama tidak dapat diubah atau dihapus.

> **Catatan Metodologis:** Angka ambang batas pada `ml/config.py` (`MAX_EO_TPR_DIFF = 0.08`, `MIN_RECALL = 0.70`, `MIN_PRECISION = 0.50`, `MAX_CASELOAD_PCT = 0.65`, `MAX_TPR_DROP = 0.05`) merupakan parameter rekayasa yang ditetapkan tim untuk pengujian perangkat lunak, bukan ketetapan hukum fikih ataupun fatwa.

---

## Arsitektur Sistem & Dependensi

```text
[Browser Pengguna]
        |  HTTPS
        v
[Frontend SPA - React + Vite (Vercel)]
        |  REST JSON + JWT Bearer
        v
[Backend API - FastAPI + SQLModel + ML Singleton (Vercel sin1)]
        |  PostgreSQL TLS (ap-southeast-1)
        v
[Database - Neon PostgreSQL 18 (12 Tabel + Trigger Append-Only)]
```

### Arsitektur Dependensi

Runtime Python dikunci pada versi **3.13.x** (`.python-version`: `3.13.2`) agar berkas model `joblib` hasil pelatihan dapat dimuat ulang secara konsisten di server produksi maupun lingkungan lokal.

- **`requirements-backend.txt`** (dipakai untuk image container/serverless produksi yang ramping, tanpa `ucimlrepo` dan `pytest`):
  - **Lapisan API & Validasi:** `fastapi==0.168.0`, `uvicorn==0.57.0`, `pydantic==2.14.4`, `python-multipart==0.0.34`, `fpdf2==2.9.0`
  - **Basis Data & ORM:** `sqlmodel==0.0.50`, `psycopg[binary]==3.3.10`
  - **Keamanan & Autentikasi:** `PyJWT==2.15.1` (HS256 + invalidasi sesi berbasis `token_version`), `argon2-cffi==25.1.0`
  - **Mesin Inferensi & Penjelas:** `lightgbm==4.7.0`, `scikit-learn==1.10.0`, `shap==0.54.1`, `numpy==2.5.5`, `pandas==3.1.2`, `scipy==1.18.1`, `joblib==1.6.0`
- **`requirements.txt`** (lingkungan pengembangan penuh, mencakup seluruh daftar di atas ditambah):
  - **Audit Fairness & Pelatihan Dataset:** `fairlearn==0.15.0`, `ucimlrepo==0.0.7`
  - **Pengujian Otomatis:** `pytest==9.2.0`, `httpx==0.29.0`

---

## Struktur Direktori

```text
IslamicRepo/
├── ml/
│   ├── config.py                # Konstanta, daftar 10 fitur Semester 1, & ambang evaluasi
│   ├── explore_uci.py           # Skrip eksplorasi dataset UCI ID 697
│   ├── preprocessing.py         # Verifikasi kolom sensitif, anti-leakage, split 70/15/15
│   ├── reweighing.py            # Implementasi pembobotan Kamiran & Calders
│   ├── metrics.py               # Perhitungan metrik performa, Fairlearn fairness, Bootstrap 95% CI
│   ├── ethics_gate.py           # Seleksi kandidat di Validation Set & aturan 4 gate
│   ├── inference.py             # Wrapper inferensi singleton (validasi skema + TreeSHAP)
│   └── train.py                 # Pelatihan 28 kandidat & pembuatan berkas di artifacts/
├── artifacts/                   # Model beku, skema fitur, & hasil audit (read-only di API)
├── data/                        # Data historis seed (3.630 baris hasil bersih UCI 697)
├── notebooks/                   # Notebook eksplorasi & pembersihan data UCI 697
├── backend/
│   ├── assets/logo.svg          # Logo bawaan portal saat inisialisasi database
│   ├── config.py                # Pembacaan env (DATABASE_URL, JWT_SECRET_KEY, CORS_ORIGINS)
│   ├── database.py              # Engine PostgreSQL/SQLite & trigger append-only
│   ├── models.py                # 12 tabel SQLModel (user, kasus, revisi, koreksi, log, branding)
│   ├── security.py              # Hash Argon2id, JWT, & pembatas percobaan login
│   ├── deps.py                  # Validasi token, penjaga 3 role RBAC, & isolasi baris staff
│   ├── schemas.py               # Validasi request ketat dengan Pydantic v2
│   ├── service.py               # Layanan runtime ML & pencatatan activity log
│   ├── reports.py               # Validasi upload CSV massal & ekspor CSV/PDF
│   ├── seed_db.py               # Pengisian awal database secara idempoten
│   ├── routers/                 # Modul rute: auth, operational, management, audit, admin
│   ├── main.py                  # Aplikasi FastAPI utama
│   └── vercel_entry.py          # Entrypoint ASGI untuk Vercel Serverless Functions
├── tests/
│   ├── test_ml.py               # 10 pengujian unit modul ML & fairness
│   ├── test_inference.py        # 41 pengujian validasi payload, konsistensi, & TreeSHAP
│   └── test_api.py              # 11 pengujian integrasi auth, RBAC, append-only, & laporan
├── .env.example
├── .python-version
├── pyproject.toml
├── vercel.json
├── Dockerfile
└── README.md
```

---

## Instalasi Lokal & Pengujian

### 1. Menyiapkan Lingkungan Python (`3.13.x`)

- **Windows (PowerShell):**
  ```powershell
  python -m venv .venv
  .venv\Scripts\python.exe -m pip install --upgrade pip
  .venv\Scripts\python.exe -m pip install -r requirements.txt
  ```
- **Linux / macOS:**
  ```bash
  python3.13 -m venv .venv
  .venv/bin/python -m pip install --upgrade pip
  .venv/bin/python -m pip install -r requirements.txt
  ```

### 2. Konfigurasi Environment & Database

Salin `.env.example` menjadi `.env`:

```powershell
Copy-Item .env.example .env
```

Jika ingin menjalankan secara lokal tanpa PostgreSQL, kosongkan nilai `DATABASE_URL` di `.env` agar sistem otomatis membuat berkas SQLite (`fairedu.db`).

Jalankan pengisian data awal (membuat 3.630 baris data historis, 12 program studi, 1 periode akademik aktif, 4 akun demo, pengaturan tampilan awal, dan 2 kasus contoh):

```powershell
.venv\Scripts\python.exe -m backend.seed_db
```

### 3. Menjalankan Server API

```powershell
.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

- Pemeriksaan status server: `http://127.0.0.1:8000/health`
- Dokumentasi Swagger interaktif: `http://127.0.0.1:8000/docs`

### 4. Pipeline ML & Rangkaian Pengujian (`pytest`)

Untuk melatih ulang model dari dataset UCI 697 atau memverifikasi seluruh tes (62 pengujian):

```powershell
.venv\Scripts\python.exe -m ml.explore_uci
.venv\Scripts\python.exe -m ml.train
.venv\Scripts\python.exe -m pytest tests/ -v
```

---

## Dokumentasi Endpoint REST API

Seluruh rute bisnis berada di bawah prefiks `/api/v1` dengan autentikasi Bearer JWT (kecuali rute publik). Rincian skema request/response dan kode status tersedia lengkap pada Swagger `/docs`.

| Kelompok Rute | Endpoint Utama | Akses Role | Fungsi |
| :--- | :--- | :--- | :--- |
| **Sistem & Branding** | `GET /health`, `GET /api/v1/settings/branding` | Publik | Cek kesiapan layanan dan ambil identitas portal (nama, warna, logo) untuk layar masuk. |
| **Autentikasi & Profil** | `POST /api/v1/auth/login`, `forgot-password`, `logout`; `GET/PATCH /api/v1/profile/*` | Publik / Semua Role | Login JWT, pengajuan tiket lupa sandi tanpa enum username, ganti sandi mandiri, & log akun pribadi. |
| **Operasional Kasus** | `GET /api/v1/schema`, `dashboard/summary`, `POST /api/v1/assess`, `assess/simulate`, `GET/PATCH /api/v1/assessments/*`, `followups`, `correction-requests` | `staff`, `manager_admin`, `system_admin` | Prediksi 10 fitur anonim + TreeSHAP, simulator *what-if*, tindak lanjut konseling, dan pengajuan koreksi (`staff` terisolasi per akun). |
| **Pengelolaan & Master** | `PUT /api/v1/manage/assessments/{case_code}`, `assign`, `archive`, `batch-csv`, `batch-template`, `manage/staff*`, `manage/password-resets*`, `master/units*`, `master/periods*` | `manager_admin`, `system_admin` | Edit input kasus (otomatis re-inferensi & catat revisi), alihkan dosen, arsip (*soft-delete*), upload CSV anonim, kelola prodi/periode & akun staf. |
| **Evaluasi Model & Ekspor** | `GET /api/v1/audit/summary`, `compare`, `logs`, `historical-stats`, `POST /api/v1/audit/evaluate`, `GET /api/v1/reports/export` | `manager_admin`, `system_admin` | Metrik evaluasi model, perbandingan 3 metode, catat log evaluasi idempoten, dan unduh laporan CSV/PDF. |
| **Administrasi Sistem** | `GET/POST/PATCH /api/v1/admin/users*`, `revoke-sessions`, `password-resets*`, `roles`, `PUT /admin/settings/branding`, `GET /admin/activity-logs`, `system-health` | `system_admin` | Manajemen penuh lintas 3 role, pemutusan paksa sesi, ubah logo/tampilan portal, matriks hak akses, audit log sistem, & cek hash SHA-256. |

---

## Ringkasan Hasil Evaluasi Model (Data Uji)

Angka di bawah diambil langsung dari `artifacts/audit_metrics.json`:

- **Dataset:** UCI ID 697 (*Predict Students' Dropout and Academic Success*). Dari total baris awal, 794 data berstatus *Enrolled* dikeluarkan agar target menjadi biner (`3.630` data: `1.421` Dropout dan `2.209` Graduate).
- **Pembagian Data (`RANDOM_SEED = 42`):** 70% Latih (`2.541`), 15% Validasi (`544`), dan 15% Uji (`545`) secara berstrata berdasarkan target dan gender. Fitur makroekonomi, fitur Semester 2, dan kolom Gender dibuang dari matriks input `X`.
- **Seleksi Kandidat (28 model + 5-Fold CV):** Kandidat peringkat pertama pada Validation Set adalah `reweighing_reg_a2.0` (LightGBM teregularisasi dengan pembobotan `alpha = 2.0`). Saat diuji satu kali pada Test Set (`n = 545`), model ini memang menekan ketimpangan gender (`eo_tpr_diff = 0.0230`, akurasi `0.8936`, presisi `0.9016`, recall `0.8169`), namun menyebabkan penurunan sensitivitas deteksi pada kelompok Laki-laki sebesar `0.0571` (melewati batas aman `0.05`).
- **Model Aktif (`baseline` — Mode Tinjauan Manual Wajib):** Karena kandidat terbaik memicu pengaman anti-*leveling down*, sistem mempertahankan model standar (`baseline`) dengan hasil uji pada `n = 545`:
  - **Accuracy:** `0.8789` | **Precision:** `0.8621` | **Recall:** `0.8216` (95% CI `[0.7711, 0.8744]`)
  - **F1 Score:** `0.8413` | **ROC-AUC:** `0.9283`
  - **EO TPR Diff (Gender):** `0.1265` (95% CI `[0.0246, 0.2323]`) | **DP Diff:** `0.2921`
- **Audit Dimensi Tambahan (Test Set):** Ketimpangan deteksi pada kelompok usia (`<23` vs `>=23` tahun) sebesar `0.1399` dan status perantau (*Displaced*) sebesar `0.2102`.
- **Hash Integritas Artefak (`artifact_hash` SHA-256):** `d1ffa5599a584c819a773b1ac840d7e648ee356e6910e9f017fc78129dce876e`.

---

## Akun Demo (3 Role)

| Role | Username | Password | Ruang Lingkup |
| :--- | :--- | :--- | :--- |
| `system_admin` | `sysadmin` | `SysAdmin123!` | Manajemen seluruh pengguna (3 role), tampilan & logo portal, log aktivitas sistem, & kesehatan sistem |
| `manager_admin` | `kaprodi_if` | `Kaprodi123!` | Kelola seluruh kasus lintas prodi, edit input & re-inferensi, upload CSV massal, data master, akun staf, & audit model |
| `staff` | `dosen_andi` | `Dosen123!` | Dosen wali Teknik Informatika (`DEMO-IF-001`, terisolasi per akun) |
| `staff` | `dosen_budi` | `Dosen123!` | Dosen wali Sistem Informasi (`DEMO-SI-001`, terisolasi per akun) |

---

## Deployment Produksi

### 1. Vercel Python Serverless (`sin1`) + Neon PostgreSQL (`ap-southeast-1`)

1. Buat proyek PostgreSQL di Neon (region AWS Singapore `ap-southeast-1`) lalu jalankan `python -m backend.seed_db` satu kali dari lokal dengan `DATABASE_URL` mengarah ke database produksi.
2. Hubungkan repositori ini ke Vercel (`pyproject.toml`, `backend/vercel_entry.py`, dan `vercel.json` sudah dikonfigurasi pada region `sin1`).
3. Isi Environment Variables di pengaturan proyek Vercel:
   - `DATABASE_URL`: connection string PostgreSQL Neon (`?sslmode=require`)
   - `JWT_SECRET_KEY`: kunci acak minimal 32 karakter
   - `CORS_ORIGINS`: `https://fairedu-auditor.vercel.app`

### 2. Alternatif Self-Hosting dengan Docker

```bash
docker build -t fairedu-api .
docker run -p 7860:7860 \
  -e DATABASE_URL="postgresql://..." \
  -e JWT_SECRET_KEY="kunci-acak-minimal-32-karakter" \
  -e CORS_ORIGINS="https://fairedu-auditor.vercel.app" \
  fairedu-api
```

---

## Keterbatasan Sistem & Pernyataan Penggunaan AI

1. **Keterbatasan Data dan Generalisasi:** Model dilatih pada data mahasiswa dari Portugal (UCI ID 697) dan membuang kategori *Enrolled* (*right-censored*). Selain itu, tiga fitur finansial tidak memiliki keterangan waktu pencatatan di dataset asli sehingga berpotensi mengandung ketergantungan balik. Oleh karena itu, model ini belum layak dipakai untuk mengambil keputusan otomatis di kampus Indonesia tanpa kalibrasi data lokal, dan saat ini berfungsi sebatas alat bantu tinjauan dosen wali.
2. **Deklarasi Transparansi Penggunaan AI (Pasal 7.2 Panduan Tugas Besar):** Asisten AI generatif digunakan sebagai alat bantu penyusunan struktur kode, penulisan skema API, penyesuaian konfigurasi deployment, dan pembuatan skenario pengujian. Seluruh angka evaluasi, desain *ethics gate*, pemeriksaan hak akses, dan hasil pengujian akhir diverifikasi langsung oleh tim pengembang.
