# Deploy ke Streamlit Community Cloud (gratis)

## Struktur repository (harus persis seperti ini)
```
bank_marketing_app/
├── app.py
├── requirements.txt
├── bank.csv                 <- dataset Bank Marketing
└── .streamlit/
    └── config.toml          <- tema gelap (WAJIB ikut di-push agar tampilan sama)
```
Folder `.streamlit` diawali titik; pastikan ikut ter-commit.

## Sebelum push
- Edit `ANGGOTA` dan `JUDUL` di bagian atas `app.py` (nama + NIM kelompok).
- Letakkan `bank.csv` (mis. `bank-full.csv` dari UCI, di-rename jadi `bank.csv`).
- Uji lokal: `pip install -r requirements.txt` lalu `streamlit run app.py`.

## Push ke GitHub
```
git init
git add .
git commit -m "first commit"
git branch -M main
git remote add origin https://github.com/<username>/bank_marketing_app.git
git push -u origin main
```
(Buat dulu repository kosong **Public** di github.com -> New repository.)

## Deploy
1. Buka https://share.streamlit.io -> login GitHub.
2. **Create app** -> Deploy a public app from GitHub.
3. Repository: `<username>/bank_marketing_app`, Branch: `main`, Main file path: `app.py`.
4. (Opsional) ganti App URL, lalu **Deploy**.
5. Hasilnya link `https://<nama>.streamlit.app` dengan tampilan seperti desain.

Update: cukup `git add . && git commit -m "update" && git push`.

## Masalah umum
- Tampilan masih terang: `.streamlit/config.toml` belum ter-push.
- Error `st.navigation`: pastikan `streamlit>=1.36` ada di requirements.txt, lalu reboot app.
- Error kolom: dataset harus memiliki kolom `job, marital, education, balance, housing, loan, contact, campaign, previous, poutcome, age` dan target `y`/`deposit`.
