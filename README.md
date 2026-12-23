# Analisis Sentimen Komentar YouTube dengan IndoBERT

Klasifikasi sentimen (positif, netral, negatif) pada komentar YouTube tentang
penampilan Rara Sudirman di Indonesian Idol.

## Alur

1. `python scrape.py` mengambil komentar dari 4 video ke `data/komentar.csv`.
2. Isi kolom `label`: `positif`, `netral`, atau `negatif`.
3. `python train.py` melatih `indobenchmark/indobert-base-p1` (disarankan di Google Colab dengan GPU).

Di Colab: unggah `train.py`, `requirements.txt`, dan `data/komentar.csv` (tetap di folder `data/`), lalu:

    !pip install -r requirements.txt
    !python train.py

## Pedoman label

| Label | Kriteria |
|---|---|
| positif | pujian atau dukungan terhadap penampilan |
| netral | pertanyaan, informasi, atau tidak menilai penampilan |
| negatif | kritik atau ketidaksukaan terhadap penampilan |

Label awal: 500 komentar acak (125 per video) dilabeli dengan bantuan AI
(Claude) memakai pedoman di atas, belum diverifikasi seluruhnya oleh manusia.
Distribusinya 300 positif, 153 netral, dan 47 negatif (tidak seimbang).

## Privasi

Data komentar tidak disertakan di repositori. Nama akun tidak disimpan, dan
`@mention` serta tautan dihapus.

## Hasil

Dilatih di CPU dengan 500 komentar berlabel (latih 400, validasi 50, uji 50),
4 epoch, batch efektif 16, panjang maksimum 96 token.

Data uji (50 komentar):

| Label | Precision | Recall | F1 | Jumlah |
|---|---|---|---|---|
| negatif | 0,50 | 0,20 | 0,29 | 5 |
| netral | 0,67 | 0,67 | 0,67 | 15 |
| positif | 0,85 | 0,93 | 0,89 | 30 |

Akurasi 0,78 dan macro F1 0,61. Sebagai pembanding, menebak semua "positif"
menghasilkan akurasi 0,60.

Keterbatasan: data uji kecil, kelas negatif hanya 47 dari 500 sehingga sering
terlewat, dan label dibuat dengan bantuan AI.
