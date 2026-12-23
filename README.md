# Analisis Sentimen Komentar YouTube dengan IndoBERT

Klasifikasi sentimen (positif, netral, negatif) pada komentar YouTube tentang
penampilan Rara Sudirman di Indonesian Idol.

## Alur

1. `python scrape.py` mengambil komentar dari 4 video ke `data/komentar.csv`.
2. Isi kolom `label` secara manual: `positif`, `netral`, atau `negatif`.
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

## Privasi

Data komentar tidak disertakan di repositori. Nama akun tidak disimpan, dan
`@mention` serta tautan dihapus.

## Hasil

Belum ada. Isi setelah pelatihan selesai.
