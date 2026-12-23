# Artefak model

Berkas bobot dibuat oleh sel "10. Artefak model dan dashboard" pada notebook (`models/mlp_retensi.keras` dan `models/mlp_retensi.sha256`).
Setelah menjalankan notebook di Colab, unduh folder `models/` dan `outputs/` lalu salin ke repositori ini.

Untuk menyimpan model yang **terpilih** pada run Anda (bisa GRU, bukan MLP), tambahkan sel berikut setelah Bagian 7:

```python
import hashlib
peta = {"MLP": (mlp, (Xtr, Xva, Xte)), "CNN 1D": (cnn1d, (Str, Sva, Ste)),
        "GRU": (gru, (Str, Sva, Ste)), "Transformer": (transformer, (Str, Sva, Ste))}
if terbaik in peta:
    buat, data = peta[terbaik]
    m_final, _, _, _ = latih(buat, *data, 42)
    nama = terbaik.lower().replace(" ", "")
    m_final.save(f"models/{nama}_retensi.keras")
    print("Tersimpan:", nama, hashlib.sha256(open(f"models/{nama}_retensi.keras", "rb").read()).hexdigest()[:16])
else:
    print("Model terpilih adalah baseline LogReg; simpan dengan joblib.dump(base, 'models/logreg.joblib')")
```
Catatan: bobot model neural dapat sedikit berbeda antar versi TensorFlow dan perangkat.
