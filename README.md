# Market Basket Lab — Association Rule Mining (FP-Growth)

Analisis *market basket* menggunakan algoritma **FP-Growth (*Frequent Pattern Growth*)** pada dataset transaksi **Online Retail** (Desember 2010 – Desember 2011) untuk menemukan pola pembelian bersama, peluang *bundling*, dan rekomendasi *cross-selling*.

## Struktur Proyek

```text
market-basket-lab/
├── data/
│   └── Online Retail.csv                # Dataset mentah (di-ignore di git)
├── notebooks/
│   └── association_rules.ipynb          # Notebook lengkap (tereksekusi beserta output & grafik)
├── outputs/
│   ├── cleaning_audit.csv               # Audit trail pembersihan data langkah demi langkah
│   ├── frequent_itemsets_uk.csv         # 414 frequent itemsets (UK, min_support=0.02)
│   ├── association_rules_uk.csv         # 77 association rules (min_confidence=0.50, min_lift=1.2)
│   ├── bidirectional_pairs_uk.csv       # Pasangan produk timbal-balik untuk bundling
│   ├── support_sensitivity_uk.csv       # Analisis sensitivitas min_support
│   ├── benchmark_fpgrowth_vs_apriori.csv# Validasi & perbandingan runtime FP-Growth vs Apriori
│   ├── country_comparison.csv           # Perbandingan pola UK, Germany, France, EIRE
│   └── figures/                         # Grafik PNG (resolusi 150 DPI)
├── src/
│   └── market_basket_lab/
│       ├── __init__.py                  # Export publik & CLI (market-basket-lab)
│       ├── pipeline.py                  # Pipeline loading, cleaning, FP-Growth, rules, rekomendasi
│       └── plots.py                     # Visualisasi Matplotlib & Seaborn
└── tests/
    └── test_pipeline.py                 # Unit test pipeline (unittest)
```

## Cara Menjalankan

Proyek ini dikelola dengan **`uv`** (Python >= 3.13):

```powershell
# 1. Jalankan unit tests
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# 2. Jalankan pipeline FP-Growth end-to-end & simpan artefak CSV + grafik PNG
.\.venv\Scripts\market-basket-lab.exe --save-plots

# 3. Kustomisasi parameter (opsional)
.\.venv\Scripts\market-basket-lab.exe --country "United Kingdom" --min-support 0.02 --min-confidence 0.50 --min-lift 1.2 --save-plots
```

Untuk analisis interaktif lengkap beserta penjelasan, perbandingan multi-`min_support`, dan demo sistem rekomendasi, buka [notebooks/association_rules.ipynb](notebooks/association_rules.ipynb).

## Ringkasan Metodologi & Pembersihan Data

Dari **541.909 baris mentah** (25.900 invoice unik), dilakukan pembersihan terdokumentasi:

| Tahap | Baris Tersisa | Baris Dihapus | Invoice Unik | Deskripsi Unik |
| :--- | ---: | ---: | ---: | ---: |
| Data mentah | 541.909 | 0 | 25.900 | 4.223 |
| Hapus duplikat baris persis | 536.641 | 5.268 | 25.900 | 4.223 |
| Hapus invoice pembatalan/adjustment (`C*`, `A*`) | 527.387 | 9.254 | 22.061 | 4.206 |
| Hapus `Quantity <= 0` | 526.051 | 1.336 | 20.725 | 4.076 |
| Hapus `UnitPrice <= 0` | 524.877 | 1.174 | 19.959 | 4.025 |
| Hapus `Description` kosong & normalisasi spasi | 524.877 | 0 | 19.959 | 4.006 |
| Hapus item non-produk (`POST`, `DOT`, `M`, `gift_*`, dll.) | 522.536 | 2.341 | 19.773 | 3.992 |
| Kanonisasi `Description` per `StockCode` (mode) | 522.536 | 0 | 19.773 | 3.771 |
| Filter negara: **United Kingdom** | **478.870** | 43.666 | **17.901** | **3.765** |

## Temuan Utama (United Kingdom)

Dengan `min_support = 0.02` (minimal 359 invoice), `min_confidence = 0.50`, dan `min_lift = 1.2`:
- **414 frequent itemsets** (termasuk 111 pasangan/triplet) dan **77 association rules**.
- **Validasi algoritma:** Himpunan *frequent itemsets* dan nilai *support* dari **FP-Growth** **100% identik** dengan **Apriori**. Pada `mlxtend 0.25.0`, `apriori(..., low_memory=True)` lebih cepat pada `min_support` moderat (0,030–0,020) karena vektorisasi NumPy, namun selisih menyempit tajam saat `min_support` turun ke `0.010` (rasio waktu FP-Growth / Apriori turun dari ~4× menuju ~1,6×).
- **Pola terkuat berdasarkan Lift:**
  1. `WOODEN HEART CHRISTMAS SCANDINAVIAN` ↔ `WOODEN STAR CHRISTMAS SCANDINAVIAN` — **Lift 27,02×**, Confidence 72–77%, 368 invoice (sangat kuat untuk paket dekorasi Natal).
  2. Klaster **Regency Teacup and Saucer** (Pink, Green, Roses) — **Lift 14,1–17,9×**, Confidence hingga **90,3%** (`Pink + Roses → Green`), 492–700 invoice.
  3. **Spaceboy Lunch Box** ↔ **Dolly Girl Lunch Box** — **Lift 15,56×**, Confidence ~61%, 426 invoice.
  4. Klaster **Charlotte Bag** (Red Retrospot, Pink Polkadot, Strawberry, Woodland, Suki Design) — **Lift 11,7–14,6×**, ideal untuk promo *mix-and-match*.
  5. **Gardeners Kneeling Pad** (`Cup of Tea` ↔ `Keep Calm`) — **Lift 14,38×**, Confidence 60–72%, 541 invoice.
- **Perbandingan Lintas Negara:**
  - **Germany** (443 invoice, `min_support=0.05`): 8 rules, tertinggi `RED RETROSPOT CHARLOTTE BAG → WOODLAND CHARLOTTE BAG` (Lift 6,44×).
  - **France** (382 invoice, `min_support=0.05`): 51 rules, tertinggi `PACK OF 6 SKULL PAPER CUPS → PACK OF 6 SKULL PAPER PLATES` (Lift 13,89×).
  - **EIRE** (282 invoice, `min_support=0.07`): 33 rules, tertinggi `REGENCY TEA PLATE GREEN → REGENCY TEA PLATE ROSES` (Lift 9,43×).
