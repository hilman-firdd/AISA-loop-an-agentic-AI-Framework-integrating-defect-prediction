# AISQA-Loop — kode eksperimen

Kode ini mengimplementasikan kerangka AISQA-Loop dan seluruh protokol evaluasi pada naskah INFOTEL
(Bagian 3). Setiap skrip menghasilkan berkas hasil mentah, lalu `make_tables.py` mengubahnya menjadi
baris tabel LaTeX untuk mengganti penanda `[XX]` di `main.tex`.

## Status per RQ

| RQ | Skrip | Kebutuhan | Status |
|---|---|---|---|
| RQ1a (PROMISE/NASA MDP) | `experiments/rq1_promise.py` | numpy, pandas, scipy, scikit-learn | **Sudah dijalankan**, hasil di `results/rq1/` |
| RQ1b + RQ2 (Defects4J) | `experiments/run_defects4j.py` | Defects4J, Java 11, API LLM, PyTorch + CodeBERT (atau `--dpa metric`) | **Sudah dijalankan** (Lang; LLM lokal qwen2.5-coder:7b, DPA kode). Run yang dilaporkan: `results/d4j_matched` (B5, A1, A2, FULL; 5 seed × 27 bug; `--matched-warmup --save-scores`; 6–9 Des 2026; satu `code_hash` 5cbbb0c81c5ccd0c; 6 kali resume) ditambah B2 dan B3 dari `results/d4j`. Gabungannya ada di `results/d4j_combined`, hasil analisisnya di `results/d4j_matched_analysis` (`experiments/analyze_d4j.py`). `results/d4j` (tiap arm men-fit DPA sendiri) bersifat eksploratif; tabel lamanya di `results/tables.tex`. Baca bagian 5 sebelum melaporkan. |
| RQ3 + RQ4 (mikroservis) | `experiments/run_microservices.py` | repositori sistem, Maven + JaCoCo, API LLM | Perlu dijalankan di mesin Anda |
| Uji asap (*smoke test*) | `experiments/run_simulated.py`, `tests/test_core.py` | numpy, scikit-learn | Lulus. **Angka sintetis, jangan dilaporkan.** |

## Struktur

```
aisqa/
  data/promise.py        loader ARFF NASA MDP + pembersihan duplikat/inkonsisten
  dpa/metric_dpa.py      DPA varian metrik (MLP) + baseline LR, NB, RF
  dpa/online.py          DPA metrik online (fallback ringan)
  dpa/code_dpa.py        DPA tingkat kode: AST-GAT + CodeBERT + BiLSTM (PyTorch)
  agents/tga.py          Test Generation Agent (sadar-eksekusi)
  agents/roa.py          Review & Optimization Agent (patch/regenerate/discard/escalate)
  agents/coordinator.py  Koordinator PPO (NumPy) + koordinator statis (B3)
  agents/prioritizer.py  Baseline B4: prioritisasi tes berbasis RL
  runners/defects4j.py   EEA untuk Defects4J (kompilasi, eksekusi, rerun flaky, coverage, konfirmasi)
  runners/maven.py       EEA untuk mikroservis Maven + JaCoCo (replay defek historis)
  runners/simulated.py   SUT simulasi khusus uji asap
  loop.py                Algoritma 1 + konfigurasi B2, B3, A1, A2, FULL
  stats.py               Wilcoxon, Holm, A12, Kaplan-Meier, log-rank, McNemar, Cohen's kappa
experiments/             skrip per RQ + make_tables.py
results/rq1/             hasil nyata RQ1a
```

## 1. RQ1a — sudah dijalankan

Data: NASA MDP versi bersih D'' (Shepperd dkk., 2013) dari mirror
<https://github.com/klainfo/NASADefectDataset> (`CleanedData/MDP/D''`), disalin ke `data/nasa_mdp_Dpp/`.

```bash
python experiments/rq1_promise.py --data-dir data/nasa_mdp_Dpp --out results/rq1
```

Protokol: 10-fold bertingkat diulang 10 kali (seed 42), oversampling hanya di fold latih,
Wilcoxon berpasangan + Holm per dataset, efek A12. Waktu sekitar 8 menit di 2 CPU.

## 2. RQ1b + RQ2 — Defects4J

```bash
pip install -r requirements.txt
git clone https://github.com/rjust/defects4j && cd defects4j && cpanm --installdeps . && ./init.sh
export PATH=$PATH:$(pwd)/framework/bin

export AISQA_LLM_PROVIDER=openai          # atau anthropic
export AISQA_LLM_MODEL=<nama-model-dan-versi-yang-dipin>
export OPENAI_API_KEY=...                 # atau ANTHROPIC_API_KEY
python experiments/run_defects4j.py --project Lang --bugs 1-40 --warmup 10 \
    --configs B2 B3 A1 A2 FULL --seeds 0 1 2 3 4 --dpa code --out results/d4j
```

* `--dpa metric` memakai DPA metrik bila PyTorch/CodeBERT tidak tersedia; laporkan pilihan ini di naskah.
* Urutan kronologis: skrip mengasumsikan id bug lebih besar = lebih lama. Cek dengan
  `defects4j info -p Lang -b 1`; gunakan `--order asc` bila sebaliknya.
* Biaya: setiap konfigurasi × bug × seed memakai sampai `--budget` (bawaan 30) panggilan LLM.
  Untuk 30 bug × 5 konfigurasi × 5 seed ≈ 22.500 panggilan. Coba dulu dengan `--bugs 1-12 --warmup 4 --seeds 0`.
* Model yang mungkin sudah "melihat" Defects4J saat pra-latih: laporkan terpisah bug yang lebih baru
  dari batas data model (lihat threats to validity).

## 3. RQ3 + RQ4 — mikroservis

1. Salin `configs/microservice_example.json` untuk setiap sistem; isi `repo`, perintah Maven, dan daftar
   `defects` (commit perbaikan dari issue tracker). Versi buggy = induk commit perbaikan.
2. Pastikan plugin JaCoCo aktif di `pom.xml` dan dependensi sudah ada di cache Maven (`-o`).
3. Jalankan:
   ```bash
   python experiments/run_microservices.py --config configs/orders.json --configs B1 B3 B4 FULL --out results/ms
   ```
4. RQ4: isi kolom `rater1` dan `rater2` (`accept` atau `modify`) di `results/ms/*_decisions_for_review.csv`
   oleh dua peninjau independen.

## 4. Mengisi naskah

```bash
python experiments/make_tables.py --results results > results/tables.tex
```

Salin baris yang dihasilkan ke tabel yang sesuai di `main.tex`. Komentar `% H2`, `% H3`, `% H4` berisi
nilai p dan ukuran efek untuk paragraf hasil.

## 5. Threats to validity: catatan run Defects4J

Ada dua run Defects4J (Lang, LLM lokal qwen2.5-coder:7b, DPA kode).

**Run yang dilaporkan: `results/d4j_matched`.** Konfigurasi B5, A1, A2 dan FULL; 5 seed × 27 bug; dijalankan
dengan `--matched-warmup --save-scores` (satu DPA di-fit per seed, lalu B5/A1/A2/FULL memakai salinan
independen sehingga semua arm mulai dari keadaan model yang sama), 6–9 Des 2026 (pengaturan lengkap di
`results/d4j_matched/run_manifest.json`). Run dihentikan dan dilanjutkan 6 kali lewat checkpoint
(`run_manifest_resume_*.json`); siklus yang terpotong diulang dari awal. Seluruh 945 record membawa satu
`code_hash`, 5cbbb0c81c5ccd0c, dan tidak ada patch yang diterapkan selama run. Baseline B2 dan B3 diambil dari
`results/d4j` (270 record). Gabungannya ada di `results/d4j_combined` (1.215 record) dan analisisnya di
`results/d4j_matched_analysis/` (`stat_tests.csv`, `summary.json`, `tables_d4j.tex`), dibuat dengan
`python experiments/analyze_d4j.py --results results/d4j_combined --out results/d4j_matched_analysis`.

**Run eksploratif: `results/d4j`** (29 Nov–5 Des 2026 pukul 18:43; pengaturan di `results/d4j/run_manifest.json`).
Di run ini tiap arm men-fit DPA-nya sendiri. Kontrol A1 vs B5 (keduanya DPA offline yang sama, di-fit terpisah)
menunjukkan selisih AUC 0,173 (17 bug naik, 6 turun, p mentah = 0,0005; dihitung ulang dengan
`analyze_d4j.py`, lihat juga `RERUN_PLAN.md`). Variasi *warm-start* saja sudah sebesar perbedaan antar-arm
mana pun, sehingga efek online update tidak bisa dibaca dari run ini. Itulah alasan `--matched-warmup`
dibuat. Pada run matched kontrol yang sama memberi selisih 0 (AUC 23 bug dan akurasi 27 bug seluruhnya seri;
`control_A1_vs_B5` di `summary.json`). Run eksploratif berisi 1.215 record (675 RQ2 dan 540 RQ1b),
5 seed × 27 bug × 5 konfigurasi, tanpa duplikat. Perbaikan implementasi yang dilakukan sebelum dan selama run
dicatat di `patches/README.md` (0001–0007; 0004–0007 diterapkan setelah hash kode di manifest dibuat).
Run ini juga dihentikan dan dilanjutkan beberapa kali lewat checkpoint; tidak ada record ganda di berkas akhir.
Butir di bawah yang berasal dari run ini diberi tanda *(eksploratif)*. Angka dari diagnosis terpisah (butir
*dead ReLU* dan selisih bobot DPA) tidak dihitung ulang untuk run akhir dan diberi tanda.

**Dua hash kode yang berbeda.** `code_sha256_16` di `run_manifest.json` (nilai `ab9e59366cba8d31`) dihitung
oleh `scripts/run_d4j_docker.sh` pada saat launcher berjalan: `shasum` dari daftar `shasum` semua `.py` di
`aisqa/` dan `experiments/`. Nilai ini hanya dipakai untuk peringatan saat resume. `code_hash` di tiap record
(nilai `5cbbb0c81c5ccd0c`) dihitung oleh `experiments/common.py::code_hash()`: SHA-256 dari path dan isi
semua `.py` di `aisqa/` dan `experiments/*.py`. Algoritmanya berbeda, jadi nilainya berbeda walaupun kodenya
sama (menghitung ulang rumus launcher pada kode saat ini memberi `ab9e59366cba8d31` lagi). Untuk memetakan
record ke kode, pakai `code_hash`.

**B2 dan B3 tidak punya `code_hash`.** Keduanya berasal dari `results/d4j`, yang dibuat sebelum field itu ada.
Kode `aisqa/` tidak berubah antara commit c12feeb (snapshot run eksploratif) dan HEAD
(`git diff c12feeb HEAD -- aisqa` kosong). Folder `experiments/` berubah (lima berkas `.py`: `analyze_d4j.py`,
`common.py`, `make_tables.py`, `nasa_corrected_t.py`, `run_defects4j.py`; di driver berupa flag baru yang
nonaktif secara bawaan serta pencatatan `code_hash`), sehingga 5cbbb0c81c5ccd0c tidak identik dengan kode yang
menghasilkan B2 dan B3. B2 dan B3 juga berasal dari run yang berbeda dari B5/A1/A2/FULL, jadi perbandingan
FULL dengan keduanya tidak berpasangan dalam satu run.

**Hasil run matched** (`results/d4j_matched_analysis/`; semua angka dari `stat_tests.csv` dan `summary.json`)

- **AUC DPA sekitar 0,48 pada semua arm.** AUC rata-rata per bug (23 dari 27 bug terdefinisi): B5, A1 dan
  AISQA-Loop 0,4832, A2 0,4767. Selisih AISQA-Loop dikurangi B5 adalah 0 (seluruh 23 bug seri; p Holm = 1,0).
- **Prediksi konstan pada seed 1 dan 2 di semua arm.** Recall dan FPR bernilai 0 pada kedua seed itu untuk
  B5, A1, A2 dan AISQA-Loop: 8 dari 20 seri konfigurasi × seed (`constant_prediction_series`).
- **Online update hampir tidak aktif.** AISQA-Loop hanya melakukan 1 *retrain* dari 4.050 langkah (Lang-12,
  seed 3; `retrain_steps_full` dan `total_steps_full`). Akibatnya A1 dan AISQA-Loop hampir identik pada metrik
  prediksi (akurasi 0,6645 vs 0,6661; 24 dari 27 bug seri).
- **H1 dan H2 tidak terpenuhi.** Cakupan AISQA-Loop 36,1 vs B2 33,9 (selisih +2,16 pp; median selisih 0,22;
  14 bug menang, 13 kalah; p Holm = 1,0; bootstrap 95% [−5,88; 11,38]). Tanpa bug dengan selisih terbesar rata-rata
  selisihnya −0,66. Deteksi terkonfirmasi AISQA-Loop: 1 dari 135 siklus.

**Validitas internal**

- **DPA bisa kolaps menjadi skor konstan** *(eksploratif)*. Pada seed 0, DPA konfigurasi A2 memberi skor 0,617 untuk semua
  method. Pada method yang diperiksa, 0 dari 128 unit ReLU di *head* aktif (*dead ReLU*). Pelatihan ulang
  dari nol dengan seed yang sama juga kolaps, jadi penyebabnya ada di pelatihan, bukan di checkpoint/resume.
  Dugaan pemicunya adalah data *warm-up* yang sangat timpang: 15 method defektif dari 1.115 (1,3%), sehingga
  `pos_weight` di `CodeDPA._train` sekitar 73. Pada konfigurasi yang kolaps, prioritisasi berbasis risiko
  praktis tidak berfungsi. (Diagnosis terpisah pada seed 0; jumlah DPA yang kolaps per konfigurasi dan seed
  tidak dihitung ulang untuk run akhir karena skor DPA tidak disimpan di `Lang.jsonl`. Pakai MCC = 0 di
  bawah sebagai penanda tidak langsung.)
- **Prediksi DPA hampir acak pada ambang 0,5** *(eksploratif)*. MCC bernilai tepat 0 pada **364 dari 540 record RQ1b
  (67%)**: A1 59/135, A2 79/135, AISQA-Loop 91/135, dan B5 (DPA offline) **135/135**. DPA umumnya memprediksi
  semua method negatif atau semua positif. MCC rata-rata per konfigurasi hanya 0,047 (A1), −0,020 (A2),
  0,034 (AISQA-Loop) dan 0,000 (B5). AUC (dihitung pada 115 dari 135 record per konfigurasi) rata-rata 0,646
  (A1), 0,514 (A2), 0,657 (AISQA-Loop) dan 0,473 (B5), dengan rentang 0,0–1,0 antar bug karena tiap bug hanya
  punya sedikit method defektif. Jadi kemampuan DPA memisahkan method defektif jauh lebih lemah daripada
  yang tersirat oleh akurasi, dan B5 tidak lebih baik daripada acak. Laporkan AUC di samping metrik berambang.
- **Pelatihan DPA tidak bit-identik antarproses.** Dengan seed yang sama, bobot DPA di checkpoint run dan
  bobot hasil pelatihan ulang berbeda hingga 0,075 (selisih absolut maksimum). Kemungkinan penyebabnya adalah
  kernel PyTorch CPU yang multi-thread (`TORCH_THREADS=3`). Perilaku kualitatifnya sama (A2 seed 0 tetap
  kolaps), tetapi angka per seed tidak bisa direproduksi persis.
- **LLM lokal tidak sepenuhnya deterministik.** Walaupun temperature 0, Ollama melayani lima seed sekaligus
  (5 slot), dan *batching* bisa membuat prompt yang sama menghasilkan keluaran berbeda. Bobot PPO yang
  tersimpan berbeda ≤1e-8 antara dua run identik (non-determinisme float NumPy).
- **Output LLM dibatasi 4096 token** (`AISQA_LLM_MAX_TOKENS`, sama dengan batas klien Anthropic). Tanpa batas
  ini, Ollama dengan `--context-shift` bisa terus menghasilkan token tanpa henti. Tes yang lebih panjang dari
  4096 token terpotong dan menjadi invalid.
- **Satu proses per seed.** Driver `scripts/run_d4j_docker.sh` menjalankan tiap seed di proses terpisah,
  sedangkan perintah di bagian 2 menjalankan semua seed dalam satu proses. Akibatnya penghitung nama kelas
  tes (`AisqaGenTestN`, yang muncul di prompt) mulai dari 0 di setiap seed.

**Validitas konstruk**

- **Valid ratio tidak setara antarkonfigurasi** *(eksploratif)*. Porsi langkah yang dipakai untuk *repair*: A1 48,3%,
  A2 44,1%, AISQA-Loop 51,0%, B3 29,1% dan B2 0% (dihitung dari `action_freq`). Setiap perbaikan yang tetap
  gagal dihitung sebagai tes invalid tambahan, sehingga valid ratio konfigurasi dengan repair lebih rendah
  secara struktural. Secara keseluruhan 48,0% tes (9.721 dari 20.243) berstatus invalid. Pertimbangkan juga
  melaporkan valid ratio untuk tes baru saja (*explore*).
- **Tes "failing" belum tentu menemukan defek** *(eksploratif)*. 31,0% tes (6.280 dari 20.243) gagal di versi buggy, tetapi
  hanya **17 siklus** (10 pasangan seed–bug) yang menghasilkan deteksi terkonfirmasi (gagal di buggy dan lolos
  di fixed): A1 1, A2 6, AISQA-Loop 1, B2 9 dan B3 0. Hanya tiga bug yang pernah terdeteksi: Lang-12, Lang-19
  dan Lang-29. Deteksi A2 dan B2 hampir seluruhnya berasal dari Lang-12 dan Lang-19; Lang-19 terdeteksi di
  kelima seed oleh A2 dan B2. Dengan hanya tiga bug, perbedaan antarkonfigurasi pada metrik deteksi rapuh.
  Sisa tes gagal kemungkinan besar oracle LLM yang salah.
- **Hasil akhir tidak menunjukkan keunggulan yang signifikan bagi AISQA-Loop pada run ini** *(eksploratif; hasil run matched ada di atas)*. Uji H2
  (cakupan AISQA-Loop dikurangi B2, berpasangan per bug dan seed) memberi selisih +5,43 pp, Wilcoxon
  p = 0,3801, A12 = 0,555, yaitu tidak signifikan (`results/tables.tex`). Pada tabel RQ2 yang sama B2 (satu
  kali panggilan LLM, tanpa DPA) memiliki valid ratio tertinggi (58,3 dibanding 46,3 untuk AISQA-Loop) dan
  median deteksi per seed tertinggi (2 dibanding 0). Kolom deteksi di tabel adalah median per seed dari jumlah
  bug terdeteksi, sehingga berbeda dari hitungan total siklus di atas. Laporkan apa adanya dan jangan mengubah
  protokol atau konfigurasi untuk memperbaiki angka ini.
- **Seed hampir tidak berpengaruh pada B2, dan sebagian pada B3** *(eksploratif; B2 dan B3 berasal dari run ini)*, karena temperature 0 dan keduanya tidak
  punya komponen acak. Lima seed B2 praktis setara dengan satu sampel per bug; perhitungkan ini dalam uji
  statistik berpasangan. Ini juga menggelembungkan hitungan deteksi B2 (9 siklus berasal dari hanya dua bug).

**Validitas eksternal**

- Hanya satu proyek (Lang). Ada 37 bug aktif di rentang 1–40, karena bug 2, 18 dan 25 berstatus *deprecated*
  di Defects4J v3.0.1. Setelah *warm-up* 10 bug, tersisa 27 bug evaluasi, bukan 30 seperti perkiraan di
  bagian 2.
- Hanya satu LLM lokal kecil (qwen2.5-coder:7b; digest dan parameternya ada di manifest). Hasil bisa berbeda
  untuk model yang lebih besar atau model API.
- commons-lang versi ini dikompilasi dengan `-source 6`, sehingga tes LLM yang memakai fitur Java 7 ke atas
  (misalnya *diamond operator*) menjadi invalid.
- *(eksploratif)* AUC tidak terdefinisi pada bug 4, 19, 23 dan 28, sehingga bug ini tidak ikut dalam rata-rata AUC (115 dari
  135 record per konfigurasi; di run matched AUC terdefinisi pada 23 dari 27 bug). Untuk bug 28 penyebabnya sudah diperiksa: semua method kelas yang diubah
  bersifat defektif. Penyebab pada tiga bug lain belum diperiksa.
- RQ3 dan RQ4 (mikroservis) belum dijalankan; keduanya membutuhkan repositori dan konfigurasi sistem Anda.
- Kemungkinan kontaminasi data pra-latih model: lihat catatan di bagian 2.

## Uji

```bash
python tests/test_core.py
python experiments/run_simulated.py --cycles 40 --out results/smoke   # sintetis, hanya untuk cek kode
```

`aisqa/dpa/code_dpa.py`, `runners/defects4j.py`, dan `runners/maven.py` **belum bisa dieksekusi** di
lingkungan penulisan (tanpa PyTorch, Defects4J, Maven online). Jalankan satu bug terlebih dahulu dan
periksa log sebelum menjalankan eksperimen penuh.
