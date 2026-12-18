# A (RQ2) ilerleme notu

Son güncelleme: 2026-12-18 ~09:15 (UTC+3). Dal: `alara/dev` (çalışma ağacı, **commit yok**).
Sorumlu: A = Zeynep Kurt. Kapsam: geçmiş / kişiselleştirme (RQ2). RQ1 (B) ve RQ3 (C) yeniden yapılmadı.

## Kurallar (değişmez)

- Bölme: train ≤ 2020-09-08, val 2020-09-09–15, test 2020-09-16–22.
- **Test haftası skorlanmıyor ve `--final` çalıştırılmıyor.** Yükleyici test satırlarını sayıp loglamadan atıyor.
- `configs/split_report.txt` yeniden üretilmedi, üretilmeyecek.
- Soğuk ürün = uygun pencerede 0 alım (`cold_item_max_train_purchases=0`). Soğuk kullanıcı kuralı `zero_fit_purchases`.
- 20 deneme/model (seed-42 örnekleme), seçim ölçütü MAP@12, 5 tohum (42–46) yalnızca kazanan ayarda.
- Ana K = 12; 10 ve 20 aynı top-20 listesinden. Kapsama = 105.542 ürün üzerinden. Gini sıfır görünürlüklü ürünleri sayıyor.
- Sınırlama: veri 2020-09-22'de bitiyor; "dokunulmamış hafta" yok. Test haftası ifşa edilmiş, açıkça yazılmalı.

## Biten

| Parça | Durum |
|---|---|
| Doğrulama-only yükleyici (`src/data/transactions.py`) | Bitti, testli |
| Metrikler: MAP/Recall @10/12/20, kapsama, Gini, soğuk/sıcak dilim | Bitti |
| `score()`: popularity, repurchase, ALS, BPR, VBPR | Bitti |
| VBPR (`src/models/vbpr.py`, FashionCLIP, GPU) | Bitti, koşu sürüyor |
| Demo cascade (`src/models/hybrid.py`, `scripts/hybrid_demo.py`) | Kod hazır, **henüz çalıştırılmadı** |
| FashionCLIP vektörleri (Kaggle, sha256 doğrulandı) | `data/hm_vectors/hm_vectors/` |
| Birim testleri | 52 geçti (VBPR düzeltmesinden önce); son değişiklikten sonra tam paket yeniden koşulmadı |

## Doğrulama tablosu (tam veri, val haftası, MAP@12, 5 tohum)

Dosyalar: `outputs/rq2_validation/baseline_map12.tsv`, `baseline_metrics.tsv`, `baseline_cold.tsv`, `baseline_results.json`.

| Model | MAP@12 | Notlar |
|---|---|---|
| **repurchase** (pencere 3) | **0,02419** | Referans (en iyi baseline) |
| ALS (128 f, 10 it, reg 1,0, α 20) | 0,00917 ± 0,00008 | |
| popularity (pencere 14) | 0,00700 | |
| BPR (128 f, 150 it, reg 0,001) | 0,00488 ± 0,00004 | |
| VBPR (64 f, görsel rank 64, lr 0,01, reg 0,01, 100 it) | 0,00460 ± 0,00009 | 20 denemenin en iyisi (tek tohum) 0,00475; 5 tohum ortalaması 0,00460. Referansın 0,01959 altında |

Soğuk ürün MAP@12 = 0 popularity/repurchase/ALS/BPR için (bu modeller fit penceresinde hiç alınmamış ürünü öneremez). VBPR görsel vektörle soğuk ürünü skorlayabilir, ama onun soğuk-ürün MAP'i de tam 0 (5 tohumun hepsi). Gerçek sonuç, düzeltilmedi. VBPR kapsama@10 0,112 (BPR 0,460, repurchase 0,456), Gini@10 0,993. n_users=72.019, soğuk-ürün kullanıcı 8.418, soğuk kullanıcı 5.395.

## Şu an çalışan iş

- VBPR kampanyası **bitti** (18 Aralık 22:46): 20 deneme + kazananın 5 tohumu (42–46), `VBPR_DONE`, çıkış kodu 0. Toplam süre ≈ 11,5 saat (ısı kısılması hızı 23–50 sn/epoch arasında değiştirdi).
- Checkpoint: `outputs/rq2_validation/vbpr_trials.json`.
- VBPR demo cascade bitti: `demo_cascade_vbpr.json` (tam yükleme + GPU, stand-in aday listesi, sokak fotoğrafı değil). Ağırlıklı toplam modu: `hybrid_demo.py --mode weighted --alpha 0.5` (`demo_weighted_repurchase_a05.json`).
- Tam test paketi: **58 geçti**. Rapor yeniden üretildi: `rq2_validation_report.md`.
- **A işleri bitti.** Kalan: commit (istenirse), gerçek sokak fotoğrafı JSON'u geldiğinde demoyu onunla yeniden çalıştırmak.
- GPU: RTX 3050 4 GB, CUDA 12.6 torch `D:\2627RS\.pydeps-cu`. `run_vbpr.py` yolu otomatik ekliyor.
- **Bilgisayarı kapatma/uyutma = koşu ölür.** Ara boyunca açık tut. Çökerse aynı komut checkpoint'ten devam eder:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File D:\2627RS\tmp\run_vbpr_until_done.ps1
```

Başka 31 milyon satırlık Python süreci başlatma (RAM yetmiyor).

## Bu oturumda bulunan ve düzeltilen hatalar

- Yükleme bellek hatası → parçalı okuma + `gc` (yükleyici).
- ALS/BPR'de eğitimde olmayan müşteri kategorisi soğuk kullanıcıyı "tanıdık" gösteriyordu → `remove_unused_categories()` (ALS soğuk-kullanıcı MAP 0,00003 → 0,00639).
- ALS/BPR tek çekirdekte kalıyordu → `num_threads=8`.
- VBPR 1. sürüm: toplam güncelleme patladı. 2. sürüm: batch ortalaması öğrenmeyi sıfırladı (hepsi ≈0,0005). **Geçersiz 11 deneme** `vbpr_trials_invalid_mean_update.json` içinde, tabloda yok.
- Güncel kural: her satır, batch içindeki kendi katkılarının ortalamasıyla güncelleniyor (`_count_scale_*`). Küçük veride popularity'ye denk çıktı.
- Eski VBPR koşusu `run_baselines.py` filtresine takılmadı ve checkpoint'i bir kez kirletti; silindi.

## Paralel yapılanlar (VBPR koşarken, 2026-12-18 öğleden sonra)

- Tam test paketi: 52 geçti; ayrıca `test_vbpr_learns_a_planted_preference` eklendi (geçti).
- `scripts/make_rq2_report.py` → `outputs/rq2_validation/rq2_validation_report.md` (JSON'dan; VBPR bitince yeniden çalıştır). Test-week verisi okumaz, `--final` sonuçlarını reddeder.
- Demo cascade (hafif, düşük RAM): `hybrid_demo.py --light --params-from baseline_results.json`.
  - Girdi: `demo_candidates_standin.json` (**sokak fotoğrafı değil**, kat. komşusu yedeği, tohum 0108775015).
  - Çıktı: `demo_cascade_repurchase.json`, `demo_cascade_popularity.json`. VBPR demosu model fit'i gerektirir, koşu bitince tam yükleme ile yapılır.
- VBPR 11:12'de dışarıdan kapandı; checkpoint (9 deneme) korundu, 10. denemeden devam edildi.

## Sırada (uyanınca)

1. VBPR bitince `outputs/rq2_validation/baseline_map12.tsv` içinde `vbpr` satırı + `reference_model` / `vbpr_minus_reference_map@12` doğrula.
2. `baseline_cold.tsv` ile soğuk tablo (VBPR'nin soğuk ürün MAP'i sıfırdan büyük mü).
3. Demo cascade (soğuk / sıcak / repurchase kullanıcı, `outputs/rq2_validation/demo_users.json`):
   - Gerçek sokak fotoğrafı JSON'u yok. Yedek: `scripts/make_catalogue_neighbour_candidates.py` ("sokak fotoğrafı değil" etiketli) → `scripts/hybrid_demo.py`.
4. `python -m pytest -q` tam paket (VBPR/`tuning`/`run_baselines` değişikliklerinden sonra).
5. Özet raporu: VBPR'nin repurchase'i geçmediği dürüstçe yazılacak; soğuk-ürün sıfırı gerçek sonuç, düzeltilmeyecek.
6. İstenirse commit (şu an hiçbir şey commit'lenmedi).

## Dosyalar (değişen / yeni, commit'siz)

Yeni: `src/data/transactions.py`, `src/models/{vbpr,visual,hybrid}.py`, `scripts/{run_vbpr,hybrid_demo,make_catalogue_neighbour_candidates}.py`, `configs/vbpr_grid.json`, `tests/test_rq2_remaining.py`.
Değişen: `configs/default.yaml`, `scripts/{run_baselines,hm_split_explore}.py`, `src/eval/{metrics,ranking}.py`, `src/models/{popularity,repurchase,matrix_factorization,tuning,__init__}.py`, `tests/test_models.py`, `.gitignore`.
Ana protokol dosyaları `origin/main`'den alındı (split config, `split.py`, `tuning.py` örnekleyici, P4 `filter_already_liked_items=False`).
