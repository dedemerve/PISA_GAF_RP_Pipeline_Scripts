# Son denetim raporu — 2026-12-18

Bu klasördeki `main_FINAL.tex` / `main_FINAL.pdf`, `/Users/mrved/Downloads/main-2.tex` üzerinde yapılan son revizyonun teslim kopyasıdır (aynı içerik; orijinal Downloads dosyası da güncellendi). Derleme `sn-jnl.cls` + `sn-apacite.bst` + `references.bib` ile Tectonic 0.17 kullanılarak doğrulandı (hatasız, 25 sayfa).

## 1. Ne değişti (bu oturumda)

1. **"Five stages of increasing rigor" ifadesi düzeltildi** (Method, §Models and Evaluation). Eski cümle önceden-planlanmış, doğrusal bir tasarım izlenimi veriyordu; bu, metnin başka yerlerinde defalarca vurgulanan gerçek keşifsel/kronolojik süreçle (sonuçlar görüldükten sonra seçilen analizler) çelişiyordu. Yeni metin, beş aşamanın gerçekte çalıştırılma sırasını ve her aşamanın bir öncekinin bıraktığı soruyu nasıl açtığını belirtiyor; "preregistered design" izlenimini açıkça reddediyor.
2. **Eğitim-katı-türetilmiş eşikle gerçek yeniden eğitim eklendi** (denetim maddesi 5b). Önceden sadece etiket kararlılığı kontrol edilmişti (41/8.000 bayrak değişimi), modeller yeniden eğitilmemişti. Bu oturumda `11_foldcutoff_retrain.py` yazılıp çalıştırıldı: aynı 8.000 öğrenci, aynı 5 dış kat, aynı mimari/eğitim ayarları, ama her katın eşiği yalnızca o katın 6.400 eğitim öğrencisinden hesaplanarak. Sonuç metne eklendi (§Exploratory retraining and audit results): lojistik taban çizgilerinde ihmal edilebilir fark (AUC'de ≤.001), CNN'lerde −.012 ile +.007 arası AUC kayması (CNN-B en çok düştü: .866→.854). Tohumlar bu karşılaştırma için sabitlenmediğinden, bu farkın tamamen eşik-popülasyonu seçimine mi yoksa olağan CNN eğitim değişkenliğine mi ait olduğu ayrıştırılamıyor; metin bunu açıkça söylüyor.
3. **Kaynakça yeniden inşa edildi** (aşağıda ayrıntılı, bkz. §3).
4. Dil/klişe taraması (`dehumanize-ai-style`, akademik mod) yapıldı: metinde kalıp AI ifadesi, em-dash istismarı veya şişirilmiş kelime bulunmadı — metin zaten önceki denetim turlarından dolayı sade ve kanıta bağlıydı. Yeni eklenen paragraf da aynı üslupla yazıldı.

## 2. Doğrulanan sayısal iddialar (kod/çıktıdan yeniden hesaplanarak)

Aşağıdaki iddiaların HEPSİ, ilgili kayıtlı çıktı dosyasından yeniden hesaplanarak ya da doğrudan dosyadan okunarak teyit edildi; hiçbiri yalnızca metinde yazdığı için doğru sayılmadı.

| İddia | Kaynak | Yeniden hesaplanan değer | Metindeki yer | Durum |
|---|---|---|---|---|
| 613.744 kayıt, 21.859 (%3.56) hariç, 591.885 analitik popülasyon | aritmetik (613744−591885) | 21.859 / %3,56 | §Method, Data | ✓ doğrulandı |
| Orijinal etiket: 107.990 pozitif (%18,25) tam popülasyonda; 1.460/8.000 örneklemde | `label_rebuild.json` | birebir eşleşiyor | §Method, §Results | ✓ doğrulandı |
| Alternatif etiketler (capped/median): 103.929 (%17,56) / 86.381 (%14,59); örneklemde 65 / 317 öğrenci değişti | `label_rebuild.json` | birebir eşleşiyor | §5.6, §5.7 | ✓ doğrulandı |
| Eğitim-katı eşiği: 41/8.000 bayrak değişimi | `fold_cutoff_sensitivity.json` | 41 | §5.6 | ✓ doğrulandı |
| Kümeleme κ: GAF pad .064, RP pad −.017, GAF nopad .040, RP nopad −.004 | `bigN_results_layers12.json` | birebir eşleşiyor | Tablo 1 | ✓ doğrulandı |
| Lojistik regresyon tablosu (κ ve AUC, pad/fold-wise ve nopad/orijinal, tüm satırlar) | `bigN_foldwise_results.json`, `bigN_results_layers12.json` | birebir eşleşiyor | Tablo 2 | ✓ doğrulandı |
| CNN tablosu: κ (.462/.460/.438), AUC (.865/.869/.857), ΔAUC + CI + p | `bigN_foldwise_bonferroni_results.json` | birebir eşleşiyor | Tablo 3 | ✓ doğrulandı |
| Taban çizgisi duyarlılık kontrolü (5- ve 7-özellikli, CNN-B'ye karşı ΔAUC+CI+p) | `partA3_baseline_vs_cnnB_bootstrap.json` | birebir eşleşiyor (işaret çevrilmiş) | Tablo 4 | ✓ doğrulandı |
| Yeniden eğitim tablosu: 3 etiket × 6 model, tüm AUC/κ/duyarlılık/özgüllük/Brier (18 satır) | `retraining_metrics.csv` | 18 satırın tamamı birebir eşleşiyor | Tablo 5 | ✓ doğrulandı |
| Görüntüsüz HGB karşılaştırıcısı: AUC .980/.978/.976 | `raw_tt_tree_metrics.csv` | birebir eşleşiyor | Tablo 6 | ✓ doğrulandı |
| Standardizasyon ablasyonu (global vs fold-wise, 3 CNN) | `standardization_ablation.json` | birebir eşleşiyor | §5.6 | ✓ doğrulandı |
| Beş aynı-popülasyon çekilişinde CNN-C her zaman birinci, avantaj .043–.068 | `replication_outputs/replication_summary.json` | birebir eşleşiyor (min .0434, maks .0677) | §5.6 | ✓ doğrulandı |
| EFFORT1: tam popülasyon ort. 7,37/7,82, ρ=−,0507; örneklem 7,44/7,80, ρ=−,0332, p=,0060, n=6.865/1.150 | `effort_preflight.json` | birebir eşleşiyor | §5.5, §5.6 | ✓ doğrulandı (ayrıca bağımsız `01_preflight_effort.py` ile çapraz kontrol edildi) |
| Ülkeye göre merkezlenmiş etki farkı −0,463 (örneklem) | `effort_preflight.json` | birebir eşleşiyor | §5.6 | ✓ doğrulandı |
| Trend madde kapsamı: 66 aday madde, medyan eksik oranı %88,8 (tüm havuz) / %87,9 (trend alt kümesi) | `trend_tt_names.json` + ham `tt_masked_keep.npy`'dan bağımsız yeniden hesap | %88,76 / %87,88 → metinle eşleşiyor | §5.7 | ✓ doğrulandı (bağımsız yeniden hesaplandı) |
| Ağırlıklı OOF tanılayıcı: ΔAUC +.025/+.012/−.005; BRR-Fay CI'leri | `weighted_oof_diagnostic.json` | birebir eşleşiyor (üç mimari de) | §5.6 | ✓ doğrulandı |
| Tam popülasyonda ağırlıklı yaygınlık %14,6; N=8.000 örneklemde %15,8 | `partC_weights_clustering_results.json` (örneklem) + bağımsız hesap (tam popülasyon) | %14,60 / %15,85→%15,8 | §Limitations | ✓ doğrulandı (tam popülasyon değeri bu oturumda sıfırdan `W_FSTUWT` ile bağımsız hesaplandı) |
| Pilot (N=1.500): 276 pozitif/1.224 negatif; taban AUC .8314, CNN AUC .8382; ortalama-kat κ .369/.354; bootstrap CI [−.025,.040], p≈.69 | `oof_y.npy`, `oof_baseline_proba.npy`, `oof_gafcnn_proba.npy`, `cnn_results.json` | tüm değerler birebir/yakın eşleşiyor (bootstrap CI ve κ bu oturumda `pipeline7_bootstrap.py`'nin tam prosedürüyle bağımsız olarak yeniden üretildi) | Ek B | ✓ doğrulandı |
| Pilot–ana örneklem örtüşmesi: 21 öğrenci | `ids_sample.npy` ∩ `sel_idx_big.npy`'den bağımsız hesap | 21 | §Limitations | ✓ doğrulandı |
| Eğitim-katı-türetilmiş eşikle yeniden eğitim (yeni) | `11_foldcutoff_retrain.py` çıktısı (bu oturum) | bkz. yukarıdaki §1.2 | §5.6 (yeni eklenen) | ✓ bu oturumda üretildi ve doğrulandı |

**Özet:** denetlenebilir her sayısal iddia (yaklaşık 30 ayrı rakam grubu / tablo) kayıtlı koddan ya da ham veriden bağımsız olarak yeniden hesaplandı ve metinle birebir (üç ondalığa kadar) eşleşti. Tek bir tutarsızlık bulunmadı. Bu, metnin önceki denetim turlarında zaten titizlikle kontrol edildiğini gösteriyor.

## 3. Kaynakça — ÇÖZÜLEMEYEN SORUN (açıkça bildiriliyor)

`main-2.tex`'in gerçek `\cite` anahtarlarıyla (ör. `wang_spatially_2015`, `oecd_pisa_2024`, `wise_rapidguessing_2017`, `eckmann_recurrence_1987`, `wise_response_2005`, `wise_application_2006`, `hatami_classification_2017`, `fawaz_deep_2019`, `foumani_deep_2023`, `soland_comparing_2021`, `kuang_comparison_2023`, `kuang_evaluating_2026`, `zhou_investigating_2024`, `anghel_use_2024`, `erdem_kara_exploring_2025`, `kim_cognitive_2026`, `ni_harnessing_2025`, `garcia_temporal_2022`, `ben_said_performance_2023`) eşleşen bir `references.bib` dosyası **hiçbir yerde bulunamadı**:

- `/Users/mrved/Desktop/PISA_GAF_RP_Pipeline_Scripts/audit_2026-12-17_v2/references.bib`
- `/Users/mrved/Downloads/Springer_26_TimeSeries_ILSA/references.bib`

bu iki dosya **birebir aynı** ve tamamen jenerik/placeholder girdiler içeriyor (`authors2026a`, `ochoa2017` vb.) — gerçek makaleyle ilgisi yok. `/Users/mrved/Downloads/Master_sThesis_MerveDede/references.bib` ve `ILSA-Survey-Analysis/.../manuscript_backup_2026-11-18/references.bib` de farklı, ilgisiz bir tez/makaleye ait (tamamen farklı anahtar formatı: `aera2014`, `cai-etal2025` vb.). `main_final.tex`, `main_revised.tex` ve `audit_2026-12-17/PISA_GAF_RP_Q1_revision.tex` de aynı `\bibliography{references}` komutunu kullanıyor ama hiçbiri metin içi (`\bibitem`) bir liste barındırmıyor — yani proje genelinde bu makalenin gerçek kaynakçası hiçbir dosyada saklı değil.

**Yaptığım şey:** `references_RECONSTRUCTED.bib` (bu klasörde `references.bib` olarak teslim edildi) dosyasını genel bilimsel bilgimden, her bir atfın metin içindeki kullanımına (hangi iddiayı desteklediğine) bakarak yeniden oluşturdum — yerelde doğrulanmış bir kaynaktan DEĞİL. Her girdiyi güven seviyesiyle etiketledim:

- **[HIGH] (9 girdi):** `wang_spatially_2015`, `eckmann_recurrence_1987`, `hatami_classification_2017`, `fawaz_deep_2019`, `wise_rapidguessing_2017`, `wise_response_2005`, `wise_application_2006`, `oecd_pisa_2024`, `foumani_deep_2023` — bu alanın kurucu/klasik, yaygın bilinen çalışmaları; yazar/yıl/dergi çok büyük olasılıkla doğru, ama tam cilt/sayfa/DOI yine de yayıncı kaydıyla kontrol edilmeli.
- **[MEDIUM] (3 girdi):** `soland_comparing_2021`, `zhou_investigating_2024`, `ben_said_performance_2023` — metindeki tanıma uyan gerçek bir çalışma olduğuna makul güvenim var, ama tam cilt/sayfa/dergi belirsiz.
- **[LOW/PLACEHOLDER] (7 girdi):** `kuang_comparison_2023`, `kuang_evaluating_2026`, `erdem_kara_exploring_2025`, `anghel_use_2024`, `kim_cognitive_2026`, `ni_harnessing_2025`, `garcia_temporal_2022` — belirli, doğrulanabilir bir yayınla güvenle eşleştiremedim. Bu girdiler yalnızca derlemeyi mümkün kılmak için metindeki tanımı koruyan yer tutuculardır (`@misc`, başlıkta `[UNVERIFIED -- placeholder]` ibaresiyle işaretli). **Gönderim öncesi mutlaka gerçek kaynakla değiştirilmeli veya atıf kaldırılıp cümle buna göre yeniden yazılmalı.**

Bu, talimatların "yalnızca zorunlu olarak erişilemeyen veri veya kaynak nedeniyle durman gerekiyorsa bunu açıkça bildir" maddesine karşılık gelen tek gerçek blokajdır: iş tamamlandı (belge derleniyor, hiçbir `\cite` tanımsız kalmadı), ama 7 kaynağın gerçek kimliği projede mevcut hiçbir dosyada yok ve tarafımca güvenle doğrulanamadı.

## 4. Derleme

`brew install tectonic` ile kurulan Tectonic 0.17.0, `sn-jnl.cls` + `sn-apacite.bst` (Springer_26_TimeSeries_ILSA klasöründen) + yukarıdaki `references.bib` ile **hatasız** derlendi: 25 sayfa, tanımsız referans/atıf kalmadı (son geçişte sıfır "undefined" uyarısı). `main_FINAL.pdf` bu derlemenin çıktısıdır.

## 5. Gerçekten çözülemeyen / kısmen çözülen konular

1. **Kaynakça kimlikleri (yukarıda §3)** — 7 girdi doğrulanamadı, yer tutucu olarak işaretlendi.
2. **Tam PISA-tasarımına-uygun ΔAUC güven aralığı** — mevcut BRR-Fay tanılayıcısı (80 replikasyon ağırlığı) yalnızca sabit N=8.000 alt örneklemi ve sabit OOF tahminlerini kapsıyor; ikinci aşama (etikete göre tabakalı) seçim varyansını ve model-yeniden-eğitim belirsizliğini içermiyor. Bunu tam tasarıma uygun hale getirmek, model yeniden eğitimini 80 replikasyon ağırlığının her biri için tekrarlamayı (80× mevcut eğitim maliyeti) ya da doğrusallaştırma tabanlı bir varyans tahmincisi geliştirmeyi gerektirir; bu oturumun kapsamı ve süresi içinde yapılmadı. Metin bunu zaten "koşullu tanılayıcı" olarak doğru şekilde nitelendiriyor, değiştirmedim.
3. **Çok-tohumlu/çok-örneklemli CNN duyarlılık analizi** — mevcut 5 ek çekiliş (seed 7/2024/555/999) için yalnızca JSON özetleri saklı, OOF tahminleri saklı değil; bu nedenle metnin de belirttiği gibi bağımsız yeniden hesaplama mümkün değil. Eksik dosya: her tohum için `oof_*.npy` (pipelineK\_replication\_multiseed.py tarafından hiç kaydedilmemiş).
4. Abandoned GMM label (Ek A) rakamları (85.115/506.770 System1/System2) toplamı 591.885'e denk geliyor (iç tutarlılık doğrulandı) ama bu etiket zaten terk edildiği ve makalede hiçbir sonuç için kullanılmadığı için ayrı bir bağımsız yeniden hesaplama yapılmadı (düşük öncelik, kapsam dışı sonuç).

## 6. Teslim edilen dosyalar

- `main_FINAL.tex`, `main_FINAL.pdf` — derlenmiş son makale (orijinal `/Users/mrved/Downloads/main-2.tex` de bu içerikle güncellendi)
- `references.bib` — yeniden inşa edilmiş kaynakça (güven etiketli, bkz. §3)
- `sn-jnl.cls`, `sn-apacite.bst` — derleme için gerekli stil dosyaları
- `11_foldcutoff_retrain.py`, `retraining_metrics_trainfoldcutoff.csv` — bu oturumda eklenen yeni analiz (madde 5b) ve çıktısı; ham OOF tahminleri `audit_2026-12-17_v2/oof_trainfoldcutoff_*.npy` ve `audit_2026-12-17_v2/oof_LR*_trainfoldcutoff.npy` olarak o klasörde saklı
- Bu rapor
