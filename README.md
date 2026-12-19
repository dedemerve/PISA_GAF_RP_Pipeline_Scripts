# Script Çalıştırma Sırası ve Açıklamaları

Tüm script'ler `venv_pisa` sanal ortamında (`pyreadstat`, `pandas`, `scikit-learn`, `torch`,
`pymupdf`, `openpyxl` kurulu) çalıştırıldı. Girdi/çıktı dosyaları scratchpad'de
(`/private/tmp/claude-501/s/226128063520/scratchpad/`) ve kalıcı sonuç klasöründe
(`derived_outputs/GAF_RP_System1System2_pilot/`) bulunur — bu klasör yalnızca kodun kendisini içerir.

| Sıra | Script | Ne yapar |
|---|---|---|
| 1 | `pipeline.py` | STU_COG'dan 605 TT sütununu okur, GMM tabanlı ilk (sonra terk edilen) System1/System2 etiketini üretir, N=1.500 pilot örneklemi çeker |
| 2 | `pipeline2.py` | Padded (605 uzunluk, sıfır doldurmalı) GAF/RP görüntülerini üretir, GMM etiketine karşı denetimsiz kümeleme testi (κ) |
| 3 | `pipeline3_nopad.py` | No-pad (yalnızca gerçek maddeler, 64'e yeniden ölçeklenmiş) GAF/RP versiyonu + aynı kümeleme testi |
| 4 | `pipeline4_ntratio.py` | GMM etiketini terk edip NT-ratio (rapid-guessing, Wise & Kong 2005) etiketine geçiş; aynı görüntülerle kümeleme testi tekrarı |
| 5 | `pipeline5_supervised.py` | İlk gerçek denetimli test: lojistik regresyon (5-fold CV) + ham mean/std TT baseline karşılaştırması |
| 6 | `pipeline6_cnn.py` | Gerçek CNN testi (3 konv. katman), aynı 5-fold CV protokolü, padded/no-pad tüm temsiller |
| 7 | `pipeline7_bootstrap.py` | N=1.500 pilotunda, en iyi CNN ile baseline arasındaki AUC farkına bootstrap CI (sonuç: anlamsız) |
| 8 | `pipeline8_trend.py` | PISA 2022 Teknik Raporu + resmi matematik derleme dosyasından 66 "trend" maddeyi doğrular, yoğunluk testi yapar |
| A | `pipelineA_bigsample.py` | N=1.500 → N=8.000 büyütme: stratifiye örneklem çeker, padded+no-pad GAF/RP görüntülerini üretir |
| B | `pipelineB_big_supervised.py` | N=8.000'de kümeleme + lojistik regresyon testlerini tekrarlar |
| C | `pipelineC_big_cnn.py` | N=8.000'de 3 farklı CNN mimarisini (CNN-A/B/C) eğitir |
| D | `pipelineD_big_bootstrap.py` | N=8.000'de en iyi CNN (CNN-C) ile baseline arasındaki farka bootstrap CI (sonuç: anlamlı) |
| E | `pipelineE_oof_AB.py` | Bonferroni düzeltmesi için CNN-A ve CNN-B'nin out-of-fold tahminlerini yeniden üretir |
| F | `pipelineF_bonferroni.py` | 3 mimarinin hepsi için ayrı ayrı bootstrap CI + Bonferroni düzeltmesi (seçim yanlılığını gidermek için) |
| G | `pipelineG_foldwise.py` | Fold-içi (sızıntısız) standardizasyonla tüm padded LR+CNN sonuçlarını yeniden üretir |
| H | `pipelineH_foldwise_bonferroni.py` | Fold-içi sonuçlar üzerinde Bonferroni düzeltmeli bootstrap CI (nihai, sızıntısız sonuç) |

## Düzeltilmiş metodolojik sınırlama — fold-içi standardizasyon (ARTIK GİDERİLDİ)
`pipelineA_bigsample.py` içinde, padded temsil için madde-bazlı ortalama/std, 5-fold çapraz
doğrulama bölünmesinden ÖNCE N=8.000'in tamamı üzerinde hesaplanmıştı (hafif özellik-dağılımı
sızıntısı, etiket sızıntısı değil). Bu, **`pipelineG_foldwise.py`** ile düzeltildi: her kat'ın
standardizasyon istatistikleri yalnızca o kat'ın eğitim bölümünden hesaplanıp görüntüler yeniden
üretildi, sonra **`pipelineH_foldwise_bonferroni.py`** ile Bonferroni düzeltmeli bootstrap CI
tekrarlandı. **Sonuç: sızıntının etkisi ihmal edilebilir düzeydeydi** (κ'da en fazla ±0.02, AUC'de
en fazla ±0.02 fark) ve CNN'in baseline'a göre istatistiksel üstünlüğü düzeltme sonrası da anlamlı
kaldı. Makale taslağındaki Method 3.2, Results ve Limitations bölümleri bu düzeltilmiş, sızıntısız
sonuçları yansıtmaktadır.
