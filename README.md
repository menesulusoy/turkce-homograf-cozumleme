# Görme Engelliler İçin Bağlam Duyarlı Türkçe Homograf Çözümleme ve Seslendirme

Türkçe metinlerdeki eş yazımlı (homograf) ve çok anlamlı kelimelerin anlamını bağlamdan çözen, metni buna göre düzenleyen ve seslendiren bir sistem.

Örnek: `Halam hala bekliyor ama kar amacı gütmeyen dernek...` → `Halam hâlâ bekliyor ama kâr amacı gütmeyen dernek...`

**Kapsanan 10 kelime:** kar/kâr, hala/hâlâ, ama/âmâ, adet/âdet, alem/âlem, yüz, el, yaz, sağ, ben (toplam 21 anlam etiketi).

![Arayüz](docs/arayuz.png)

**Proje yürütücüsü:** Murat Enes Ulusoy (232923068) · Afyon Kocatepe Üniversitesi, Bilgisayar Mühendisliği · Doğal Dil İşleme dersi dönem projesi (2026)

## Mimari

1. **Hedef bulma:** Zeyrek morfolojik analizi her kelimenin kökünü çıkarır. Daha uzun, gerçek bir kökle açıklanan kelimeler (amacı → amaç, sağlık, yüzey) hedef sayılmaz.
2. **Koruma katmanı:** Kalıplar (`sağ salim`, `sağ ol`, `el âlem`, `yüz yüze`), deyimler ve zamirler modele gönderilmez.
3. **Target-Span BERTurk:** Hedef kelime `[TGT] … [/TGT]` ile işaretlenir, sınıflandırma o kelimenin vektöründen yapılır (`model_wsd.py`).
4. **Hibrit kurallar:** POS etiketleri ve bağlam kuralları, geçersiz etiketleri maskeler (logit masking).
5. **Güven eşiği:** Model %80'den az eminse kelimeye dokunulmaz. Yanlış dönüşüm, hiç dönüşüm yapmamaktan daha kötüdür.
6. **Ek birleştirici + TTS:** İki çıktı üretilir ve gTTS ile seslendirilir:
   - **Sesçil mod:** sadece telaffuzu değiştiren düzeltmeler (`hala` → `hâlâ`)
   - **Açıklamalı mod:** anlamı açık hâle getiren sadeleştirme (`yüzüme` → `suratıma`, `sağ olarak` → `canlı olarak`)

## Sonuçlar

| Değerlendirme | Sonuç |
|---|---|
| Benchmark (269 satır, cümle bazlı gruplu bölme) – Kural tabanlı | %58.74 |
| Benchmark – Saf BERTurk Target-Span | **%99.63** (Macro F1 %99.65) |
| Benchmark – Hibrit | **%99.63** |
| Kör test: veri setinde olmayan 28 cümle, 32 kelime (ilk ölçüm) | **%90.6** |
| Görülmemiş Set 1: 50 cümle, 66 kelime | %98.5 |
| Uçtan uca test: 32 ham cümle, hedefleri sistem kendisi buluyor | 32/32 |
| Regresyon testi | 39/39 |
| Metni yanlış yönde değiştiren karar (tüm görülmemiş testler) | 0 |

![Yöntem karşılaştırması](docs/yontem_karsilastirma.png)

![Kelime bazında doğruluk](docs/kelime_bazinda.png)

## Arayüz

- Değişen kelimeler sarı ile vurgulanır; üstte özet (incelenen kelime, düzeltme sayısı, belirsiz bırakılan) görünür.
- "Örnek zorlayıcı metni yükle" düğmesi tek tıkla bir test paragrafı yükler.
- Sesçil ve açıklamalı mod ayrı ayrı dinlenebilir ve mp3 olarak indirilebilir; sonuçlar mod değiştirince kaybolmaz.
- İlk açılışta yükleme adımları ilerleme çubuğuyla gösterilir; süreler terminale yazılır.
- Güven eşiği ve sistem bilgisi yan menüdedir.

## Kurulum

Python 3.9 ve transformers 4.57 ile test edildi.

1. Depoyu indirin:
   ```
   git clone https://github.com/menesulusoy/turkce-homograf-cozumleme.git
   cd turkce-homograf-cozumleme
   ```
2. **Model ağırlıklarını indirin.** `model.safetensors` (424 MB) GitHub'ın dosya boyutu sınırını aştığı için depoda değil, [Releases](https://github.com/menesulusoy/turkce-homograf-cozumleme/releases) bölümündedir. İndirip `berturk_span_model_v4/` klasörüne koyun (tokenizer ve config dosyaları depoda var).
3. PyTorch'u (GPU için CUDA sürümüyle) https://pytorch.org adresindeki komutla kurun, sonra:
   ```
   py -m pip install -r requirements.txt
   ```

`cannot import name 'AutoTokenizer'` hatası, bilgisayarda TensorFlow/Keras 3 de kuruluysa görülebilir; proje dosyaları bunu önlemek için `USE_TF=0` ayarlar.

## Kullanım

| Komut | Ne yapar |
|---|---|
| `py -m streamlit run app.py` | Arayüzü açar (seslendirme için internet gerekir) |
| `py regresyon_testi.py` | 39 zorlayıcı cümleyi kontrol eder; bir değişiklik bir şeyi bozdu mu gösterir |
| `py uctan_uca_test.py` | 32 ham cümle: hedef bulma + karar + düzenleme |
| `py gorulmemis_test.py` | Veri setinde olmayan cümlelerle kelime düzeyinde ölçüm |
| `py benchmark_span.py` | Kural tabanlı / saf model / hibrit karşılaştırması |
| `py egitim_span.py` | Modeli yeniden eğitir (GPU önerilir) → `berturk_span_model_v4/` |

## Dosyalar

| Dosya | Açıklama |
|---|---|
| `app.py` | Streamlit arayüzü |
| `.streamlit/config.toml` | Arayüz ayarları (dosya izleyici kapalı, açılışı hızlandırır) |
| `analiz_motoru.py` | Hibrit analiz motoru (arayüz ve testler ortak kullanır) |
| `model_wsd.py` | Target-Span BERTurk model sınıfı |
| `berturk_span_model_v4/` | Eğitilmiş model |
| `egitim_span.py`, `benchmark_span.py`, `veri_bolme.py` | Eğitim, değerlendirme, sızıntısız veri bölme |
| `regresyon_testi.py`, `uctan_uca_test.py`, `gorulmemis_test.py` | Test scriptleri |
| `new_veri_seti_v4_tgt.csv` | Nihai veri seti (1.405 satır) |
| `benchmark_span_v4_sonuclari.csv` | Benchmark tahminleri |

**Veri zinciri:** `new_veri_seti_temiz.csv` → `veri_takviye_v3.py` → `new_veri_seti_v3.csv` → `veri_tgt_hazirla.py` → `new_veri_seti_v3_tgt.csv` → `veri_v4_olustur.py` → `new_veri_seti_v4_tgt.csv`

## Veri seti

Hedef kelimeler için etiketli, erişilebilir hazır bir Türkçe veri seti bulunamadığından veri seti bu proje kapsamında oluşturuldu. **Cümleler Gemini ve ChatGPT ile üretildi**; kişisel bilgi içermez. Nihai veri seti `new_veri_seti_v4_tgt.csv`: 1.405 satır, 1.173 farklı cümle, 21 anlam etiketi. Bir cümle birden fazla hedef kelime içerebildiği için eğitim/test bölmesi cümle bazlı gruplu yapılır (`veri_bolme.py`).

## Üretken yapay zekâ kullanımı

- **Gemini, ChatGPT:** veri setindeki cümlelerin üretilmesi.
- **Claude (Anthropic):** kod inceleme ve hata ayıklama, veri temizleme ve gruplu bölme betikleri, test betikleri ve test cümleleri, arayüz iyileştirmeleri, README, rapor grafikleri ve rapor taslağı.

## Kaynaklar

- BERTurk: Schweter, S. (2020), `dbmdz/bert-base-turkish-cased` (Hugging Face)
- Hugging Face Transformers (Wolf vd., 2020), PyTorch, scikit-learn (Pedregosa vd., 2011)
- Zeyrek (Türkçe morfolojik analiz), NLTK, gTTS, Streamlit

## Bilinen sınırlamalar

- Seslendirme gTTS kullanır ve internet bağlantısı gerektirir. Bağlantı yoksa metin çıktıları yine görünür, uygulama uyarı verir.
- Sistem sadece 10 hedef kelimeyi ve 21 anlamı kapsar. "sağ ol" (teşekkür) ve "eldeki" (mevcut) gibi listede olmayan anlamlar kalıp olarak korunur.
- Benchmark skorunun yüksek olmasında, veri artırma ile üretilmiş birbirine benzer cümlelerin payı olabilir. Genelleme için kör test sonucu (%90.6) daha gerçekçi bir göstergedir.
- Veri setinde bilinen bir etiket hatası var: "Sağ kalan ama bir hastaya…" cümlesindeki "ama", bağlaç olarak etiketlenmiş ama aslında âmâ.
