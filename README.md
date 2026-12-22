# Görme Engelliler İçin Bağlam Duyarlı Türkçe Homograf Çözümleme ve Seslendirme

Türkçe metinlerdeki eş yazımlı (homograf) ve çok anlamlı kelimelerin anlamını bağlamdan çözen, metni buna göre düzenleyen ve seslendiren bir sistem.

Örnek: `Halam hala bekliyor ama kar amacı gütmeyen dernek...` → `Halam hâlâ bekliyor ama kâr amacı gütmeyen dernek...`

**Kapsanan 10 kelime:** kar/kâr, hala/hâlâ, ama/âmâ, adet/âdet, alem/âlem, yüz, el, yaz, sağ, ben (toplam 21 anlam etiketi).

![Arayüz](docs/arayuz.png)

**Proje yürütücüsü:** Murat Enes Ulusoy (232923068) · Afyon Kocatepe Üniversitesi, Bilgisayar Mühendisliği · Doğal Dil İşleme dersi dönem projesi (2026)

## Mimari

1. **Hedef bulma:** Zeyrek morfolojik analizi her kelimenin kökünü çıkarır. Daha uzun, gerçek bir kökle açıklanan kelimeler (amacı → amaç, sağlık, yüzey) hedef sayılmaz.
2. **Koruma katmanı:** Kalıplar (`sağ salim`, `sağ ol`, `el âlem`, `yüz yüze`), deyimler (`yüzü güldü`, `el koydu`, `yüz tutmuş`) ve zamirler modele gönderilmez.
3. **Target-Span BERTurk:** Hedef kelime `[TGT] … [/TGT]` ile işaretlenir, sınıflandırma o kelimenin vektöründen yapılır (`model_wsd.py`).
4. **Hibrit kurallar:** POS etiketleri ve bağlam kuralları, geçersiz etiketleri maskeler (logit masking).
5. **Güven eşiği:** Model %80'den az eminse kelimeye dokunulmaz. Yanlış dönüşüm, hiç dönüşüm yapmamaktan daha kötüdür.
6. **Ek birleştirici + TTS:** İki çıktı üretilir ve gTTS ile seslendirilir:
   - **Sesçil mod:** sadece telaffuzu değiştiren düzeltmeler (`hala` → `hâlâ`)
   - **Açıklamalı mod:** anlamı açık hâle getiren sadeleştirme (`yüzüme` → `suratıma`, `sağ olarak` → `canlı olarak`)

## Sonuçlar

| Değerlendirme | Sonuç |
|---|---|
| Benchmark (269 doğrulama örneği, hedefler önceden işaretli) – Kural tabanlı | %58.74 |
| Benchmark – Saf BERTurk Target-Span | **%100** (269/269) |
| Benchmark – Hibrit | **%100** (269/269) |
| Kör test: veri setinde olmayan 28 cümle, 32 kelime – ilk ölçüm | **29/32 (%90.6)** |
| Kör test – örneklere göre yapılan düzeltmelerden sonra | 30/32 (%93.8) |
| Görülmemiş Set 1: 50 cümle, 66 kelime (düzeltmelerden sonra) | 66/66 (%100) |
| Uçtan uca test: 32 ham cümle, hedefleri sistem kendisi buluyor | 32/32 |
| Doğal metin testi: insanların yazdığı, daha önce kullanılmamış 120 cümle (Set 2) | **114/120 (%95.0)** |
| Regresyon testi | 52/52 |

**Sonuçları yorumlarken:** Benchmark'taki 269 örnek, eğitimde en iyi dönemin (epoch) seçildiği doğrulama kümesidir; bu yüzden %100 bağımsız bir test başarısı değildir. Benchmark'ta hedef kelimeler önceden işaretli verilir, yani yalnızca anlam sınıflandırmayı ölçer. Ham metinden hedef bulma ve metin dönüştürme uçtan uca testte ölçülür. Model seçiminden bağımsız gösterge kör testin ilk ölçümüdür (%90.6); güncel `gorulmemis_test.py` düzeltme sonrası sonucu (%93.8) üretir. Düzeltmelerden sonra iki görülmemiş sette de metni yanlış anlama çeviren karar görülmemiştir; testler ayrıca çıktıda köke yapışmamış kopuk ek olup olmadığını da denetler.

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
2. **Model ağırlıklarını indirin.** `model.safetensors` (424 MB) GitHub'ın dosya boyutu sınırını aştığı için depoda değil, [Releases v2.0](https://github.com/menesulusoy/turkce-homograf-cozumleme/releases/tag/v2.0) bölümündedir (v1.0 eski modeldir). İndirip `berturk_span_model_v5/` klasörüne koyun (tokenizer ve config dosyaları depoda var).
3. PyTorch'u (GPU için CUDA sürümüyle) https://pytorch.org adresindeki komutla kurun, sonra:
   ```
   py -m pip install -r requirements.txt
   ```

`cannot import name 'AutoTokenizer'` hatası, bilgisayarda TensorFlow/Keras 3 de kuruluysa görülebilir; proje dosyaları bunu önlemek için `USE_TF=0` ayarlar.

## Kullanım

| Komut | Ne yapar |
|---|---|
| `py -m streamlit run app.py` | Arayüzü açar (seslendirme için internet gerekir) |
| `py regresyon_testi.py` | 52 zorlayıcı cümleyi kontrol eder; bir değişiklik bir şeyi bozdu mu gösterir |
| `py uctan_uca_test.py` | 32 ham cümle: hedef bulma + karar + düzenleme |
| `py gorulmemis_test.py` | Veri setinde olmayan cümlelerle kelime düzeyinde ölçüm |
| `py dogal_metin_testi.py` | Derlemlerden seçilen 2 × 120 doğal cümlede ölçüm |
| `py benchmark_span.py` | Kural tabanlı / saf model / hibrit karşılaştırması |
| `py egitim_span.py` | Modeli yeniden eğitir (GPU önerilir) → `berturk_span_model_v5/` |

## Dosyalar

| Dosya | Açıklama |
|---|---|
| `app.py` | Streamlit arayüzü |
| `.streamlit/config.toml` | Arayüz ayarları (dosya izleyici kapalı, açılışı hızlandırır) |
| `analiz_motoru.py` | Hibrit analiz motoru (arayüz ve testler ortak kullanır) |
| `model_wsd.py` | Target-Span BERTurk model sınıfı |
| `berturk_span_model_v5/` | Eğitilmiş model |
| `egitim_span.py`, `benchmark_span.py`, `veri_bolme.py` | Eğitim, değerlendirme, sızıntısız veri bölme |
| `regresyon_testi.py`, `uctan_uca_test.py`, `gorulmemis_test.py` | Test scriptleri |
| `dogal_metin_testi.py`, `dogal_metin_testi.csv`, `dogal_metin_testi2.csv` | Doğal metin testi ve etiketli cümleleri |
| `new_veri_seti_v5_tgt.csv` | Nihai veri seti (1.405 satır) |
| `benchmark_span_v5_sonuclari.csv` | Benchmark tahminleri |

**Veri zinciri:** `new_veri_seti_temiz.csv` → `veri_takviye_v3.py` → `new_veri_seti_v3.csv` → `veri_tgt_hazirla.py` → `new_veri_seti_v3_tgt.csv` → `veri_v4_olustur.py` → `new_veri_seti_v4_tgt.csv` → `veri_v5_olustur.py` → `new_veri_seti_v5_tgt.csv`

## Veri seti

Hedef kelimeler için etiketli, erişilebilir hazır bir Türkçe veri seti bulunamadığından veri seti bu proje kapsamında oluşturuldu. **Cümleler Gemini ve ChatGPT ile üretildi**; kişisel bilgi içermez. Nihai veri seti `new_veri_seti_v5_tgt.csv`: 1.405 satır, 1.173 farklı cümle, 21 anlam etiketi. Bir cümle birden fazla hedef kelime içerebildiği için eğitim/doğrulama bölmesi cümle bazlı gruplu yapılır (`veri_bolme.py`). Ayrı bir test kümesi ayrılmamıştır.

**v5'te düzeltilen hata:** v4'te aynı işaretli kelimeye iki farklı etiket verilmiş 2 cümle vardı; işaretler doğru kelimeye taşındı ve model yeniden eğitildi (`veri_v5_olustur.py`). Satır sayısı ve eğitim/doğrulama bölmesi aynıdır. 21 etikette karşılığı olmayan birkaç kullanım (ör. inek "sağmak", "sağlığını", "eldeki") en yakın etiketle bırakılmıştır; uygulama bu kelimelere dokunmaz.

## Doğal metin testi

Universal Dependencies Türkçe derlemlerinden (Kenet, Penn, BOUN, IMST, FrameNet, PUD, GB) rastgele seçilen, insanların yazdığı 2 × 120 cümle; her hedef kelime için 12 cümle. Hedef kelimelerdeki `^` işaretleri silindi, etiketler sistem çalıştırılmadan önce belirlendi.

| Set 2 (düzeltmelerde kullanılmayan cümleler) | Deyim koruması yokken | Deyim koruması varken |
|---|---|---|
| Önceki model (v4) | 111/120 (%92.5) | 115/120 (%95.8) |
| **Yayımlanan model (v5)** | 112/120 (%93.3) | **114/120 (%95.0)** |

Set 1'in ilk ölçümü 111/120 idi; hataları incelenip deyim koruması yazıldıktan sonra 118/120 oldu. Set 2'de metin hiç değiştirilmeseydi oran %65.8 olurdu. Yayımlanan modelin Set 2'de bozduğu 4 kelime: "gerçeğin değişik yüzü", "başın sağ olsuna", "bir adet dahi", "eskimiş ama bugünlük". Bunlara göre sistemde değişiklik yapılmadı.

Cümlelerin lisansı kaynak derlemlere aittir (CC BY-SA; IMST için CC BY-NC-SA 4.0): https://universaldependencies.org

## Kaynaklar

- Nivre, J. vd. (2020), Universal Dependencies v2, LREC 2020
- BERTurk: Schweter, S. (2020), `dbmdz/bert-base-turkish-cased` (Hugging Face)
- Hugging Face Transformers (Wolf vd., 2020), PyTorch, scikit-learn (Pedregosa vd., 2011)
- Zeyrek (Türkçe morfolojik analiz), NLTK, gTTS, Streamlit

## Bilinen sınırlamalar

- Seslendirme gTTS kullanır ve internet bağlantısı gerektirir. Bağlantı yoksa metin çıktıları yine görünür, uygulama uyarı verir.
- Sistem sadece 10 hedef kelimeyi ve 21 anlamı kapsar. "sağ ol" (teşekkür) ve "eldeki" (mevcut) gibi listede olmayan anlamlar kalıp olarak korunur.
- Benchmark skorunun yüksek olmasında, veri artırma ile üretilmiş birbirine benzer cümlelerin payı olabilir. Genelleme için kör test sonucu (%90.6) daha gerçekçi bir göstergedir.
