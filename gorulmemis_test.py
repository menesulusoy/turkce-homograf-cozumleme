"""Modelin hiç görmediği cümlelerle kelime düzeyinde değerlendirme (iki set).

Kullanım:   py gorulmemis_test.py

Her cümle için beklenen (kelime, anlam etiketi) çiftleri verilir.
Ölçülenler:
  - Doğru / yanlış karar (model + kurallar)
  - "Zararlı değişiklik": metni YANLIŞ yönde değiştiren karar (yanlış 'â', yanlış açıklama)
  - Belirsiz bırakılan (eşik yüzünden dokunulmayan) kelimeler
  - Kural/kalıp katmanında korunup modele hiç gitmeyen kelimeler
"""
import os
os.environ.setdefault("USE_TF", "0")  # Bilgisayarda TensorFlow/Keras 3 kuruluysa transformers onu yüklemeye çalışıp çöker; proje sadece PyTorch kullanır
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
import json
import os
import sys
import time

import pandas as pd
import zeyrek
from transformers import AutoTokenizer

from analiz_motoru import GUVEN_ESIGI, kopuk_ek_bul, metni_analiz_et
from model_wsd import BertForTargetWSD

# Metni değiştiren etiketler (yanlışsa anlam bozulur)
DEGISTIREN = {
    "finansal_kazanc", "henuz_zaman", "gorme_engelli", "gelenek_regl", "evren_toplum_eglence",
    "surat", "yabanci_baskasi", "canli_yasayan", "cilt_lekesi", "mevsim",
}

TESTLER_SET1 = [
    # --- haber / ekonomi ---
    ("Meteoroloji, hafta sonu Doğu Anadolu'da yoğun kar beklendiğini duyurdu.", [("kar", "hava_olayi")]),
    ("Borsada işlem gören şirketin net karı yüzde on iki arttı.", [("karı", "finansal_kazanc"), ("yüzde", "sayi")]),
    ("Ekonomi Bakanı, ihracatçıların kar marjlarının daraldığını, ama yılın ikinci yarısında toparlanma beklediklerini açıkladı.",
     [("kar", "finansal_kazanc"), ("ama", "baglac_fakat")]),
    ("Esnaf, kira artışları yüzünden artık hiç kar edemediğini söylüyor.", [("kar", "finansal_kazanc")]),
    ("Kâr amacı gütmeyen dernek, yüzlerce aileye yardım etti.", [("Kâr", "finansal_kazanc"), ("yüzlerce", "sayi")]),
    ("Bu iş bize hiç kar getirmedi, ama tecrübe kazandık.", [("kar", "finansal_kazanc"), ("ama", "baglac_fakat")]),
    ("Kurtarma ekipleri enkazdan yüz saat sonra bir kişiyi sağ olarak çıkardı.", [("yüz", "sayi"), ("sağ", "canli_yasayan")]),
    ("Stadyumu yüz bin kişi doldurdu.", [("yüz", "sayi")]),
    ("Seçim sonuçları hala netleşmedi.", [("hala", "henuz_zaman")]),
    ("Kayak merkezinde kar kalınlığı iki metreyi buldu.", [("kar", "hava_olayi")]),
    # --- günlük hayat ---
    ("Halası onu havaalanında karşıladı.", [("Halası", "akraba")]),
    ("Toplantı başlayalı bir saat oldu ama müdür hala gelmedi.", [("ama", "baglac_fakat"), ("hala", "henuz_zaman")]),
    ("Hala ile yeğen arasındaki bağ çok güçlüydü.", [("Hala", "akraba")]),
    ("Ürün güzeldi ama kargo çok geç geldi.", [("ama", "baglac_fakat")]),
    ("Ama bunu kimseye söyleme.", [("Ama", "baglac_fakat")]),
    ("Siparişte üç adet kalem eksik çıktı.", [("adet", "sayi_tane")]),
    ("Yöresel adetlere göre gelin evden ağlayarak çıkar.", [("adetlere", "gelenek_regl")]),
    ("Tören boyunca elinde bayrak taşıdı.", [("elinde", "organ")]),
    ("Elin adamına sırrını açma.", [("Elin", "yabanci_baskasi")]),
    ("Ellerini yıkadıktan sonra yemeğe oturdu.", [("Ellerini", "organ")]),
    ("Bu yaz sıcaklık rekorları kırıldı.", [("yaz", "mevsim")]),
    ("Dilekçeyi büyük harflerle yaz.", [("yaz", "eylem_yazmak")]),
    ("Yazları dedemin köyüne giderdik.", [("Yazları", "mevsim")]),
    ("Ödevini yazmadan dışarı çıkma.", [("yazmadan", "eylem_yazmak")]),
    ("Sağ şeritten sollama yapmak yasaktır.", [("Sağ", "yon_sol_zitti")]),
    ("Kazadan sağ çıkan sürücü hastaneye kaldırıldı.", [("sağ", "canli_yasayan")]),
    ("Dedem hâlâ sağ ve doksan yaşında.", [("hâlâ", "henuz_zaman"), ("sağ", "canli_yasayan")]),
    ("Ben bu filmi daha önce izledim.", [("Ben", "kisi_zamiri")]),
    ("Bende o kitap yok.", [("Bende", "kisi_zamiri")]),
    ("Sen hala orada mısın?", [("hala", "henuz_zaman")]),
    ("Tam yüz yaşına girdi ama hâlâ dinç.", [("yüz", "sayi"), ("ama", "baglac_fakat"), ("hâlâ", "henuz_zaman")]),
    ("Her kış kar yağdığında mahalle çocukları kardan adam yapar.", [("kar", "hava_olayi"), ("kardan", "hava_olayi")]),
    ("Halamın kızı yaz okulunda yüzme dersi aldı.", [("Halamın", "akraba"), ("yaz", "mevsim"), ("yüzme", "eylem_yuzmek")]),
    # --- tıp ---
    ("Doktor, adet düzensizliğinin strese bağlı olabileceğini söyledi.", [("adet", "gelenek_regl")]),
    ("Dermatolog, sırtındaki benin kontrol edilmesi gerektiğini söyledi.", [("benin", "cilt_lekesi")]),
    ("Yüzündeki ben zamanla büyümüştü.", [("Yüzündeki", "surat"), ("ben", "cilt_lekesi")]),
    ("Güneş kremini yüzüne sürmeyi unutma.", [("yüzüne", "surat")]),
    ("Hastanın sağ akciğerinde iltihap tespit edildi.", [("sağ", "yon_sol_zitti")]),
    # --- spor ---
    ("Çocuklar havuzda yüzmeyi çok seviyor.", [("yüzmeyi", "eylem_yuzmek")]),
    ("Milli yüzücümüz finalde rekor kırarak yüzdü.", [("yüzdü", "eylem_yuzmek")]),
    ("Hakem, sağ kanattan yapılan ortada faul olduğuna karar verdi.", [("sağ", "yon_sol_zitti")]),
    # --- edebi / kültür ---
    ("Doğuştan ama olan şair, şiirlerini kabartma alfabesiyle yazıyor.", [("ama", "gorme_engelli"), ("yazıyor", "eylem_yazmak")]),
    ("Ama bireylerin şehirde rahat dolaşabilmesi için hissedilebilir yüzeyler şart.", [("Ama", "gorme_engelli")]),
    ("Bayrak direğinin tepesindeki alem rüzgarda parlıyordu.", [("alem", "bayrak_minare_tepesi")]),
    ("Sosyal medya aleminde bu video çok konuşuldu.", [("aleminde", "evren_toplum_eglence")]),
    ("Gençler bütün gece alem yaptı.", [("alem", "evren_toplum_eglence")]),
    ("Âlem buysa kral benim.", [("Âlem", "evren_toplum_eglence"), ("benim", "kisi_zamiri")]),
    # --- sosyal medya dili (küçük harf, noktalama yok) ---
    ("abi hala bekliyorum ama gelen giden yok", [("hala", "henuz_zaman"), ("ama", "baglac_fakat")]),
    ("kar yağınca yollar kapandı kimse işe gidemedi", [("kar", "hava_olayi")]),
    ("halam yarın bize gelecekmiş haberin olsun", [("halam", "akraba")]),
]

TESTLER_KOR = [
    ("Kış lastiği takmayan sürücüler karda mahsur kaldı.", [("karda", "hava_olayi")]),
    ("Yatırımcılar bu çeyrekte kar realizasyonuna gitti.", [("kar", "finansal_kazanc")]),
    ("Kar maskeli soyguncular bankadan kaçtı.", [("Kar", "hava_olayi")]),
    ("Yıllar geçti ama acısı hala dinmedi.", [("ama", "baglac_fakat"), ("hala", "henuz_zaman")]),
    ("Babamın kız kardeşi olan halam öğretmendir.", [("halam", "akraba")]),
    ("Hala yeğenlerini çok severdi.", [("Hala", "akraba")]),
    ("Kampanya kapsamında beş adet ürün alana bir hediye veriliyor.", [("adet", "sayi_tane")]),
    ("Eski adetlerimizi unutmamalıyız.", [("adetlerimizi", "gelenek_regl")]),
    ("Kadın doğum uzmanı adet sancısı için sıcak su torbası önerdi.", [("adet", "gelenek_regl")]),
    ("Caminin kubbesine yeni bir alem takıldı.", [("alem", "bayrak_minare_tepesi")]),
    ("İş aleminin önde gelen isimleri zirvede buluştu.", [("aleminin", "evren_toplum_eglence")]),
    ("Ama vatandaşlar için sesli trafik lambaları yaygınlaştırılıyor.", [("Ama", "gorme_engelli")]),
    ("Fiyatı uygundu ama kalitesi düşüktü.", [("ama", "baglac_fakat")]),
    ("Yüz yüze eğitim yeniden başladı.", [("Yüz", "surat"), ("yüze", "surat")]),
    ("Ördekler gölde sakin sakin yüzüyordu.", [("yüzüyordu", "eylem_yuzmek")]),
    ("Kitabın yüzüncü sayfasında bir hata var.", [("yüzüncü", "sayi")]),
    ("Pasaportunu elinden düşürdü.", [("elinden", "organ")]),
    ("Elin kızı bizim oğlana uygun mu bakalım.", [("Elin", "yabanci_baskasi")]),
    ("Yaz saati uygulaması kaldırıldı.", [("Yaz", "mevsim")]),
    ("Adresini şu kağıda yaz da unutmayalım.", [("yaz", "eylem_yazmak")]),
    ("Yazdığı mektubu postaya verdi.", [("Yazdığı", "eylem_yazmak")]),
    ("Sağ tarafa park etmeyin.", [("Sağ", "yon_sol_zitti")]),
    ("Selde kaybolan çoban iki gün sonra sağ bulundu.", [("sağ", "canli_yasayan")]),
    ("Ben de seninle gelmek istiyorum.", [("Ben", "kisi_zamiri")]),
    ("Boynundaki kahverengi ben son aylarda büyüdü.", [("ben", "cilt_lekesi")]),
    ("Beni bekleme, geç kalacağım.", [("Beni", "kisi_zamiri")]),
    ("toplantı bitti ama hala kimse çıkmadı", [("ama", "baglac_fakat"), ("hala", "henuz_zaman")]),
    ("bu yaz tatile gidemedik ama seneye kesin gideriz", [("yaz", "mevsim"), ("ama", "baglac_fakat")]),
]


def calistir(set_adi, TESTLER, tokenizer, model, analyzer, veri_cumleleri):
    print(f"\n========== {set_adi} ==========")
    toplam = dogru = zararli = belirsiz = kural_korudu = bozuk_cikti = 0
    satirlar = []
    sure = 0.0
    for cumle, beklenenler in TESTLER:
        assert cumle.lower().strip() not in veri_cumleleri, f"Veri setinde var: {cumle}"
        t0 = time.time()
        sonuc = metni_analiz_et(cumle, tokenizer, model, analyzer)
        sure += time.time() - t0
        kararlar = list(sonuc["kararlar"])
        # Tam cümle denetimi: anlam etiketi doğru olsa bile ek birleştirme bozuk metin üretebilir
        kopuk = kopuk_ek_bul(cumle, sonuc["sescil"]) + kopuk_ek_bul(cumle, sonuc["aciklamali"])
        if kopuk:
            bozuk_cikti += 1
        for kelime, beklenen in beklenenler:
            toplam += 1
            eslesen = next((k for k in kararlar if k[0] == kelime), None)
            if eslesen is None:
                # Model değil, kural/kalıp/zamir katmanı karar verdi (ya da kural tek etikete indirdi)
                kural_korudu += 1
                durum = "KURAL"
                tahmin, guven, uygulandi = "-", None, None
                # Kural katmanı kelimeye dokunmaz; beklenen etiket metni değiştiren bir etiketse bu kaçırılmış dönüşümdür (metin bozulmaz)
                if beklenen in DEGISTIREN:
                    durum = "KURAL-KAÇIRDI (bozmadı)"
                else:
                    dogru += 1
            else:
                kararlar.remove(eslesen)
                _, tahmin, guven, uygulandi = eslesen
                if tahmin == beklenen:
                    if uygulandi and kopuk:
                        zararli += 1
                        durum = f"ETİKET DOĞRU AMA ÇIKTI BOZUK {kopuk}"
                    elif uygulandi:
                        dogru += 1
                        durum = "DOĞRU"
                    else:
                        belirsiz += 1
                        # doğru tahmin ama eşik yüzünden dokunulmadı: metin bozulmadı, sadece dönüşüm kaçtı
                        durum = "DOĞRU-AMA-BELİRSİZ"
                else:
                    if not uygulandi:
                        belirsiz += 1
                        durum = "YANLIŞ-AMA-BELİRSİZ (bozmadı)"
                    elif tahmin in DEGISTIREN:
                        zararli += 1
                        durum = "YANLIŞ-ZARARLI"
                    else:
                        durum = "YANLIŞ-ZARARSIZ (dönüşüm kaçtı)"
            satirlar.append({
                "cumle": cumle, "kelime": kelime, "beklenen": beklenen, "tahmin": tahmin,
                "guven": None if guven is None else round(guven * 100, 1), "durum": durum,
                "sescil": sonuc["sescil"], "aciklamali": sonuc["aciklamali"],
            })
        for k in kararlar:  # beklenmeyen ek kararlar (ör. 'yüzücü' yanlışlıkla hedef sayılırsa)
            satirlar.append({"cumle": cumle, "kelime": k[0], "beklenen": "(hedef değil)", "tahmin": k[1],
                             "guven": round(k[2] * 100, 1), "durum": "BEKLENMEYEN-HEDEF" + (" (değiştirdi!)" if k[3] and k[1] in DEGISTIREN else ""),
                             "sescil": sonuc["sescil"], "aciklamali": sonuc["aciklamali"]})

    df = pd.DataFrame(satirlar)
    print(df[["kelime", "beklenen", "tahmin", "guven", "durum"]].to_string())
    print(f"\nCümle: {len(TESTLER)} | Hedef kelime: {toplam} | Ort. süre/cümle: {sure/len(TESTLER):.2f} sn")
    print(f"Doğru: {dogru}/{toplam} (%{dogru/toplam*100:.1f}) | Zararlı yanlış: {zararli} | Belirsiz bırakılan: {belirsiz} | Kural katmanında karar: {kural_korudu} | Bozuk çıktılı cümle: {bozuk_cikti}")
    print("\nSorunlu satırlar:")
    print(df[~df["durum"].isin(["DOĞRU", "KURAL"])][["cumle", "kelime", "beklenen", "tahmin", "guven", "durum", "sescil", "aciklamali"]].to_string())
    df.insert(0, "set", set_adi)
    return df


def main():
    model_yolu = "./berturk_span_model_v5"
    tokenizer = AutoTokenizer.from_pretrained(model_yolu)
    model = BertForTargetWSD.from_pretrained(model_yolu)
    model.eval()
    analyzer = zeyrek.MorphAnalyzer()
    veri = pd.read_csv("new_veri_seti_v5_tgt.csv")
    veri_cumleleri = set(veri["orjinal_cumle"].str.lower().str.strip())

    sonuclar = [
        calistir("SET 1 (50 cümle; hataları düzeltildi)", TESTLER_SET1, tokenizer, model, analyzer, veri_cumleleri),
        calistir("KÖR SET (28 cümle; ilk ölçüm %90.6)", TESTLER_KOR, tokenizer, model, analyzer, veri_cumleleri),
    ]
    pd.concat(sonuclar).to_csv("gorulmemis_test_sonuclari.csv", index=False, encoding="utf-8-sig")
    print("\nAyrıntılı sonuçlar: gorulmemis_test_sonuclari.csv")


if __name__ == "__main__":
    main()
