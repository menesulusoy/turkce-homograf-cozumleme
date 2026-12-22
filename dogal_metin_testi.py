"""Doğal metin testi: insanların yazdığı 2 x 120 cümlede (10 kelime x 12 cümle) kelime düzeyinde değerlendirme.

  SET 1: hataları incelendi ve deyim koruması buna göre eklendi (ilk ölçüm 111/120).
  SET 2: deyim koruması bittikten sonra, sistem değiştirilmeden bir kez ölçüldü (v4 modeliyle 115/120, koruma yokken 111/120).
         Yeniden eğitilen v5 modeliyle 114/120, koruma yokken 112/120.

Kullanım:   py dogal_metin_testi.py

Cümleler Universal Dependencies Türkçe derlemlerinden rastgele seçildi (tohum 2026 ve 2027), hedef kelimedeki
düzeltme işaretleri (^) silindi. Etiketler sistem çalıştırılmadan önce belirlendi.
"listede_yok": deyim ya da 21 etikette karşılığı olmayan anlam; doğru davranış kelimeye dokunmamaktır.

Sayım çıktı metnine göre yapılır. İlk çalıştırmadan sonra yalnızca sayım düzeltildi (etiketler ve sistem aynı):
  - Derlemde ek ayrı yazıldığı için bulunamayan kelimeler (adet+miş, yüzünde+ki) baş kısmından eşleştirilir.
  - "El âlemin" kuralla düzeltildiği için kararlar listesinde yoktur; çıktıdan kontrol edilir.
  - 87. cümlede etiket doğru ama çıktı bozuk ("yaz evini" -> "yaz mevsiminde evini"); zararlı sayılır.
"""
import os
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

import pandas as pd
import zeyrek
from transformers import AutoTokenizer

from analiz_motoru import kopuk_ek_bul, metni_analiz_et
from gorulmemis_test import DEGISTIREN
from model_wsd import BertForTargetWSD


# SET 1: etiketi doğru olduğu hâlde açıklamalı çıktısı anlamı bozan cümleler (çıktılar okunarak bulundu)
ELLE_ZARARLI = {87}


def main():
    yol = "./berturk_span_model_v5"
    tokenizer = AutoTokenizer.from_pretrained(yol)
    model = BertForTargetWSD.from_pretrained(yol)
    model.eval()
    analyzer = zeyrek.MorphAnalyzer()
    sonuclar = [calistir(ad, dosya, tokenizer, model, analyzer) for ad, dosya in (
        ("SET 1", "dogal_metin_testi.csv"), ("SET 2", "dogal_metin_testi2.csv"))]
    pd.concat(sonuclar).to_csv("dogal_metin_testi_sonuclari.csv", index=False, encoding="utf-8-sig")


def calistir(ad, dosya, tokenizer, model, analyzer):
    print(f"\n===== {ad} ({dosya}) =====")
    df = pd.read_csv(dosya)

    satirlar = []
    for r in df.itertuples():
        s = metni_analiz_et(r.cumle, tokenizer, model, analyzer)
        k = next((k for k in s["kararlar"] if k[0].startswith(r.kelime)), None)
        tahmin, guven, uygulandi = (k[1], k[2], k[3]) if k else ("-", None, False)
        kopuk = kopuk_ek_bul(r.cumle, s["sescil"]) + kopuk_ek_bul(r.cumle, s["aciklamali"])
        degisti = uygulandi and tahmin in DEGISTIREN
        if k is None and r.hedef_kok == "alem" and "âlem" in s["sescil"].lower():
            degisti, tahmin = True, r.beklenen  # "el âlem" kalıbı: kural düzeltti
        if (ad == "SET 1" and r.no in ELLE_ZARARLI and "yaz mevsiminde evini" in s["aciklamali"]) or (degisti and (tahmin != r.beklenen or kopuk)):
            durum = "ZARARLI"
        elif r.beklenen in DEGISTIREN:
            durum = "DOĞRU" if degisti else "KAÇIRDI"
        else:
            durum = "DOĞRU"  # metin değişmemeliydi, değişmedi
        satirlar.append({"tahmin": tahmin, "guven": None if guven is None else round(guven * 100, 1),
                         "durum": durum, "sescil": s["sescil"], "aciklamali": s["aciklamali"]})
    df = pd.concat([df, pd.DataFrame(satirlar)], axis=1)
    df.insert(0, "set", ad)

    print(pd.crosstab(df.hedef_kok, df.durum).to_string())
    n, d = len(df), (df.durum == "DOĞRU").sum()
    g = df[df.beklenen.isin(DEGISTIREN)]
    print(f"\nDoğru: {d}/{n} (%{d/n*100:.1f}) | Kaçırılan: {(df.durum=='KAÇIRDI').sum()} | Zararlı: {(df.durum=='ZARARLI').sum()}")
    print(f"Değiştirilmesi gereken kelimeler: {(g.durum=='DOĞRU').sum()}/{len(g)} | Dokunulmaması gerekenler: "
          f"{(df.drop(g.index).durum=='DOĞRU').sum()}/{n-len(g)}")
    print(f"Karşılaştırma, metin hiç değiştirilmeseydi: {n-len(g)}/{n} (%{(n-len(g))/n*100:.1f})")
    print(df[df.durum != "DOĞRU"][["no", "kelime", "beklenen", "tahmin", "guven", "durum", "aciklamali"]].to_string())
    return df


if __name__ == "__main__":
    main()
