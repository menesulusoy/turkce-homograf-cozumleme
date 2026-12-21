"""Uçtan uca test: sistem hedef kelimeleri KENDİSİ bulur, anlamına karar verir ve cümleyi düzenler.

Test cümlelerinde hiçbir işaret yoktur. Kontrol edilenler:
  - Sesçil çıktı birebir beklenen cümle mi? (doğru 'â' eklendi mi, yanlış eklenmedi mi)
  - Açıklamalı çıktıda olması / olmaması gereken ifadeler
Ayrıca her cümlede sistemin hangi kelimeleri hedef olarak bulduğu raporlanır.

Kullanım:   py uctan_uca_test.py
"""
import os
os.environ.setdefault("USE_TF", "0")  # Bilgisayarda TensorFlow/Keras 3 kuruluysa transformers onu yüklemeye çalışıp çöker; proje sadece PyTorch kullanır
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
import sys

import pandas as pd
import zeyrek
from transformers import AutoTokenizer

from analiz_motoru import kopuk_ek_bul, metni_analiz_et
from model_wsd import BertForTargetWSD

# (girdi, beklenen sesçil çıktı, açıklamalıda OLMALI, açıklamalıda OLMAMALI)
TESTLER = [
    # --- tuzak kelimeler: hedef kökle başlayan ama hedef olmayan kelimeler ---
    ("Karar verildi: kar yağışı yüzünden maç ertelendi.",
     "Karar verildi: kar yağışı yüzünden maç ertelendi.", ["kar yağışı yüzünden"], ["kâr"]),
    ("Kardeşim karşıdaki dükkânın bu yıl ciddi kar ettiğini söyledi.",
     "Kardeşim karşıdaki dükkânın bu yıl ciddi kâr ettiğini söyledi.", ["Kardeşim karşıdaki"], []),
    ("Halamın hali hala düzelmedi.",
     "Halamın hali hâlâ düzelmedi.", [], ["Hâlâmın"]),
    ("Halat koptu ama hala bağlı kalan bir kayık vardı.",
     "Halat koptu ama hala bağlı kalan bir kayık vardı.".replace("ama hala", "ama hâlâ"), [], ["âmâ"]),
    ("Amacımız âmâ vatandaşların hayatını kolaylaştırmak, ama bütçe yetersiz.",
     "Amacımız âmâ vatandaşların hayatını kolaylaştırmak, ama bütçe yetersiz.", [], ["Âmâcımız"]),
    ("Sağlık ocağının sağ tarafındaki eczane kapalıydı.",
     "Sağlık ocağının sağ tarafındaki eczane kapalıydı.", ["sağ tarafındaki"], ["hayatta", "Hayatta"]),
    ("Benzin fiyatları ben uyurken yine arttı.",
     "Benzin fiyatları ben uyurken yine arttı.", ["ben uyurken"], ["cilt"]),
    ("Yüzeyi pürüzsüz olan masaya yüzünü dayayıp uyudu.",
     "Yüzeyi pürüzsüz olan masaya yüzünü dayayıp uyudu.", ["Yüzeyi", "suratını dayayıp"], ["Suratı"]),
    ("Yüzyıllardır süren bu gelenek yüz kişiyle kutlandı.",
     "Yüzyıllardır süren bu gelenek yüz kişiyle kutlandı.", ["yüz kişiyle"], ["surat"]),
    ("Yazılı sınavda herkes aynı cevabı yazmış.",
     "Yazılı sınavda herkes aynı cevabı yazmış.", ["Yazılı", "yazmış"], ["mevsim"]),
    ("Kardan adamın burnuna havuç taktık.",
     "Kardan adamın burnuna havuç taktık.", [], ["kâr"]),
    ("Elma bahçesinde el ele tutuşan çocuklar şarkı söylüyordu.",
     "Elma bahçesinde el ele tutuşan çocuklar şarkı söylüyordu.", ["el ele"], ["yabancı", "Yabancı"]),
    # --- homograflar: doğru 'â' eklenmeli ---
    ("Bu adetin kökeni Orta Asya'ya dayanıyor.",
     "Bu âdetin kökeni Orta Asya'ya dayanıyor.", [], []),
    ("Ticarette kar marjı düşük olsa da hala ayakta kalabildik.",
     "Ticarette kâr marjı düşük olsa da hâlâ ayakta kalabildik.", [], []),
    ("Şirketin kârlılığı ve karı geçen yıla göre arttı.",
     "Şirketin kârlılığı ve kârı geçen yıla göre arttı.", [], []),
    ("Sosyete alemi bu düğünü aylarca konuştu.",
     "Sosyete âlemi bu düğünü aylarca konuştu.", [], []),
    ("Minarenin alemi yıldırım düşünce eğildi.",
     "Minarenin alemi yıldırım düşünce eğildi.", [], ["âlemi"]),
    ("Ama olmasına rağmen yüzlerce kitabı ezbere biliyordu.",
     "Âmâ olmasına rağmen yüzlerce kitabı ezbere biliyordu.", [], []),
    ("Kutuda kaç adet kalem kaldı?",
     "Kutuda kaç adet kalem kaldı?", [], ["âdet"]),
    # --- açıklamalı mod dönüşümleri ---
    ("Depremde enkaz altında kalan kedi, üç gün sonra sağ olarak kurtarıldı.",
     "Depremde enkaz altında kalan kedi, üç gün sonra sağ olarak kurtarıldı.", ["canlı olarak kurtarıldı"], ["hayatta olarak"]),
    ("Annem çenesindeki beni aldırmak istiyor.",
     "Annem çenesindeki beni aldırmak istiyor.", ["çenesindeki cilt benini"], []),
    ("Yazın ortasında kar yağması herkesi şaşırttı.",
     "Yazın ortasında kar yağması herkesi şaşırttı.", ["Yaz mevsiminin ortasında"], ["kâr"]),
    ("Yaz gelince yazlığa gideriz.",
     "Yaz gelince yazlığa gideriz.", ["Yaz mevsimi gelince", "yazlığa"], []),
    ("Yüz yüze görüşmede yüzüme baktı ve yüz lira istedi.",
     "Yüz yüze görüşmede yüzüme baktı ve yüz lira istedi.", ["Yüz yüze", "suratıma baktı", "yüz lira"], []),
    ("Sağ kolunu kaldıran öğrenci cevabı yazdı.",
     "Sağ kolunu kaldıran öğrenci cevabı yazdı.", ["Sağ kolunu"], ["Hayatta"]),
    ("Ben, beni anlayan insanları severim.",
     "Ben, beni anlayan insanları severim.", ["Ben, beni anlayan"], ["cilt"]),
    ("Yazın köyde kalırız, kışın şehre döneriz.",
     "Yazın köyde kalırız, kışın şehre döneriz.", ["Yaz mevsiminde köyde"], []),
    ("Lütfen adınızı buraya yazın.",
     "Lütfen adınızı buraya yazın.", ["buraya yazın."], ["mevsim"]),
    # --- biçim: küçük harf, noktalamasız, büyük harf ---
    ("hala diyorum ki ama olan amcaya yardım edin",
     "hâlâ diyorum ki âmâ olan amcaya yardım edin", [], []),
    ("KAR YAĞIŞI NEDENİYLE OKULLAR TATİL EDİLDİ.",
     "KAR YAĞIŞI NEDENİYLE OKULLAR TATİL EDİLDİ.", [], ["KÂR"]),
    ("Halam geldi. Hala da bekliyor. Hâlâ gelmedin mi?",
     "Halam geldi. Hâlâ da bekliyor. Hâlâ gelmedin mi?", [], []),
    ("Bu yaz, geçen yazdan daha sıcak geçti ama kimse şikâyet etmedi.",
     "Bu yaz, geçen yazdan daha sıcak geçti ama kimse şikâyet etmedi.", [], ["âmâ"]),
]


def main():
    model_yolu = "./berturk_span_model_v4"
    tokenizer = AutoTokenizer.from_pretrained(model_yolu)
    model = BertForTargetWSD.from_pretrained(model_yolu)
    model.eval()
    analyzer = zeyrek.MorphAnalyzer()

    veri = pd.read_csv("new_veri_seti_v4_tgt.csv")
    veri_cumleleri = set(veri["orjinal_cumle"].str.lower().str.strip())

    gecen = 0
    for no, (girdi, beklenen_sescil, acik_olmali, acik_olmamali) in enumerate(TESTLER, 1):
        assert girdi.lower().strip() not in veri_cumleleri, f"Veri setinde var: {girdi}"
        sonuc = metni_analiz_et(girdi, tokenizer, model, analyzer)
        hatalar = []
        if sonuc["sescil"] != beklenen_sescil:
            hatalar.append(f"sesçil farklı -> beklenen: {beklenen_sescil}")
        hatalar += [f"açıklamalıda yok: '{p}'" for p in acik_olmali if p not in sonuc["aciklamali"]]
        hatalar += [f"açıklamalıda olmamalı: '{p}'" for p in acik_olmamali if p in sonuc["aciklamali"]]
        hatalar += [f"kopuk ek ({mod}): '{e}'" for mod in ("sescil", "aciklamali") for e in kopuk_ek_bul(girdi, sonuc[mod])]
        bulunanlar = [f"{k[0]}→{k[1]}" for k in sonuc["kararlar"]]
        isaret = "✅" if not hatalar else "❌"
        gecen += not hatalar
        print(f"{isaret} {no:02d}. {girdi}")
        print(f"      Bulunan hedefler: {', '.join(bulunanlar) or '-'}")
        if hatalar:
            print(f"      Sesçil    : {sonuc['sescil']}")
            print(f"      Açıklamalı: {sonuc['aciklamali']}")
            for h in hatalar:
                print(f"      -> {h}")
            for log in sonuc["loglar"]:
                print(f"         {log}")
    print(f"\nSONUÇ: {gecen}/{len(TESTLER)} cümle tamamen doğru")
    sys.exit(0 if gecen == len(TESTLER) else 1)


if __name__ == "__main__":
    main()
