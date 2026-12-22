"""Zorlayıcı cümle regresyon testi.

Her değişiklikten sonra çalıştır:   py regresyon_testi.py
Bir şey bozulursa hangi cümlede, hangi kelimede olduğunu gösterir.

Her test: (cümle, sesçil çıktıda OLMASI gerekenler, açıklamalı çıktıda OLMASI gerekenler,
           sesçil çıktıda OLMAMASI gerekenler)
Kontrol büyük/küçük harfe duyarlıdır.
"""
import os
os.environ.setdefault("USE_TF", "0")  # Bilgisayarda TensorFlow/Keras 3 kuruluysa transformers onu yüklemeye çalışıp çöker; proje sadece PyTorch kullanır
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
import os
import sys

import zeyrek
from transformers import AutoTokenizer

from analiz_motoru import GUVEN_ESIGI, kopuk_ek_bul, metni_analiz_et
from model_wsd import BertForTargetWSD

TESTLER = [
    # --- aynı kelimenin iki anlamı aynı cümlede ---
    ("Halam hala hastanede yatıyor.", ["Halam hâlâ"], [], ["Hâlam"]),
    ("Kar yağarken dükkân bu ay iyi kar etti.", ["Kar yağarken", "iyi kâr etti"], [], []),
    ("Bu yaz bana her hafta bir mektup yaz.", ["mektup yaz."], ["Bu yaz mevsiminde"], []),
    ("Sağ elindeki yarayla depremden sağ kurtuldu.", ["Sağ elindeki"], ["canlı olarak kurtuldu"], []),
    ("Bayramda iki adet hediye almak bizim ailede eski bir adettir.", ["iki adet", "âdettir"], [], ["iki âdet"]),
    ("Minarenin alemini onaran usta bütün aleme meydan okudu.", ["alemini", "âleme"], [], ["âlemini"]),
    # --- âmâ / ama ---
    ("Ama olan dedem bastonla yürüdü.", ["Âmâ olan"], [], []),
    ("Babam yorgundu, ama yine de işe gitti.", ["yorgundu, ama yine"], [], ["âmâ"]),
    ("Çok yoruldu ama âmâ komşusuna yardım etti.", ["yoruldu ama", "âmâ komşusuna"], [], []),
    # --- ben ---
    ("Ben onun yanağındaki küçük beni severim.", ["Ben onun"], ["küçük cilt benini"], []),
    ("Kardeşim beni görünce el salladı.", ["Kardeşim beni görünce"], ["Kardeşim beni görünce"], ["cilt"]),
    ("Alnındaki koyu beni gösteren kadın, evdeki beni kimse anlamaz dedi.", [], ["koyu cilt benini", "evdeki beni"], []),
    # --- kâr ---
    ("Şirket bu çeyrekte büyük kar açıkladı.", ["büyük kâr"], [], []),
    ("Babam bu ay yine karda olduğumuzu söyledi.", ["kârda olduğumuzu"], [], []),
    ("Sabaha kadar yağan kar yüzünden okullar tatil edildi.", ["yağan kar yüzünden"], [], ["kâr"]),
    # --- kalıplar ---
    ("Sağ ol, sağ cebimdeki bileti sana veriyorum.", ["Sağ ol,"], ["Sağ ol,"], ["Hayatta"]),
    ("Sağ salim eve döndü.", ["Sağ salim"], ["Sağ salim"], []),
    ("El âlemin işine karışma.", ["El âlemin"], ["Başkalarının"], []),
    ("Elin sözüne bakıp kararını değiştirme.", [], ["Yabancının sözüne"], []),
    ("Eldeki veriler henüz yeterli değil.", ["Eldeki veriler"], ["Eldeki veriler"], ["Yabancı"]),
    ("Yaz tatilinde yazdığı kodu yayınladı.", ["Yaz tatilinde"], ["Yaz tatilinde"], []),
    ("Ölülerini sağ yanlarına yatırmak eski bir adetti.", ["sağ yanlarına", "âdetti"], ["sağ yanlarına"], []),
    ("Tarifte bir bardak kar suyu vardı.", ["kar suyu"], [], ["kâr"]),
    ("Kâr amacı gütmeyen dernek amacına ulaştı.", ["Kâr amacı", "amacına"], [], ["âmâ"]),
    ("Hala ile yeğen arasındaki bağ güçlüydü.", ["Hala ile"], [], ["Hâlâ"]),
    # --- ek birleştirici: tanınmayan ekte kelime korunmalı, "Yaz mevsimi ları" gibi bozuk çıktı olmamalı ---
    # --- deyimler: anlam değişmemeli ---
    ("Eli para görünce yüzü güldü.", ["yüzü güldü"], ["yüzü güldü"], ["suratı"]),
    ("Yüzü beyaz güller gibi solmuştu.", ["Yüzü beyaz"], ["Suratı beyaz"], []),
    ("Çocukların yüzü yıllarca hiç gülmedi.", ["yüzü yıllarca"], ["yüzü yıllarca"], ["suratı"]),
    ("Kadın ömrü boyunca rahat yüzü görmedi.", ["rahat yüzü"], ["rahat yüzü"], ["suratı"]),
    ("Yalanını herkesin içinde yüzüne vurdu.", ["yüzüne vurdu"], ["yüzüne vurdu"], ["suratına"]),
    ("Olayın iç yüzü sonradan anlaşıldı.", ["iç yüzü"], ["iç yüzü"], ["suratı"]),
    ("Yıkılmaya yüz tutmuş bir evdi.", ["yüz tutmuş"], ["yüz tutmuş"], ["surat"]),
    ("Devlet araziye el koymuştu.", ["el koymuştu"], ["el koymuştu"], ["yabancı"]),
    ("Yüzü rüzgârdan kızıl kızıl olmuştu ve gülümsüyordu.", ["Yüzü"], ["Suratı"], []),
    ("El kızı bu evde rahat edemez.", ["El kızı"], ["Yabancının kızı"], []),
    ("Ama hisselerdeki tek sorun bu değil.", ["Ama hisselerdeki"], ["Ama hisselerdeki"], ["Âmâ"]),
    ("Bu yaz evini satacak mısın?", ["yaz evini"], ["yaz evini"], ["mevsim"]),
    ("Yazları dedemin köyüne giderdik.", ["Yazları dedemin"], ["Yazları dedemin"], []),
    ("Sağlık bakanlığı yeni yüzey temizliği kuralları yazdı.", ["Sağlık", "yüzey"], ["Sağlık", "yüzey"], ["Hayatta", "surat"]),
    ("Bu yaz ona mektup yaz!", ["mektup yaz!"], ["Bu yaz mevsiminde ona"], []),
    ("Hala yeğenlerini çok severdi.", ["Hala yeğenlerini"], [], ["Hâlâ"]),
    ("Koluna yeni çıkan beni hemşireye gösterdi.", [], ["çıkan cilt benini"], []),
    ("Karlı bir kış gecesi bu çok karlı bir yatırım oldu.", ["Karlı bir kış", "çok kârlı bir yatırım"], [], []),
    ("El kızıyla evlendi ama el değmemiş bir köyde yaşıyor.", [], ["Yabancının kızıyla", "el değmemiş"], ["Yabancı değmemiş"]),
    ("Taraftarlar takımın yüzünü güldürdü, futbolun en tanınan yüzlerinden biri de oradaydı.", [], ["yüzünü güldürdü", "tanınan yüzlerinden"], []),
    ("Yaz transfer döneminde kitabını yazdı.", [], ["Yaz transfer"], ["mevsimi"]),
    ("Elif yüzündeki benden utanıyor ama bu kitap benden hediye.", [], ["suratındaki cilt beninden", "kitap benden hediye"], []),
    # --- yüz ---
    ("Yüz metre yüzdükten sonra yüzü bembeyaz olmuştu.", ["Yüz metre"], ["suratı bembeyaz"], []),
    ("Onun yüzünden toplantıya geç kaldık.", ["Onun yüzünden"], ["Onun yüzünden"], ["surat"]),
    ("Fiyatlar yüzde 3.5 arttı!", ["yüzde 3.5 arttı!"], [], []),
    # --- noktalama / biçim ---
    ('"Hâlâ gelmedin mi?" diye sordu.', ['"Hâlâ gelmedin mi?"'], [], []),
    ("Halamlar seni bekliyor!", ["Halamlar seni bekliyor!"], [], ["Hâlâmlar"]),
]


def main():
    model_yolu = "./berturk_span_model_v4"
    print(f"Model: {model_yolu} | Güven eşiği: %{GUVEN_ESIGI*100:.0f}\n")
    tokenizer = AutoTokenizer.from_pretrained(model_yolu)
    model = BertForTargetWSD.from_pretrained(model_yolu)
    model.eval()
    analyzer = zeyrek.MorphAnalyzer()

    basarili = 0
    belirsiz_toplam = 0
    for no, (cumle, sescil_olmali, acik_olmali, sescil_olmamali) in enumerate(TESTLER, 1):
        sonuc = metni_analiz_et(cumle, tokenizer, model, analyzer)
        hatalar = []
        hatalar += [f"sesçilde yok: '{p}'" for p in sescil_olmali if p not in sonuc["sescil"]]
        hatalar += [f"açıklamalıda yok: '{p}'" for p in acik_olmali if p not in sonuc["aciklamali"]]
        hatalar += [f"sesçilde olmamalı: '{p}'" for p in sescil_olmamali if p in sonuc["sescil"]]
        # Tam cümle denetimi: anlam doğru olsa bile ek birleştirme bozuk çıktı üretmemeli
        hatalar += [f"kopuk ek ({mod}): '{e}'" for mod in ("sescil", "aciklamali") for e in kopuk_ek_bul(cumle, sonuc[mod])]
        belirsizler = [k for k in sonuc["kararlar"] if not k[3]]
        belirsiz_toplam += len(belirsizler)

        if hatalar:
            print(f"❌ {no:02d}. {cumle}")
            print(f"      Sesçil    : {sonuc['sescil']}")
            print(f"      Açıklamalı: {sonuc['aciklamali']}")
            for h in hatalar:
                print(f"      -> {h}")
            for log in sonuc["loglar"]:
                print(f"         {log}")
        else:
            basarili += 1
            print(f"✅ {no:02d}. {cumle}")
        for kelime, tahmin, guven, _ in belirsizler:
            print(f"      ⚠️ belirsiz bırakıldı: '{kelime}' -> {tahmin} (%{guven*100:.0f})")

    print(f"\nSONUÇ: {basarili}/{len(TESTLER)} test geçti | Belirsiz bırakılan kelime: {belirsiz_toplam}")
    sys.exit(0 if basarili == len(TESTLER) else 1)


if __name__ == "__main__":
    main()
