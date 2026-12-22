"""Hibrit Target-Span WSD analiz motoru.

app.py (Streamlit arayüzü) ve regresyon_testi.py bu modülü kullanır;
böylece arayüzde gördüğün sonuçla testteki sonuç birebir aynıdır.
"""
import re

import nltk
import torch

# punkt paketleri sadece bilgisayarda yoksa indirilir (her açılışta internete bağlanıp beklemesin)
for _paket in ("punkt", "punkt_tab"):  # yeni nltk sürümleri punkt_tab ister
    try:
        nltk.data.find(f"tokenizers/{_paket}")
    except LookupError:
        try:
            nltk.download(_paket, quiet=True)
        except Exception:
            pass

# Model bu olasılığın altındaysa kelimeye DOKUNULMAZ (yanlış 'â' / yanlış açıklama yerine orijinal kalır).
# Kuralın tek etikete indirdiği durumlar bu eşikten etkilenmez.
GUVEN_ESIGI = 0.80

hedef_kokler = ["kar", "kâr", "hala", "hâlâ", "ama", "âmâ", "adet", "âdet", "alem", "âlem", "yüz", "el", "yaz", "sağ", "ben"]
fiil_kok_esleme = {"yüzmek": "yüz", "yazmak": "yaz"}

# Zeyrek bir kelimeyi hem hedef kökten hem de daha uzun, gerçek bir kökten çözümleyebilir
# (amacı -> amaç / âmâ, yüzeyi -> yüzey / yüz, sağlık -> sağlık / sağ). Daha uzun kök kelimeyi
# açıklıyorsa kelime hedef sayılmaz. Bu listedekiler nadir/yanıltıcı rakip köklerdir, yok sayılır.
RAKIP_KOK_YOKSAY = {"karı", "karımak", "karl", "halas", "halâs", "am", "be", "benz", "beniz", "bende"}
_YUMUSAMA = {"ç": "c", "k": "ğ", "p": "b", "t": "d"}


def _norm(metin):
    return metin.lower().replace("\u0307", "").replace("â", "a").replace("î", "i").replace("û", "u")


def daha_uzun_rakip_kok(kelime, hedef_kok, lemmalar):
    """Kelimeyi hedef kökten daha iyi açıklayan uzun bir kök varsa onu döndürür."""
    k = _norm(kelime)
    for lemma in lemmalar:
        l = lemma.lower().replace("\u0307", "")
        if l in hedef_kokler or l in fiil_kok_esleme or l in RAKIP_KOK_YOKSAY:
            continue
        if l.endswith(("mak", "mek")):  # fiil lemması: kökünü al (sağlamak -> sağla)
            l = l[:-3]
        ln = _norm(l)
        if len(ln) <= len(_norm(hedef_kok)):
            continue
        yumusak = ln[:-1] + _YUMUSAMA.get(ln[-1], ln[-1])
        if k.startswith(ln) or k.startswith(yumusak):
            return lemma
    return None

model_input_mapper = {
    "kar": "kar", "kâr": "kar", "hala": "hala", "hâlâ": "hala", "ama": "ama", "âmâ": "ama",
    "adet": "adet", "âdet": "adet", "alem": "alem", "âlem": "alem",
    "yüz": "yuz", "el": "el", "yaz": "yaz", "sağ": "sag", "ben": "ben"
}

gecerli_etiketler_siniri = {
    "kar": ["hava_olayi", "finansal_kazanc"], "hala": ["akraba", "henuz_zaman"],
    "ama": ["baglac_fakat", "gorme_engelli"], "adet": ["sayi_tane", "gelenek_regl"],
    "alem": ["bayrak_minare_tepesi", "evren_toplum_eglence"], "yuz": ["sayi", "surat", "eylem_yuzmek"],
    "el": ["organ", "yabanci_baskasi"], "yaz": ["mevsim", "eylem_yazmak"],
    "sag": ["yon_sol_zitti", "canli_yasayan"], "ben": ["kisi_zamiri", "cilt_lekesi"]
}

homograf_donusumler = {
    "finansal_kazanc": "kâr",
    "henuz_zaman": "hâlâ",
    "gorme_engelli": "âmâ",
    "gelenek_regl": "âdet",
    "evren_toplum_eglence": "âlem"
}

es_sesli_donusumler = {
    "surat": "surat",
    "yabanci_baskasi": "yabancı",
    "canli_yasayan": "hayatta",
    "cilt_lekesi": "cilt beni",
    "mevsim": "yaz mevsimi"
}

def akilli_ek_birlestirici(eski_kok, yeni_kok, orjinal_kelime):
    def harf_temizle(metin):
        return metin.lower().replace("\u0307", "").replace("â", "a").replace("î", "i").replace("û", "u")

    kesme_eki = ""
    if "'" in orjinal_kelime:
        parcalar = orjinal_kelime.split("'", 1)
        orjinal_kelime = parcalar[0]
        kesme_eki = "'" + parcalar[1]

    kucuk_orjinal_temiz = harf_temizle(orjinal_kelime)
    eski_kok_temiz = harf_temizle(eski_kok)

    if not kucuk_orjinal_temiz.startswith(eski_kok_temiz):
        return yeni_kok + kesme_eki

    ek = orjinal_kelime[len(eski_kok):].lower().replace("\u0307", "")
    if not ek:
        return yeni_kok + kesme_eki

    if yeni_kok == "yabancı":
        yabanci_ekler = {
            "in": "nın", "i": "yı", "e": "ya", "im": "m",
            "indeki": "nın elindeki", "inde": "nın elinde",
            "inden": "nın elinden", "leri": "lar", "ler": "lar"
        }
        if ek not in yabanci_ekler:
            return None  # Tanınmayan ek: kelimeyi bozmak yerine olduğu gibi bırak
        return "yabancı" + yabanci_ekler[ek] + kesme_eki

    if yeni_kok in ("yaz mevsimi", "yaz mevsiminde"):
        ozel_ekler = {"ı": "ni", "a": "ne", "ın": "nin", "da": "nde", "dan": "nden", "lar": "leri"}
        if ek not in ozel_ekler:
            return None  # "Yazları" gibi tanınmayan ek: "Yaz mevsimi ları" üretmek yerine kelimeyi koru
        return "yaz mevsimi" + ozel_ekler[ek] + kesme_eki

    if yeni_kok == "cilt beni":
        ozel_ekler = {
            "i": "cilt benini", "e": "cilt benine", "in": "cilt beninin",
            "de": "cilt beninde", "den": "cilt beninden",
            "ler": "cilt benleri", "leri": "cilt benlerini", "lerim": "cilt benlerim"
        }
        if ek not in ozel_ekler:
            return None  # Tanınmayan ek: kelimeyi koru
        return ozel_ekler[ek] + kesme_eki

    if yeni_kok in ("canlı olarak", "hayatta"):
        return yeni_kok + kesme_eki

    ki_eki = ""
    if ek.endswith(("ki", "kiler", "kini", "kine", "kinde", "kinden")):
        idx_ki = ek.rfind("ki")
        ki_eki = ek[idx_ki:]
        ek = ek[:idx_ki]

    sesliler = "aeıioöuü"
    son_sesli = [h for h in harf_temizle(yeni_kok) if h in sesliler]
    if not son_sesli:
        return yeni_kok + ek + ki_eki + kesme_eki
    aktif_sesli = son_sesli[-1]
    yeni_ek = ""

    for harf in ek:
        k_harf = harf.lower()
        if k_harf in sesliler:
            if k_harf in ['a', 'e']: yeni_harf = 'a' if aktif_sesli in ['a', 'ı', 'o', 'u'] else 'e'
            elif k_harf in ['ı', 'i', 'u', 'ü']:
                if aktif_sesli in ['a', 'ı']: yeni_harf = 'ı'
                elif aktif_sesli in ['e', 'i']: yeni_harf = 'i'
                elif aktif_sesli in ['o', 'u']: yeni_harf = 'u'
                elif aktif_sesli in ['ö', 'ü']: yeni_harf = 'ü'
            else: yeni_harf = k_harf
            yeni_ek += yeni_harf.upper() if harf.isupper() else yeni_harf
            aktif_sesli = yeni_harf.lower()
        else:
            yeni_ek += harf

    sert_sessizler = "fstkçşhp"
    if yeni_kok[-1].lower() in sert_sessizler and yeni_ek:
        if yeni_ek[0].lower() == 'd': yeni_ek = ('t' if yeni_ek[0].islower() else 'T') + yeni_ek[1:]
        elif yeni_ek[0].lower() == 'c': yeni_ek = ('ç' if yeni_ek[0].islower() else 'Ç') + yeni_ek[1:]

    if yeni_kok[-1].lower() in sesliler and yeni_ek and yeni_ek[0].lower() in sesliler:
        if yeni_ek[0].lower() not in ['y', 'n', 's', 'ş']: yeni_ek = "y" + yeni_ek

    return yeni_kok + yeni_ek + ki_eki + kesme_eki

# Test yardımcısı: ek birleştiricinin köke yapıştıramayıp boşlukla bıraktığı kopuk ekleri bulur
# (ör. "Yaz mevsimi ları"). Girdide zaten ayrı kelime olarak geçenler sayılmaz.
KOPUK_EKLER = {"ı", "i", "u", "ü", "a", "e", "ın", "in", "un", "ün", "da", "de", "ta", "te", "dan", "den",
               "lar", "ler", "ları", "leri", "ların", "lerin", "larda", "lerde", "nın", "nin", "nda", "nde",
               "ndan", "nden", "yı", "yi", "ya", "ye", "sı", "si", "su", "sü", "ki", "ım", "im", "ımız", "imiz"}

def kopuk_ek_bul(orjinal, cikti):
    girdi = {w.lower() for w in re.findall(r"\w+", orjinal)}
    return [w for w in re.findall(r"\w+", cikti) if w.lower() in KOPUK_EKLER and w.lower() not in girdi]

# Deyim koruması: (hedef kelime, önceki kelime ya da None, sonraki 1-3 kelimeden biri ya da None)
# Deyimde kelime gerçek anlamında değildir; "yüzü güldü" -> "suratı güldü" gibi bir değişiklik anlamı bozar.
DEYIMLER = [(re.compile(h), o and re.compile(o), n and re.compile(n)) for h, o, n in [
    # yüz: gülmek, kızarmak, ağartmak, vurmak, kapatmak ...
    (r"yüz\w+", None, r"gül(?!ümse|le)\w+"),                      # yüzü güldü, yüzüne gülen, yüzü hiç gülmedi
    (r"yüz\w+", None, r"(kızar|ağar|ekşi|asıl|asık|tutma)\w*"),  # yüzü kızardı, yüzünü ağarttı, yüzü tutmadı
    (r"yüzü(m|n|müz|nüz)?|yüzleri", None, r"(yok|ak|kara)(tu|tur|muş|sa)?"),  # yüzüm yok, yüzü ak
    (r"yüzü\w*e|yüzlerine", None, r"(vur|kapa|çarp)\w*"),       # yüzüne vurdu, kapıyı yüzüne kapattı
    (r"yüzü|yüzünü", r"rahat|gün|para|güneş|insan|ekmek|iyilik|huzur", None),  # rahat yüzü görmedi, gün yüzü
    (r"yüz\w+", r"iç|dış|su|yer|gök|ön|arka|öteki|diğer|öbür", None),  # iç yüzü, su yüzüne: yüzey / taraf anlamı
    (r"yüzle", r"ne|hangi", None),                              # ne yüzle geldin
    (r"yüz", None, r"(tut|ver|bul|çevir|göz|kara|akı|kızart)\w*"),  # yıkılmaya yüz tutmuş, yüz verme, yüz karası
    (r"yüzünün", None, r"akıyla"),
    # el: "yabancı" sanılabilecek yalın kullanımlar
    (r"el", None, r"(koy|kon|çek|at(?!eş)|uzat|sık|salla|et(?!ek)|ver|bas|çabuk|yord|birliğ|altı|yazı|bomba|sanat|fener|çanta|kitab|araba|ayak|sürme|kald)\w*"),
]]

def deyim_mi(kelimeler, i):
    """Hedef kelime bir deyimin parçasıysa True. "el" ve yalın "yüz" için yalnız hemen sonraki kelimeye bakılır."""
    kucuk = [k.lower().replace("\u0307", "") for k in kelimeler]
    pencere = []
    for k in kucuk[i + 1:i + (2 if kucuk[i] in ("el", "yüz") else 4)]:
        if not k.isalpha():
            break  # noktalama: deyim burada biter
        pencere.append(k)
    onceki = kucuk[i - 1] if i > 0 else ""
    for hedef, once, sonra in DEYIMLER:
        if hedef.fullmatch(kucuk[i]) and (once is None or once.fullmatch(onceki)) and (
                sonra is None or any(sonra.fullmatch(k) for k in pencere)):
            return True
    return False

def buyuk_harf_uyarla(orjinal, yeni):
    if orjinal.istitle():
        return yeni[0].upper() + yeni[1:] if yeni else yeni
    if orjinal.isupper():
        return yeni.upper()
    return yeni

def temizle_noktalama(liste):
    metin = " ".join(liste)
    # nltk tırnak dönüşümünü geri al: `` Halam '' -> "Halam"
    metin = metin.replace("`` ", '"').replace(" ''", '"').replace("``", '"').replace("''", '"')
    metin = re.sub(r"\s+([,.;:!?…)\]])", r"\1", metin)   # noktalama öncesi boşluğu sil
    metin = re.sub(r"([(\[])\s+", r"\1", metin)          # parantez sonrası boşluğu sil
    return metin


def metni_analiz_et(metin, tokenizer, model, analyzer, guven_esigi=GUVEN_ESIGI):
    korunacak_kaliplar = {
        "sağ salim": "sağ_salim", "yüz metre": "yüz_metre", "yüz yüze": "yüz_yüze", "elde edilen": "elde_edilen",
        "kaç adet": "kaç_adet", "kaç âdet": "kaç_âdet", "birkaç adet": "birkaç_adet",
        "elin sözüne": "elin_sözüne", "elin sözü": "elin_sözü",
        # teşekkür kalıbı: "sağ olarak / sağ olsaydı" eşleşmez, bunlar modele gider
        "sağ olun": "sağ_olun", "sağ olsun": "sağ_olsun", "sağ olsunlar": "sağ_olsunlar", "sağ ol": "sağ_ol",
        r"el [aâ]lem\w*": "el_âlem (ekli)", r"el değ\w*": "el_değ (organ deyimi)", r"el yapımı\w*": "el_yapımı", r"el emeği\w*": "el_emeği", r"el işi\w*": "el_işi", r"yüz\w* güldür\w*": "yüzünü_güldür (deyim)", r"(?:tanınan|tanıdık|bilinen|ünlü|yeni|genç|eski) yüz(?:ler|ü|leri|lerden|lerinden|lerinin|lerini)\w*": "tanınan_yüzler (mecaz: kişi)"  # regex: el âlem, el âlemin, el aleme...
    }

    metin_islenmis = metin
    for kalip in korunacak_kaliplar:
        # Orijinal büyük/küçük harfi koru: "Sağ salim" -> "Sağ_salim"
        metin_islenmis = re.sub(
            rf"(?i)\b{kalip}\b",
            lambda m: m.group(0).replace(" ", "_"),
            metin_islenmis
        )

    # Noktalamayı koruyarak ve ondalık sayıları (3.5) bölmeden cümlelere ayır
    cumleler_ham = re.split(r'(?<=[.;!?…])\s+', metin_islenmis.strip())
    sescil_cumleler = []
    aciklamali_cumleler = []
    loglar = []
    kararlar = []  # (kelime, tahmin, olasılık, uygulandı_mı)

    sayi_belirtecleri = {
        "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz",
        "dokuz", "on", "yüz", "bin", "birkaç", "kaç", "çok", "az"
    }
    zaman_sifatlari = {"geçen", "bu", "gelecek", "önümüzdeki", "her", "ertesi"}
    # 'âmâ' sıfatından sonra tipik gelen kelimeler
    ama_isim_takipcileri = {
        "olan", "kalan", "olarak", "bir", "adam", "kadın", "çocuk", "birey", "kişi",
        "yaşlı", "dilenci", "şair", "müzisyen", "ozan", "biri", "birine", "birini"
    }
    # Cümle başı "Ama" bunlardan önce "âmâ" olabilir ("Ama vatandaşlar için…"): kural uygulanmaz, model karar verir
    ama_kisi_kokleri = ("olma", "vatandaş", "birey", "kişi", "insan", "kullanıcı", "yolcu", "öğrenci", "çocuk", "adam",
                        "kadın", "genç", "yaşlı", "hasta", "müşteri", "komşu", "arkadaş", "sporcu", "yazar", "müzisyen")
    # "yaz" + bu kelimeler zaten mevsim olduğunu açıkça söyler
    yaz_tamlama_ekleri = ("tatil", "ay", "mevsim", "gün", "akşam", "gece", "sabah", "okul", "kamp", "sıcak", "dönem", "sezon", "saati", "transfer", "festival", "konser", "kurs", "indirim", "koleksiyon", "evi", "evler")
    # Ünlüyle bitse de iyelik eki almamış kelimeler: "Yazın dışarı çıkarım" tamlama değildir ("yazın ortası" tamlamadır)
    iyelik_olmayanlar = {
        "dışarı", "içeri", "yukarı", "ileri", "geri", "aynı", "bazı", "hangi", "kendi", "yeni", "eski", "iki", "yedi", "altı",
        "yirmi", "şimdi", "belki", "sanki", "gibi", "bizi", "sizi", "seni", "beni", "onu", "bunu", "şunu", "bizimki", "su", "bu", "şu",
        "ona", "buna", "sana", "bana", "daha", "hepsi", "herkesi", "birini", "burada", "orada", "yine", "bile"
    }
    ben_niteleyicileri = {
        "küçük", "minik", "ufak", "koyu", "siyah", "kahverengi", "büyük", "kocaman",
        "belirgin", "şüpheli", "kabarık", "yeni"
    }

    for cumle in cumleler_ham:
        if not cumle.strip():
            continue
        kelimeler = nltk.word_tokenize(cumle)
        sescil_kelimeler = []
        aciklamali_kelimeler = []

        for i, kelime in enumerate(kelimeler):
            if "_" in kelime:
                temiz_kalip = kelime.replace("_", " ")
                sescil_kelimeler.append(temiz_kalip)
                if temiz_kalip.lower().startswith(("el âlem", "el alem")):
                    sescil_kalip = re.sub(r"(?i)alem", lambda m: "Âlem" if m.group(0)[0].isupper() else "âlem", temiz_kalip)
                    sescil_kelimeler[-1] = sescil_kalip
                    ek = temiz_kalip[len("el alem"):].lower()
                    acik_ekler = {"": "başkaları", "in": "başkalarının", "e": "başkalarına", "i": "başkalarını", "den": "başkalarından", "de": "başkalarında"}
                    acik_kalip = acik_ekler.get(ek, sescil_kalip)
                    if temiz_kalip[0].isupper():
                        acik_kalip = acik_kalip[0].upper() + acik_kalip[1:]
                    aciklamali_kelimeler.append(acik_kalip)
                    loglar.append(f"🛡️ KALIP: '{temiz_kalip}' -> Sesçil: '{sescil_kalip}' | Açıklamalı: '{acik_kalip}'")
                elif temiz_kalip.lower().startswith("sağ ol"):
                    aciklamali_kelimeler.append(temiz_kalip)
                    loglar.append(f"🛡️ KORUNDU (Teşekkür kalıbı): '{temiz_kalip}'")
                elif "elin söz" in temiz_kalip.lower():
                    acik_kalip = re.sub(r"(?i)^elin", lambda m: buyuk_harf_uyarla(m.group(0), "yabancının"), temiz_kalip)
                    aciklamali_kelimeler.append(acik_kalip)
                    loglar.append(f"🛡️ KALIP: '{temiz_kalip}' -> Açıklamalı: '{acik_kalip}'")
                else:
                    aciklamali_kelimeler.append(temiz_kalip)
                    loglar.append(f"🛡️ KORUNDU (Kalıp): '{temiz_kalip}'")
                continue

            temiz_analiz_kelimesi = kelime.split("'")[0]
            if not temiz_analiz_kelimesi.isalpha():
                sescil_kelimeler.append(kelime)
                aciklamali_kelimeler.append(kelime)
                continue

            kucuk_kelime = temiz_analiz_kelimesi.lower().replace("\u0307", "")

            # "beni/bende/benden" önünde niteleyici varsa (küçük beni, yanağındaki beni) cilt lekesi olabilir -> modele bırak
            onceki_kelime = kelimeler[i - 1].lower().replace("\u0307", "") if i > 0 else ""
            ben_niteleyici_var = (
                onceki_kelime in ben_niteleyicileri
                or onceki_kelime.endswith(("daki", "deki", "taki", "teki"))
                # sıfat-fiil: "koluna yeni çıkan beni", "yüzünde beliren beni" -> zamir olmayabilir, modele bırak
                or (len(onceki_kelime) >= 4 and onceki_kelime.endswith(("an", "en")) and onceki_kelime not in ("zaman", "hemen", "neden", "nereden", "birden", "önceden", "yeniden"))
            )
            if kucuk_kelime == "bana" or (
                kucuk_kelime in ["beni", "benim", "bende", "benden"] and not ben_niteleyici_var
            ) or (kucuk_kelime == "ben" and kelime.istitle() and not ben_niteleyici_var):
                sescil_kelimeler.append(kelime)
                aciklamali_kelimeler.append(kelime)
                loglar.append(f"🛡️ KORUNDU (Zamir): '{kelime}'")
                continue

            if kucuk_kelime in ["elde", "elden", "ele", "elini", "elimi", "eline", "eldeki", "eldekiler", "eldekileri", "eldekini"]:
                sescil_kelimeler.append(kelime)
                aciklamali_kelimeler.append(kelime)
                loglar.append(f"🛡️ KORUNDU (Deyim): '{kelime}'")
                continue

            if kucuk_kelime == "yüzünden":
                sescil_kelimeler.append(kelime)
                aciklamali_kelimeler.append(kelime)
                loglar.append(f"🛡️ KORUNDU (Sebep): '{kelime}'")
                continue

            if deyim_mi(kelimeler, i):
                sescil_kelimeler.append(kelime)
                aciklamali_kelimeler.append(kelime)
                loglar.append(f"🛡️ KORUNDU (Deyim): '{' '.join(kelimeler[max(i - 1, 0):i + 3])}'")
                continue

            parses = analyzer.analyze(temiz_analiz_kelimesi)
            bulunan_kok = None
            pos_kumesi = set()
            fiil_kokenli = False
            if parses:
                for parse in parses[0]:
                    kucuk_kok = parse.lemma.lower().replace("\u0307", "")
                    if kucuk_kok in fiil_kok_esleme:
                        kucuk_kok = fiil_kok_esleme[kucuk_kok]
                    if kucuk_kok in hedef_kokler:
                        bulunan_kok = kucuk_kok
                        pos_kumesi.add(str(parse.pos).lower())
                        if "verb" in str(parse).lower() or "fiil" in str(parse).lower():
                            fiil_kokenli = True

            # "yazın" çok anlamlı (yaz mevsiminde / senin yazın / edebiyat / yazınız): rakip kök kontrolü yapılmaz, model karar verir
            if bulunan_kok and parses and kucuk_kelime != "yazın":
                rakip = daha_uzun_rakip_kok(temiz_analiz_kelimesi, bulunan_kok, [p.lemma for p in parses[0]])
                if rakip:
                    sescil_kelimeler.append(kelime)
                    aciklamali_kelimeler.append(kelime)
                    loglar.append(f"🛡️ KORUNDU (Farklı kök: {rakip}): '{kelime}'")
                    continue

            if bulunan_kok:
                ai_hedef_kelimesi = model_input_mapper[bulunan_kok]
                izin_verilen_etiketler = gecerli_etiketler_siniri[ai_hedef_kelimesi].copy()

                has_noun = any("noun" in p or "isim" in p for p in pos_kumesi)
                has_verb = fiil_kokenli or any("verb" in p or "fiil" in p for p in pos_kumesi)
                has_adj = any("adj" in p or "sıfat" in p for p in pos_kumesi)
                has_num = any("num" in p or "sayı" in p for p in pos_kumesi)
                has_adv = any("adv" in p or "zarf" in p for p in pos_kumesi)

                onceki = kelimeler[i - 1].lower().replace("\u0307", "") if i > 0 else ""
                sonraki = kelimeler[i + 1].lower().replace("\u0307", "") if i + 1 < len(kelimeler) else ""

                if ai_hedef_kelimesi == "yaz":
                    if has_verb and not (has_noun or has_adj):
                        izin_verilen_etiketler = ["eylem_yazmak"]
                    elif kucuk_kelime == "yaz" and onceki in zaman_sifatlari and sonraki.isalpha():
                        # "bu yaz ona…", "her yaz köye…": zaman sıfatı + cümle içinde 'yaz' = mevsim
                        izin_verilen_etiketler = ["mevsim"]
                elif ai_hedef_kelimesi == "yuz":
                    if kucuk_kelime.startswith(("yüzde", "yüzlerce", "yüzlük")):
                        izin_verilen_etiketler = ["sayi"]
                    elif has_verb and not (has_noun or has_adj or has_num):
                        izin_verilen_etiketler = ["eylem_yuzmek"]
                    elif has_num and not (has_noun or has_adj or has_verb):
                        izin_verilen_etiketler = ["sayi"]
                    elif pos_kumesi and not has_verb and kucuk_kelime != "yüz":
                        izin_verilen_etiketler = ["sayi", "surat"]
                elif ai_hedef_kelimesi == "hala":
                    if "â" not in kucuk_kelime and sonraki in ("ile", "ve", "veya", "yla", "yle"):
                        izin_verilen_etiketler = ["akraba"]  # "hala ile yeğen", "hala ve amca": isim kullanımı
                    elif "â" in kucuk_kelime:  # Zeyrek çıplak "hala"ya hep zarf da dediği için has_adv güvenilir değil; karar modele kalır
                        izin_verilen_etiketler = ["henuz_zaman"]
                    elif len(kucuk_kelime) > 4:
                        izin_verilen_etiketler = ["akraba"]
                elif ai_hedef_kelimesi == "kar":
                    if "â" in kucuk_kelime:
                        izin_verilen_etiketler = ["finansal_kazanc"]
                    elif sonraki.startswith(("et", "ed")) or (
                        kucuk_kelime in ("karda", "karlı", "karlılık") and sonraki.startswith(("ol", "değil", "kap", "çık"))
                    ) or kucuk_kelime.startswith("karlılı") or (kucuk_kelime.startswith("karlı") and sonraki.startswith(("yatırım", "şirket", "iş", "ticaret", "satış", "hisse", "proje"))):
                        izin_verilen_etiketler = ["finansal_kazanc"]
                elif ai_hedef_kelimesi == "alem":
                    if "â" in kucuk_kelime:
                        izin_verilen_etiketler = ["evren_toplum_eglence"]
                elif ai_hedef_kelimesi == "ama":
                    if "â" in kucuk_kelime or (len(kucuk_kelime) > 3 and not kucuk_kelime.startswith("aması")):
                        izin_verilen_etiketler = ["gorme_engelli"]
                    elif (i == 0 or onceki in (",", ";", "``", '"', "“", "-", "–")) and sonraki not in ama_isim_takipcileri and not sonraki.startswith(ama_kisi_kokleri):
                        izin_verilen_etiketler = ["baglac_fakat"]
                elif ai_hedef_kelimesi == "adet":
                    if "â" in kucuk_kelime:
                        izin_verilen_etiketler = ["gelenek_regl"]
                    elif onceki in sayi_belirtecleri or onceki.isdigit():
                        izin_verilen_etiketler = ["sayi_tane"]
                elif ai_hedef_kelimesi == "sag":
                    if any(sonraki.startswith(k) for k in ("kurtul", "kal", "çık", "bırak", "yakala", "salim")):
                        izin_verilen_etiketler = ["canli_yasayan"]

                # Tam cümleyi kesmeden yalnızca hedef kelimeyi [TGT] ... [/TGT] ile işaretle
                tgt_kelimeler = kelimeler[:i] + [f"[TGT] {kelime} [/TGT]"] + kelimeler[i + 1:]
                model_cumlesi = temizle_noktalama(tgt_kelimeler).replace("_", " ")

                izin_verilen_idler = [model.config.label2id[isim] for isim in izin_verilen_etiketler]
                inputs = tokenizer(ai_hedef_kelimesi, model_cumlesi, return_tensors="pt", padding="max_length", truncation=True, max_length=128)

                with torch.no_grad():
                    logits = model(**inputs).logits[0]
                    filtrelenmis_logits = torch.full_like(logits, float('-inf'))
                    for idx in izin_verilen_idler:
                        filtrelenmis_logits[idx] = logits[idx]
                    olasiliklar = torch.softmax(filtrelenmis_logits, dim=-1)
                    en_iyi = filtrelenmis_logits.argmax().item()
                    tahmin = model.config.id2label[en_iyi]
                    guven = olasiliklar[en_iyi].item()

                pos_str = ", ".join(sorted(pos_kumesi))
                kural_zorladi = len(izin_verilen_etiketler) == 1

                # EMİN DEĞİLSE DOKUNMA: yanlış dönüşüm, hiç dönüşüm yapmamaktan daha kötüdür
                if not kural_zorladi and guven < guven_esigi and (tahmin in homograf_donusumler or tahmin in es_sesli_donusumler):
                    sescil_kelimeler.append(kelime)
                    aciklamali_kelimeler.append(kelime)
                    kararlar.append((kelime, tahmin, guven, False))
                    loglar.append(f"⚠️ BELİRSİZ (dokunulmadı): '{kelime}' -> `{tahmin}` %{guven*100:.0f} < %{guven_esigi*100:.0f} | POS: [{pos_str}]")
                    continue
                kararlar.append((kelime, tahmin, guven, True))
                guven_str = "kural" if kural_zorladi else f"%{guven*100:.0f}"

                # "yaz tatili, yaz ayları" gibi tamlamalarda anlam zaten açık: "yaz mevsimi tatilinde" gibi bozuk çıktı üretme
                if tahmin == "mevsim" and sonraki.startswith(yaz_tamlama_ekleri):
                    sescil_kelimeler.append(kelime)
                    aciklamali_kelimeler.append(kelime)
                    loglar.append(f"✅ KORUNDU (Tamlama): '{kelime} {sonraki}' -> `{tahmin}` | Güven: {guven_str} | POS: [{pos_str}]")
                    continue

                if tahmin in homograf_donusumler:
                    yeni_kok_h = homograf_donusumler[tahmin]
                    sescil_sonuc = buyuk_harf_uyarla(kelime, akilli_ek_birlestirici(bulunan_kok, yeni_kok_h, kelime))
                    sescil_kelimeler.append(sescil_sonuc)
                    aciklamali_kelimeler.append(sescil_sonuc)
                    loglar.append(f"✅ HOMOGRAF: '{kelime}' -> `{tahmin}` -> '{sescil_sonuc}' | Güven: {guven_str} | POS: [{pos_str}]")

                elif tahmin in es_sesli_donusumler:
                    sescil_kelimeler.append(kelime)
                    yeni_kok_e = es_sesli_donusumler[tahmin]

                    if tahmin == "canli_yasayan":
                        if sonraki.startswith("ola"):
                            yeni_kok_e = "canlı"  # "sağ olarak" -> "canlı olarak"
                        elif any(sonraki.startswith(k) for k in ("kurtul", "çık", "yakala", "bırak")):
                            yeni_kok_e = "canlı olarak"
                        else:
                            yeni_kok_e = "hayatta"
                    elif tahmin == "mevsim" and kucuk_kelime == "yaz" and onceki in zaman_sifatlari:
                        yeni_kok_e = "yaz mevsiminde"
                    elif tahmin == "yabanci_baskasi" and kucuk_kelime == "el" and sonraki.endswith(
                        ("ı", "i", "u", "ü", "sı", "si", "su", "sü", "ıyla", "iyle", "uyla", "üyle", "ına", "ine", "una", "üne",
                         "ını", "ini", "unu", "ünü", "ında", "inde", "unda", "ünde", "ından", "inden", "undan", "ünden")
                    ):
                        yeni_kok_e = "yabancının"  # "el kızıyla" -> "yabancının kızıyla" (tamlama)
                    elif tahmin == "mevsim" and kucuk_kelime == "yazın" and (sonraki in iyelik_olmayanlar or not sonraki.endswith(
                        ("sı", "si", "su", "sü", "ı", "i", "u", "ü", "nda", "nde", "nı", "ni", "nu", "nü", "na", "ne", "nın", "nin",
                         "sıyla", "siyle", "suyla", "süyle", "ndan", "nden")
                    )):
                        # "Yazın köyde kalırız" (zarf) -> "Yaz mevsiminde"; "yazın ortasında" (tamlama) ek birleştiriciye kalır
                        yeni_kok_e = "yaz mevsiminde"
                        acik_sonuc = buyuk_harf_uyarla(kelime, yeni_kok_e)
                        aciklamali_kelimeler.append(acik_sonuc)
                        loglar.append(f"🔄 AÇIKLAMALI: '{kelime}' -> `{tahmin}` -> '{acik_sonuc}' | Güven: {guven_str} | POS: [{pos_str}]")
                        continue

                    birlesik = akilli_ek_birlestirici(bulunan_kok, yeni_kok_e, kelime)
                    if birlesik is None:
                        aciklamali_kelimeler.append(kelime)
                        loglar.append(f"✅ AÇIKLAMALI KORUNDU (ek birleştirilemedi): '{kelime}' -> `{tahmin}` | Güven: {guven_str}")
                        continue
                    acik_sonuc = buyuk_harf_uyarla(kelime, birlesik)
                    aciklamali_kelimeler.append(acik_sonuc)
                    loglar.append(f"🔄 AÇIKLAMALI: '{kelime}' -> `{tahmin}` -> '{acik_sonuc}' | Güven: {guven_str} | POS: [{pos_str}]")

                else:
                    sescil_kelimeler.append(kelime)
                    aciklamali_kelimeler.append(kelime)
                    loglar.append(f"✅ KORUNDU: '{kelime}' -> `{tahmin}` | Güven: {guven_str} | POS: [{pos_str}]")
            else:
                sescil_kelimeler.append(kelime)
                aciklamali_kelimeler.append(kelime)

        sescil_cumleler.append(temizle_noktalama(sescil_kelimeler))
        aciklamali_cumleler.append(temizle_noktalama(aciklamali_kelimeler))

    sescil_tam_metin = " ".join(sescil_cumleler)
    aciklamali_tam_metin = " ".join(aciklamali_cumleler)
    return {
        "sescil": sescil_tam_metin,
        "aciklamali": aciklamali_tam_metin,
        "loglar": loglar,
        "kararlar": kararlar,
    }
