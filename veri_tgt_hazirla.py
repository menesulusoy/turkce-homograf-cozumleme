import re
import zeyrek
import pandas as pd

df = pd.read_csv("new_veri_seti_v3.csv")
analyzer = zeyrek.MorphAnalyzer()

KELIME_REGEX = re.compile(r"[A-Za-zÇçĞğİıÖöŞşÜüÂâÎîÛû]+(?:'[A-Za-zÇçĞğİıÖöŞşÜüÂâÎîÛû]+)?")

def temizle_kok(k):
    return str(k).lower().replace("\u0307", "").strip().replace("â", "a").replace("ü", "u").replace("ğ", "g")

def aday_puanla(aday, etiket, tum_eslesmeler):
    """Aynı kök cümlede 2+ kez geçiyorsa gerçek etikete uyan doğru kelimeyi seçer."""
    idx_m, start, end, tam_token, pos_set = aday
    temiz = tam_token.split("'")[0].lower().replace("\u0307", "")
    onceki = tum_eslesmeler[idx_m - 1].group(0).split("'")[0].lower() if idx_m > 0 else ""
    sonraki = tum_eslesmeler[idx_m + 1].group(0).split("'")[0].lower() if idx_m + 1 < len(tum_eslesmeler) else ""

    has_verb = any("verb" in p or "fiil" in p for p in pos_set)
    has_num = any("num" in p or "sayı" in p for p in pos_set)
    puan = 0

    if etiket == "henuz_zaman":
        if "â" in temiz or len(temiz) == 4: puan += 5
    elif etiket == "akraba":
        if len(temiz) > 4: puan += 5
    elif etiket == "yabanci_baskasi":
        if temiz in ("el", "elin", "ellerin", "ele") or sonraki.startswith(("adam", "söz", "kapı", "oğl", "kız", "alem", "âlem")): puan += 5
    elif etiket == "organ":
        if temiz.startswith(("elim", "elinle", "eliyle", "elini", "eline", "elinde", "eller")) or onceki in ("sağ", "sol", "iki"): puan += 5
    elif etiket == "canli_yasayan":
        if sonraki.startswith(("kurtul", "kal", "çık", "salim", "bırak", "yakala")): puan += 5
    elif etiket == "yon_sol_zitti":
        if sonraki.startswith(("el", "kol", "taraf", "ayak", "omuz", "göz", "dön", "sap", "şerit")): puan += 5
    elif etiket == "eylem_yazmak":
        if has_verb or sonraki in ("dedi", "diye"): puan += 5
    elif etiket == "mevsim":
        if not has_verb or onceki in ("geçen", "bu", "gelecek", "her", "son"): puan += 5
    elif etiket == "eylem_yuzmek":
        if has_verb: puan += 5
    elif etiket == "sayi":
        if has_num or temiz.startswith(("yüzde", "yüzlerce", "yüzlük")): puan += 5
    elif etiket == "surat":
        if not has_verb and not temiz.startswith(("yüzde", "yüzlerce", "yüzlük")): puan += 5
    elif etiket == "cilt_lekesi":
        if onceki in ("küçük", "koyu", "siyah", "kocaman", "büyük", "kahverengi", "bir") or (len(temiz) > 3 and temiz not in ("benim", "beni", "bana", "bende", "benden")): puan += 5
    elif etiket == "kisi_zamiri":
        if temiz in ("benim", "beni", "bana", "bende", "benden") or idx_m == 0: puan += 5
    elif etiket == "gorme_engelli":
        if "â" in temiz or len(temiz) > 3 or sonraki in ("bir", "kalan", "olan", "olmuştu", "yaşlı", "adam", "kadın", "çocuk", "birey"): puan += 5
    elif etiket == "baglac_fakat":
        if temiz == "ama" and onceki not in ("gözleri", "doğuştan"): puan += 5
    elif etiket == "finansal_kazanc":
        if "â" in temiz or sonraki.startswith(("et", "ed", "oran", "pay", "marj")): puan += 5
    elif etiket == "hava_olayi":
        if sonraki.startswith(("yağ", "altında", "tane", "topu", "fırtına")) or onceki in ("yağan", "yoğun", "beyaz"): puan += 5
    elif etiket == "gelenek_regl":
        if "â" in temiz or onceki in ("eski", "köy", "bayram", "düğün", "bir"): puan += 5
    elif etiket == "sayi_tane":
        if onceki in ("iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz", "on", "yüz", "bin", "birkaç", "kaç") or onceki.isdigit(): puan += 5
    elif etiket == "bayrak_minare_tepesi":
        if onceki in ("cami", "caminin", "minare", "minarenin", "kubbe", "kubbenin", "bayrak", "parlak", "altın", "bakır"): puan += 5
    elif etiket == "evren_toplum_eglence":
        if "â" in temiz or onceki in ("bütün", "tüm", "bu", "o", "hayal", "sanat", "bilim", "ilim", "iş", "hayvanlar", "bitkiler", "yeraltı", "fani", "iç", "duygu", "müzik", "edebiyat"): puan += 5

    return puan

tgt_cumleler = []
bulunamayan = 0
coklu_sayisi = 0

for idx, row in df.iterrows():
    kok = temizle_kok(row["hedef_kelime"])
    cumle = str(row["orjinal_cumle"])
    etiket = str(row["baglam_etiketi"]).strip()

    eslesmeler = list(KELIME_REGEX.finditer(cumle))
    adaylar = []

    for i, m in enumerate(eslesmeler):
        tam_token = m.group(0)
        temiz = tam_token.split("'")[0]
        if kok == "yuz" and temiz.lower() == "yüzünden":
            continue
        parses = analyzer.analyze(temiz)
        pos_set = set()
        eslesti = False
        if parses:
            for p in parses[0]:
                if temizle_kok(p.lemma) == kok:
                    eslesti = True
                    pos_set.add(str(p.pos).lower())
        if eslesti:
            adaylar.append((i, m.start(), m.end(), tam_token, pos_set))

    # Zeyrek bulamazsa önek fallback
    if not adaylar:
        for i, m in enumerate(eslesmeler):
            tam_token = m.group(0)
            temiz = tam_token.split("'")[0]
            if kok == "yuz" and temiz.lower() == "yüzünden":
                continue
            if temizle_kok(temiz).startswith(kok):
                adaylar.append((i, m.start(), m.end(), tam_token, set()))

    if not adaylar:
        bulunamayan += 1
        tgt_cumleler.append(cumle)
        print(f"[BULUNAMADI {idx}] Kök: {kok} | Cümle: {cumle}")
    else:
        if len(adaylar) > 1:
            coklu_sayisi += 1
            secilen = max(adaylar, key=lambda a: aday_puanla(a, etiket, eslesmeler))
        else:
            secilen = adaylar[0]

        _, start, end, _, _ = secilen
        isaretli = cumle[:start] + f"[TGT] {cumle[start:end]} [/TGT]" + cumle[end:]
        tgt_cumleler.append(isaretli)

df["tgt_cumle"] = tgt_cumleler
cikti_dosyasi = "new_veri_seti_v3_tgt.csv"
df.to_csv(cikti_dosyasi, index=False, encoding="utf-8-sig")

print(f"\nKaydedildi: {cikti_dosyasi} | Toplam satır: {len(df)}")
print(f"Çoklu kök içeren ve otomatik ayrıştırılan satır sayısı: {coklu_sayisi}")
print(f"Hedef kelime bulunamayan satır sayısı: {bulunamayan}")
print("\nÖrnek [TGT] cümleleri:")
for ornek in df["tgt_cumle"].head(5):
    print(" -", ornek)