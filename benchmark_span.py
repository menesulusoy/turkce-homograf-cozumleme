import os
os.environ.setdefault("USE_TF", "0")  # Bilgisayarda TensorFlow/Keras 3 kuruluysa transformers onu yüklemeye çalışıp çöker; proje sadece PyTorch kullanır
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
import re
import nltk
import torch
import zeyrek
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoTokenizer
from model_wsd import BertForTargetWSD
from veri_bolme import gruplu_bol, VERI_DOSYASI

nltk.download('punkt', quiet=True)

veri_dosyasi = VERI_DOSYASI
df = pd.read_csv(veri_dosyasi)

# egitim_span.py ile birebir aynı, cümle bazlı gruplu doğrulama kümesi (en iyi epoch da bu kümeye göre seçildi; bağımsız test değildir)
_, test_df = gruplu_bol(df)
print(f"Veri seti: {veri_dosyasi} | Doğrulama (benchmark) örneği sayısı: {len(test_df)}")

model_yolu = "./berturk_span_model_v4"
tokenizer = AutoTokenizer.from_pretrained(model_yolu)
model = BertForTargetWSD.from_pretrained(model_yolu)
model.eval()
analyzer = zeyrek.MorphAnalyzer()

gecerli_etiketler_siniri = {
    "kar": ["hava_olayi", "finansal_kazanc"],
    "hala": ["akraba", "henuz_zaman"],
    "ama": ["baglac_fakat", "gorme_engelli"],
    "adet": ["sayi_tane", "gelenek_regl"],
    "alem": ["bayrak_minare_tepesi", "evren_toplum_eglence"],
    "yuz": ["sayi", "surat", "eylem_yuzmek"],
    "el": ["organ", "yabanci_baskasi"],
    "yaz": ["mevsim", "eylem_yazmak"],
    "sag": ["yon_sol_zitti", "canli_yasayan"],
    "ben": ["kisi_zamiri", "cilt_lekesi"]
}

sayi_belirtecleri = {
    "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz",
    "dokuz", "on", "yüz", "bin", "birkaç", "kaç", "çok", "az"
}

TGT_REGEX = re.compile(r"\[TGT\]\s*(.*?)\s*\[/TGT\]")

def temizle_kok(kelime):
    k = str(kelime).lower().replace("\u0307", "").strip()
    return k.replace("â", "a").replace("ü", "u").replace("ğ", "g")

def kural_tabanli_tahmin(hedef_kok, cumle):
    c = cumle.lower()
    if hedef_kok == "kar":
        return "finansal_kazanc" if any(w in c for w in ["şirket", "ticaret", "zarar", "gelir", "para", "bütçe", "satış", "kâr", "oran", "pay"]) else "hava_olayi"
    elif hedef_kok == "hala":
        return "henuz_zaman" if any(w in c for w in ["hâlâ", "henüz", "bitmedi", "devam", "gelmedi", "bekliyor", "sürüyor"]) else "akraba"
    elif hedef_kok == "ama":
        return "gorme_engelli" if any(w in c for w in ["âmâ", "göz", "baston", "görme", "rehber", "kabartma", "ihtiyar"]) else "baglac_fakat"
    elif hedef_kok == "adet":
        return "gelenek_regl" if any(w in c for w in ["âdet", "gelenek", "görenek", "köy", "töre", "eski", "regl"]) else "sayi_tane"
    elif hedef_kok == "alem":
        return "bayrak_minare_tepesi" if any(w in c for w in ["minare", "kubbe", "cami", "bayrak", "tepe", "hilal"]) else "evren_toplum_eglence"
    elif hedef_kok == "yuz":
        if any(w in c for w in ["deniz", "havuz", "su", "kulaç", "yüzdü", "yüzüyor", "yüzmek"]): return "eylem_yuzmek"
        if any(w in c for w in ["lira", "metre", "kişi", "yıl", "bin", "sayı", "puan"]): return "sayi"
        return "surat"
    elif hedef_kok == "el":
        return "yabanci_baskasi" if any(w in c for w in ["yabancı", "elin sözü", "elalem", "başkası", "elin adamı", "el kapısı"]) else "organ"
    elif hedef_kok == "yaz":
        return "mevsim" if any(w in c for w in ["mevsim", "tatil", "sıcak", "güneş", "geçen yaz", "bu yaz"]) else "eylem_yazmak"
    elif hedef_kok == "sag":
        return "canli_yasayan" if any(w in c for w in ["kurtul", "kaldı", "çıktı", "salim", "yaşıyor", "canlı", "ölü"]) else "yon_sol_zitti"
    elif hedef_kok == "ben":
        return "cilt_lekesi" if any(w in c for w in ["yanak", "yüz", "cilt", "leke", "küçük ben", "siyah ben", "deri"]) else "kisi_zamiri"
    return gecerli_etiketler_siniri[hedef_kok][0]

def saf_span_tahmin(hedef_kok, tgt_cumle):
    izin_verilen = gecerli_etiketler_siniri[hedef_kok]
    izin_idler = [model.config.label2id[e] for e in izin_verilen]

    inputs = tokenizer(hedef_kok, tgt_cumle, return_tensors="pt", padding="max_length", truncation=True, max_length=128)
    with torch.no_grad():
        logits = model(**inputs).logits[0]
        maskeli = torch.full_like(logits, float('-inf'))
        for idx in izin_idler:
            maskeli[idx] = logits[idx]
        return model.config.id2label[maskeli.argmax().item()]

def hibrit_span_tahmin(hedef_kok, tgt_cumle):
    izin_verilen = gecerli_etiketler_siniri[hedef_kok].copy()
    m = TGT_REGEX.search(tgt_cumle)

    if m:
        hedef_ham = m.group(1).strip()
        temiz = hedef_ham.split("'")[0]
        hedef_token = temiz.lower().replace("\u0307", "")

        onceki_parca = nltk.word_tokenize(tgt_cumle[:m.start()])
        sonraki_parca = nltk.word_tokenize(tgt_cumle[m.end():])
        onceki = onceki_parca[-1].lower().replace("\u0307", "") if onceki_parca else ""
        sonraki = sonraki_parca[0].lower().replace("\u0307", "") if sonraki_parca else ""

        pos_kumesi = set()
        fiil_kokenli = False
        if temiz.isalpha():
            parses = analyzer.analyze(temiz)
            if parses:
                for p in parses[0]:
                    lem = temizle_kok(p.lemma)
                    if lem == hedef_kok or lem in (hedef_kok + "mak", hedef_kok + "mek"):
                        pos_kumesi.add(str(p.pos).lower())
                        if "verb" in str(p).lower() or "fiil" in str(p).lower():
                            fiil_kokenli = True

        has_noun = any("noun" in p or "isim" in p for p in pos_kumesi)
        has_verb = fiil_kokenli or any("verb" in p or "fiil" in p for p in pos_kumesi)
        has_adj = any("adj" in p or "sıfat" in p for p in pos_kumesi)
        has_num = any("num" in p or "sayı" in p for p in pos_kumesi)
        has_adv = any("adv" in p or "zarf" in p for p in pos_kumesi)

        if hedef_kok == "yaz":
            if has_verb and not (has_noun or has_adj):
                izin_verilen = ["eylem_yazmak"]
        elif hedef_kok == "yuz":
            if hedef_token.startswith(("yüzde", "yüzlerce", "yüzlük")):
                izin_verilen = ["sayi"]
            elif has_verb and not (has_noun or has_adj or has_num):
                izin_verilen = ["eylem_yuzmek"]
            elif has_num and not (has_noun or has_adj or has_verb):
                izin_verilen = ["sayi"]
            elif pos_kumesi and not has_verb and hedef_token != "yüz":
                izin_verilen = ["sayi", "surat"]
        elif hedef_kok == "hala":
            if "â" in hedef_token:  # app ile aynı: çıplak "hala"da zarf etiketi güvenilir değil
                izin_verilen = ["henuz_zaman"]
            elif len(hedef_token) > 4:
                izin_verilen = ["akraba"]
        elif hedef_kok == "kar":
            if "â" in hedef_token:
                izin_verilen = ["finansal_kazanc"]
        elif hedef_kok == "alem":
            if "â" in hedef_token:
                izin_verilen = ["evren_toplum_eglence"]
        elif hedef_kok == "ama":
            if "â" in hedef_token or (len(hedef_token) > 3 and not hedef_token.startswith("aması")):
                izin_verilen = ["gorme_engelli"]
        elif hedef_kok == "adet":
            if "â" in hedef_token:
                izin_verilen = ["gelenek_regl"]
            elif onceki in sayi_belirtecleri or onceki.isdigit():
                izin_verilen = ["sayi_tane"]
        elif hedef_kok == "sag":
            if any(sonraki.startswith(k) for k in ("kurtul", "kal", "çık", "bırak", "yakala", "salim")):
                izin_verilen = ["canli_yasayan"]

    izin_idler = [model.config.label2id[e] for e in izin_verilen]
    inputs = tokenizer(hedef_kok, tgt_cumle, return_tensors="pt", padding="max_length", truncation=True, max_length=128)
    with torch.no_grad():
        logits = model(**inputs).logits[0]
        maskeli = torch.full_like(logits, float('-inf'))
        for idx in izin_idler:
            maskeli[idx] = logits[idx]
        return model.config.id2label[maskeli.argmax().item()]

y_true, y_kural, y_saf, y_hibrit = [], [], [], []
kayitlar = []

print("Target-Span benchmark çalışıyor...")
for _, row in test_df.iterrows():
    kok = temizle_kok(row["hedef_kelime"])
    orjinal_cumle = str(row["orjinal_cumle"])
    tgt_cumle = str(row["tgt_cumle"])
    gercek = str(row["baglam_etiketi"]).strip()

    if kok not in gecerli_etiketler_siniri:
        continue

    t_kural = kural_tabanli_tahmin(kok, orjinal_cumle)
    t_saf = saf_span_tahmin(kok, tgt_cumle)
    t_hibrit = hibrit_span_tahmin(kok, tgt_cumle)

    y_true.append(gercek)
    y_kural.append(t_kural)
    y_saf.append(t_saf)
    y_hibrit.append(t_hibrit)

    kayitlar.append({
        "hedef_kelime": kok,
        "tgt_cumle": tgt_cumle,
        "gercek": gercek,
        "kural_tabanli": t_kural,
        "saf_span": t_saf,
        "hibrit_span": t_hibrit
    })

sonuc_df = pd.DataFrame(kayitlar)
sonuc_df.to_csv("benchmark_span_v4_sonuclari.csv", index=False, encoding="utf-8-sig")

def metrikler(isim, y_pred):
    acc = accuracy_score(y_true, y_pred) * 100
    f1_m = f1_score(y_true, y_pred, average="macro", zero_division=0) * 100
    f1_w = f1_score(y_true, y_pred, average="weighted", zero_division=0) * 100
    print(f"| {isim:<30} | %{acc:6.2f} | %{f1_m:6.2f} | %{f1_w:6.2f} |")

print("\n### TARGET-SPAN MİMARİSİ KARŞILAŞTIRMALI PERFORMANS TABLOSU ###")
print("| Yaklaşım                       | Accuracy | Macro F1 | Weighted F1 |")
print("| :----------------------------- | :------: | :------: | :---------: |")
metrikler("1. Kural Tabanlı (Baseline)", y_kural)
metrikler("2. Saf BERTurk (Target-Span)", y_saf)
metrikler("3. Nihai Hibrit (Target-Span)", y_hibrit)

print("\n### SAF TARGET-SPAN HATALARI ###")
for _, r in sonuc_df[sonuc_df["gercek"] != sonuc_df["saf_span"]].iterrows():
    print(f"- [{r['hedef_kelime']}] Gerçek: {r['gercek']} | Tahmin: {r['saf_span']} | Cümle: {r['tgt_cumle']}")

print("\n### HİBRİT TARGET-SPAN HATALARI ###")
for _, r in sonuc_df[sonuc_df["gercek"] != sonuc_df["hibrit_span"]].iterrows():
    print(f"- [{r['hedef_kelime']}] Gerçek: {r['gercek']} | Tahmin: {r['hibrit_span']} | Cümle: {r['tgt_cumle']}")