"""new_veri_seti_v4_tgt.csv -> new_veri_seti_v5_tgt.csv

v4'te aynı işaretli kelimeye iki farklı etiket verilmiş 2 cümle vardı. Etiketler doğru, [TGT] işareti
yanlış kelimedeydi: işaret, etiketin anlattığı ikinci "ben" / ikinci "ama"ya taşındı.
Satır sayısı, etiketler ve eğitim/doğrulama bölmesi değişmez.
"""
import pandas as pd

df = pd.read_csv("new_veri_seti_v4_tgt.csv")

duzeltmeler = [
    # (yanlış işaretli kısım, etiket, doğru işaretli kısım)
    ("titrerken [TGT] ben [/TGT] yüzümdeki ben ile", "cilt_lekesi", "titrerken ben yüzümdeki [TGT] ben [/TGT] ile"),
    ("Sağ kalan [TGT] ama [/TGT] bir hastaya el uzatmak istedim ama yüzümdeki", "baglac_fakat",
     "Sağ kalan ama bir hastaya el uzatmak istedim [TGT] ama [/TGT] yüzümdeki"),
]
for eski, etiket, yeni in duzeltmeler:
    m = df["tgt_cumle"].str.contains(eski, regex=False) & (df["baglam_etiketi"] == etiket)
    assert m.sum() == 1, (eski, m.sum())
    df.loc[m, "tgt_cumle"] = df.loc[m, "tgt_cumle"].str.replace(eski, yeni, regex=False)

# Denetim: aynı hedef + aynı işaretli cümle birden fazla etiket almamalı
etiket_sayisi = df.groupby(["hedef_kelime", "tgt_cumle"])["baglam_etiketi"].nunique()
assert (etiket_sayisi == 1).all(), etiket_sayisi[etiket_sayisi > 1]

df.to_csv("new_veri_seti_v5_tgt.csv", index=False, encoding="utf-8")
print(f"Kaydedildi: new_veri_seti_v5_tgt.csv | Satır: {len(df)} | Çelişkili etiket: 0")
