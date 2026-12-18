"""new_veri_seti_v3_tgt.csv -> new_veri_seti_v4_tgt.csv temizliği.

- [TGT] işareti olmayan / yanlış etiketli satırları çıkarır
- 'suratından' anlamındaki 'yüzünden' satırlarını doğru işaretler
- tartışmalı 'ikinci el' satırını çıkarır
- hedef_kelime yazımını normalize eder (yüz->yuz, sağ->sag)
"""
import pandas as pd

df = pd.read_csv("new_veri_seti_v3_tgt.csv")

def bul(parca):
    m = df["orjinal_cumle"].str.contains(parca, regex=False)
    assert m.sum() >= 1, f"Bulunamadı: {parca}"
    return m

cikar = (
    # 'yüzünden' = sebebiyle, ama 'surat' etiketli
    (bul("çürük yüzünden hala ağrım") & (df["baglam_etiketi"] == "surat"))
    | (bul("elindeki ben yüzünden hala ameliyat") & (df["baglam_etiketi"] == "surat"))
    # hedef kelime cümlede hiç yok
    | (bul("Ağustos ayında Akdeniz'in o bunaltıcı") & (df["baglam_etiketi"] == "mevsim"))
    | (bul("yabancıların memleketinde o soğuk") & (df["baglam_etiketi"] == "yabanci_baskasi"))
    # 'ikinci el' ne organ ne yabancı
    | (bul("ikinci el bir Y2K mont") & (df["baglam_etiketi"] == "yabanci_baskasi"))
)
print(f"Çıkarılan satır: {cikar.sum()}")
df = df[~cikar].copy()

# 'yüzünden' = suratından -> doğru işaretle
for parca in ["kamçıladığı yüzünden süzülen", "sahte yüzünden eser kalmamış"]:
    m = df["orjinal_cumle"].str.contains(parca, regex=False)
    df.loc[m, "tgt_cumle"] = df.loc[m, "orjinal_cumle"].str.replace("yüzünden", "[TGT] yüzünden [/TGT]", n=1, regex=False)

df["hedef_kelime"] = df["hedef_kelime"].replace({"yüz": "yuz", "sağ": "sag"})

isaretsiz = ~df["tgt_cumle"].str.contains("[TGT]", regex=False)
assert not isaretsiz.any(), df[isaretsiz]
print(f"Kalan satır: {len(df)} | İşaretsiz satır: {isaretsiz.sum()}")
df.to_csv("new_veri_seti_v4_tgt.csv", index=False, encoding="utf-8")
print("Kaydedildi: new_veri_seti_v4_tgt.csv")
