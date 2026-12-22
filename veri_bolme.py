"""Eğitim ve benchmark için ortak, sızıntısız veri bölme.

Bir cümle birden fazla hedef kelime içerdiğinde her kelime ayrı satırdır.
Aynı cümlenin satırları train ve teste birlikte düşmesin diye bölme
`orjinal_cumle` grubuna göre yapılır (StratifiedGroupKFold, ~%80/%20).
egitim_span.py ve benchmark_span.py bu fonksiyonu kullanır; böylece iki
script birebir aynı test setini görür.
"""
from sklearn.model_selection import StratifiedGroupKFold

VERI_DOSYASI = "new_veri_seti_v5_tgt.csv"


def gruplu_bol(df, n_splits=5, random_state=42):
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    train_idx, test_idx = next(sgkf.split(df, df["baglam_etiketi"], groups=df["orjinal_cumle"]))
    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    ortak = set(train_df["orjinal_cumle"]) & set(test_df["orjinal_cumle"])
    assert not ortak, f"Sızıntı: {len(ortak)} cümle hem train hem testte"
    eksik = set(df["baglam_etiketi"]) - set(test_df["baglam_etiketi"])
    assert not eksik, f"Testte olmayan sınıflar: {eksik}"
    return train_df, test_df
