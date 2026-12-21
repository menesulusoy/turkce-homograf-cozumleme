import os
os.environ.setdefault("USE_TF", "0")  # Bilgisayarda TensorFlow/Keras 3 kuruluysa transformers onu yüklemeye çalışıp çöker; proje sadece PyTorch kullanır
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
import re
import random
import itertools
import torch
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from datasets import Dataset
from transformers import (
    AutoConfig,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback
)
from model_wsd import BertForTargetWSD
from veri_bolme import gruplu_bol, VERI_DOSYASI

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

# 1. VERİ SETİNİ YÜKLE VE TEST SETİNİ İZOLE ET (SIFIR VERİ SIZINTISI)
df = pd.read_csv(VERI_DOSYASI)

def temizle_kok(k):
    return str(k).lower().replace("\u0307", "").strip().replace("â", "a").replace("ü", "u").replace("ğ", "g")

df["hedef_kelime"] = df["hedef_kelime"].apply(temizle_kok)
df["baglam_etiketi"] = df["baglam_etiketi"].str.strip()

etiketler = sorted(df["baglam_etiketi"].unique().tolist())
label2id = {lbl: i for i, lbl in enumerate(etiketler)}
id2label = {i: lbl for i, lbl in enumerate(etiketler)}
df["label"] = df["baglam_etiketi"].map(label2id)

# Cümle bazlı gruplu %80 / %20 eğitim/doğrulama ayrımı — aynı cümle iki kümede birden olamaz.
# Not: en iyi epoch bu doğrulama kümesine göre seçilir ve benchmark_span.py de aynı kümeyi kullanır (ayrı test kümesi yok).
train_df, val_df = gruplu_bol(df)
print(f"Orijinal Eğitim: {len(train_df)} | Doğrulama: {len(val_df)} | Sınıf sayısı: {len(etiketler)}")

# 2. TOKENIZER + ÖZEL [TGT] TOKENLARI
model_adi = "dbmdz/bert-base-turkish-cased"
tokenizer = AutoTokenizer.from_pretrained(model_adi)
tokenizer.add_special_tokens({"additional_special_tokens": ["[TGT]", "[/TGT]"]})
tgt_start_id = tokenizer.convert_tokens_to_ids("[TGT]")
tgt_end_id = tokenizer.convert_tokens_to_ids("[/TGT]")

def tgt_temizle(metin):
    s = re.sub(r"\[/?TGT\]", "", str(metin))
    return re.sub(r"\s+", " ", s).strip()

def ilk_harf_kucult_tr(metin):
    if not metin:
        return metin
    if metin.startswith("[TGT]"):
        return metin
    ilk = metin[0]
    if ilk == "İ":
        return "i" + metin[1:]
    if ilk == "I":
        return "ı" + metin[1:]
    return ilk.lower() + metin[1:]

def bagla(c1, c2, baglac):
    c1 = c1.strip().rstrip(".!?")
    c2 = c2.strip()
    if baglac in (", ", " ve ", " ama ", " ancak ", " fakat ", "; "):
        c2 = ilk_harf_kucult_tr(c2)
    return f"{c1}{baglac}{c2}"

def span_sigiyor_mu(kok, cumle):
    ids = tokenizer(kok, cumle, truncation=True, max_length=128)["input_ids"]
    return (tgt_start_id in ids) and (tgt_end_id in ids)

# 3. OTOMATİK KONTRASTİF VERİ ARTIRMA (YALNIZCA TRAIN_DF ÜZERİNDE)
baglaclar = [", ", " ve ", " ama ", " ancak ", "; "]
kontrastif_satirlar = []

for kok, grup in train_df.groupby("hedef_kelime"):
    siniflar = sorted(grup["baglam_etiketi"].unique().tolist())
    sinif_ciftleri = list(itertools.combinations(siniflar, 2))
    cift_basina_hedef = 20 if len(sinif_ciftleri) == 1 else 15

    for s1, s2 in sinif_ciftleri:
        havuz1 = grup[grup["baglam_etiketi"] == s1]["tgt_cumle"].tolist()
        havuz2 = grup[grup["baglam_etiketi"] == s2]["tgt_cumle"].tolist()

        uretilen = 0
        deneme = 0
        while uretilen < cift_basina_hedef and deneme < cift_basina_hedef * 8:
            deneme += 1
            c1_tgt = random.choice(havuz1)
            c2_tgt = random.choice(havuz2)
            baglac = random.choice(baglaclar)

            # Rastgele sıra ile birleştir ki model konum ezberlemesin
            if random.random() < 0.5:
                birlesik_1 = bagla(c1_tgt, tgt_temizle(c2_tgt), baglac)
                birlesik_2 = bagla(tgt_temizle(c1_tgt), c2_tgt, baglac)
            else:
                birlesik_1 = bagla(tgt_temizle(c2_tgt), c1_tgt, baglac)
                birlesik_2 = bagla(c2_tgt, tgt_temizle(c1_tgt), baglac)

            if span_sigiyor_mu(kok, birlesik_1) and span_sigiyor_mu(kok, birlesik_2):
                kontrastif_satirlar.append({"hedef_kelime": kok, "tgt_cumle": birlesik_1, "label": label2id[s1]})
                kontrastif_satirlar.append({"hedef_kelime": kok, "tgt_cumle": birlesik_2, "label": label2id[s2]})
                uretilen += 1

# 4. SIKIŞIK ÇARPIŞMA ÖRNEKLERİ (TEST CÜMLELERİNDEN BAĞIMSIZ, YALNIZCA EĞİTİM)
sikisik_ornekler = [
    # yaz: mevsim vs eylem_yazmak
    ("yaz", "Geçen [TGT] yaz [/TGT] tuttuğu günlüğe her akşam birkaç satır yaz diye not düşmüş.", "mevsim"),
    ("yaz", "Geçen yaz tuttuğu günlüğe her akşam birkaç satır [TGT] yaz [/TGT] diye not düşmüş.", "eylem_yazmak"),
    ("yaz", "Bu [TGT] yaz [/TGT] gideceğimiz şehirleri kağıda yaz.", "mevsim"),
    ("yaz", "Bu yaz gideceğimiz şehirleri kağıda [TGT] yaz [/TGT].", "eylem_yazmak"),
    ("yaz", "Gelecek [TGT] yaz [/TGT] tatilinde yeni öykünü mutlaka yaz.", "mevsim"),
    ("yaz", "Gelecek yaz tatilinde yeni öykünü mutlaka [TGT] yaz [/TGT].", "eylem_yazmak"),
    # alem: bayrak_minare_tepesi vs evren_toplum_eglence
    ("alem", "Tarihi caminin [TGT] alemini [/TGT] yenileyen ekip bütün alemde takdir topladı.", "bayrak_minare_tepesi"),
    ("alem", "Tarihi caminin alemini yenileyen ekip bütün [TGT] alemde [/TGT] takdir topladı.", "evren_toplum_eglence"),
    ("alem", "Bayrağın [TGT] alemini [/TGT] parlatan genç tüm alemde konuşuldu.", "bayrak_minare_tepesi"),
    ("alem", "Bayrağın alemini parlatan genç tüm [TGT] alemde [/TGT] konuşuldu.", "evren_toplum_eglence"),
    # ben: cilt_lekesi vs kisi_zamiri
    ("ben", "Alnındaki küçük [TGT] ben [/TGT] çok belirgindi, ben hemen fark ettim.", "cilt_lekesi"),
    ("ben", "Alnındaki küçük ben çok belirgindi, [TGT] ben [/TGT] hemen fark ettim.", "kisi_zamiri"),
    ("ben", "[TGT] Ben [/TGT] onu omzundaki koyu ben sayesinde tanıdım.", "kisi_zamiri"),
    ("ben", "Ben onu omzundaki koyu [TGT] ben [/TGT] sayesinde tanıdım.", "cilt_lekesi"),
    # yuz: sayi vs surat vs eylem_yuzmek
    ("yuz", "Koşuda [TGT] yüz [/TGT] adım attıktan sonra yüzü kıpkırmızı oldu.", "sayi"),
    ("yuz", "Koşuda yüz adım attıktan sonra [TGT] yüzü [/TGT] kıpkırmızı oldu.", "surat"),
    ("yuz", "Gölde [TGT] yüz [/TGT] metre yüzdü ama yüzü hiç yorulmamıştı.", "sayi"),
    ("yuz", "Gölde yüz metre [TGT] yüzdü [/TGT] ama yüzü hiç yorulmamıştı.", "eylem_yuzmek"),
    ("yuz", "Gölde yüz metre yüzdü ama [TGT] yüzü [/TGT] hiç yorulmamıştı.", "surat"),
    # kar: hava_olayi vs finansal_kazanc
    ("kar", "Dışarıda yoğun [TGT] kar [/TGT] yağarken mağaza bu ay iyi kar elde etti.", "hava_olayi"),
    ("kar", "Dışarıda yoğun kar yağarken mağaza bu ay iyi [TGT] kar [/TGT] elde etti.", "finansal_kazanc"),
    # hala: akraba vs henuz_zaman
    ("hala", "[TGT] Halam [/TGT] bu saatte hala mutfakta börek açıyor.", "akraba"),
    ("hala", "Halam bu saatte [TGT] hala [/TGT] mutfakta börek açıyor.", "henuz_zaman"),
    # adet: gelenek_regl vs sayi_tane
    ("adet", "Bayramda şeker dağıtmak eski bir [TGT] adet [/TGT], biz de beş adet kutu aldık.", "gelenek_regl"),
    ("adet", "Bayramda şeker dağıtmak eski bir adet, biz de beş [TGT] adet [/TGT] kutu aldık.", "sayi_tane"),
    # el: organ vs yabanci_baskasi
    ("el", "Sol [TGT] elinde [/TGT] çantayla yürürken elin sözüne hiç aldırmadı.", "organ"),
    ("el", "Sol elinde çantayla yürürken [TGT] elin [/TGT] sözüne hiç aldırmadı.", "yabanci_baskasi"),
    # sag: canli_yasayan vs yon_sol_zitti
    ("sag", "Depremden [TGT] sağ [/TGT] kurtulan çocuk sağ kolundan hafif yaralandı.", "canli_yasayan"),
    ("sag", "Depremden sağ kurtulan çocuk [TGT] sağ [/TGT] kolundan hafif yaralandı.", "yon_sol_zitti"),
    # ama: baglac_fakat vs gorme_engelli
    ("ama", "Doğuştan [TGT] ama [/TGT] olan müzisyen çok yoruldu ama konserini tamamladı.", "gorme_engelli"),
    ("ama", "Doğuştan ama olan müzisyen çok yoruldu [TGT] ama [/TGT] konserini tamamladı.", "baglac_fakat"),
]

for kok, cumle, et in sikisik_ornekler:
    kontrastif_satirlar.append({"hedef_kelime": kok, "tgt_cumle": cumle, "label": label2id[et]})

aug_df = pd.DataFrame(kontrastif_satirlar)
train_full_df = pd.concat(
    [train_df[["hedef_kelime", "tgt_cumle", "label"]], aug_df],
    ignore_index=True
).sample(frac=1.0, random_state=42).reset_index(drop=True)

print(f"Kontrastif eklenen satır: {len(aug_df)} | Toplam Eğitim: {len(train_full_df)}")

# 5. TARGET-SPAN MODELİ VE EĞİTİM
config = AutoConfig.from_pretrained(
    model_adi,
    num_labels=len(etiketler),
    id2label=id2label,
    label2id=label2id
)
config.tgt_start_id = tgt_start_id
config.tgt_end_id = tgt_end_id

model = BertForTargetWSD.from_pretrained(model_adi, config=config)
model.resize_token_embeddings(len(tokenizer))

def tokenize_fn(batch):
    return tokenizer(
        batch["hedef_kelime"],
        batch["tgt_cumle"],
        padding="max_length",
        truncation=True,
        max_length=128
    )

train_ds = Dataset.from_pandas(train_full_df)
val_ds = Dataset.from_pandas(val_df[["hedef_kelime", "tgt_cumle", "label"]])

train_ds = train_ds.map(tokenize_fn, batched=True)
val_ds = val_ds.map(tokenize_fn, batched=True)

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1_macro": f1_score(labels, preds, average="macro", zero_division=0),
        "f1_weighted": f1_score(labels, preds, average="weighted", zero_division=0),
    }

training_args = TrainingArguments(
    output_dir="./berturk_span_v4_checkpoints",
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=3e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    num_train_epochs=6,
    weight_decay=0.01,
    warmup_ratio=0.1,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    fp16=torch.cuda.is_available(),
    logging_steps=30,
    save_total_limit=1,
    report_to="none",
    seed=42
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=2)]
)

trainer.train()

cikti_klasoru = "./berturk_span_model_v4"
trainer.save_model(cikti_klasoru)
tokenizer.save_pretrained(cikti_klasoru)
print(f"\nKontrastif Target-Span WSD modeli kaydedildi: {cikti_klasoru}")