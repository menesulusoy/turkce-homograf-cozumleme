import os
os.environ.setdefault("USE_TF", "0")  # Bilgisayarda TensorFlow/Keras 3 kuruluysa transformers onu yüklemeye çalışıp çöker; proje sadece PyTorch kullanır
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
import difflib
import html
import io
import time

import streamlit as st

# Ağır kütüphaneler (PyTorch, transformers, Zeyrek) sistemleri_yukle() içinde yüklenir:
# böylece sayfa beklemeden açılır, model arka planda "yükleniyor" mesajıyla gelir.
VARSAYILAN_ESIK = 0.80  # analiz_motoru.GUVEN_ESIGI ile aynı

PROJE_ADI = "Görme Engelliler İçin Bağlam Duyarlı Türkçe Homograf Çözümleme ve Seslendirme"
ORNEK_METIN = (
    "Kardeşimin kararıyla açtığımız dükkân, kar yağışı yüzünden kapanan yollara rağmen bu kış iyi kar etti "
    "ama halam hala ikna olmadı. Ama olan amcam, sağlık ocağından sağ elindeki bastonla dönerken yüzüme baktı "
    "ve el âlemin lafına aldırma dedi. Yazın gölde yüz metre yüzen kuzenim, yazdığı kitapta eski bir adet olan "
    "kına gecesini anlatmış; ben de alnındaki minik beni ilk kez o fotoğrafta fark ettim. Minarenin alemi "
    "parlarken sosyal medya alemi bu kitabı konuştu, amacımız da kâr değil, yüzlerce okura ulaşmaktı."
)
MOD_SESCIL = "Sesçil (yalnızca telaffuz düzeltmesi)"
MOD_ACIKLAMALI = "Açıklamalı (telaffuz + anlam açıklaması)"

st.set_page_config(page_title="Türkçe Homograf Çözümleme ve Seslendirme", page_icon="🔊", layout="wide")

st.markdown(
    """
    <style>
    .cikti-kutusu { padding: 1rem 1.2rem; border-radius: 0.6rem; line-height: 1.9; font-size: 1.05rem; }
    .cikti-sescil { background: rgba(28, 131, 225, 0.12); border: 1px solid rgba(28, 131, 225, 0.35); }
    .cikti-aciklamali { background: rgba(33, 195, 84, 0.12); border: 1px solid rgba(33, 195, 84, 0.35); }
    .cikti-kutusu mark { background: rgba(255, 196, 0, 0.35); color: inherit; font-weight: 700;
                         padding: 0 0.2rem; border-radius: 0.25rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


# Yükleme adım adım yapılır; her adım ayrı önbelleklenir ki ilerleme çubuğu arada güncellenebilsin.
@st.cache_resource(show_spinner=False)
def _kutuphaneleri_yukle():
    import torch  # noqa: F401
    from transformers import AutoTokenizer
    import zeyrek
    from analiz_motoru import metni_analiz_et
    from model_wsd import BertForTargetWSD
    return AutoTokenizer, BertForTargetWSD, zeyrek, metni_analiz_et


@st.cache_resource(show_spinner=False)
def _modeli_yukle():
    AutoTokenizer, BertForTargetWSD, _, _ = _kutuphaneleri_yukle()
    model_yolu = "./berturk_span_model_v5"
    tokenizer = AutoTokenizer.from_pretrained(model_yolu)
    model = BertForTargetWSD.from_pretrained(model_yolu)
    model.eval()
    return tokenizer, model


@st.cache_resource(show_spinner=False)
def _zeyrek_yukle():
    _, _, zeyrek, _ = _kutuphaneleri_yukle()
    return zeyrek.MorphAnalyzer()


@st.cache_resource(show_spinner=False)
def _isinma():
    """İlk gerçek "Analiz Et" tıklaması beklemesin diye bir deneme analizi yapar."""
    _, _, _, metni_analiz_et = _kutuphaneleri_yukle()
    tokenizer, model = _modeli_yukle()
    metni_analiz_et("Halam hala bekliyor ama dükkân iyi kar etti.", tokenizer, model, _zeyrek_yukle())
    return True


@st.cache_resource(show_spinner=False)
def _yukleme_durumu():
    return {"hazir": False}


YUKLEME_ADIMLARI = [
    ("📚 Kütüphaneler yükleniyor (PyTorch, transformers)...", _kutuphaneleri_yukle),
    ("🧠 BERTurk modeli yükleniyor...", _modeli_yukle),
    ("🔤 Türkçe morfolojik sözlük (Zeyrek) yükleniyor...", _zeyrek_yukle),
    ("🔥 Sistem ısınıyor (deneme analizi)...", _isinma),
]


def sistemleri_yukle():
    """Model, tokenizer ve Zeyrek'i yükler. İlk açılışta ilerleme çubuğu gösterir, süreleri terminale yazar."""
    durum = _yukleme_durumu()
    if not durum["hazir"]:
        yer = st.empty()
        sureler = []
        for i, (mesaj, adim) in enumerate(YUKLEME_ADIMLARI):
            yer.progress(i / len(YUKLEME_ADIMLARI), text=f"{mesaj}  (adım {i + 1}/{len(YUKLEME_ADIMLARI)} · yalnızca ilk açılışta)")
            t = time.perf_counter()
            adim()
            sureler.append(f"{mesaj.split(' ', 1)[1].split(' (')[0].rstrip('.')}: {time.perf_counter() - t:.1f} sn")
        yer.progress(1.0, text="✅ Sistem hazır!")
        time.sleep(0.6)
        yer.empty()
        durum["hazir"] = True
        print("[Açılış süreleri] " + " | ".join(sureler), flush=True)
    _, _, _, metni_analiz_et = _kutuphaneleri_yukle()
    tokenizer, model = _modeli_yukle()
    return tokenizer, model, _zeyrek_yukle(), metni_analiz_et


@st.cache_data(show_spinner=False, max_entries=50)
def ses_uret(metin):
    """gTTS ile mp3 üretir. Aynı metin için Google'a tekrar bağlanmaz (önbellek)."""
    from gtts import gTTS
    tampon = io.BytesIO()
    gTTS(text=metin, lang="tr").write_to_fp(tampon)
    return tampon.getvalue()


def degisiklikleri_vurgula(orijinal, cikti):
    """Çıktıda orijinale göre değişen kelimeleri <mark> ile işaretler; değişen kelime sayısını da döndürür."""
    o_kelimeler, c_kelimeler = orijinal.split(), cikti.split()
    parcalar, degisen = [], 0
    for islem, _, _, j1, j2 in difflib.SequenceMatcher(a=o_kelimeler, b=c_kelimeler, autojunk=False).get_opcodes():
        bolum = html.escape(" ".join(c_kelimeler[j1:j2]))
        if not bolum:
            continue
        if islem == "equal":
            parcalar.append(bolum)
        else:
            degisen += j2 - j1
            parcalar.append(f"<mark>{bolum}</mark>")
    return " ".join(parcalar), degisen


def cikti_kutusu(baslik, orijinal, cikti, css_sinifi):
    vurgulu, _ = degisiklikleri_vurgula(orijinal, cikti)
    st.subheader(baslik)
    st.markdown(f'<div class="cikti-kutusu {css_sinifi}">{vurgulu}</div>', unsafe_allow_html=True)


def ornek_yukle():
    st.session_state["girdi"] = ORNEK_METIN


# ---------------------------------------------------------------- yan menü
with st.sidebar:
    st.header("⚙️ Gelişmiş ayarlar")
    guven_esigi = st.slider(
        "Güven eşiği",
        min_value=0.50, max_value=0.99, value=VARSAYILAN_ESIK, step=0.01,
        help="Model bir kelimenin anlamından bu orandan az eminse kelimeye dokunulmaz. "
             "Yanlış düzeltme, hiç düzeltme yapmamaktan daha kötüdür.",
    )
    st.divider()
    st.header("ℹ️ Sistem hakkında")
    st.markdown(
        "**Kapsanan kelimeler:** kar/kâr, hala/hâlâ, ama/âmâ, adet/âdet, alem/âlem, yüz, el, yaz, sağ, ben "
        "(21 anlam)\n\n"
        "**Mimari:** Zeyrek morfolojik analiz → kalıp/deyim koruma → Target-Span BERTurk → "
        "POS ve bağlam kuralları → güven eşiği → ek birleştirici → gTTS\n\n"
        "**Sonuçlar:** benchmark (doğrulama kümesi) %100 · kör test %90.6 · gerçek cümleler %95.0 · uçtan uca test 32/32"
    )

# ---------------------------------------------------------------- girdi
st.title("🔊 " + PROJE_ADI)
st.caption("Metindeki eş yazımlı kelimelerin anlamını bağlamdan çözer, metni buna göre düzenler ve seslendirir.")

# ---------------------------------------------------------------- model (başlık göründükten sonra yüklenir)
try:
    tokenizer, model, analyzer, metni_analiz_et = sistemleri_yukle()
except Exception as hata:
    st.error("Model yüklenemedi. 'berturk_span_model_v5' klasörünü ve 'model_wsd.py' dosyasını kontrol edin. Ayrıntı:")
    st.exception(hata)
    st.stop()

st.text_area("Okunacak metni yapıştırın:", key="girdi", height=170,
             placeholder="Örnek: Halam hala bekliyor ama dükkân bu yıl iyi kar etti.")

sol, sag = st.columns([1, 1])
with sol:
    analiz_et = st.button("🔍 Metni Analiz Et ve Seslendir", type="primary", use_container_width=True)
with sag:
    st.button("📄 Örnek zorlayıcı metni yükle", on_click=ornek_yukle, use_container_width=True)

if analiz_et:
    girdi = st.session_state.get("girdi", "")
    if not girdi.strip():
        st.warning("Lütfen metin girin.")
    else:
        with st.spinner("🔍 Metin analiz ediliyor: hedef kelimeler bulunuyor, anlamlar çözülüyor..."):
            st.session_state["sonuc"] = metni_analiz_et(girdi, tokenizer, model, analyzer, guven_esigi=guven_esigi)
        st.session_state["analiz_girdisi"] = girdi
        st.session_state["analiz_esigi"] = guven_esigi
        st.session_state["otomatik_cal"] = True

# ---------------------------------------------------------------- sonuçlar (oturumda saklanır, etkileşimde kaybolmaz)
sonuc = st.session_state.get("sonuc")
if sonuc:
    girdi = st.session_state["analiz_girdisi"]
    if st.session_state.get("girdi", "") != girdi:
        st.info("Metin değişti. Yeni metni görmek için tekrar **Analiz Et**'e basın; aşağıdaki sonuçlar önceki metne aittir.")
    elif st.session_state["analiz_esigi"] != guven_esigi:
        st.info("Güven eşiği değişti. Yeni eşikle görmek için tekrar **Analiz Et**'e basın.")

    _, sescil_degisen = degisiklikleri_vurgula(girdi, sonuc["sescil"])
    _, aciklamali_degisen = degisiklikleri_vurgula(girdi, sonuc["aciklamali"])
    belirsiz = sum(1 for k in sonuc["kararlar"] if not k[3])
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("İncelenen hedef kelime", len(sonuc["loglar"]))
    m2.metric("Telaffuz düzeltmesi", sescil_degisen)
    m3.metric("Açıklamalı moddaki değişen kelime", aciklamali_degisen)
    m4.metric("Emin olunmadığı için dokunulmayan", belirsiz)

    k1, k2 = st.columns(2)
    with k1:
        cikti_kutusu("1️⃣ Sesçil çıktı", girdi, sonuc["sescil"], "cikti-sescil")
    with k2:
        cikti_kutusu("2️⃣ Açıklamalı çıktı", girdi, sonuc["aciklamali"], "cikti-aciklamali")
    st.caption("Sarı ile işaretli kelimeler, orijinal metne göre değişen kelimelerdir.")

    # ------------------------------------------------------------ seslendirme
    st.subheader("🔊 Seslendirme")
    ses_modu = st.radio("Dinlenecek çıktı:", [MOD_ACIKLAMALI, MOD_SESCIL], horizontal=True)
    okunacak = sonuc["aciklamali"] if ses_modu == MOD_ACIKLAMALI else sonuc["sescil"]
    try:
        with st.spinner("🔊 Ses oluşturuluyor (Google TTS)..."):
            ses = ses_uret(okunacak)
        st.audio(ses, format="audio/mp3", autoplay=st.session_state.pop("otomatik_cal", False))
        dosya_adi = "seslendirme_aciklamali.mp3" if ses_modu == MOD_ACIKLAMALI else "seslendirme_sescil.mp3"
        st.download_button("⬇️ Sesi indir (mp3)", data=ses, file_name=dosya_adi, mime="audio/mpeg")
    except Exception as hata:
        st.session_state.pop("otomatik_cal", None)
        st.warning(
            "Ses oluşturulamadı. gTTS, Google'ın sunucusuna bağlanır; internet bağlantınızı kontrol edip "
            f"sayfayı yenileyin. Metin sonuçları yukarıda geçerlidir. (Ayrıntı: {type(hata).__name__})"
        )

    # ------------------------------------------------------------ loglar
    with st.expander(f"💡 Hibrit analiz kayıtları ({len(sonuc['loglar'])} karar)", expanded=False):
        st.markdown("\n\n".join(sonuc["loglar"]) if sonuc["loglar"] else "Metinde hedef kelime bulunamadı.")
