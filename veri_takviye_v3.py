import pandas as pd

# Doğrudan temiz ana veri setini oku
dosya_yolu = "new_veri_seti_temiz.csv"
df = pd.read_csv(dosya_yolu)

# Sütunları adına göre otomatik bul (sütun sırası kaymasını önler)
col_kelime = next(c for c in df.columns if "kelime" in c.lower() or "hedef" in c.lower() or "word" in c.lower())
col_cumle = next(c for c in df.columns if "cumle" in c.lower() or "cümle" in c.lower() or "metin" in c.lower() or "text" in c.lower())
col_etiket = next(c for c in df.columns if "etiket" in c.lower() or "label" in c.lower() or "anlam" in c.lower())

print(f"Eşleşen sütunlar -> Kelime: {col_kelime} | Cümle: {col_cumle} | Etiket: {col_etiket}")
print("Ekleme öncesi satır sayısı:", len(df))

yeni_veriler = [
    # --- 1. ÇELDİRİCİLİ (SAYI/FİNANS İÇEREN) ŞAPKASIZ 'adet' -> gelenek_regl (20 adet) ---
    ("adet", "Şirket bu yıl yüzde kırk kar etse de çalışanlar bayramdaki eski adetleri sürdürdü.", "gelenek_regl"),
    ("adet", "Yüzlerce davetlinin katıldığı düğünde köyün eski adetleri eksiksiz yerine getirildi.", "gelenek_regl"),
    ("adet", "Fiyatlar yüzde yirmi artmasına rağmen misafire kolonya ikram etme adeti hiç değişmedi.", "gelenek_regl"),
    ("adet", "Beş yüz yıllık geçmişe sahip bu kasabada atalardan kalan adetler hala yaşatılıyor.", "gelenek_regl"),
    ("adet", "Milyonlarca liralık bütçe ayrılsa da eski bayram adetlerini geri getirmek kolay değil.", "gelenek_regl"),
    ("adet", "İki bin yirmi altı yılında bile bazı bölgelerde eski düğün adetleri uygulanıyor.", "gelenek_regl"),
    ("adet", "On iki kişilik yönetim kurulu, kurucunun koyduğu eski adetleri bozmak istemedi.", "gelenek_regl"),
    ("adet", "Yüzde otuz indirim yapan esnaf, siftah parasını saklama adetinden vazgeçmedi.", "gelenek_regl"),
    ("adet", "Üç kuşaktır aynı evde yaşayan aile, akşam yemeğinde toplanma adetini hiç bozmadı.", "gelenek_regl"),
    ("adet", "Binlerce turist, Anadolu'nun köklü misafirperverlik adetlerini yakından görmek için geldi.", "gelenek_regl"),
    ("adet", "Doktor, yirmi sekiz günde bir düzenli adet gören hastanın tahlillerini inceledi.", "gelenek_regl"),
    ("adet", "Kırk yaşından sonra adet düzensizliği yaşayan kadınlar mutlaka kontrole gitmelidir.", "gelenek_regl"),
    ("adet", "Yüzde elli oranında büyüyen şirket, her cuma kahvaltı yapma adetini sürdürüyor.", "gelenek_regl"),
    ("adet", "Elli yıldır değişmeyen bu mahallede komşuya aşure dağıtma adeti devam ediyor.", "gelenek_regl"),
    ("adet", "Dört mevsim boyunca süren şenliklerde yöreye özgü eski adetler canlandırıldı.", "gelenek_regl"),
    ("adet", "Bütçe kısıtlamasına rağmen yılbaşında çalışanlara hediye verme adetini korudular.", "gelenek_regl"),
    ("adet", "Yüz liralık sembolik harçlık vermek, bayram sabahlarının en güzel adetlerinden biridir.", "gelenek_regl"),
    ("adet", "On beş günlük tatilde dedesinin köyündeki gelenek ve adetleri yakından tanıdı.", "gelenek_regl"),
    ("adet", "Aylık gelirleri artsa da dedelerinden gördükleri tutumlu yaşama adetini bırakmadılar.", "gelenek_regl"),
    ("adet", "İki tarafın büyükleri, nişan töreninde eski adetlerin uygulanması konusunda anlaştı.", "gelenek_regl"),

    # --- 2. ŞAPKASIZ 'alem' -> evren_toplum_eglence (20 adet) ---
    ("alem", "O alemde herkesin tanıdığı ve saygı duyduğu dürüst bir ustaydı.", "evren_toplum_eglence"),
    ("alem", "Bu alemde kimseye gereğinden fazla güvenmemek gerektiğini öğrendim.", "evren_toplum_eglence"),
    ("alem", "Gece boyunca süren eğlence ve alem sabaha kadar bitmedi.", "evren_toplum_eglence"),
    ("alem", "Hayvanlar alemi üzerine hazırlanan belgesel büyük ilgi gördü.", "evren_toplum_eglence"),
    ("alem", "Bitkiler aleminde binlerce farklı tür bir arada yaşar.", "evren_toplum_eglence"),
    ("alem", "Bütün alem onun bu büyük başarısını konuşuyor.", "evren_toplum_eglence"),
    ("alem", "Kendi hayal aleminde yaşayan, dış dünyadan kopuk bir çocuktu.", "evren_toplum_eglence"),
    ("alem", "Sanat aleminde adını altın harflerle yazdırmış bir yönetmendi.", "evren_toplum_eglence"),
    ("alem", "İnsan kendi iç alemine dönüp biraz düşünmeli.", "evren_toplum_eglence"),
    ("alem", "Edebiyat aleminde böyle güçlü bir kaleme nadir rastlanır.", "evren_toplum_eglence"),
    ("alem", "Arkadaşlarıyla toplanıp küçük bir alem yaptılar.", "evren_toplum_eglence"),
    ("alem", "Bu fani alemde kimseye kalp kırmaya değmez.", "evren_toplum_eglence"),
    ("alem", "Duygu aleminde fırtınalar koparken dışarıdan çok sakin görünüyordu.", "evren_toplum_eglence"),
    ("alem", "İş aleminde güvenilir olmak her şeyden daha önemlidir.", "evren_toplum_eglence"),
    ("alem", "Alemin ağzına sakız olmamak için bu konuyu gizli tuttular.", "evren_toplum_eglence"),
    ("alem", "İlim aleminde çığır açan yeni bir makale yayımlandı.", "evren_toplum_eglence"),
    ("alem", "Bambaşka bir alemde gibiydi, söylediklerimizin hiçbirini duymadı.", "evren_toplum_eglence"),
    ("alem", "Tüm aleme ibret olacak bir davranış sergiledi.", "evren_toplum_eglence"),
    ("alem", "Müzik alemine damgasını vuran bu albüm hala dinleniyor.", "evren_toplum_eglence"),
    ("alem", "Yeraltı aleminin karanlık kurallarına karşı tek başına mücadele etti.", "evren_toplum_eglence"),

    # --- 3. ŞAPKASIZ 'ama' -> gorme_engelli (20 adet) ---
    ("ama", "Kapıyı çalan ama bir ihtiyar bizden sıcak bir çorba istedi.", "gorme_engelli"),
    ("ama", "Doğuştan ama olan müzisyen piyanoyu ustalıkla çalıyordu.", "gorme_engelli"),
    ("ama", "Gözleri ama olan yaşlı adam bastonuyla karşıdan karşıya geçti.", "gorme_engelli"),
    ("ama", "Ama bireyler için kaldırımlara kılavuz yollar yapıldı.", "gorme_engelli"),
    ("ama", "Geçirdiği kazadan sonra ama kalan ressam heykel yapmaya başladı.", "gorme_engelli"),
    ("ama", "Ama bir dilenci köşede oturmuş yardım bekliyordu.", "gorme_engelli"),
    ("ama", "Dernek, ama öğrencilere kabartma alfabeli kitaplar dağıttı.", "gorme_engelli"),
    ("ama", "Yanındaki rehber köpek ama kadına yürürken yol gösteriyordu.", "gorme_engelli"),
    ("ama", "Bu kütüphanede ama okuyucular için sesli kitap bölümü var.", "gorme_engelli"),
    ("ama", "Ama bir şairin yazdığı dizeler herkesi derinden etkiledi.", "gorme_engelli"),
    ("ama", "Trafik lambalarına ama yayalar için sesli uyarı sistemi takıldı.", "gorme_engelli"),
    ("ama", "Küçük yaşta geçirdiği hastalık yüzünden ama olmuştu.", "gorme_engelli"),
    ("ama", "Ama genç, dokunarak satranç oynamakta herkesten daha başarılıydı.", "gorme_engelli"),
    ("ama", "Otobüs şoförü ama yolcunun inmesine nazikçe yardımcı oldu.", "gorme_engelli"),
    ("ama", "Okuldaki ama çocuklar için özel eğitim materyalleri hazırlandı.", "gorme_engelli"),
    ("ama", "Ama bir hafız, tüm metni tek bir hata yapmadan ezbere okudu.", "gorme_engelli"),
    ("ama", "Göz tansiyonu tedavi edilmezse kişiyi ama bırakabilir.", "gorme_engelli"),
    ("ama", "Ama bir adamın elinden tutup onu durağa kadar götürdük.", "gorme_engelli"),
    ("ama", "Bu uygulama özellikle ama kullanıcıların ekranı dinlemesi için tasarlandı.", "gorme_engelli"),
    ("ama", "Sağ kalan ama bir hastaya yardım etmek için herkes seferber oldu.", "gorme_engelli"),
]

# Sütun sırasına bağlı kalmadan sözlükle DataFrame oluştur
yeni_df = pd.DataFrame([
    {col_kelime: k, col_cumle: c, col_etiket: e} for k, c, e in yeni_veriler
])

# Ana DataFrame'in sütun sırasına tam uyarla ve birleştir
birlesik_df = pd.concat([df, yeni_df], ignore_index=True)

cikti_yolu = "new_veri_seti_v3.csv"
birlesik_df.to_csv(cikti_yolu, index=False, encoding="utf-8-sig")

print(f"\nYeni veri seti kaydedildi: {cikti_yolu}")
print("Toplam satır sayısı:", len(birlesik_df))
print("\nGüncel sınıf dağılımı (adet, alem, ama):")
print(birlesik_df[birlesik_df[col_kelime].str.lower().isin(["adet", "alem", "ama"])][col_etiket].value_counts())