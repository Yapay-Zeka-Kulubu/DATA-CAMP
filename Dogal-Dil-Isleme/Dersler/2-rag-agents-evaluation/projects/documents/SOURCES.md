# Belge Koleksiyonu: KVKK Mevzuatı

RAG sistemimizin arama yaptığı belgeler, Türkiye'deki kişisel veri koruma mevzuatının beş temel metnidir.
Metinler **mevzuat.gov.tr**'deki güncel (değişiklikleri işlenmiş) hâllerinden indirilmiş ve madde madde Markdown'a çevrilmiştir.
Kanun ve yönetmelik metinleri 5846 sayılı Fikir ve Sanat Eserleri Kanunu'nun 31. maddesi gereğince serbestçe kullanılabilir.

| Dosya | Metin | Resmî Gazete | Madde |
|---|---|---|---|
| `01_kvkk_law_6698.md` | 6698 Sayılı Kişisel Verilerin Korunması Kanunu | 7/4/2016, 29677 (son değişiklik 7499 s. Kanun, 2024) | 36 |
| `02_deletion_anonymization_regulation.md` | Kişisel Verilerin Silinmesi, Yok Edilmesi veya Anonim Hale Getirilmesi Hakkında Yönetmelik | 28/10/2017, 30224 | 15 |
| `03_disclosure_obligation_communique.md` | Aydınlatma Yükümlülüğünün Yerine Getirilmesinde Uyulacak Usul ve Esaslar Hakkında Tebliğ | 10/3/2018, 30356 | 8 |
| `04_data_controller_application_communique.md` | Veri Sorumlusuna Başvuru Usul ve Esasları Hakkında Tebliğ | 10/3/2018, 30356 | 9 |
| `05_personal_health_data_regulation.md` | Kişisel Sağlık Verileri Hakkında Yönetmelik | 21/6/2019, 30808 (son değişiklik 4/7/2026) | 26 |

Toplam **94 madde**, yaklaşık 12.000 kelime. Belgeler 11 Aralık 2026'da indirilmiştir.

## Dikkat edilmesi gerekenler
- **Bu belgeler hukuki danışmanlık yerine geçmez.** Proje bir eğitim örneğidir; gerçek bir uyuşmazlıkta güncel mevzuata ve bir hukukçuya başvurun.
- Kanunun 18. maddesindeki idari para cezası tutarları metnin yazıldığı hâliyle verilmiştir. Bu tutarlar her yıl yeniden değerleme oranında artırılır;
  güncel tutarlar belgelerde **yoktur**. Bu, RAG sistemlerinin önemli bir sınırını gösterir: sistem yalnızca elindeki belgeler kadar günceldir.
- Kurul kararları, rehberler ve yurt dışı aktarım yönetmeliği koleksiyonda yoktur. Bu konulardaki sorulara doğru cevap "belgelerde bu bilgi yok" olmalıdır.

## Dönüştürme
Metinler mevzuat.gov.tr'nin HTML görünümünden alınmış; madde başlıkları `### Madde N – Başlık`, bölüm başlıkları `## ... BÖLÜM` biçimine,
fıkralar `(1)`, `(2)` paragraflarına, bentler `- a)` maddelerine dönüştürülmüştür. Değişiklik notları (`Değişik:...`, `Mülga:...`) metinde korunmuştur.

| Dosya | Kaynak adres |
|---|---|
| 01 | https://www.mevzuat.gov.tr/anasayfa/MevzuatFihristDetayIframe?MevzuatTur=1&MevzuatNo=6698&MevzuatTertip=5 |
| 02 | https://www.mevzuat.gov.tr/anasayfa/MevzuatFihristDetayIframe?MevzuatTur=7&MevzuatNo=24038&MevzuatTertip=5 |
| 03 | https://www.mevzuat.gov.tr/anasayfa/MevzuatFihristDetayIframe?MevzuatTur=9&MevzuatNo=24454&MevzuatTertip=5 |
| 04 | https://www.mevzuat.gov.tr/anasayfa/MevzuatFihristDetayIframe?MevzuatTur=9&MevzuatNo=24455&MevzuatTertip=5 |
| 05 | https://www.mevzuat.gov.tr/anasayfa/MevzuatFihristDetayIframe?MevzuatTur=7&MevzuatNo=32610&MevzuatTertip=5 |
