# Hafta 1 · Uygulama

| Notebook | İçerik |
|---|---|
| `01_nlp_temelleri_ve_spam.ipynb` | Veri keşfi, ön işleme, tokenizasyon (BPE sıfırdan, tiktoken), n-gram dil modeli, BoW/TF-IDF, GloVe, **Proje 1: spam filtresi** |
| `02_llm_haber_ozetleme.ipynb` | **Proje 2:** LLM API ile Türkçe haber sınıflandırma + özetleme; 5 prompt tekniğinin karşılaştırılması (accuracy, macro-F1, ROUGE, JSON uyumu, süre, token, bootstrap, LLM-as-a-judge) |

## Kurulum
```bash
pip install -r requirements.txt
cp .env.example .env        # sonra GROQ_API_KEY satırına anahtarınızı yazın
jupyter lab
```
Veri setleri (SMS Spam Collection, GloVe 50d, TR-News test) ilk çalıştırmada `data/` klasörüne indirilir.

## Notebook 2 için
- Model **Groq** üzerinden çağrılır. Ücretsiz anahtar: https://console.groq.com/keys (Colab'da 🔑 Secrets → `GROQ_API_KEY`).
- Model adını değiştirmek için `.env` dosyasına `GROQ_MODEL=...` ekleyin.
- Bütün API cevapları `data/onbellek_*.json` dosyasına yazılır; hücreleri yeniden çalıştırmak kota harcamaz.
- API anahtarı yoksa notebook otomatik olarak **sahte moda** geçer (sonuçlar anlamsızdır, sadece kodun akışını görmek içindir).

## Alıştırmalar
Her alıştırmanın altında boş bir `# Your code here` hücresi ve açılır kapanır bir **"Çözümü göster"** bölümü vardır.
