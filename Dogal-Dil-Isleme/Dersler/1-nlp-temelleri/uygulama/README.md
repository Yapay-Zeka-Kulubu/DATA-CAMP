# Hafta 1 · Uygulama

| Notebook | İçerik |
|---|---|
| `01_nlp_temelleri_ve_spam.ipynb` | Veri keşfi, ön işleme, tokenizasyon (BPE sıfırdan, tiktoken), GloVe kelime vektörleri, **Proje 1: spam filtresi** (Word2Vec/GloVe + Logistic Regression, sonra aynı soruyu LLM'e sormak) |
| `02_llm_haber_ozetleme.ipynb` | **Proje 2:** TTC4900 haber verisini incelemek, LLM ile haberleri sınıflandırıp özetlemek; 4 prompt tekniğinin karşılaştırılması (zero-shot, rol + kurallar, few-shot, chain-of-thought) |

## Kurulum
```bash
pip install -r requirements.txt
cp .env.example .env        # sonra GROQ_API_KEY satırına anahtarınızı yazın
jupyter lab
```
Veri setleri (SMS Spam Collection, GloVe 50d, TTC4900) ilk çalıştırmada `data/` klasörüne indirilir.

## LLM bölümleri için
- Model **Groq** üzerinden çağrılır. Ücretsiz anahtar: https://console.groq.com/keys (Colab'da 🔑 Secrets → `GROQ_API_KEY`).
- Model adını değiştirmek için `.env` dosyasına `GROQ_MODEL=...` ekleyin.
- Bütün API cevapları `data/` altındaki önbellek dosyalarına yazılır; hücreleri yeniden çalıştırmak kota harcamaz.
- API anahtarı yoksa LLM bölümleri otomatik olarak **sahte moda** geçer (sonuçlar anlamsızdır, sadece kodun akışını görmek içindir).

## Alıştırmalar
Her alıştırmanın önünde çözülmüş bir **👀 Örnek** vardır; alıştırma bu örneğin bir başka hâlini sorar.
Altında boş bir `# Your code here` hücresi ve açılır kapanır bir **"Çözümü göster"** bölümü bulunur.
