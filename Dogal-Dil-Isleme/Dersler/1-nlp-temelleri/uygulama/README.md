# Hafta 1 · Uygulama

| Notebook | İçerik |
|---|---|
| `01_nlp_temelleri_ve_spam.ipynb` | Veri keşfi, ön işleme, tokenizasyon (BPE sıfırdan, tiktoken), n-gram dil modeli, BoW/TF-IDF, GloVe, **Proje 1: spam filtresi** |
| `02_llm_haber_ozetleme.ipynb` | **Proje 2:** LLM API ile Türkçe haber sınıflandırma + özetleme; 5 prompt tekniğinin karşılaştırılması (accuracy, macro-F1, ROUGE, JSON uyumu, süre, token, bootstrap, LLM-as-a-judge) |

## Kurulum
```bash
pip install -r requirements.txt
cp .env.example .env        # sonra kullandığınız sağlayıcının anahtarını yazın
jupyter lab
```
Veri setleri (SMS Spam Collection, GloVe 50d, TR-News test) ilk çalıştırmada `data/` klasörüne indirilir.

## Notebook 2 için
- Sağlayıcı ve model notebook'un başındaki `PROVIDER` hücresinden seçilir (OpenAI, Gemini, Groq, OpenRouter).
- Bütün API cevapları `data/onbellek_*.jsonl` dosyasına yazılır; yeniden çalıştırmak ücretsizdir.
- API anahtarı olmadan akışı denemek için: `MOCK_LLM=1 jupyter lab` (sonuçlar anlamsızdır, sadece kod testi içindir).

## Alıştırmalar
Her alıştırmanın altında boş bir `# Your code here` hücresi ve açılır kapanır bir **"Çözümü göster"** bölümü vardır.
