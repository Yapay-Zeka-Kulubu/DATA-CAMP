# Doğal Dil İşleme

| Hafta | Konu | İçerik |
|---|---|---|
| 1 | NLP ve LLM Temelleri | [`Dersler/1-nlp-temelleri`](Dersler/1-nlp-temelleri) |
| 2 | RAG, Reranking ve AI Agent | [`Dersler/2-rag-agents-evaluation`](Dersler/2-rag-agents-evaluation) |
| 3 | Fine-Tuning, Quantization ve Model Sunma | [`Dersler/3-fine-tuning-quantization-serving`](Dersler/3-fine-tuning-quantization-serving) |

## 1. Hafta · NLP ve LLM Temelleri
- `sunum.pptx`: Ders sunumu
- `nlp_temelleri.ipynb`: Regex, tokenizasyon, POS/NER, stemming/lemmatization, BoW, n-gram, TF-IDF, Word2Vec/GloVe, BPE, RNN/LSTM dil modeli, attention, Groq ile LLM API ve prompt teknikleri
- `uygulama/`: Proje 1 (spam filtresi) ve Proje 2 (LLM ile haber sınıflandırma ve özetleme)

## 2. Hafta · RAG, Reranking ve AI Agent
- `slides.pptx`: Ders sunumu
- `rag_agents_evaluation.ipynb`: Chunking, embedding, BM25/dense/hybrid arama, cross-encoder reranking, RAG, tool calling ve agentic RAG, Recall@K/MRR
- `projects/`: KVKK mevzuatı üzerinde RAG + RAGAS ve agent + DeepEval

## 3. Hafta · Fine-Tuning, Quantization ve Model Sunma
- `slides.pptx`: Ders sunumu
- `fine_tuning_quantization_serving.ipynb`: NumPy ile quantization, bellek hesabı, Qwen2.5-0.5B-Instruct ile LoRA (TRL + PEFT) fine-tuning, QLoRA (NF4), KV cache ölçümü, Ollama ve vLLM
- `data/`: Öğrenci geri bildirimi sınıflandırma veri seti (`train.jsonl`, `test.jsonl`) ve üretim betiği
- GPU gerekir (Colab'da T4). Ollama ve vLLM bölümleri kendi bilgisayarınızda çalışır.

## LLM API anahtarı
LLM bölümleri için `Dogal-Dil-Isleme/.env` dosyasına anahtarınızı yazın (Colab'da 🔑 Secrets):
```
GROQ_API_KEY=...
```
`.env` dosyası `.gitignore` içindedir, GitHub'a gönderilmez.
