"""Öğrenci geri bildirimi veri seti: train.jsonl ve test.jsonl (prompt/completion formatı).

Etiketler: duygu = olumlu | olumsuz | karma, kategori = anlatım | uygulama | materyal | zamanlama | sınav
Karma geri bildirimde kategori, eleştirilen konudur. Test cümleleri eğitimde hiç görülmeyen ifadelerden üretilir.
"""
import json, random, sys, os

POS = {
    "anlatım": ["hocanın anlatımı çok akıcıydı", "konular sade ve anlaşılır anlatıldı", "anlatım tarzı çok keyifliydi",
                "hoca karmaşık konuları basitleştirerek anlattı", "örneklerle anlatılması konuyu oturttu",
                "derste her şey adım adım açıklandı", "anlatım net ve düzenliydi", "hoca soruları sabırla cevapladı"],
    "uygulama": ["uygulamalar çok öğreticiydi", "kod örneklerini birlikte yazmamız çok iyiydi", "laboratuvar çalışmaları faydalıydı",
                 "projeler gerçek hayata yakındı", "uygulamalı kısımlar konuyu pekiştirdi", "notebook'larla pratik yapmak harikaydı",
                 "her konudan sonra alıştırma yapmamız iyi oldu", "uygulama oturumları çok verimliydi"],
    "materyal": ["slaytlar çok düzenliydi", "ders notları eksiksizdi", "paylaşılan kaynaklar çok faydalıydı",
                 "sunumlar görsel olarak çok iyiydi", "notlar sınava hazırlanırken çok işe yaradı", "materyaller zamanında paylaşıldı",
                 "kaynakça listesi çok işime yaradı", "slaytlardaki şemalar konuyu anlamamı kolaylaştırdı"],
    "zamanlama": ["ders saatleri çok uygundu", "dersin süresi tam yerindeydi", "molalar iyi ayarlanmıştı",
                  "konulara ayrılan süre dengeliydi", "dersler tam zamanında başladı", "ders programı çok rahattı",
                  "haftalık tempo bana uygundu", "dersin temposu ne hızlı ne yavaştı"],
    "sınav": ["sınav soruları derste anlatılanlarla uyumluydu", "sınav adil hazırlanmıştı", "sınav sonuçları hızlı açıklandı",
              "sınav süresi yeterliydi", "sınav soruları düşündürücüydü", "değerlendirme kriterleri açıktı",
              "ara sınav konuları önceden net belirtilmişti", "sınavın zorluğu dengeliydi"],
}
NEG = {
    "anlatım": ["anlatım çok hızlıydı", "hoca konuları yüzeysel geçti", "anlatılanları takip etmekte zorlandım",
                "konular dağınık anlatıldı", "anlatımda örnek çok azdı", "hoca sorulara yeterince cevap vermedi",
                "anlatım monoton ve sıkıcıydı", "temel kavramlar açıklanmadan geçildi"],
    "uygulama": ["uygulamalar yetersizdi", "hiç kod yazmadık", "laboratuvar saatleri çok kısaydı",
                 "uygulama örnekleri çok basitti", "pratik yapma fırsatı bulamadık", "ödevler derste işlenmedi",
                 "uygulamalı kısım sürekli ertelendi", "notebook'lar çalışmıyordu"],
    "materyal": ["slaytlar çok kalabalıktı", "ders notları eksikti", "kaynaklar geç paylaşıldı",
                 "sunumlarda yazım hataları vardı", "paylaşılan dosyalar açılmıyordu", "notlar derste anlatılanla uyuşmuyordu",
                 "slaytlar çok az bilgi içeriyordu", "materyaller düzensiz bir şekilde yüklendi"],
    "zamanlama": ["ders saatleri çok geçti", "ders süresi yetmedi", "hiç mola verilmedi",
                  "dersler sürekli geç başladı", "konular son haftalara sıkıştırıldı", "ders programı sürekli değişti",
                  "tempo çok yorucuydu", "ders sabah çok erken saatteydi"],
    "sınav": ["sınav soruları derste işlenmeyen konulardan geldi", "sınav süresi çok kısaydı", "sınav sonuçları çok geç açıklandı",
              "sınav aşırı zordu", "notlandırma adil değildi", "sınav kapsamı önceden belirtilmedi",
              "sınavda soruların bir kısmı hatalıydı", "sınav tarihi son anda değişti"],
}
OPENERS = ["", "", "", "Genel olarak ", "Açıkçası ", "Bence ", "Bu dönem ", "Dürüst olmak gerekirse "]
INTENS_POS = ["", "", " gerçekten", " bence"]
CONNECTORS = [" ancak ", " ama ", " fakat ", "; yalnız ", ", buna karşın "]
CLOSERS = ["", "", "", " Teşekkürler.", " Emeğinize sağlık.", " Lütfen dikkate alın."]


def sentence(text):
    return text[0].upper() + text[1:]


def build(split, n, seed):
    rng = random.Random(seed)
    # her listenin ilk 6 ifadesi eğitim, son 2 ifadesi test
    pick = (lambda lst: lst[:6]) if split == "train" else (lambda lst: lst[6:])
    cats = list(POS)
    rows = []
    for i in range(n):
        kind = ["olumlu", "olumsuz", "karma"][i % 3]
        if kind == "karma":
            a, b = rng.sample(cats, 2)
            text = rng.choice(OPENERS) + rng.choice(pick(POS[a])) + rng.choice(CONNECTORS) + rng.choice(pick(NEG[b])) + "."
            label = {"duygu": "karma", "kategori": b}
        else:
            c = rng.choice(cats)
            bank = POS if kind == "olumlu" else NEG
            text = rng.choice(OPENERS) + rng.choice(pick(bank[c])) + "."
            label = {"duygu": kind, "kategori": c}
        text = sentence(text.strip()) + rng.choice(CLOSERS)
        rows.append({"prompt": [{"role": "user", "content": text}],
                     "completion": [{"role": "assistant", "content": json.dumps(label, ensure_ascii=False)}]})
    # tekrarları at
    seen, unique = set(), []
    for r in rows:
        key = r["prompt"][0]["content"]
        if key not in seen:
            seen.add(key); unique.append(r)
    return unique


if __name__ == "__main__":
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    for split, n, seed in [("train", 330, 1), ("test", 70, 2)]:
        rows = build(split, n, seed)
        with open(os.path.join(out, f"{split}.jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(split, len(rows))
