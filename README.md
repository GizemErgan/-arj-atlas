# ŞarjAtlas — Ankara Elektrikli Araç Şarj İstasyonu Karar Laboratuvarı

Ankara'da elektrikli araç şarj istasyonu yatırımlarını; talep senaryosu, çok kriterli değerlendirme ve matematiksel optimizasyon ile birlikte inceleyen etkileşimli Streamlit prototipi.

## Uygulama ne yapıyor?

- Trafik, nüfus, gelir ve ilgi noktası göstergelerinden senaryo bazlı talep endeksi üretir.
- Erişilebilirlik, şebeke kapasitesi, arazi maliyeti ve trafik kriterlerini TOPSIS ile sıralar.
- Bütçe, hizmet yarıçapı ve şarj ünitesi sınırları altında istasyon portföyünü MILP ile seçer.
- Normal gün, kış akşamı, büyük etkinlik ve toplu taşıma kesintisi senaryolarını karşılaştırır.
- Seçilen yatırım portföyünü CSV olarak dışa aktarır.

> **Veri notu:** Depodaki veriler, uygulamanın çalışma biçimini göstermek amacıyla hazırlanmış sentetik demo verileridir. Akademik analiz veya yatırım kararı için resmi ve doğrulanmış veri kaynaklarıyla değiştirilmelidir.

## Yerelde çalıştırma

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

macOS / Linux:

```bash
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Tarayıcıda `http://localhost:8501` adresini açın.

## Streamlit Community Cloud'a yayınlama

1. Bu klasörü yeni bir GitHub deposuna yükleyin.
2. [share.streamlit.io](https://share.streamlit.io/) üzerinden GitHub hesabınızı bağlayın.
3. Depoyu, branch'i ve ana dosya olarak `app.py` dosyasını seçin.
4. **Deploy** düğmesine basın.

Uygulama herhangi bir API anahtarı veya gizli bilgi gerektirmez.

## Yöntem özeti

Karar akışı üç katmandan oluşur:

1. **Talep tahmini:** Senaryo çarpanlarıyla ayarlanan açıklayıcı değişkenlerden bölgesel talep endeksi.
2. **TOPSIS:** Kriter ağırlıklarına göre ideal çözüme yakınlık puanı.
3. **MILP:** Kapsanan talep ve bölge kalitesini maksimize eden ikili yer seçimi modeli.

Modelde `x_j`, aday bölgede istasyon açılmasını; `y_i`, talep bölgesinin hizmet yarıçapı içinde kapsanmasını gösterir. Bütçe, toplam şarj ünitesi ve minimum istasyon sayısı kısıt olarak uygulanır.

## Proje yapısı

```text
.
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Sonraki geliştirmeler

- EPDK, TÜİK, belediye açık veri ve OpenStreetMap verilerinin eklenmesi
- Gerçek regresyon modelinin eğitim ve hata metrikleri
- AHP ikili karşılaştırma matrisi ve tutarlılık oranı
- İlçe/mahalle düzeyinde gerçek yol ağı mesafesi
- Mevcut istasyonlarla baseline–öneri karşılaştırması

## Lisans

Bu prototip eğitim ve araştırma amaçlıdır.
