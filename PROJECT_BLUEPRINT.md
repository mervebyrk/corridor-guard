# CorridorGuard — Proje Yapısı, Araştırma Özeti ve Teknik Şartname

> **Amaç:** Bu doküman, projenin problem tanımını, pazar/teknoloji araştırmasını, mimari kararlarını, gerçek veri stratejisini, Colab–GitHub iş akışını ve klasör yapısını içerir. Repoyu açan herhangi bir geliştirici veya AI kodlama asistanı, bu dosyayı okuyarak sistemin **ne yapacağını, neden yapacağını ve nasıl inşa edileceğini** eksiksiz anlayabilir.

---

## 1. Proje Özeti ve Vizyon

**CorridorGuard** *(çalışma adı)*, karayolu yük taşımacılığında hücresel internetin koptuğu **kör bölgelerde (dead zones)** araç görünürlüğünü koruyan, **Conformal Prediction** ile kalibre edilmiş varış penceresi (ETA) üreten ve operasyon ekiplerinin manuel telefonla durum sorgulama (**Check-Call**) yükünü azaltan **donanımsız (software-first), açık kaynak ve ticarileştirilebilir** bir lojistik zekâ sistemidir.

* **Çift Amaçlı Strateji:**
  1. **GitHub / Portföy:** Gerçek açık verilerle doğrulanmış, sefer-bazlı sıfır sızıntılı ML (Conformal ETA), 160-byte SMS telemetri codec'i ve kaynak/olay doğrulamalı AI Check-Call ajanını birleştiren uçtan uca bir mühendislik projesi.
  2. **Girişim (B2B SaaS):** Türkiye'deki 5–50 araçlık KOBİ nakliye filolarının mevcut araç takip cihazlarını (Arvento, Mobiliz vb.) söktürmeden, onların API/CSV akışının üstüne oturan bir **kör bölge görünürlüğü ve otomatik istisna yönetimi** katmanı.

---

## 2. Problem Tanımı ve Pazar Araştırması

### 2.1. Sahadaki Temel Sorunlar
1. **Kör Nokta (Dead-Zone) Görünürlüğü:** Dağ geçitleri (Bolu, Zigana, Toroslar), tüneller, kırsal otoyollar ve sınır kapılarında 4G/GSM mobil interneti sık sık kesilir.
2. **Check-Call Problemi:** Bağlantı koptuğunda operasyon merkezi şoförü telefonla arayarak durum sormak zorunda kalır. Bu durum hem şoförün sürüş güvenliğini tehlikeye atar hem de operasyon ekibinde ciddi zaman kaybı yaratır.
3. **Gecikmeli Aksaklık Tespiti:** Kaza, yol kapanması, hava muhalefeti veya araç arızası kör noktada yaşandığında merkez bunu ancak araç tekrar kapsama alanına girince öğrenir; alternatif rota ve müşteri bilgilendirmesi gecikir.

### 2.2. Pazar Gerçekliği ve Mevcut Sistemlerdeki Boşluk
Türkiye'de yük taşımacılığının yaklaşık **%90'ı karayoluyla** yapılmakta ve filoların büyük bölümü KOBİ'lerden oluşmaktadır. Mevcut çözümlerin kısıtları şöyledir:

| Kategori | Mevcut Örnekler | Güçlü Yönü | Eksik Kalan Yönü / Fırsatımız |
| :--- | :--- | :--- | :--- |
| **Çevrimdışı Kamyon Navigasyonu** | Trimble CoPilot, Sygic Truck, TomTom GO Expert | İnternetsiz ağır vasıta rotalaması (yükseklik, tonaj, ADR). | İnternet yokken canlı aksaklık/kaza bilgisini alamaz, merkeze konum iletemez. |
| **Çift Modlu (GSM + Uydu) Takip** | Orbcomm, Samsara/Geotab (uydu modüllü) | Kesintisiz uydu konum ve motor verisi. | Donanım ($20–$40+ NTN modül) ve uydu veri aboneliği KOBİ'ler için çok pahalıdır. |
| **Klasik Telematik (Store-and-Forward)** | Arvento, Mobiliz, Filotürk | Türkiye'de yaygın; kopunca veriyi cihazda tutar, gelince aktarır. | Geçmiş veriyi kurtarır ama araç kör noktadayken merkez hâlâ "kör" kalır; check-call'ı çözmez. |
| **Görünürlük Platformları** | project44, FourKites, MacroPoint | Otomatik ETA ve check-call azaltımı. | İnternet/GSM bağlantısına bağımlıdır; kör nokta belirsizliğini yönetmez. |

---

## 3. Mimari Kararlar (Neden Bu Tasarım?)

* **Donanımsız (Software-First) Başlangıç:** İlk sürümde özel donanım satmaya çalışmak yerine mevcut telefonlar ve mevcut filo GPS verisi üzerinden çalışan yazılım katmanı geliştirilir.
* **Neden 3GPP NTN (Uydu) Yerine SMS Fallback?** 3GPP NTN modülleri ve uydu abonelikleri KOBİ nakliyeciler için maliyet bariyeri yaratır. Türkiye otoyollarındaki pek çok kırsal kesitte 4G veri kopsa bile 2G/GSM SMS sinyali zayıf da olsa tutunur. Kritik durumları **tek bir 160 baytlık sıkıştırılmış SMS paketiyle** iletmek sıfır donanım maliyeti sunar.
* **Neden LoRa / Meshtastic İlk Ürün Değil?** Araçlar arası (V2V) LoRa Mesh ağları açık otoyolda *soğuk başlangıç (cold-start)* riski taşır (karşıdan gelen araçta da aynı cihaz olmalıdır). Bu nedenle LoRa/NTN ilk MVP'ye alınmaz; mimaride yalnızca ileride maden/şantiye gibi kapalı koridor müşterileri için `TelemetryAdapter` arayüzü bırakılır.

---

## 4. Sistemin 3 Çekirdek Katmanı

### Katman 1: Koridor & Kör Nokta Zekâsı (Geospatial + ML)
* **Çevrimdışı Ağır Vasıta Rotalaması:** OpenStreetMap (OSM) + **Valhalla** (karo tabanlı, dinamik çalışma zamanı kamyon kısıtları: yükseklik, ağırlık, aks, tünel).
* **Öngörücü Risk Önbellekleme (Predictive Edge Caching):** Araç sinyaldeyken önündeki 200–300 km'lik koridorun bilinen GSM kör noktaları, rakım/eğim profili ve Open-Meteo hava durumu cihaza önbelleklenir.
* **Kör Nokta Farkındalıklı Conformal ETA:**
  * Sefer-bazlı (*voyage-level*) sıfır sızıntılı eğitim/kalibrasyon/test bölünmesi.
  * CatBoost / LightGBM + **Conformal Prediction**.
  * Araç bilinen bir kör noktaya girdiğinde merkez panikle şoförü aramaz; sistem kalibre edilmiş **"kör noktadan çıkış penceresi"** ve **"varış aralığı (ETA)"** üretir (ör. *"22 km'lik kör bölgede; çıkış penceresi 14:18–14:27, %95 güven"*).

### Katman 2: Düşük Bant Genişlikli Hibrit İletişim Protokolü
* **4G Var:** Standart JSON/HTTP telemetri akışı.
* **4G Yok / Zayıf Sinyal:** Yerel tampon (SQLite) + yalnızca kritik anomali/duruş durumunda **160-byte SMS Telemetri Codec'i** (koordinat, hız, yön, durum kodu, anomali tipi sıkıştırılmış paket).

### Katman 3: Anomali Tetiklemeli AI Check-Call & İstisna Ajanı
* **Akıllı Tetikleyici:** Her şey normalse şoför aranmaz. Yalnızca **beklenen çıkış penceresi aşıldığında**, **beklenmedik duruşta** veya **rota sapmasında** tetiklenir.
* **Yapılandırılmış Durum Çıkarımı:** Şoförün tek cümlelik sesli/yazılı yanıtını (ör. *"Bolu tüneli çıkışında kaza var, yarım saat kitlendik"*) yapılandırılmış olay JSON'ına (`trafik | ariza | hava | mola | yukleme`), güncellenmiş Conformal ETA'ya ve müşteri bilgilendirme mesajına dönüştürür.
* **Esnek Çalışma Modları:** API anahtarsız **Demo Modu**, bulut sağlayıcılar (**BYOK:** OpenAI/Claude/Grok) ve tamamen yerel **Ollama** desteği.

---

## 5. Gerçek Veri Stratejisi (Sentetik Yerine Real-Data Replay)

Sistem sıfırdan sentetik veri yerine **%100 gerçek açık veriler** üzerinde kurulur; simülasyon yalnızca nadir aksaklıkları test etmek için **Kontrollü Arıza Enjeksiyonu (Fault Injection)** olarak kullanılır.

| Veri Katmanı | Gerçek Açık Kaynak | Kullanım Amacı |
| :--- | :--- | :--- |
| **Hücresel Kapsama & Kör Nokta** | **OpenCelliD** (TR baz istasyonları) + **Ookla Speedtest Open Data** (AWS S3, 610m×610m Parquet) | Otoyol koridorlarındaki gerçek sinyal zayıflığı ve kör bölge poligonlarını çıkarma. *(Not: Ookla CC BY-NC-SA lisanslıdır; Ar-Ge/açık kaynak içindir, ticari fazda müşteri telemetrisiyle değiştirilir.)* |
| **Yol Ağı & Tüneller** | **OpenStreetMap (Geofabrik Türkiye)** + **SRTM / Copernicus DEM** | Gerçek otoyol geometrisi, tüneller, köprü kısıtları ve eğim/rakım profili. |
| **Hava Durumu** | **Open-Meteo Archive API** | Sefer zaman damgalarıyla eşleşen gerçek yağış, kar, rüzgâr ve sıcaklık. |
| **Ağır Vasıta Sürüş & GPS** | **TUM Ağır Vasıta Veri Seti** (*Zenodo, 2025, `dt-cargo.zip`*) + **OSM Public GPS Traces** | Gerçek kamyon hız dinamiği, rampa/duruş davranışı ve Conformal ETA kalibrasyonu. |
| **Türkiye Saha Doğrulaması (Faz 2)** | Kendi kaydımız (**Traccar + CellMapper**) veya KOBİ filo anonim CSV adaptörü (`Arvento/Mobiliz -> Standart Şema`) | Türkiye otoyollarında (ör. İstanbul–Bolu–Ankara) birebir saha doğrulaması. |

---

## 6. Colab → GitHub → Canlı Demo İş Akışı

Büyük veri setlerini (TUM 9,7 GB, Ookla S3 Parquet, OSM Türkiye) yerel bilgisayarı yormadan işlemek için **hibrit iş akışı** kullanılır:

1. **Google Colab (Veri İşleme & Model Eğitim Fabrikası):**
   * `pandas` yerine **DuckDB / Polars** ile bellek taşması (OOM) olmadan AWS S3 ve büyük dosyalar doğrudan sorgulanır; yalnızca hedef koridor (bounding box) çekilir.
   * Ham veriler geçici diskte (`/content/tmp`) işlenir; Google Drive'a veya repoya yalnızca **hafif, sıkıştırılmış `.parquet` çıktıları ve eğitilmiş model artefaktları** kaydedilir.
2. **GitHub + Streamlit Cloud (Ürün & Canlı Simülatör):**
   * Colab'dan üretilen hafif artefaktları (`corridor_deadzones.parquet`, `eta_model.cbm`, `conformal_calib.json`) yükleyerek milisaniyeler içinde çalışan interaktif kontrol kulesi ve şoför görünümü sunar.

---

## 7. Önerilen Repo Klasör Yapısı

```text
corridor-guard/
├── .github/
│   └── workflows/
│       └── ci.yml                       # Ruff lint, pytest birim & veri sızıntısı testleri
├── notebooks/                           # Google Colab'da çalışacak ağır ETL & eğitim defterleri
│   ├── 01_corridor_etl_colab.ipynb      # DuckDB ile Ookla + OpenCelliD + OSM -> deadzones.parquet
│   └── 02_train_conformal_eta.ipynb     # TUM verisi ile sefer-bazlı CatBoost + Conformal eğitim
├── data/
│   └── processed/                       # Colab'dan gelen hafif artefaktlar (~2-15 MB)
│       ├── ist_bolu_ank_corridor.parquet
│       ├── deadzones_tr.parquet
│       └── sample_replay_trip.parquet
├── artifacts/                           # Eğitilmiş hafif model ve kalibrasyon dosyaları
│   ├── eta_model.cbm
│   ├── conformal_calib.json
│   └── eval_metrics.json
├── src/
│   └── corridor_guard/
│       ├── __init__.py
│       ├── adapters/                    # Veri adaptörleri (Traccar, Arvento/Mobiliz CSV, gelecekte LoRa/NTN)
│       │   ├── base.py                  # TelemetryAdapter arayüzü
│       │   └── csv_telematics.py
│       ├── corridor/                    # Geospatial & Kör Bölge katmanı
│       │   ├── deadzone_map.py          # Kör bölge poligon kesişimi & çıkış mesafesi
│       │   ├── edge_cache.py            # Çevrimdışı koridor paketi (hava + risk + rota)
│       │   └── weather.py               # Open-Meteo istemcisi
│       ├── ml/                          # Conformal ETA & Anomali motoru
│       │   ├── split.py                 # Sefer-bazlı (voyage-level) sıfır sızıntılı bölme
│       │   ├── conformal_eta.py         # Kalibre edilmiş çıkış penceresi & varış aralığı
│       │   └── anomaly.py               # Normal kör nokta vs. gerçek gecikme/duruş tespiti
│       ├── comms/                       # Düşük bant genişlikli iletişim
│       │   └── sms_codec.py             # 160-byte sıkıştırılmış SMS encoder/decoder
│       ├── agent/                       # AI Check-Call & İstisna Ajanı
│       │   ├── check_call_agent.py      # Yapılandırılmış olay çıkarımı (Pydantic)
│       │   └── providers.py             # Demo / BYOK (OpenAI, Claude, Grok) / Ollama
│       └── replay/
│           └── engine.py                # Real-Data Replay + Kontrollü Arıza Enjeksiyonu
├── app/
│   └── streamlit_app.py                 # Operasyon Kontrol Kulesi + Şoför Görünümü (Haritalı Demo)
├── tests/
│   ├── test_sms_codec.py
│   ├── test_conformal_eta.py
│   ├── test_leakage.py                  # Sefer-bazlı sızıntı kontrolleri
│   └── test_anomaly_trigger.py
├── PROJECT_BLUEPRINT.md                 # Bu dosya (Ana proje rehberi)
├── pyproject.toml
└── README.md
```

---

## 8. Geliştirme Yol Haritası

### Faz 1: Gerçek Veri ETL & Çekirdek Prototip (Hafta 1–2)
- [ ] Repo iskeletinin (`pyproject.toml`, `src/`, `tests/`) kurulması.
- [ ] `notebooks/01_corridor_etl_colab.ipynb`: **İstanbul – Bolu Dağı – Ankara (O-4 / TEM)** koridoru için DuckDB ile Ookla + OpenCelliD + OSM tünel/yol verilerinin birleştirilip `deadzones_tr.parquet` üretilmesi.
- [ ] `comms/sms_codec.py`: 160-byte SMS telemetri paketleyici/çözücü + birim testleri.

### Faz 2: Conformal ETA, Anomali Motoru & AI Check-Call (Hafta 3)
- [ ] `notebooks/02_train_conformal_eta.ipynb`: TUM gerçek kamyon verisiyle sefer-bazlı (sıfır sızıntılı) Conformal ETA modeli ve kalibrasyon metrikleri (MAE, %95 kapsama oranı, aralık genişliği).
- [ ] `ml/anomaly.py`: *"Kör noktada ama normal"* vs. *"Çıkış penceresi aşıldı → Check-Call tetikle"* karar motoru.
- [ ] `agent/check_call_agent.py`: Demo + BYOK + Ollama destekli yapılandırılmış durum çıkarım ajanı.

### Faz 3: İnteraktif Arayüz & Girişim Doğrulaması (Hafta 4+)
- [ ] `app/streamlit_app.py`: Sol panelde **Operasyon Kontrol Kulesi** (PyDeck/Folium harita, kör bölge poligonları, Conformal ETA bandı, check-call logları), sağ panelde **Şoför Görünümü** (çevrimdışı önbellek uyarıları, 160-byte SMS önizleme, tek tıkla durum bildirimi).
- [ ] **Saha Doğrulaması:** 10–50 araçlık nakliye firmalarının operasyon müdürleriyle 10 görüşme + anonimleştirilmiş CSV loglarıyla ücretsiz kör nokta/gecikme raporu üzerinden ilk pilot testi.

---

## 9. Mühendislik ve Kodlama Kuralları (AI Asistanları İçin)
1. **Sıfır Veri Sızıntısı:** Tüm ML eğitim ve değerlendirme adımlarında bölme işlemi **kesinlikle sefer-bazlı (voyage/trip-level) veya zaman-bazlı (temporal)** yapılmalıdır; rastgele satır bölmesi yasaktır.
2. **Bellek Verimliliği:** Colab ETL adımlarında büyük Parquet/CSV dosyaları doğrudan `pandas` yerine **DuckDB** veya **Polars** ile filtrelenmelidir.
3. **API Anahtarsız Çalışabilirlik:** Uygulamanın canlı demosu herhangi bir harici API anahtarı gerektirmeden, repodaki hafif işlenmiş verilerle doğrudan çalışabilmelidir.
4. **Test Odaklılık:** `sms_codec.py`, `conformal_eta.py` ve `anomaly.py` modülleri için deterministik `pytest` birim testleri zorunludur.