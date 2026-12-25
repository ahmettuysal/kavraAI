# KavraAI — %100 Python PDF Sohbeti, Konu Anlatımı ve Makale Özetleme Platformu

[![Canlı Siteyi Aç](https://img.shields.io/badge/KavraAI-Canl%C4%B1%20Siteyi%20A%C3%A7-4F46E5?style=for-the-badge&logo=streamlit&logoColor=white)](https://kavraai-c9ekbpyhd2bo2c32kbtret.streamlit.app/)

> **🚀 Kurulum yapmadan doğrudan kullan:** [**https://kavraai-c9ekbpyhd2bo2c32kbtret.streamlit.app/**](https://kavraai-c9ekbpyhd2bo2c32kbtret.streamlit.app/)
> Linke tıkladığınızda site doğrudan açılır; demo modda hemen deneyebilir veya sol menüdeki **`API anahtarı ekle (opsiyonel)`** alanına kendi ücretsiz Gemini API anahtarınızı yazarak tam yapay zeka modunu açabilirsiniz.

Tamamı **Python (Streamlit + SQLite + Pydantic + Pillow + pypdfium2 + Google Gemini API)** ile geliştirilmiş, yerel ve bulut uyumlu bir öğrenme, PDF sohbeti ve makale özetleme uygulamasıdır.

## 🌐 Canlı Yayın (Streamlit Community Cloud)

- **Canlı adres:** [https://kavraai-c9ekbpyhd2bo2c32kbtret.streamlit.app/](https://kavraai-c9ekbpyhd2bo2c32kbtret.streamlit.app/)
- Linke tıklayan herkes hiçbir kurulum yapmadan uygulamayı doğrudan açar; bulutta her ziyaretçinin yüklediği dokümanlar kendi oturumunda ayrı tutulur.
- Kendi kopyanızı yayınlamak isterseniz [share.streamlit.io](https://share.streamlit.io/) üzerinden `ahmettuysal/kavraAI` · `main` · `streamlit_app.py` seçebilirsiniz.

---

## ⚡ Yerel Bilgisayarda Terminal Kullanmadan 3 Adımda Başlat (Windows)

1. Sayfanın sağ üstündeki yeşil **`<> Code`** düğmesine → **`Download ZIP`** seçeneğine tıklayın.
2. İnen ZIP dosyasını bir klasöre çıkartın.
3. Klasör içindeki **`start.bat`** dosyasına **çift tıklayın**.

> İlk açılışta `start.bat` gerekli sanal ortamı (`.venv`), kütüphaneleri ve `.env` dosyasını otomatik hazırlar; ardından site tarayıcınızda **`http://127.0.0.1:8000`** adresinde otomatik açılır. Sonraki açılışlar saniyeler sürer.
>
> **Tek gereksinim:** Bilgisayarınızda [Python 3.11+](https://www.python.org/downloads/) kurulu olması *(kurulumda **"Add Python to PATH"** kutusunu işaretlemeyi unutmayın)*.
>
> **macOS / Linux:** `start.sh` dosyasını çalıştırabilirsiniz (`chmod +x start.sh && ./start.sh`).

### İsteğe Bağlı: Gemini API Anahtarı (`.env`)

Uygulama anahtar olmadan da demo/çevrimdışı modda açılır. Gerçek yapay zeka analizini kullanmak için ilk çalıştırmada otomatik oluşan `.env` dosyasını Not Defteri ile açıp ücretsiz [Google AI Studio](https://aistudio.google.com/apikey) anahtarınızı yazın:

```env
GEMINI_API_KEY=ANAHTARINIZ
GEMINI_MODEL=gemini-3.1-flash-lite
GEMINI_FALLBACK_MODELS=gemini-3.5-flash-lite,gemini-3.5-flash
GEMINI_OVERLOAD_COOLDOWN_SEC=300
```

---

## İki Çalışma Modu

- **📚 Ders Notu Modu (ChatPDF Benzeri Bölünmüş Ekran):**
  - **Sol panel:** `PDF` (tüm sayfalar aşağı kaydırılabilir, hızlı sayfa atlama), `Konular` (tüm konular tek sayfada açık; örnek soru görseli → baştan sona konu anlatımı → anahtar kavramlar → **Kolay → Orta → Zor** detaylı sorular ve çözümleri) ve `İlerleme` (eksik konular paneli, adaptif mini testler, hakimiyet takibi).
  - **Sağ panel:** Sürekli açık **AI Sohbet**; karşılama özeti, önerilen sorular, tıklanabilir **`Sayfa N`** atıfları (sol panelde ilgili sayfaya atlar), adım adım soru çözümü ve **`Ctrl+V`** ile doğrudan ekran görüntüsü (SS) yapıştırma / görsel ekleme.
- **📰 Uzun Makale Modu (Yalnızca Özet):**
  - **Sol panel:** Aşağı kaydırılabilir orijinal PDF görünümü.
  - **Sağ panel:** AI sohbet olmadan sade özet — `Kısaca Özü`, **`Kullanılan Yöntemler`**, **`En İyi Sonuç Veren Yöntem`**, ana noktalar, bölüm özetleri, kavramlar, sonuç ve **`.md` indirme**.

## Özellikler
- **Aydınlık / Karanlık Tema:** Streamlit yerel (native) yüksek kontrastlı tema geçişi.
- **Görsel / Şema Okuma:** PDF ve DOCX içindeki şema/çözümlü soruları çıkarıp görselli pratik sorular üretme (`Pillow` + `pypdfium2`).
- **Dışa Aktarma:** Ders notları ve makale özetlerini tek tıkla **Markdown (`.md`)** olarak indirme.

## Kapsam, Gizlilik ve Sınırlar
- **Kullanım kapsamı:** Yerel, tek kullanıcılı çalışma aracıdır; veriler bilgisayarınızdaki `data/kavra.db` (SQLite) dosyasında saklanır.
- **Veri gizliliği:** Yapay zeka modunda yüklenen içerikler analiz için Google Gemini API'ye gönderilir. Hassas/gizli belgeler yüklemeden önce bu durumu göz önünde bulundurun.
- **Taranmış PDF (OCR) sınırı:** Yalnızca görsel içeren (metin katmanı bulunmayan) PDF'lerde sınırlı metin çıkarımı yapılır; sistem eksik sayfalar için uyarı gösterir.

## Manuel Kurulum (İsteğe Bağlı)

```powershell
py -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
.\.venv\Scripts\streamlit.exe run streamlit_app.py --server.address 127.0.0.1 --server.port 8000
```

## Doğrulanmış Test Paketi

```powershell
.\.venv\Scripts\pytest.exe -v
```

**16/16 otomatik test:** uzun doküman parçalı bölme, taranmış/kısmen taranmış PDF uyarıları, AI sohbet atıfları ve doküman-dışı uyarı, bozuk JSON kurtarma ve `503`/`429` yedek model geçişi, Bloom çeşitliliği ve soru tekilleştirme, makale modu ve `.md` dışa aktarma, tüm zorluk seviyelerinde örnek garantisi, PDF görsel çıkarma, Aydınlık/Karanlık yerel tema, `AppTest` arayüz duman testi, eksik konu geri bildirimi, görselli soru üretimi, makale yöntem/en iyi sonuç çıkarımı, tek sayfada tam anlatım ve görünür çözümler, `source.pdf` kaydı ve atıf atlama, AI'sız dikey kaydırılabilir makale görünümü.
