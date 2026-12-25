# KavraAI — %100 Python Yapay Zeka Destekli Öğrenme ve Makale Özetleme Platformu

Tamamı **Python (Streamlit + SQLite + Pydantic + Google Gemini API)** ile geliştirilmiş, yerel tek kullanıcılı bir öğrenme ve özetleme uygulamasıdır.

## İki Bağımsız Çalışma Modu

- **📚 Ders Notu (Ana Mod):**
  - Uzun PDF/DOCX/TXT ders notlarını sayfa etiketlerini koruyarak parçalı (map-reduce) işler; orta bölümlerdeki kritik tanım ve formülleri kaybetmeden konu modüllerine ayırır.
  - Her konuda **kaynak sayfa/bölüm atıfı**, sade anlatım, LaTeX formül desteği, günlük hayat benzetmesi, **Kolay → Orta → Zor** örnekler (özel temadan yeni örnek üretme dahil) ve pekiştirme soruları sunar.
  - **Bloom taksonomisi** (Hatırlama, Kavrama, Uygulama, Analiz) çeşitliliği ve soru tekrarını önleme mekanizmalı adaptif mini testler; `mastered` (*Testle Pekiştirildi*) ile `skipped` (*Önceden Biliniyor / Atlandı*) ayrımı.
  - **Daha Basit Anlat (Mikro Ders)**, kaynak atıflı ve doküman-dışı soru uyarılı **AI Sohbet**, tek tıkla **Markdown (`.md`) dışa aktarma**.
- **📰 Uzun Makale (Sadece Özet Modu):**
  - Ders/test modülleri olmadan yalnızca yönetici özeti (TL;DR), ana noktalar, kaynak referanslı bölüm özetleri, terimler sözlüğü, sonuç ve **`.md` indirme** sunar.

## Kurulum ve Çalıştırma

### Ön Koşullar
- Python 3.11+ (proje Python 3.13 üzerinde test edilmiştir)
- Google Gemini API anahtarı *(isteğe bağlı — girilmezse çevrimdışı analiz motoru çalışır)*

### Windows Hızlı Başlatma
Klasördeki `start.bat` dosyasına çift tıklayarak `http://127.0.0.1:8000` adresinde başlatabilirsiniz.

### Manuel Çalıştırma (PowerShell)
```powershell
cd "C:\Users\ahmet\Desktop\Python Proje"
py -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
.\.venv\Scripts\streamlit.exe run streamlit_app.py --server.address 127.0.0.1 --server.port 8000
```

## Yapılandırma (`.env`)

API anahtarı ve model politikası yalnızca backend `.env` dosyasında tutulur (arayüzde yer almaz):

```env
GEMINI_API_KEY=ANAHTARINIZ
GEMINI_MODEL=gemini-3.1-flash-lite
GEMINI_FALLBACK_MODELS=gemini-3.5-flash-lite,gemini-3.5-flash
GEMINI_OVERLOAD_COOLDOWN_SEC=300
```

## Kapsam, Gizlilik ve Sınırlar
- **Kullanım kapsamı:** Yerel, tek kullanıcılı çalışma aracıdır; veriler bilgisayarınızdaki `data/kavra.db` (SQLite) dosyasında saklanır.
- **Veri gizliliği:** Yapay zeka modunda yüklenen metinler analiz için Google Gemini API'ye gönderilir. Hassas/gizli kurum belgeleri yüklenmeden önce bu durum göz önünde bulundurulmalıdır.
- **Taranmış PDF (OCR) sınırı:** Yalnızca görsel içeren (metin katmanı bulunmayan) PDF'ler OCR yapılmadan okunamaz; kısmen metinsiz PDF'lerde sistem kullanıcıya uyarı gösterir.

## Doğrulanmış Test Kapsamı

```powershell
.\.venv\Scripts\pytest.exe -v
```

Otomatik test paketi (**7/7 test**):
1. Uzun doküman parçalı bölme (`chunk_text_with_pages`) ve orta bölüm / sayfa etiketi koruması
2. Tamamen taranmış PDF hatası ve kısmen taranmış PDF uyarı tespiti
3. AI Sohbet kaynak atıfları (`citations`) ve doküman dışı soru uyarısı (`in_document=False`)
4. Bozuk JSON kurtarma (Pydantic doğrulama + yeniden deneme) ve `503`/`429` yedek model geçişi
5. Şeffaf hakimiyet formülü, `skipped` vs `mastered` ayrımı, Bloom düzeyleri ve soru tekilleştirme
6. Makale-sadece-özet modu kısıtı ve Ders Notu / Makale Markdown (`.md`) dışa aktarımı
7. `Streamlit AppTest` ile arayüz açılışı, gizlilik notu görünürlüğü ve karanlık tema geçişi
