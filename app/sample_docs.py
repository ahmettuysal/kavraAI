"""Hazır örnek ders notları ve makaleler (tek tıkla sistemi test etmek için)."""

from typing import Dict, Any, List

SAMPLE_DOCUMENTS: Dict[str, Dict[str, Any]] = {
    "makine_ogrenmesi": {
        "id": "makine_ogrenmesi",
        "doc_kind": "lecture_notes",
        "title": "Makine Öğrenmesine Giriş: Temel Kavramlar ve Model Eğitimi",
        "category": "Bilgisayar Bilimleri • Ders Notu",
        "description": "Gözetimli öğrenme, aşırı öğrenme (overfitting), eğitim/test ayrımı ve değerlendirme metrikleri.",
        "raw_text": """1. Makine Öğrenmesi Nedir?
Makine öğrenmesi, bilgisayarlara her kuralı tek tek elle yazmak yerine, geçmiş verilerden örüntü (kalıp) çıkararak karar verme yeteneği kazandıran yapay zeka alt dalıdır. Geleneksel programlamada bilgisayarlara veri ve kurallar verilir, sonuç üretilir. Makine öğrenmesinde ise veri ve beklenen sonuçlar verilir; sistem aradaki kuralları kendisi keşfeder.

2. Gözetimli ve Gözetimsiz Öğrenme
Gözetimli öğrenmede (Supervised Learning) her verinin doğru cevabı, yani etiketi bellidir. Örneğin e-postaların 'spam' veya 'normal' olarak etiketlenmiş örnekleriyle model eğitilir. Regresyon sayısal değer tahmin ederken (ev fiyatı gibi), sınıflandırma kategorik etiket tahmin eder. Gözetimsiz öğrenmede (Unsupervised Learning) ise etiket yoktur; algoritma verilerdeki gizli grupları kendi bulur. Müşterileri alışveriş alışkanlıklarına göre segmentlere ayırmak (kümeleme) buna örnektir.

3. Eğitim, Doğrulama ve Test Verisi Ayrımı
Bir modelin gerçekten öğrenip öğrenmediğini anlamak için eldeki veri mutlaka bölünür. Eğitim seti (Training Set) modelin kuralları öğrendiği bölümdür. Doğrulama seti (Validation Set) modelin hiperparametrelerini ayarlamak için kullanılır. Test seti (Test Set) ise modelin daha önce hiç görmediği veriler üzerindeki gerçek başarısını ölçen final sınavı gibidir. Test verisi eğitim sürecine kesinlikle karıştırılmamalıdır; aksi halde veri sızıntısı (data leakage) oluşur.

4. Aşırı Öğrenme (Overfitting) ve Eksik Öğrenme (Underfitting)
Aşırı öğrenme, modelin eğitim verisindeki gürültüyü ve istisnaları bile ezberlemesidir. Bu durumda eğitim başarısı çok yüksek görünür ama yeni verilerde performans sert biçimde düşer. Eksik öğrenme ise modelin verideki temel ilişkiyi bile yakalayamayacak kadar basit kalmasıdır. Aşırı öğrenmeyi önlemek için daha fazla veri toplamak, düzenlileştirme (regularization), erken durdurma (early stopping) ve çapraz doğrulama (cross-validation) yöntemleri kullanılır.

5. Model Performans Metrikleri
Sınıflandırma modellerinde yalnızca doğruluk (Accuracy) oranına bakmak dengesiz veri setlerinde yanıltıcı olabilir. Örneğin nadir bir hastalıkta herkesi 'sağlıklı' tahmin eden bir model %99 doğruluk alabilir ama hastaları hiç yakalayamaz. Bu yüzden Kesinlik (Precision — pozitif dediklerimizin kaçı gerçekten pozitif?), Duyarlılık (Recall — gerçek pozitiflerin kaçını yakaladık?) ve ikisinin harmonik ortalaması olan F1-Skoru birlikte değerlendirilir.""",
        "analysis": {
            "overview_simple": (
                "Bu ders notu, bilgisayarların 'veriden nasıl öğrendiğini' en temelden anlatır. "
                "Klasik yazılımlarda bilgisayara her adımı biz tarif ederiz; makine öğrenmesinde ise ona bolca örnek gösteririz "
                "ve bilgisayar ortak kalıpları kendi bulur. Notlar, öğrenme türlerini (etiketli ve etiketsiz), modeli sınava sokma "
                "kurallarını (eğitim/test ayrımı), ezberleme tehlikesini (overfitting) ve başarıyı doğru ölçme yöntemlerini kapsar."
            ),
            "big_picture_analogy": (
                "Makine öğrenmesini bir öğrencinin sınava hazırlanmasına benzetebilirsin: Geçmiş soru bankası 'eğitim verisi', "
                "deneme sınavları 'doğrulama verisi', gerçek sınav ise 'test verisi'dir. Soruları mantığıyla kavrayan öğrenci "
                "başarılı olur; cevap anahtarını ezberleyen öğrenci (overfitting) ise yeni sorularda tökezler."
            ),
            "study_roadmap": [
                "Önce geleneksel programlama ile makine öğrenmesi arasındaki temel farkı kavra.",
                "Gözetimli ve gözetimsiz öğrenmeyi günlük hayattan birer örnekle zihninde eşleştir.",
                "Eğitim, doğrulama ve test setlerinin neden asla karıştırılmaması gerektiğini öğren.",
                "Overfitting ile underfitting farkını grafik/sınav örneği üzerinden pekiştir.",
                "Dengesiz verilerde neden tek başına Accuracy'nin yetmediğini mini testle kontrol et."
            ],
            "key_takeaways": [
                "Makine öğrenmesi kural yazmak yerine veriden kural keşfetmeye dayanır.",
                "Etiketli veride gözetimli, etiketsiz veride gözetimsiz öğrenme kullanılır.",
                "Test seti modelin hiç görmediği gerçek dünya sınavıdır; eğitimde kullanılmaz.",
                "Overfitting ezberlemek, underfitting ise hiç öğrenememektir.",
                "Nadir olayları tespit ederken Accuracy yerine Precision, Recall ve F1-Skoru kritiktir."
            ],
            "topics": [
                {
                    "title": "Makine Öğrenmesi Temel Mantığı",
                    "difficulty": "Temel",
                    "simple_summary": (
                        "Geleneksel programlamada biz kuralları yazarız ve bilgisayar uygular. Makine öğrenmesinde ise "
                        "bilgisayara çok sayıda örnek veri ve sonuç gösteririz; bilgisayar bu örnekler arasındaki gizli "
                        "ilişkiyi matematiksel olarak kendisi öğrenir."
                    ),
                    "analogy": (
                        "Bir çocuğa kediyi tanımlamak için 'kulak uzunluğu 5 cm, bıyığı 12 tane' diye kurallar yazmak yerine "
                        "ona 100 tane kedi fotoğrafı göstermek gibidir; çocuk bir süre sonra kediyi kendi tanır."
                    ),
                    "examples": [
                        {
                            "level": "Kolay",
                            "title": "E-posta Spam Filtresi Nasıl Öğrenir?",
                            "scenario": "Gelen kutuna her gün yüzlerce reklam ve dolandırıcılık e-postası geliyor.",
                            "step_by_step": [
                                "Sisteme daha önce 'Spam' ve 'Normal' diye işaretlenmiş 50.000 e-posta verilir.",
                                "Model; 'Ücretsiz hediye kazandınız', garip linkler ve gönderici saatleri gibi ortak kalıpları kendi fark eder.",
                                "Yeni bir e-posta geldiğinde bu öğrendiği kalıplara bakarak saniyesinde spam klasörüne taşır."
                            ],
                            "takeaway": "Yazılımcı tek tek kelime yasağı yazmaz; model örneklerden kuralları kendisi çıkarır."
                        },
                        {
                            "level": "Orta",
                            "title": "Müzik Uygulaması Şarkı Önerisi",
                            "scenario": "Spotify veya YouTube Music senin beğeneceğin yeni şarkıları nasıl biliyor?",
                            "step_by_step": [
                                "Sonuna kadar dinlediğin ve atladığın şarkıların temposu, türü ve saati kaydedilir.",
                                "Model seninle benzer zevke sahip binlerce kullanıcının örüntülerini karşılaştırır.",
                                "Hiç dinlemediğin ama hoşuna gitme ihtimali yüksek şarkıyı 'Haftalık Keşif' listene koyar."
                            ],
                            "takeaway": "Geçmiş davranış verileri biriktikçe tahmin kalitesi otomatik artar."
                        },
                        {
                            "level": "Zor",
                            "title": "Kredi Kartı Sahtekarlığını Milisaniyede Yakalama",
                            "scenario": "Kartınla İstanbul'da kahve aldıktan 3 dakika sonra başka bir ülkeden yüksek tutarlı harcama deneniyor.",
                            "step_by_step": [
                                "Sistem yalnızca sabit bir limit kuralına değil; konum hızı, cihaz parmak izi, saat ve geçmiş harcama dağılımına birlikte bakar.",
                                "Yüzlerce özelliği eşzamanlı değerlendirerek normal davranış kalıbından sapma olasılığını hesaplar.",
                                "Risk eşiği aşıldığında işlemi anında reddedip doğrulama SMS'i gönderir."
                            ],
                            "takeaway": "İnsanların elle yazamayacağı kadar çok değişkenli dinamik kurallar makine öğrenmesiyle modellenir."
                        }
                    ],
                    "key_concepts": [
                        {"term": "Örüntü (Pattern)", "simple_definition": "Veriler içinde tekrar eden düzen veya gizli ilişki."},
                        {"term": "Model", "simple_definition": "Veriden öğrenilen kuralları içinde tutan ve yeni tahmin yapan yapı."}
                    ],
                    "reinforcement_questions": [
                        {
                            "question": "Geleneksel programlama ile makine öğrenmesi arasındaki en temel girdi/çıktı farkı nedir?",
                            "hint": "Hangisinde kuralları insan yazar, hangisinde bilgisayar bulur?",
                            "answer": "Geleneksel programlamada veri + kural verilir, sonuç alınır. Makine öğrenmesinde veri + sonuç verilir, kuralları (modeli) bilgisayar çıkarır."
                        },
                        {
                            "question": "Sürekli değişen spam e-postaları yakalamak için neden klasik kural yazmak zorlaşır?",
                            "hint": "Spam gönderenler kelimeleri sürekli değiştirir.",
                            "answer": "Her yeni hile için elle kural yazmak imkansızlaşır; makine öğrenmesi yeni örneklerden kalıpları otomatik güncelleyebilir."
                        }
                    ]
                },
                {
                    "title": "Gözetimli ve Gözetimsiz Öğrenme",
                    "difficulty": "Temel",
                    "simple_summary": (
                        "Eğer elindeki verilerin doğru cevapları (etiketleri) varsa buna Gözetimli Öğrenme denir; burada "
                        "sayı tahmini (regresyon) veya kategori tahmini (sınıflandırma) yapılır. Doğru cevap etiketi yoksa "
                        "Gözetimsiz Öğrenme devreye girer ve benzer verileri kendi kendine gruplar."
                    ),
                    "analogy": (
                        "Gözetimli öğrenme cevap anahtarı olan test kitabı çözmek gibidir. Gözetimsiz öğrenme ise üzerinde "
                        "isim yazmayan karışık bir meyve sepetini renk ve şekline göre kendin gruplamaya benzer."
                    ),
                    "examples": [
                        {
                            "level": "Kolay",
                            "title": "Gözetimli — Ev Fiyatı Tahmini (Regresyon)",
                            "scenario": "110 m², 3+1 ve metroya 5 dk yürüme mesafesindeki bir dairenin piyasa fiyatını bulmak istiyorsun.",
                            "step_by_step": [
                                "Geçmişte satılmış 10.000 evin özellikleri ve gerçek satış fiyatları (etiket) modele verilir.",
                                "Model her ekstra metrekarenin ve metro yakınlığının fiyata etkisini öğrenir.",
                                "Yeni dairenin özelliklerini girince sayısal fiyat tahmini (ör. 4.850.000 TL) üretir."
                            ],
                            "takeaway": "Doğru cevap etiketi varsa ve sonuç bir sayıysa bu Gözetimli Regresyon'dur."
                        },
                        {
                            "level": "Orta",
                            "title": "Gözetimsiz — Market Müşteri Gruplama (Kümeleme)",
                            "scenario": "Bir süpermarket 100.000 müşterisinin fişlerine sahip ama önceden müşteri grubu etiketi yok.",
                            "step_by_step": [
                                "Algoritma sadece fişlerdeki ürün kombinasyonlarına bakar.",
                                "Bebek bezi+mama alanları Grup A, sporcu gıdası alanları Grup B, sadece hafta sonu toplu alışveriş yapanları Grup C diye kendi ayırır."
                            ],
                            "takeaway": "Önceden etiket olmadan gizli grupları keşfetmek Gözetimsiz Öğrenme'dir."
                        },
                        {
                            "level": "Zor",
                            "title": "Hibrit Kullanım: Önce Kümeleme, Sonra Sınıflandırma",
                            "scenario": "Bir dijital banka hem dolandırıcılığı yakalamak hem de bilinmeyen yeni saldırı tiplerini fark etmek istiyor.",
                            "step_by_step": [
                                "Bilinen geçmiş vakalarla Gözetimli Sınıflandırma modeli eğitilir.",
                                "Aynı anda Gözetimsiz Anomali/Kümeleme modeli normal kümelerin dışında kalan yepyeni garip işlemleri işaretler.",
                                "Uzmanlar bu yeni vakaları etiketledikçe gözetimli model de güncellenir."
                            ],
                            "takeaway": "Gerçek sistemlerde gözetimli ve gözetimsiz öğrenme çoğu zaman birbirini tamamlar."
                        }
                    ],
                    "key_concepts": [
                        {"term": "Regresyon", "simple_definition": "Ev fiyatı veya sıcaklık gibi sürekli bir sayısal değer tahmin etme."},
                        {"term": "Sınıflandırma", "simple_definition": "Spam/normal veya hasta/sağlıklı gibi kategori seçme."},
                        {"term": "Kümeleme (Clustering)", "simple_definition": "Etiketsiz verileri benzerliklerine göre gruplara ayırma."}
                    ],
                    "reinforcement_questions": [
                        {
                            "question": "Bir evin metrekaresine bakarak TL cinsinden fiyatını tahmin etmek hangi öğrenme türüne girer?",
                            "hint": "Çıktı bir kategori mi, yoksa sayısal bir değer mi?",
                            "answer": "Geçmiş satış fiyatları etiket olduğu ve sonuç sayısal bir değer olduğu için Gözetimli Öğrenme altında Regresyon problemidir."
                        },
                        {
                            "question": "Bir e-ticaret sitesinin müşterileri önceden tanımlı gruplar olmadan benzer harcama alışkanlıklarına göre ayırması nedir?",
                            "hint": "Elimizde önceden verilmiş bir etiket yok.",
                            "answer": "Gözetimsiz Öğrenme (Kümeleme / Clustering) örneğidir."
                        }
                    ]
                },
                {
                    "title": "Eğitim, Doğrulama ve Test Verisi Ayrımı",
                    "difficulty": "Orta",
                    "simple_summary": (
                        "Modelin gerçek başarısını dürüstçe ölçmek için veri üç parçaya ayrılır: Eğitim setiyle model öğrenir, "
                        "doğrulama setiyle ince ayarlar yapılır, test setiyle ise hiç görmediği verilerdeki performansı ölçülür. "
                        "Test verisi eğitime sızarsa (data leakage) model sahte bir yüksek başarı gösterir."
                    ),
                    "analogy": (
                        "Üniversite sınavına hazırlanan öğrencinin ders çalışması eğitim, deneme sınavı doğrulama, "
                        "gerçek YKS ise test setidir. Gerçek sınav sorularını önceden görmek (veri sızıntısı) gerçek bilgiyi ölçmez."
                    ),
                    "examples": [
                        {
                            "level": "Kolay",
                            "title": "10.000 Fotoğraflık Kedi-Köpek Projesinde Veri Bölme",
                            "scenario": "Elinde 10.000 etiketli hayvan fotoğrafı var ve en güvenilir modeli kurmak istiyorsun.",
                            "step_by_step": [
                                "7.000 fotoğraf (%70) Eğitim Seti olur: Model kulak ve burun şekillerini buradan öğrenir.",
                                "1.500 fotoğraf (%15) Doğrulama Seti olur: Farklı model ayarlarını burada yarıştırıp en iyisini seçersin.",
                                "1.500 fotoğraf (%15) Test Seti kilitli kasada bekler; her şey bitince gerçek sınav puanı buradan ölçülür."
                            ],
                            "takeaway": "Test seti kutusu sadece en sonda bir kez açılır; aksi halde sonuç kendini kandırmak olur."
                        },
                        {
                            "level": "Orta",
                            "title": "Aynı Hastanın Röntgenlerini Yanlışlıkla İki Sete Bölmek",
                            "scenario": "Bir hastanede her hastadan 5 farklı açıdan röntgen çekilmiş ve veriler rastgele bölünmüş.",
                            "step_by_step": [
                                "Aynı hastanın 3 görüntüsü eğitime, 2 görüntüsü teste düşerse model hastalığı değil hastanın kemik yapısını tanır.",
                                "Doğru yöntem: Veriyi fotoğraf bazında değil, hasta bazında (Group Split) bölmektir."
                            ],
                            "takeaway": "Birbirine bağlı örnekler eğitim ve test arasında paylaşılırsa gizli veri sızıntısı oluşur."
                        },
                        {
                            "level": "Zor",
                            "title": "Zaman Serisinde Gelecekten Sızıntı Hatası (Borsa / Satış Tahmini)",
                            "scenario": "2020-2025 arası günlük satış verisiyle gelecek haftanın satışını tahmin edeceksin.",
                            "step_by_step": [
                                "Veriyi rastgele karıştırıp bölersen 2024 verisiyle eğitip 2022'yi tahmin edersin — yani gelecek bilgisi sızar.",
                                "Ayrıca ölçekleme (normalizasyon) ortalamasını tüm veriden hesaplamak da test bilgisini eğitime taşır.",
                                "Doğru yöntem: Kronolojik bölme yapmak ve tüm ön işleme istatistiklerini sadece eğitim setinden hesaplamaktır."
                            ],
                            "takeaway": "Ön işleme adımları bile test seti ayrıldıktan sonra yalnızca eğitim seti üzerinde öğrenilmelidir."
                        }
                    ],
                    "key_concepts": [
                        {"term": "Veri Sızıntısı (Data Leakage)", "simple_definition": "Test bilgisinin farkında olmadan eğitim sürecine karışması."},
                        {"term": "Hiperparametre", "simple_definition": "Eğitim başlamadan bizim seçtiğimiz model ayarları."}
                    ],
                    "reinforcement_questions": [
                        {
                            "question": "Neden tüm veriyi eğitim için kullanıp aynı veriyle başarı ölçmeyiz?",
                            "hint": "Aynı soruları tekrar sorarsan ezberi mi anlarsın, öğrenmeyi mi?",
                            "answer": "Model eğitim verisini ezberlemiş olabilir; hiç görmediği test verisi olmadan gerçek dünyada işe yarayıp yaramayacağını bilemeyiz."
                        },
                        {
                            "question": "Doğrulama (Validation) seti ile Test seti arasındaki görev farkı nedir?",
                            "hint": "Biri ayar yaparken, biri en sonda kullanılır.",
                            "answer": "Doğrulama seti model ayarlarını (hiperparametreleri) seçmek için kullanılır; test seti ise her şey bittikten sonra yalnızca nihai ölçüm için kullanılır."
                        }
                    ]
                },
                {
                    "title": "Aşırı Öğrenme (Overfitting) ve Eksik Öğrenme (Underfitting)",
                    "difficulty": "Orta",
                    "simple_summary": (
                        "Aşırı öğrenme (Overfitting), modelin eğitim verisindeki rastgele detayları bile ezberleyip yeni "
                        "verilerde başarısız olmasıdır. Eksik öğrenme (Underfitting) ise modelin çok basit kalıp ana mantığı "
                        "bile öğrenememesidir. Hedef ikisinin ortasındaki dengeli genellemedir."
                    ),
                    "analogy": (
                        "Sadece 5 alıştırma sorusunun cevabını 'A, C, B, D, A' diye ezberlemek Overfitting; "
                        "konuya hiç bakmadan tüm sorulara 'A' işaretlemek ise Underfitting'dir."
                    ),
                    "examples": [
                        {
                            "level": "Kolay",
                            "title": "Arka Plana Bakıp Kedi Sanan Model (Overfitting Örneği)",
                            "scenario": "Eğitim setindeki bütün kedi fotoğrafları yeşil çimen üzerinde, köpekler ise evde çekilmiş olsun.",
                            "step_by_step": [
                                "Model kedinin yüzünü öğrenmek yerine 'arka plan yeşilse kedi' kısayolunu ezberler.",
                                "Eğitim testinde %99 başarı alır ama testte çimen üstünde bir köpek görünce ona 'kedi' der!",
                                "Çözüm: Farklı ortamlardan daha fazla fotoğraf eklemek ve düzenlileştirme (regularization) kullanmaktır."
                            ],
                            "takeaway": "Eğitimde çok yüksek, yeni veride düşük başarı her zaman ezberleme (Overfitting) alarmıdır."
                        },
                        {
                            "level": "Orta",
                            "title": "Sıcaklık-Dondurma Satışında Çok Basit Model (Underfitting)",
                            "scenario": "Hava 15°C ile 35°C arası arttıkça dondurma satışı eğrisel olarak hızla yükseliyor ama sen tek bir düz çizgi uyduruyorsun.",
                            "step_by_step": [
                                "Model hem eğitim verisinde (%58) hem doğrulama verisinde (%56) düşük performans verir.",
                                "Çözüm: Daha esnek bir model seçmek veya hafta sonu / mevsim gibi ek anlamlı özellikler eklemektir."
                            ],
                            "takeaway": "Hem eğitim hem test hatası yüksekse model fazla basittir (Underfitting)."
                        },
                        {
                            "level": "Zor",
                            "title": "Erken Durdurma (Early Stopping) ile U-Eğrisini Yakalamak",
                            "scenario": "Bir derin öğrenme modelini 100 tur (epoch) eğitiyorsun ve her turda eğitim ile doğrulama hatasını izliyorsun.",
                            "step_by_step": [
                                "1. turdan 22. tura kadar hem eğitim hatası hem doğrulama hatası birlikte düşer.",
                                "23. turdan sonra eğitim hatası sıfıra yaklaşırken doğrulama hatası yeniden yükselmeye başlar — ezberleme başlamıştır.",
                                "Early Stopping mekanizması 22. turdaki en dengeli ağırlıkları saklayıp eğitimi durdurur."
                            ],
                            "takeaway": "Daha uzun eğitmek her zaman daha iyi model üretmez; en iyi genelleme doğrulama hatasının dip noktasındadır."
                        }
                    ],
                    "key_concepts": [
                        {"term": "Overfitting", "simple_definition": "Eğitimde çok yüksek, testte düşük başarı (ezberleme)."},
                        {"term": "Underfitting", "simple_definition": "Hem eğitimde hem testte düşük başarı (yetersiz öğrenme)."},
                        {"term": "Regularization", "simple_definition": "Modelin aşırı karmaşıklaşıp ezberlemesini engelleyen ceza tekniği."}
                    ],
                    "reinforcement_questions": [
                        {
                            "question": "Bir model eğitim verisinde %99, test verisinde %62 başarı alıyorsa burada ne yaşanıyordur?",
                            "hint": "Eğitim ile test arasında dev bir uçurum var.",
                            "answer": "Aşırı öğrenme (Overfitting) yaşanıyordur; model eğitim örneklerini ezberlemiş ama genelleme yapamamıştır."
                        },
                        {
                            "question": "Aşırı öğrenmeyi azaltmak için kullanılabilecek iki yöntem say.",
                            "hint": "Veri miktarı, ceza ekleme veya eğitimi zamanında durdurma.",
                            "answer": "Daha fazla veri eklemek, düzenlileştirme (regularization), erken durdurma (early stopping) veya çapraz doğrulama kullanmak."
                        }
                    ]
                },
                {
                    "title": "Model Değerlendirme Metrikleri (Accuracy, Precision, Recall, F1)",
                    "difficulty": "İleri",
                    "simple_summary": (
                        "Dengesiz verilerde (örneğin %99 sağlıklı, %1 hasta) sadece genel doğruluk (Accuracy) yanıltıcıdır. "
                        "Bu nedenle 'hasta dediklerimin kaçı gerçekten hasta?' sorusuna Precision, 'gerçek hastaların kaçını "
                        "yakalayabildim?' sorusuna ise Recall yanıt verir. F1-Skoru bu ikisini dengeler."
                    ),
                    "analogy": (
                        "Bir balık ağı düşün: Ağdaki balıkların ne kadarının gerçekten hedeflediğin somon olduğu Precision; "
                        "nehirdeki tüm somonların yüzde kaçını yakalayabildiğin ise Recall'dur."
                    ),
                    "examples": [
                        {
                            "level": "Kolay",
                            "title": "Nadir Hastalıkta %99 Doğruluk Tuzağı",
                            "scenario": "100 kişilik bir grupta sadece 1 kişi hasta. Hiç düşünmeden herkese 'sağlıklı' diyen bir model düşün.",
                            "step_by_step": [
                                "Model 100 kişiden 99'unu doğru bildiği için Accuracy %99 çıkar.",
                                "Ama tek gerçek hastayı kaçırdığı için Recall %0'dır — tıbben hiçbir işe yaramaz."
                            ],
                            "takeaway": "Dengesiz verilerde yüksek Accuracy tek başına modelin iyi olduğunu kanıtlamaz."
                        },
                        {
                            "level": "Orta",
                            "title": "Hastanede 1.000 Kişilik Tarama Testi Hesabı",
                            "scenario": "1.000 kişinin 10'u gerçekten hasta, 990'ı sağlıklı. Modelin 12 kişiye 'hasta' dedi ve bunların 8'i gerçekten hasta çıktı.",
                            "step_by_step": [
                                "Precision (Kesinlik): Hasta dediği 12 kişiden 8'i gerçekten hasta → 8/12 = %66.7.",
                                "Recall (Duyarlılık): Gerçek 10 hastadan 8'ini yakaladı → 8/10 = %80.",
                                "F1-Skoru bu iki değerin dengeli ortalamasını (%72.7) verir."
                            ],
                            "takeaway": "Precision yanlış alarmları, Recall ise gözden kaçan gerçek vakaları ölçer."
                        },
                        {
                            "level": "Zor",
                            "title": "Precision-Recall Dengesinde Karar Eşiği (Threshold) Seçimi",
                            "scenario": "Bir e-posta spam filtresi ile bir kanser erken uyarı sistemi aynı olasılık çıktısını (0.0 - 1.0) üretiyor.",
                            "step_by_step": [
                                "Kanser taramasında eşiği 0.25'e düşürürsün: Daha fazla kişiyi ileri teste çağırırsın (Precision düşer) ama hasta kaçırmazsın (Recall %98'e çıkar).",
                                "Spam filtresinde eşiği 0.85'e çıkarırsın: Önemli iş teklifi mailinin çöpe gitmesini önlersin (Precision çok yüksek tutulur)."
                            ],
                            "takeaway": "Doğru metrik ve karar eşiği, yanlış pozitif ile yanlış negatifin gerçek hayattaki maliyetine göre seçilir."
                        }
                    ],
                    "key_concepts": [
                        {"term": "Precision (Kesinlik)", "simple_definition": "Pozitif tahminlerin gerçekten doğru çıkma oranı."},
                        {"term": "Recall (Duyarlılık)", "simple_definition": "Gerçekte pozitif olan vakaların yakalanma oranı."},
                        {"term": "F1-Skoru", "simple_definition": "Precision ve Recall'un dengeli (harmonik) ortalaması."}
                    ],
                    "reinforcement_questions": [
                        {
                            "question": "Kanser tarama testinde hastayı gözden kaçırmamak çok kritikse hangi metriğe öncelik verilmelidir?",
                            "hint": "Gerçek hastaların tamamına yakınını yakalamak istiyoruz.",
                            "answer": "Recall (Duyarlılık) metriğine öncelik verilmelidir çünkü gerçek pozitifleri kaçırmanın bedeli çok yüksektir."
                        },
                        {
                            "question": "1000 kişiden 990'ı sağlıklı, 10'u hasta. Herkese 'sağlıklı' diyen modelin Accuracy ve Recall değeri ne olur?",
                            "hint": "10 hastadan kaçını yakaladı?",
                            "answer": "Accuracy %99 gibi çok yüksek görünür ama hiç hasta yakalayamadığı için Recall %0 olur."
                        }
                    ]
                }
            ]
        },
        "quiz_bank": [
            {
                "topic_index": 0,
                "question": "Makine öğrenmesini geleneksel programlamadan ayıran temel özellik aşağıdakilerden hangisidir?",
                "options": [
                    "Tüm karar kurallarının yazılımcı tarafından tek tek kodlanması",
                    "Veri ve örnek sonuçlardan yararlanarak kuralların sistem tarafından öğrenilmesi",
                    "Bilgisayarın hiç veriye ihtiyaç duymadan çalışması",
                    "Yalnızca matematiksel toplama işlemlerinde kullanılması"
                ],
                "correct_index": 1,
                "explanation": "Makine öğrenmesinde bilgisayara veri ve beklenen çıktılar (veya sadece veri) sunulur; sistem örüntüleri ve kuralları veriden kendisi çıkarır.",
                "difficulty": "Temel"
            },
            {
                "topic_index": 0,
                "question": "Bir makine öğrenmesi sisteminin eğitim sonrasında yeni tahminler üretmek için oluşturduğu yapıya ne ad verilir?",
                "options": ["Derleyici", "Model", "Veri sızıntısı", "Statik kural tablosu"],
                "correct_index": 1,
                "explanation": "Veriden çıkarılan ilişkileri barındıran ve yeni veriler geldiğinde tahmin üreten yapıya 'model' denir.",
                "difficulty": "Temel"
            },
            {
                "topic_index": 1,
                "question": "Etiketlenmemiş müşteri verilerini alışveriş benzerliklerine göre otomatik gruplara ayırmak hangi kategoriye girer?",
                "options": [
                    "Gözetimli öğrenme — Regresyon",
                    "Gözetimli öğrenme — Sınıflandırma",
                    "Gözetimsiz öğrenme — Kümeleme",
                    "Veri sızıntısı"
                ],
                "correct_index": 2,
                "explanation": "Önceden verilmiş doğru etiketler olmadığı için bu işlem Gözetimsiz Öğrenme altındaki Kümeleme (Clustering) yöntemidir.",
                "difficulty": "Temel"
            },
            {
                "topic_index": 1,
                "question": "Aşağıdakilerden hangisi bir Regresyon problemine örnektir?",
                "options": [
                    "E-postanın spam olup olmadığını belirlemek",
                    "Bir hastanın MRI görüntüsünde tümör var/yok tespiti yapmak",
                    "Geçmiş verilere göre gelecek ayın elektrik tüketimini kWh cinsinden tahmin etmek",
                    "Haber makalelerini etiket olmadan konularına göre kümelemek"
                ],
                "correct_index": 2,
                "explanation": "Regresyon sürekli bir sayısal değer (örneğin kWh miktarı veya ev fiyatı) tahmin eder.",
                "difficulty": "Orta"
            },
            {
                "topic_index": 2,
                "question": "Test verisinin yanlışlıkla eğitim aşamasına dahil edilmesi hangi soruna yol açar?",
                "options": [
                    "Veri sızıntısı (Data Leakage) ve gerçekte olmayan yüksek skor yanılgısı",
                    "Modelin daha hızlı genelleme yapması",
                    "Regresyonun sınıflandırmaya dönüşmesi",
                    "Hiperparametrelerin tamamen silinmesi"
                ],
                "correct_index": 0,
                "explanation": "Test seti eğitime karışırsa model sınav sorularını önceden görmüş gibi olur (veri sızıntısı) ve gerçek performansı ölçülemez.",
                "difficulty": "Orta"
            },
            {
                "topic_index": 2,
                "question": "Hiperparametre ayarlarını yapmak ve farklı model sürümlerini karşılaştırmak için hangi veri bölümü kullanılır?",
                "options": [
                    "Sadece Test Seti",
                    "Doğrulama (Validation) Seti",
                    "Etiketsiz Ham Arşiv",
                    "Üretim Logları"
                ],
                "correct_index": 1,
                "explanation": "Doğrulama (Validation) seti modelin ayarlarını optimize etmek içindir; Test seti en son tek seferlik tarafsız değerlendirme için saklanır.",
                "difficulty": "Orta"
            },
            {
                "topic_index": 3,
                "question": "Bir model eğitim verisinde %98 doğruluk alırken hiç görmediği test verisinde %59 doğruluk alıyorsa en olası teşhis nedir?",
                "options": [
                    "Eksik öğrenme (Underfitting)",
                    "Aşırı öğrenme (Overfitting)",
                    "Mükemmel genelleme",
                    "Yüksek Recall"
                ],
                "correct_index": 1,
                "explanation": "Eğitim başarısının çok yüksek, test başarısının düşük olması modelin veriyi ezberlediğini yani Overfitting yaşadığını gösterir.",
                "difficulty": "Orta"
            },
            {
                "topic_index": 3,
                "question": "Aşağıdakilerden hangisi aşırı öğrenmeyi (Overfitting) önlemek için kullanılan yöntemlerden biri DEĞİLDİR?",
                "options": [
                    "Düzenlileştirme (Regularization) uygulamak",
                    "Erken durdurma (Early Stopping) kullanmak",
                    "Test verisini de eğitim setine ekleyip ezberletmek",
                    "Daha fazla ve çeşitli eğitim verisi toplamak"
                ],
                "correct_index": 2,
                "explanation": "Test verisini eğitime eklemek overfitting'i çözmez, aksine veri sızıntısı yaratarak hatayı gizler.",
                "difficulty": "Orta"
            },
            {
                "topic_index": 4,
                "question": "Nadir görülen (%0.5 oranında) bir dolandırıcılık işlemini tespit ederken neden tek başına Accuracy (Doğruluk) yeterli değildir?",
                "options": [
                    "Accuracy yalnızca regresyon modellerinde hesaplanabildiği için",
                    "Her işleme 'normal' diyen işe yaramaz bir model bile %99.5 doğruluk alabileceği için",
                    "Accuracy her zaman %50'nin altında çıktığı için",
                    "Accuracy hesaplamak için test verisi gerekmediği için"
                ],
                "correct_index": 1,
                "explanation": "Dengesiz veri setlerinde çoğunluk sınıfını sürekli tahmin eden bir model çok yüksek Accuracy alır ancak asıl hedef olan nadir vakaları hiç yakalayamaz.",
                "difficulty": "İleri"
            },
            {
                "topic_index": 4,
                "question": "'Gerçekte hasta olan kişilerin yüzde kaçını doğru şekilde tespit edebildik?' sorusuna yanıt veren metrik hangisidir?",
                "options": ["Precision (Kesinlik)", "Recall (Duyarlılık)", "Underfitting", "Regularization"],
                "correct_index": 1,
                "explanation": "Recall (Duyarlılık), gerçek pozitif vakaların ne kadarının yakalandığını ölçer; kritik tarama testlerinde hayati önem taşır.",
                "difficulty": "İleri"
            }
        ]
    },
    "hucre_biyolojisi": {
        "id": "hucre_biyolojisi",
        "doc_kind": "lecture_notes",
        "title": "Hücre Biyolojisi: Organeller ve Enerji Üretimi",
        "category": "Biyoloji • Ders Notu",
        "description": "Hücre zarı, mitokondri, ribozom, ATP üretimi ve madde geçiş mekanizmaları.",
        "raw_text": """1. Hücre Nedir ve Neden Canlılığın Temelidir?
Hücre, tüm canlı organizmaların yapısal ve işlevsel en küçük birimidir. Bakteriler gibi prokaryot hücrelerde belirgin bir çekirdek zarı bulunmazken, bitki ve hayvanlardaki ökaryot hücrelerde genetik materyal zarla çevrili çekirdek içinde korunur.

2. Hücre Zarı ve Seçici Geçirgenlik
Hücre zarı çift katlı fosfolipit tabakası ve protein kanallarından oluşur. Her maddeyi içeri almaz; seçici geçirgendir. Maddeler zardan enerji harcanmadan (pasif taşıma: difüzyon, osmoz) çok yoğun ortamdan az yoğun ortama geçebilir. Az yoğun ortamdan çok yoğun ortama taşıma gerektiğinde ise hücre ATP harcayarak aktif taşıma yapar.

3. Protein Sentezi: Çekirdekten Ribozoma
Çekirdekteki DNA, hücrenin ana tarif kitabıdır. Protein üretileceği zaman DNA'daki ilgili tarif mRNA'ya kopyalanır ve sitoplazmadaki ribozomlara gönderilir. Ribozomlar bu şifreyi okuyarak amino asitleri birleştirir ve protein üretir. Endoplazmik retikulum ve Golgi aygıtı ise üretilen proteinleri katlar, paketler ve gidecekleri yere gönderir.

4. Mitokondri ve Hücresel Solunum (ATP)
Hücrenin yaşam faaliyetleri için kullandığı doğrudan enerji birimi ATP'dir. Mitokondri, besinlerden (özellikle glikozdan) oksijen yardımıyla yüksek miktarda ATP üreten enerji santralidir. Glikoliz sitoplazmada başlar, ardından oksijenli solunumun ana aşamaları (Krebs döngüsü ve elektron taşıma sistemi) mitokondride tamamlanır.""",
        "analysis": {
            "overview_simple": (
                "Bu ders notu, vücudumuzdaki trilyonlarca mikroskobik 'fabrika' olan hücrelerin nasıl çalıştığını anlatır. "
                "Hücrenin güvenlik kapısı olan hücre zarından maddelerin nasıl geçtiğini, DNA tariflerine göre proteinlerin "
                "nasıl üretildiğini ve mitokondrinin yakıtı nasıl ATP enerjisine dönüştürdüğünü sıfırdan kavrayacaksın."
            ),
            "big_picture_analogy": (
                "Hücreyi surlarla çevrili kendi kendine yeten bir şehir gibi düşün: Çekirdek 'belediye arşivi', hücre zarı "
                "'gümrük kapısı', ribozomlar 'üretim atölyeleri', Golgi 'kargo merkezi', mitokondri ise şehrin 'elektrik santrali'dir."
            ),
            "study_roadmap": [
                "Prokaryot ve ökaryot hücre arasındaki çekirdek farkını netleştir.",
                "Pasif taşıma ile aktif taşımayı 'yokuş aşağı vs yokuş yukarı' benzetmesiyle ayır.",
                "DNA -> mRNA -> Ribozom -> Golgi protein üretim hattını sırasıyla takip et.",
                "Mitokondrinin neden enerji santrali olduğunu ve ATP kavramını mini testle ölç."
            ],
            "key_takeaways": [
                "Ökaryot hücrelerde zarlı çekirdek ve organeller bulunur; prokaryotlarda bulunmaz.",
                "Pasif taşımada enerji (ATP) harcanmaz; aktif taşımada ATP harcanır.",
                "Ribozom protein üretir, Golgi aygıtı paketleyip dağıtır.",
                "ATP hücrenin doğrudan harcadığı enerji parasıdır ve ana üretim merkezi mitokondridir."
            ],
            "topics": [
                {
                    "title": "Hücre Türleri: Prokaryot ve Ökaryot",
                    "difficulty": "Temel",
                    "simple_summary": (
                        "Canlılar iki temel hücre tipine sahiptir. Prokaryotlar (bakteriler gibi) daha sade yapıdadır ve "
                        "DNA'ları zarla çevrili bir çekirdekte değildir. Ökaryotlar (insan, hayvan, bitki) ise DNA'yı koruyan "
                        "bir çekirdeğe ve görev dağılımı yapan özel organellere sahiptir."
                    ),
                    "analogy": (
                        "Prokaryot hücre tek odalı bir stüdyo daire gibidir; her iş aynı alanda yapılır. "
                        "Ökaryot hücre ise mutfağı, çalışma odası ve deposu ayrı kapılarla bölünmüş büyük bir ev gibidir."
                    ),
                    "examples": [
                        {
                            "level": "Kolay",
                            "title": "Yoğurt Bakterisi vs. İnsan Deri Hücresi",
                            "scenario": "Mikroskop altında bir yoğurt bakterisi ile yanağından alınan bir hücreyi yan yana incelediğini düşün.",
                            "step_by_step": [
                                "Yoğurt bakterisinde (Prokaryot) DNA serbestçe hücrenin ortasında yüzer, zarlı çekirdek görünmez.",
                                "İnsan hücresinde (Ökaryot) ortada belirgin bir çekirdek küresi ve etrafında mitokondri gibi bölmeler görülür."
                            ],
                            "takeaway": "Zarlı çekirdek varsa Ökaryot, yoksa Prokaryot diyerek iki grubu anında ayırabilirsin."
                        },
                        {
                            "level": "Orta",
                            "title": "Antibiyotikler Neden Bakteriyi Öldürürken İnsan Hücresine Zarar Vermez?",
                            "scenario": "Boğaz enfeksiyonunda kullandığın antibiyotik sadece bakterileri hedefler.",
                            "step_by_step": [
                                "Prokaryot bakterilerin ribozom boyutları ve hücre duvarı yapısı ökaryot insan hücrelerinden farklıdır.",
                                "Antibiyotik yalnızca bakteriye özgü bu yapıları hedef aldığı için ökaryot hücrelerin güvenle çalışmaya devam eder."
                            ],
                            "takeaway": "Prokaryot ve ökaryot arasındaki yapısal farklar modern tıpta hedefli tedavilerin temelidir."
                        },
                        {
                            "level": "Zor",
                            "title": "Endosimbiyoz: Mitokondrinin Prokaryot Geçmişi",
                            "scenario": "Ökaryot hücredeki mitokondrinin neden kendi halkasal DNA'sı ve prokaryot benzeri ribozomları vardır?",
                            "step_by_step": [
                                "Bilimsel kanıtlar, milyarlarca yıl önce büyük bir hücrenin enerji üreten küçük bir prokaryotu içine alıp onunla ortak yaşam kurduğunu gösterir.",
                                "Bu yüzden mitokondri çift zarlıdır ve çekirdekten bağımsız olarak kendi kendine bölünebilir."
                            ],
                            "takeaway": "Ökaryot hücrelerin karmaşıklığı, farklı işlevli bölmelerin evrimsel işbirliğiyle ortaya çıkmıştır."
                        }
                    ],
                    "key_concepts": [
                        {"term": "Prokaryot", "simple_definition": "Çekirdek zarı olmayan basit yapılı hücre (örn. bakteri)."},
                        {"term": "Ökaryot", "simple_definition": "Zarla çevrili çekirdeğe ve gelişmiş organellere sahip hücre."}
                    ],
                    "reinforcement_questions": [
                        {
                            "question": "Prokaryot ve ökaryot hücreyi ayıran en belirgin yapısal özellik nedir?",
                            "hint": "Genetik materyalin etrafında ne var veya yok?",
                            "answer": "Ökaryot hücrede DNA zarla çevrili bir çekirdek içindedir; prokaryot hücrede çekirdek zarı yoktur."
                        }
                    ]
                },
                {
                    "title": "Hücre Zarı ve Madde Taşıma Yolları",
                    "difficulty": "Orta",
                    "simple_summary": (
                        "Hücre zarı her şeyi içeri sokmayan akıllı bir filtredir (seçici geçirgen). Maddeler çok olduğu yerden "
                        "az olduğu yere doğal olarak geçerse buna pasif taşıma denir ve enerji gerekmez. Tersi yönde (azdan çoğa) "
                        "zorla geçiş yapılacaksa ATP harcanır; buna aktif taşıma denir."
                    ),
                    "analogy": (
                        "Pasif taşıma bisikletle yokuş aşağı pedal çevirmeden inmek gibidir. Aktif taşıma ise aynı bisikleti "
                        "yokuş yukarı çıkarmak için ter döküp enerji (ATP) harcamaya benzer."
                    ),
                    "examples": [
                        {
                            "level": "Kolay",
                            "title": "Odaya Sıkılan Parfüm (Difüzyon)",
                            "scenario": "Odanın bir köşesine parfüm sıktığında birkaç saniye içinde koku tüm odaya yayılır.",
                            "step_by_step": [
                                "Parfüm molekülleri çok yoğun oldukları köşeden az yoğun bölgelere doğru kendiliğinden hareket eder.",
                                "Bu yayılma için ekstra bir pompa veya enerji (ATP) gerekmez — tıpkı hücredeki pasif taşıma gibi."
                            ],
                            "takeaway": "Çok yoğundan az yoğuna doğal akış (Pasif Taşıma) enerji harcamaz."
                        },
                        {
                            "level": "Orta",
                            "title": "Tuzlu Salatalığın Suyunu Salması (Osmoz) ve Aktif Pompalama",
                            "scenario": "Salatalık dilimlerinin üzerine tuz serptiğinde kısa sürede tabakta su birikir.",
                            "step_by_step": [
                                "Dış ortam tuzlu hale geldiği için su molekülleri seçici geçirgen zardan dışarı çıkar (Osmoz).",
                                "Buna karşın deniz balığının hücresi fazla tuzu zaten tuzlu denize geri atarken ATP harcayarak aktif taşıma yapar."
                            ],
                            "takeaway": "Suyun zardan pasif geçişi osmoz, yoğunluğa karşı yapılan zorunlu geçiş ise aktif taşımadır."
                        },
                        {
                            "level": "Zor",
                            "title": "Sinir Hücrelerinde Sodyum-Potasyum Pompası",
                            "scenario": "Beynindeki bir sinir hücresi saniyede yüzlerce elektrik sinyali gönderebilmek için iyon dengesini korumak zorundadır.",
                            "step_by_step": [
                                "Her sinyal sonrasında hücre içine sodyum dolar; hücre bunu tekrar dışarıdaki yüksek sodyum ortamına itmelidir.",
                                "Sodyum-Potasyum pompası her döngüde 1 ATP harcayarak 3 Na⁺ dışarı, 2 K⁺ içeri taşır.",
                                "Dinlenme halindeki beynin harcadığı enerjinin büyük kısmı sırf bu aktif taşıma pompalarına gider."
                            ],
                            "takeaway": "Aktif taşıma olmazsa sinir iletimi, kas kasılması ve hücre içi denge saniyeler içinde çöker."
                        }
                    ],
                    "key_concepts": [
                        {"term": "Seçici Geçirgenlik", "simple_definition": "Zarın yalnızca belirli moleküllerin geçişine izin vermesi."},
                        {"term": "Pasif Taşıma", "simple_definition": "Çok yoğundan az yoğuna ATP harcanmadan madde geçişi."},
                        {"term": "Aktif Taşıma", "simple_definition": "Az yoğundan çok yoğuna ATP harcayarak madde geçişi."}
                    ],
                    "reinforcement_questions": [
                        {
                            "question": "Bir madde hücre dışındaki az yoğun ortamdan hücre içindeki çok yoğun ortama alınıyorsa ATP harcanır mı?",
                            "hint": "Azdan çoğa gidiş doğal akışın tersidir.",
                            "answer": "Evet, yoğunluk farkına karşı gidildiği için aktif taşıma gerçekleşir ve ATP harcanır."
                        }
                    ]
                },
                {
                    "title": "Protein Üretim Hattı: DNA, Ribozom ve Golgi",
                    "difficulty": "Orta",
                    "simple_summary": (
                        "DNA çekirdekten dışarı çıkmaz; bunun yerine üretilecek proteinin tarifi mRNA'ya kopyalanır. "
                        "Ribozom bu tarifi okuyup amino asitlerden proteini inşa eder. Ardından Endoplazmik Retikulum "
                        "ve Golgi aygıtı proteini düzenler, paketler ve hedef noktaya sevk eder."
                    ),
                    "analogy": (
                        "DNA kütüphaneden çıkarılamayan orijinal yemek kitabıdır; mRNA onun fotokopisidir. "
                        "Ribozom yemeği pişiren aşçı, Golgi ise yemeği paketleyip kuryeye veren servis tezgahıdır."
                    ),
                    "examples": [
                        {
                            "level": "Kolay",
                            "title": "Yemek Tarifi Fotokopisi ile Protein Üretimi",
                            "scenario": "Kütüphaneden dışarı çıkarılamayan dev bir yemek kitabından tek bir çorba tarifini mutfağa götürmen gerekiyor.",
                            "step_by_step": [
                                "Kitap (DNA) kütüphanede (çekirdek) güvende kalır; sadece çorba sayfasının fotokopisi (mRNA) alınır.",
                                "Mutfaktaki aşçı (Ribozom) tarife bakıp malzemeleri (amino asitleri) birleştirir ve yemeği (proteini) yapar."
                            ],
                            "takeaway": "DNA ana arşivdir, mRNA taşıyıcı kopya, ribozom ise üretim makinesidir."
                        },
                        {
                            "level": "Orta",
                            "title": "Pankreasta İnsülin Hormonunun Üretilip Kana Verilmesi",
                            "scenario": "Yemek yediğinde kan şekerin yükselir ve vücudunun acilen insülin proteini üretmesi gerekir.",
                            "step_by_step": [
                                "Çekirdekteki DNA'dan yalnızca insülin tarifi mRNA olarak kopyalanıp dışarı gönderilir.",
                                "Ribozom bu tarife bakarak amino asitleri boncuk gibi dizip insülin proteinini üretir.",
                                "Golgi aygıtı insülini keseciklere paketler ve hücre zarından kana salgılar."
                            ],
                            "takeaway": "Her organel üretim bandında tek bir kritik aşamayı üstlenir: DNA → Ribozom → Golgi."
                        },
                        {
                            "level": "Zor",
                            "title": "Yanlış Katlanan Proteinlerin Kalite Kontrolü (ER ve Golgi)",
                            "scenario": "Ribozomdan çıkan uzun amino asit zinciri hatalı katlanırsa hücrede ne olur?",
                            "step_by_step": [
                                "Endoplazmik Retikulum içindeki şaperon proteinleri hatalı katlanmayı tespit edip düzeltmeye çalışır.",
                                "Düzeltilemeyen proteinler Golgi'ye gönderilmez, hücreye zarar vermemesi için parçalanıp geri dönüştürülür."
                            ],
                            "takeaway": "Protein sentezi sadece amino asit dizmek değil, doğru 3 boyutlu şekle katlayıp kalite kontrolünden geçirmektir."
                        }
                    ],
                    "key_concepts": [
                        {"term": "Ribozom", "simple_definition": "mRNA şifresine göre protein sentezleyen organel."},
                        {"term": "Golgi Aygıtı", "simple_definition": "Proteinleri işleyip paketleyen ve dağıtan organel."}
                    ],
                    "reinforcement_questions": [
                        {
                            "question": "Protein sentezinde DNA doğrudan ribozoma gitmek yerine neden mRNA kullanılır?",
                            "hint": "Orijinal ana kayıt çekirdekte güvenle saklanır.",
                            "answer": "DNA çekirdek içinde korunur; sadece ilgili genin geçici kopyası (mRNA) ribozoma taşınarak bilgi güvenliği ve hız sağlanır."
                        }
                    ]
                },
                {
                    "title": "Mitokondri ve Enerji Üretimi (ATP)",
                    "difficulty": "Orta",
                    "simple_summary": (
                        "Yediğimiz besinler hücre içinde doğrudan kullanılamaz; önce ATP adı verilen evrensel enerji "
                        "paketlerine çevrilmelidir. Glikoliz sitoplazmada başlar, ardından mitokondri oksijeni kullanarak "
                        "çok yüksek miktarda ATP üretir."
                    ),
                    "analogy": (
                        "Glikoz ham petrol gibidir; doğrudan telefonunu şarj edemezsin. Mitokondri bu ham yakıtı "
                        "hücrenin her makinesinde çalışan standart pillere (ATP) dönüştüren santraldir."
                    ),
                    "examples": [
                        {
                            "level": "Kolay",
                            "title": "Koşarken Kalp ve Bacak Kaslarının Enerji İhtiyacı",
                            "scenario": "100 metre hızlı koştuğunda neden nefes nefes kalırsın?",
                            "step_by_step": [
                                "Bacak kasların kasılabilmek için saniyede milyonlarca ATP tüketir.",
                                "Mitokondriler kandaki glikozu oksijenle yakıp hızlıca yeni ATP üretir; bu yüzden daha hızlı nefes alıp oksijen çekersin."
                            ],
                            "takeaway": "Oksijenli solunumun amacı doğrudan ATP üretmektir; çok çalışan kas hücrelerinde bu yüzden binlerce mitokondri bulunur."
                        },
                        {
                            "level": "Orta",
                            "title": "Glikoliz ve Mitokondri Verim Farkı",
                            "scenario": "Aynı 1 molekül glikoz oksijensiz parçalanırsa mı yoksa mitokondride oksijenli yakılırsa mı daha çok enerji verir?",
                            "step_by_step": [
                                "Sitoplazmadaki glikoliz tek başına yalnızca net 2 ATP üretir.",
                                "Ürünler mitokondriye girip Krebs döngüsü ve Elektron Taşıma Sisteminden geçtiğinde toplam ~30-32 ATP elde edilir."
                            ],
                            "takeaway": "Mitokondri, aynı besinden yaklaşık 15 kat daha fazla enerji çıkarma verimliliği sağlar."
                        },
                        {
                            "level": "Zor",
                            "title": "Yoğun Sprintte Oksijen Yetmediğinde Laktik Asit Birikimi",
                            "scenario": "Çok ağır bir egzersizde kasların neden yanmaya başlar?",
                            "step_by_step": [
                                "Mitokondrilere giden oksijen talebe yetişemediğinde kas hücreleri hızlı ama düşük verimli glikolize yüklenir.",
                                "Bu sırada geçici çözüm olarak laktik asit fermantasyonu devreye girer ve kaslarda yorgunluk hissi artar.",
                                "Dinlenip oksijen alımı normale döndüğünde karaciğer ve mitokondriler dengeyi yeniden kurar."
                            ],
                            "takeaway": "Hücre acil enerji ihtiyacında düşük verimli hızlı yolu kullanır, uzun soluklu işlerde mitokondriye dayanır."
                        }
                    ],
                    "key_concepts": [
                        {"term": "ATP", "simple_definition": "Hücrenin tüm işlerde harcadığı doğrudan enerji molekülü."},
                        {"term": "Mitokondri", "simple_definition": "Oksijenli solunumla yoğun ATP üreten organel."}
                    ],
                    "reinforcement_questions": [
                        {
                            "question": "Kas hücrelerinde neden diğer birçok hücreye göre daha fazla mitokondri bulunur?",
                            "hint": "Kaslar sürekli hareket için neye çok ihtiyaç duyar?",
                            "answer": "Kasların kasılması yüksek miktarda ATP enerjisi gerektirir; bu yüzden enerji üreten mitokondri sayısı fazladır."
                        }
                    ]
                }
            ]
        },
        "quiz_bank": [
            {
                "topic_index": 0,
                "question": "Prokaryot bir hücreyi ökaryot bir hücreden ayıran temel fark nedir?",
                "options": [
                    "Prokaryotlarda DNA bulunmaması",
                    "Prokaryotlarda zarla çevrili çekirdek bulunmaması",
                    "Ökaryotların enerji kullanmaması",
                    "Prokaryotların sadece bitkilerde bulunması"
                ],
                "correct_index": 1,
                "explanation": "Prokaryot hücrelerde DNA bulunur ancak zarla çevrili bir çekirdek içinde değildir.",
                "difficulty": "Temel"
            },
            {
                "topic_index": 1,
                "question": "Hücre zarından az yoğun ortamdan çok yoğun ortama enerji (ATP) harcanarak yapılan geçişe ne ad verilir?",
                "options": ["Difüzyon", "Osmoz", "Aktif taşıma", "Pasif süzülme"],
                "correct_index": 2,
                "explanation": "Yoğunluk farkına karşı (azdan çoğa) yapılan madde geçişi enerji gerektirir ve aktif taşıma olarak adlandırılır.",
                "difficulty": "Orta"
            },
            {
                "topic_index": 2,
                "question": "mRNA'daki genetik şifreyi okuyarak amino asitlerden protein üreten organel hangisidir?",
                "options": ["Mitokondri", "Ribozom", "Hücre zarı", "Koful"],
                "correct_index": 1,
                "explanation": "Ribozom, mRNA üzerindeki şifreyi okuyarak protein sentezini gerçekleştiren organeldir.",
                "difficulty": "Temel"
            },
            {
                "topic_index": 2,
                "question": "Üretilen proteinlerin paketlenip hücre içi veya dışına gönderilmesinden sorumlu organel hangisidir?",
                "options": ["Golgi aygıtı", "Çekirdekçik", "Kloroplast", "Hücre duvarı"],
                "correct_index": 0,
                "explanation": "Golgi aygıtı proteinleri düzenler, paketler ve hedef bölgelere sevk eder.",
                "difficulty": "Orta"
            },
            {
                "topic_index": 3,
                "question": "Oksijenli solunumla hücrenin ana enerji birimi olan ATP'yi yüksek miktarda üreten organel hangisidir?",
                "options": ["Ribozom", "Golgi aygıtı", "Mitokondri", "Lizozom"],
                "correct_index": 2,
                "explanation": "Mitokondri, Krebs döngüsü ve elektron taşıma sistemi ile hücrenin temel ATP üretim merkezidir.",
                "difficulty": "Temel"
            },
            {
                "topic_index": 3,
                "question": "Hücresel solunumun ilk aşaması olan glikoliz nerede gerçekleşir?",
                "options": ["Sitoplazmada", "Çekirdek zarında", "Golgi aygıtında", "Hücre dışında"],
                "correct_index": 0,
                "explanation": "Glikoliz sitoplazmada başlar; ardından oksijenli solunumun ileri aşamaları mitokondride devam eder.",
                "difficulty": "Orta"
            }
        ]
    },
    "uyku_ve_hafiza_makale": {
        "id": "uyku_ve_hafiza_makale",
        "doc_kind": "article",
        "title": "Uyku Neden Öğrenmenin Gizli Parçasıdır? (Uzun Makale Özeti)",
        "category": "Nörobilim • Makale (Sadece Özet)",
        "description": "Derin uyku, REM evresi ve uykusuzluğun hafıza konsolidasyonu üzerindeki etkilerini anlatan makale.",
        "raw_text": """Giriş: Uykuyu Zaman Kaybı Sanmak
Modern çalışma kültüründe gece geç saatlere kadar uyanık kalıp ders çalışmak ya da proje yetiştirmek sıklıkla disiplin göstergesi olarak görülür. Oysa son yirmi yılda yapılan nörobilim araştırmaları, beynin yeni bilgileri kalıcı hafızaya taşıma işinin büyük bölümünü uyanıkken değil, uyku sırasında gerçekleştirdiğini kanıtlamıştır.

Hafıza Konsolidasyonu ve Derin Uyku
Gün içinde öğrendiğimiz yeni bilgiler önce beynin geçici belleği gibi çalışan hipokampuste tutulur. Derin NREM uykusu sırasında beyin bu kayıtları tekrar oynatarak uzun süreli depolama alanı olan neokortekse aktarır. Bu sürece hafıza konsolidasyonu denir. Yetersiz derin uyku alan bireylerde ertesi gün hatırlama oranının yüzde 30 ile 40 arasında düştüğü gözlemlenmiştir.

REM Uykusu ve Yaratıcı Bağlantılar
Gecenin ilerleyen saatlerinde yoğunlaşan REM (hızlı göz hareketi) uykusu ise farklı bir rol üstlenir: Yeni öğrenilen bilgileri eski deneyimlerle harmanlar, problem çözme ve yaratıcı düşünme becerilerini güçlendirir. Sabah uyandığımızda akşam çözemediğimiz bir sorunun çözümünün aniden aklımıza gelmesi bu mekanizmayla doğrudan ilişkilidir.

Gece Boyu Sabahlamak Neden Ters Teper?
Sınav öncesi hiç uyumadan sabahlamanın maliyeti yalnızca yorgunluk değildir. Uykusuz bir beyinde hipokampusun yeni bilgi kaydetme kapasitesi belirgin biçimde azalır; dikkat dağınıklığı ve basit mantık hataları artar. Düzenli 7-9 saat uyku, aynı çalışma süresiyle çok daha kalıcı öğrenme sağlar.

Sonuç
Uyku, öğrenme sürecinin dışında kalan pasif bir bekleme hali değil; öğrenilenleri kalıcılaştıran, gereksiz gürültüyü temizleyen ve zihni ertesi güne hazırlayan aktif bir biyolojik bakım dönemidir.""",
        "article_summary": {
            "tldr": (
                "Bu makale, uykunun zaman kaybı değil öğrenmenin ayrılmaz bir aşaması olduğunu anlatıyor. "
                "Gün içinde öğrendiğimiz bilgiler derin uyku sırasında geçici bellekten kalıcı hafızaya aktarılır, "
                "REM uykusunda ise eski bilgilerle birleştirilerek yaratıcı problem çözme güçlenir. "
                "Sınav öncesi sabahlamak kısa vadede fazla çalışılmış hissi verse de kalıcı öğrenmeyi ciddi biçimde zayıflatır."
            ),
            "key_points": [
                "Gün içinde öğrenilen bilgiler önce hipokampuste (geçici bellek) tutulur, derin NREM uykusunda kalıcı hafızaya taşınır.",
                "Yetersiz uyku, yeni öğrenilen bilgilerin ertesi gün hatırlanma oranını %30–%40 oranında düşürür.",
                "REM uykusu yeni bilgileri eski deneyimlerle harmanlayarak yaratıcı problem çözmeyi destekler.",
                "Gece boyu sabahlamak yeni bilgi kaydetme kapasitesini azaltır ve basit hata olasılığını artırır.",
                "Düzenli 7–9 saat uyku, daha az stresle daha yüksek kalıcı öğrenme sağlar."
            ],
            "methods_used": [
                {
                    "name": "Nörobilim Araştırma Derlemesi (Son 20 Yıl)",
                    "description": "Hafıza konsolidasyonu üzerine yapılmış nörobilim bulgularının incelenmesi.",
                    "result": "Bilgilerin kalıcı hafızaya aktarımının büyük bölümünün uyku sırasında gerçekleştiği gösterildi.",
                    "source_ref": "Giriş"
                },
                {
                    "name": "Yetersiz Derin NREM Uykusu vs. Düzenli Uyku (7–9 saat) Karşılaştırması",
                    "description": "Uyku süresinin ertesi günkü hatırlama oranı ve yeni bilgi kayıt kapasitesi üzerindeki etkisi.",
                    "result": "Yetersiz derin uyku hatırlama oranını %30–%40 düşürdü.",
                    "source_ref": "Hafıza Konsolidasyonu ve Derin Uyku"
                },
                {
                    "name": "REM Uykusu Evresi İncelemesi",
                    "description": "Yeni öğrenilen bilgilerin eski deneyimlerle harmanlanmasının problem çözmeye etkisi.",
                    "result": "Yaratıcı düşünme ve problem çözme becerilerinde güçlenme gözlendi.",
                    "source_ref": "REM Uykusu ve Yaratıcı Bağlantılar"
                }
            ],
            "best_method": {
                "name": "Düzenli 7–9 Saat Uyku (Derin NREM + REM Dengesi)",
                "reason": "Gece boyu sabahlamak yeni kayıt kapasitesini ve dikkati düşürürken, yeterli derin uyku bilgileri neokortekse taşır ve REM evresi problem çözmeyi güçlendirir.",
                "metric_or_evidence": "Yetersiz derin uyku hatırlamayı %30–%40 düşürdüğü için düzenli 7–9 saat uyku aynı çalışma süresiyle daha kalıcı öğrenme sağlar.",
                "source_ref": "Gece Boyu Sabahlamak Neden Ters Teper?"
            },
            "sections": [
                {
                    "heading": "Uykuyu Zaman Kaybı Görme Yanılgısı",
                    "summary": "Geç saatlere kadar çalışmak sıkça verimlilik sanılsa da nörobilim verileri, öğrenilen bilgilerin kalıcı hale gelmesinin esas olarak uyku sırasında gerçekleştiğini gösteriyor."
                },
                {
                    "heading": "Derin Uyku ve Hafızaya Kayıt Süreci",
                    "summary": "Derin NREM evresinde beyin günün kayıtlarını hipokampusten uzun süreli depolama merkezi olan neokortekse aktarır; bu aktarım eksik kaldığında bilgiler hızla silinir."
                },
                {
                    "heading": "REM Uykusunun Yaratıcılığa Katkısı",
                    "summary": "Gecenin son bölümünde artan REM uykusu, yeni bilgileri mevcut bilgi birikimiyle eşleştirerek karmaşık problemlere yeni bakış açıları kazandırır."
                },
                {
                    "heading": "Sabahlamanın Görünmeyen Bedeli",
                    "summary": "Uykusuz kalan beyin hem yeni verileri kaydetmekte zorlanır hem de dikkat ve muhakeme hataları yapar; bu nedenle uykudan kısarak çalışmak ters teper."
                }
            ],
            "glossary": [
                {"term": "Hipokampus", "definition": "Yeni bilgilerin ilk kaydedildiği, beynin geçici bellek merkezi."},
                {"term": "Hafıza Konsolidasyonu", "definition": "Geçici bilgilerin uyku sırasında uzun süreli kalıcı hafızaya sağlamca aktarılması süreci."},
                {"term": "REM Uykusu", "definition": "Rüyaların yoğun görüldüğü, bilgilerin birbiriyle ilişkilendirildiği uyku evresi."}
            ],
            "conclusion": "Kalıcı öğrenme ve yüksek zihinsel performans için uyku, çalışmanın rakibi değil tamamlayıcısıdır; düzenli uyku aynı emekten çok daha fazla verim almayı sağlar."
        }
    }
}


def list_sample_summaries() -> List[Dict[str, str]]:
    return [
        {
            "id": s["id"],
            "doc_kind": s.get("doc_kind", "lecture_notes"),
            "title": s["title"],
            "category": s["category"],
            "description": s["description"],
        }
        for s in SAMPLE_DOCUMENTS.values()
    ]
