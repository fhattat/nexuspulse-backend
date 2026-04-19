# NexusPulse AI - Backend Test Rehberi

## Adım 1: Ortam Kurulumu

```bash
# Proje dizinine gir
cd nexuspulse-backend

# Sanal ortam oluştur
python -m venv venv

# Aktif et
source venv/bin/activate        # Linux / Mac
# venv\Scripts\activate         # Windows

# Bağımlılıkları kur
pip install -r requirements.txt
```

## Adım 2: Groq API Key Al (Ücretsiz)

1. https://console.groq.com adresine git
2. Google veya GitHub hesabınla giriş yap
3. Sol menüden **API Keys** → **Create API Key**
4. Key'i kopyala

```bash
# .env dosyasını oluştur
cp .env.example .env

# .env dosyasını aç ve GROQ_API_KEY satırını güncelle:
# GROQ_API_KEY=gsk_xxxxxxxxxxxxxxxxxxxx
```

## Adım 3: Sunucuyu Başlat

```bash
uvicorn main:app --reload --port 8000
```

Başarılı olursa şunu görürsün:

```
============================================================
  NexusPulse AI - Starting up...
  Environment: development
  Groq Model:  llama-3.3-70b-versatile
============================================================
INFO:     Uvicorn running on http://127.0.0.1:8000
```

## Adım 4: Swagger UI ile Test (En Kolay Yol)

Tarayıcıda aç: **http://localhost:8000/docs**

Swagger UI otomatik olarak tüm endpoint'leri listeler.
Her endpoint'in yanındaki **"Try it out"** butonuna tıklayarak test edebilirsin.

### Test Sırası:

**4.1 — Health Check**
```
GET /api/health → Try it out → Execute
```
Beklenen yanıt: `{"status": "ok", "version": "1.0.0", "environment": "development"}`

**4.2 — CSV Yükleme**
```
POST /api/upload → Try it out → Choose File → nexus_pulse_dataset_en.csv → Execute
```
Beklenen yanıt:
```json
{
  "session_id": "a1b2c3d4e5f6",
  "file_info": {
    "filename": "nexus_pulse_dataset_en.csv",
    "file_type": "csv",
    "size_bytes": 95234,
    "columns": ["Transaction_ID", "Date", "Product_Category", ...],
    "row_count": 1000
  },
  "message": "File 'nexus_pulse_dataset_en.csv' uploaded successfully. Parsed 1000 rows."
}
```
⚠️ **session_id'yi not al — sorgu testlerinde lazım olacak!**

**4.3 — Sorgu Gönderme**
```
POST /api/query → Try it out
```
Body'ye şunu yaz:
```json
{
  "query": "En çok iade edilen ürün kategorisi hangisi?",
  "session_id": "BURAYA_SESSION_ID_YAZ"
}
```

## Adım 5: cURL ile Terminal'den Test

Swagger kullanmak istemiyorsan terminal'den de test edebilirsin:

```bash
# Health check
curl http://localhost:8000/api/health

# CSV yükle
curl -X POST http://localhost:8000/api/upload \
  -F "file=@nexus_pulse_dataset_en.csv"

# Sorgu gönder (session_id'yi değiştir!)
curl -X POST http://localhost:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{"query": "Toplam gelir nedir?", "session_id": "BURAYA_SESSION_ID"}'
```

## Adım 6: Python Script ile Otomatik Test

Aşağıdaki test scriptini çalıştırarak tüm endpoint'leri sırayla test edebilirsin:

```bash
python test_backend.py
```

## Test Edilecek Sorgu Örnekleri

Aşağıdaki sorguları sırayla dene ve sonuçları kontrol et:

| # | Sorgu | Beklenen query_type | Grafik var mı? |
|---|-------|---------------------|----------------|
| 1 | "Yönetici özeti oluştur" | summary | Evet (3 grafik) |
| 2 | "En çok iade edilen ürün hangisi?" | specific_query | Evet (2 grafik) |
| 3 | "Stok seviyesi 10'un altındaki ürünler" | specific_query | Evet (1 grafik) |
| 4 | "Bölge bazında gelir dağılımı" | specific_query | Evet (1 grafik) |
| 5 | "Gelecek ay satış tahmini" | forecast | Evet (1 grafik) |
| 6 | "İade politikamız ne diyor?" | rag_query | Hayır (placeholder) |
| 7 | "Ortalama sipariş değeri nedir?" | specific_query | Hayır |

## Olası Hatalar ve Çözümleri

| Hata | Neden | Çözüm |
|------|-------|-------|
| `ModuleNotFoundError` | Paket eksik | `pip install -r requirements.txt` |
| `GROQ_API_KEY not set` | .env eksik | `.env` dosyasını oluştur, key'i ekle |
| `Session not found` | Yanlış session_id | Önce `/api/upload` ile dosya yükle |
| `Rate limit exceeded` | Groq API limiti | Birkaç saniye bekle, tekrar dene |
| `Port already in use` | 8000 portu meşgul | `--port 8001` kullan |
