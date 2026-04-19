# NexusPulse AI - Deploy Rehberi

## Genel Bakış

| Bileşen | Platform | URL Formatı |
|---|---|---|
| Backend (FastAPI) | Render | `nexuspulse-backend.onrender.com` |
| Frontend (React) | Vercel | `nexuspulse-ai.vercel.app` |

---

## Adım 1: GitHub Repo Oluştur

```bash
# Ana proje klasöründe
cd nexus-pulse-ai

# Git başlat
git init

# İki ayrı repo veya monorepo kullanabilirsin
# Önerilen: iki ayrı repo

# Backend repo
cd nexuspulse-backend
git init
git add .
git commit -m "NexusPulse AI Backend - initial commit"
# GitHub'da "nexuspulse-backend" repo oluştur, sonra:
git remote add origin https://github.com/fhattat/nexuspulse-backend.git
git push -u origin main

# Frontend repo
cd ../nexuspulse-frontend
git init
git add .
git commit -m "NexusPulse AI Frontend - initial commit"
# GitHub'da "nexuspulse-frontend" repo oluştur, sonra:
git remote add origin https://github.com/fhattat/nexuspulse-frontend.git
git push -u origin main
```

---

## Adım 2: Backend Deploy (Render)

1. https://render.com adresine git, GitHub ile giriş yap
2. **New** → **Web Service** tıkla
3. GitHub repo'nu bağla: `nexuspulse-backend`
4. Ayarlar:

| Ayar | Değer |
|---|---|
| Name | nexuspulse-backend |
| Region | Oregon (US West) |
| Branch | main |
| Runtime | Python |
| Build Command | `pip install -r requirements.txt` |
| Start Command | `uvicorn main:app --host 0.0.0.0 --port $PORT` |
| Plan | Free |

5. **Environment Variables** ekle:

| Key | Value |
|---|---|
| `GROQ_API_KEY` | `gsk_xxxxxxxx` (kendi key'in) |
| `GROQ_MODEL_NAME` | `llama-3.3-70b-versatile` |
| `APP_ENV` | `production` |
| `CORS_ORIGINS` | `https://nexuspulse-ai.vercel.app` |
| `PYTHON_VERSION` | `3.11.9` |

6. **Create Web Service** tıkla
7. Deploy tamamlanınca URL'yi not al: `https://nexuspulse-backend.onrender.com`
8. Test: `https://nexuspulse-backend.onrender.com/api/health`

### Önemli Notlar (Render Free Tier):
- Sunucu 15 dakika inaktivitede uyur, ilk istek 30-50 saniye sürebilir
- Disk kalıcı değil — her deploy'da ChromaDB sıfırlanır
- PDF'leri `data/` klasörüne koyup repo'ya dahil et (startup'ta auto-ingest)

---

## Adım 3: Frontend Deploy (Vercel)

1. https://vercel.com adresine git, GitHub ile giriş yap
2. **Add New** → **Project** tıkla
3. GitHub repo'nu bağla: `nexuspulse-frontend`
4. Ayarlar:

| Ayar | Değer |
|---|---|
| Framework Preset | Vite |
| Build Command | `npm run build` |
| Output Directory | `dist` |
| Node.js Version | 18.x |

5. **Environment Variables** ekle:

| Key | Value |
|---|---|
| `VITE_API_URL` | (boş bırak — vercel.json rewrites kullanacak) |

6. **Deploy** tıkla
7. Deploy tamamlanınca URL: `https://nexuspulse-ai.vercel.app`

### vercel.json API Proxy:
`vercel.json` dosyasında `/api/*` istekleri otomatik olarak Render backend'e yönlendiriliyor.
Eğer Render URL'in farklıysa, `vercel.json`'daki `destination` alanını güncelle.

---

## Adım 4: Deploy Sonrası Test

```bash
# Backend health check
curl https://nexuspulse-backend.onrender.com/api/health

# Swagger UI
# Tarayıcıda aç: https://nexuspulse-backend.onrender.com/docs

# Frontend
# Tarayıcıda aç: https://nexuspulse-ai.vercel.app
```

---

## Adım 5: PDF Dosyalarını Dahil Et

Render free tier'da disk kalıcı olmadığından, PDF'leri repo'ya dahil et:

```bash
cd nexuspulse-backend
mkdir -p data
cp return_cancellation_policy.pdf data/
cp regional_sales_strategy.pdf data/
cp product_inventory_guide.pdf data/
git add data/
git commit -m "Add default PDF documents for RAG"
git push
```

Sunucu her başladığında `main.py` startup event'inde bu PDF'ler otomatik ingest edilir.

---

## Sorun Giderme

| Sorun | Çözüm |
|---|---|
| Render build hatası | `requirements.txt`'teki versiyonları kontrol et |
| CORS hatası | Render env'de `CORS_ORIGINS`'e frontend URL'ini ekle |
| API timeout | Render free tier uyku modundan uyanıyor, 30-50sn bekle |
| Frontend API 404 | `vercel.json`'daki destination URL'ini kontrol et |
| RAG çalışmıyor | PDF'lerin `data/` klasöründe olduğundan emin ol |
| ChromaDB hata | Render restart sonrası normal — auto-ingest çalışır |
