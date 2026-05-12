# 🚗 Autonomous Driving RL — MetaDrive PPO Eğitimi

Imitation Learning ile öğretilmiş bir sürüş politikasını, Reinforcement Learning (PPO) ile geliştirmek için tasarlanmış modüler bir eğitim pipeline'ı.

## 📁 Dosya Yapısı

```
Autonomous_Driving_RL/
├── train_rl.py              # Ana giriş noktası — tek komutla eğitimi başlatır
├── rl/
│   ├── rewards.py           # Modüler ceza/ödül sistemi (RewardConfig)
│   ├── env_wrapper.py       # MetaDrive ortam sarmalayıcı (depth + lane mask)
│   ├── policy.py            # Actor-Critic ağ mimarisi
│   └── ppo.py               # PPO algoritması (rollout buffer + GAE)
├── main.py                  # Manuel sürüş test arayüzü
├── checkpoints/             # Eğitim sırasında otomatik oluşturulur
│   ├── policy_latest.pth    # Her güncelleme sonrası kaydedilen model
│   └── policy_best.pth      # En iyi ortalama ödülü alan model
└── Depth_Anything_V2/       # Derinlik tahmin modeli (RL eğitiminde de kullanılır)
```

---

## 🚀 Hızlı Başlangıç

### Temel Eğitim (render yok, en hızlı)

```bash
python train_rl.py
```

### Görselleştirme ile Eğitim (ne olduğunu izlemek için)

```bash
python train_rl.py --render
```

### IL Pretrained Model ile Başlatma

Daha önce Imitation Learning ile eğitilmiş bir modelden devam etmek için:

```bash
python train_rl.py --pretrained models/policy_model_best.pth
```

# Özelleştirilmiş
```bash
python train_rl.py --timesteps 500000 --lr 1e-4 --rollout 4096
```

### Tüm Parametreler

```bash
python train_rl.py \
    --timesteps 500000 \     # Toplam eğitim adımı (varsayılan: 200,000)
    --lr 3e-4 \              # Öğrenme oranı (varsayılan: 3e-4)
    --rollout 4096 \         # Rollout adım sayısı (varsayılan: 2048)
    --batch 64 \             # Mini-batch boyutu (varsayılan: 64)
    --epochs 10 \            # PPO epoch/güncelleme (varsayılan: 10)
    --scenarios 50 \         # Harita çeşitliliği (varsayılan: 50)
    --render \               # MetaDrive 3D penceresi açılır
    --save_dir checkpoints   # Model kayıt klasörü
```

---

## ⚖️ Ceza / Ödül Sistemi

Mevcut aktif cezalar:

| Ceza | Kaynak | Ağırlık | Açıklama |
|---|---|---|---|
| Şeritten çıkma | `info["out_of_road"]` | **-5.0** | En kritik güvenlik ihlali |
| Araç çarpması | `info["crash_vehicle"]` | **-5.0** | Güvenlik |
| Obje çarpması | `info["crash_object"]` | **-2.0** | Daha az kritik |
| Hedefe ulaşma | `info["arrive_dest"]` | **+10.0** | Sparse ama güçlü motivasyon |
| Yolda ilerleme | `info["route_completion"]` delta | **+1.0 × Δ** | İlerleme motivasyonu |
| Sert direksiyon | `abs(action[0])` | **-0.1 × \|s\|** | Zikzak çizmeyi önler |
| Aşırı hız | `speed > 40 km/h` | **-0.5 × fazla** | Virajlarda savrulmayı önler |

### Yeni Ceza Eklemek

`rl/rewards.py` dosyasını aç ve iki adım uygula:

**Adım 1:** `RewardConfig` sınıfına parametreyi ekle:

```python
@dataclass
class RewardConfig:
    # ... mevcut parametreler ...

    # ── YENİ: Geri geri gitme cezası ──
    reverse_penalty: float = -1.0
```

**Adım 2:** `compute_reward()` fonksiyonunun sonundaki işaretli yere hesaplamayı ekle:

```python
    # ──────────────────────────────────────────────
    #  YENİ CEZA EKLEMEK İÇİN BURAYA YAZ ↓
    # ──────────────────────────────────────────────

    # ── Geri geri gitme cezası ──
    if info.get("velocity", [0, 0])[0] < -0.1:
        reward += cfg.reverse_penalty
        details["reverse"] = cfg.reverse_penalty
```

Bu kadar. Başka hiçbir dosyaya dokunmana gerek yok.

---

## 🧠 Mimari Notları

### Observation (Gözlem)

Model iki kanallı bir görüntü alır: `(2, 84, 84)`

| Kanal | İçerik | Kaynak |
|---|---|---|
| 0 | Derinlik haritası | **DepthAnythingV2** (vits) ile RGB'den üretilir (84×84) |
| 1 | Şerit maskesi | RGB kameradan eşikleme ile çıkarılır (84×84) |

### Actor-Critic Mimarisi

```
Depth (1,84,84) ──→ [depth_conv CNN] ──┐
                                        ├──→ [shared_fc] ──→ Actor (steering, throttle mean)
Lane  (1,84,84) ──→ [lane_conv CNN]  ──┘         │              + öğrenilebilir log_std
                                                  └──→ Critic (state value)
```

CNN omurgası, `train_test_policy.py`'deki `DrivingPolicyNet` ile **aynı mimari**. Bu sayede IL ile eğitilmiş ağırlıklar `--pretrained` flag'i ile doğrudan yüklenebilir.

### PPO Algoritması

- **GAE** (Generalized Advantage Estimation) ile avantaj hesaplama
- **Clipped Surrogate** objective ile güvenli güncelleme
- **Entropy bonus** ile keşfi teşvik
- **Gradient clipping** ile kararlı eğitim

---

## ⚠️ Önemli Notlar

### MetaDrive Sinyalleri vs Model Algısı

MetaDrive'dan gelen sinyaller (`out_of_road`, `crash_vehicle` vb.) modele **girdi olarak verilmez**. Sadece ödül hesaplamasında kullanılır. Model bu durumlardan kaçınmayı kendi gözlemleri (depth + lane mask) üzerinden öğrenir.

| "Oldu mu?" | MetaDrive söyler → reward'a koy |
|---|---|
| **"Olacak mı?"** | **Model kendi algısından öğrenir** |

### Derinlik Modeli (DepthAnythingV2)

RL eğitimi sırasında depth, `main.py`'deki ile aynı model olan **DepthAnythingV2 (vits)** kullanılarak üretilir. Bu sayede eğitim ve inference pipeline'ı tamamen tutarlıdır. Model `Depth_Anything_V2/depth_anything_v2_vits.pth` ağırlık dosyasını kullanır.

> ⚠️ Her adımda DPT inference çalıştığı için eğitim, MetaDrive'ın yerleşik depth kamerasına göre daha yavaştır. GPU kullanımı eğitim hızını önemli ölçüde artırır.

### Reward Hacking Riski

`route_progress` ödülü olmadan model "hiç hareket etmeme = ceza almama" stratejisini keşfedebilir. Bu yüzden ilerleme ödülü kritik.

### Pretrained Model Yüklerken

IL modeli sadece actor katmanlarını (depth_conv, lane_conv, shared_fc, steer_head, accel_head) içerir. Critic head ve log_std parametreleri sıfırdan başlar. Bu normaldir.

### Eğitim Süresi Tahmini

| Timesteps | GPU ile ~tahmini süre | Açıklama |
|---|---|---|
| 50K | ~15-30 dk | İlk test — sistemin çalıştığını doğrula |
| 200K | ~1-2 saat | Temel davranışlar oturmaya başlar |
| 500K+ | 3-6 saat | Daha kararlı politika |

> Not: DepthAnythingV2 her adımda çalıştığı için süreler GPU'ya göre değişir. CUDA ile çok daha hızlıdır.

---

## 📊 Konsol Çıktısını Okuma

Eğitim sırasında şöyle loglar göreceksin:

```
  EP   42 | R:  +3.25 | Len:  187 | Route: 34.2% | Spd: 28.3 | route_progress: +3.42 | harsh_steering: -0.17
  EP   43 | R:  -4.12 | Len:   23 | Route:  5.1% | Spd: 45.2 | out_of_road: -5.00 | overspeed: -0.13

📊 Update  12 | Step   24,576/200,000 | FPS: 1250 | Avg R(20): +1.34 | Avg Len: 145 | P_loss: 0.0234 | V_loss: 0.1456 | Entropy: 1.2345
```

- **R:** Episode toplam ödülü (artması iyi)
- **Len:** Episode uzunluğu (artması iyi — daha uzun hayatta kalıyor)
- **Route:** Rota tamamlanma yüzdesi (artması iyi)
- **Avg R(20):** Son 20 episode ortalaması (ana metrik)
- **P_loss:** Policy loss (düşmesi iyi)
- **Entropy:** Keşif miktarı (çok düşerse model deneme yapmayı bırakmış demektir)
