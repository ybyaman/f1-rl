# F1 Reinforcement Learning — Lap Time Optimization

Formula 1 araçlarının yanal tutuş (*grip*), aerodinamik *downforce* ve önden kayma (*understeer*) fiziğine sahip özel bir 2D pist ortamında (**Gymnasium**), **Pekiştirmeli Öğrenme (PPO)** ile en hızlı sıralama turunu keşfettiği simülasyon ve canlı **Web Pit-Wall Telemetri** projesi.

## Model Evrimi ve Tur Süreleri

Tüm modeller **birebir aynı araç fiziği ve aynı `1081.6 m` pist** üzerinde eğitilmiştir:

| Aşama / Model | Dosya | Gözlem Uzayı | Özellik / RL Tekniği | Tur Süresi |
| :--- | :--- | :---: | :--- | :---: |
| *Teorik Merkez Çizgisi* | — | — | Pist ortasından kusursuz fizik limiti | `29.86 sn` |
| **1. Stable-Baselines3 PPO** | `agents/sb3_ppo.py` | `16D` | Referans hazır PPO doğrulaması | `29.97 sn` |
| **2. Sıfırdan PyTorch PPO v1** | `agents/ppo_scratch.py` | `16D` | Saf PyTorch Actor-Critic + GAE + Orthogonal Init | `28.30 sn` |
| **3. Time-Attack PPO v2** | `agents/ppo_time_attack.py` | `20D` | `+4 Lookahead` viraj sensörü + Ağırlık Transferi (*Warm-Start*) | `27.81 sn` |
| **4. Q3 Qualifying PPO v3** | `agents/ppo_qualifying.py` | `24D` | Bordür mesafesi + Karesel Apex ödülü + 2 Fazlı `std` soğutma | `26.70 sn` |
| **5. Flying-Lap PRO** | `agents/ppo_flying_lap.py` | `24D` | *Critic Warmup* + Hareketli Tur (`~194 km/s` çizgi geçişi, `260+ km/s` düzlük) | **`~23.9 sn`** |

## Proje Yapısı

```text
├── env/
│   ├── car_physics.py      # Yanal tutuş, downforce, karbon fren ve understeer F1 fiziği
│   ├── track.py            # Catmull-Rom spline pist geometrisi ve vektörel 11-ışın Lidar
│   └── f1_env.py           # Gymnasium uyumlu RL ortamı (16D / 20D / 24D ve kesintisiz çoklu tur)
├── agents/
│   ├── sb3_ppo.py          # Stable-Baselines3 PPO eğitimi
│   ├── ppo_scratch.py      # PyTorch ile sıfırdan PPO (ActorCritic + GAE + Clipped Surrogate Loss)
│   ├── ppo_time_attack.py  # Sensör genişletme (16D -> 20D Warm-Start) ve LR Annealing
│   ├── ppo_qualifying.py   # 2 aşamalı Q3 sıralama eğitimi
│   └── ppo_flying_lap.py   # Critic Warmup ile hareketli tur (Flying Lap) uzmanlaşması
├── models/                 # Eğitilmiş model ağırlıkları (.pt / .zip)
└── web/
    ├── server.py           # FastAPI + WebSocket 20 Hz canlı telemetri ve Ghost araç sunucusu
    └── static/index.html   # HTML5 Canvas pist, renkli gaz/fren/kayma izi ve canlı RL sensör paneli
```

## Kurulum ve Çalıştırma

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Canlı Web Pit-Wall & Telemetri Arayüzünü Başlat (Manuel WASD + Tüm Eğitilmiş RL Ajanları)
python web/server.py
```

Tarayıcıda `http://127.0.0.1:8000` adresini açarak hem **WASD / Yön Tuşları** ile kendiniz sürebilir hem de eğitilmiş 5 farklı RL modelini birbirinin **Ghost (Hayalet) F1 Arabasına** karşı canlı yarıştırabilirsiniz.
