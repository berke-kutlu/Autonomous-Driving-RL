"""
Modüler Ödül/Ceza Sistemi
=========================
Yeni bir ceza eklemek için:
  1. RewardConfig sınıfına yeni parametre ekle
  2. compute_reward() fonksiyonuna hesaplama bloğu ekle
  3. Hepsi bu kadar!
"""
from dataclasses import dataclass


@dataclass
class RewardConfig:
    """Her bir cezanın ağırlığını buradan ayarla."""

    # ── Terminal Cezalar ──
    out_of_road_penalty: float = -10.0      # Şeritten çıkma
    crash_vehicle_penalty: float = -20.0    # Araç çarpması (Daha ağır ceza)
    crash_object_penalty: float = -10.0     # Obje çarpması

    # ── Terminal Ödüller ──
    arrive_dest_bonus: float = 50.0         # Hedefe ulaşma (ÇOK GÜÇLÜ motivasyon)

    # ── Sürekli Ödüller / Cezalar ──
    route_progress_scale: float = 100.0     # İlerleme ödül ölçeği
    harsh_steering_weight: float = -0.5     # Sert direksiyon cezası
    steering_diff_penalty: float = -0.2     # Ani direksiyon değişimi cezası
    overspeed_weight: float = -0.5          # Aşırı hız cezası
    speed_limit: float = 40.0               # km/h cinsinden hız limiti
    speed_bonus_weight: float = 0.1         # Hız ödülü (küçük ama sürekli)
    speed_bonus_min: float = 5.0            # Bu hızın altında ödül yok (km/h)
    standing_still_penalty: float = -0.05   # Durma cezası — Kazadan daha az ceza almalı


def compute_reward(info: dict,
                   action,
                   prev_route_completion: float,
                   speed: float,
                   cfg: RewardConfig = None,
                   prev_action = None) -> tuple[float, dict]:
    """
    Toplam ödülü ve detaylı döküm sözlüğünü döndürür.

    Args:
        info:  MetaDrive env.step() çıktısı
        action: [steering, throttle] numpy array
        prev_route_completion: önceki adımdaki rota tamamlanma oranı
        speed: araç hızı (km/h)
        cfg: ödül ayarları (None ise varsayılan kullanılır)

    Returns:
        (toplam_ödül, {"ceza_adı": değer, ...})
    """
    if cfg is None:
        cfg = RewardConfig()

    reward = 0.0
    details = {}

    # ── 1. Yolda İlerleme Ödülü ──
    route_delta = info.get("route_completion", 0.0) - prev_route_completion
    r = route_delta * cfg.route_progress_scale
    reward += r
    details["route_progress"] = r

    # ── 2. Şeritten Çıkma ──
    if info.get("out_of_road", False):
        reward += cfg.out_of_road_penalty
        details["out_of_road"] = cfg.out_of_road_penalty

    # ── 3. Araç Çarpması ──
    if info.get("crash_vehicle", False):
        reward += cfg.crash_vehicle_penalty
        details["crash_vehicle"] = cfg.crash_vehicle_penalty

    # ── 4. Obje Çarpması ──
    if info.get("crash_object", False):
        reward += cfg.crash_object_penalty
        details["crash_object"] = cfg.crash_object_penalty

    # ── 5. Hedefe Ulaşma Bonusu ──
    if info.get("arrive_dest", False):
        reward += cfg.arrive_dest_bonus
        details["arrive_dest"] = cfg.arrive_dest_bonus

    # ── 6. Sert Direksiyon Cezası ──
    # Sadece yüksek hızlarda direksiyon kırmayı daha sert cezalandır
    steer_val = abs(float(action[0]))
    speed_factor = min(speed / 30.0, 1.0) # Hız 30 km/h'a yaklaştıkça ceza artar
    steer_pen = cfg.harsh_steering_weight * steer_val * speed_factor
    reward += steer_pen
    details["harsh_steering"] = steer_pen

    # ── Direksiyon Ani Değişim Cezası ──
    if prev_action is not None:
        steer_diff = abs(float(action[0]) - float(prev_action[0]))
        diff_pen = cfg.steering_diff_penalty * steer_diff
        reward += diff_pen
        details["steering_diff"] = diff_pen

    # ── 7. Aşırı Hız Cezası ──
    if speed > cfg.speed_limit:
        over = cfg.overspeed_weight * (speed - cfg.speed_limit) / cfg.speed_limit
        reward += over
        details["overspeed"] = over

    # ── 8. Hız Ödülü ──
    # Hız bonuśu küçük ama koşulsuz: hareket eden araç ödül alır.
    # Çarpma cezası (-10) hız bonusunu her zaman bastırır (30 step×0.05=+1.5 vs -10).
    # Durma cezası (-0.3/step) 400 step’te -120’ye ulaşır → durmak en kötü strateji.
    if speed > cfg.speed_bonus_min:
        bonus = cfg.speed_bonus_weight * min(speed, cfg.speed_limit) / cfg.speed_limit
        reward += bonus
        details["speed_bonus"] = bonus
    else:
        reward += cfg.standing_still_penalty
        details["standing_still"] = cfg.standing_still_penalty

    # ──────────────────────────────────────────────
    #  YENİ CEZA EKLEMEK İÇİN BURAYA YAZ ↓
    # ──────────────────────────────────────────────

    return reward, details
