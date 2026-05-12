"""
MetaDrive RL Environment Wrapper
================================
MetaDrive ortamını sarar; DepthAnythingV2 ile depth +
lane_mask gözlemini ve modüler ödül fonksiyonunu entegre eder.
"""
import sys
sys.modules['xformers'] = None  # xformers CPU çökmesini engelle

import os
import cv2
import numpy as np
import torch
from metadrive import MetaDriveEnv
from metadrive.component.sensors.rgb_camera import RGBCamera
from Depth_Anything_V2.depth_anything_v2.dpt import DepthAnythingV2

from rl.rewards import compute_reward, RewardConfig


# ─── Lane Mask ──────────────────────────────────────────
def _lane_mask(rgb: np.ndarray, threshold: int = 180) -> np.ndarray:
    """RGB görüntüden 84×84 şerit maskesi çıkarır (0-1 float32)."""
    img = rgb if rgb.dtype == np.uint8 else (rgb * 255).astype(np.uint8)
    h, w = img.shape[:2]
    roi = img.copy()
    roi[0:int(h * 0.55), :] = 0
    gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
    _, mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
    small = cv2.resize(mask, (84, 84), interpolation=cv2.INTER_AREA)
    return (small / 255.0).astype(np.float32)


# ─── DepthAnythingV2 Wrapper ───────────────────────────
class DepthModel:
    """
    main.py'deki getDepth() fonksiyonunun sınıf versiyonu.
    Model bir kez yüklenir, her çağrıda sadece inference yapılır.
    """

    def __init__(self, weights_path: str = "Depth_Anything_V2/depth_anything_v2_vits.pth"):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

        model_configs = {
            'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]}
        }
        self.model = DepthAnythingV2(**model_configs['vits'])
        self.model.load_state_dict(
            torch.load(weights_path, map_location=self.device)
        )

        if self.device == 'cuda':
            self.model = self.model.to(self.device).half().eval()
            self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(self.device).half()
            self.std  = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(self.device).half()
        else:
            self.model = self.model.to(self.device).eval()
            self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(self.device).float()
            self.std  = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(self.device).float()

        print(f"[INFO] DepthAnythingV2 yüklendi ({self.device}): {weights_path}")

    @torch.inference_mode()
    def predict(self, rgb_uint8: np.ndarray) -> np.ndarray:
        """
        RGB görüntüden 84×84 derinlik haritası üretir (0-1 float32).
        main.py'deki getDepth() ile aynı pipeline.
        """
        resized = cv2.resize(rgb_uint8, (84, 84))
        img_rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

        tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0).to(self.device)
        if self.device == 'cuda':
            tensor = tensor.half()
        else:
            tensor = tensor.float()
        tensor = tensor / 255.0
        tensor = (tensor - self.mean) / self.std

        depth = self.model(tensor)
        depth_np = depth.squeeze().cpu().numpy().astype(np.float32)

        # DepthAnythingV2 (Relative Depth) her kare için kaydırılmış (affine-shifted) değerler üretir.
        # Sabit ölçek (örn. / 100) kullanmak görüntüyü siyah yapar çünkü değer aralığı değişkendir.
        # Bu yüzden mecburen per-frame min-max (0-1) normalizasyonu yapmak zorundayız.
        d_min, d_max = depth_np.min(), depth_np.max()
        if d_max - d_min > 1e-6:
            depth_np = (depth_np - d_min) / (d_max - d_min)
        else:
            depth_np = np.zeros_like(depth_np)

        return depth_np


class MetaDriveRLWrapper:
    """
    Basit Gym benzeri arayüz.

    Observation : np.ndarray  (2, 84, 84)  →  [depth, lane_mask]
    Action      : np.ndarray  (2,)         →  [steering, throttle]
    """

    OBS_SHAPE = (2, 84, 84)
    ACT_DIM = 2

    def __init__(self, reward_cfg: RewardConfig = None, env_config: dict = None,
                 show_perception: bool = False):
        self.reward_cfg = reward_cfg or RewardConfig()
        self.show_perception = show_perception

        default_cfg = {
            "use_render": False,
            "show_interface": False,
            # image_observation AÇIK olmalı — kapalıyken MetaDrive RGB sensörünü
            # hiç başlatmıyor ve model kör kalıyor!
            "image_observation": True,
            "sensors": {
                "rgb": (RGBCamera, 200, 200),
            },
            "vehicle_config": {
                "image_source": "rgb",
                "lidar": {"num_lasers": 0, "distance": 0},
                "side_detector": {"num_lasers": 0},
                "lane_line_detector": {"num_lasers": 0},
            },
            "image_on_cuda": False,
            "start_seed": 0,
            "num_scenarios": 50,
            "traffic_density": 0.1,
            "decision_repeat": 5,
            "horizon": 400,  # Max 400 adım/episode — sonsuz episode'u önler
        }
        if env_config:
            default_cfg.update(env_config)

        self.env = MetaDriveEnv(default_cfg)
        self.depth_model = DepthModel()
        self._prev_route = 0.0
        self._prev_action = np.zeros(self.ACT_DIM, dtype=np.float32)
        self._last_obs = np.zeros(self.OBS_SHAPE, dtype=np.float32)
        self._step_count = 0

    # ─── Gym-benzeri arayüz ─────────────────────────────
    def reset(self):
        """Ortamı sıfırlar, ilk gözlemi döndürür."""
        raw_obs, _ = self.env.reset()
        self._prev_route = 0.0
        self._prev_action = np.zeros(self.ACT_DIM, dtype=np.float32)
        return self._get_obs(raw_obs)

    def step(self, action: np.ndarray):
        """
        Bir adım atar.
        Returns: (obs, reward, done, info_dict)
        """
        raw_obs, _, terminated, truncated, info = self.env.step(action)

        # Hız bilgisi
        speed = 0.0
        try:
            speed = self.env.vehicle.speed_km_h
        except Exception:
            pass

        # Ödül hesapla
        reward, reward_details = compute_reward(
            info, action, self._prev_route, speed, self.reward_cfg, self._prev_action
        )
        self._prev_route = info.get("route_completion", 0.0)
        self._prev_action = action.copy()

        obs = self._get_obs(raw_obs)
        done = terminated or truncated

        info["reward_details"] = reward_details
        info["speed_km_h"] = speed

        return obs, reward, done, info

    def close(self):
        self.env.close()
        if self.show_perception:
            cv2.destroyAllWindows()

    # ─── Observation oluşturma ──────────────────────────
    def _get_obs(self, raw_obs=None) -> np.ndarray:
        """depth (1,84,84) + lane_mask (1,84,84) → (2,84,84)"""
        # MetaDrive'ın kendi image obs'undan RGB al
        rgb_uint8 = None

        if raw_obs is not None:
            try:
                # raw_obs: dict{"image": np.ndarray, "state": np.ndarray}
                if isinstance(raw_obs, dict) and "image" in raw_obs:
                    img = raw_obs["image"]
                    # MetaDrive image: (H, W, C, stack) float [0,1]
                    # Son frame'i al (en güncel)
                    if img.ndim == 4:
                        img = img[:, :, :, -1]  # (H, W, C)
                    if img.ndim == 3:
                        if img.max() <= 1.0:
                            rgb_uint8 = (img[..., :3] * 255).astype(np.uint8)
                        else:
                            rgb_uint8 = img[..., :3].astype(np.uint8)
            except Exception:
                pass

        # Fallback: sensörden doğrudan oku
        if rgb_uint8 is None:
            try:
                rgb_raw = self.env.engine.get_sensor("rgb").perceive(
                    self.env.agent
                )
                if hasattr(rgb_raw, 'get'):
                    rgb_raw = rgb_raw.get()
                rgb_arr = np.array(rgb_raw)
                if rgb_arr.max() <= 1.0:
                    rgb_uint8 = (rgb_arr * 255).astype(np.uint8)
                else:
                    rgb_uint8 = rgb_arr.astype(np.uint8)
            except Exception:
                return self._last_obs

        # DepthAnythingV2 ile derinlik haritası
        depth = self.depth_model.predict(rgb_uint8)                    # (84, 84)

        # Lane mask
        lane = _lane_mask(rgb_uint8)                                   # (84, 84)

        self._step_count += 1

        # ── Görselleştirme (render modunda, her 3 adımda bir) ──
        if self.show_perception and self._step_count % 3 == 0:
            sz = (250, 250)
            rgb_disp = cv2.resize(rgb_uint8, sz)
            depth_vis = (depth * 255).astype(np.uint8)
            depth_colored = cv2.applyColorMap(depth_vis, cv2.COLORMAP_INFERNO)
            depth_disp = cv2.resize(depth_colored, sz)
            lane_vis = (lane * 255).astype(np.uint8)
            lane_disp = cv2.resize(cv2.cvtColor(lane_vis, cv2.COLOR_GRAY2BGR), sz)

            combined = np.hstack([rgb_disp, depth_disp, lane_disp])
            cv2.imshow("RL Gorusu:  RGB  |  Depth  |  Lane", combined)
            cv2.waitKey(1)

        # Periyodik bellek temizliği
        if self._step_count % 100 == 0:
            import gc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        obs = np.concatenate([depth[np.newaxis], lane[np.newaxis]], axis=0)  # (2, 84, 84)
        self._last_obs = obs
        return obs
