import sys
sys.modules['xformers'] = None  # Prevent xformers CPU crash

import torch
import numpy as np
import cv2
from rl.env_wrapper import MetaDriveRLWrapper
from rl.policy import ActorCritic

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Testing on device: {device}")

    # 1. Model Yükleme
    model_path = "checkpoints/policy_best.pth"
    policy = ActorCritic().to(device)
    try:
        policy.load_state_dict(torch.load(model_path, map_location=device))
        print(f"Model ağırlıkları başarıyla yüklendi: {model_path}")
    except Exception as e:
        print(f"Model yüklenirken hata oluştu: {e}")
        return

    policy.eval()

    # 2. Ortam Ayarları
    # Görselleştirme için use_render=True yapıyoruz
    env_config = {
        "use_render": True,
        "show_interface": True,
        "manual_control": False, # RL ajanı sürecek
        "num_scenarios": 5,      # 5 farklı senaryoda test edelim
    }
    
    # show_perception=True ile modelin gördüğü depth ve lane maskesini de göreceğiz
    env = MetaDriveRLWrapper(env_config=env_config, show_perception=True)

    print("\n" + "="*60)
    print("🎮 RL Ajanı Testi Başlıyor! (Render Modu Açık)")
    print("="*60 + "\n")

    try:
        obs = env.reset()
        ep_reward = 0.0
        step_count = 0
        ep_count = 1

        while True:
            # Gözlemi (2, 84, 84) tensor formatına çevir ve cihaza gönder
            obs_tensor = torch.from_numpy(obs).unsqueeze(0).to(device)

            with torch.inference_mode():
                # policy(obs_tensor) bize (action_mean, value) döner.
                # Test sırasında deterministic (sadece action_mean kullanarak) hareket ediyoruz.
                action_mean, _ = policy(obs_tensor)
                
            action = action_mean.squeeze(0).cpu().numpy()

            # Aksiyonu ortama gönder
            next_obs, reward, done, info = env.step(action)
            ep_reward += reward
            step_count += 1
            obs = next_obs

            if done:
                route = info.get('route_completion', 0.0)
                speed = info.get('speed_km_h', 0.0)
                print(f"Bölüm {ep_count} Bitti! Ödül: {ep_reward:.2f} | Rota: %{route * 100:.1f} | Adım: {step_count}")
                
                obs = env.reset()
                ep_reward = 0.0
                step_count = 0
                ep_count += 1

                # Belirtilen senaryo sayısına ulaştıysak testi bitir
                if ep_count > env_config["num_scenarios"]:
                    print("\nTest başarıyla tamamlandı.")
                    break

    except KeyboardInterrupt:
        print("\nTest kullanıcı tarafından durduruldu.")
    except Exception as e:
        print(f"\nTest sırasında hata oluştu: {e}")
    finally:
        env.close()

if __name__ == "__main__":
    main()
