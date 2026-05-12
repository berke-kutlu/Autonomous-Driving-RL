#!/usr/bin/env python3
"""
RL Eğitim Ana Dosyası
=====================
Tek komutla çalıştır:
    python train_rl.py

Opsiyonel argümanlar:
    python train_rl.py --timesteps 500000 --lr 3e-4 --render
    python train_rl.py --pretrained models/policy_model_best.pth
"""
import os
import argparse
import time
import numpy as np
import torch

from rl.rewards import RewardConfig
from rl.env_wrapper import MetaDriveRLWrapper
from rl.policy import ActorCritic
from rl.ppo import PPOConfig, RolloutBuffer, ppo_update


def parse_args():
    p = argparse.ArgumentParser(description="MetaDrive RL Training (PPO)")
    p.add_argument("--timesteps",  type=int,   default=200_000,  help="Toplam eğitim adımı")
    p.add_argument("--lr",         type=float, default=3e-4,     help="Öğrenme oranı")
    p.add_argument("--rollout",    type=int,   default=2048,     help="Rollout adım sayısı")
    p.add_argument("--batch",      type=int,   default=64,       help="Mini-batch boyutu")
    p.add_argument("--epochs",     type=int,   default=10,       help="PPO epoch sayısı")
    p.add_argument("--render",     action="store_true",          help="Simülasyonu görselleştir")
    p.add_argument("--save_dir",   type=str,   default="checkpoints", help="Model kayıt klasörü")
    p.add_argument("--pretrained", type=str,   default=None,     help="IL pretrained model yolu")
    p.add_argument("--scenarios",  type=int,   default=50,       help="Senaryo çeşitliliği")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"  🚗 MetaDrive RL Eğitimi (PPO)")
    print(f"  Cihaz       : {device}")
    print(f"  Toplam Adım : {args.timesteps:,}")
    print(f"  Rollout     : {args.rollout}")
    print(f"  LR          : {args.lr}")
    print(f"{'='*60}\n")

    # ── Ödül Ayarları ──
    reward_cfg = RewardConfig()
    print("📋 Aktif Cezalar:")
    for field_name in vars(reward_cfg):
        print(f"   {field_name:30s} = {getattr(reward_cfg, field_name)}")
    print()

    # ── Ortam ──
    env_config = {
        "use_render": args.render,
        "num_scenarios": args.scenarios,
    }
    env = MetaDriveRLWrapper(reward_cfg=reward_cfg, env_config=env_config,
                             show_perception=args.render)

    # ── Policy ──
    policy = ActorCritic().to(device)
    if args.pretrained and os.path.exists(args.pretrained):
        policy.load_pretrained_actor(args.pretrained, device)

    optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr)
    total_params = sum(p.numel() for p in policy.parameters())
    print(f"🧠 Model parametreleri: {total_params:,}\n")

    # ── PPO Ayarları ──
    ppo_cfg = PPOConfig(
        rollout_steps=args.rollout,
        epochs_per_update=args.epochs,
        mini_batch_size=args.batch,
        lr=args.lr,
        total_timesteps=args.timesteps,
    )

    # ── Rollout Buffer ──
    buffer = RolloutBuffer(
        size=ppo_cfg.rollout_steps,
        obs_shape=env.OBS_SHAPE,
        act_dim=env.ACT_DIM,
        device=device,
    )

    # ── Kayıt klasörü ──
    os.makedirs(args.save_dir, exist_ok=True)

    # ── Eğitim İstatistikleri ──
    global_step = 0
    update_count = 0
    episode_count = 0
    episode_rewards = []
    episode_lengths = []
    episode_routes = []        # route completion takibi
    best_avg_route = 0.0       # en iyi ortalama route completion

    ep_reward = 0.0
    ep_length = 0
    obs = env.reset()

    start_time = time.time()

    print("🏁 Eğitim başlıyor...\n")

    while global_step < ppo_cfg.total_timesteps:
        # ── Rollout toplama ──
        buffer.reset()
        policy.eval()

        for step in range(ppo_cfg.rollout_steps):
            global_step += 1
            obs_tensor = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)

            with torch.no_grad():
                action, log_prob, _, value = policy.get_action_and_value(obs_tensor)

            action_np = action.cpu().numpy()[0]
            action_clipped = np.clip(action_np, -1.0, 1.0)

            next_obs, reward, done, info = env.step(action_clipped)

            buffer.store(obs, action_clipped, reward, float(done),
                         log_prob.item(), value.item())

            obs = next_obs
            ep_reward += reward
            ep_length += 1

            # ── Canlı adım bilgisi (aynı satırı eziyor, terminali yavaşlatmaz) ──
            pct = global_step / ppo_cfg.total_timesteps * 100
            step_speed = info.get("speed_km_h", 0)
            step_route = info.get("route_completion", 0)
            import sys
            sys.stdout.write(
                f"\r  [{global_step:>8,}/{ppo_cfg.total_timesteps:,} {pct:4.1f}%] "
                f"EP {episode_count+1:3d} | "
                f"Steer:{action_clipped[0]:+.2f} Throt:{action_clipped[1]:+.2f} | "
                f"Spd:{step_speed:5.1f} | R:{ep_reward:+7.1f} | Rt:{step_route*100:4.1f}%"
                f"{'':20s}"
            )
            sys.stdout.flush()

            if done:
                episode_count += 1
                episode_rewards.append(ep_reward)
                episode_lengths.append(ep_length)

                # Route completion kaydet
                route = info.get("route_completion", 0)
                episode_routes.append(route)

                # Her episode sonunda özet yazdır
                details = info.get("reward_details", {})
                speed = info.get("speed_km_h", 0)

                # Sadece sıfır olmayan cezaları göster
                penalty_str = " | ".join(
                    f"{k}: {v:+.2f}" for k, v in details.items() if abs(v) > 0.001
                )

                print(
                    f"\n  EP {episode_count:4d} | "
                    f"R: {ep_reward:+7.2f} | "
                    f"Len: {ep_length:4d} | "
                    f"Route: {route*100:5.1f}% | "
                    f"Spd: {speed:5.1f} | "
                    f"{penalty_str}"
                )

                ep_reward = 0.0
                ep_length = 0
                obs = env.reset()

        # ── GAE Hesapla ──
        with torch.no_grad():
            last_obs = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            last_value = policy.get_value(last_obs).item()
        buffer.compute_gae(last_value, ppo_cfg.gamma, ppo_cfg.gae_lambda)

        # ── PPO Güncelleme ──
        policy.train()
        losses = ppo_update(policy, optimizer, buffer, ppo_cfg)
        update_count += 1

        # ── Güncelleme Logu ──
        elapsed = time.time() - start_time
        fps = global_step / max(elapsed, 1e-6)

        recent_rewards = episode_rewards[-20:] if episode_rewards else [0]
        avg_reward = np.mean(recent_rewards)
        avg_length = np.mean(episode_lengths[-20:]) if episode_lengths else 0
        avg_route = np.mean(episode_routes[-20:]) if episode_routes else 0

        print(
            f"\n📊 Update {update_count:3d} | "
            f"Step {global_step:>8,}/{ppo_cfg.total_timesteps:,} | "
            f"FPS: {fps:.0f} | "
            f"Avg R(20): {avg_reward:+.2f} | "
            f"Avg Route: {avg_route*100:.1f}% | "
            f"Avg Len: {avg_length:.0f} | "
            f"P_loss: {losses['policy_loss']:.4f} | "
            f"V_loss: {losses['value_loss']:.4f} | "
            f"Entropy: {losses['entropy']:.4f}\n"
        )

        # ── Checkpoint kaydet ──
        torch.save(policy.state_dict(), os.path.join(args.save_dir, "policy_latest.pth"))

        # Route completion bazlı kaydetme (reward değil!)
        if avg_route > best_avg_route and len(episode_routes) >= 10:
            best_avg_route = avg_route
            torch.save(policy.state_dict(), os.path.join(args.save_dir, "policy_best.pth"))
            print(f"  ⭐ Yeni en iyi model kaydedildi! (Avg Route: {best_avg_route*100:.1f}%)\n")

    # ── Eğitim Bitti ──
    env.close()
    total_time = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"  ✅ Eğitim Tamamlandı!")
    print(f"  Toplam Süre    : {total_time/60:.1f} dakika")
    print(f"  Toplam Adım    : {global_step:,}")
    print(f"  Toplam Episode : {episode_count}")
    print(f"  Son Avg Reward : {avg_reward:+.2f}")
    print(f"  Son Avg Route  : {avg_route*100:.1f}%")
    print(f"  En İyi Route   : {best_avg_route*100:.1f}%")
    print(f"  Model Yolu     : {args.save_dir}/")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
