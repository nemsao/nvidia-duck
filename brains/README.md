# Não chiến thuật MicroDuck đã train

Bản dùng cho robot thật: **`v2_real/exported/policy.npz`**. Bản này ghi bàn tốt nhất trên duck-sim, bản sao chạy phần mềm
thật của Pollen.

| Thư mục | Bài Isaac Lab | Run gốc (`logs/rsl_rl/microduck_soccer_real/`) | Hành động | Isaac Lab, ghi bàn trong 120 s | duck-sim, 55 lượt | Ghi chú |
| --- | --- | --- | --- | --- | --- | --- |
| `v1_real` | `IsaacContrib-Soccer-Real-MicroDuck` | `2026-12-14_14-24-26/model_2999.pt` | 4 | 84,2% (khắc nghiệt 75,2%) | 63,6% | qua cổng G3 |
| `v2_real` | `IsaacContrib-Soccer-RealV2-MicroDuck` | `2026-12-15_13-07-42_v2/model_3999.pt` | 4 | 81,6% (góc khớp như robotd), đầu chúc −2° 80,3% | **78,2%** | dùng cho robot |
| `v3g_kick` | `IsaacContrib-Soccer-RealV3g-MicroDuck` | `2026-12-16_09-32-29_v3g/model_5800.pt` | 5 | 94,5% | 67,3% | biết sút; bóng giảm tốc đều 0,5–1,5 m/s² |
| `v3h_kick` | `IsaacContrib-Soccer-RealV3h-MicroDuck` | `2026-12-16_13-39-05_v3h/model_7300.pt` | 5 | 93,4% (bản 2 cùng vật lý bóng 78,5%) | 58,2% | biết sút; trận 1 đấu 1 thắng bản 2 49–6 |

Bản 3 sút tốt trong Isaac Lab nhưng ngã nhiều hơn khi đi trên duck-sim (20 lần trong 55 lượt, bản 2 là 8), nên robot vẫn dùng
bản 2. Chi tiết ở mục GĐ4 của file kế hoạch.

## Trong mỗi thư mục

- `model_XXXX.pt`: checkpoint rsl_rl đầy đủ (actor, critic, optimizer), để train tiếp hoặc chạy `eval_soccer.py --checkpoint`.
- `exported/policy.npz`: actor và phần chuẩn hoá quan sát, cho intent client chỉ cần numpy chạy trên robot:
  `python -m microduck_course.intent.client --npz brains/v2_real/exported/policy.npz --field-x 1.5`.
  Não 5 hành động thì client tự dùng luật sút của bản 3 (`RuntimeCfg.for_policy`).
- `exported/policy.onnx` (+ `.data`) và `exported/policy.pt` (TorchScript): cùng actor đó cho runtime khác.
  `export_check.json` ghi độ lệch so với PyTorch và thời gian chạy một bước.
- Quan sát 24 chiều (v1, v2) hoặc 25 chiều (v3g, v3h), theo thứ tự `real_env_cfg.ObservationsCfg.PolicyCfg`.

## `older/`

Các não cũ, không dùng cho robot: `drill` (rê bóng, camera RGB, 10/12), `shoot` (quay về khung nhưng không sút, 11/12),
`dribble` (14/12), `team2v2_mappo` (2 đấu 2, MAPPO, 30/10).
