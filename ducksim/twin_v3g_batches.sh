#!/bin/sh
# Chạy não bản 3g (sút kiểu soccer.rs, bóng có lực cản lăn) trên đúng các lượt duck-sim mà bản 1 và bản 2 đã chạy (cùng hạt giống, cùng số lượt).
npz=${1:?policy.npz của bản 3f}
cd /opt/ducksim
for b in '5 42 smoke' '10 7 ep10' '22 11 ep22' '18 23 ep18'; do
  set -- $b
  python3 run_episodes.py --episodes $1 --seed $2 --npz $npz --client_args '--hfov 72.8' --logs /tmp/v3g_$3 --out /tmp/v3g_$3/results.json
done
echo V3G_TWIN_DONE
