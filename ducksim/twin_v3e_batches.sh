#!/bin/sh
# Chạy não bản 3e (sút kiểu soccer.rs) trên đúng các lượt duck-sim mà bản 1 và bản 2 đã chạy (cùng hạt giống, cùng số lượt).
npz=${1:?policy.npz của bản 3e}
cd /opt/ducksim
for b in '5 42 smoke' '10 7 ep10' '22 11 ep22' '18 23 ep18'; do
  set -- $b
  python3 run_episodes.py --episodes $1 --seed $2 --npz $npz --client_args '--hfov 72.8' --logs /tmp/v3e_$3 --out /tmp/v3e_$3/results.json
done
echo V3E_TWIN_DONE
