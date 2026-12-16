#!/bin/sh
# Chạy não bản 2 trên đúng các lượt duck-sim mà model_2999 đã chạy (cùng hạt giống, cùng số lượt) để so từng cặp.
npz=${1:?policy.npz của bản 2}
cd /opt/ducksim
for b in '5 42 smoke' '10 7 ep10' '22 11 ep22' '18 23 ep18'; do
  set -- $b
  python3 run_episodes.py --episodes $1 --seed $2 --npz $npz --client_args '--hfov 72.8' --logs /tmp/v2_$3 --out /tmp/v2_$3/results.json
done
echo V2_TWIN_DONE
