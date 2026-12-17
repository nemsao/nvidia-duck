"""Tạo bản "chỉ để nhìn" của một môi trường mẫu NVIDIA cho trận RTX (match_env_cfg.MicroDuckSoccerMatchRtxEnvCfg).

Tải môi trường (mặc định Isaac assets 6.3 Simple_Warehouse/warehouse.usd) cùng mọi file con về logs/usd_cache bằng
isaaclab.utils.assets.retrieve_file_path, rồi ghi một lớp USD tham chiếu bản tải về và xoá mọi API vật lý / va chạm
(warehouse.usd có 781 hình va chạm, không có vật động hay khớp): vật lý Newton của sân không đổi, OVRTX vẫn vẽ đủ nhà kho.
In bản đồ 1 m các vật đặt trên sàn (#) để chọn chỗ đặt sân (MATCH_ROOM_POS). Chạy trong container isaac-lab-main:3.0.0:

  /opt/isaaclab-venv/bin/python make_room_visual.py [Environments/Simple_Warehouse/warehouse.usd] [tên ra]
"""

import math
import os
import sys

from pxr import Sdf, Usd, UsdGeom, UsdPhysics

from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, retrieve_file_path

CACHE = "/workspace/isaaclab/logs/usd_cache"
rel = sys.argv[1] if len(sys.argv) > 1 else "Environments/Simple_Warehouse/warehouse.usd"
out = os.path.join(CACHE, sys.argv[2] if len(sys.argv) > 2 else "warehouse_visual.usda")

for attempt in range(3):  # máy chủ tài sản đôi khi quá thời gian
    try:
        src = retrieve_file_path(f"{ISAAC_NUCLEUS_DIR}/{rel}", download_dir=CACHE)
        break
    except RuntimeError as e:
        print(f"[ROOM] tải lại lần {attempt + 1}: {str(e)[:120]}", flush=True)
else:
    sys.exit("[ROOM] không tải được môi trường")

stage = Usd.Stage.Open(src)
prims = list(stage.Traverse())
moving = [p for p in prims if p.HasAPI(UsdPhysics.RigidBodyAPI) or p.IsA(UsdPhysics.Joint)]
print(f"[ROOM] {src}: {len(prims)} prim, {len(moving)} vật động / khớp", flush=True)

# Bản đồ vật trên sàn (đáy dưới 0,5 m, cao hơn 5 cm, nhỏ hơn 6 m mỗi chiều: bỏ tường, sàn, trần).
cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
occ = set()
for p in prims:
    if not p.IsA(UsdGeom.Mesh):
        continue
    b = cache.ComputeWorldBound(p).ComputeAlignedRange()
    if b.IsEmpty():
        continue
    lo, hi = b.GetMin(), b.GetMax()
    if lo[2] < 0.5 and hi[2] > 0.05 and hi[0] - lo[0] < 6 and hi[1] - lo[1] < 6:
        for gx in range(math.floor(lo[0]), math.ceil(hi[0])):
            for gy in range(math.floor(lo[1]), math.ceil(hi[1])):
                occ.add((gx, gy))
whole = cache.ComputeWorldBound(stage.GetPseudoRoot()).ComputeAlignedRange()
xs = range(math.floor(whole.GetMin()[0]), math.ceil(whole.GetMax()[0]))
for gy in range(math.ceil(whole.GetMax()[1]), math.floor(whole.GetMin()[1]) - 1, -1):
    print("[ROOM] " + "".join("#" if (gx, gy) in occ else ("+" if (gx, gy) == (0, 0) else ".") for gx in xs) + f" {gy}")
print(f"[ROOM] x từ {xs.start} tới {xs.stop - 1}, + là gốc toạ độ", flush=True)

if os.path.exists(out):
    os.remove(out)
wrapper = Usd.Stage.CreateNew(out)
wrapper.SetMetadata("upAxis", "Z")
wrapper.SetMetadata("metersPerUnit", 1.0)
root = wrapper.DefinePrim("/Root", "Xform")
wrapper.SetDefaultPrim(root)
root.GetReferences().AddReference(src)
stripped = 0
for p in wrapper.Traverse():
    apis = [a for a in p.GetAppliedSchemas() if "Physics" in a or "Collision" in a]
    if apis:
        ops = Sdf.TokenListOp()
        ops.deletedItems = apis
        wrapper.OverridePrim(p.GetPath()).SetMetadata("apiSchemas", ops)
        stripped += 1
wrapper.GetRootLayer().Save()
check = Usd.Stage.Open(out)  # giữ stage trong biến: stage tạm bị dọn ngay khi đang duyệt
left = [p for p in check.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI) or p.HasAPI(UsdPhysics.RigidBodyAPI)]
print(f"[ROOM] {out}: bỏ API vật lý ở {stripped} prim, còn {len(left)}", flush=True)
