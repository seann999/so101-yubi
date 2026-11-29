# Build inputs for `build_urdf.py`

Copies of only the upstream files `description/build_urdf.py` reads, so the URDF can be
rebuilt from this repo alone. These files are unmodified; each directory keeps its upstream licence.

| Directory | From | Licence |
| --- | --- | --- |
| `SO107_urdf_description/` | `alohamini_interface` (commit f39e694), `Lerobot-SO100-Arm/hardware/SO107_urdf_description/`: `urdf/SO107_right_single.urdf` and the arm meshes `BASE_1`, `L1_1`..`L5_1` (the stock gripper `L6_1`/`L7_1` is not used) | Apache-2.0 (`LICENSE`, from Lerobot-SO100-Arm) |
| `so101_yubi/` | `yubi-lite-sp` (commit 80edf23), `sim/so101_yubi/`: `so101_yubi.xml` and the meshes of its gripper and fingers (`assets/`) | CERN-OHL-W v2 (`LICENSE`); the SO-101 STS3215 mesh is from TheRobotStudio/SO-ARM100, Apache-2.0 |
