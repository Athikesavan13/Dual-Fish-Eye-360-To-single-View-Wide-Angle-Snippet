# Lixel K1 calibration (Eq. 2 polynomial form)

* `calib.json` - made by `python3 KB4_Lixel_to_Polynomial_Json.py camera_lixel.source.json calib.json` (default `--theta-max-deg 100`), from the vendor's KB4 file of `areo_outside`.
* `camera.source.yaml`, `camera_lixel.source.json` - the vendor files it was made from (provenance).  `make_cubes.py` compares a dataset's `camera.yaml` with `camera.source.yaml`
  and refuses to run when they differ (a different camera would need its own calib.json).
* Both recordings (`areo_outside`, `atrim_morning`) have a byte-identical `camera.yaml` (same device B258A434FC), so one calibration serves both.
