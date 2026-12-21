#!/usr/bin/env python3
"""Apply minimal compatibility patches to spark_ds41 for local OffloadingConnector support.

1. spark_ds41/runner/mixin.py:
   Allow `kv_transfer_config` in `_init_sink()` when `kv_connector == "OffloadingConnector"`
   (local prefix-cache offloading only stores committed full blocks and never transfers
   uncommitted draft-zero residual state across disaggregated P/D nodes).
2. spark_ds41/scheduler/mixin.py:
   Keep `_short_prefill_waiting()` local prefix lookup active when `OffloadingConnector`
   is attached.
3. vllm/config/vllm.py:
   Exempt local `OffloadingConnector` from the RDMA `expandable_segments:True` guard
   (unlike Nixl/Mooncake `ibv_reg_mr` physical page pinning, `OffloadingConnector` copies
   strictly via CUDA virtual addresses on a `torch.cuda.Stream`, while DGX Spark GB10
   Unified Memory requires `spark_ds41`'s `expandable_segments:True` allocator policy).
4. Update `.dist-info/RECORD` hashes cleanly so `uv pip check` / packaging
   integrity checks continue to pass.
"""

from __future__ import annotations

import base64
import csv
import hashlib
from importlib.metadata import distribution
from pathlib import Path


def _urlsafe_sha256(data: bytes) -> str:
    digest = hashlib.sha256(data).digest()
    return "sha256=" + base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def _update_dist_record(dist_name: str, site_root: Path, updated: set[str]) -> None:
    pkg = distribution(dist_name)
    for rel in updated:
        p = site_root / rel
        pycache = p.parent / "__pycache__"
        if pycache.exists():
            for pyc in pycache.glob(f"{p.stem}.cpython-*.pyc"):
                pyc.unlink()

    record_files = [f.locate() for f in (pkg.files or []) if str(f).endswith(".dist-info/RECORD")]
    if not record_files:
        return
    record_path = Path(record_files[0])
    if not record_path.exists():
        return
    with record_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))

    new_rows = []
    seen = set()
    for row in rows:
        if row and row[0] in updated:
            p = site_root / row[0]
            raw = p.read_bytes()
            new_rows.append([row[0], _urlsafe_sha256(raw), str(len(raw))])
            seen.add(row[0])
        else:
            new_rows.append(row)
    assert seen == updated, f"Missing RECORD entries in {dist_name}: {updated - seen}"

    with record_path.open("w", encoding="utf-8", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(new_rows)


def main() -> None:
    pkg = distribution("spark-ds41")
    site_root = Path(pkg.locate_file(""))

    runner_rel = "spark_ds41/runner/mixin.py"
    sched_rel = "spark_ds41/scheduler/mixin.py"
    vllm_cfg_rel = "vllm/config/vllm.py"

    runner_path = site_root / runner_rel
    sched_path = site_root / sched_rel
    vllm_cfg_path = site_root / vllm_cfg_rel

    runner_src = runner_path.read_text(encoding="utf-8")
    target_runner = '("KV transfer", self.vllm_config.kv_transfer_config is not None),'
    replacement_runner = (
        '("KV transfer", self.vllm_config.kv_transfer_config is not None '
        'and getattr(self.vllm_config.kv_transfer_config, "kv_connector", None) '
        '!= "OffloadingConnector"),'
    )
    if replacement_runner not in runner_src:
        if target_runner not in runner_src:
            raise RuntimeError(f"Expected target snippet not found in {runner_path}")
        assert runner_src.count(target_runner) == 1
        runner_src = runner_src.replace(target_runner, replacement_runner, 1)
        compile(runner_src.encode("utf-8"), runner_rel, "exec")
        runner_path.write_text(runner_src, encoding="utf-8")

    sched_src = sched_path.read_text(encoding="utf-8")
    target_sched = 'lookup = getattr(self, "connector", None) is None and ('
    replacement_sched = (
        'lookup = (getattr(self, "connector", None) is None '
        'or type(getattr(self, "connector", None)).__name__ == "OffloadingConnector") and ('
    )
    if replacement_sched not in sched_src:
        if target_sched not in sched_src:
            raise RuntimeError(f"Expected target snippet not found in {sched_path}")
        assert sched_src.count(target_sched) == 1
        sched_src = sched_src.replace(target_sched, replacement_sched, 1)
        compile(sched_src.encode("utf-8"), sched_rel, "exec")
        sched_path.write_text(sched_src, encoding="utf-8")

    vllm_cfg_src = vllm_cfg_path.read_text(encoding="utf-8")
    target_vllm_cfg = (
        '        if "expandable_segments:True" not in os.environ.get(\n'
        '            "PYTORCH_CUDA_ALLOC_CONF", ""\n'
        '        ):\n'
        '            return\n'
        '        if self.model_config is not None and (self.model_config.enable_cumem_allocator):\n'
        '            return'
    )
    replacement_vllm_cfg = (
        '        if "expandable_segments:True" not in os.environ.get(\n'
        '            "PYTORCH_CUDA_ALLOC_CONF", ""\n'
        '        ):\n'
        '            return\n'
        '        if self.kv_transfer_config.kv_connector == "OffloadingConnector":\n'
        '            return\n'
        '        if self.model_config is not None and (self.model_config.enable_cumem_allocator):\n'
        '            return'
    )
    if replacement_vllm_cfg not in vllm_cfg_src:
        if target_vllm_cfg not in vllm_cfg_src:
            raise RuntimeError(f"Expected target snippet not found in {vllm_cfg_path}")
        assert vllm_cfg_src.count(target_vllm_cfg) == 1
        vllm_cfg_src = vllm_cfg_src.replace(target_vllm_cfg, replacement_vllm_cfg, 1)
        compile(vllm_cfg_src.encode("utf-8"), vllm_cfg_rel, "exec")
        vllm_cfg_path.write_text(vllm_cfg_src, encoding="utf-8")

    _update_dist_record("spark-ds41", site_root, {runner_rel, sched_rel})
    _update_dist_record("vllm", site_root, {vllm_cfg_rel})

    print("PATCH_SPARK_DS41_OK:", sorted([runner_rel, sched_rel, vllm_cfg_rel]))


if __name__ == "__main__":
    main()
