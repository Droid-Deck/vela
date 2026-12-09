"""Unit tests for Vela v0.25.0 universal VWP2 pack support in device, npu, npu_extra, and npu_updater."""
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "py_modules"))

import device  # noqa: E402
import npu  # noqa: E402
import npu_extra  # noqa: E402
import npu_updater  # noqa: E402


class TestV025Wpack(unittest.TestCase):
    def test_device_policy_detects_wpack_across_all_socs(self):
        with tempfile.TemporaryDirectory() as td:
            packs = os.path.join(td, "packs")
            v79 = os.path.join(td, "graphs", "v79")
            v81 = os.path.join(td, "graphs", "v81")
            os.makedirs(packs, exist_ok=True)
            os.makedirs(v79, exist_ok=True)
            os.makedirs(v81, exist_ok=True)

            # Empty v79/v81 and no packs -> SM8750 falls back to GPU only
            pol_empty = device.policy({"soc": device.SM8750}, v79_dirs=(v79,), v81_dirs=(v81,))
            self.assertFalse(pol_empty["npu"])
            self.assertIsNone(pol_empty["npu_graphs"])

            # With universal fsr4.wpack in sibling packs/ (zero .bin files)
            with open(os.path.join(packs, "fsr4.wpack"), "wb") as f:
                f.write(b"VWP2")
            for soc, expected_arch in (
                (device.SM8550, "v73"),
                (device.SM8650, "v73"),
                (device.SM8750, "v79"),
                (device.SM8850, "v81"),
            ):
                pol = device.policy({"soc": soc}, v79_dirs=(v79,), v81_dirs=(v81,))
                self.assertTrue(pol["npu"], soc)
                self.assertTrue(pol["fsr4"], soc)
                self.assertTrue(pol["fsr4fast"], soc)
                self.assertEqual(pol["npu_graphs"], expected_arch, soc)

    def test_npu_service_sysext_and_user_wpack_zero_bins(self):
        with tempfile.TemporaryDirectory() as td:
            assets = os.path.join(td, "assets")
            home = os.path.join(td, "home")
            settings = os.path.join(td, "settings")
            proc_unix = os.path.join(td, "unix")
            sysext_dir = os.path.join(td, "sysext")
            os.makedirs(assets, exist_ok=True)
            os.makedirs(home, exist_ok=True)
            os.makedirs(settings, exist_ok=True)
            os.makedirs(os.path.join(sysext_dir, "packs"), exist_ok=True)
            with open(proc_unix, "w", encoding="utf-8") as f:
                f.write("Num RefCount Protocol Flags Type St Inode Path\n")

            # Sysext wpack only
            for name in ("fsr4.wpack", "anf.wpack"):
                with open(os.path.join(sysext_dir, "packs", name), "wb") as f:
                    f.write(b"VWP2")
            with open(os.path.join(sysext_dir, npu.QNN_LIB), "wb") as f:
                f.write(b"ELF")

            svc = npu.Npu(
                assets,
                home,
                settings,
                log=lambda *a: None,
                proc_net_unix=proc_unix,
                systemctl=lambda u: "active",
                graph_dir=sysext_dir,
                cdsp_nodes=(proc_unix,),
            ).service(fresh=True)
            self.assertTrue(svc["installed"])
            self.assertEqual(svc["install_mode"], "sysext")
            self.assertEqual(svc["unit_state"], "active")
            self.assertTrue(svc["qnn"])
            self.assertTrue(svc["sizes_graph"])
            self.assertTrue(svc["k1h450_graph"])
            self.assertTrue(svc["up_graph"])
            self.assertTrue(svc["hires_graph"])
            self.assertEqual(svc["anf_graphs"], list(npu.ANF_FAMILIES))

            # User-space wpack only (custom user_graph_dir & user_lib_dir, non-existent graph_dir)
            u_root = os.path.join(td, "user_npu")
            u_graphs = os.path.join(u_root, "graphs")
            u_packs = os.path.join(u_root, "packs")
            u_lib = os.path.join(u_root, "lib")
            os.makedirs(u_graphs, exist_ok=True)
            os.makedirs(u_packs, exist_ok=True)
            os.makedirs(u_lib, exist_ok=True)
            for name in ("fsr4.wpack", "anf.wpack"):
                with open(os.path.join(u_packs, name), "wb") as f:
                    f.write(b"VWP2")
            with open(os.path.join(u_lib, npu.QNN_LIB), "wb") as f:
                f.write(b"ELF")

            usvc = npu.Npu(
                assets,
                home,
                settings,
                log=lambda *a: None,
                proc_net_unix=proc_unix,
                systemctl=lambda u: "inactive",
                graph_dir=os.path.join(td, "missing_sysext"),
                cdsp_nodes=(proc_unix,),
                user_graph_dir=u_graphs,
                user_lib_dir=u_lib,
                user_systemctl=lambda u: "active",
            ).service(fresh=True)
            self.assertTrue(usvc["installed"])
            self.assertEqual(usvc["install_mode"], "user")
            self.assertEqual(usvc["unit_state"], "active")
            self.assertTrue(usvc["qnn"])
            self.assertTrue(usvc["sizes_graph"])
            self.assertEqual(usvc["anf_graphs"], list(npu.ANF_FAMILIES))

    def test_npu_extra_detects_sr_and_fg_wpacks(self):
        with tempfile.TemporaryDirectory() as td:
            assets = os.path.join(td, "assets")
            home = os.path.join(td, "home")
            settings = os.path.join(td, "settings")
            proc_unix = os.path.join(td, "unix")
            gdir = os.path.join(td, "sysext")
            pdir = os.path.join(gdir, "packs")
            os.makedirs(assets, exist_ok=True)
            os.makedirs(home, exist_ok=True)
            os.makedirs(settings, exist_ok=True)
            os.makedirs(pdir, exist_ok=True)
            with open(proc_unix, "w", encoding="utf-8") as f:
                f.write("Num RefCount Protocol Flags Type St Inode Path\n")

            ex = npu_extra.NpuExtra(
                assets, home, settings, log=lambda *a: None,
                proc_net_unix=proc_unix, graph_dir=gdir, service_ok=lambda: True,
            )
            self.assertFalse(ex.sr_installed())
            self.assertFalse(ex.sr_cunny_installed())
            self.assertFalse(ex.sr_cunny_hq_installed())
            self.assertFalse(ex.fg_installed())

            for fn in ("sr.wpack", "fg.wpack"):
                with open(os.path.join(pdir, fn), "wb") as f:
                    f.write(b"VWP2")

            self.assertTrue(ex.sr_installed())
            self.assertTrue(ex.sr_cunny_installed())
            self.assertTrue(ex.sr_cunny_hq_installed())
            self.assertTrue(ex.sr_ultra_installed())
            self.assertTrue(ex.fg_installed())

    def test_render_user_service_wpack_vs_legacy(self):
        with tempfile.TemporaryDirectory() as td:
            settings = os.path.join(td, "settings")
            home = os.path.join(td, "home")
            up = npu_updater.NpuUpdater(settings, home=home, log=lambda *a: None)

            # Legacy mode (graphs/*.bin only, no packs/)
            leg_dir = os.path.join(td, "legacy_npu")
            os.makedirs(os.path.join(leg_dir, "graphs"), exist_ok=True)
            with open(os.path.join(leg_dir, "graphs", "nf4_k1h.bin"), "wb") as f:
                f.write(b"BIN")
            unit_leg = up._render_user_service(leg_dir)
            self.assertNotIn("--wpack-dir", unit_leg)
            self.assertNotIn("%C/vela-npu", unit_leg)

            # Wpack mode (packs/*.wpack + graphs.list)
            wp_dir = os.path.join(td, "wpack_npu")
            os.makedirs(os.path.join(wp_dir, "packs"), exist_ok=True)
            os.makedirs(os.path.join(wp_dir, "graphs"), exist_ok=True)
            with open(os.path.join(wp_dir, "packs", "fsr4.wpack"), "wb") as f:
                f.write(b"VWP2")
            with open(os.path.join(wp_dir, "graphs.list"), "w", encoding="utf-8") as f:
                f.write("nf4_k1h\ncunny_m2x_540_d2s2\n")
            unit_wp = up._render_user_service(wp_dir)
            self.assertIn("ExecStartPre=/usr/bin/mkdir -p %C/vela-npu", unit_wp)
            self.assertIn(f"--wpack-dir {os.path.join(wp_dir, 'packs')}", unit_wp)
            self.assertIn("--cache-dir %C/vela-npu", unit_wp)
            self.assertIn(f"--compiler-bin {os.path.join(wp_dir, 'bin', 'vela-npu-compile')}", unit_wp)
            self.assertIn("--graphs nf4_k1h,cunny_m2x_540_d2s2", unit_wp)


if __name__ == "__main__":
    unittest.main()
