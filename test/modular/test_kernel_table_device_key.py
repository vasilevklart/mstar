"""``device_key``: an AMD GPU passed through SR-IOV reads the bare GPU's table, and one that
libdrm can't name reads its table by PCI id."""

from types import SimpleNamespace

import pytest
import torch

from mstar.kernels import table


def _fake_platform(monkeypatch, rocm: bool) -> None:
    from mstar import platforms

    platform = SimpleNamespace(
        is_rocm=lambda: rocm, is_cuda=lambda: not rocm, arch=lambda device=None: "gfx942" if rocm else None,
    )
    monkeypatch.setattr(platforms, "resolve_platform", lambda: platform)


@pytest.mark.parametrize(("gpu", "rocm", "expected"), [
    ("AMD Instinct MI325X VF", True, "AMD Instinct MI325X"),
    ("AMD Instinct MI325X", True, "AMD Instinct MI325X"),
    ("AMD Instinct MI300X VF", True, "AMD Instinct MI300X"),
    # only AMD names drop the suffix
    ("Some GPU VF", False, "Some GPU VF"),
])
def test_a_virtual_function_reads_its_gpus_table(monkeypatch, gpu, rocm, expected):
    _fake_platform(monkeypatch, rocm)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device=None: gpu)
    key = table.device_key(0)
    assert key.name == expected
    assert key.stems()[0] == table.file_stem(expected)


@pytest.mark.parametrize(("pci_id", "expected"), [
    (0x74B9, "AMD Instinct MI325X"),  # the DigitalOcean MI325X: a VF libdrm 2.4.12x can't name
    (0x74A5, "AMD Instinct MI325X"),
    (0x74B5, "AMD Instinct MI300X"),
    (0x74A1, "AMD Instinct MI300X"),
    # an id no table is tuned for, or one sysfs doesn't give, keeps libdrm's name
    (0x1234, "AMD Radeon Graphics"),
    (None, "AMD Radeon Graphics"),
])
def test_an_unnamed_amd_gpu_reads_its_table_by_pci_id(monkeypatch, pci_id, expected):
    """Under libdrm's name, which every AMD GPU it can't name shares, a GPU reads only its
    architecture's file."""
    _fake_platform(monkeypatch, True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device=None: "AMD Radeon Graphics")
    monkeypatch.setattr(table, "_amd_pci_device_id", lambda device: pci_id)
    key = table.device_key(0)
    assert key.name == expected
    named = expected != table.AMD_UNNAMED
    assert key.stems() == ((table.file_stem(expected),) if named else ()) + ("gfx942",)


def test_no_lookup_reads_a_table_under_libdrms_fallback_name(tmp_path):
    """One left in MSTAR_KERNEL_TABLES by an older sweep would configure every AMD GPU libdrm can't
    name; the GPU's architecture's file is still read."""
    files = list(table.candidate_files("moe_gemm", table.DeviceKey(table.AMD_UNNAMED, "gfx942"), (tmp_path,)))
    assert files == [tmp_path / "moe_gemm" / "gfx942.json"]


def test_hip_gives_the_pci_address_its_function_included(tmp_path, monkeypatch):
    """Asked of the one HIP runtime mapped into the process. torch's properties have no function,
    so a GPU at function 1 would read function 0's id."""
    maps = tmp_path / "maps"
    maps.write_text("7f00-7f01 r-xp 0 08:01 1 /opt/torch/lib/libamdhip64.so\n"
                    "7f01-7f02 r--p 0 08:01 1 /opt/torch/lib/libamdhip64.so\n7f02-7f03 r-xp 0 08:01 2 /lib/libc.so.6\n")
    opened = []

    class Hip:
        def __init__(self, path):
            opened.append(path)

        def hipDeviceGetPCIBusId(self, buffer, size, device):  # noqa: N802 - HIP's name
            if device != 1:
                return 101  # hipErrorInvalidDevice
            buffer.value = b"0000:83:00.1"
            return 0

    monkeypatch.setattr(table.ctypes, "CDLL", Hip)
    assert table._hip_pci_address(1, str(maps)) == "0000:83:00.1"
    assert opened == ["/opt/torch/lib/libamdhip64.so"]
    assert table._hip_pci_address(0, str(maps)) is None
    # no HIP runtime mapped, or two of them: which one torch uses is unknown
    maps.write_text("7f02-7f03 r-xp 0 08:01 2 /lib/libc.so.6\n")
    assert table._hip_pci_address(1, str(maps)) is None
    maps.write_text("7f00-7f01 r-xp 0 08:01 1 /opt/torch/lib/libamdhip64.so\n"
                    "7f02-7f03 r-xp 0 08:01 3 /opt/rocm/lib/libamdhip64.so.7\n")
    assert table._hip_pci_address(1, str(maps)) is None
    assert table._hip_pci_address(1, str(tmp_path / "absent")) is None


def test_the_pci_id_comes_from_sysfs_at_the_devices_address(monkeypatch, tmp_path):
    """The address HIP gives, function included."""
    monkeypatch.setattr(table, "_hip_pci_address", {0: "0000:83:00.1"}.get)
    opened = []
    real_path = table.Path

    def fake_path(p):
        opened.append(str(p))
        return real_path(tmp_path / "device")

    (tmp_path / "device").write_text("0x74b9\n")
    monkeypatch.setattr(table, "Path", fake_path)
    assert table._amd_pci_device_id(0) == 0x74B9
    assert opened == ["/sys/bus/pci/devices/0000:83:00.1/device"]
    (tmp_path / "device").unlink()
    assert table._amd_pci_device_id(0) is None
    assert table._amd_pci_device_id(1) is None  # no address: HIP doesn't say
