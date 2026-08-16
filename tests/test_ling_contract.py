from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import FrozenInstanceError, fields, replace
from pathlib import Path
from types import MappingProxyType

import pytest

from ling_contract import (
    Provenance,
    TeacherArtifactInventory,
    RunContext,
    TrainingCursor,
    build_teacher_artifact_inventory,
    build_provenance,
    load_config,
    resolved_config_payload,
    validate_runtime,
)


CONFIG_PATH = Path("configs/ling_router_distillation.json")

TEACHER_METADATA_FILES = (
    ".gitattributes",
    "README.md",
    "chat_template.jinja",
    "config.json",
    "configuration_bailing_moe_v3.py",
    "conversion_manifest.json",
    "conversion_state.json",
    "generation_config.json",
    "model.safetensors.index.json",
    "modeling_bailing_moe_v3.py",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
)
TEACHER_SHARDS = tuple(
    f"model-{index:05d}-of-00032.safetensors" for index in range(32)
)
TEACHER_REVISION = "94219734724fb6be94c2d5574333b499cf8cb632"
TOKENIZER_REVISION = TEACHER_REVISION
CUDA_RPM_SHA256 = {
    "cccl-13-3-13.3.3.4.1-1.x86_64.rpm": "0df9394fb732843df3591da2ff5dd63f2a55ebc2894166d01d6be06c5ccfb362",
    "cuda-compiler-13-3-13.3.1-1.x86_64.rpm": "1be93af1bbb6f21bc276ba7c559e9036fd5eeb302742c9684cf67cf01e776407",
    "cuda-crt-13-3-13.3.73-1.x86_64.rpm": "1952c8f88e3db2637f026821fee509d154f521e190375062b4b9a436fd45081b",
    "cuda-ctadvisor-13-3-13.3.33-1.x86_64.rpm": "195fa1d54fc28654afd517c336943b2c85a4eb017005e7006415f49a13c3f478",
    "cuda-cudart-13-3-13.3.29-1.x86_64.rpm": "97f82e2dc23f0d302f165d5dd3cca9344caa0ba4dbb8ecf26a58dfefdfe02fbb",
    "cuda-cudart-devel-13-3-13.3.29-1.x86_64.rpm": "5c2b5db3ed1eb67488b670233b64cd1828e52670b92d9180ed7186066f5b07d8",
    "cuda-culibos-devel-13-3-13.3.33-1.x86_64.rpm": "5346a47139021abfc41df7dc972efe25ae15b7046166bc5c6e9dabb58ee67cea",
    "cuda-cuobjdump-13-3-13.3.73-1.x86_64.rpm": "f9afb3fdbd1a181fb51e1c229bb66c6d993d51c71609b2f10d2c36c994d0286f",
    "cuda-cuxxfilt-13-3-13.3.29-1.x86_64.rpm": "f729bd7b13d12afec9b0b99c3c93b11661ef49f12f377e035df35946520caf7a",
    "cuda-minimal-build-13-3-13.3.1-1.x86_64.rpm": "35f1f1fc70dce2e36e72f7cd3da9e3eccae9d2454159fdd806da0759d1572bfb",
    "cuda-nvcc-13-3-13.3.73-1.x86_64.rpm": "7ed9896f0d92b0f7bf1c2ab5838e67642f0e8031e46a4b618b5007b43d38446e",
    "cuda-nvprune-13-3-13.3.29-1.x86_64.rpm": "dc7764ab99bde14cba2cfdd443020f21ede76739ce17b7c960171d5bee647a3f",
    "cuda-profiler-api-13-3-13.3.27-1.x86_64.rpm": "aa5fe4f55ff4df24707de206b4235b29ae9a862f29ee8f57abf67e9bb51deba6",
    "cuda-tileiras-13-3-13.3.36-1.x86_64.rpm": "618c2170859f0ec6917e046039e0cd5d876be1e0522a822223cfebbac66a7c1c",
    "cuda-toolkit-13-3-config-common-13.3.29-1.noarch.rpm": "04322651f65094352d3097e93d065319c215e086252a8a4522fcb356e1f04e75",
    "cuda-toolkit-13-config-common-13.3.29-1.noarch.rpm": "082ab83410b172d2ded20f6be12783ccc0cad13e9e3dc80f075f52fd3e74ab58",
    "cuda-toolkit-config-common-13.3.29-1.noarch.rpm": "dd5dcba8554d72d65fe9f7099bd2d5fe966e5d1ab6c30d7022bd0ce8a74c56b9",
    "libnvptxcompiler-13-3-13.3.73-1.x86_64.rpm": "e545a14ae9b65450cb2936957907236d968d42a89f61a95b774f013848c0641a",
    "libnvvm-13-3-13.3.73-1.x86_64.rpm": "da0c1cb9ffabf37ceb476ea7b1d004c23c6c6fcd241226c1c35a63307f84c183",
}


def _payload() -> dict[str, object]:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def test_resolved_config_payload_round_trips_canonical_source_json() -> None:
    assert resolved_config_payload(load_config(CONFIG_PATH)) == _payload()


def _write_payload(tmp_path: Path, payload: dict[str, object]) -> Path:
    changed = tmp_path / "changed.json"
    changed.write_text(json.dumps(payload), encoding="utf-8")
    return changed


def _teacher_fixture(tmp_path: Path) -> Path:
    teacher = tmp_path / "teacher"
    teacher.mkdir()
    for name in TEACHER_METADATA_FILES:
        if name != "model.safetensors.index.json":
            (teacher / name).write_bytes(f"fixture:{name}\n".encode("utf-8"))
    for index, name in enumerate(TEACHER_SHARDS):
        (teacher / name).write_bytes(f"shard:{index:02d}\n".encode("ascii"))
    index_payload = {
        "metadata": {"total_size": 32 * 9},
        "weight_map": {
            f"model.layer.{index}.weight": name
            for index, name in enumerate(TEACHER_SHARDS)
        },
    }
    (teacher / "model.safetensors.index.json").write_text(
        json.dumps(index_payload, sort_keys=True),
        encoding="utf-8",
    )
    download = teacher / ".cache" / "huggingface" / "download"
    download.mkdir(parents=True)
    for name in (*TEACHER_METADATA_FILES, *TEACHER_SHARDS):
        data = (teacher / name).read_bytes()
        if name in TEACHER_SHARDS:
            object_id = hashlib.sha256(data).hexdigest()
        else:
            object_id = hashlib.sha1(
                b"blob " + str(len(data)).encode("ascii") + b"\0" + data,
                usedforsecurity=False,
            ).hexdigest()
        (download / f"{name}.metadata").write_text(
            f"{TEACHER_REVISION}\n{object_id}\n0\n",
            encoding="utf-8",
        )
    return teacher


def _build_teacher_inventory(teacher: Path) -> TeacherArtifactInventory:
    return build_teacher_artifact_inventory(
        teacher,
        teacher_revision=TEACHER_REVISION,
        tokenizer_revision=TOKENIZER_REVISION,
    )


def _config_with_teacher_path(teacher: Path):
    cfg = load_config(CONFIG_PATH)
    return replace(cfg, teacher=replace(cfg.teacher, path=teacher))


def test_teacher_inventory_binds_complete_deterministic_file_set(
    tmp_path: Path,
) -> None:
    teacher = _teacher_fixture(tmp_path)

    inventory = _build_teacher_inventory(teacher)

    assert isinstance(inventory, TeacherArtifactInventory)
    assert tuple(record.path for record in inventory.files) == tuple(
        sorted((*TEACHER_METADATA_FILES, *TEACHER_SHARDS))
    )
    config_bytes = b"fixture:config.json\n"
    config_record = next(
        record for record in inventory.files if record.path == "config.json"
    )
    assert config_record.size == len(config_bytes)
    assert config_record.sha256 == hashlib.sha256(config_bytes).hexdigest()
    assert len(inventory.digest) == 64


def test_teacher_inventory_accepts_the_real_root_cache_directory() -> None:
    teacher = Path("/mnt/s8t/lm_studio/models/Ling-3.0-tiny-fp8")
    assert (teacher / ".cache").is_dir()

    inventory = _build_teacher_inventory(teacher)

    assert tuple(record.path for record in inventory.files) == tuple(
        sorted((*TEACHER_METADATA_FILES, *TEACHER_SHARDS))
    )
    assert ".cache" not in {record.path for record in inventory.files}


@pytest.mark.parametrize("cache_kind", ("file", "symlink"))
def test_teacher_inventory_rejects_an_unsafe_root_cache_entry(
    tmp_path: Path,
    cache_kind: str,
) -> None:
    teacher = _teacher_fixture(tmp_path)
    shutil.rmtree(teacher / ".cache")
    if cache_kind == "file":
        (teacher / ".cache").write_bytes(b"unsafe")
    elif cache_kind == "symlink":
        (teacher / ".cache").symlink_to(tmp_path, target_is_directory=True)
    else:
        raise AssertionError(f"unknown cache kind: {cache_kind}")

    with pytest.raises(RuntimeError, match="teacher artifact.*cache"):
        _build_teacher_inventory(teacher)


@pytest.mark.parametrize("drift", ("missing", "extra", "index"))
def test_teacher_inventory_rejects_missing_extra_and_index_shard_drift(
    tmp_path: Path,
    drift: str,
) -> None:
    teacher = _teacher_fixture(tmp_path)
    if drift == "missing":
        (teacher / "tokenizer.json").unlink()
    elif drift == "extra":
        (teacher / "unexpected.bin").write_bytes(b"unexpected")
    elif drift == "index":
        payload = json.loads(
            (teacher / "model.safetensors.index.json").read_text(encoding="utf-8")
        )
        payload["weight_map"]["model.layer.0.weight"] = "wrong.safetensors"
        (teacher / "model.safetensors.index.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )
    else:
        raise AssertionError(f"unknown drift: {drift}")

    with pytest.raises(RuntimeError, match="teacher artifact|shard"):
        _build_teacher_inventory(teacher)


def test_teacher_inventory_rejects_teacher_tokenizer_revision_disagreement(
    tmp_path: Path,
) -> None:
    teacher = _teacher_fixture(tmp_path)

    with pytest.raises(RuntimeError, match="teacher/tokenizer revision mismatch"):
        build_teacher_artifact_inventory(
            teacher,
            teacher_revision=TEACHER_REVISION,
            tokenizer_revision="1" * 40,
        )


@pytest.mark.parametrize(
    "drift",
    ("missing", "extra", "revision", "git_object", "lfs_object"),
)
def test_teacher_inventory_rejects_download_metadata_drift(
    tmp_path: Path,
    drift: str,
) -> None:
    teacher = _teacher_fixture(tmp_path)
    download = teacher / ".cache" / "huggingface" / "download"
    if drift == "missing":
        (download / "config.json.metadata").unlink()
    elif drift == "extra":
        (download / "unexpected.bin.metadata").write_text(
            f"{TEACHER_REVISION}\n{'0' * 64}\n0\n",
            encoding="utf-8",
        )
    elif drift == "revision":
        metadata_path = download / "config.json.metadata"
        lines = metadata_path.read_text(encoding="utf-8").splitlines()
        metadata_path.write_text(
            "\n".join(("1" * 40, *lines[1:])) + "\n",
            encoding="utf-8",
        )
    elif drift == "git_object":
        metadata_path = download / "config.json.metadata"
        lines = metadata_path.read_text(encoding="utf-8").splitlines()
        metadata_path.write_text(
            "\n".join((lines[0], "0" * 40, *lines[2:])) + "\n",
            encoding="utf-8",
        )
    elif drift == "lfs_object":
        metadata_path = download / f"{TEACHER_SHARDS[0]}.metadata"
        lines = metadata_path.read_text(encoding="utf-8").splitlines()
        metadata_path.write_text(
            "\n".join((lines[0], "0" * 64, *lines[2:])) + "\n",
            encoding="utf-8",
        )
    else:
        raise AssertionError(f"unknown metadata drift: {drift}")

    with pytest.raises(RuntimeError, match="teacher artifact metadata"):
        _build_teacher_inventory(teacher)


@pytest.mark.parametrize("unsafe_kind", ("symlink", "directory", "hardlink"))
def test_teacher_inventory_rejects_unsafe_download_metadata_file(
    tmp_path: Path,
    unsafe_kind: str,
) -> None:
    teacher = _teacher_fixture(tmp_path)
    metadata_path = (
        teacher / ".cache" / "huggingface" / "download" / "config.json.metadata"
    )
    if unsafe_kind == "symlink":
        metadata_path.unlink()
        metadata_path.symlink_to("tokenizer.json.metadata")
    elif unsafe_kind == "directory":
        metadata_path.unlink()
        metadata_path.mkdir()
    elif unsafe_kind == "hardlink":
        os.link(metadata_path, tmp_path / "metadata-hardlink-alias")
    else:
        raise AssertionError(f"unknown unsafe metadata kind: {unsafe_kind}")

    with pytest.raises(RuntimeError, match="teacher artifact metadata.*unsafe"):
        _build_teacher_inventory(teacher)


def test_teacher_inventory_rejects_symlinked_download_cache_ancestor(
    tmp_path: Path,
) -> None:
    teacher = _teacher_fixture(tmp_path)
    huggingface = teacher / ".cache" / "huggingface"
    external = tmp_path / "external-huggingface-cache"
    huggingface.rename(external)
    huggingface.symlink_to(external, target_is_directory=True)

    with pytest.raises(RuntimeError, match="teacher artifact metadata cache.*unsafe"):
        _build_teacher_inventory(teacher)


def test_build_provenance_rejects_single_teacher_artifact_byte_drift(
    tmp_path: Path,
) -> None:
    teacher = _teacher_fixture(tmp_path)
    cfg = _config_with_teacher_path(teacher)
    build_provenance(cfg)

    tokenizer = teacher / "tokenizer.json"
    tokenizer.write_bytes(tokenizer.read_bytes() + b" ")

    with pytest.raises(RuntimeError, match="metadata object identity drift"):
        build_provenance(cfg)


def test_provenance_rejects_a_well_formed_but_forged_digest() -> None:
    payload = {"artifact": {"path": "config.json", "size": 7}}
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    valid_digest = hashlib.sha256(encoded).hexdigest()

    provenance = Provenance(payload=payload, digest=valid_digest)
    assert provenance.digest == valid_digest
    with pytest.raises(RuntimeError, match="digest mismatch"):
        Provenance(payload=payload, digest="0" * 64)


def test_loader_returns_the_exact_canonical_contract() -> None:
    cfg = load_config(CONFIG_PATH)

    assert cfg.teacher.path == Path(
        "/mnt/s8t/lm_studio/models/Ling-3.0-tiny-fp8"
    )
    assert cfg.teacher.revision == "94219734724fb6be94c2d5574333b499cf8cb632"
    assert tuple(cfg.teacher.tap_layers) == tuple(range(2, 25, 2))
    assert cfg.teacher.final_sentinel == 25
    assert (cfg.teacher.hidden_size, cfg.teacher.vocab_size) == (1536, 157184)
    assert cfg.student.layers == 12
    assert tuple(cfg.student.attention_sources) == (
        2,
        3,
        6,
        8,
        10,
        11,
        14,
        16,
        18,
        19,
        22,
        24,
    )
    assert tuple(cfg.student.ffn_sources) == tuple(range(2, 25, 2))
    assert tuple(cfg.student.attention_pattern) == (
        "KDA",
        "KDA",
        "KDA",
        "MLA",
    ) * 3
    assert cfg.student.max_context == 131_072
    assert cfg.tokenizer.eog_token_id == 156_895
    assert cfg.tokenizer.enable_thinking is False
    assert cfg.optimizer.peak_lr == 3e-4
    assert tuple(cfg.optimizer.betas) == (0.9, 0.95)
    assert cfg.optimizer.eps == 1e-8
    assert cfg.optimizer.weight_decay == 0.01
    assert cfg.optimizer.grad_clip == 1.0
    assert cfg.optimizer.moment_dtype == "bfloat16"
    assert cfg.schedule.epochs == 2
    assert cfg.schedule.short_tokens == 8_192
    assert cfg.schedule.valid_tokens_per_step == 131_072
    assert cfg.schedule.census_sample_rows == 4_096
    assert cfg.schedule.warmup_fraction == 0.02
    assert cfg.schedule.final_lr_fraction == 0.1
    assert cfg.schedule.checkpoint_interval_tokens == 10_000_000
    assert cfg.schedule.phase2_ratio_denominator == 6
    assert cfg.paths.output_root == Path(
        "/mnt/s8t/scratch-up-llm/playground/runs/ling-router-distill"
    )
    assert cfg.runtime.torch == "2.13.0+cu130"
    assert cfg.runtime.torch_cuda == "13.0"
    assert cfg.runtime.cuda_toolkit_version == "13.3"
    assert cfg.runtime.cuda_nvcc_version == "13.3.73"
    cuda_toolchain_root = Path(
        "/mnt/s8t/scratch-up-llm/playground/cache/toolchains/cuda-13.3.73"
    )
    assert cfg.runtime.cuda_toolchain_root == cuda_toolchain_root
    assert cfg.runtime.cuda_toolkit_home == (
        cuda_toolchain_root / "usr/local/cuda-13.3"
    )
    assert (
        cfg.runtime.cuda_toolchain_inventory_digest
        == "0d19581c67cc4f299db155f9304e46cad40690a362a17e0581a0cc7dbeb6c36d"
    )
    assert cfg.runtime.cuda_toolchain_file_count == 2_195
    assert cfg.runtime.cuda_toolchain_total_size == 653_163_382
    assert cfg.runtime.cuda_toolchain_symlink_count == 6
    assert dict(cfg.runtime.cuda_toolchain_signing_key) == {
        "filename": "73CD9B30.pub",
        "url": (
            "https://developer.download.nvidia.com/compute/cuda/repos/"
            "fedora44/x86_64/73CD9B30.pub"
        ),
        "sha256": (
            "9221458f62030a18d5a28eecf44496016ff9c11548492ac2ce428f75c7513cab"
        ),
        "fingerprint": "129994480ec63d2789bc98e490dfed2f73cd9b30",
        "rpm_key_id": "90dfed2f73cd9b30",
    }
    assert len(cfg.runtime.cuda_toolchain_rpms) == 19
    assert cfg.runtime.cuda_toolchain_rpms["cuda-nvcc-13-3"]["filename"] == (
        "cuda-nvcc-13-3-13.3.73-1.x86_64.rpm"
    )
    assert cfg.runtime.cuda_toolchain_rpms["cuda-nvcc-13-3"]["sha256"] == (
        "7ed9896f0d92b0f7bf1c2ab5838e67642f0e8031e46a4b618b5007b43d38446e"
    )
    toolchain_root = Path(
        "/mnt/s8t/scratch-up-llm/playground/cache/toolchains/gcc15-15.3.1"
    )
    assert cfg.runtime.host_toolchain_root == toolchain_root
    assert cfg.runtime.host_c_compiler == toolchain_root / "usr/bin/gcc-15"
    assert cfg.runtime.host_cxx_compiler == toolchain_root / "usr/bin/g++-15"
    assert cfg.runtime.host_compiler_version == "15.3.1"
    assert cfg.runtime.cuda_max_host_compiler_major == 15
    assert (
        cfg.runtime.host_toolchain_inventory_digest
        == "f3af3fa4194d942e7d95ac05517297ff50c0c44015832bc8b7bf9a0f8315cd76"
    )
    assert cfg.runtime.host_toolchain_file_count == 1_118
    assert cfg.runtime.host_toolchain_total_size == 352_652_585
    assert cfg.runtime.host_toolchain_symlink_count == 30
    assert (
        cfg.runtime.host_toolchain_signing_fingerprint
        == "36f612dcf27f7d1a48a835e4dbfcf71c6d9f90a6"
    )
    assert dict(cfg.runtime.host_toolchain_rpms) == {
        "gcc15": {
            "filename": "gcc15-15.3.1-1.fc44.x86_64.rpm",
            "url": (
                "https://kojipkgs.fedoraproject.org/packages/gcc15/15.3.1/"
                "1.fc44/x86_64/gcc15-15.3.1-1.fc44.x86_64.rpm"
            ),
            "sha256": (
                "cd6c958ff06a3b6c687f7cf28c597891617b7ba40d42cac0e321663be322b360"
            ),
        },
        "gcc15-c++": {
            "filename": "gcc15-c++-15.3.1-1.fc44.x86_64.rpm",
            "url": (
                "https://kojipkgs.fedoraproject.org/packages/gcc15/15.3.1/"
                "1.fc44/x86_64/gcc15-c++-15.3.1-1.fc44.x86_64.rpm"
            ),
            "sha256": (
                "3429e00cd34573dcd1ade65fd8b9d220422cb413a2caa2792a1fc91447c9848d"
            ),
        },
    }
    assert cfg.runtime.xformers_cuda_arch_list == "8.9"
    assert cfg.runtime.transformers == "5.15.0"
    assert cfg.runtime.triton == "3.7.1"
    assert cfg.runtime.fla_core == "0.5.1"
    assert cfg.runtime.fla_core_wheel == "fla_core-0.5.1-py3-none-any.whl"
    assert cfg.runtime.fla_core_url == (
        "https://files.pythonhosted.org/packages/ce/78/"
        "a55ee7a62515dcb9220770dd99dfe59ac6599da8af84ad1d20f9f407df4d/"
        "fla_core-0.5.1-py3-none-any.whl"
    )
    assert (
        cfg.runtime.fla_core_sha256
        == "02150d34aa1e37f6b8ed9b2feec5d29af93680573e5077ed981238179c11fb06"
    )
    assert cfg.runtime.xformers == "0.0.35"
    assert (
        cfg.runtime.xformers_commit
        == "03b91d7d9ff295ae68a320e2e733dd6c2ef8f342"
    )
    assert (
        cfg.runtime.xformers_source_sha256
        == "685e57c23111cfec622f3297f2cba10308496fd513bda46813159309cfc667fb"
    )
    assert dict(cfg.runtime.xformers_submodules) == {
        "third_party/composable_kernel_tiled": (
            "50fad035248b154cdfa4505cf5de7465ce146149"
        ),
        "third_party/cutlass": "8afb19d9047afc26816a046059afe66763e68aa5",
    }
    assert cfg.runtime.vllm_source == Path(
        "/mnt/s8t/scratch-up-llm/playground/cache/vllm-ling-v3"
    )
    assert cfg.runtime.vllm_commit == "ba1cdcfcf05f581d1f58cc911644fed62317c8c6"
    assert cfg.runtime.runtime_receipt == Path("ling-runtime.json")
    assert cfg.runtime.flashinfer == "0.6.16.post4"
    assert cfg.runtime.apache_tvm_ffi == "0.1.11"
    assert cfg.runtime.tilelang == "0.1.12"
    assert cfg.runtime.nvidia_cutlass_dsl == "4.6.0"
    assert cfg.runtime.nvidia_cutlass_dsl_libs_base == "4.6.0"
    assert cfg.runtime.nvidia_cutlass_dsl_libs_core == "4.6.0"
    assert cfg.runtime.nvidia_cutlass_dsl_libs_cu12 == "4.6.0"
    assert cfg.runtime.nvidia_cutlass_dsl_libs_cu13 == "4.6.0"
    assert cfg.runtime.protobuf == "6.33.6"
    assert cfg.runtime.packaging == "25.0"
    assert cfg.runtime.pillow == "11.3.0"
    assert cfg.runtime.fsspec == "2025.3.0"
    assert cfg.runtime.safetensors == "0.8.0"
    assert cfg.runtime.pyarrow == "24.0.0"
    assert cfg.runtime.tensorboard == "2.20.0"
    assert cfg.runtime.pytest == "8.4.2"
    assert cfg.observability.schema_version == 1
    assert tuple(cfg.observability.hardware_peaks) == (
        "GPU-68f45340-aaf9-4e8d-117c-b3f081c3981a",
        "GPU-08efc851-3af7-db20-e287-24763d6d2e34",
        "GPU-a0614648-4da7-b87c-08cf-b1d9f91ba1b9",
    )
    first_5070_uuid = "GPU-68f45340-aaf9-4e8d-117c-b3f081c3981a"
    assert tuple(cfg.observability.hardware_peaks[first_5070_uuid]) == (
        "fp8_e4m3_fp32_accumulate",
        "bfloat16_fp32_accumulate",
    )
    first_5070_peak = cfg.observability.hardware_peak(
        first_5070_uuid,
        "fp8_e4m3_fp32_accumulate",
    )
    assert first_5070_peak.gpu_name == "NVIDIA GeForce RTX 5070 Ti"
    assert first_5070_peak.precision == "fp8_e4m3_fp32_accumulate"
    assert first_5070_peak.dense_peak_flop_s == 175_800_000_000_000
    assert first_5070_peak.verified is True
    assert first_5070_peak.peak_basis == "dense_non_sparsity"
    assert first_5070_peak.unit == "FLOP/s"
    assert first_5070_peak.source_sha256 == (
        "906ff2a409d7a7e4cbc56f5d3a179d574120d19aaba99520670e1a0c064595fa"
    )
    first_5070_bf16_peak = cfg.observability.hardware_peak(
        first_5070_uuid,
        "bfloat16_fp32_accumulate",
    )
    assert first_5070_bf16_peak.dense_peak_flop_s == 87_900_000_000_000
    ada_peak = cfg.observability.hardware_peak(
        "GPU-a0614648-4da7-b87c-08cf-b1d9f91ba1b9",
        "bfloat16_fp32_accumulate",
    )
    assert ada_peak.gpu_name == "NVIDIA RTX 6000 Ada Generation"
    assert ada_peak.precision == "bfloat16_fp32_accumulate"
    assert ada_peak.verified is True
    assert ada_peak.dense_peak_flop_s == 364_200_000_000_000
    assert ada_peak.source_sha256 == (
        "a1f178f3362fbe6690d1c092e8d44898626f5ad9f502e330cf9665fd909939ef"
    )
    assert "Appendix A" in ada_peak.verification_note
    with pytest.raises(RuntimeError, match="hardware peak.*precision"):
        cfg.observability.hardware_peak(
            first_5070_uuid,
            "fp8_e4m3_fp16_accumulate",
        )
    with pytest.raises(RuntimeError, match="hardware peak.*device UUID"):
        cfg.observability.hardware_peak(
            "GPU-00000000-0000-0000-0000-000000000000",
            "bfloat16_fp32_accumulate",
        )
    assert cfg.policy.allow_fallback is False


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (
            lambda peak: peak.update({"source_sha256": ""}),
            "hardware peak",
        ),
        (
            lambda peak: peak.update({"unit": "AI TOPS"}),
            "hardware peak",
        ),
        (
            lambda peak: peak.update({"peak_basis": "sparse"}),
            "hardware peak",
        ),
        (
            lambda peak: peak.update({"verified": False}),
            "hardware peak",
        ),
    ],
)
def test_loader_rejects_5070_peak_receipt_drift(
    tmp_path: Path,
    mutation: object,
    message: str,
) -> None:
    payload = _payload()
    peak = payload["observability"]["hardware_peaks"][  # type: ignore[index]
        "GPU-68f45340-aaf9-4e8d-117c-b3f081c3981a"
    ]["fp8_e4m3_fp32_accumulate"]
    mutation(peak)  # type: ignore[operator]

    with pytest.raises(RuntimeError, match=message):
        load_config(_write_payload(tmp_path, payload))


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda payload: payload.update({"unknown": True}), "unknown.*root"),
        (
            lambda payload: payload["teacher"].update({"revision": "wrong"}),
            "teacher revision",
        ),
        (
            lambda payload: payload["schedule"].update(
                {"phase2_ratio_denominator": 5}
            ),
            "phase 2 ratio",
        ),
        (
            lambda payload: payload["policy"].update({"allow_fallback": True}),
            "fallback",
        ),
        (
            lambda payload: payload["runtime"]["vllm_patch_preimages"].update(
                {"vllm/model_executor/models/bailing_moe_v3.py": "0" * 64}
            ),
            "patch preimage",
        ),
        (
            lambda payload: payload["runtime"].update(
                {"cuda_toolkit_version": "13.0"}
            ),
            "cuda_toolkit_version",
        ),
    ],
)
def test_loader_rejects_contract_drift(
    tmp_path: Path,
    mutation: object,
    message: str,
) -> None:
    payload = _payload()
    mutation(payload)  # type: ignore[operator]

    with pytest.raises(RuntimeError, match=message):
        load_config(_write_payload(tmp_path, payload))


def test_loader_rejects_unpublished_fla_core_0_5_2_artifact(
    tmp_path: Path,
) -> None:
    payload = _payload()
    payload["runtime"].update(
        {
            "fla_core": "0.5.2",
            "fla_core_wheel": "fla_core-0.5.2-py3-none-any.whl",
            "fla_core_url": (
                "https://github.com/fla-org/flash-linear-attention/releases/"
                "download/v0.5.2/fla_core-0.5.2-py3-none-any.whl"
            ),
            "fla_core_sha256": (
                "5e830c85bad3d0d34677f98ac7074d08687a3756f0f0499d95ceb96eb6920761"
            ),
        }
    )

    with pytest.raises(RuntimeError, match="runtime.fla_core"):
        load_config(_write_payload(tmp_path, payload))


def test_loader_rejects_wrong_depth_mapping(tmp_path: Path) -> None:
    payload = _payload()
    payload["student"]["attention_sources"][0] = 1

    with pytest.raises(RuntimeError, match="attention source mapping"):
        load_config(_write_payload(tmp_path, payload))


def test_public_run_state_is_immutable_and_has_exact_cursor_fields(
    tmp_path: Path,
) -> None:
    cfg = _config_with_teacher_path(_teacher_fixture(tmp_path))
    provenance = build_provenance(cfg)
    cursor = TrainingCursor(
        phase="phase1",
        epoch_index=0,
        physical_row=0,
        target_shard_index=0,
        global_eligible_tokens=0,
        phase_eligible_tokens=0,
        optimizer_steps=0,
    )
    context = RunContext(
        config=cfg,
        run_dir=cfg.paths.output_root,
        provenance=provenance,
    )

    assert tuple(field.name for field in fields(TrainingCursor)) == (
        "phase",
        "epoch_index",
        "physical_row",
        "target_shard_index",
        "global_eligible_tokens",
        "phase_eligible_tokens",
        "optimizer_steps",
    )
    assert isinstance(provenance.payload, MappingProxyType)
    assert context.run_dir == cfg.paths.output_root
    with pytest.raises(FrozenInstanceError):
        cursor.optimizer_steps = 1  # type: ignore[misc]
    with pytest.raises(TypeError):
        provenance.payload["unexpected"] = True  # type: ignore[index]


def test_build_provenance_is_deterministic_and_binds_the_runtime_contract(
    tmp_path: Path,
) -> None:
    cfg = _config_with_teacher_path(_teacher_fixture(tmp_path))

    first = build_provenance(cfg)
    second = build_provenance(cfg)

    assert first == second
    assert len(first.digest) == 64
    assert first.payload["teacher_model_revision"] == cfg.teacher.revision
    assert first.payload["tokenizer_revision"] == cfg.tokenizer.revision
    assert first.payload["vllm_commit"] == cfg.runtime.vllm_commit
    assert first.payload["host_compiler_snapshot"] == {
        "c_compiler": (
            "/mnt/s8t/scratch-up-llm/playground/cache/toolchains/"
            "gcc15-15.3.1/usr/bin/gcc-15"
        ),
        "c_version": "15.3.1",
        "cuda_max_supported_major": 15,
        "cxx_compiler": (
            "/mnt/s8t/scratch-up-llm/playground/cache/toolchains/"
            "gcc15-15.3.1/usr/bin/g++-15"
        ),
        "cxx_version": "15.3.1",
        "toolchain_root": (
            "/mnt/s8t/scratch-up-llm/playground/cache/toolchains/gcc15-15.3.1"
        ),
        "inventory_digest": (
            "f3af3fa4194d942e7d95ac05517297ff50c0c44015832bc8b7bf9a0f8315cd76"
        ),
        "inventory_file_count": 1_118,
        "inventory_total_size": 352_652_585,
        "inventory_symlink_count": 30,
        "source_rpm_sha256": {
            "gcc15-15.3.1-1.fc44.x86_64.rpm": (
                "cd6c958ff06a3b6c687f7cf28c597891617b7ba40d42cac0e321663be322b360"
            ),
            "gcc15-c++-15.3.1-1.fc44.x86_64.rpm": (
                "3429e00cd34573dcd1ade65fd8b9d220422cb413a2caa2792a1fc91447c9848d"
            ),
        },
    }
    assert first.payload["cuda_toolkit_snapshot"] == {
        "toolchain_root": (
            "/mnt/s8t/scratch-up-llm/playground/cache/toolchains/cuda-13.3.73"
        ),
        "cuda_toolkit_home": (
            "/mnt/s8t/scratch-up-llm/playground/cache/toolchains/"
            "cuda-13.3.73/usr/local/cuda-13.3"
        ),
        "nvcc_path": (
            "/mnt/s8t/scratch-up-llm/playground/cache/toolchains/"
            "cuda-13.3.73/usr/local/cuda-13.3/bin/nvcc"
        ),
        "release": "13.3",
        "version": "13.3.73",
        "inventory_digest": (
            "0d19581c67cc4f299db155f9304e46cad40690a362a17e0581a0cc7dbeb6c36d"
        ),
        "inventory_file_count": 2_195,
        "inventory_total_size": 653_163_382,
        "inventory_symlink_count": 6,
        "signing_key_sha256": (
            "9221458f62030a18d5a28eecf44496016ff9c11548492ac2ce428f75c7513cab"
        ),
        "signing_fingerprint": "129994480ec63d2789bc98e490dfed2f73cd9b30",
        "source_rpm_sha256": CUDA_RPM_SHA256,
    }
    assert first.payload["config_sha256"] != first.digest


def test_runtime_accepts_exact_versions_without_requiring_a_gpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    cfg = load_config(CONFIG_PATH)
    versions = {
        "transformers": "5.15.0",
        "triton": "3.7.1",
        "fla-core": "0.5.1",
        "xformers": "0.0.35",
        "safetensors": "0.8.0",
        "pyarrow": "24.0.0",
        "tensorboard": "2.20.0",
        "setuptools": "80.9.0",
        "pytest": "8.4.2",
        "flashinfer-python": "0.6.16.post4",
        "apache-tvm-ffi": "0.1.11",
        "tilelang": "0.1.12",
        "nvidia-cutlass-dsl": "4.6.0",
        "nvidia-cutlass-dsl-libs-base": "4.6.0",
        "nvidia-cutlass-dsl-libs-core": "4.6.0",
        "nvidia-cutlass-dsl-libs-cu12": "4.6.0",
        "nvidia-cutlass-dsl-libs-cu13": "4.6.0",
        "protobuf": "6.33.6",
        "packaging": "25.0",
        "pillow": "11.3.0",
        "fsspec": "2025.3.0",
    }
    monkeypatch.setattr(
        "ling_contract.metadata.version",
        lambda name: versions[name],
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    report = validate_runtime(cfg, require_cuda=False)

    assert report.python_version == "3.10.16"
    assert report.torch_version == "2.13.0+cu130"
    assert report.torch_cuda_version == "13.0"
    assert report.cuda_available is False
    assert dict(report.package_versions) == versions


def test_runtime_drift_is_fatal(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    cfg = load_config(CONFIG_PATH)
    monkeypatch.setattr(torch, "__version__", "wrong")

    with pytest.raises(RuntimeError, match="torch version"):
        validate_runtime(cfg, require_cuda=False)


def test_runtime_requires_cuda_when_requested(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    cfg = load_config(CONFIG_PATH)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(RuntimeError, match="CUDA"):
        validate_runtime(cfg, require_cuda=True)


def test_production_runtime_requires_the_atomic_installer_receipt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    cfg = _config_with_teacher_path(_teacher_fixture(tmp_path))
    cfg = replace(
        cfg,
        runtime=replace(cfg.runtime, runtime_receipt=tmp_path / "missing.json"),
    )
    versions = {
        "transformers": "5.15.0",
        "triton": "3.7.1",
        "fla-core": "0.5.1",
        "xformers": "0.0.35",
        "safetensors": "0.8.0",
        "pyarrow": "24.0.0",
        "tensorboard": "2.20.0",
        "setuptools": "80.9.0",
        "pytest": "8.4.2",
        "flashinfer-python": "0.6.16.post4",
        "apache-tvm-ffi": "0.1.11",
        "tilelang": "0.1.12",
        "nvidia-cutlass-dsl": "4.6.0",
        "nvidia-cutlass-dsl-libs-base": "4.6.0",
        "nvidia-cutlass-dsl-libs-core": "4.6.0",
        "nvidia-cutlass-dsl-libs-cu12": "4.6.0",
        "nvidia-cutlass-dsl-libs-cu13": "4.6.0",
        "protobuf": "6.33.6",
        "packaging": "25.0",
        "pillow": "11.3.0",
        "fsspec": "2025.3.0",
    }
    monkeypatch.setattr("ling_contract.metadata.version", lambda name: versions[name])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    with pytest.raises(RuntimeError, match="runtime receipt"):
        validate_runtime(cfg, require_cuda=True)
