columns, const Tensor& initial, Tensor& record, Tensor& q,
                Tensor& k, Tensor& v, Tensor& z, WorkspaceArena& workspace, cudaStream_t stream) {
                ops::gdn_input_proj_conv_record(x, qk.view(), value_z.view(), conv, state,
                                                valid_columns, initial, record, q, k, v, z, policy,
                                                workspace, stream);
            },
            seed);
    };
    for (auto policy : {ops::LinearPolicy::A16Only, ops::LinearPolicy::AllowA8Int}) {
        for (int width : {2, 4, 8, 16}) {
            failures += run(policy, width, 1, {}, 1420U + width);
            failures += run(policy, width, 8, ragged(width, 8), 1460U + width);
        }
        failures += run(policy, 5, 3, {5, 3, 1}, 1493U);
    }
    failures += qk.verify_preserved("T2 record qk weight");
    failures += value_z.verify_preserved("T2 record value/z weight");
    return failures;
}

int run_q8() {
    constexpr std::int32_t kHidden    = 2048;
    constexpr std::int32_t kValueRows = 4096;
    constexpr std::int32_t kZRows     = 4096;
    DevicePackedWeight parent(
        quantized_weight::make_patterned_weight(QType::Q8_G32_FP16, 12288, kHidden, 1501U));

    int failures   = 0;
    const auto run = [&](std::int32_t width, std::int32_t batch, std::vector<std::int32_t> valid,
                         std::uint32_t seed) {
        const std::size_t snapshot_bytes =
            ops::gdn_input_proj_conv_snapshot_workspace_capacity_bytes(
                kQueryRows, kKeyRows, kValueRows, batch, width, width);
        const std::size_t record_bytes = ops::gdn_input_proj_conv_record_workspace_capacity_bytes(
            kQueryRows, kKeyRows, kValueRows, batch, width, width);
        return run_case(
            "Q8 B=" + std::to_string(batch) + " T=" + std::to_string(width), kHidden, kValueRows,
            kZRows, width, batch, std::move(valid), snapshot_bytes, record_bytes,
            [&](const Tensor& x, const Tensor& conv, Tensor& state, const Tensor& valid_columns,
                const Tensor& initial, const Tensor& snapshot_base, Tensor& q, Tensor& k, Tensor& v,
                Tensor& z, WorkspaceArena& workspace, cudaStream_t stream) {
                ops::gdn_input_proj_conv_snapshot(x, parent.view(), conv, state, valid_columns,
                                                  initial, snapshot_base, q, k, v, z, workspace,
                                                  stream);
            },
            [&](const Tensor& x, const Tensor& conv, const Tensor& state,
                const Tensor& valid_columns, const Tensor& initial, Tensor& record, Tensor& q,
                Tensor& k, Tensor& v, Tensor& z, WorkspaceArena& workspace, cudaStream_t stream) {
                ops::gdn_input_proj_conv_record(x, parent.view(), conv, state, valid_columns,
                                                initial, record, q, k, v, z, workspace, stream);
            },
            seed);
    };
    failures += run(2, 1, {1}, 1511U);
    failures += run(16, 1, {}, 1521U);
    failures += run(16, 8, {16, 13, 9, 7, 5, 3, 2, 1}, 1531U);
    for (int width = 17; width <= 64; ++width) {
        failures += run(width, 1, {}, 2500U + width);
        failures += run(width, 1, {width / 2}, 2550U + width);
    }
    failures += parent.verify_preserved("Q8 record parent weight");
    return failures;
}

int run_nvfp4() {
    constexpr std::int32_t kHidden    = 5120;
    constexpr std::int32_t kValueRows = 6144;
    constexpr std::int32_t kZRows     = 6144;
    constexpr std::int32_t kRows      = 16384;
    quantized_weight::PatternedWeightOptions options;
    options.weight_scale_divisor = 0.125F;
    options.input_scale_divisor  = 3.5F;
    DevicePackedWeight parent(
        quantized_weight::make_patterned_weight(QType::NVFP4, kRows, kHidden, 1601U, options));

    int failures   = 0;
    const auto run = [&](std::int32_t width, std::int32_t batch, std::vector<std::int32_t> valid,
                         ops::LinearPolicy policy, std::uint32_t seed) {
        const std::size_t snapshot_bytes =
            ops::gdn_input_proj_conv_snapshot_workspace_capacity_bytes(QType::NVFP4, kRows, kHidden,
                                                                       policy, batch, width, width);
        const std::size_t record_bytes = ops::gdn_input_proj_conv_record_workspace_capacity_bytes(
            QType::NVFP4, kRows, kHidden, policy, batch, width, width);
        return run_case(
            std::string("NVFP4 ") + (policy == ops::LinearPolicy::AllowA4 ? "A4" : "A16") +
                " B=" + std::to_string(batch) + " T=" + std::to_string(width),
            kHidden, kValueRows, kZRows, width, batch, std::move(valid), snapshot_bytes,
            record_bytes,
            [&](const Tensor& x, const Tensor& conv, Tensor& state, const Tensor& valid_columns,
                const Tensor& initial, const Tensor& snapshot_base, Tensor& q, Tensor& k, Tensor& v,
                Tensor& z, WorkspaceArena& workspace, cudaStream_t stream) {
                ops::gdn_input_proj_conv_snapshot(x, parent.view(), conv, state, valid_columns,
                                                  initial, snapshot_base, q, k, v, z, policy,
                                                  workspace, stream);
            },
            [&](const Tensor& x, const Tensor& conv, const Tensor& state,
                const Tensor& valid_columns, const Tensor& initial, Tensor& record, Tensor& q,
                Tensor& k, Tensor& v, Tensor& z, WorkspaceArena& workspace, cudaStream_t stream) {
                ops::gdn_input_proj_conv_record(x, parent.view(), conv, state, valid_columns,
                                                initial, record, q, k, v, z, policy, workspace,
                                                stream);
            },
            seed);
    };
    // AllowA4 has no route on sm_86; the wrapper skips only genuine engine refusals, so the
    // A16 half of this sweep is still checked in full.
    for (auto policy : {ops::LinearPolicy::A16Only, ops::LinearPolicy::AllowA4}) {
        const std::string tag = policy == ops::LinearPolicy::A16Only
                                    ? "gdn_input_proj_conv_record NVFP4 A16"
                                    : "gdn_input_proj_conv_record NVFP4 A4";
        for (int width = 2; width <= 16; ++width) {
            failures += run_case_allowing_arch_skip(tag + " W=" + std::to_string(width), [&] {
                return run(width, 1, {}, policy, 1600U + width);
            });
            failures += run_case_allowing_arch_skip(tag + " ragged W=" + std::to_string(width), [&] {
                return run(width, 8, ragged(width, 8), policy, 1650U + width);
            });
        }
        for (int width = 17; width <= 64; ++width) {
            failures += run_case_allowing_arch_skip(tag + " W=" + std::to_string(width), [&] {
                return run(width, 1, {}, policy, 2600U + width);
            });
            failures += run_case_allowing_arch_skip(tag + " half W=" + std::to_string(width), [&] {
                return run(width, 1, {width / 2}, policy, 2650U + width);
            });
        }
    }
    failures += parent.verify_preserved("NVFP4 record parent weight");
    return failures;
}

int run_fp8_case(DevicePackedWeight& parent, std::int32_t width, std::int32_t batch,
                 std::vector<std::int32_t> valid, ops::LinearPolicy policy, std::uint32_t seed) {
    const std::size_t snapshot_bytes = ops::gdn_input_proj_conv_snapshot_workspace_capacity_bytes(
        QType::FP8_E4M3FN_ROW_BF16, 16384, 5120, policy, batch, width, width);
    const std::size_t record_bytes = ops::gdn_input_proj_conv_record_workspace_capacity_bytes(
        QType::FP8_E4M3FN_ROW_BF16, 16384, 5120, policy, batch, width, width);
    return run_case(
        "FP8 policy=" + std::to_string(static_cast<int>(policy)) + " B=" + std::to_string(batch) +
            " W=" + std::to_string(width),
        5120, 6144, 6144, width, batch, std::move(valid), snapshot_bytes, record_bytes,
        [&](const Tensor& x, const Tensor& conv, Tensor& state, const Tensor& valid_columns,
            const Tensor& initial, const Tensor& snapshot_base, Tensor& q, Tensor& k, Tensor& v,
            Tensor& z, WorkspaceArena& workspace, cudaStream_t stream) {
            ops::gdn_input_proj_conv_snapshot(x, parent.view(), conv, state, valid_columns, initial,
                                              snapshot_base, q, k, v, z, policy, workspace, stream);
        },
        [&](const Tensor& x, const Tensor& conv, const Tensor& state, const Tensor& valid_columns,
            const Tensor& initial, Tensor& record, Tensor& q, Tensor& k, Tensor& v, Tensor& z,
            WorkspaceArena& workspace, cudaStream_t stream) {
            ops::gdn_input_proj_conv_record(x, parent.view(), conv, state, valid_columns, initial,
                                            record, q, k, v, z, policy, workspace, stream);
        },
        seed);
}

int run_fp8() {
    constexpr std::int32_t kHidden = 5120;
    constexpr std::int32_t kRows   = 16384;
    DevicePackedWeight parent(
        quantized_weight::make_patterned_weight(QType::FP8_E4M3FN_ROW_BF16, kRows, kHidden, 1701U));
    int failures = 0;
    for (auto policy : {ops::LinearPolicy::A16Only, ops::LinearPolicy::AllowA8}) {
        const std::string tag = policy == ops::LinearPolicy::A16Only
                                    ? "gdn_input_proj_conv_record FP8 A16"
                                    : "gdn_input_proj_conv_record FP8 A8";
        for (int width = 2; width <= 16; ++width) {
            failures += run_case_allowing_arch_skip(tag + " W=" + std::to_string(width), [&] {
                return run_fp8_case(parent, width, 1, {}, policy, 1700U + width);
            });
            failures += run_case_allowing_arch_skip(tag + " ragged W=" + std::to_string(width), [&] {
                return run_fp8_case(parent, width, 8, ragged(width, 8), policy, 1750U + width);
            });
        }
        for (int batch : {2, 3, 4}) {
            failures += run_case_allowing_arch_skip(tag + " B=" + std::to_string(batch), [&] {
                return run_fp8_case(parent, 4, batch, ragged(4, batch), policy, 1810U + batch);
            });
        }
        for (int width = 17; width <= 64; ++width) {
            failures += run_case_allowing_arch_skip(tag + " W=" + std::to_string(width), [&] {
                return run_fp8_case(parent, width, 1, {}, policy, 2700U + width);
            });
            failures += run_case_allowing_arch_skip(tag + " half W=" + std::to_string(width), [&] {
                return run_fp8_case(parent, width, 1, {width / 2}, policy, 2750U + width);
            });
        }
    }
    failures += parent.verify_preserved("FP8 record parent weight");
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }

    int failures = test_record_capacity_domain();
    failures += run_q4_q5();
    failures += run_t2();
    failures += run_q8();
    failures += run_nvfp4();
    failures += run_fp8();
    std::cout << (failures == 0 ? "OK" : "FAIL") << " gdn_input_proj_conv_record\n";
    return failures == 0 ? 0 : 1;
}
                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 #!/usr/bin/env python3
"""Local browser control panel for the owned ninfer-serve process."""

import argparse
from collections import deque
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import subprocess
import tempfile
import threading
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, build_opener

from gui_cache import CacheMonitor
from qwen4_download import ModelDownload
from launcher_command import (QWEN4_RECOMMENDED, QWEN4_DF2_PROFILES, QWEN4_MODEL, QWEN4_NATIVE_CONTEXT,
                              QWEN4_PROFILES, automatic_tp2_window, estimate_qwen4, build_command, display_command, local_path, qwen4_configuration, qwen4_defaults, qwen4_profile_artifact, qwen4_draft_revision,
                              runtime_environment, validate_draft_selection, validate_esp, validate_qwen4)
from launcher_configs import ConfigurationLibrary, HARDWARE_PROFILES, hardware_configuration
from launcher_model import ModelControl, update_defaults, LIVE_FIELDS
from launcher_resources import (DEFAULT_RAM_RATIO, LoadStage, MemoryOptions, artifact_identity,
                                estimate_memory, query_gpu_memory, ram_kv_cap, host_memory, qwen4_tp2_host_plan)
from launcher_sampling import SAMPLING_LIMITS, validate_sampling

ASSETS = Path(__file__).with_name('web')
DEFAULTS = {
    'model_profile': '27b', 'qwen4_profile': 'native',
    'binary': '', 'artifact': '', 'host': '127.0.0.1', 'port': 6200,
    'tp': '2', 'pp': '1', 'devices': '0,1', 'pipeline_chunks': 8,
    'max_context': 180000, 'kv_capacity': '', 'kv_dtype': 'int8', 'prefill_chunk': 2560,
    'spec': 'mtp', 'draft_tokens': 4, 'adaptive_mtp': False, 'lm_head_draft': True,
    'draft_selection': 'fixed', 'draft_selection_interval': 512,
    'cuda_graph': True, 'prefix_reuse': True, 'prefix_cache_tokens': 384000,
    'vision': False, 'vision_device': 'gpu', 'vision_max_tokens': 1024,
    'vision_api_base_url': '', 'vision_api_model': '', 'default_max_tokens': 65536,
    'max_concurrency': 1, 'no_thinking': False, 'thinking_budget': 0,
    'preserve_thinking': False, 'greedy': False, 'cors': False,
    'volta_long_attention': False, 'volta_fast_decode': False, 'ram_kv': False,
    'esp_strength_percent': 0,
    'ram_window': 0, 'ram_ratio': DEFAULT_RAM_RATIO, 'ram_budget': '32000000000',
    **dict.fromkeys(SAMPLING_LIMITS, ''),
}
CHOICES = {'model_profile': ('27b', '35b'), 'qwen4_profile': QWEN4_PROFILES, 'tp': ('1', '2', '4'), 'pp': ('1', '2'), 'kv_dtype': ('int8', 'bf16'),
           'draft_selection': ('fixed', 'acceptance', 'throughput', 'phase', 'phase-probe'),
           'spec': ('none', 'mtp', 'dflash'), 'vision_device': ('gpu', 'cpu', 'gpu-tp4')}
LIMITS = {'port': (1, 65535), 'max_context': (128, QWEN4_NATIVE_CONTEXT), 'max_concurrency': (1, 8),
          'prefill_chunk': (128, 1048576), 'pipeline_chunks': (1, 8), 'draft_tokens': (0, 15),
          'draft_selection_interval': (1, 2147483647),
          'vision_max_tokens': (1, 32768), 'default_max_tokens': (1, 1048576),
          'prefix_cache_tokens': (0, 100000000), 'thinking_budget': (0, 2147483647),
          'esp_strength_percent': (0, 100),
          'ram_window': (0, 1048576)}


def normalize(settings: dict, defaults: dict) -> dict:
    if not isinstance(settings, dict) or settings.keys() - defaults.keys():
        raise ValueError('配置格式无效')
    result = defaults | settings
    if result['model_profile'] != defaults['model_profile']:
        raise ValueError('配置属于另一模型页面')
    for key, default in defaults.items():
        value = result[key]
        if type(value) is not type(default):
            raise ValueError(f'参数类型无效：{key}')
        if key in CHOICES and value not in CHOICES[key]:
            raise ValueError(f'选项无效：{key}')
        if key in LIMITS and not LIMITS[key][0] <= value <= LIMITS[key][1]:
            raise ValueError(f'参数超出范围：{key}')
    for key in SAMPLING_LIMITS:
        validate_sampling(key, result[key])
    if result['model_profile'] == '27b' and result['max_context'] > 262144:
        raise ValueError('27B 每请求上下文上限为 262144')
    return result


def validate(repo: Path, values: dict) -> None:
    binary = local_path(repo, values['binary'])
    artifact = local_path(repo, values['artifact'])
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise ValueError(f'找不到可执行 ninfer-serve：{binary}')
    if not artifact.is_file() or artifact.suffix != '.ninfer':
        raise ValueError(f'找不到模型文件：{artifact}')
    tp, pp = int(values['tp']), int(values['pp'])
    devices = [item.strip() for item in values['devices'].split(',')]
    if len(devices) != tp * pp or not all(x.isdecimal() for x in devices) or len(set(map(int, devices))) != len(devices):
        raise ValueError(f'需要 {tp * pp} 个不同的 CUDA 设备 ID')
    service_origin(values)
    if values['prefill_chunk'] % 128:
        raise ValueError('Prefill chunk 须为 128 的正整数倍')
    endpoint = values['vision_api_base_url'].strip()
    validate_draft_selection(values)
    if bool(endpoint) != bool(values['vision_api_model'].strip()) or (endpoint and values['vision']):
        raise ValueError('外置视觉需要 API 基地址和模型名，并与内置视觉互斥')
    if values['model_profile'] == '35b':
        validate_qwen4(values, artifact)
        return
    if values['vision_device'] == 'gpu-tp4':
        raise ValueError('gpu-tp4 仅支持 35B')
    if artifact_identity(artifact).get('model_id') == QWEN4_MODEL:
        raise ValueError('请在 35B 页面启动 Qwen4 模型')
    spec = values['spec']
    if (spec == 'mtp' and not 1 <= values['draft_tokens'] <= 5 or
            spec == 'dflash' and not 1 <= values['draft_tokens'] <= 7):
        raise ValueError('27B MTP 草稿数须为 1–5，DFlash 须为 1–7')
    if pp == 2 and (tp != 1 or values['max_concurrency'] != 1 or values['vision'] or
                    spec == 'dflash' or values['volta_long_attention'] or values['volta_fast_decode']):
        raise ValueError('PP2 需要 TP1、并发 1、纯文本 None/MTP，并关闭数值实验')
    if spec == 'dflash' and values['vision']:
        raise ValueError('DFlash 与内置视觉互斥')
    if spec == 'dflash' and tp == 4 and values['max_concurrency'] != 1:
        raise ValueError('QUASAR TP4 DFlash 要求并发 1')
    if values['vision'] and ((tp == 1 and values['vision_device'] != 'cpu') or artifact.name in
                            ('qwen3_8_27b_q4_k_m.ninfer', 'qwen3_8_27b_fp8.ninfer')):
        raise ValueError('内置视觉需要支持视觉的模型，单卡 QUASAR 需选择 CPU 视觉')
    if values['volta_long_attention'] and (tp not in (2, 4) or values['kv_dtype'] != 'int8'):
        raise ValueError('长注意力需要 TP2/TP4 和完整 INT8 KV')
    if artifact.name == 'qwen3_8_27b_fp8.ninfer' and tp != 4:
        raise ValueError('原生 FP8 模型需要 TP4')
    validate_esp(values['esp_strength_percent'], tp, pp, values['max_concurrency'], spec,
                 vision=values['vision'] or bool(endpoint), ram_kv=values['ram_kv'],
                 fast_decode=values['volta_fast_decode'], long_attention=values['volta_long_attention'])
    capacity = values['kv_capacity'].strip()
    if values['ram_kv']:
        if (tp > 2 or (values['max_concurrency'] > 1 and (tp, pp) != (2, 1)) or
                (values['vision'] and values['vision_device'] != 'cpu') or
                spec == 'dflash' or values['volta_long_attention']):
            raise ValueError('RAM-KV 需要 None/MTP，视觉仅支持 CPU，多并发要求 TP2 PP1')
        chunk = values['prefill_chunk'] * (values['pipeline_chunks'] if pp == 2 else 1)
        ram_kv_cap(values['max_context'], chunk, values['ram_window'], values['ram_ratio'])
        budget = values['ram_budget'].strip()
        if not budget.isdecimal() or not 0 < int(budget) < 2**64:
            raise ValueError('RAM archive 预算须为正整数')
    elif capacity and capacity != 'auto' and (not capacity.isdecimal() or