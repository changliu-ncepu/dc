#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
TIF文件神经网络训练适用性验证脚本

扫描data文件夹中的所有TIF文件，检查其是否适用于神经网络训练。
检查内容包括：
- 文件完整性（是否可读取）
- 数据质量（NaN、Inf、值范围）
- 按数据类型分组的尺寸一致性
"""

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, List, Dict, Tuple
import numpy as np
from tqdm import tqdm

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))
from utils.tif_scanner import TifFileScanner

try:
    import rasterio
    HAS_RASTERIO = True
except ImportError:
    HAS_RASTERIO = False

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False


# ============================================================================
# 配置区域 - 各数据类型的预期尺寸
# ============================================================================

# 数据类型到预期尺寸的映射
# 这些尺寸应该与 resize_tif.py 中的 DATA_TYPE_SIZES 保持一致
DATA_TYPE_EXPECTED_SIZES: Dict[str, Tuple[int, int]] = {
    "light_data": (512, 512),      # 夜间灯光数据
    "NO2_data": (128, 128),        # 二氧化氮数据
    "polulation_data": (256, 256), # 人口数据
}

# 如果设置为 None，则使用第一个遇到的文件尺寸作为该类型的预期尺寸
# 如果设置为上面的字典，则严格检查是否符合预期尺寸
USE_STRICT_SIZE_CHECK: bool = False  # False=使用数据中第一个文件的尺寸, True=使用上面配置的尺寸

# ============================================================================
# 配置区域结束
# ============================================================================


def get_data_type_from_path(file_path: str) -> str:
    """
    根据文件路径确定数据类型

    Args:
        file_path: 文件路径

    Returns:
        数据类型名称，如 "light_data", "NO2_data", "polulation_data"
    """
    normalized_path = file_path.replace('\\', '/')

    for data_type in DATA_TYPE_EXPECTED_SIZES.keys():
        if f'/{data_type}/' in normalized_path or f'{data_type}/' in normalized_path:
            return data_type

    return "unknown"


@dataclass
class ValidationResult:
    """单个文件的验证结果"""
    file_path: str
    file_size: int
    data_type: str = "unknown"
    is_readable: bool = False
    dimensions: Optional[Tuple[int, int]] = None
    expected_dimensions: Optional[Tuple[int, int]] = None
    bands: int = 0
    has_nan: bool = False
    nan_count: int = 0
    has_inf: bool = False
    inf_count: int = 0
    value_range: Optional[Tuple[float, float]] = None
    value_mean: float = 0.0
    value_std: float = 0.0
    is_all_black: bool = False
    is_all_white: bool = False
    issues: List[str] = field(default_factory=list)
    is_usable: bool = False
    status: str = "unknown"  # "usable", "warning", "unusable"


class IntegrityChecker:
    """检查TIF文件完整性和可读性"""

    def check(self, file_path: str) -> dict:
        """
        检查文件是否可以正确打开和读取

        Args:
            file_path: TIF文件路径

        Returns:
            包含检查结果的字典
        """
        result = {
            'is_readable': False,
            'dimensions': None,
            'bands': 0,
            'data': None,
            'error': None
        }

        # 首先尝试rasterio
        if HAS_RASTERIO:
            try:
                with rasterio.open(file_path) as src:
                    result['dimensions'] = (src.width, src.height)
                    result['bands'] = src.count
                    result['data'] = src.read()
                    result['is_readable'] = True
                    return result
            except Exception as e:
                result['error'] = f"rasterio读取失败: {str(e)}"

        # 回退到PIL
        if HAS_PIL:
            try:
                with Image.open(file_path) as img:
                    width, height = img.size
                    result['dimensions'] = (width, height)
                    result['bands'] = len(img.getbands())
                    data = np.array(img)
                    result['data'] = data
                    result['is_readable'] = True
                    return result
            except Exception as e:
                if result['error']:
                    result['error'] += f"; PIL读取失败: {str(e)}"
                else:
                    result['error'] = f"PIL读取失败: {str(e)}"

        return result


class DataQualityChecker:
    """检查TIF文件数据质量"""

    def check(self, data: np.ndarray) -> dict:
        """
        检查数据质量问题

        Args:
            data: numpy数组形式的图像数据

        Returns:
            包含数据质量信息的字典
        """
        result = {
            'has_nan': False,
            'nan_count': 0,
            'has_inf': False,
            'inf_count': 0,
            'value_range': (0.0, 0.0),
            'value_mean': 0.0,
            'value_std': 0.0,
            'is_all_black': False,
            'is_all_white': False,
            'issues': []
        }

        if data is None or data.size == 0:
            result['issues'].append("数据为空")
            return result

        flat_data = data.flatten()

        # 检查NaN值
        nan_mask = np.isnan(flat_data)
        result['nan_count'] = int(np.sum(nan_mask))
        result['has_nan'] = result['nan_count'] > 0

        # 检查Inf值
        inf_mask = np.isinf(flat_data)
        result['inf_count'] = int(np.sum(inf_mask))
        result['has_inf'] = result['inf_count'] > 0

        # 排除NaN和Inf后计算统计值
        valid_mask = ~(nan_mask | inf_mask)
        valid_data = flat_data[valid_mask]

        if valid_data.size > 0:
            result['value_range'] = (float(np.min(valid_data)), float(np.max(valid_data)))
            result['value_mean'] = float(np.mean(valid_data))
            result['value_std'] = float(np.std(valid_data))

            # 检查全黑图像
            min_val = result['value_range'][0]
            max_val = result['value_range'][1]
            if max_val < 1e-6:
                result['is_all_black'] = True
                result['issues'].append("全黑图像")

            # 检查全白图像
            if min_val > 254.9 and max_val < 256.1:
                result['is_all_white'] = True
                result['issues'].append("全白图像")
        else:
            result['issues'].append("无有效数据")

        if result['has_nan']:
            result['issues'].append(f"包含{result['nan_count']}个NaN值")
        if result['has_inf']:
            result['issues'].append(f"包含{result['inf_count']}个Inf值")

        return result


class DimensionChecker:
    """检查TIF文件尺寸一致性（按数据类型分组）"""

    def __init__(self):
        # 每个数据类型的预期尺寸
        self.expected_sizes: Dict[str, Optional[Tuple[int, int]]] = {}
        # 每个数据类型的预期波段数
        self.expected_bands: Dict[str, int] = {}

    def get_expected_size(self, data_type: str) -> Optional[Tuple[int, int]]:
        """获取指定数据类型的预期尺寸"""
        if USE_STRICT_SIZE_CHECK and data_type in DATA_TYPE_EXPECTED_SIZES:
            return DATA_TYPE_EXPECTED_SIZES[data_type]
        return self.expected_sizes.get(data_type)

    def set_expected(self, data_type: str, dimensions: Tuple[int, int], bands: int = 1):
        """
        设置指定数据类型的预期尺寸

        Args:
            data_type: 数据类型名称
            dimensions: 图像尺寸
            bands: 波段数
        """
        if data_type not in self.expected_sizes:
            self.expected_sizes[data_type] = dimensions
            self.expected_bands[data_type] = bands

    def check(self, data_type: str, dimensions: Tuple[int, int], bands: int) -> dict:
        """
        检查尺寸是否与该数据类型的预期一致

        Args:
            data_type: 数据类型名称
            dimensions: 图像尺寸 (width, height)
            bands: 波段数

        Returns:
            包含尺寸检查结果的字典
        """
        expected_size = self.get_expected_size(data_type)
        expected_bands = self.expected_bands.get(data_type, 0)

        result = {
            'is_consistent': True,
            'data_type': data_type,
            'expected_size': expected_size,
            'actual_size': dimensions,
            'expected_bands': expected_bands,
            'actual_bands': bands,
            'issues': []
        }

        if expected_size is not None:
            if dimensions != expected_size:
                result['is_consistent'] = False
                result['issues'].append(
                    f"尺寸不一致: 预期{expected_size[0]}x{expected_size[1]}, "
                    f"实际{dimensions[0]}x{dimensions[1]}"
                )

            if bands != expected_bands:
                result['is_consistent'] = False
                result['issues'].append(
                    f"波段数不一致: 预期{expected_bands}, 实际{bands}"
                )

        return result


class TifValidator:
    """TIF文件验证器主类"""

    def __init__(self):
        self.scanner = TifFileScanner()
        self.integrity_checker = IntegrityChecker()
        self.quality_checker = DataQualityChecker()
        self.dimension_checker = DimensionChecker()
        self.results: List[ValidationResult] = []

    def validate_file(self, file_path: str) -> ValidationResult:
        """
        验证单个TIF文件

        Args:
            file_path: TIF文件路径

        Returns:
            ValidationResult对象
        """
        file_size = os.path.getsize(file_path)
        data_type = get_data_type_from_path(file_path)

        result = ValidationResult(
            file_path=file_path,
            file_size=file_size,
            data_type=data_type
        )

        # 完整性检查
        integrity_result = self.integrity_checker.check(file_path)

        if not integrity_result['is_readable']:
            result.issues.append(f"文件损坏: {integrity_result.get('error', '未知错误')}")
            result.status = "unusable"
            return result

        result.is_readable = True
        result.dimensions = integrity_result['dimensions']
        result.bands = integrity_result['bands']

        # 设置该数据类型的预期尺寸（如果是第一个遇到的文件）
        self.dimension_checker.set_expected(
            data_type, result.dimensions, result.bands
        )
        result.expected_dimensions = self.dimension_checker.get_expected_size(data_type)

        # 数据质量检查
        quality_result = self.quality_checker.check(integrity_result['data'])

        result.has_nan = quality_result['has_nan']
        result.nan_count = quality_result['nan_count']
        result.has_inf = quality_result['has_inf']
        result.inf_count = quality_result['inf_count']
        result.value_range = quality_result['value_range']
        result.value_mean = quality_result['value_mean']
        result.value_std = quality_result['value_std']
        result.is_all_black = quality_result['is_all_black']
        result.is_all_white = quality_result['is_all_white']
        result.issues.extend(quality_result['issues'])

        # 尺寸一致性检查（按数据类型）
        dim_result = self.dimension_checker.check(data_type, result.dimensions, result.bands)

        if not dim_result['is_consistent']:
            result.issues.extend(dim_result['issues'])

        # 判断可用性
        result.is_usable, result.status = self._determine_usability(result)

        return result

    def _determine_usability(self, result: ValidationResult) -> Tuple[bool, str]:
        """
        根据检查结果判断文件是否可用于训练

        Args:
            result: ValidationResult对象

        Returns:
            (是否可用, 状态字符串)
        """
        if not result.is_readable:
            return False, "unusable"

        if result.has_nan or result.has_inf:
            return False, "unusable"

        if result.is_all_black or result.is_all_white:
            return False, "unusable"

        # 尺寸不一致 → 警告而非不可用（因为可能需要调整大小）
        has_size_issue = any("不一致" in issue for issue in result.issues)
        if has_size_issue:
            return True, "warning"  # 可用但需要调整大小

        return True, "usable"

    def validate_directory(self, data_dir: str) -> List[ValidationResult]:
        """
        验证目录中的所有TIF文件

        Args:
            data_dir: data目录路径

        Returns:
            ValidationResult列表
        """
        print(f"扫描目录: {data_dir}")
        tif_files = self.scanner.scan(data_dir)
        print(f"找到 {len(tif_files)} 个TIF文件")

        if not tif_files:
            print("未找到任何TIF文件")
            return []

        results = []
        for file_path in tqdm(tif_files, desc="验证文件"):
            result = self.validate_file(file_path)
            results.append(result)

        self.results = results
        return results


class ReportGenerator:
    """生成验证报告"""

    def format_size(self, size_bytes: int) -> str:
        """格式化文件大小"""
        for unit in ['B', 'KB', 'MB', 'GB']:
            if size_bytes < 1024.0:
                return f"{size_bytes:.1f} {unit}"
            size_bytes /= 1024.0
        return f"{size_bytes:.1f} TB"

    def generate(self, results: List[ValidationResult], output_path: str):
        """
        生成验证报告

        Args:
            results: ValidationResult列表
            output_path: 输出文件路径
        """
        from datetime import datetime

        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)

        lines = []
        lines.append("=" * 80)
        lines.append("TIF文件神经网络训练适用性验证报告")
        lines.append(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append("=" * 80)
        lines.append("")

        # 按数据类型分组统计
        type_stats: Dict[str, Dict] = {}
        for result in results:
            dt = result.data_type
            if dt not in type_stats:
                type_stats[dt] = {
                    'total': 0,
                    'usable': 0,
                    'warning': 0,
                    'unusable': 0,
                    'dimensions': set(),
                    'results': []
                }
            type_stats[dt]['total'] += 1
            type_stats[dt]['results'].append(result)

            if result.status == "usable":
                type_stats[dt]['usable'] += 1
            elif result.status == "warning":
                type_stats[dt]['warning'] += 1
            else:
                type_stats[dt]['unusable'] += 1

            if result.dimensions:
                type_stats[dt]['dimensions'].add(result.dimensions)

        # 配置信息
        lines.append("--- 配置信息 ---")
        lines.append("")
        lines.append(f"严格尺寸检查: {'是' if USE_STRICT_SIZE_CHECK else '否 (使用数据中第一个文件的尺寸)'}")
        lines.append("")
        if USE_STRICT_SIZE_CHECK:
            lines.append("各数据类型的预期尺寸:")
            for data_type, size in DATA_TYPE_EXPECTED_SIZES.items():
                lines.append(f"  {data_type}: {size[0]}×{size[1]}")
        lines.append("")

        # 按数据类型统计
        lines.append("--- 按数据类型统计 ---")
        lines.append("")
        for data_type in sorted(type_stats.keys()):
            stats = type_stats[data_type]
            lines.append(f"{data_type}:")
            lines.append(f"  总数: {stats['total']}")
            lines.append(f"  可用: {stats['usable']}, 警告: {stats['warning']}, 不可用: {stats['unusable']}")

            # 显示该类型中出现的尺寸
            if stats['dimensions']:
                dim_list = sorted(stats['dimensions'])
                if len(dim_list) <= 5:
                    lines.append(f"  尺寸: {', '.join(f'{d[0]}×{d[1]}' for d in dim_list)}")
                else:
                    lines.append(f"  尺寸: {', '.join(f'{d[0]}×{d[1]}' for d in dim_list[:3])} ... (共{len(dim_list)}种)")
            lines.append("")

        # 详细验证结果（仅显示有问题或警告的文件）
        problem_results = [r for r in results if r.status != "usable"]

        if problem_results:
            lines.append("--- 有问题的文件 ---")
            lines.append("")

            for i, result in enumerate(problem_results, 1):
                rel_path = Path(result.file_path).relative_to(Path(result.file_path).anchor)
                lines.append(f"[{i}/{len(problem_results)}] {rel_path}")

                # 状态
                status_map = {
                    "usable": "✓ 可用",
                    "warning": "⚠ 警告",
                    "unusable": "✗ 不可用"
                }
                lines.append(f"  状态: {status_map.get(result.status, result.status)}")
                lines.append(f"  数据类型: {result.data_type}")

                # 基本信息
                if result.dimensions:
                    expected = result.expected_dimensions
                    if expected:
                        lines.append(f"  尺寸: {result.dimensions[0]}×{result.dimensions[1]} (预期: {expected[0]}×{expected[1]})")
                    else:
                        lines.append(f"  尺寸: {result.dimensions[0]}×{result.dimensions[1]}")

                # 问题
                if result.issues:
                    lines.append(f"  问题: {'; '.join(result.issues)}")

                lines.append("")
        else:
            lines.append("--- 所有文件均可用 ---")
            lines.append("")

        # 统计汇总
        total = len(results)
        usable = sum(1 for r in results if r.status == "usable")
        warning = sum(1 for r in results if r.status == "warning")
        unusable = sum(1 for r in results if r.status == "unusable")

        lines.append("--- 统计汇总 ---")
        lines.append("")
        lines.append(f"总文件数: {total}")
        lines.append(f"可用: {usable} ({usable/total*100:.1f}%)" if total > 0 else "可用: 0")
        lines.append(f"警告: {warning} ({warning/total*100:.1f}%)" if total > 0 else "警告: 0")
        lines.append(f"不可用: {unusable} ({unusable/total*100:.1f}%)" if total > 0 else "不可用: 0")
        lines.append("")

        # 问题分类
        issue_counts = {}
        for result in results:
            for issue in result.issues:
                issue_type = issue.split(':')[0] if ':' in issue else issue
                issue_counts[issue_type] = issue_counts.get(issue_type, 0) + 1

        if issue_counts:
            lines.append("问题分类:")
            for issue_type, count in sorted(issue_counts.items(), key=lambda x: -x[1]):
                lines.append(f"  - {issue_type}: {count}")
        else:
            lines.append("问题分类: 无问题")

        lines.append("")
        lines.append("=" * 80)

        # 写入文件
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines))

        print(f"\n报告已保存到: {output_path}")

        # 打印简要统计
        print(f"\n验证完成: {len(results)} 个文件")
        print(f"  可用: {usable}, 警告: {warning}, 不可用: {unusable}")


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(
        description='TIF文件神经网络训练适用性验证工具'
    )
    parser.add_argument(
        '--data-dir',
        type=str,
        default='data_processed',
        help='数据目录路径 (默认: data_processed)'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='data/validation_result.txt',
        help='输出报告路径 (默认: data/validation_result.txt)'
    )

    args = parser.parse_args()

    # 显示配置
    print("\n" + "=" * 60)
    print("验证配置")
    print("=" * 60)
    print(f"严格尺寸检查: {'是' if USE_STRICT_SIZE_CHECK else '否'}")
    if USE_STRICT_SIZE_CHECK:
        print("各数据类型的预期尺寸:")
        for data_type, size in DATA_TYPE_EXPECTED_SIZES.items():
            print(f"  {data_type}: {size[0]}×{size[1]}")
    print("=" * 60 + "\n")

    # 创建验证器
    validator = TifValidator()

    # 执行验证
    results = validator.validate_directory(args.data_dir)

    # 生成报告
    if results:
        generator = ReportGenerator()
        generator.generate(results, args.output)


if __name__ == '__main__':
    main()
