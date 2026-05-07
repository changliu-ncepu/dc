#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
TIF文件批量调整大小脚本

将卫星遥感TIF文件调整为指定尺寸，用于神经网络训练预处理。
支持：
- 为不同数据类型设置不同的目标尺寸
- 地理变换信息重新计算
- Nodata值保留
- 数据类型保持（uint8/uint16/float32/float64）
- 并行处理
- 断点续传
"""

import argparse
import json
import logging
import os
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime
from multiprocessing import Pool, cpu_count
from pathlib import Path
from typing import Optional, Tuple, List, Dict

import numpy as np
import rasterio
from rasterio.enums import Resampling
from tqdm import tqdm

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))
from utils.tif_scanner import TifFileScanner


# ============================================================================
# 配置区域 - 根据数据类型设置不同的目标尺寸
# ============================================================================

# 数据类型到目标尺寸的映射
# 格式: "目录名": (宽度, 高度)
DATA_TYPE_SIZES: Dict[str, Tuple[int, int]] = {
    "light_data": (512, 512),      # 夜间灯光数据 - 高分辨率保留细节
    "NO2_data": (128, 128),        # 二氧化氮数据 - 气体扩散，低分辨率足够
    "polulation_data": (256, 256), # 人口数据 - 中等分辨率
}

# 默认目标尺寸（当文件路径不匹配任何已知数据类型时使用）
DEFAULT_TARGET_SIZE: Tuple[int, int] = (256, 256)

# 默认插值方法
DEFAULT_INTERPOLATION: str = "bicubic"

# ============================================================================
# 配置区域结束
# ============================================================================


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class ResizeResult:
    """单个文件的处理结果"""
    source_path: str
    output_path: str
    success: bool = False
    error: Optional[str] = None
    original_size: Optional[Tuple[int, int]] = None
    output_size: Optional[Tuple[int, int]] = None
    dtype: Optional[str] = None
    data_type: Optional[str] = None  # 添加数据类型字段


def get_target_size_for_file(file_path: str,
                              size_mapping: Dict[str, Tuple[int, int]] = None) -> Tuple[int, int, str]:
    """
    根据文件路径确定目标尺寸

    Args:
        file_path: 文件路径
        size_mapping: 数据类型到尺寸的映射

    Returns:
        (目标宽度, 目标高度, 数据类型名称)
    """
    if size_mapping is None:
        size_mapping = DATA_TYPE_SIZES

    # 标准化路径，使用正斜杠
    normalized_path = file_path.replace('\\', '/')

    # 查找匹配的数据类型
    for data_type, size in size_mapping.items():
        if f'/{data_type}/' in normalized_path or f'{data_type}/' in normalized_path:
            return size[0], size[1], data_type

    # 未匹配到任何数据类型，使用默认尺寸
    return DEFAULT_TARGET_SIZE[0], DEFAULT_TARGET_SIZE[1], "unknown"


class TifResizer:
    """TIF文件调整大小处理器"""

    def __init__(self, target_size: Tuple[int, int] = None,
                 interpolation: str = 'bicubic'):
        """
        初始化调整器

        Args:
            target_size: 目标尺寸 (width, height)，如果为None则根据文件路径自动确定
            interpolation: 插值方法
        """
        self.target_size = target_size
        self.interpolation = interpolation
        self._resampling_method = self._get_resampling_method(interpolation)

    def _get_resampling_method(self, method: str) -> Resampling:
        """获取rasterio的重采样方法"""
        methods = {
            'nearest': Resampling.nearest,
            'bilinear': Resampling.bilinear,
            'cubic': Resampling.cubic,
            'bicubic': Resampling.cubic,
            'lanczos': Resampling.lanczos,
        }
        return methods.get(method.lower(), Resampling.cubic)

    def _calculate_new_geotransform(self, src_transform,
                                    src_width: int, src_height: int,
                                    target_width: int, target_height: int):
        """
        重新计算地理变换信息

        当调整尺寸时，像素分辨率需要相应调整以保持地理坐标准确。

        Args:
            src_transform: 原始Affine变换对象
            src_width: 原始宽度
            src_height: 原始高度
            target_width: 目标宽度
            target_height: 目标高度

        Returns:
            新的Affine变换对象
        """
        # 计算缩放比例
        scale_x = src_width / target_width
        scale_y = src_height / target_height

        # 使用Affine的乘法方法缩放像素尺寸
        scale_transform = rasterio.Affine.scale(scale_x, scale_y)
        new_transform = src_transform * scale_transform

        return new_transform

    def _preserve_dtype(self, data: np.ndarray, original_dtype: np.dtype) -> np.ndarray:
        """
        将数据转换回原始数据类型

        双三次插值产生浮点输出，需要转换回原始类型。

        Args:
            data: 调整大小后的数据（float64）
            original_dtype: 原始数据类型

        Returns:
            转换后的数据
        """
        if original_dtype == np.uint8:
            return np.clip(np.rint(data), 0, 255).astype(np.uint8)
        elif original_dtype == np.uint16:
            return np.clip(np.rint(data), 0, 65535).astype(np.uint16)
        elif original_dtype == np.float32:
            return data.astype(np.float32)
        else:
            return data

    def _restore_nodata(self, data: np.ndarray, nodata_mask: np.ndarray,
                        nodata_value: float, target_width: int, target_height: int) -> np.ndarray:
        """
        恢复nodata区域

        Args:
            data: 重采样后的数据
            nodata_mask: 原始nodata掩码（需要调整大小）
            nodata_value: nodata值
            target_width: 目标宽度
            target_height: 目标高度

        Returns:
            恢复了nodata的数据
        """
        from scipy.ndimage import zoom

        # 处理不同维度的掩码
        if nodata_mask.ndim == 3:  # (bands, height, width)
            src_bands, src_height, src_width = nodata_mask.shape
            zoom_factors = (
                1,  # 不缩放波段
                target_height / src_height,
                target_width / src_width
            )
        else:  # (height, width)
            src_height, src_width = nodata_mask.shape
            zoom_factors = (
                target_height / src_height,
                target_width / src_width
            )

        # 对于掩码，使用最近邻插值
        resized_mask = zoom(nodata_mask, zoom_factors, order=0, mode='nearest')

        # 应用掩码
        data = data.copy()
        data[resized_mask] = nodata_value

        return data

    def resize(self, source_path: str, output_path: str,
               force: bool = False, target_size: Tuple[int, int] = None) -> ResizeResult:
        """
        调整TIF文件大小

        Args:
            source_path: 源文件路径
            output_path: 输出文件路径
            force: 是否覆盖已存在的文件
            target_size: 目标尺寸，如果为None则使用初始化时的尺寸

        Returns:
            ResizeResult对象
        """
        # 确定目标尺寸
        if target_size is None:
            target_size = self.target_size

        # 确定数据类型
        _, _, data_type = get_target_size_for_file(source_path)

        result = ResizeResult(
            source_path=source_path,
            output_path=output_path,
            data_type=data_type
        )

        # 检查输出文件是否已存在
        if os.path.exists(output_path) and not force:
            result.success = True
            result.error = "已存在，跳过"
            return result

        try:
            with rasterio.open(source_path) as src:
                result.original_size = (src.width, src.height)
                result.dtype = str(src.dtypes[0])

                target_width, target_height = target_size
                result.output_size = (target_width, target_height)

                # 读取数据和处理nodata
                data = src.read()
                nodata_value = src.nodata

                if nodata_value is not None:
                    nodata_mask = data == nodata_value
                    data = data.copy().astype(np.float64)
                    data[nodata_mask] = 0
                else:
                    nodata_mask = None
                    data = data.astype(np.float64)

                # 计算新的地理变换
                dst_transform = self._calculate_new_geotransform(
                    src.transform, src.width, src.height, target_width, target_height
                )

                # 准备输出数组
                if data.ndim == 3:
                    output_shape = (src.count, target_height, target_width)
                else:
                    output_shape = (target_height, target_width)

                resized_data = np.zeros(output_shape, dtype=np.float64)

                # 执行重投影/重采样
                from rasterio.warp import reproject

                reproject(
                    source=data,
                    destination=resized_data,
                    src_transform=src.transform,
                    dst_transform=dst_transform,
                    src_crs=src.crs,
                    dst_crs=src.crs,
                    resampling=self._resampling_method
                )

                # 恢复nodata区域
                if nodata_mask is not None:
                    resized_data = self._restore_nodata(
                        resized_data, nodata_mask, nodata_value, target_width, target_height
                    )

                # 保持原始数据类型
                original_dtype = src.dtypes[0]
                resized_data = self._preserve_dtype(resized_data, original_dtype)

                # 确保输出目录存在
                os.makedirs(os.path.dirname(output_path), exist_ok=True)

                # 写入输出文件
                with rasterio.open(
                    output_path,
                    'w',
                    driver='GTiff',
                    height=target_height,
                    width=target_width,
                    count=src.count,
                    dtype=resized_data.dtype,
                    crs=src.crs,
                    transform=dst_transform,
                    nodata=nodata_value,
                    compress='lzw'
                ) as dst:
                    dst.write(resized_data)

                result.success = True

        except Exception as e:
            result.success = False
            result.error = str(e)
            logger.error(f"处理文件失败 {source_path}: {e}")

        return result


def process_single_file(args: Tuple) -> ResizeResult:
    """
    处理单个文件的包装函数（用于多进程）

    Args:
        args: (source_path, output_path, target_size, interpolation, force) 元组

    Returns:
        ResizeResult对象
    """
    source_path, output_path, target_size, interpolation, force = args

    resizer = TifResizer(target_size=target_size, interpolation=interpolation)
    return resizer.resize(source_path, output_path, force=force)


class BatchProcessor:
    """批量处理器"""

    def __init__(self, size_mapping: Dict[str, Tuple[int, int]] = None,
                 interpolation: str = 'bicubic',
                 parallel: int = None,
                 force: bool = False):
        """
        初始化批量处理器

        Args:
            size_mapping: 数据类型到尺寸的映射
            interpolation: 插值方法
            parallel: 并行进程数（None表示自动检测）
            force: 是否覆盖已存在的文件
        """
        self.size_mapping = size_mapping if size_mapping is not None else DATA_TYPE_SIZES
        self.interpolation = interpolation
        self.parallel = parallel if parallel is not None else max(1, cpu_count() - 1)
        self.force = force
        self.scanner = TifFileScanner()
        self.progress_file = ".resize_progress.json"
        self.results: List[ResizeResult] = []

    def _load_progress(self) -> Dict[str, str]:
        """加载进度文件"""
        if os.path.exists(self.progress_file):
            try:
                with open(self.progress_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"加载进度文件失败: {e}")
        return {}

    def _save_progress(self, progress: Dict[str, str]):
        """保存进度文件"""
        try:
            with open(self.progress_file, 'w', encoding='utf-8') as f:
                json.dump({
                    'files': progress,
                    'updated': datetime.now().isoformat()
                }, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.warning(f"保存进度文件失败: {e}")

    def process(self, data_dir: str, output_dir: str) -> List[ResizeResult]:
        """
        批量处理目录

        Args:
            data_dir: 源数据目录
            output_dir: 输出目录

        Returns:
            ResizeResult列表
        """
        logger.info(f"扫描目录: {data_dir}")

        # 扫描文件
        files_info = self.scanner.scan_with_relative_paths(data_dir)

        if not files_info:
            logger.warning("未找到任何TIF文件")
            return []

        logger.info(f"找到 {len(files_info)} 个TIF文件")

        # 加载进度
        progress = self._load_progress()

        # 准备任务参数
        tasks = []
        for source_path, rel_path in files_info:
            output_path = os.path.join(output_dir, rel_path)

            # 如果已完成且不强制重新处理，则跳过
            if source_path in progress and os.path.exists(output_path) and not self.force:
                # 获取之前的目标尺寸
                target_size = tuple(progress[source_path].get('size', [256, 256]))
                self.results.append(ResizeResult(
                    source_path=source_path,
                    output_path=output_path,
                    success=True,
                    error="已存在（跳过）",
                    output_size=target_size
                ))
                continue

            # 根据文件路径确定目标尺寸
            target_width, target_height, data_type = get_target_size_for_file(
                source_path, self.size_mapping
            )
            target_size = (target_width, target_height)

            tasks.append((source_path, output_path, target_size,
                         self.interpolation, self.force))

        logger.info(f"需要处理 {len(tasks)} 个文件（已跳过 {len(files_info) - len(tasks)} 个）")

        # 按数据类型分组统计
        type_stats = {}
        for source_path, output_path, target_size, _, _ in tasks:
            _, _, data_type = get_target_size_for_file(source_path, self.size_mapping)
            if data_type not in type_stats:
                type_stats[data_type] = []
            type_stats[data_type].append(target_size)

        logger.info("处理任务统计:")
        for data_type, sizes in type_stats.items():
            size = sizes[0] if sizes else (0, 0)
            logger.info(f"  {data_type}: {len(sizes)} 个文件 → {size[0]}×{size[1]}")

        # 处理文件
        if self.parallel > 1 and len(tasks) > 1:
            self.results.extend(self._process_parallel(tasks))
        else:
            self.results.extend(self._process_sequential(tasks))

        # 更新进度
        for result in self.results:
            if result.success and result.error != "已存在（跳过）":
                progress[result.source_path] = {
                    'output': result.output_path,
                    'size': list(result.output_size) if result.output_size else [256, 256],
                    'data_type': result.data_type
                }
        self._save_progress(progress)

        return self.results

    def _process_sequential(self, tasks: List[Tuple]) -> List[ResizeResult]:
        """顺序处理"""
        results = []

        for task_args in tqdm(tasks, desc="处理文件"):
            source_path, output_path, target_size, _, _ = task_args
            resizer = TifResizer(target_size=target_size, interpolation=self.interpolation)
            result = resizer.resize(source_path, output_path, self.force)
            results.append(result)

        return results

    def _process_parallel(self, tasks: List[Tuple]) -> List[ResizeResult]:
        """并行处理"""
        results = []

        with Pool(processes=self.parallel) as pool:
            with tqdm(total=len(tasks), desc="处理文件") as pbar:
                for result in pool.imap(process_single_file, tasks):
                    results.append(result)
                    pbar.update(1)

        return results


class ReportGenerator:
    """报告生成器"""

    def generate(self, results: List[ResizeResult], output_path: str,
                 data_dir: str, output_dir: str):
        """
        生成处理报告

        Args:
            results: 处理结果列表
            output_path: 报告输出路径
            data_dir: 源数据目录
            output_dir: 输出目录
        """
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)

        lines = []
        lines.append("=" * 80)
        lines.append("TIF文件调整大小处理报告")
        lines.append(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append("=" * 80)
        lines.append("")

        # 配置信息
        lines.append("--- 配置信息 ---")
        lines.append(f"源数据目录: {data_dir}")
        lines.append(f"输出目录: {output_dir}")
        lines.append("")
        lines.append("各数据类型目标尺寸:")
        for data_type, size in DATA_TYPE_SIZES.items():
            lines.append(f"  {data_type}: {size[0]}×{size[1]}")
        lines.append(f"  默认: {DEFAULT_TARGET_SIZE[0]}×{DEFAULT_TARGET_SIZE[1]}")
        lines.append("")

        # 按数据类型统计
        type_stats = {}
        for r in results:
            dt = r.data_type or "unknown"
            if dt not in type_stats:
                type_stats[dt] = {'total': 0, 'success': 0, 'failed': 0, 'skipped': 0}
            type_stats[dt]['total'] += 1
            if r.success:
                type_stats[dt]['success'] += 1
                if r.error and "跳过" in r.error:
                    type_stats[dt]['skipped'] += 1
            else:
                type_stats[dt]['failed'] += 1

        lines.append("--- 按数据类型统计 ---")
        lines.append("")
        for data_type, stats in sorted(type_stats.items()):
            lines.append(f"{data_type}:")
            lines.append(f"  总数: {stats['total']}, 成功: {stats['success']}, "
                        f"跳过: {stats['skipped']}, 失败: {stats['failed']}")
        lines.append("")

        # 统计汇总
        total = len(results)
        successful = sum(1 for r in results if r.success)
        failed = sum(1 for r in results if not r.success)
        skipped = sum(1 for r in results if r.success and r.error and "跳过" in r.error)

        lines.append("--- 统计汇总 ---")
        lines.append(f"总文件数: {total}")
        lines.append(f"处理成功: {successful} ({successful/total*100:.1f}%)" if total > 0 else "处理成功: 0")
        lines.append(f"跳过文件: {skipped}")
        lines.append(f"处理失败: {failed} ({failed/total*100:.1f}%)" if total > 0 else "处理失败: 0")
        lines.append("")

        # 失败文件列表
        failed_results = [r for r in results if not r.success]
        if failed_results:
            lines.append("--- 失败文件列表 ---")
            lines.append("")
            for result in failed_results[:50]:
                lines.append(f"文件: {result.source_path}")
                lines.append(f"  错误: {result.error}")
                lines.append("")
            if len(failed_results) > 50:
                lines.append(f"... 以及其他 {len(failed_results) - 50} 个失败文件")
            lines.append("")

        lines.append("=" * 80)

        # 写入文件
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines))

        logger.info(f"报告已保存到: {output_path}")

        # 打印简要统计
        print(f"\n处理完成:")
        print(f"  总文件数: {total}")
        print(f"  成功: {successful}, 跳过: {skipped}, 失败: {failed}")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description='TIF文件批量调整大小工具',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python scripts/resize_tif.py                          # 使用默认参数
  python scripts/resize_tif.py --data-dir data --output-dir data_processed
  python scripts/resize_tif.py --parallel 4            # 使用4个进程
  python scripts/resize_tif.py --force                 # 覆盖已存在的文件

注意: 各数据类型的目标尺寸在脚本顶端的 DATA_TYPE_SIZES 中配置
        """
    )

    parser.add_argument(
        '--data-dir',
        type=str,
        default='data',
        help='源数据目录路径 (默认: data)'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='data_processed',
        help='输出目录路径 (默认: data_processed)'
    )
    parser.add_argument(
        '--interpolation',
        type=str,
        default=DEFAULT_INTERPOLATION,
        choices=['nearest', 'bilinear', 'bicubic', 'lanczos'],
        help='插值方法 (默认: bicubic)'
    )
    parser.add_argument(
        '--parallel',
        type=int,
        default=None,
        metavar='N',
        help='并行进程数 (默认: CPU核心数-1)'
    )
    parser.add_argument(
        '--force',
        action='store_true',
        help='覆盖已存在的输出文件'
    )

    args = parser.parse_args()

    # 验证源目录
    if not os.path.exists(args.data_dir):
        logger.error(f"源数据目录不存在: {args.data_dir}")
        sys.exit(1)

    # 显示当前配置
    print("\n" + "=" * 60)
    print("TIF文件调整配置")
    print("=" * 60)
    for data_type, size in DATA_TYPE_SIZES.items():
        print(f"  {data_type:20s} → {size[0]}×{size[1]}")
    print(f"  {'默认':20s} → {DEFAULT_TARGET_SIZE[0]}×{DEFAULT_TARGET_SIZE[1]}")
    print("=" * 60 + "\n")

    # 创建处理器并执行
    processor = BatchProcessor(
        size_mapping=DATA_TYPE_SIZES,
        interpolation=args.interpolation,
        parallel=args.parallel,
        force=args.force
    )

    results = processor.process(args.data_dir, args.output_dir)

    # 生成报告
    if results:
        report_path = os.path.join(args.output_dir, 'resize_report.txt')
        generator = ReportGenerator()
        generator.generate(results, report_path, args.data_dir, args.output_dir)


if __name__ == '__main__':
    main()
