#!/usr/bin/env python3
"""
人口GeoTIFF文件验证脚本

功能:
- 检查裁剪后的人口TIF文件是否有效
- 验证文件完整性、空间参考、数据范围
- 生成详细的验证报告

依赖:
- rasterio (GeoTIFF读写)
- numpy (数组操作)
"""

import os
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, asdict
import warnings

import numpy as np
from tqdm import tqdm

warnings.filterwarnings('ignore')


# LandScan NoData值
LANDSCAN_NODATA = -2147483647


def convert_numpy_types(obj):
    """递归转换numpy类型为Python原生类型"""
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: convert_numpy_types(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [convert_numpy_types(item) for item in obj]
    return obj


@dataclass
class ValidationResult:
    """单个文件的验证结果"""
    city: str
    year: int
    file_path: str
    is_valid: bool
    issues: List[str]
    stats: Dict

    def to_dict(self) -> Dict:
        return convert_numpy_types(asdict(self))


class PopulationTifValidator:
    """人口GeoTIFF文件验证器"""

    # 最小有效像素数
    MIN_VALID_PIXELS = 10

    # 人口合理范围（用于异常检测）
    # 单个像素人口通常不超过100000（高密度城区）
    MAX_POPULATION_PER_PIXEL = 500000

    def __init__(self, clipped_dir: str, output_dir: Optional[str] = None):
        """
        初始化验证器

        Args:
            clipped_dir: 裁剪后的TIF文件目录
            output_dir: 验证报告输出目录 (默认为clipped_dir)
        """
        self.clipped_dir = Path(clipped_dir)
        self.output_dir = Path(output_dir) if output_dir else self.clipped_dir
        self.results: List[ValidationResult] = []

    def find_tif_files(self) -> List[Tuple[str, int, Path]]:
        """
        查找所有TIF文件

        Returns:
            [(城市, 年份, 文件路径)] 列表
        """
        tif_files = []

        for city_dir in sorted(self.clipped_dir.iterdir()):
            if not city_dir.is_dir():
                continue

            city = city_dir.name
            for tif_path in sorted(city_dir.glob('*.tif')):
                # 跳过临时文件
                if tif_path.name.endswith('.tmp'):
                    continue

                # 从文件名提取年份
                try:
                    year = int(tif_path.stem)
                except ValueError:
                    continue

                tif_files.append((city, year, tif_path))

        return tif_files

    def validate_file(self, city: str, year: int, tif_path: Path) -> ValidationResult:
        """
        验证单个TIF文件

        Args:
            city: 城市名称
            year: 年份
            tif_path: 文件路径

        Returns:
            ValidationResult
        """
        issues = []
        stats = {
            'width': 0,
            'height': 0,
            'crs': None,
            'bounds': None,
            'nodata': None,
            'total_pixels': 0,
            'valid_pixels': 0,
            'nodata_pixels': 0,
            'total_population': 0,
            'min_value': None,
            'max_value': None,
            'mean_value': None,
            'has_data': False
        }

        try:
            import rasterio
            from rasterio.errors import RasterioIOError

            # 尝试打开文件
            try:
                src = rasterio.open(tif_path)
            except RasterioIOError as e:
                issues.append(f"无法打开文件: {e}")
                return ValidationResult(
                    city=city,
                    year=year,
                    file_path=str(tif_path),
                    is_valid=False,
                    issues=issues,
                    stats=stats
                )

            # 基本信息
            stats['width'] = src.width
            stats['height'] = src.height
            stats['crs'] = str(src.crs) if src.crs else None
            stats['bounds'] = {
                'left': src.bounds.left,
                'bottom': src.bounds.bottom,
                'right': src.bounds.right,
                'top': src.bounds.top
            }
            stats['nodata'] = src.nodata

            # 检查尺寸
            if src.width == 0 or src.height == 0:
                issues.append("文件尺寸为零")

            # 检查CRS
            if src.crs is None:
                issues.append("缺少坐标参考系统(CRS)")
            else:
                # 检查是否为WGS84
                if src.crs.to_epsg() != 4326:
                    issues.append(f"CRS不是EPSG:4326，而是 {src.crs}")

            # 读取数据
            try:
                data = src.read(1)
            except Exception as e:
                src.close()
                issues.append(f"读取数据失败: {e}")
                return ValidationResult(
                    city=city,
                    year=year,
                    file_path=str(tif_path),
                    is_valid=False,
                    issues=issues,
                    stats=stats
                )

            src.close()

            # 数据统计
            stats['total_pixels'] = data.size

            # 处理NoData (LandScan使用-2147483647)
            if stats['nodata'] is not None:
                nodata_mask = np.isclose(data, stats['nodata'])
            else:
                # 使用LandScan默认NoData值
                nodata_mask = np.isclose(data, LANDSCAN_NODATA)

            nan_mask = np.isnan(data)
            combined_mask = nodata_mask | nan_mask

            stats['nodata_pixels'] = np.sum(combined_mask)
            stats['valid_pixels'] = stats['total_pixels'] - stats['nodata_pixels']

            # 有效数据统计
            if stats['valid_pixels'] > 0:
                valid_data = data[~combined_mask]
                stats['min_value'] = int(np.min(valid_data))
                stats['max_value'] = int(np.max(valid_data))
                stats['mean_value'] = float(np.mean(valid_data))
                stats['total_population'] = int(np.sum(valid_data, dtype=np.int64))
                stats['has_data'] = True

                # 检查人口值是否为负数
                if stats['min_value'] < 0:
                    issues.append(f"存在负人口值: {stats['min_value']}")

                # 检查单像素人口是否异常高
                if stats['max_value'] > self.MAX_POPULATION_PER_PIXEL:
                    issues.append(f"单像素人口异常高: {stats['max_value']} (超过阈值 {self.MAX_POPULATION_PER_PIXEL})")

                # 检查总人口是否为0
                if stats['total_population'] == 0:
                    issues.append("总人口为0")

                # 检查有效像素数
                if stats['valid_pixels'] < self.MIN_VALID_PIXELS:
                    issues.append(f"有效像素数 {stats['valid_pixels']} 过少（最少需要 {self.MIN_VALID_PIXELS}）")
            else:
                issues.append("没有有效数据（全为NoData）")

            # 检查边界框是否合理
            if stats['bounds']:
                bounds = stats['bounds']
                # 检查是否在中国范围内（粗略）
                if not (70 < bounds['left'] < 140 and 10 < bounds['bottom'] < 55):
                    issues.append(f"边界框可能不在中国范围内: {bounds}")

        except Exception as e:
            issues.append(f"验证过程中发生异常: {e}")

        # 判断是否有效
        # 只要有严重问题就无效
        is_valid = not any(
            '无法打开文件' in issue or
            '文件尺寸为零' in issue or
            '没有有效数据' in issue or
            '读取数据失败' in issue or
            '总人口为0' in issue
            for issue in issues
        )

        return ValidationResult(
            city=city,
            year=year,
            file_path=str(tif_path),
            is_valid=is_valid,
            issues=issues,
            stats=stats
        )

    def validate_all(self) -> Dict:
        """
        验证所有TIF文件

        Returns:
            验证摘要字典
        """
        tif_files = self.find_tif_files()

        if not tif_files:
            print(f"未找到TIF文件: {self.clipped_dir}")
            print(f"\n提示: 请确保目录结构为: <城市名>/<年份>.tif")
            print(f"      例如: population_data/clipped/Beijing/2005.tif\n")
            return {}

        print(f"找到 {len(tif_files)} 个TIF文件，开始验证...")

        for city, year, tif_path in tqdm(tif_files, desc="验证中"):
            result = self.validate_file(city, year, tif_path)
            self.results.append(result)

        # 生成摘要
        summary = self._generate_summary()

        # 保存报告
        self._save_reports()

        return summary

    def _generate_summary(self) -> Dict:
        """生成验证摘要"""
        total = len(self.results)
        valid = sum(1 for r in self.results if r.is_valid)
        invalid = total - valid

        # 按城市统计
        city_stats = {}
        for result in self.results:
            city = result.city
            if city not in city_stats:
                city_stats[city] = {
                    'total': 0,
                    'valid': 0,
                    'invalid': 0,
                    'total_population': 0
                }
            city_stats[city]['total'] += 1
            if result.is_valid:
                city_stats[city]['valid'] += 1
                if result.stats.get('total_population'):
                    city_stats[city]['total_population'] += result.stats['total_population']
            else:
                city_stats[city]['invalid'] += 1

        # 按年份统计
        year_stats = {}
        for result in self.results:
            year = result.year
            if year not in year_stats:
                year_stats[year] = {'total': 0, 'valid': 0, 'invalid': 0}
            year_stats[year]['total'] += 1
            if result.is_valid:
                year_stats[year]['valid'] += 1
            else:
                year_stats[year]['invalid'] += 1

        # 问题统计
        issue_counts = {}
        for result in self.results:
            for issue in result.issues:
                # 简化问题描述
                simplified = issue.split(':')[0]
                issue_counts[simplified] = issue_counts.get(simplified, 0) + 1

        summary = {
            'total_files': total,
            'valid_files': valid,
            'invalid_files': invalid,
            'valid_rate': f"{valid / total * 100:.1f}%" if total > 0 else "N/A",
            'by_city': city_stats,
            'by_year': year_stats,
            'common_issues': issue_counts
        }

        return summary

    def _save_reports(self) -> None:
        """保存验证报告"""
        # 保存详细JSON报告
        report = convert_numpy_types({
            'summary': self._generate_summary(),
            'details': [r.to_dict() for r in self.results]
        })

        json_path = self.output_dir / 'population_validation_report.json'
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"\n验证报告已保存: {json_path}")

        # 保存文本报告
        txt_path = self.output_dir / 'population_validation_report.txt'
        with open(txt_path, 'w', encoding='utf-8') as f:
            self._write_text_report(f)
        print(f"文本报告已保存: {txt_path}")

        # 保存无效文件列表
        invalid_files = [r for r in self.results if not r.is_valid]
        if invalid_files:
            invalid_path = self.output_dir / 'invalid_population_files.txt'
            with open(invalid_path, 'w', encoding='utf-8') as f:
                for r in invalid_files:
                    f.write(f"{r.city}/{r.year}.tif")
                    if r.issues:
                        f.write(f" # {', '.join(r.issues)}")
                    f.write('\n')
            print(f"无效文件列表已保存: {invalid_path}")

    def _write_text_report(self, f) -> None:
        """写入文本报告"""
        summary = self._generate_summary()

        f.write("=" * 70 + "\n")
        f.write("  人口GeoTIFF文件验证报告\n")
        f.write("=" * 70 + "\n\n")

        f.write("总览:\n")
        f.write(f"  总文件数: {summary['total_files']}\n")
        f.write(f"  有效文件: {summary['valid_files']}\n")
        f.write(f"  无效文件: {summary['invalid_files']}\n")
        f.write(f"  有效率: {summary['valid_rate']}\n\n")

        if summary['common_issues']:
            f.write("常见问题:\n")
            for issue, count in sorted(summary['common_issues'].items(),
                                       key=lambda x: x[1], reverse=True):
                f.write(f"  - {issue}: {count} 次\n")
            f.write("\n")

        if summary['by_city']:
            f.write("按城市统计:\n")
            for city, stats in sorted(summary['by_city'].items()):
                pop_str = f", 总人口: {stats['total_population']:,}" if stats.get('total_population') else ""
                if stats['invalid'] > 0:
                    f.write(f"  {city}: {stats['valid']}/{stats['total']} 有效{pop_str}")
                    f.write(f" ({stats['invalid']} 个无效)\n")
                else:
                    f.write(f"  {city}: {stats['total']} 文件{pop_str}\n")
            f.write("\n")

        if summary['by_year']:
            f.write("按年份统计:\n")
            for year, stats in sorted(summary['by_year'].items()):
                if stats['invalid'] > 0:
                    f.write(f"  {year}: {stats['valid']}/{stats['total']} 有效")
                    f.write(f" ({stats['invalid']} 个无效)\n")
            f.write("\n")

        # 无效文件详情
        invalid_results = [r for r in self.results if not r.is_valid]
        if invalid_results:
            f.write("无效文件详情:\n")
            for r in invalid_results:
                f.write(f"  {r.city}/{r.year}.tif:\n")
                for issue in r.issues:
                    f.write(f"    - {issue}\n")
            f.write("\n")

        f.write("=" * 70 + "\n")

    def print_summary(self) -> None:
        """打印摘要到控制台"""
        summary = self._generate_summary()

        print("\n" + "=" * 60)
        print("  验证完成摘要")
        print("=" * 60)
        print(f"  总文件数: {summary['total_files']}")
        print(f"  有效文件: {summary['valid_files']}")
        print(f"  无效文件: {summary['invalid_files']}")
        print(f"  有效率: {summary['valid_rate']}")

        if summary['common_issues']:
            print("\n  常见问题:")
            for issue, count in sorted(summary['common_issues'].items(),
                                       key=lambda x: x[1], reverse=True)[:5]:
                print(f"    - {issue}: {count}")

        print("=" * 60 + "\n")


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(
        description='验证裁剪后的人口GeoTIFF文件',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 验证默认目录的人口TIF文件
  python validate_population_tif.py

  # 指定输入目录
  python validate_population_tif.py --clipped-dir population_data/clipped

  # 只显示摘要，不保存报告
  python validate_population_tif.py --no-report

  # 只验证指定城市
  python validate_population_tif.py --cities Beijing Shanghai
        """
    )

    parser.add_argument(
        '--clipped-dir',
        default='population_data/clipped',
        help='裁剪后的TIF文件目录 (默认: population_data/clipped)'
    )
    parser.add_argument(
        '--output-dir',
        help='报告输出目录 (默认与clipped-dir相同)'
    )
    parser.add_argument(
        '--no-report',
        action='store_true',
        help='不保存报告文件'
    )
    parser.add_argument(
        '--cities',
        nargs='+',
        help='只验证指定城市'
    )

    args = parser.parse_args()

    # 检查目录
    if not os.path.isdir(args.clipped_dir):
        print(f"错误: 目录不存在: {args.clipped_dir}")
        print(f"\n提示: 请先运行 clip_population_by_city.py 生成裁剪后的TIF文件")
        print(f"      或者使用 --clipped-dir 参数指定正确的目录\n")
        return 1

    # 创建验证器
    validator = PopulationTifValidator(
        clipped_dir=args.clipped_dir,
        output_dir=args.output_dir
    )

    # 过滤城市（如果指定）
    if args.cities:
        original_files = validator.find_tif_files()
        filtered_files = [(c, y, p) for c, y, p in original_files if c in args.cities]
        if not filtered_files:
            print(f"警告: 未找到指定城市的文件: {args.cities}")
            print(f"可用城市: {set(c for c, _, _ in original_files)}")
            return 1
        # 替换results
        validator.results = []
        for city, year, tif_path in tqdm(filtered_files, desc="验证中"):
            result = validator.validate_file(city, year, tif_path)
            validator.results.append(result)
        summary = validator._generate_summary()
    else:
        # 执行验证
        summary = validator.validate_all()

    if not summary:
        return 1

    # 打印摘要
    if not args.no_report:
        validator.print_summary()

    # 返回状态码
    if summary.get('invalid_files', 0) > 0:
        return 1
    return 0


if __name__ == '__main__':
    import sys
    sys.exit(main())
