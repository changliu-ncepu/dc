#!/usr/bin/env python3
"""
人口遥感数据城市裁剪脚本

功能:
- 使用GeoJSON城市边界裁剪LandScan GeoTIFF遥感数据
- 按城市和年份组织输出GeoTIFF文件
- 计算并保存城市总人口统计
- 支持断点续传

依赖:
- rasterio (GeoTIFF处理)
- geopandas (GeoJSON边界处理)
- pandas (摘要统计输出)
"""

import os
import json
import logging
import gc
from pathlib import Path
from typing import Dict, List, Optional, Any
import warnings

import numpy as np
import rasterio
from rasterio.mask import mask
import geopandas as gpd
from tqdm import tqdm

warnings.filterwarnings('ignore', category=UserWarning)


# LandScan NoData值
LANDSCAN_NODATA = -2147483647


def setup_logger(log_dir: Path) -> logging.Logger:
    """设置日志记录器"""
    log_dir.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger('population_clipper')
    logger.setLevel(logging.INFO)

    # 清除现有处理器
    logger.handlers.clear()

    # 文件处理器
    fh = logging.FileHandler(log_dir / 'processing.log', encoding='utf-8')
    fh.setLevel(logging.INFO)

    # 控制台处理器
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)

    # 格式化
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)

    logger.addHandler(fh)
    logger.addHandler(ch)

    return logger


class PopulationClipper:
    """人口数据裁剪处理器"""

    def __init__(self,
                 population_dir: str,
                 boundaries_dir: str,
                 output_dir: str,
                 resume: bool = True):
        """
        初始化裁剪器

        Args:
            population_dir: 人口GeoTIFF文件目录
            boundaries_dir: 城市边界GeoJSON目录
            output_dir: 输出目录
            resume: 是否断点续传
        """
        self.population_dir = Path(population_dir)
        self.boundaries_dir = Path(boundaries_dir)
        self.output_dir = Path(output_dir)
        self.resume = resume

        # 创建输出目录
        self.clipped_dir = self.output_dir / 'clipped'
        self.clipped_dir.mkdir(parents=True, exist_ok=True)

        # 设置日志
        self.logger = setup_logger(self.output_dir)

        # 处理状态
        self.processing_log: Dict[str, Any] = {
            'started_at': None,
            'finished_at': None,
            'total_tasks': 0,
            'completed': 0,
            'failed': 0,
            'skipped': 0,
            'results': []
        }

        self.failed_cities: List[str] = []

        # 统计数据
        self.summary_data: List[Dict] = []

    def get_geotiff_files(self) -> List[Path]:
        """获取所有GeoTIFF文件，按年份排序"""
        # 查找 population_data/landscan-global-XXXX-assets/ 目录下的 tif 文件
        # 文件名格式: landscan-global-XXXX.tif
        files = []
        for asset_dir in sorted(self.population_dir.glob('landscan-global-*-assets')):
            # 文件名是 landscan-global-XXXX.tif（不含-assets）
            year = asset_dir.name.split('-')[-2]  # 提取年份
            tif_file = asset_dir / f'landscan-global-{year}.tif'
            if tif_file.exists():
                files.append(tif_file)
        return files

    def extract_year_from_filename(self, filepath: Path) -> int:
        """从文件名提取年份"""
        # 文件名格式: landscan-global-2005.tif 或目录名 landscan-global-2005-assets
        name = filepath.stem
        year_str = name.split('-')[-1]
        return int(year_str)

    def _transform_geometry_to_raster_crs(
        self, gdf: gpd.GeoDataFrame, raster_crs
    ) -> gpd.GeoDataFrame:
        """
        将几何转换到栅格的CRS

        Args:
            gdf: 输入GeoDataFrame
            raster_crs: 栅格的CRS

        Returns:
            转换后的GeoDataFrame
        """
        if gdf.crs is None:
            gdf = gdf.set_crs('EPSG:4326')
            self.logger.debug("假设输入CRS为EPSG:4326")

        if gdf.crs != raster_crs:
            self.logger.debug(f"转换CRS: {gdf.crs} -> {raster_crs}")
            gdf = gdf.to_crs(raster_crs)

        # 验证并修复几何
        geom = gdf.geometry.iloc[0]
        if not geom.is_valid:
            from shapely.validation import make_valid
            gdf.geometry.iloc[0] = make_valid(geom)
            self.logger.warning("几何已修复（make_valid）")

        return gdf

    def load_boundary(self, city: str) -> Optional[gpd.GeoDataFrame]:
        """
        加载城市边界GeoJSON

        Args:
            city: 城市名称

        Returns:
            GeoDataFrame or None (如果加载失败)
        """
        geojson_path = self.boundaries_dir / f'{city}.geojson'

        if not geojson_path.exists():
            self.logger.warning(f"边界文件不存在: {geojson_path}")
            return None

        try:
            gdf = gpd.read_file(geojson_path)

            # 检查几何类型
            geom_type = gdf.geometry.iloc[0].geom_type
            if geom_type not in ['Polygon', 'MultiPolygon']:
                self.logger.warning(f"{city}: 跳过无效几何类型: {geom_type}")
                return None

            return gdf

        except Exception as e:
            self.logger.error(f"{city}: 加载边界失败: {e}")
            return None

    def clip_population_for_city_year(
        self,
        city: str,
        year: int,
        raster_dataset: rasterio.DatasetReader,
        boundary_gdf: gpd.GeoDataFrame,
    ) -> Optional[Dict]:
        """
        为单个城市裁剪单年的人口数据

        Args:
            city: 城市名称
            year: 年份
            raster_dataset: rasterio数据集 reader
            boundary_gdf: 城市边界GeoDataFrame

        Returns:
            处理结果字典，失败返回None
        """
        output_path = self.clipped_dir / city / f'{year}.tif'

        # 检查断点续传
        if self.resume and output_path.exists():
            try:
                # 验证文件完整性
                with rasterio.open(output_path) as src:
                    _ = src.read(1)
                return {
                    'status': 'skipped',
                    'message': '文件已存在'
                }
            except Exception:
                # 文件损坏，删除重做
                output_path.unlink()

        try:
            # 转换几何到栅格CRS
            boundary_gdf = self._transform_geometry_to_raster_crs(
                boundary_gdf, raster_dataset.crs
            )

            # 提取几何作为shapes供rasterio使用
            shapes = [feature["geometry"] for feature in boundary_gdf.__geo_interface__["features"]]

            # 使用mask进行裁剪
            out_image, out_transform = mask(
                raster_dataset,
                shapes=shapes,
                crop=True,
                nodata=LANDSCAN_NODATA
            )

            # 计算总人口（使用int64避免溢出）
            nodata_mask = (out_image[0] != LANDSCAN_NODATA)
            valid_pixels = out_image[0][nodata_mask]

            if len(valid_pixels) > 0:
                total_population = np.sum(valid_pixels, dtype=np.int64)
                pixel_count = len(valid_pixels)
            else:
                total_population = 0
                pixel_count = 0

            # 写入GeoTIFF（原子写入）
            self._write_population_geotiff(
                out_image[0],
                out_transform,
                raster_dataset.crs,
                output_path,
                LANDSCAN_NODATA,
                total_population
            )

            return {
                'status': 'success',
                'total_population': int(total_population),
                'pixel_count': pixel_count
            }

        except Exception as e:
            self.logger.error(f"{city} {year}: 裁剪失败: {e}")
            import traceback
            traceback.print_exc()
            return None

    def _write_population_geotiff(
        self,
        data: np.ndarray,
        transform,
        crs,
        output_path: Path,
        nodata_value: int,
        expected_population: int
    ) -> None:
        """
        原子写入人口GeoTIFF文件

        Args:
            data: 数据数组
            transform: 仿射变换参数
            crs: 坐标参考系统
            output_path: 输出路径
            nodata_value: NoData值
            expected_population: 预期总人口（用于验证）
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = output_path.with_suffix('.tif.tmp')

        try:
            # 写入临时文件
            with rasterio.open(
                tmp_path,
                'w',
                driver='GTiff',
                height=data.shape[0],
                width=data.shape[1],
                count=1,
                dtype=data.dtype,
                crs=crs,
                transform=transform,
                nodata=nodata_value,
                compress='LZW',
                tiled=True
            ) as dst:
                dst.write(data, 1)

            # 验证文件
            with rasterio.open(tmp_path) as src:
                written = src.read(1)
                # 验证总人口
                valid_mask = (written != nodata_value)
                actual_population = np.sum(written[valid_mask], dtype=np.int64)
                if actual_population != expected_population:
                    raise ValueError(
                        f"写入验证失败: 人口不一致 "
                        f"(预期={expected_population}, 实际={actual_population})"
                    )

            # 原子重命名
            tmp_path.replace(output_path)

        except Exception as e:
            # 清理临时文件
            if tmp_path.exists():
                tmp_path.unlink()
            raise e

    def process_year(self, year: int, tif_file: Path, cities: List[str]) -> None:
        """
        处理单一年份的所有城市

        Args:
            year: 年份
            tif_file: GeoTIFF文件路径
            cities: 城市列表
        """
        self.logger.info(f"开始处理 {year} 年数据...")

        # 使用context manager确保资源释放
        try:
            with rasterio.open(tif_file) as src:
                self.logger.info(f"{year}: 文件信息 - shape={src.shape}, crs={src.crs}")
                self.logger.info(f"{year}: bounds={src.bounds}")
                self.logger.info(f"{year}: nodata={src.nodata}")

                # 处理每个城市
                for city in tqdm(cities, desc=f'Processing {year}'):
                    result = {
                        'city': city,
                        'year': year
                    }

                    # 加载边界
                    boundary_gdf = self.load_boundary(city)
                    if boundary_gdf is None:
                        result['status'] = 'skipped'
                        result['message'] = '边界加载失败或无效几何类型'
                        self.processing_log['skipped'] += 1
                        self.processing_log['results'].append(result)
                        continue

                    # 裁剪
                    clip_result = self.clip_population_for_city_year(
                        city, year, src, boundary_gdf
                    )

                    if clip_result is None:
                        result['status'] = 'failed'
                        result['message'] = '裁剪处理失败'
                        self.processing_log['failed'] += 1
                        self.failed_cities.append(f"{city}_{year}")
                    elif clip_result['status'] == 'skipped':
                        result['status'] = 'skipped'
                        result['message'] = clip_result.get('message', '已存在')
                        self.processing_log['skipped'] += 1
                    else:
                        result['status'] = 'success'
                        result['total_population'] = clip_result['total_population']
                        result['pixel_count'] = clip_result['pixel_count']
                        self.processing_log['completed'] += 1

                        # 添加到统计摘要
                        summary_row = {
                            'city': city,
                            'year': year,
                            'total_population': clip_result['total_population'],
                            'pixel_count': clip_result['pixel_count']
                        }
                        self.summary_data.append(summary_row)

                    self.processing_log['results'].append(result)

            # 显式释放内存
            gc.collect()

        except Exception as e:
            self.logger.error(f"{year}: 处理失败: {e}")
            import traceback
            traceback.print_exc()
            return

        self.logger.info(f"{year} 年处理完成")

    def process_all(self, cities: Optional[List[str]] = None) -> None:
        """
        处理所有年份和城市

        Args:
            cities: 要处理的城市列表，None表示所有城市
        """
        from datetime import datetime
        self.processing_log['started_at'] = datetime.now().isoformat()

        # 获取城市列表
        if cities is None:
            cities = sorted([
                f.stem for f in self.boundaries_dir.glob('*.geojson')
            ])

        self.logger.info(f"找到 {len(cities)} 个城市")

        # 获取GeoTIFF文件
        tif_files = self.get_geotiff_files()
        self.logger.info(f"找到 {len(tif_files)} 个GeoTIFF文件")

        if not tif_files:
            self.logger.error("未找到GeoTIFF文件")
            return

        # 计算总任务数
        total_tasks = len(cities) * len(tif_files)
        self.processing_log['total_tasks'] = total_tasks
        self.logger.info(f"总任务数: {total_tasks}")

        # 逐年处理
        for tif_file in tif_files:
            year = self.extract_year_from_filename(tif_file)
            self.process_year(year, tif_file, cities)

        # 保存结果
        self._save_results()

        self.processing_log['finished_at'] = datetime.now().isoformat()

        # 打印摘要
        self._print_summary()

    def _save_results(self) -> None:
        """保存处理结果"""
        # 保存处理日志（JSON）
        log_path = self.output_dir / 'processing_log.json'
        with open(log_path, 'w', encoding='utf-8') as f:
            json.dump(self.processing_log, f, indent=2, ensure_ascii=False)
        self.logger.info(f"处理日志已保存: {log_path}")

        # 保存失败城市列表
        if self.failed_cities:
            failed_path = self.output_dir / 'failed_cities.txt'
            with open(failed_path, 'w', encoding='utf-8') as f:
                for item in self.failed_cities:
                    f.write(f"{item}\n")
            self.logger.info(f"失败列表已保存: {failed_path}")

        # 保存统计摘要（CSV）
        if self.summary_data:
            import pandas as pd
            df = pd.DataFrame(self.summary_data)
            csv_path = self.output_dir / 'population_summary.csv'
            df.to_csv(csv_path, index=False, encoding='utf-8-sig')
            self.logger.info(f"统计摘要已保存: {csv_path}")

            # 也保存为Excel
            try:
                excel_path = self.output_dir / 'population_summary.xlsx'
                df.to_excel(excel_path, index=False)
                self.logger.info(f"统计摘要已保存: {excel_path}")
            except ImportError:
                pass

    def _print_summary(self) -> None:
        """打印处理摘要"""
        print("\n" + "=" * 60)
        print("  处理完成摘要")
        print("=" * 60)
        print(f"  总任务数: {self.processing_log['total_tasks']}")
        print(f"  成功: {self.processing_log['completed']}")
        print(f"  跳过: {self.processing_log['skipped']}")
        print(f"  失败: {self.processing_log['failed']}")
        print("=" * 60)


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(
        description='人口遥感数据城市裁剪',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 处理所有城市和年份
  python clip_population_by_city.py

  # 处理指定城市
  python clip_population_by_city.py --cities Beijing Shanghai

  # 强制重新处理（覆盖已有文件）
  python clip_population_by_city.py --no-resume

  # 自定义路径
  python clip_population_by_city.py --population-dir population_data --boundaries-dir city_boundaries
        """
    )

    parser.add_argument(
        '--population-dir',
        default='population_data',
        help='人口GeoTIFF文件目录 (默认: population_data)'
    )
    parser.add_argument(
        '--boundaries-dir',
        default='city_boundaries',
        help='城市边界GeoJSON目录 (默认: city_boundaries)'
    )
    parser.add_argument(
        '--output-dir',
        default='population_data',
        help='输出目录 (默认: population_data)'
    )
    parser.add_argument(
        '--cities',
        nargs='+',
        help='要处理的城市列表（空格分隔）'
    )
    parser.add_argument(
        '--no-resume',
        action='store_false',
        dest='resume',
        help='不使用断点续传，覆盖已有文件'
    )

    args = parser.parse_args()

    # 检查目录
    if not os.path.isdir(args.population_dir):
        print(f"错误: 人口数据目录不存在: {args.population_dir}")
        return 1

    if not os.path.isdir(args.boundaries_dir):
        print(f"错误: 边界文件目录不存在: {args.boundaries_dir}")
        return 1

    # 创建处理器
    clipper = PopulationClipper(
        population_dir=args.population_dir,
        boundaries_dir=args.boundaries_dir,
        output_dir=args.output_dir,
        resume=args.resume
    )

    # 处理
    try:
        clipper.process_all(cities=args.cities)
        return 0
    except KeyboardInterrupt:
        print("\n\n处理被中断")
        clipper._save_results()
        return 130
    except Exception as e:
        print(f"\n\n处理失败: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    import sys
    sys.exit(main())
